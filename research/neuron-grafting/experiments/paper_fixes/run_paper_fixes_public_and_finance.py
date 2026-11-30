"""Cross-model (public Qwen/Qwen3.5-0.8B) and cross-task (MultiDoGO Finance 19-class) validation of Residual Cascade.

1. Public Qwen/Qwen3.5-0.8B (pinned SHA 2fc06364715b967f1860aea9cf38778875588b17) on MultiDoGO Airline:
   - Uses exact cached h125_table.pt (10k fit rows, 54,015 stay-silent).
   - Optimizes D13 (30 rows/class) + runs 3-seed strictly equal-data Cascade (b12->b13) vs Untouched vs 1-block vs BoW
     on dev_2242, clinc_dev_708, unseen_300, and full held-out test_2180 + novel_seal_192.
2. Second Task (MultiDoGO Finance, 19 classes, 21,994 rows) on OneJev 0.8B:
   - Conversation-disjoint split (train 5,000, dev 1,000, test 1,000) + CLINC Finance OOD (600) + unseen families (300) + airline retention (300).
   - Compares Untouched, BoW, 1-block graft (b12), and 3-seed Cascade (b12->b13, Safe & Balanced) with conversation-clustered 95% CIs.
"""
import json
import os
import random
import sys
import time

import numpy as np
import torch

LAB = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
CF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cf_iter")
SCRATCH = os.path.dirname(os.path.abspath(__file__))
RUN = f"{LAB}/runs/multidogo-airline-ea0936679dd5"
ONEJEV = os.environ.get("DECISION_08B", os.path.abspath(os.path.join(LAB, "..", "wisetrim-decision-0.8b", "model")))  # private checkpoint: a sibling checkout, or set DECISION_08B
QWEN_PATH = "Qwen/Qwen3.5-0.8B"
QWEN_REV = "2fc06364715b967f1860aea9cf38778875588b17"
OUT_JSON = f"{SCRATCH}/paper_fixes_public_and_finance.json"

sys.path.insert(0, LAB)
from wisetrim_lab import capture, data, edits, graft, mps_gdn, write  # noqa: E402


class _SubBB:
    def __init__(self, layers): self.layers = layers


def group_ci(a, groups, n_boot=2000, seed=0):
    a = np.asarray(a, float)
    g2i = {}
    for i, g in enumerate(groups):
        g2i.setdefault(g, []).append(i)
    sums = np.array([a[idx].sum() for idx in g2i.values()])
    cnts = np.array([len(idx) for idx in g2i.values()], float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sums), size=(n_boot, len(sums)))
    means = sums[idx].sum(1) / cnts[idx].sum(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(a.mean()) * 100, 1), round(float(lo) * 100, 1), round(float(hi) * 100, 1)]


def paired_group_ci(a, b, groups, n_boot=2000, seed=0):
    return group_ci(np.asarray(a, float) - np.asarray(b, float), groups, n_boot=n_boot, seed=seed)


def calc_ece(hit, conf, bins=10):
    edge = np.minimum((conf * bins).astype(int), bins - 1)
    return float(sum(abs(hit[edge == b].mean() - conf[edge == b].mean()) * (edge == b).mean() for b in range(bins) if (edge == b).any()))


def eval_logits(rows, logits_list):
    pick, conf, hit = [], [], []
    for r, lg in zip(rows, logits_list):
        lg = lg.float()
        p = torch.softmax(lg, -1)
        idx = int(lg.argmax())
        pick.append(r["options"][idx])
        conf.append(float(p[idx]))
        hit.append(1.0 if r["options"][idx] == r["gold"] else 0.0)
    hit, conf = np.array(hit, float), np.array(conf, float)
    return {"pick": pick, "hit": hit, "conf": conf, "ece": round(calc_ece(hit, conf), 4)}


def summarize(rows, res, refs):
    groups = [r["group_id"] for r in rows]
    out = {"n": len(rows), "acc_ci": group_ci(res["hit"], groups), "acc": round(float(res["hit"].mean()), 4), "ece": res["ece"]}
    for rname, ref in refs.items():
        if ref is None:
            continue
        out[f"vs_{rname}"] = {
            "delta_ci": paired_group_ci(res["hit"], ref["hit"], groups),
            "changed": round(float(np.mean([p != q for p, q in zip(res["pick"], ref["pick"])])), 4),
            "r2w": round(float(((ref["hit"] == 1) & (res["hit"] == 0)).mean()), 4),
        }
    return out


def bag_of_words(fit, held, max_iter=2000):
    import scipy.sparse as sp
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    parts = [(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), "utterance"),
             (TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True), "utterance"),
             (TfidfVectorizer(sublinear_tf=True), "history")]
    text = lambda rows, k: [r[k] or "none" for r in rows]
    Xf, Xh = (sp.hstack(m).tocsr() for m in zip(*[(v.fit_transform(text(fit, k)), v.transform(text(held, k))) for v, k in parts]))
    y, groups = np.array([r["gold"] for r in fit]), np.array([r["group_id"] for r in fit])
    fitc = lambda C, X, t: LogisticRegression(C=C, max_iter=max_iter).fit(X, t)
    folds = list(GroupKFold(3).split(Xf, y, groups))
    score = {C: np.mean([fitc(C, Xf[a], y[a]).score(Xf[b], y[b]) for a, b in folds]) for C in (1.0, 10.0, 100.0)}
    return list(fitc(max(score, key=score.get), Xf, y).predict(Xh))


def score_tail(model, tail, rows):
    return [x.float().cpu() for x in tail.logits_all(model)]


def run_public_qwen():
    print("\n=== PART 1: Public Qwen/Qwen3.5-0.8B Cascade (10k equal-data, 3 seeds) ===", flush=True)
    fmt = "A: {history}\nB: {utterance}"
    model = capture.Model(QWEN_PATH, QWEN_REV, layers=[12], dtype="bfloat16")
    mps_gdn.install()
    train_all = data.load(f"{RUN}/train.jsonl")
    dev_all = data.load(f"{RUN}/dev.jsonl")
    test_all = data.load(f"{RUN}/test.jsonl")
    novel_dev = data.load(f"{RUN}/novel_dev.jsonl")
    novel_seal = data.load(f"{RUN}/novel_seal.jsonl")
    unseen_fam = data.load(f"{LAB}/runs/skill/unseen_measure.jsonl")
    pool_p = data.load(f"{LAB}/runs/skill/pool2_rows.jsonl")[:200]
    every = train_all + dev_all + test_all + novel_dev + novel_seal
    byid = {r["id"]: r for r in every}
    labels = sorted(train_all[0]["options"])

    tab12 = torch.load(f"{CF}/h125/h125_table.pt", map_location="cpu", weights_only=False)
    r19 = json.load(open(f"{CF}/h119/h119_rows.json"))
    r22 = json.load(open(f"{CF}/h122/h122_rows.json"))
    fit_rows = [byid[i] for i in tab12["ids"]]
    y_solve = torch.tensor([labels.index(r["gold"]) for r in fit_rows])
    X12 = tab12["X"].float()
    Xh12 = tab12["Xh"].float()
    Xneg12 = torch.cat([tab12["Xp"].float(), tab12["Xo"].float(), tab12["Xpo"].float()])

    fit_id_set = set(tab12["ids"])
    held_rows = [r for r in train_all if r["id"] not in fit_id_set][:300]
    # 30 rows per label for D13 steering vectors on public Qwen3.5-0.8B
    by_lbl = {l: [] for l in labels}
    for r in train_all:
        if r["id"] not in fit_id_set and len(by_lbl[r["gold"]]) < 30:
            by_lbl[r["gold"]].append(r)
    small = [r for l in labels for r in by_lbl[l]]
    print(f"Optimizing D13 on public Qwen3.5-0.8B ({len(small)} rows, passes=8)...", flush=True)
    t_d = time.time()
    D13 = write.vectors(model, small, fmt, model.backbone.layers[13], labels, passes=8, cap=0.6, batch=16, log=lambda _: None)
    print(f"  D13 done in {time.time() - t_d:.0f}s; capturing seen_next & tails...", flush=True)
    seen_next, _ = graft.inputs(model, held_rows[:200] + pool_p[:200], fmt, model.backbone.layers[13].mlp, others=0)

    SPLITS = {
        "dev_2242": [byid[i] for i in r19["airline dev"]["ids"]],
        "clinc_dev_708": [byid[i] for i in r19["far wordings (CLINC, six shared intents)"]["ids"]],
        "unseen_300": unseen_fam,
        "test_2180": [byid[i] for i in r22["test, half A"]["ids"]],
        "novel_seal_192": [byid[i] for i in r22["sealed far set"]["ids"]],
    }
    tails = {sn: write.Tail(model, srows, fmt, 12) for sn, srows in SPLITS.items()}
    mps_gdn.install()
    mps_gdn.fuse_model(_SubBB(model.backbone.layers[14:]))
    ref_unt = {sn: eval_logits(srows, score_tail(model, tails[sn], srows)) for sn, srows in SPLITS.items()}

    # 1-block graft seed 0 from h125_grafts.pt
    g125 = torch.load(f"{CF}/h125/h125_grafts.pt", map_location="cpu", weights_only=False)
    idx12 = g125["neurons"]
    G12, U12, Dn12 = g125["graft, seed 0"]
    mlp12 = model.backbone.layers[12].mlp
    g1b = {"block": 12, "neurons": idx12, "gate": G12, "up": U12, "down": Dn12, "was": edits.rows_sha(mlp12, idx12),
           "old": [mlp12.gate_proj.weight[idx12].detach().cpu(), mlp12.up_proj.weight[idx12].detach().cpu(), mlp12.down_proj.weight[:, idx12].detach().cpu()]}
    tmp = f"{SCRATCH}/_tmp_qwen_1b.pt"
    torch.save(g1b, tmp)
    with torch.no_grad():
        edits.graft(model, tmp)
    try:
        ref_1b = {sn: eval_logits(srows, score_tail(model, tails[sn], srows)) for sn, srows in SPLITS.items()}
    finally:
        with torch.no_grad():
            edits.ungraft(model, tmp)
        os.remove(tmp)

    out = {
        "model": QWEN_PATH, "revision": QWEN_REV,
        "untouched": {sn: summarize(SPLITS[sn], ref_unt[sn], {}) for sn in SPLITS},
        "one_block_s0": {sn: summarize(SPLITS[sn], ref_1b[sn], {"unt": ref_unt[sn]}) for sn in SPLITS},
    }
    # 3-seed Distill-Graft (64 neurons, b12, strictly equal 10k data!)
    D12_q = tab12["D"].float()
    distill_q = {}
    for sd in (0, 1, 2):
        Gd, Ud, Dnd = graft.fit(X12, D12_q[y_solve], Xneg12, 64, lam=10.0, steps=3000, device=model.device,
                                batch=4096, wd=1e-2, gate_reg=0.05, bias_init=1.0, subspace=D12_q,
                                loss="ce", labels_y=y_solve, distill=True, distill_temp=0.35, distill_C=0.05, seed=sd, log=lambda _: None)
        gd_obj = {"block": 12, "neurons": idx12, "gate": Gd, "up": Ud, "down": Dnd, "was": edits.rows_sha(mlp12, idx12),
                  "old": [mlp12.gate_proj.weight[idx12].detach().cpu(), mlp12.up_proj.weight[idx12].detach().cpu(), mlp12.down_proj.weight[:, idx12].detach().cpu()]}
        tmp_d = f"{SCRATCH}/_tmp_qwen_distill_s{sd}.pt"
        torch.save(gd_obj, tmp_d)
        with torch.no_grad():
            edits.graft(model, tmp_d)
        try:
            cur = {}
            for sn, srows in SPLITS.items():
                rm = eval_logits(srows, score_tail(model, tails[sn], srows))
                cur[sn] = summarize(srows, rm, {"unt": ref_unt[sn], "1b": ref_1b[sn]})
        finally:
            with torch.no_grad():
                edits.ungraft(model, tmp_d)
            os.remove(tmp_d)
        distill_q[f"seed_{sd}"] = cur
        print(f"  [Qwen3.5 distill_1b s{sd}] dev={cur['dev_2242']['acc']*100:.1f}% test2180={cur['test_2180']['acc']*100:.1f}% "
              f"ood={cur['clinc_dev_708']['acc']*100:.1f}% seal={cur['novel_seal_192']['acc']*100:.1f}% "
              f"unseen_chg={cur['unseen_300']['vs_unt']['changed']*100:.1f}% ece={cur['dev_2242']['ece']:.3f} ood_ece={cur['clinc_dev_708']['ece']:.3f}", flush=True)
    out["distill_1block_10k"] = distill_q
    for cname, th_q, ds in (("cascade_safe_10k", 0.05, 1.08), ("cascade_bal_10k", 0.01, 1.35)):
        seeds_out = {}
        for sd in (0, 1, 2):
            obj = graft.cascade(model, fmt, labels, X12, y_solve, Xneg12, Xh12, D13, 12, seen_next, held_rows[:32],
                                theta=None, theta_q=th_q, theta_margin=0.8 if th_q == 0.05 else 1.5,
                                alpha_g=3.5, C=0.02, rho=0.04, rho_g=0.20, tau=0.10, dose=ds,
                                n_dec=128, steps=3000, cancel_scratch=True, seed=sd, log=lambda _: None)
            tmp_c = f"{SCRATCH}/_tmp_qwen_{cname}_s{sd}.pt"
            torch.save(obj, tmp_c)
            with torch.no_grad():
                edits.graft(model, tmp_c)
            try:
                cur = {"theta": obj["meta"]["theta"]}
                for sn, srows in SPLITS.items():
                    rm = eval_logits(srows, score_tail(model, tails[sn], srows))
                    cur[sn] = summarize(srows, rm, {"unt": ref_unt[sn], "1b": ref_1b[sn]})
            finally:
                with torch.no_grad():
                    edits.ungraft(model, tmp_c)
                os.remove(tmp_c)
            seeds_out[f"seed_{sd}"] = cur
            print(f"  [Qwen3.5 {cname} s{sd}] dev={cur['dev_2242']['acc']*100:.1f}% test2180={cur['test_2180']['acc']*100:.1f}% "
                  f"ood={cur['clinc_dev_708']['acc']*100:.1f}% unseen_chg={cur['unseen_300']['vs_unt']['changed']*100:.1f}% "
                  f"ece={cur['dev_2242']['ece']:.3f} ood_ece={cur['clinc_dev_708']['ece']:.3f}", flush=True)
        out[cname] = seeds_out
    del model
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return out


def run_finance_task():
    print("\n=== PART 2: Second Task (MultiDoGO Finance 19-class + CLINC Finance OOD) on OneJev 0.8B ===", flush=True)
    fmt = "A: {history}\nB: {utterance}"
    model = capture.Model(ONEJEV, None, layers=[12], dtype="bfloat16")
    mps_gdn.install()
    fin_all = data.load(f"{LAB}/data/finance.jsonl")
    clinc_fin = data.load(f"{LAB}/data/clinc_finance.jsonl")
    unseen_fam = data.load(f"{LAB}/runs/skill/unseen_measure.jsonl")
    air_ret = data.load(f"{RUN}/dev.jsonl")[:300]
    pool_p = data.load(f"{LAB}/runs/skill/pool2_rows.jsonl")[:300]
    fast_p = data.load(f"{RUN}/retention_0_dev.jsonl")[:124]
    labels = sorted(fin_all[0]["options"])  # 19 classes!

    # Strict conversation-disjoint split (seed 42): train / dev / test
    groups = sorted({r["group_id"] for r in fin_all})
    random.Random(42).shuffle(groups)
    n_g = len(groups)
    tr_g, dv_g, te_g = set(groups[:int(0.75 * n_g)]), set(groups[int(0.75 * n_g):int(0.875 * n_g)]), set(groups[int(0.875 * n_g):])
    tr_rows = [r for r in fin_all if r["group_id"] in tr_g]
    dv_rows = [r for r in fin_all if r["group_id"] in dv_g][:1000]
    te_rows = [r for r in fin_all if r["group_id"] in te_g][:1000]
    random.Random(42).shuffle(tr_rows)
    solve_rows = tr_rows[:5000]
    held_rows = tr_rows[5000:5300]
    y_solve = torch.tensor([labels.index(r["gold"]) for r in solve_rows])
    by_lbl = {l: [] for l in labels}
    for r in tr_rows[5300:]:
        if len(by_lbl[r["gold"]]) < 20:
            by_lbl[r["gold"]].append(r)
    small = [r for l in labels for r in by_lbl[l]]

    print(f"Finance 19-class: solve={len(solve_rows)}, small={len(small)}, dev={len(dv_rows)}, test={len(te_rows)}, ood={len(clinc_fin[:600])}", flush=True)
    fin_cache = f"{SCRATCH}/finance_D_X_cache.pt"
    mlp12, mlp13 = model.backbone.layers[12].mlp, model.backbone.layers[13].mlp
    if os.path.exists(fin_cache):
        fc = torch.load(fin_cache, map_location="cpu", weights_only=False)
        D12, D13, X12, Xh12, Xneg12, seen_next = fc["D12"], fc["D13"], fc["X12"], fc["Xh12"], fc["Xneg12"], fc["seen_next"]
        print(f"  Loaded Finance D12/D13/X cache from {fin_cache}", flush=True)
    else:
        t_f = time.time()
        D12 = write.vectors(model, small, fmt, model.backbone.layers[12], labels, passes=6, cap=0.6, batch=16, log=lambda _: None).detach().cpu()
        print(f"  Finance D12 done in {time.time() - t_f:.0f}s", flush=True)
        D13 = write.vectors(model, small, fmt, model.backbone.layers[13], labels, passes=6, cap=0.6, batch=16, log=lambda _: None).detach().cpu()
        print(f"  Finance D13 done in {time.time() - t_f:.0f}s", flush=True)
        X12, X12o = graft.inputs(model, solve_rows, fmt, mlp12, others=2)
        Xh12, _ = graft.inputs(model, held_rows, fmt, mlp12, others=0)
        Xp12, Xpo12 = graft.inputs(model, pool_p + fast_p + air_ret[:150], fmt, mlp12, others=2)
        Xneg12 = torch.cat([Xp12, X12o, Xpo12])
        seen_next, _ = graft.inputs(model, held_rows[:200] + pool_p[:200], fmt, mlp13, others=0)
        torch.save({"D12": D12, "D13": D13, "X12": X12, "Xh12": Xh12, "Xneg12": Xneg12, "seen_next": seen_next}, fin_cache)
        print(f"  Saved Finance cache to {fin_cache} [{time.time() - t_f:.0f}s]", flush=True)

    SPLITS = {
        "fin_dev_1000": dv_rows,
        "fin_test_1000": te_rows,
        "clinc_fin_600": clinc_fin[:600],
        "unseen_300": unseen_fam,
        "airline_ret_300": air_ret,
    }
    tails = {sn: write.Tail(model, srows, fmt, 12) for sn, srows in SPLITS.items()}
    mps_gdn.install()
    mps_gdn.fuse_model(_SubBB(model.backbone.layers[14:]))
    ref_unt = {sn: eval_logits(srows, score_tail(model, tails[sn], srows)) for sn, srows in SPLITS.items()}

    # BoW baseline on exact same 5,000 solve_rows
    bow_out = {}
    for sn in ("fin_dev_1000", "fin_test_1000", "clinc_fin_600"):
        preds = bag_of_words(solve_rows, SPLITS[sn])
        hit = np.array([p == r["gold"] for p, r in zip(preds, SPLITS[sn])], float)
        bow_out[sn] = {"n": len(SPLITS[sn]), "acc": round(float(hit.mean()), 4), "acc_ci": group_ci(hit, [r["group_id"] for r in SPLITS[sn]])}

    # 1-block graft baseline (64 neurons, b12, equal 5k data)
    idx12, _ = graft.unused(mlp12, torch.cat([X12[:2000], Xneg12[:8000]]), 64)
    G12, U12, Dn12 = graft.fit(X12, D12[y_solve], Xneg12, 64, lam=10.0, steps=3000, device=model.device,
                               batch=4096, wd=0.0, gate_reg=0.0, bias_init=0.0, seed=0, log=lambda _: None)
    g1b = {"block": 12, "neurons": idx12, "gate": G12, "up": U12, "down": Dn12, "was": edits.rows_sha(mlp12, idx12),
           "old": [mlp12.gate_proj.weight[idx12].detach().cpu(), mlp12.up_proj.weight[idx12].detach().cpu(), mlp12.down_proj.weight[:, idx12].detach().cpu()]}
    tmp1 = f"{SCRATCH}/_tmp_fin_1b.pt"
    torch.save(g1b, tmp1)
    with torch.no_grad():
        edits.graft(model, tmp1)
    try:
        ref_1b = {sn: eval_logits(srows, score_tail(model, tails[sn], srows)) for sn, srows in SPLITS.items()}
    finally:
        with torch.no_grad():
            edits.ungraft(model, tmp1)
        os.remove(tmp1)

    out = {
        "task": "MultiDoGO Finance (19 classes)", "n_solve": len(solve_rows),
        "untouched": {sn: summarize(SPLITS[sn], ref_unt[sn], {}) for sn in SPLITS},
        "bow_5k": bow_out,
        "one_block_b12": {sn: summarize(SPLITS[sn], ref_1b[sn], {"unt": ref_unt[sn]}) for sn in SPLITS},
    }
    print(f"  [Finance 1-block] dev={out['one_block_b12']['fin_dev_1000']['acc']*100:.1f}% test={out['one_block_b12']['fin_test_1000']['acc']*100:.1f}% "
          f"ood={out['one_block_b12']['clinc_fin_600']['acc']*100:.1f}% unseen_chg={out['one_block_b12']['unseen_300']['vs_unt']['changed']*100:.1f}%", flush=True)

    # 3-seed Distill-Graft (64 neurons, b12, strictly equal 5k data!)
    distill_fin = {}
    for sd in (0, 1, 2):
        Gd, Ud, Dnd = graft.fit(X12, D12[y_solve], Xneg12, 64, lam=10.0, steps=3000, device=model.device,
                                batch=4096, wd=1e-2, gate_reg=0.05, bias_init=1.0, subspace=D12,
                                loss="ce", labels_y=y_solve, distill=True, distill_temp=0.35, distill_C=0.05, seed=sd, log=lambda _: None)
        gd_obj = {"block": 12, "neurons": idx12, "gate": Gd, "up": Ud, "down": Dnd, "was": edits.rows_sha(mlp12, idx12),
                  "old": [mlp12.gate_proj.weight[idx12].detach().cpu(), mlp12.up_proj.weight[idx12].detach().cpu(), mlp12.down_proj.weight[:, idx12].detach().cpu()]}
        tmp_d = f"{SCRATCH}/_tmp_fin_distill_s{sd}.pt"
        torch.save(gd_obj, tmp_d)
        with torch.no_grad():
            edits.graft(model, tmp_d)
        try:
            cur = {}
            for sn, srows in SPLITS.items():
                rm = eval_logits(srows, score_tail(model, tails[sn], srows))
                cur[sn] = summarize(srows, rm, {"unt": ref_unt[sn], "1b": ref_1b[sn]})
        finally:
            with torch.no_grad():
                edits.ungraft(model, tmp_d)
            os.remove(tmp_d)
        distill_fin[f"seed_{sd}"] = cur
        print(f"  [Finance distill_1b s{sd}] dev={cur['fin_dev_1000']['acc']*100:.1f}% test={cur['fin_test_1000']['acc']*100:.1f}% "
              f"ood={cur['clinc_fin_600']['acc']*100:.1f}% unseen_chg={cur['unseen_300']['vs_unt']['changed']*100:.1f}% "
              f"air_ret={cur['airline_ret_300']['acc']*100:.1f}% ece={cur['fin_dev_1000']['ece']:.3f}", flush=True)
    out["distill_1block_5k"] = distill_fin

    # 3-seed Cascade (Safe & Balanced, auto-calibrated theta)
    for cname, th_q, ds in (("cascade_safe", 0.05, 1.08), ("cascade_bal", 0.01, 1.35)):
        seeds_out = {}
        for sd in (0, 1, 2):
            obj = graft.cascade(model, fmt, labels, X12, y_solve, Xneg12, Xh12, D13, 12, seen_next, held_rows[:32],
                                theta=None, theta_q=th_q, theta_margin=0.8 if th_q == 0.05 else 1.5,
                                alpha_g=3.5, C=0.02, rho=0.04, rho_g=0.20, tau=0.10, dose=ds,
                                n_dec=128, steps=3000, cancel_scratch=True, seed=sd, log=lambda _: None)
            tmp_c = f"{SCRATCH}/_tmp_fin_{cname}_s{sd}.pt"
            torch.save(obj, tmp_c)
            with torch.no_grad():
                edits.graft(model, tmp_c)
            try:
                cur = {"theta": obj["meta"]["theta"], "n_stage1": 2 * (len(labels) + 1), "n_total": 2 * (len(labels) + 1) + 128}
                for sn, srows in SPLITS.items():
                    rm = eval_logits(srows, score_tail(model, tails[sn], srows))
                    cur[sn] = summarize(srows, rm, {"unt": ref_unt[sn], "1b": ref_1b[sn]})
            finally:
                with torch.no_grad():
                    edits.ungraft(model, tmp_c)
                os.remove(tmp_c)
            seeds_out[f"seed_{sd}"] = cur
            print(f"  [Finance {cname} s{sd}] dev={cur['fin_dev_1000']['acc']*100:.1f}% test={cur['fin_test_1000']['acc']*100:.1f}% "
                  f"ood={cur['clinc_fin_600']['acc']*100:.1f}% unseen_chg={cur['unseen_300']['vs_unt']['changed']*100:.1f}% "
                  f"ece={cur['fin_dev_1000']['ece']:.3f}", flush=True)
        out[cname] = seeds_out
    return out


def main():
    t0 = time.time()
    mps_gdn.install()
    if os.path.exists(OUT_JSON):
        res = json.load(open(OUT_JSON))
    else:
        res = {}
    if "public_qwen35" not in res:
        res["public_qwen35"] = run_public_qwen()
        json.dump(res, open(OUT_JSON, "w"), indent=2)
    res["onejev_finance"] = run_finance_task()
    res["total_seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(OUT_JSON, "w"), indent=2)
    print(f"\nALL PUBLIC + FINANCE DONE in {res['total_seconds']}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
