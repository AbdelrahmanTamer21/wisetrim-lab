"""Fast 6-min completion script:
1. 3-seed `1-block MSE (b13)` and 3-seed `Distill-Graft (b13)` on OneJev 0.8B (reuses cached onejev_b13_equal10k.pt & tails).
2. Full cross-architecture + 2x scale validation on standard full-attention SwiGLU `Qwen/Qwen2.5-1.5B-Instruct`
   (28 full-attention layers, ZERO GDN, 1.54B params) on MultiDoGO Airline + CLINC150 OOD + unseen_300.
"""
import gc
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
Q25_PATH = "Qwen/Qwen2.5-1.5B-Instruct"
OUT_JSON = f"{SCRATCH}/paper_fixes_r2_qwen25_b13.json"

sys.path.insert(0, LAB)
from wisetrim_lab import capture, data, edits, graft, mps_gdn, write  # noqa: E402


class _SubBB:
    def __init__(self, layers): self.layers = layers


def calc_ece(hit, conf, bins=10):
    edge = np.minimum((conf * bins).astype(int), bins - 1)
    return float(sum(abs(hit[edge == b].mean() - conf[edge == b].mean()) * (edge == b).mean() for b in range(bins) if (edge == b).any()))


def make_variant(model, r, fmt, ask, desc):
    lines = None if desc is None else {o: desc.get(o, o) for o in r["options"]}
    text = model.tok.apply_chat_template(
        [{"role": "system", "content": capture.SYSTEM}, {"role": "user", "content": capture.user_text(data.state(r, fmt), ask, r["options"], lines)}],
        chat_template=model.template, tokenize=False, add_generation_prompt=True)
    return {**r, "ids": model.tok.encode(text, add_special_tokens=False)}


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


def automation_line(dev_rows, dev_res, ood_res, target=0.95):
    groups = sorted({r["group_id"] for r in dev_rows})
    rng = random.Random(0)
    rng.shuffle(groups)
    cal_g = set(groups[:len(groups) // 2])
    cal_m = np.array([r["group_id"] in cal_g for r in dev_rows])
    eval_m = ~cal_m
    c_cal, h_cal = dev_res["conf"][cal_m], dev_res["hit"][cal_m]
    best_th = None
    for th in np.linspace(0.50, 0.995, 200):
        m = c_cal >= th
        if m.sum() >= 20 and h_cal[m].mean() >= target:
            best_th = float(th)
            break
    if best_th is None:
        return {"threshold": None, "dev_auto": 0.0, "dev_prec": None, "ood_auto": 0.0, "ood_prec": None}
    em = dev_res["conf"][eval_m] >= best_th
    om = ood_res["conf"] >= best_th
    return {
        "threshold": round(best_th, 3), "dev_n": int(eval_m.sum()),
        "dev_auto": round(float(em.mean()) * 100, 1),
        "dev_prec": round(float(dev_res["hit"][eval_m][em].mean()) * 100, 1) if em.any() else None,
        "ood_auto": round(float(om.mean()) * 100, 1),
        "ood_prec": round(float(ood_res["hit"][om].mean()) * 100, 1) if om.any() else None,
    }


def score_tail(model, tail):
    return [x.float().cpu() for x in tail.logits_all(model)]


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


def run_b13_3seed(res):
    print("=== PART A: 3-Seed Equal-10k Block-13 MSE & Distill-Graft on OneJev 0.8B ===", flush=True)
    os.chdir(LAB)
    ns = {}
    exec(open(f"{CF}/variants_src.txt").read().replace('DESCS = {"human": HUMAN,', "DESCS = {"), ns)
    fmt = "A: {history}\nB: {utterance}"
    model = capture.Model(ONEJEV, None, layers=[12], dtype="bfloat16")
    mps_gdn.install()

    train_all = data.load(f"{RUN}/train.jsonl")
    dev_all = data.load(f"{RUN}/dev.jsonl")
    test_all = data.load(f"{RUN}/test.jsonl")
    novel_dev = data.load(f"{RUN}/novel_dev.jsonl")
    novel_seal = data.load(f"{RUN}/novel_seal.jsonl")
    ret0_dev = data.load(f"{RUN}/retention_0_dev.jsonl")
    ret1_dev = data.load(f"{RUN}/retention_1_dev.jsonl")
    ret0_seal = data.load(f"{RUN}/retention_0_seal.jsonl")
    ret1_seal = data.load(f"{RUN}/retention_1_seal.jsonl")
    unseen_fam = data.load(f"{LAB}/runs/skill/unseen_measure.jsonl")
    clinc_fin = data.load(f"{LAB}/data/clinc_finance.jsonl")[:300]

    every = train_all + dev_all + test_all + novel_dev + novel_seal
    byid = {r["id"]: r for r in every}
    labels = sorted(train_all[0]["options"])
    tab12 = torch.load(f"{CF}/h113/h113_table.pt", map_location="cpu", weights_only=False)
    r19 = json.load(open(f"{CF}/h119/h119_rows.json"))
    r22 = json.load(open(f"{CF}/h122/h122_rows.json"))
    d13_obj = torch.load(f"{SCRATCH}/onejev_D13.pt", map_location="cpu", weights_only=False)
    D13 = (d13_obj["D13"] if "D13" in d13_obj else d13_obj["D"]).float()
    c13 = torch.load(f"{SCRATCH}/onejev_b13_equal10k.pt", map_location="cpu", weights_only=False)
    X13, X13neg = c13["X13"].float(), c13["X13neg"].float()
    y_solve = torch.tensor([labels.index(byid[i]["gold"]) for i in tab12["ids"]])

    dev_rows = [byid[i] for i in r19["airline dev"]["ids"]]
    clinc_dev_rows = [byid[i] for i in r19["far wordings (CLINC, six shared intents)"]["ids"]]
    fmt5_rows = [make_variant(model, r, fmt, "Decide what the speaker means in the closing line of this exchange.", ns["DESCS"]["c"])
                 for r in dev_rows[800:1200]]
    fmt6_rows = [make_variant(model, r, fmt, "Name the intent behind the newest message.", None)
                 for r in dev_rows[800:1200]]
    test_2180 = [byid[i] for i in r22["test, half A"]["ids"]]
    seal_far_192 = [byid[i] for i in r22["sealed far set"]["ids"]]

    EVAL_SPLITS = {
        "dev_2242": dev_rows, "clinc_dev_708": clinc_dev_rows, "fmt5_400": fmt5_rows, "fmt6_400": fmt6_rows,
        "unseen_300": unseen_fam, "ret0_dev_124": ret0_dev, "ret1_dev_150": ret1_dev,
        "test_2180": test_2180, "novel_seal_192": seal_far_192, "ret0_seal_181": ret0_seal,
        "ret1_seal_159": ret1_seal, "clinc_fin_300": clinc_fin,
    }
    saved_b = torch.load(f"{SCRATCH}/onejev_full_tails_b12.pt", map_location="cpu", weights_only=False)
    tails = {}
    for sname, srows in EVAL_SPLITS.items():
        t_obj = write.Tail.__new__(write.Tail)
        t_obj.k, t_obj.rows, t_obj.fmt, t_obj.state, t_obj.ok = 12, srows, fmt, [], True
        t_obj._batches = saved_b[sname]
        tails[sname] = t_obj

    mps_gdn.fuse_model(_SubBB(model.backbone.layers[14:]))
    ref_unt = {sn: eval_logits(srows, score_tail(model, tails[sn])) for sn, srows in EVAL_SPLITS.items()}
    mlp13 = model.backbone.layers[13].mlp
    idx13, _ = graft.unused(mlp13, torch.cat([X13[:2000], X13neg[:8000]]), 64)

    out_b13 = {"n_task": len(X13), "n_neg": len(X13neg), "mse_b13_3seed": {}, "distill_b13_3seed": {}}
    for mname in ("mse_b13_3seed", "distill_b13_3seed"):
        for sd in (0, 1, 2):
            if mname == "mse_b13_3seed":
                G, U, Dn = graft.fit(X13, D13[y_solve], X13neg, 64, lam=10.0, steps=3000, device=model.device,
                                     batch=4096, wd=0.0, gate_reg=0.0, bias_init=0.0, seed=sd, log=lambda _: None)
            else:
                G, U, Dn = graft.fit(X13, D13[y_solve], X13neg, 64, lam=10.0, steps=3000, device=model.device,
                                     batch=4096, wd=1e-2, gate_reg=0.05, bias_init=1.0, subspace=D13, loss="ce",
                                     labels_y=y_solve, distill=True, distill_temp=0.35, distill_C=0.05, seed=sd, log=lambda _: None)
            obj = {"block": 13, "neurons": idx13, "gate": G, "up": U, "down": Dn, "was": edits.rows_sha(mlp13, idx13),
                   "old": [mlp13.gate_proj.weight[idx13].detach().cpu(), mlp13.up_proj.weight[idx13].detach().cpu(), mlp13.down_proj.weight[:, idx13].detach().cpu()]}
            tmp = f"{SCRATCH}/_tmp_b13_{mname}_s{sd}.pt"
            torch.save(obj, tmp)
            with torch.no_grad():
                edits.graft(model, tmp)
            try:
                res_map = {sn: eval_logits(srows, score_tail(model, tails[sn])) for sn, srows in EVAL_SPLITS.items()}
                cur = {sn: summarize(EVAL_SPLITS[sn], res_map[sn], {"unt": ref_unt[sn]}) for sn in EVAL_SPLITS}
                cur["automation"] = automation_line(dev_rows, res_map["dev_2242"], res_map["clinc_dev_708"])
            finally:
                with torch.no_grad():
                    edits.ungraft(model, tmp)
                os.remove(tmp)
            out_b13[mname][f"seed_{sd}"] = cur
            print(f"  [b13 {mname} s{sd}] dev={cur['dev_2242']['acc']*100:.1f}% test={cur['test_2180']['acc']*100:.1f}% "
                  f"ood={cur['clinc_dev_708']['acc']*100:.1f}% seal={cur['novel_seal_192']['acc']*100:.1f}% "
                  f"fmt5={cur['fmt5_400']['acc']*100:.1f}% fmt6={cur['fmt6_400']['acc']*100:.1f}% "
                  f"unseen={cur['unseen_300']['vs_unt']['changed']*100:.1f}% ece={cur['dev_2242']['ece']:.3f}/{cur['clinc_dev_708']['ece']:.3f}", flush=True)
    res["onejev_b13_3seed"] = out_b13
    json.dump(res, open(OUT_JSON, "w"), indent=2)
    del model, tails
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def run_qwen25_15b(res):
    print("\n=== PART B: Cross-Architecture Full-Attention SwiGLU Qwen/Qwen2.5-1.5B-Instruct (28 layers, ZERO GDN) ===", flush=True)
    from huggingface_hub import HfApi
    fmt = "A: {history}\nB: {utterance}"
    try:
        rev = HfApi().model_info(Q25_PATH).sha
    except Exception:
        rev = None
    model = capture.Model(Q25_PATH, rev, layers=[14], dtype="bfloat16", chat_template="own")
    n_layers = len(model.backbone.layers)
    blk = n_layers // 2  # block 14 of 28
    d_model = model.backbone.layers[blk].mlp.down_proj.out_features
    n_mlp = model.backbone.layers[blk].mlp.gate_proj.out_features
    total_params = sum(p.numel() for p in model.backbone.parameters())
    print(f"Loaded {Q25_PATH} (sha={rev}, {n_layers} full-attn SwiGLU layers, d={d_model}, M={n_mlp}, params={total_params:,}, b{blk}->{blk+1})", flush=True)

    train_all = data.load(f"{RUN}/train.jsonl")
    dev_all = data.load(f"{RUN}/dev.jsonl")
    test_all = data.load(f"{RUN}/test.jsonl")
    novel_dev = data.load(f"{RUN}/novel_dev.jsonl")
    novel_seal = data.load(f"{RUN}/novel_seal.jsonl")
    unseen_fam = data.load(f"{LAB}/runs/skill/unseen_measure.jsonl")
    pool_p = data.load(f"{LAB}/runs/skill/pool2_rows.jsonl")[:250]
    fast_tr = [r for r in data.load(f"{LAB}/data/fastfood.jsonl")][:150]
    every = train_all + dev_all + test_all + novel_dev + novel_seal
    byid = {r["id"]: r for r in every}
    labels = sorted(train_all[0]["options"])
    r19 = json.load(open(f"{CF}/h119/h119_rows.json"))
    r22 = json.load(open(f"{CF}/h122/h122_rows.json"))

    rng = random.Random(0)
    tr_pool = train_all[:]
    rng.shuffle(tr_pool)
    solve_s = tr_pool[:5000]
    held_s = tr_pool[5000:5300]
    by_lbl = {l: [] for l in labels}
    for r in tr_pool[5300:]:
        if len(by_lbl[r["gold"]]) < 25:
            by_lbl[r["gold"]].append(r)
    small_s = [r for l in labels for r in by_lbl[l]]
    y_s = torch.tensor([labels.index(r["gold"]) for r in solve_s])

    t0 = time.time()
    D_b = write.vectors(model, small_s, fmt, model.backbone.layers[blk], labels, passes=8, cap=0.6, batch=16, log=lambda _: None).detach().cpu()
    D_n = write.vectors(model, small_s, fmt, model.backbone.layers[blk + 1], labels, passes=8, cap=0.6, batch=16, log=lambda _: None).detach().cpu()
    print(f"  Qwen2.5-1.5B D{blk}/D{blk+1} done in {time.time()-t0:.0f}s", flush=True)

    mlp_b, mlp_n = model.backbone.layers[blk].mlp, model.backbone.layers[blk + 1].mlp
    Xb, Xbo = graft.inputs(model, solve_s, fmt, mlp_b, others=2)
    Xhb, _ = graft.inputs(model, held_s, fmt, mlp_b, others=0)
    Xp, Xpo = graft.inputs(model, pool_p + fast_tr, fmt, mlp_b, others=2)
    Xneg = torch.cat([Xp, Xbo, Xpo])
    seen_n, _ = graft.inputs(model, held_s[:200] + pool_p[:200], fmt, mlp_n, others=0)
    print(f"  Captured Xb={Xb.shape}, Xneg={Xneg.shape} [{time.time()-t0:.0f}s]", flush=True)

    SPLITS = {
        "dev_1000": [byid[i] for i in r19["airline dev"]["ids"]][:1000],
        "test_1000": [byid[i] for i in r22["test, half A"]["ids"]][:1000],
        "clinc_dev_708": [byid[i] for i in r19["far wordings (CLINC, six shared intents)"]["ids"]],
        "novel_seal_192": [byid[i] for i in r22["sealed far set"]["ids"]],
        "unseen_300": unseen_fam,
    }
    tails = {sn: write.Tail(model, srows, fmt, blk) for sn, srows in SPLITS.items()}
    ref_unt = {sn: eval_logits(srows, score_tail(model, tails[sn])) for sn, srows in SPLITS.items()}
    print(f"  [Qwen2.5-1.5B untouched] dev={ref_unt['dev_1000']['hit'].mean()*100:.1f}% test={ref_unt['test_1000']['hit'].mean()*100:.1f}% "
          f"ood={ref_unt['clinc_dev_708']['hit'].mean()*100:.1f}% seal={ref_unt['novel_seal_192']['hit'].mean()*100:.1f}%", flush=True)

    idx_b, _ = graft.unused(mlp_b, torch.cat([Xb[:2000], Xneg[:8000]]), 64)
    q_out = {
        "model": Q25_PATH, "revision": rev, "n_layers": n_layers, "d_model": d_model, "n_mlp": n_mlp,
        "total_params": total_params, "block": blk, "n_solve": len(solve_s),
        "untouched": {sn: summarize(SPLITS[sn], ref_unt[sn], {}) for sn in SPLITS},
    }
    bow = {}
    for sn in ("dev_1000", "test_1000", "clinc_dev_708", "novel_seal_192"):
        preds = bag_of_words(solve_s, SPLITS[sn])
        hit = np.array([p == r["gold"] for p, r in zip(preds, SPLITS[sn])], float)
        bow[sn] = {"n": len(SPLITS[sn]), "acc": round(float(hit.mean()), 4), "acc_ci": group_ci(hit, [r["group_id"] for r in SPLITS[sn]])}
    q_out["bow_5k"] = bow

    def _eval_q(obj, tag):
        tmp = f"{SCRATCH}/_tmp_q25_{tag}.pt"
        torch.save(obj, tmp)
        with torch.no_grad():
            edits.graft(model, tmp)
        try:
            cur = {sn: summarize(srows, eval_logits(srows, score_tail(model, tails[sn])), {"unt": ref_unt[sn]})
                   for sn, srows in SPLITS.items()}
        finally:
            with torch.no_grad():
                edits.ungraft(model, tmp)
            os.remove(tmp)
        print(f"  [Qwen2.5-1.5B {tag}] dev={cur['dev_1000']['acc']*100:.1f}% test={cur['test_1000']['acc']*100:.1f}% "
              f"ood={cur['clinc_dev_708']['acc']*100:.1f}% seal={cur['novel_seal_192']['acc']*100:.1f}% "
              f"unseen={cur['unseen_300']['vs_unt']['changed']*100:.1f}% ece={cur['dev_1000']['ece']:.3f}/{cur['clinc_dev_708']['ece']:.3f}", flush=True)
        return cur

    for mname in ("one_block_mse_5k", "distill_1block_5k", "cascade_safe", "cascade_bal"):
        q_out[mname] = {}
        for sd in (0, 1, 2):
            if mname == "one_block_mse_5k":
                G, U, Dn = graft.fit(Xb, D_b[y_s], Xneg, 64, lam=10.0, steps=3000, device=model.device,
                                     batch=4096, wd=0.0, gate_reg=0.0, bias_init=0.0, seed=sd, log=lambda _: None)
                obj = {"block": blk, "neurons": idx_b, "gate": G, "up": U, "down": Dn, "was": edits.rows_sha(mlp_b, idx_b),
                       "old": [mlp_b.gate_proj.weight[idx_b].detach().cpu(), mlp_b.up_proj.weight[idx_b].detach().cpu(), mlp_b.down_proj.weight[:, idx_b].detach().cpu()]}
            elif mname == "distill_1block_5k":
                G, U, Dn = graft.fit(Xb, D_b[y_s], Xneg, 64, lam=10.0, steps=3000, device=model.device,
                                     batch=4096, wd=1e-2, gate_reg=0.05, bias_init=1.0, subspace=D_b, loss="ce",
                                     labels_y=y_s, distill=True, distill_temp=0.35, distill_C=0.05, seed=sd, log=lambda _: None)
                obj = {"block": blk, "neurons": idx_b, "gate": G, "up": U, "down": Dn, "was": edits.rows_sha(mlp_b, idx_b),
                       "old": [mlp_b.gate_proj.weight[idx_b].detach().cpu(), mlp_b.up_proj.weight[idx_b].detach().cpu(), mlp_b.down_proj.weight[:, idx_b].detach().cpu()]}
            else:
                th_q, ds = (0.05, 1.08) if mname == "cascade_safe" else (0.01, 1.35)
                obj = graft.cascade(model, fmt, labels, Xb, y_s, Xneg, Xhb, D_n, blk, seen_n, held_s[:32],
                                    theta=None, theta_q=th_q, theta_margin=0.8 if th_q == 0.05 else 1.5,
                                    alpha_g=3.5, C=0.02, rho=0.04, rho_g=0.20, tau=0.10, dose=ds,
                                    n_dec=128, steps=3000, cancel_scratch=True, seed=sd, log=lambda _: None)
            q_out[mname][f"seed_{sd}"] = _eval_q(obj, f"{mname}_s{sd}")
            if mname.startswith("cascade"):
                q_out[mname][f"seed_{sd}"]["theta"] = obj["meta"]["theta"]
    res["qwen25_15b_airline"] = q_out
    json.dump(res, open(OUT_JSON, "w"), indent=2)


def main():
    t0 = time.time()
    res = json.load(open(OUT_JSON)) if os.path.exists(OUT_JSON) else {}
    if "onejev_b13_3seed" not in res:
        run_b13_3seed(res)
    if "qwen25_15b_airline" not in res:
        run_qwen25_15b(res)
    res["total_seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(OUT_JSON, "w"), indent=2)
    print(f"\nALL B13-3SEED + QWEN2.5-1.5B DONE in {res['total_seconds']}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
