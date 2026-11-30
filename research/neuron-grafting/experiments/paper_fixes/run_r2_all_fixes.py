"""Round-2 Forensic Audit Fix Suite: resolves F1, F2, M3, M4, M5, M6, and Minor #2 cleanly & reproducibly.

Saves incremental results to `paper_fixes_r2.json`:
  Part 1 (OneJev Airline):
    - Re-scored `erased_control_64` and `label_offsets_11` on exact `onejev_full_tails_b12.pt` (Minor #2)
    - `abl_qr_only` and `abl_qr_ce_only` individual Distill-Graft ablations (M3)
    - 3-seed `one_block_10k_w4x`, `cascade_safe_10k_w4x`, `cascade_bal_10k_w4x` (M5)
    - Post-fit scalar temperature scaling T* on `Distill-Graft` (M4 calibration check)
    - Strictly equal 10k / ~54k-neg block-13 `1-block MSE (b13)` and `Distill-Graft (b13)` (F2)
  Part 2 (Zero-Leakage Finance + Co-Resident Multi-Skill Composition):
    - Zero-leakage MultiDoGO Finance 19-class (`train.jsonl` airline negs, 0% overlap with `airline_ret_300`)
      with 3-seed `1-block MSE`, `Distill-Graft`, `Cascade-Safe`, `Cascade-Bal` (F1 + M5)
    - Co-resident disjoint-slot composition: `Airline Distill-Graft (64n)` + `Finance Distill-Graft (64n)`
      pasted simultaneously into block 12 (128 disjoint neurons, 0.052% weights) + bit-exact unlearning check (M4)
  Part 3 (Public Qwen3.5 3-seed MSE + Cross-Architecture Llama-family SmolLM2-360M-Instruct):
    - Public `Qwen/Qwen3.5-0.8B` 3-seed `1-block MSE` from `h125_grafts.pt` (M5)
    - Cross-architecture `HuggingFaceTB/SmolLM2-360M-Instruct` (32-layer full-attention Llama SwiGLU, no GDN)
      on MultiDoGO Airline: Untouched, BoW, 3-seed 1-block MSE, 3-seed Distill-Graft, 3-seed Cascade (M6)
"""
import gc
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

LAB = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
CF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cf_iter")
SCRATCH = os.path.dirname(os.path.abspath(__file__))
RUN = f"{LAB}/runs/multidogo-airline-ea0936679dd5"
ONEJEV = os.environ.get("DECISION_08B", os.path.abspath(os.path.join(LAB, "..", "wisetrim-decision-0.8b", "model")))  # private checkpoint: a sibling checkout, or set DECISION_08B
QWEN_PATH = "Qwen/Qwen3.5-0.8B"
QWEN_REV = "2fc06364715b967f1860aea9cf38778875588b17"
SMOL_PATH = "HuggingFaceTB/SmolLM2-360M-Instruct"
SMOL_REV = "a10cc1512eabd3dde888204e902eca88bddb4951"
OUT_JSON = f"{SCRATCH}/paper_fixes_r2.json"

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
        chat_template=model.template, tokenize=False, add_generation_prompt=True, enable_thinking=False)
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


def eval_logits(rows, logits_list, temp=1.0):
    pick, conf, hit = [], [], []
    for r, lg in zip(rows, logits_list):
        lg = lg.float() / float(temp)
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


def fit_temperature(dev_rows, dev_logits):
    """Fit single scalar temperature T > 0 on the calibration half of dev conversations via NLL."""
    groups = sorted({r["group_id"] for r in dev_rows})
    rng = random.Random(0)
    rng.shuffle(groups)
    cal_g = set(groups[:len(groups) // 2])
    cal_lgs = [lg.float() for r, lg in zip(dev_rows, dev_logits) if r["group_id"] in cal_g]
    cal_y = [r["options"].index(r["gold"]) for r in dev_rows if r["group_id"] in cal_g]
    best_t, best_nll = 1.0, 1e9
    for T in np.linspace(0.25, 2.5, 91):
        nll = float(np.mean([-F.log_softmax(lg / T, -1)[y].item() for lg, y in zip(cal_lgs, cal_y)]))
        if nll < best_nll:
            best_nll, best_t = nll, float(T)
    return round(best_t, 3)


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


def save_res(res):
    json.dump(res, open(OUT_JSON, "w"), indent=2)


def run_part1_and_part2(res):
    print("\n=== PART 1 & 2: OneJev Airline Fixes (F2, M3, M4, M5, Minor #2) + Zero-Leakage Finance (F1) + Co-Resident Composition ===", flush=True)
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
    clinc_fin = data.load(f"{LAB}/data/clinc_finance.jsonl")
    fin_all = data.load(f"{LAB}/data/finance.jsonl")
    fast_all = data.load(f"{LAB}/data/fastfood.jsonl")
    pool_p = data.load(f"{LAB}/runs/skill/pool2_rows.jsonl")

    every = train_all + dev_all + test_all + novel_dev + novel_seal
    byid = {r["id"]: r for r in every}
    labels = sorted(train_all[0]["options"])

    tab12 = torch.load(f"{CF}/h113/h113_table.pt", map_location="cpu", weights_only=False)
    r19 = json.load(open(f"{CF}/h119/h119_rows.json"))
    r22 = json.load(open(f"{CF}/h122/h122_rows.json"))
    d13_obj = torch.load(f"{SCRATCH}/onejev_D13.pt", map_location="cpu", weights_only=False)
    D13 = (d13_obj["D13"] if "D13" in d13_obj else d13_obj["D"]).float()
    ec = torch.load(f"{SCRATCH}/onejev_eval_cache.pt", map_location="cpu", weights_only=False)
    Xw, yw = ec["Xw"].float(), torch.tensor(ec["yw"], dtype=torch.long)
    del ec

    fit_ids = tab12["ids"]
    fit_rows = [byid[i] for i in fit_ids]
    y_solve = torch.tensor([labels.index(r["gold"]) for r in fit_rows])
    fs = graft.formats({"questions": ns["MORE"][:3], "descriptions": [ns["DESCS"]["a"], ns["DESCS"]["b"]]})
    rng_f = random.Random(5)
    fit_rows_12fmt = [graft.reword(r, rng_f.choice(fs)) for r in fit_rows]

    X12 = tab12["X"].float()
    Xh12 = tab12["Xh"].float()
    Xneg12 = torch.cat([tab12["Xp"].float(), tab12["Xo"].float(), tab12["Xpo"].float()])
    D12 = tab12["D"].float()
    Xw4, yw4 = Xw.repeat(4, 1), yw.repeat(4)

    fit_id_set = set(fit_ids)
    held_rows = [r for r in train_all if r["id"] not in fit_id_set][:300]
    seen_next, _ = graft.inputs(model, held_rows[:200] + pool_p[:200], fmt, model.backbone.layers[13].mlp, others=0)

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
        "ret1_seal_159": ret1_seal, "clinc_fin_300": clinc_fin[:300],
    }
    saved_b = torch.load(f"{SCRATCH}/onejev_full_tails_b12.pt", map_location="cpu", weights_only=False)
    tails = {}
    for sname, srows in EVAL_SPLITS.items():
        t_obj = write.Tail.__new__(write.Tail)
        t_obj.k, t_obj.rows, t_obj.fmt, t_obj.state, t_obj.ok = 12, srows, fmt, [], True
        t_obj._batches = saved_b[sname]
        tails[sname] = t_obj

    mps_gdn.fuse_model(_SubBB(model.backbone.layers[14:]))
    unt_logits = {sn: score_tail(model, tails[sn]) for sn in EVAL_SPLITS}
    ref_unt = {sn: eval_logits(srows, unt_logits[sn]) for sn, srows in EVAL_SPLITS.items()}
    mlp12 = model.backbone.layers[12].mlp
    mlp13 = model.backbone.layers[13].mlp
    idx12, sh12 = graft.unused(mlp12, torch.cat([X12[:2000], Xneg12[:8000]]), 64)

    def _eval_obj(obj, tag, do_temp=False):
        tmp = f"{SCRATCH}/_tmp_r2_{tag}.pt"
        torch.save(obj, tmp)
        with torch.no_grad():
            edits.graft(model, tmp)
        try:
            lgs_map = {sn: score_tail(model, tails[sn]) for sn in EVAL_SPLITS}
            res_map = {sn: eval_logits(srows, lgs_map[sn]) for sn, srows in EVAL_SPLITS.items()}
            out_m = {sn: summarize(EVAL_SPLITS[sn], res_map[sn], {"unt": ref_unt[sn]}) for sn in EVAL_SPLITS}
            out_m["automation"] = automation_line(dev_rows, res_map["dev_2242"], res_map["clinc_dev_708"])
            if do_temp:
                T_opt = fit_temperature(dev_rows, lgs_map["dev_2242"])
                r_dev_t = eval_logits(dev_rows, lgs_map["dev_2242"], temp=T_opt)
                r_test_t = eval_logits(test_2180, lgs_map["test_2180"], temp=T_opt)
                r_ood_t = eval_logits(clinc_dev_rows, lgs_map["clinc_dev_708"], temp=T_opt)
                r_seal_t = eval_logits(seal_far_192, lgs_map["novel_seal_192"], temp=T_opt)
                out_m["temp_scaled"] = {
                    "T": T_opt,
                    "dev_ece": r_dev_t["ece"], "test_ece": r_test_t["ece"],
                    "ood_ece": r_ood_t["ece"], "seal_ece": r_seal_t["ece"],
                    "automation": automation_line(dev_rows, r_dev_t, r_ood_t),
                }
        finally:
            with torch.no_grad():
                edits.ungraft(model, tmp)
            os.remove(tmp)
        print(f"  [{tag}] dev={out_m['dev_2242']['acc']*100:.1f}% test={out_m['test_2180']['acc']*100:.1f}% "
              f"ood={out_m['clinc_dev_708']['acc']*100:.1f}% seal={out_m['novel_seal_192']['acc']*100:.1f}% "
              f"fmt5={out_m['fmt5_400']['acc']*100:.1f}% fmt6={out_m['fmt6_400']['acc']*100:.1f}% "
              f"unseen={out_m['unseen_300']['vs_unt']['changed']*100:.1f}% ece={out_m['dev_2242']['ece']:.3f}", flush=True)
        return out_m

    def _pack_1b(block, mlp, idx, G, U, Dn):
        return {"block": block, "neurons": idx, "gate": G, "up": U, "down": Dn,
                "was": edits.rows_sha(mlp, idx),
                "old": [mlp.gate_proj.weight[idx].detach().cpu(), mlp.up_proj.weight[idx].detach().cpu(), mlp.down_proj.weight[:, idx].detach().cpu()]}

    p1 = res.setdefault("part1_onejev", {})

    # 1a. Minor #2: Erased control (64 slots) & Label offsets (11 biases) on EXACT same pipeline!
    if "erased_control_64" not in p1:
        z_g = torch.zeros(64, 1024)
        z_d = torch.zeros(1024, 64)
        p1["erased_control_64"] = _eval_obj(_pack_1b(12, mlp12, idx12, z_g, z_g, z_d), "erased_64")
        # Fit 11 label offsets on fit_rows[:2000] logits (using write.offsets)
        off_lgs = write.label_logits(model, fit_rows[:2000], fmt, labels)
        b_off = write.offsets(off_lgs, y_solve[:2000]).float()
        out_off = {}
        res_off = {}
        for sn, srows in EVAL_SPLITS.items():
            adj = []
            for r, lg in zip(srows, unt_logits[sn]):
                if set(r["options"]) == set(labels):
                    off_v = torch.tensor([b_off[labels.index(o)] for o in r["options"]])
                    adj.append(lg.float() + off_v)
                else:
                    adj.append(lg.float())
            res_off[sn] = eval_logits(srows, adj)
            out_off[sn] = summarize(srows, res_off[sn], {"unt": ref_unt[sn]})
        out_off["automation"] = automation_line(dev_rows, res_off["dev_2242"], res_off["clinc_dev_708"])
        p1["label_offsets_11"] = out_off
        print(f"  [label_offsets_11] dev={out_off['dev_2242']['acc']*100:.1f}% test={out_off['test_2180']['acc']*100:.1f}% ood={out_off['clinc_dev_708']['acc']*100:.1f}% seal={out_off['novel_seal_192']['acc']*100:.1f}%", flush=True)
        save_res(res)

    # 1b. M3: Individual QR-only & QR+CE-only ablations (seed 0) + Distill-Graft Temp Scaling (M4)
    if "abl_qr_only" not in p1:
        G, U, Dn = graft.fit(X12, D12[y_solve], Xneg12, 64, lam=10.0, steps=3000, device=model.device,
                             batch=4096, wd=0.0, gate_reg=0.0, bias_init=0.0, subspace=D12, loss="mse",
                             distill=False, seed=0, log=lambda _: None)
        p1["abl_qr_only"] = _eval_obj(_pack_1b(12, mlp12, idx12, G, U, Dn), "abl_qr_only")
        G, U, Dn = graft.fit(X12, D12[y_solve], Xneg12, 64, lam=10.0, steps=3000, device=model.device,
                             batch=4096, wd=0.0, gate_reg=0.0, bias_init=0.0, subspace=D12, loss="ce",
                             labels_y=y_solve, distill=False, seed=0, log=lambda _: None)
        p1["abl_qr_ce_only"] = _eval_obj(_pack_1b(12, mlp12, idx12, G, U, Dn), "abl_qr_ce_only")
        # Distill-Graft seed 0 with post-fit temperature scaling check + exact offline fit wall-clock timer!
        t_fit = time.time()
        G_d0, U_d0, Dn_d0 = graft.fit(X12, D12[y_solve], Xneg12, 64, lam=10.0, steps=3000, device=model.device,
                                      batch=4096, wd=1e-2, gate_reg=0.05, bias_init=1.0, subspace=D12, loss="ce",
                                      labels_y=y_solve, distill=True, distill_temp=0.35, distill_C=0.05, seed=0, log=lambda _: None)
        fit_sec = round(time.time() - t_fit, 1)
        p1["distill_s0_temp"] = _eval_obj(_pack_1b(12, mlp12, idx12, G_d0, U_d0, Dn_d0), "distill_s0_temp", do_temp=True)
        p1["distill_s0_temp"]["fit_only_s"] = fit_sec
        print(f"    Distill temp-scaled: {p1['distill_s0_temp']['temp_scaled']} (fit_only={fit_sec}s)", flush=True)
        save_res(res)
    else:
        G_d0, U_d0, Dn_d0 = graft.fit(X12, D12[y_solve], Xneg12, 64, lam=10.0, steps=3000, device=model.device,
                                      batch=4096, wd=1e-2, gate_reg=0.05, bias_init=1.0, subspace=D12, loss="ce",
                                      labels_y=y_solve, distill=True, distill_temp=0.35, distill_C=0.05, seed=0, log=lambda _: None)

    # 1c. M5: 3-seed +w4x baselines (1-block MSE +w4x, Cascade-Safe +w4x, Cascade-Bal +w4x)
    if "w4x_3seed" not in p1:
        w4 = {}
        X12_w4, y12_w4 = torch.cat([X12, Xw4]), torch.cat([y_solve, yw4])
        for name in ("one_block_w4x", "cascade_safe_w4x", "cascade_bal_w4x"):
            w4[name] = {}
            for sd in (0, 1, 2):
                if name == "one_block_w4x":
                    G, U, Dn = graft.fit(X12_w4, D12[y12_w4], Xneg12, 64, lam=10.0, steps=3000, device=model.device,
                                         batch=4096, wd=0.0, gate_reg=0.0, bias_init=0.0, seed=sd, log=lambda _: None)
                    obj = _pack_1b(12, mlp12, idx12, G, U, Dn)
                else:
                    th, ds = (2.0, 1.08) if name == "cascade_safe_w4x" else (0.8, 1.35)
                    obj = graft.cascade(model, fmt, labels, X12, y_solve, Xneg12, Xh12, D13, 12, seen_next, held_rows[:32],
                                        extra_X=Xw4, extra_y=yw4, theta=th, alpha_g=3.5, C=0.02, rho=0.04, rho_g=0.20,
                                        tau=0.10, dose=ds, n_dec=128, steps=3000, cancel_scratch=True, seed=sd, log=lambda _: None)
                w4[name][f"seed_{sd}"] = _eval_obj(obj, f"{name}_s{sd}")
        p1["w4x_3seed"] = w4
        save_res(res)

    # 1d. F2: STRICTLY EQUAL 10k / ~54k-neg BLOCK-13 ABLATION (BOTH 1-block MSE b13 AND Distill-Graft b13!)
    if "b13_equal_10k" not in p1:
        b13_cache = f"{SCRATCH}/onejev_b13_equal10k.pt"
        if os.path.exists(b13_cache):
            c13 = torch.load(b13_cache, map_location="cpu", weights_only=False)
            X13, X13neg = c13["X13"], c13["X13neg"]
        else:
            print("Capturing strictly equal 10k + ~54k zero-leakage stay-silent activations at block 13...", flush=True)
            t13 = time.time()
            # Unfuse nothing needed — layers[12..13] are unfused, inputs() hooks mlp13 (runs layers 0..13 cleanly)
            X13, X13o = graft.inputs(model, fit_rows_12fmt, fmt, mlp13, others=4)  # 10k + 40k non-answer
            # Zero-overlap stay-silent prompts: pool_p (~2k) + strictly train-disjoint fastfood/finance (never dev/seal!)
            ret_dev_ids = {r["id"] for r in (ret0_dev + ret1_dev + ret0_seal + ret1_seal)}
            fast_tr = [r for r in fast_all if r["id"] not in ret_dev_ids][:400]
            fin_tr_neg = [r for r in fin_all if r["id"] not in ret_dev_ids][:400]
            neg_prompts = pool_p[:2000] + fast_tr + fin_tr_neg  # 2800 prompts * (1 + 4) = 14,000 vectors -> 54,000 total!
            X13p, X13po = graft.inputs(model, neg_prompts, fmt, mlp13, others=4)
            X13neg = torch.cat([X13p, X13o, X13po])
            torch.save({"X13": X13, "X13neg": X13neg}, b13_cache)
            print(f"  Captured block-13 equal-10k: X13={X13.shape}, X13neg={X13neg.shape} in {time.time()-t13:.0f}s", flush=True)
        idx13, _ = graft.unused(mlp13, torch.cat([X13[:2000], X13neg[:8000]]), 64)
        b13_out = {"n_task": len(X13), "n_neg": len(X13neg)}
        G13, U13, Dn13 = graft.fit(X13, D13[y_solve], X13neg, 64, lam=10.0, steps=3000, device=model.device,
                                   batch=4096, wd=0.0, gate_reg=0.0, bias_init=0.0, seed=0, log=lambda _: None)
        b13_out["mse_b13_s0"] = _eval_obj(_pack_1b(13, mlp13, idx13, G13, U13, Dn13), "mse_b13_10k")
        G13d, U13d, Dn13d = graft.fit(X13, D13[y_solve], X13neg, 64, lam=10.0, steps=3000, device=model.device,
                                      batch=4096, wd=1e-2, gate_reg=0.05, bias_init=1.0, subspace=D13, loss="ce",
                                      labels_y=y_solve, distill=True, distill_temp=0.35, distill_C=0.05, seed=0, log=lambda _: None)
        b13_out["distill_b13_s0"] = _eval_obj(_pack_1b(13, mlp13, idx13, G13d, U13d, Dn13d), "distill_b13_10k")
        p1["b13_equal_10k"] = b13_out
        save_res(res)

    # =========================================================================
    # PART 2: F1 ZERO-LEAKAGE FINANCE 19-CLASS + M4 CO-RESIDENT MULTI-SKILL COMPOSITION!
    # =========================================================================
    print("\n=== PART 2: Zero-Leakage MultiDoGO Finance (F1) + Co-Resident Disjoint Airline+Finance Composition (M4) ===", flush=True)
    p2 = res.setdefault("part2_finance_and_compose", {})
    labels_fin = sorted(fin_all[0]["options"])
    groups = sorted({r["group_id"] for r in fin_all})
    random.Random(42).shuffle(groups)
    n_g = len(groups)
    tr_g, dv_g, te_g = set(groups[:int(0.75 * n_g)]), set(groups[int(0.75 * n_g):int(0.875 * n_g)]), set(groups[int(0.875 * n_g):])
    tr_rows = [r for r in fin_all if r["group_id"] in tr_g]
    dv_rows = [r for r in fin_all if r["group_id"] in dv_g][:1000]
    te_rows = [r for r in fin_all if r["group_id"] in te_g][:1000]
    random.Random(42).shuffle(tr_rows)
    solve_fin = tr_rows[:5000]
    held_fin = tr_rows[5000:5300]
    y_fin = torch.tensor([labels_fin.index(r["gold"]) for r in solve_fin])
    air_ret_eval = dev_all[:300]  # dev.jsonl — ZERO overlap with train_all!

    # Load cached Finance D12/D13/X12/Xh12/seen_next, and RE-CAPTURE Xneg_fin using STRICTLY train.jsonl airline rows (0% overlap!)
    fc = torch.load(f"{SCRATCH}/finance_D_X_cache.pt", map_location="cpu", weights_only=False)
    D12_f, D13_f, X12_f, Xh12_f, seen_next_f = fc["D12"], fc["D13"], fc["X12"], fc["Xh12"], fc["seen_next"]
    X12_f_o = graft.inputs(model, solve_fin, fmt, mlp12, others=2)[1]
    # Zero-overlap stay-silent for Finance: pool_p[:300] + fastfood train-only (disjoint from ret0_dev) + AIRLINE TRAIN.JSONL[:200]!
    air_train_neg = train_all[:200]
    assert not ({r["id"] for r in air_train_neg} & {r["id"] for r in air_ret_eval}), "LEAK CHECK FAILED!"
    fast_train_neg = [r for r in fast_all if r["id"] not in {x["id"] for x in ret0_dev + ret0_seal}][:150]
    Xp_f, Xpo_f = graft.inputs(model, pool_p[:300] + fast_train_neg + air_train_neg, fmt, mlp12, others=2)
    Xneg_f = torch.cat([Xp_f, X12_f_o, Xpo_f])
    print(f"Zero-leakage Finance Xneg={Xneg_f.shape} (0 overlap with airline_ret_300)", flush=True)

    FIN_SPLITS = {
        "fin_dev_1000": dv_rows, "fin_test_1000": te_rows, "clinc_fin_600": clinc_fin[:600],
        "unseen_300": unseen_fam, "airline_ret_300": air_ret_eval,
    }
    fin_tails = {sn: write.Tail(model, srows, fmt, 12) for sn, srows in FIN_SPLITS.items()}
    ref_unt_f = {sn: eval_logits(srows, score_tail(model, fin_tails[sn])) for sn, srows in FIN_SPLITS.items()}
    idx_f_all, _ = graft.unused(mlp12, torch.cat([X12_f[:2000], Xneg_f[:8000]]), 128)
    idx_f64 = idx_f_all[:64]

    def _eval_fin(obj, tag):
        tmp = f"{SCRATCH}/_tmp_fin2_{tag}.pt"
        torch.save(obj, tmp)
        with torch.no_grad():
            edits.graft(model, tmp)
        try:
            cur = {sn: summarize(srows, eval_logits(srows, score_tail(model, fin_tails[sn])), {"unt": ref_unt_f[sn]})
                   for sn, srows in FIN_SPLITS.items()}
        finally:
            with torch.no_grad():
                edits.ungraft(model, tmp)
            os.remove(tmp)
        print(f"  [Fin0 {tag}] dev={cur['fin_dev_1000']['acc']*100:.1f}% test={cur['fin_test_1000']['acc']*100:.1f}% "
              f"ood={cur['clinc_fin_600']['acc']*100:.1f}% air_ret={cur['airline_ret_300']['acc']*100:.1f}% "
              f"unseen={cur['unseen_300']['vs_unt']['changed']*100:.1f}% ece={cur['fin_dev_1000']['ece']:.3f}", flush=True)
        return cur

    if "finance_clean" not in p2:
        fc_res = {"untouched": {sn: summarize(FIN_SPLITS[sn], ref_unt_f[sn], {}) for sn in FIN_SPLITS}}
        for mname in ("one_block_mse_5k", "distill_1block_5k", "cascade_safe", "cascade_bal"):
            fc_res[mname] = {}
            for sd in (0, 1, 2):
                if mname == "one_block_mse_5k":
                    G, U, Dn = graft.fit(X12_f, D12_f[y_fin], Xneg_f, 64, lam=10.0, steps=3000, device=model.device,
                                         batch=4096, wd=0.0, gate_reg=0.0, bias_init=0.0, seed=sd, log=lambda _: None)
                    obj = _pack_1b(12, mlp12, idx_f64, G, U, Dn)
                elif mname == "distill_1block_5k":
                    G, U, Dn = graft.fit(X12_f, D12_f[y_fin], Xneg_f, 64, lam=10.0, steps=3000, device=model.device,
                                         batch=4096, wd=1e-2, gate_reg=0.05, bias_init=1.0, subspace=D12_f, loss="ce",
                                         labels_y=y_fin, distill=True, distill_temp=0.35, distill_C=0.05, seed=sd, log=lambda _: None)
                    obj = _pack_1b(12, mlp12, idx_f64, G, U, Dn)
                else:
                    th_q, ds = (0.05, 1.08) if mname == "cascade_safe" else (0.01, 1.35)
                    obj = graft.cascade(model, fmt, labels_fin, X12_f, y_fin, Xneg_f, Xh12_f, D13_f, 12, seen_next_f, held_fin[:32],
                                        theta=None, theta_q=th_q, theta_margin=0.8 if th_q == 0.05 else 1.5,
                                        alpha_g=3.5, C=0.02, rho=0.04, rho_g=0.20, tau=0.10, dose=ds,
                                        n_dec=128, steps=3000, cancel_scratch=True, seed=sd, log=lambda _: None)
                fc_res[mname][f"seed_{sd}"] = _eval_fin(obj, f"{mname}_s{sd}")
                if mname == "distill_1block_5k" and sd == 0:
                    fc_res[mname]["seed_0_theta_note"] = "64n"
                elif mname.startswith("cascade"):
                    fc_res[mname][f"seed_{sd}"]["theta"] = obj["meta"]["theta"]
        p2["finance_clean"] = fc_res
        save_res(res)

    # CO-RESIDENT DISJOINT MULTI-SKILL COMPOSITION: Airline (64n) + Finance (64n) in strictly disjoint block-12 slots!
    if "coresident_composition" not in p2:
        print("Running Co-Resident Disjoint Multi-Skill Composition (Airline 64n + Finance 64n = 128n in block 12)...", flush=True)
        set_air = set(idx12.tolist())
        # Pick 64 lowest-energy Finance slots strictly disjoint from Airline's 64 slots!
        idx_fin_disjoint = torch.tensor([i for i in idx_f_all.tolist() if i not in set_air][:64], dtype=torch.long)
        assert len(idx_fin_disjoint) == 64 and not (set(idx_fin_disjoint.tolist()) & set_air)

        Gf_d0, Uf_d0, Dnf_d0 = graft.fit(X12_f, D12_f[y_fin], Xneg_f, 64, lam=10.0, steps=3000, device=model.device,
                                         batch=4096, wd=1e-2, gate_reg=0.05, bias_init=1.0, subspace=D12_f, loss="ce",
                                         labels_y=y_fin, distill=True, distill_temp=0.35, distill_C=0.05, seed=0, log=lambda _: None)
        obj_air = _pack_1b(12, mlp12, idx12, G_d0, U_d0, Dn_d0)
        obj_fin = _pack_1b(12, mlp12, idx_fin_disjoint, Gf_d0, Uf_d0, Dnf_d0)
        p_air, p_fin = f"{SCRATCH}/_tmp_comp_air.pt", f"{SCRATCH}/_tmp_comp_fin.pt"
        torch.save(obj_air, p_air)
        torch.save(obj_fin, p_fin)

        comp = {"n_air": 64, "n_fin": 64, "overlap_slots": 0, "total_weights_pct": round(128 * 3 * 1024 / 752_393_000 * 100, 4)}
        # 1) Airline only
        with torch.no_grad():
            edits.graft(model, p_air)
        w_air_snap = mlp12.gate_proj.weight.detach().cpu().clone()
        comp["airline_only"] = {
            "air_test_2180": summarize(test_2180, eval_logits(test_2180, score_tail(model, tails["test_2180"])), {"unt": ref_unt["test_2180"]}),
            "air_ood_708": summarize(clinc_dev_rows, eval_logits(clinc_dev_rows, score_tail(model, tails["clinc_dev_708"])), {"unt": ref_unt["clinc_dev_708"]}),
            "fin_test_1000": summarize(te_rows, eval_logits(te_rows, score_tail(model, fin_tails["fin_test_1000"])), {"unt": ref_unt_f["fin_test_1000"]}),
            "fin_ood_600": summarize(clinc_fin[:600], eval_logits(clinc_fin[:600], score_tail(model, fin_tails["clinc_fin_600"])), {"unt": ref_unt_f["clinc_fin_600"]}),
            "unseen_300": summarize(unseen_fam, eval_logits(unseen_fam, score_tail(model, tails["unseen_300"])), {"unt": ref_unt["unseen_300"]}),
        }
        # 2) Paste Finance on top (BOTH active simultaneously in disjoint slots!)
        with torch.no_grad():
            edits.graft(model, p_fin)
        comp["both_coresident"] = {
            "air_test_2180": summarize(test_2180, eval_logits(test_2180, score_tail(model, tails["test_2180"])), {"unt": ref_unt["test_2180"]}),
            "air_ood_708": summarize(clinc_dev_rows, eval_logits(clinc_dev_rows, score_tail(model, tails["clinc_dev_708"])), {"unt": ref_unt["clinc_dev_708"]}),
            "fin_test_1000": summarize(te_rows, eval_logits(te_rows, score_tail(model, fin_tails["fin_test_1000"])), {"unt": ref_unt_f["fin_test_1000"]}),
            "fin_ood_600": summarize(clinc_fin[:600], eval_logits(clinc_fin[:600], score_tail(model, fin_tails["clinc_fin_600"])), {"unt": ref_unt_f["clinc_fin_600"]}),
            "unseen_300": summarize(unseen_fam, eval_logits(unseen_fam, score_tail(model, tails["unseen_300"])), {"unt": ref_unt["unseen_300"]}),
        }
        # 3) Bit-exact independent unlearning of Finance only!
        with torch.no_grad():
            edits.ungraft(model, p_fin)
        max_w_diff = float((mlp12.gate_proj.weight.detach().cpu() - w_air_snap).abs().max())
        with torch.no_grad():
            edits.ungraft(model, p_air)
        os.remove(p_air); os.remove(p_fin)
        comp["unlearn_finance_max_weight_diff"] = max_w_diff
        p2["coresident_composition"] = comp
        print(f"  [Co-resident 64+64] air_test={comp['both_coresident']['air_test_2180']['acc']*100:.1f}% "
              f"air_ood={comp['both_coresident']['air_ood_708']['acc']*100:.1f}% "
              f"fin_test={comp['both_coresident']['fin_test_1000']['acc']*100:.1f}% "
              f"fin_ood={comp['both_coresident']['fin_ood_600']['acc']*100:.1f}% "
              f"unseen_chg={comp['both_coresident']['unseen_300']['vs_unt']['changed']*100:.1f}% "
              f"bit_exact_unlearn_diff={max_w_diff}", flush=True)
        save_res(res)

    model = tails = fin_tails = None
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def run_part3_qwen_mse_and_smollm2(res):
    # 3a. Public Qwen3.5-0.8B 3-seed 1-block MSE (M5)
    fmt = "A: {history}\nB: {utterance}"
    train_all = data.load(f"{RUN}/train.jsonl")
    dev_all = data.load(f"{RUN}/dev.jsonl")
    test_all = data.load(f"{RUN}/test.jsonl")
    novel_dev = data.load(f"{RUN}/novel_dev.jsonl")
    novel_seal = data.load(f"{RUN}/novel_seal.jsonl")
    unseen_fam = data.load(f"{LAB}/runs/skill/unseen_measure.jsonl")
    pool_p = data.load(f"{LAB}/runs/skill/pool2_rows.jsonl")[:250]
    fast_all = data.load(f"{LAB}/data/fastfood.jsonl")[:150]
    every = train_all + dev_all + test_all + novel_dev + novel_seal
    byid = {r["id"]: r for r in every}
    labels = sorted(train_all[0]["options"])
    r19 = json.load(open(f"{CF}/h119/h119_rows.json"))
    r22 = json.load(open(f"{CF}/h122/h122_rows.json"))

    if "qwen35_1b_mse_3seed" not in res:
        print("\n=== PART 3a: Public Qwen3.5-0.8B 3-Seed 1-Block MSE (M5) ===", flush=True)
        model = capture.Model(QWEN_PATH, QWEN_REV, layers=[12], dtype="bfloat16")
        mps_gdn.install()
        SPLITS = {
            "dev_2242": [byid[i] for i in r19["airline dev"]["ids"]],
            "clinc_dev_708": [byid[i] for i in r19["far wordings (CLINC, six shared intents)"]["ids"]],
            "unseen_300": unseen_fam,
            "test_2180": [byid[i] for i in r22["test, half A"]["ids"]],
            "novel_seal_192": [byid[i] for i in r22["sealed far set"]["ids"]],
        }
        tails = {sn: write.Tail(model, srows, fmt, 12) for sn, srows in SPLITS.items()}
        mps_gdn.fuse_model(_SubBB(model.backbone.layers[14:]))
        ref_unt = {sn: eval_logits(srows, score_tail(model, tails[sn])) for sn, srows in SPLITS.items()}
        g125 = torch.load(f"{CF}/h125/h125_grafts.pt", map_location="cpu", weights_only=False)
        idx12 = g125["neurons"]
        mlp12 = model.backbone.layers[12].mlp
        q_mse = {}
        for sd in (0, 1, 2):
            G12, U12, Dn12 = g125[f"graft, seed {sd}"]
            obj = {"block": 12, "neurons": idx12, "gate": G12, "up": U12, "down": Dn12,
                   "was": edits.rows_sha(mlp12, idx12),
                   "old": [mlp12.gate_proj.weight[idx12].detach().cpu(), mlp12.up_proj.weight[idx12].detach().cpu(), mlp12.down_proj.weight[:, idx12].detach().cpu()]}
            tmp = f"{SCRATCH}/_tmp_q1b_s{sd}.pt"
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
            q_mse[f"seed_{sd}"] = cur
            print(f"  [Qwen3.5 1b_mse s{sd}] dev={cur['dev_2242']['acc']*100:.1f}% test={cur['test_2180']['acc']*100:.1f}% "
                  f"ood={cur['clinc_dev_708']['acc']*100:.1f}% unseen={cur['unseen_300']['vs_unt']['changed']*100:.1f}%", flush=True)
        res["qwen35_1b_mse_3seed"] = q_mse
        save_res(res)
        model = tails = None
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    # 3b. Cross-Architecture: Standard Full-Attention Llama-family SmolLM2-360M-Instruct (M6)
    if "smollm2_360m_airline" not in res:
        print("\n=== PART 3b: Cross-Architecture Full-Attention Llama-Family SmolLM2-360M-Instruct (M6) ===", flush=True)
        model = capture.Model(SMOL_PATH, SMOL_REV, layers=[16], dtype="bfloat16", chat_template="own")
        n_layers = len(model.backbone.layers)
        blk = n_layers // 2  # block 16 of 32
        d_model = model.backbone.layers[blk].mlp.down_proj.out_features
        total_params = sum(p.numel() for p in model.backbone.parameters())
        print(f"Loaded {SMOL_PATH} ({n_layers} full-attn Llama SwiGLU blocks, d={d_model}, params={total_params:,}, target b{blk}->{blk+1})", flush=True)

        # Conversation-disjoint 5,000 train / 1,000 dev / 1,000 test / 708 OOD / 300 unseen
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

        t_s = time.time()
        D_b = write.vectors(model, small_s, fmt, model.backbone.layers[blk], labels, passes=8, cap=0.6, batch=16, log=lambda _: None).detach().cpu()
        D_n = write.vectors(model, small_s, fmt, model.backbone.layers[blk + 1], labels, passes=8, cap=0.6, batch=16, log=lambda _: None).detach().cpu()
        print(f"  SmolLM2 D{blk}/D{blk+1} done in {time.time()-t_s:.0f}s", flush=True)

        mlp_b, mlp_n = model.backbone.layers[blk].mlp, model.backbone.layers[blk + 1].mlp
        Xb, Xbo = graft.inputs(model, solve_s, fmt, mlp_b, others=2)
        Xhb, _ = graft.inputs(model, held_s, fmt, mlp_b, others=0)
        Xp, Xpo = graft.inputs(model, pool_p + fast_all, fmt, mlp_b, others=2)
        Xneg = torch.cat([Xp, Xbo, Xpo])
        seen_n, _ = graft.inputs(model, held_s[:200] + pool_p[:200], fmt, mlp_n, others=0)

        SPLITS_S = {
            "dev_1000": [byid[i] for i in r19["airline dev"]["ids"]][:1000],
            "test_1000": [byid[i] for i in r22["test, half A"]["ids"]][:1000],
            "clinc_dev_708": [byid[i] for i in r19["far wordings (CLINC, six shared intents)"]["ids"]],
            "unseen_300": unseen_fam,
        }
        tails_s = {sn: write.Tail(model, srows, fmt, blk) for sn, srows in SPLITS_S.items()}
        ref_unt_s = {sn: eval_logits(srows, score_tail(model, tails_s[sn])) for sn, srows in SPLITS_S.items()}
        idx_s, _ = graft.unused(mlp_b, torch.cat([Xb[:2000], Xneg[:8000]]), 64)

        smol_out = {
            "model": SMOL_PATH, "revision": SMOL_REV, "n_layers": n_layers, "d_model": d_model,
            "total_params": total_params, "block": blk,
            "untouched": {sn: summarize(SPLITS_S[sn], ref_unt_s[sn], {}) for sn in SPLITS_S},
        }
        # BoW on exact same 5,000 rows
        bow_s = {}
        for sn in ("dev_1000", "test_1000", "clinc_dev_708"):
            preds = bag_of_words(solve_s, SPLITS_S[sn])
            hit = np.array([p == r["gold"] for p, r in zip(preds, SPLITS_S[sn])], float)
            bow_s[sn] = {"n": len(SPLITS_S[sn]), "acc": round(float(hit.mean()), 4), "acc_ci": group_ci(hit, [r["group_id"] for r in SPLITS_S[sn]])}
        smol_out["bow_5k"] = bow_s

        def _eval_s(obj, tag):
            tmp = f"{SCRATCH}/_tmp_smol_{tag}.pt"
            torch.save(obj, tmp)
            with torch.no_grad():
                edits.graft(model, tmp)
            try:
                cur = {sn: summarize(srows, eval_logits(srows, score_tail(model, tails_s[sn])), {"unt": ref_unt_s[sn]})
                       for sn, srows in SPLITS_S.items()}
            finally:
                with torch.no_grad():
                    edits.ungraft(model, tmp)
                os.remove(tmp)
            print(f"  [SmolLM2 {tag}] dev={cur['dev_1000']['acc']*100:.1f}% test={cur['test_1000']['acc']*100:.1f}% "
                  f"ood={cur['clinc_dev_708']['acc']*100:.1f}% unseen={cur['unseen_300']['vs_unt']['changed']*100:.1f}% "
                  f"ece={cur['dev_1000']['ece']:.3f}", flush=True)
            return cur

        for mname in ("one_block_mse_5k", "distill_1block_5k", "cascade_safe", "cascade_bal"):
            smol_out[mname] = {}
            for sd in (0, 1, 2):
                if mname == "one_block_mse_5k":
                    G, U, Dn = graft.fit(Xb, D_b[y_s], Xneg, 64, lam=10.0, steps=3000, device=model.device,
                                         batch=4096, wd=0.0, gate_reg=0.0, bias_init=0.0, seed=sd, log=lambda _: None)
                    obj = {"block": blk, "neurons": idx_s, "gate": G, "up": U, "down": Dn, "was": edits.rows_sha(mlp_b, idx_s),
                           "old": [mlp_b.gate_proj.weight[idx_s].detach().cpu(), mlp_b.up_proj.weight[idx_s].detach().cpu(), mlp_b.down_proj.weight[:, idx_s].detach().cpu()]}
                elif mname == "distill_1block_5k":
                    G, U, Dn = graft.fit(Xb, D_b[y_s], Xneg, 64, lam=10.0, steps=3000, device=model.device,
                                         batch=4096, wd=1e-2, gate_reg=0.05, bias_init=1.0, subspace=D_b, loss="ce",
                                         labels_y=y_s, distill=True, distill_temp=0.35, distill_C=0.05, seed=sd, log=lambda _: None)
                    obj = {"block": blk, "neurons": idx_s, "gate": G, "up": U, "down": Dn, "was": edits.rows_sha(mlp_b, idx_s),
                           "old": [mlp_b.gate_proj.weight[idx_s].detach().cpu(), mlp_b.up_proj.weight[idx_s].detach().cpu(), mlp_b.down_proj.weight[:, idx_s].detach().cpu()]}
                else:
                    th_q, ds = (0.05, 1.08) if mname == "cascade_safe" else (0.01, 1.35)
                    obj = graft.cascade(model, fmt, labels, Xb, y_s, Xneg, Xhb, D_n, blk, seen_n, held_s[:32],
                                        theta=None, theta_q=th_q, theta_margin=0.8 if th_q == 0.05 else 1.5,
                                        alpha_g=3.5, C=0.02, rho=0.04, rho_g=0.20, tau=0.10, dose=ds,
                                        n_dec=128, steps=3000, cancel_scratch=True, seed=sd, log=lambda _: None)
                smol_out[mname][f"seed_{sd}"] = _eval_s(obj, f"{mname}_s{sd}")
                if mname.startswith("cascade"):
                    smol_out[mname][f"seed_{sd}"]["theta"] = obj["meta"]["theta"]
        res["smollm2_360m_airline"] = smol_out
        save_res(res)


def main():
    t0 = time.time()
    res = json.load(open(OUT_JSON)) if os.path.exists(OUT_JSON) else {}
    run_part1_and_part2(res)
    run_part3_qwen_mse_and_smollm2(res)
    res["total_seconds"] = round(time.time() - t0, 1)
    save_res(res)
    print(f"\nALL ROUND-2 FIXES COMPLETE in {res['total_seconds']}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
