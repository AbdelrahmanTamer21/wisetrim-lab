"""Round-3 Accept Push Experiments — closes EVERY scientific/ablation/bug item from Blind Review Round 3:
1. Decision-0.8B (OneJev):
   (a) Disentangled Distill-Graft regularization ablations: bias_init-only, gate_reg-only, wd-only (Table 2).
   (b) 3-seed scalar temperature scaling on Distill-Graft (b12) with full ECE + automation impact.
   (c) Fixed true-nullspace (`eigh`, full-rank `seen_next` with m > 2d) + scale-normalized Cascade (3 seeds + cancel=False + random E + full residual-stream scratch norm check).
2. 3-Seed, 3-Skill Co-Resident Disjoint Multi-Skill Composition in block 12:
   Airline (64n) + Finance (64n) + FastFood (64n) = 192 strictly disjoint slots (0.078% weights),
   evaluating EVERY individual skill on its actual disjoint slots across ALL splits, 2-skill & 3-skill co-resident,
   and verifying bit-exact independent unlearning (max|ΔW|=0.0) across gate_proj, up_proj, AND down_proj!
3. Qwen/Qwen2.5-1.5B-Instruct (28L full-attention SwiGLU, 1.54B):
   Manual steering ceilings (D14, D15) + full-rank seen_next (`m > 2d`) + fixed true-nullspace scale-normalized Cascade (3 seeds) + M/Z diagnostics.
4. Non-Qwen Model Family Validation (`unsloth/Llama-3.2-1B-Instruct`, 16L full-attention Llama-3 SwiGLU, 1.24B, fallback `HuggingFaceTB/SmolLM2-1.7B-Instruct`):
   Untouched, BoW, manual steering ceiling, 3-seed 1-block MSE, 3-seed Distill-Graft, 3-seed Fixed Cascade-Safe/Bal on MultiDoGO Airline + CLINC OOD + unseen_300.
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
Q25_PATH = "Qwen/Qwen2.5-1.5B-Instruct"
OUT_JSON = f"{SCRATCH}/paper_fixes_r3.json"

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


def eval_logits(rows, logits_list, T=1.0):
    pick, conf, hit = [], [], []
    for r, lg in zip(rows, logits_list):
        lg = lg.float() / float(T)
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


def manual_steering_ceiling(model, tail, rows, labels, D, tail_blk, hook_blk, max_rows=300):
    """Evaluate manual full-amplitude steering injection at block `hook_blk` (oracle label vector)."""
    lyr = model.backbone.layers[hook_blk]
    D_cpu = D.float().cpu()
    lbl_idx = [labels.index(r["gold"]) for r in rows]
    correct = 0
    total = 0
    if getattr(tail, "_batches", None) is not None:
        for grp, lens, h_cpu, pe_cpu in tail._batches:
            inj = torch.stack([D_cpu[lbl_idx[i]] for i in grp])
            def _hk(m, inp, out, _lens=lens, _inj=inj):
                t = out[0] if isinstance(out, tuple) else out
                t = t.clone()
                for bi, L in enumerate(_lens):
                    t[bi, L - 1] = t[bi, L - 1] + _inj[bi].to(t.dtype).to(t.device)
                return (t,) + out[1:] if isinstance(out, tuple) else t
            hk = lyr.register_forward_hook(_hk)
            try:
                with torch.inference_mode():
                    h = h_cpu.to(model.device)
                    pe = tuple(x.to(model.device) for x in pe_cpu) if pe_cpu is not None else None
                    for l in model.backbone.layers[tail_blk:]:
                        o = l(h, position_embeddings=pe) if pe is not None else l(h)
                        h = o[0] if isinstance(o, tuple) else o
                    h = model.backbone.norm(h)
                    for bi, i in enumerate(grp):
                        r = rows[i]
                        lg = write._slot_logits(model, h[bi, lens[bi] - 1], len(r["options"])).float().cpu()
                        if r["options"][int(lg.argmax())] == r["gold"]:
                            correct += 1
                        total += 1
            finally:
                hk.remove()
            if total >= max_rows:
                break
    else:
        for i in range(min(max_rows, len(rows))):
            r = rows[i]
            inj = D_cpu[lbl_idx[i]]
            def _hk1(m, inp, out, _inj=inj):
                t = out[0] if isinstance(out, tuple) else out
                t = t.clone()
                t[:, -1, :] = t[:, -1, :] + _inj.to(t.dtype).to(t.device)
                return (t,) + out[1:] if isinstance(out, tuple) else t
            hk = lyr.register_forward_hook(_hk1)
            try:
                with torch.inference_mode():
                    args, kw = write._to(tail._ensure_single(model, i), model.device)
                    h, rest = (args[0], args[1:]) if args else (kw.pop("hidden_states"), ())
                    for l in model.backbone.layers[tail_blk:]:
                        o = l(h, *rest, **kw)
                        h = o[0] if isinstance(o, tuple) else o
                    h = model.backbone.norm(h)
                    lg = write._slot_logits(model, h[0, -1], len(r["options"])).float().cpu()
                    if r["options"][int(lg.argmax())] == r["gold"]:
                        correct += 1
                    total += 1
            finally:
                hk.remove()
    return round(100.0 * correct / max(1, total), 1)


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


def pack_1b(blk, mlp, idx, G, U, Dn):
    return {
        "block": blk, "neurons": idx, "gate": G, "up": U, "down": Dn, "was": edits.rows_sha(mlp, idx),
        "old": [mlp.gate_proj.weight[idx].detach().cpu().clone(),
                mlp.up_proj.weight[idx].detach().cpu().clone(),
                mlp.down_proj.weight[:, idx].detach().cpu().clone()],
    }


def run_part1_and_part2_onejev(res):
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
    pool_p = data.load(f"{LAB}/runs/skill/pool2_rows.jsonl")
    fin_all = data.load(f"{LAB}/data/finance.jsonl")
    fast_all = data.load(f"{LAB}/data/fastfood.jsonl")

    every = train_all + dev_all + test_all + novel_dev + novel_seal
    byid = {r["id"]: r for r in every}
    labels = sorted(train_all[0]["options"])

    tab12 = torch.load(f"{CF}/h113/h113_table.pt", map_location="cpu", weights_only=False)
    r19 = json.load(open(f"{CF}/h119/h119_rows.json"))
    r22 = json.load(open(f"{CF}/h122/h122_rows.json"))
    D12 = tab12["D"].float()
    d13_obj = torch.load(f"{SCRATCH}/onejev_D13.pt", map_location="cpu", weights_only=False)
    D13 = (d13_obj["D13"] if "D13" in d13_obj else d13_obj["D"]).float()

    X12 = tab12["X"].float()
    Xh12 = tab12["Xh"].float()
    Xneg12 = torch.cat([tab12["Xp"].float(), tab12["Xo"].float(), tab12["Xpo"].float()])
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
    ref_unt = {sn: eval_logits(srows, score_tail(model, tails[sn])) for sn, srows in EVAL_SPLITS.items()}
    mlp12 = model.backbone.layers[12].mlp
    mlp13 = model.backbone.layers[13].mlp
    idx12, _ = graft.unused(mlp12, torch.cat([X12[:2000], Xneg12[:8000]]), 64)

    def _eval_obj(obj, tag, T=1.0):
        tmp = f"{SCRATCH}/_tmp_r3_{tag}.pt"
        torch.save(obj, tmp)
        with torch.no_grad():
            edits.graft(model, tmp)
        try:
            lg_map = {sn: score_tail(model, tails[sn]) for sn in EVAL_SPLITS}
            res_map = {sn: eval_logits(EVAL_SPLITS[sn], lg_map[sn], T=T) for sn in EVAL_SPLITS}
            cur = {sn: summarize(EVAL_SPLITS[sn], res_map[sn], {"unt": ref_unt[sn]}) for sn in EVAL_SPLITS}
            cur["automation"] = automation_line(dev_rows, res_map["dev_2242"], res_map["clinc_dev_708"])
        finally:
            with torch.no_grad():
                edits.ungraft(model, tmp)
            os.remove(tmp)
        print(f"  [{tag}] dev={cur['dev_2242']['acc']*100:.1f}% test={cur['test_2180']['acc']*100:.1f}% "
              f"ood={cur['clinc_dev_708']['acc']*100:.1f}% seal={cur['novel_seal_192']['acc']*100:.1f}% "
              f"fmt5/6={cur['fmt5_400']['acc']*100:.1f}/{cur['fmt6_400']['acc']*100:.1f} "
              f"unseen={cur['unseen_300']['vs_unt']['changed']*100:.1f}%({cur['unseen_300']['vs_unt']['r2w']*100:.1f}%) "
              f"ece={cur['dev_2242']['ece']:.3f}/{cur['clinc_dev_708']['ece']:.3f}", flush=True)
        return cur, lg_map

    p1 = res.setdefault("part1_onejev", {})

    # 1a. Disentangled regularization ablations (Table 2, seed 0)
    if "disentangled_reg_ablations" not in p1:
        print("=== PART 1a: Disentangled Regularization Ablations (bias_init, gate_reg, wd) ===", flush=True)
        d_abl = {}
        configs = {
            "qr_ce_bias_only": dict(wd=0.0, gate_reg=0.0, bias_init=1.0, distill=False),
            "qr_ce_gatereg_only": dict(wd=0.0, gate_reg=0.05, bias_init=0.0, distill=False),
            "qr_ce_wd_only": dict(wd=1e-2, gate_reg=0.0, bias_init=0.0, distill=False),
        }
        for name, kw in configs.items():
            G, U, Dn = graft.fit(X12, D12[y_solve], Xneg12, 64, lam=10.0, steps=3000, device=model.device,
                                 batch=4096, subspace=D12, loss="ce", labels_y=y_solve,
                                 distill_temp=0.35, distill_C=0.05, seed=0, log=lambda _: None, **kw)
            d_abl[name], _ = _eval_obj(pack_1b(12, mlp12, idx12, G, U, Dn), name)
        p1["disentangled_reg_ablations"] = d_abl
        save_res(res)

    # 1b. 3-Seed Scalar Temperature Scaling on Distill-Graft (b12)
    if "distill_b12_temp_3seed" not in p1:
        print("\n=== PART 1b: 3-Seed Temperature Scaling on Distill-Graft (b12) ===", flush=True)
        ts_out = {}
        for sd in (0, 1, 2):
            G, U, Dn = graft.fit(X12, D12[y_solve], Xneg12, 64, lam=10.0, steps=3000, device=model.device,
                                 batch=4096, wd=1e-2, gate_reg=0.05, bias_init=1.0, subspace=D12, loss="ce",
                                 labels_y=y_solve, distill=True, distill_temp=0.35, distill_C=0.05, seed=sd, log=lambda _: None)
            unscaled, lg_map = _eval_obj(pack_1b(12, mlp12, idx12, G, U, Dn), f"distill_b12_s{sd}")
            # Fit 1-param scalar temperature T minimizing NLL on dev_2242
            dev_lg = torch.stack(lg_map["dev_2242"])
            dev_y = torch.tensor([r["options"].index(r["gold"]) for r in dev_rows])
            best_T, best_nll = 1.0, 1e9
            for T_cand in np.linspace(0.5, 2.0, 151):
                nll = float(F.cross_entropy(dev_lg / float(T_cand), dev_y))
                if nll < best_nll:
                    best_nll, best_T = nll, float(T_cand)
            s_dev = eval_logits(dev_rows, lg_map["dev_2242"], T=best_T)
            s_test = eval_logits(test_2180, lg_map["test_2180"], T=best_T)
            s_ood = eval_logits(clinc_dev_rows, lg_map["clinc_dev_708"], T=best_T)
            s_seal = eval_logits(seal_far_192, lg_map["novel_seal_192"], T=best_T)
            s_auto = automation_line(dev_rows, s_dev, s_ood)
            ts_out[f"seed_{sd}"] = {
                "T": round(best_T, 3),
                "unscaled": {
                    "dev_ece": unscaled["dev_2242"]["ece"], "test_ece": unscaled["test_2180"]["ece"],
                    "ood_ece": unscaled["clinc_dev_708"]["ece"], "seal_ece": unscaled["novel_seal_192"]["ece"],
                    "automation": unscaled["automation"],
                },
                "scaled": {
                    "dev_ece": s_dev["ece"], "test_ece": s_test["ece"],
                    "ood_ece": s_ood["ece"], "seal_ece": s_seal["ece"],
                    "automation": s_auto,
                },
            }
            print(f"  [temp s{sd}] T={best_T:.3f} dev_ece={unscaled['dev_2242']['ece']:.3f}->{s_dev['ece']:.3f} "
                  f"test_ece={unscaled['test_2180']['ece']:.3f}->{s_test['ece']:.3f} "
                  f"ood_ece={unscaled['clinc_dev_708']['ece']:.3f}->{s_ood['ece']:.3f} "
                  f"auto={unscaled['automation']['dev_auto']}->{s_auto['dev_auto']}", flush=True)
        p1["distill_b12_temp_3seed"] = ts_out
        save_res(res)

    # 1c. Fixed True-Nullspace (`eigh`, full-rank m=2000 > d=1024) + Scale-Normalized Cascade on OneJev!
    if "fixed_cascade_onejev" not in p1:
        print("\n=== PART 1c: Fixed True-Nullspace (m=2000 > d=1024) Scale-Normalized Cascade on OneJev ===", flush=True)
        fit_id_set = set(tab12["ids"])
        held_tr = [r for r in train_all if r["id"] not in fit_id_set][:300]
        # Full-rank seen_next: 400 prompts * (1 + 4) = 2,000 rows > d=1,024!
        sn_a, sn_o = graft.inputs(model, held_tr[:200] + pool_p[:200], fmt, mlp13, others=4)
        seen_next_full = torch.cat([sn_a, sn_o])
        print(f"  Full-rank seen_next_full={seen_next_full.shape} (m={len(seen_next_full)} > d={seen_next_full.shape[1]})", flush=True)

        fc_out = {"seen_next_n": len(seen_next_full), "cascade_safe": {}, "cascade_bal": {}}
        for mname, th, ds in [("cascade_safe", 2.0, 1.08), ("cascade_bal", 0.8, 1.35)]:
            for sd in (0, 1, 2):
                obj = graft.cascade(model, fmt, labels, X12, y_solve, Xneg12, Xh12, D13, 12, seen_next_full, held_tr[:32],
                                    theta=th, alpha_g=3.5, C=0.02, rho=0.04, rho_g=0.20, tau=0.10, dose=ds,
                                    n_dec=128, steps=3000, cancel_scratch=True, seed=sd, log=print if sd == 0 else (lambda _: None))
                cur, _ = _eval_obj(obj, f"fixed_{mname}_s{sd}")
                fc_out[mname][f"seed_{sd}"] = cur
                if mname == "cascade_safe" and sd == 0:
                    # Measure BOTH net MLP scratch write AND full post-block-13 residual stream scratch norm!
                    sn_f = seen_next_full.float()
                    _, V_eigh = torch.linalg.eigh(sn_f.T @ sn_f)
                    E = V_eigh[:, :len(labels) + 1].T.contiguous()
                    def _measure_cancel(c_obj):
                        tmp = f"{SCRATCH}/_tmp_r3_hk.pt"
                        torch.save(c_obj, tmp)
                        probe_sub = dev_rows[:64]
                        t_sub = write.Tail(model, probe_sub, fmt, 12)
                        def _cap_both():
                            m12, m13, h13_out = [], [], []
                            h1 = mlp12.register_forward_hook(lambda m, i, o: m12.append(o.detach().float().cpu()))
                            h2 = mlp13.register_forward_hook(lambda m, i, o: m13.append(o.detach().float().cpu()))
                            h3 = model.backbone.layers[13].register_forward_hook(lambda m, i, o: h13_out.append((o[0] if isinstance(o, tuple) else o).detach().float().cpu()))
                            try:
                                with torch.inference_mode():
                                    for grp, lens, h_cpu, pe_cpu in t_sub._batches:
                                        h = h_cpu.to(model.device)
                                        pe = tuple(x.to(model.device) for x in pe_cpu) if pe_cpu is not None else None
                                        for lyr in model.backbone.layers[12:14]:
                                            o = lyr(h, position_embeddings=pe) if pe is not None else lyr(h)
                                            h = o[0] if isinstance(o, tuple) else o
                                    f12 = torch.stack([x[bi, lens[bi] - 1] for (grp, lens, _, _), x in zip(t_sub._batches, m12) for bi in range(len(grp))])
                                    f13 = torch.stack([x[bi, lens[bi] - 1] for (grp, lens, _, _), x in zip(t_sub._batches, m13) for bi in range(len(grp))])
                                    fh13 = torch.stack([x[bi, lens[bi] - 1] for (grp, lens, _, _), x in zip(t_sub._batches, h13_out) for bi in range(len(grp))])
                                    return f12, f13, fh13
                            finally:
                                h1.remove(); h2.remove(); h3.remove()
                        b12, b13, bh13 = _cap_both()
                        with torch.no_grad():
                            edits.graft(model, tmp)
                        try:
                            e12, e13, eh13 = _cap_both()
                        finally:
                            with torch.no_grad():
                                edits.ungraft(model, tmp)
                            os.remove(tmp)
                        d12 = (e12 - b12) @ E.T
                        d13 = (e13 - b13) @ E.T
                        dh13 = (eh13 - bh13) @ E.T
                        n12 = float(d12.norm(dim=-1).mean())
                        nnet = float((d12 + d13).norm(dim=-1).mean())
                        nh13 = float(dh13.norm(dim=-1).mean())
                        cos_opp = float((-d12 * d13).sum(-1).div((d12.norm(dim=-1) * d13.norm(dim=-1)).clamp(min=1e-6)).mean())
                        return {
                            "d12_norm": round(n12, 4), "net_mlp_norm": round(nnet, 4),
                            "net_mlp_drop_pct": round((1.0 - nnet / max(n12, 1e-6)) * 100, 1),
                            "post_b13_resid_norm": round(nh13, 4),
                            "post_b13_resid_drop_pct": round((1.0 - nh13 / max(n12, 1e-6)) * 100, 1),
                            "opposing_cos": round(cos_opp, 3),
                        }
                    fc_out["cancel_hooks_on"] = _measure_cancel(obj)
                    obj_nc = graft.cascade(model, fmt, labels, X12, y_solve, Xneg12, Xh12, D13, 12, seen_next_full, held_tr[:32],
                                           theta=2.0, alpha_g=3.5, C=0.02, rho=0.04, rho_g=0.20, tau=0.10, dose=1.08,
                                           n_dec=128, steps=3000, cancel_scratch=False, seed=0, log=lambda _: None)
                    fc_out["ablation_no_cancel"], _ = _eval_obj(obj_nc, "fixed_cascade_no_cancel")
                    fc_out["cancel_hooks_off"] = _measure_cancel(obj_nc)
                    # Random orthonormal E ablation
                    rng_e = torch.Generator().manual_seed(123)
                    Q_rand, _ = torch.linalg.qr(torch.randn(X12.shape[1], len(labels) + 1, generator=rng_e))
                    # Pass synthetic matrix whose nullspace is Q_rand by monkeypatching eigh? Easier: pass seen_rand = I - Q_rand Q_rand^T!
                    I_d = torch.eye(X12.shape[1])
                    seen_rand = I_d - Q_rand @ Q_rand.T  # exact bottom-(K+1) eigenvectors are Q_rand!
                    obj_re = graft.cascade(model, fmt, labels, X12, y_solve, Xneg12, Xh12, D13, 12, seen_rand, held_tr[:32],
                                           theta=2.0, alpha_g=3.5, C=0.02, rho=0.04, rho_g=0.20, tau=0.10, dose=1.08,
                                           n_dec=128, steps=3000, cancel_scratch=True, seed=0, log=lambda _: None)
                    fc_out["ablation_random_E"], _ = _eval_obj(obj_re, "fixed_cascade_random_E")
                    print(f"  [Cancel hooks ON]  {fc_out['cancel_hooks_on']}", flush=True)
                    print(f"  [Cancel hooks OFF] {fc_out['cancel_hooks_off']}", flush=True)
        p1["fixed_cascade_onejev"] = fc_out
        save_res(res)

    # 1d. Fixed True-Nullspace Cascade on Zero-Leakage MultiDoGO Finance (3 seeds)
    if "fixed_cascade_finance" not in p1:
        print("\n=== PART 1d: Fixed True-Nullspace (m=2000 > d=1024) Scale-Normalized Cascade on Finance ===", flush=True)
        labels_fin = sorted(fin_all[0]["options"])
        g_fin = sorted({r["group_id"] for r in fin_all})
        random.Random(42).shuffle(g_fin)
        tr_gf, dv_gf, te_gf = set(g_fin[:int(0.75 * len(g_fin))]), set(g_fin[int(0.75 * len(g_fin)):int(0.875 * len(g_fin))]), set(g_fin[int(0.875 * len(g_fin)):])
        tr_fin = [r for r in fin_all if r["group_id"] in tr_gf]
        dv_fin = [r for r in fin_all if r["group_id"] in dv_gf][:1000]
        te_fin = [r for r in fin_all if r["group_id"] in te_gf][:1000]
        random.Random(42).shuffle(tr_fin)
        solve_fin = tr_fin[:5000]
        held_fin = tr_fin[5000:5300]
        y_fin = torch.tensor([labels_fin.index(r["gold"]) for r in solve_fin])
        fc = torch.load(f"{SCRATCH}/finance_D_X_cache.pt", map_location="cpu", weights_only=False)
        D12_f, D13_f, X12_f, Xh12_f = fc["D12"].float(), fc["D13"].float(), fc["X12"].float(), fc["Xh12"].float()
        X12_f_o = graft.inputs(model, solve_fin, fmt, mlp12, others=2)[1]
        fast_tr_neg = [r for r in fast_all if r["id"] not in {x["id"] for x in ret0_dev + ret0_seal}][:150]
        Xp_f, Xpo_f = graft.inputs(model, pool_p[:300] + fast_tr_neg + train_all[:200], fmt, mlp12, others=2)
        Xneg_f = torch.cat([Xp_f, X12_f_o, Xpo_f])
        sn_fa, sn_fo = graft.inputs(model, held_fin[:200] + pool_p[:200], fmt, mlp13, others=4)
        seen_next_f_full = torch.cat([sn_fa, sn_fo])
        FIN_S = {"fin_dev_1000": dv_fin, "fin_test_1000": te_fin, "clinc_fin_600": clinc_fin[:600], "unseen_300": unseen_fam, "airline_ret_300": dev_all[:300]}
        ftails = {sn: write.Tail(model, sr, fmt, 12) for sn, sr in FIN_S.items()}
        funt = {sn: eval_logits(sr, score_tail(model, ftails[sn])) for sn, sr in FIN_S.items()}
        fcf = {"seen_next_n": len(seen_next_f_full), "cascade_safe": {}, "cascade_bal": {}}
        for mname, th_q, th_m, ds in [("cascade_safe", 0.05, 0.8, 1.08), ("cascade_bal", 0.01, 1.5, 1.35)]:
            for sd in (0, 1, 2):
                obj = graft.cascade(model, fmt, labels_fin, X12_f, y_fin, Xneg_f, Xh12_f, D13_f, 12, seen_next_f_full, held_fin[:32],
                                    theta=None, theta_q=th_q, theta_margin=th_m, alpha_g=3.5, C=0.02, rho=0.04, rho_g=0.20,
                                    tau=0.10, dose=ds, n_dec=128, steps=3000, cancel_scratch=True, seed=sd, log=print if sd == 0 else (lambda _: None))
                tmp = f"{SCRATCH}/_tmp_r3_fin_{mname}_{sd}.pt"
                torch.save(obj, tmp)
                with torch.no_grad():
                    edits.graft(model, tmp)
                try:
                    cur = {sn: summarize(sr, eval_logits(sr, score_tail(model, ftails[sn])), {"unt": funt[sn]}) for sn, sr in FIN_S.items()}
                    cur["theta"] = obj["meta"]["theta"]
                finally:
                    with torch.no_grad():
                        edits.ungraft(model, tmp)
                    os.remove(tmp)
                fcf[mname][f"seed_{sd}"] = cur
                print(f"  [Fin fixed {mname} s{sd}] dev={cur['fin_dev_1000']['acc']*100:.1f}% test={cur['fin_test_1000']['acc']*100:.1f}% "
                      f"ood={cur['clinc_fin_600']['acc']*100:.1f}% air_ret={cur['airline_ret_300']['acc']*100:.1f}% "
                      f"unseen={cur['unseen_300']['vs_unt']['changed']*100:.1f}%({cur['unseen_300']['vs_unt']['r2w']*100:.1f}%)", flush=True)
        p1["fixed_cascade_finance"] = fcf
        del ftails
        save_res(res)

    # =========================================================================
    # PART 2: 3-SEED, 3-SKILL CO-RESIDENT DISJOINT COMPOSITION (Airline + Finance + FastFood = 192n, 0.078%!)
    # =========================================================================
    if "part2_3skill_compose_3seed" not in res:
        print("\n=== PART 2: 3-Seed, 3-Skill Co-Resident Disjoint Multi-Skill Composition (192 slots = 0.078%) ===", flush=True)
        # Finance splits (exact same seed-42 zero-leakage splits as r2)
        labels_fin = sorted(fin_all[0]["options"])
        g_fin = sorted({r["group_id"] for r in fin_all})
        random.Random(42).shuffle(g_fin)
        tr_gf, te_gf = set(g_fin[:int(0.75 * len(g_fin))]), set(g_fin[int(0.875 * len(g_fin)):])
        tr_fin = [r for r in fin_all if r["group_id"] in tr_gf]
        te_fin = [r for r in fin_all if r["group_id"] in te_gf][:1000]
        random.Random(42).shuffle(tr_fin)
        solve_fin = tr_fin[:5000]
        y_fin = torch.tensor([labels_fin.index(r["gold"]) for r in solve_fin])

        fc = torch.load(f"{SCRATCH}/finance_D_X_cache.pt", map_location="cpu", weights_only=False)
        D12_f, X12_f = fc["D12"].float(), fc["X12"].float()
        X12_f_o = graft.inputs(model, solve_fin, fmt, mlp12, others=2)[1]
        ret_ff_ids = {r["id"] for r in (ret0_dev + ret0_seal)}
        fast_tr_neg = [r for r in fast_all if r["id"] not in ret_ff_ids][:150]
        Xp_f, Xpo_f = graft.inputs(model, pool_p[:300] + fast_tr_neg + train_all[:200], fmt, mlp12, others=2)
        Xneg_f = torch.cat([Xp_f, X12_f_o, Xpo_f])

        # FastFood splits (conversation-disjoint, ZERO overlap with ret0_dev / ret0_seal!)
        labels_ff = sorted(fast_all[0]["options"])
        ret_ff_groups = {r["group_id"] for r in (ret0_dev + ret0_seal)}
        ff_clean = [r for r in fast_all if r["group_id"] not in ret_ff_groups]
        g_ff = sorted({r["group_id"] for r in ff_clean})
        random.Random(42).shuffle(g_ff)
        tr_gff, te_gff = set(g_ff[:int(0.80 * len(g_ff))]), set(g_ff[int(0.80 * len(g_ff)):])
        tr_ff = [r for r in ff_clean if r["group_id"] in tr_gff]
        te_ff = [r for r in ff_clean if r["group_id"] in te_gff][:1000]
        random.Random(42).shuffle(tr_ff)
        solve_ff = tr_ff[:5000]
        y_ff = torch.tensor([labels_ff.index(r["gold"]) for r in solve_ff])
        by_lbl_ff = {l: [] for l in labels_ff}
        for r in tr_ff[5000:]:
            if len(by_lbl_ff[r["gold"]]) < 25:
                by_lbl_ff[r["gold"]].append(r)
        small_ff = [r for l in labels_ff for r in by_lbl_ff[l]]
        t_ff = time.time()
        D12_ff = write.vectors(model, small_ff, fmt, model.backbone.layers[12], labels_ff, passes=8, cap=0.6, batch=16, log=lambda _: None).detach().cpu().float()
        X12_ff, X12_ff_o = graft.inputs(model, solve_ff, fmt, mlp12, others=2)
        Xp_ff, Xpo_ff = graft.inputs(model, pool_p[:300] + train_all[:200] + tr_fin[:200], fmt, mlp12, others=2)
        Xneg_ff = torch.cat([Xp_ff, X12_ff_o, Xpo_ff])
        print(f"  FastFood ({len(labels_ff)} cls): D12={D12_ff.shape}, X12={X12_ff.shape}, Xneg={Xneg_ff.shape} in {time.time()-t_ff:.0f}s", flush=True)

        # Build tails for Finance + FastFood test splits (Airline & unseen already in `tails`)
        t_fin_test = write.Tail(model, te_fin, fmt, 12)
        t_fin_ood = write.Tail(model, clinc_fin[:600], fmt, 12)
        t_ff_test = write.Tail(model, te_ff, fmt, 12)

        COMP_SPLITS = {
            "air_test_2180": (test_2180, tails["test_2180"], ref_unt["test_2180"]),
            "air_ood_708": (clinc_dev_rows, tails["clinc_dev_708"], ref_unt["clinc_dev_708"]),
            "fin_test_1000": (te_fin, t_fin_test, eval_logits(te_fin, score_tail(model, t_fin_test))),
            "fin_ood_600": (clinc_fin[:600], t_fin_ood, eval_logits(clinc_fin[:600], score_tail(model, t_fin_ood))),
            "ff_test_1000": (te_ff, t_ff_test, eval_logits(te_ff, score_tail(model, t_ff_test))),
            "unseen_300": (unseen_fam, tails["unseen_300"], ref_unt["unseen_300"]),
        }

        # Pick 192 strictly disjoint lowest-energy slots across the 3 domains!
        idx_pool, _ = graft.unused(mlp12, torch.cat([X12[:1000], X12_f[:1000], X12_ff[:1000], Xneg12[:4000]]), 256)
        idx_air = idx12  # exact 64 Airline slots
        set_air = set(idx_air.tolist())
        idx_fin = torch.tensor([i for i in idx_pool.tolist() if i not in set_air][:64], dtype=torch.long)
        set_af = set_air | set(idx_fin.tolist())
        idx_ff = torch.tensor([i for i in idx_pool.tolist() if i not in set_af][:64], dtype=torch.long)
        assert len(set(idx_air.tolist()) & set(idx_fin.tolist())) == 0
        assert len(set(idx_air.tolist()) & set(idx_ff.tolist())) == 0
        assert len(set(idx_fin.tolist()) & set(idx_ff.tolist())) == 0

        def _eval_comp_state():
            return {sn: summarize(rows, eval_logits(rows, score_tail(model, tl)), {"unt": ref})
                    for sn, (rows, tl, ref) in COMP_SPLITS.items()}

        comp3 = {
            "n_air": 64, "n_fin": 64, "n_ff": 64, "n_ff_classes": len(labels_ff),
            "overlap_slots": 0, "weights_pct_2skill": round(128 * 3 * 1024 / 752_393_000 * 100, 4),
            "weights_pct_3skill": round(192 * 3 * 1024 / 752_393_000 * 100, 4),
            "untouched": {sn: summarize(rows, ref, {}) for sn, (rows, _, ref) in COMP_SPLITS.items()},
            "seeds": {},
        }
        for sd in (0, 1, 2):
            Ga, Ua, Dna = graft.fit(X12, D12[y_solve], Xneg12, 64, lam=10.0, steps=3000, device=model.device,
                                    batch=4096, wd=1e-2, gate_reg=0.05, bias_init=1.0, subspace=D12, loss="ce",
                                    labels_y=y_solve, distill=True, distill_temp=0.35, distill_C=0.05, seed=sd, log=lambda _: None)
            Gf, Uf, Dnf = graft.fit(X12_f, D12_f[y_fin], Xneg_f, 64, lam=10.0, steps=3000, device=model.device,
                                    batch=4096, wd=1e-2, gate_reg=0.05, bias_init=1.0, subspace=D12_f, loss="ce",
                                    labels_y=y_fin, distill=True, distill_temp=0.35, distill_C=0.05, seed=sd, log=lambda _: None)
            Gff, Uff, Dnff = graft.fit(X12_ff, D12_ff[y_ff], Xneg_ff, 64, lam=10.0, steps=3000, device=model.device,
                                       batch=4096, wd=1e-2, gate_reg=0.05, bias_init=1.0, subspace=D12_ff, loss="ce",
                                       labels_y=y_ff, distill=True, distill_temp=0.35, distill_C=0.05, seed=sd, log=lambda _: None)
            pa, pf, pff = f"{SCRATCH}/_tmp_c3_a{sd}.pt", f"{SCRATCH}/_tmp_c3_f{sd}.pt", f"{SCRATCH}/_tmp_c3_ff{sd}.pt"
            torch.save(pack_1b(12, mlp12, idx_air, Ga, Ua, Dna), pa)
            torch.save(pack_1b(12, mlp12, idx_fin, Gf, Uf, Dnf), pf)
            torch.save(pack_1b(12, mlp12, idx_ff, Gff, Uff, Dnff), pff)
            sc = {}
            # Individual skills on their EXACT disjoint slots
            for key, path in [("airline_only", pa), ("finance_only", pf), ("fastfood_only", pff)]:
                with torch.no_grad():
                    edits.graft(model, path)
                sc[key] = _eval_comp_state()
                with torch.no_grad():
                    edits.ungraft(model, path)
            # Stack 1 -> 2 -> 3, then unlearn FastFood -> check ALL 3 matrices, unlearn Finance -> check ALL 3 matrices!
            with torch.no_grad():
                edits.graft(model, pa)
            snap_1 = [mlp12.gate_proj.weight.detach().cpu().clone(), mlp12.up_proj.weight.detach().cpu().clone(), mlp12.down_proj.weight.detach().cpu().clone()]
            with torch.no_grad():
                edits.graft(model, pf)
            snap_2 = [mlp12.gate_proj.weight.detach().cpu().clone(), mlp12.up_proj.weight.detach().cpu().clone(), mlp12.down_proj.weight.detach().cpu().clone()]
            sc["coresident_2skill"] = _eval_comp_state()
            with torch.no_grad():
                edits.graft(model, pff)
            sc["coresident_3skill"] = _eval_comp_state()
            with torch.no_grad():
                edits.ungraft(model, pff)
            diff_unlearn_ff = max(
                float((mlp12.gate_proj.weight.detach().cpu() - snap_2[0]).abs().max()),
                float((mlp12.up_proj.weight.detach().cpu() - snap_2[1]).abs().max()),
                float((mlp12.down_proj.weight.detach().cpu() - snap_2[2]).abs().max()),
            )
            with torch.no_grad():
                edits.ungraft(model, pf)
            diff_unlearn_fin = max(
                float((mlp12.gate_proj.weight.detach().cpu() - snap_1[0]).abs().max()),
                float((mlp12.up_proj.weight.detach().cpu() - snap_1[1]).abs().max()),
                float((mlp12.down_proj.weight.detach().cpu() - snap_1[2]).abs().max()),
            )
            with torch.no_grad():
                edits.ungraft(model, pa)
            os.remove(pa); os.remove(pf); os.remove(pff)
            sc["unlearn_ff_max_diff_all3"] = diff_unlearn_ff
            sc["unlearn_fin_max_diff_all3"] = diff_unlearn_fin
            comp3["seeds"][f"seed_{sd}"] = sc
            print(f"  [3-Skill s{sd}] 2sk: air={sc['coresident_2skill']['air_test_2180']['acc']*100:.1f} fin={sc['coresident_2skill']['fin_test_1000']['acc']*100:.1f} "
                  f"| 3sk: air={sc['coresident_3skill']['air_test_2180']['acc']*100:.1f} fin={sc['coresident_3skill']['fin_test_1000']['acc']*100:.1f} ff={sc['coresident_3skill']['ff_test_1000']['acc']*100:.1f} "
                  f"air_ood={sc['coresident_3skill']['air_ood_708']['acc']*100:.1f} fin_ood={sc['coresident_3skill']['fin_ood_600']['acc']*100:.1f} "
                  f"unseen={sc['coresident_3skill']['unseen_300']['vs_unt']['changed']*100:.1f}% unlearn_diff=({diff_unlearn_ff},{diff_unlearn_fin})", flush=True)
        res["part2_3skill_compose_3seed"] = comp3
        save_res(res)

    model = tails = None
    del t_fin_test, t_fin_ood, t_ff_test
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def run_model_airline_suite(res, key, repo_id, blk_override=None, run_mse_distill=True):
    print(f"\n=== RUNNING SUITE: {key} ({repo_id}) ===", flush=True)
    from huggingface_hub import HfApi
    fmt = "A: {history}\nB: {utterance}"
    try:
        rev = HfApi().model_info(repo_id).sha
    except Exception:
        rev = None
    model = capture.Model(repo_id, rev, layers=[0], dtype="bfloat16", chat_template="own")
    n_layers = len(model.backbone.layers)
    blk = blk_override if blk_override is not None else (n_layers // 2)
    if "Qwen3.5" in repo_id:
        mps_gdn.install()
        mps_gdn.fuse_model(_SubBB(model.backbone.layers[blk + 2:]))
    d_model = model.backbone.layers[blk].mlp.down_proj.out_features
    n_mlp = model.backbone.layers[blk].mlp.gate_proj.out_features
    total_params = sum(p.numel() for p in model.backbone.parameters())
    print(f"Loaded {repo_id} (sha={rev}, {n_layers}L, d={d_model}, M={n_mlp}, params={total_params:,}, b{blk}->{blk+1})", flush=True)

    train_all = data.load(f"{RUN}/train.jsonl")
    dev_all = data.load(f"{RUN}/dev.jsonl")
    test_all = data.load(f"{RUN}/test.jsonl")
    novel_dev = data.load(f"{RUN}/novel_dev.jsonl")
    novel_seal = data.load(f"{RUN}/novel_seal.jsonl")
    unseen_fam = data.load(f"{LAB}/runs/skill/unseen_measure.jsonl")
    pool_p = data.load(f"{LAB}/runs/skill/pool2_rows.jsonl")[:250]
    fast_tr = data.load(f"{LAB}/data/fastfood.jsonl")[:150]
    every = train_all + dev_all + test_all + novel_dev + novel_seal
    byid = {r["id"]: r for r in every}
    labels = sorted(train_all[0]["options"])
    r19 = json.load(open(f"{CF}/h119/h119_rows.json"))
    r22 = json.load(open(f"{CF}/h122/h122_rows.json"))

    SPLITS = {
        "dev_1000": [byid[i] for i in r19["airline dev"]["ids"]][:1000],
        "test_1000": [byid[i] for i in r22["test, half A"]["ids"]][:1000],
        "clinc_dev_708": [byid[i] for i in r19["far wordings (CLINC, six shared intents)"]["ids"]],
        "novel_seal_192": [byid[i] for i in r22["sealed far set"]["ids"]],
        "unseen_300": unseen_fam,
    }
    tails = {sn: write.Tail(model, srows, fmt, blk) for sn, srows in SPLITS.items()}
    ref_unt = {sn: eval_logits(srows, score_tail(model, tails[sn])) for sn, srows in SPLITS.items()}
    unt_dev = ref_unt["dev_1000"]["hit"].mean() * 100
    print(f"  [{key} untouched] dev={unt_dev:.1f}% test={ref_unt['test_1000']['hit'].mean()*100:.1f}% "
          f"ood={ref_unt['clinc_dev_708']['hit'].mean()*100:.1f}% seal={ref_unt['novel_seal_192']['hit'].mean()*100:.1f}%", flush=True)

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
    ceil_b = manual_steering_ceiling(model, tails["dev_1000"], SPLITS["dev_1000"], labels, D_b, blk, blk)
    ceil_n = manual_steering_ceiling(model, tails["dev_1000"], SPLITS["dev_1000"], labels, D_n, blk, blk + 1)
    print(f"  [{key}] D{blk} manual ceiling={ceil_b}%, D{blk+1} manual ceiling={ceil_n}% [{time.time()-t0:.0f}s]", flush=True)

    mlp_b, mlp_n = model.backbone.layers[blk].mlp, model.backbone.layers[blk + 1].mlp
    Xb, Xbo = graft.inputs(model, solve_s, fmt, mlp_b, others=2)
    Xhb, _ = graft.inputs(model, held_s, fmt, mlp_b, others=0)
    Xp, Xpo = graft.inputs(model, pool_p + fast_tr, fmt, mlp_b, others=2)
    Xneg = torch.cat([Xp, Xbo, Xpo])
    # Full-rank seen_next: 500 prompts * (1 + 4) = 2,500 rows > d_model!
    sn_a, sn_o = graft.inputs(model, held_s[:250] + pool_p[:250], fmt, mlp_n, others=4)
    seen_n = torch.cat([sn_a, sn_o])
    print(f"  [{key}] Xb={Xb.shape}, Xneg={Xneg.shape}, seen_n={seen_n.shape} (full-rank m={len(seen_n)} > d={d_model}) [{time.time()-t0:.0f}s]", flush=True)

    idx_b, _ = graft.unused(mlp_b, torch.cat([Xb[:2000], Xneg[:8000]]), 64)
    out = {
        "model": repo_id, "revision": rev, "n_layers": n_layers, "d_model": d_model, "n_mlp": n_mlp,
        "total_params": total_params, "block": blk, "n_solve": len(solve_s), "n_neg": len(Xneg), "seen_next_n": len(seen_n),
        "manual_ceiling_b": ceil_b, "manual_ceiling_next": ceil_n,
        "untouched": {sn: summarize(SPLITS[sn], ref_unt[sn], {}) for sn in SPLITS},
    }
    if run_mse_distill:
        bow = {}
        for sn in ("dev_1000", "test_1000", "clinc_dev_708", "novel_seal_192"):
            preds = bag_of_words(solve_s, SPLITS[sn])
            hit = np.array([p == r["gold"] for p, r in zip(preds, SPLITS[sn])], float)
            bow[sn] = {"n": len(SPLITS[sn]), "acc": round(float(hit.mean()), 4), "acc_ci": group_ci(hit, [r["group_id"] for r in SPLITS[sn]])}
        out["bow_5k"] = bow

    def _eval_m(obj, tag):
        tmp = f"{SCRATCH}/_tmp_{key}_{tag}.pt"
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
        print(f"  [{key} {tag}] dev={cur['dev_1000']['acc']*100:.1f}% test={cur['test_1000']['acc']*100:.1f}% "
              f"ood={cur['clinc_dev_708']['acc']*100:.1f}% seal={cur['novel_seal_192']['acc']*100:.1f}% "
              f"unseen={cur['unseen_300']['vs_unt']['changed']*100:.1f}%({cur['unseen_300']['vs_unt']['r2w']*100:.1f}%) "
              f"ece={cur['dev_1000']['ece']:.3f}/{cur['clinc_dev_708']['ece']:.3f}", flush=True)
        return cur

    methods = ("one_block_mse_5k", "distill_1block_5k", "cascade_safe_fixed", "cascade_bal_fixed") if run_mse_distill else ("cascade_safe_fixed", "cascade_bal_fixed")
    for mname in methods:
        out[mname] = {}
        for sd in (0, 1, 2):
            if mname == "one_block_mse_5k":
                G, U, Dn = graft.fit(Xb, D_b[y_s], Xneg, 64, lam=10.0, steps=3000, device=model.device,
                                     batch=4096, wd=0.0, gate_reg=0.0, bias_init=0.0, seed=sd, log=lambda _: None)
                obj = pack_1b(blk, mlp_b, idx_b, G, U, Dn)
            elif mname == "distill_1block_5k":
                G, U, Dn = graft.fit(Xb, D_b[y_s], Xneg, 64, lam=10.0, steps=3000, device=model.device,
                                     batch=4096, wd=1e-2, gate_reg=0.05, bias_init=1.0, subspace=D_b, loss="ce",
                                     labels_y=y_s, distill=True, distill_temp=0.35, distill_C=0.05, seed=sd, log=lambda _: None)
                obj = pack_1b(blk, mlp_b, idx_b, G, U, Dn)
            else:
                th_q, ds = (0.05, 1.08) if "safe" in mname else (0.01, 1.35)
                obj = graft.cascade(model, fmt, labels, Xb, y_s, Xneg, Xhb, D_n, blk, seen_n, held_s[:32],
                                    theta=None, theta_q=th_q, theta_margin=0.8 if th_q == 0.05 else 1.5,
                                    alpha_g=3.5, C=0.02, rho=0.04, rho_g=0.20, tau=0.10, dose=ds,
                                    n_dec=128, steps=3000, cancel_scratch=True, seed=sd, log=print if sd == 0 else (lambda _: None))
            out[mname][f"seed_{sd}"] = _eval_m(obj, f"{mname}_s{sd}")
            if "cascade" in mname:
                out[mname][f"seed_{sd}"]["theta"] = obj["meta"]["theta"]

    res[key] = out
    save_res(res)
    model = tails = None
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def main():
    t0 = time.time()
    res = json.load(open(OUT_JSON)) if os.path.exists(OUT_JSON) else {}
    p1 = res.get("part1_onejev", {})
    if not (all(k in p1 for k in ("disentangled_reg_ablations", "distill_b12_temp_3seed", "fixed_cascade_onejev", "fixed_cascade_finance"))
            and "part2_3skill_compose_3seed" in res):
        run_part1_and_part2_onejev(res)
    if "part3_qwen25_15b_fixed_cascade" not in res:
        run_model_airline_suite(res, "part3_qwen25_15b_fixed_cascade", Q25_PATH, blk_override=14, run_mse_distill=False)
    elif res["part3_qwen25_15b_fixed_cascade"].get("manual_ceiling_b", 0.0) == 0.0:
        print("\n=== PART 3-fix: Measuring Qwen2.5-1.5B D14/D15 manual steering ceilings ===", flush=True)
        fmt = "A: {history}\nB: {utterance}"
        m25 = capture.Model(Q25_PATH, res["part3_qwen25_15b_fixed_cascade"]["revision"], layers=[14], dtype="bfloat16", chat_template="own")
        train_all = data.load(f"{RUN}/train.jsonl")
        dev_all = data.load(f"{RUN}/dev.jsonl")
        labels = sorted(train_all[0]["options"])
        rng = random.Random(0); tr_pool = train_all[:]; rng.shuffle(tr_pool)
        by_lbl = {l: [] for l in labels}
        for r in tr_pool[5300:]:
            if len(by_lbl[r["gold"]]) < 25: by_lbl[r["gold"]].append(r)
        small_s = [r for l in labels for r in by_lbl[l]]
        D14 = write.vectors(m25, small_s, fmt, m25.backbone.layers[14], labels, passes=8, cap=0.6, batch=16, log=lambda _: None).detach().cpu()
        D15 = write.vectors(m25, small_s, fmt, m25.backbone.layers[15], labels, passes=8, cap=0.6, batch=16, log=lambda _: None).detach().cpu()
        t_dev = write.Tail(m25, dev_all[:300], fmt, 14)
        cb = manual_steering_ceiling(m25, t_dev, dev_all[:300], labels, D14, 14, 14)
        cn = manual_steering_ceiling(m25, t_dev, dev_all[:300], labels, D15, 14, 15)
        res["part3_qwen25_15b_fixed_cascade"]["manual_ceiling_b"] = cb
        res["part3_qwen25_15b_fixed_cascade"]["manual_ceiling_next"] = cn
        print(f"  [Qwen2.5-1.5B] D14 manual ceiling={cb}%, D15 manual ceiling={cn}%", flush=True)
        save_res(res)
        del m25, t_dev; gc.collect()
        if torch.backends.mps.is_available(): torch.mps.empty_cache()
    if "part3b_qwen35_08b_fixed_cascade" not in res:
        run_model_airline_suite(res, "part3b_qwen35_08b_fixed_cascade", "Qwen/Qwen3.5-0.8B", blk_override=12, run_mse_distill=False)
    if "part4_llama32_1b_airline" not in res:
        run_model_airline_suite(res, "part4_llama32_1b_airline", "unsloth/Llama-3.2-1B-Instruct", blk_override=8, run_mse_distill=True)
    res["total_seconds"] = round(time.time() - t0, 1)
    save_res(res)
    print(f"\nALL ROUND-3 EXPERIMENTS COMPLETE in {res['total_seconds']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
