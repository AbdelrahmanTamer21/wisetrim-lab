"""Round-4 Clear-Accept Push Script:
1. Strictly out-of-sample 3-seed temperature scaling on Decision-0.8B Distill-Graft (b12):
   Fit scalar T strictly on the 50% calibration conversations `cal_g` of dev_2242; evaluate strictly out-of-sample
   on `dev_eval_half` (1,131 rows), `test_2180`, `clinc_dev_708`, `novel_seal_192`, and dev/OOD automation.
2. General LM perplexity preservation check (next-token NLL / PPL on 200 diverse unseen-family texts)
   across Untouched, Distill-Graft (b12), Distill-Graft (b13), Cascade-Safe, and 3-Skill Co-Resident (192n).
3. Persist Transfer Law diagnostics (`M_diag`, `z_sig`, `z_emp`, `snr`) into JSON + within-model layer-pair
   sweep on `Qwen/Qwen2.5-1.5B-Instruct` (`b8->9`, `b14->15`, `b20->21`) to test the Transfer Law within-model.
4. Strictly equal-10k / full-2,242 dev & 2,180 test 3-seed Fixed Cascade on public `Qwen/Qwen3.5-0.8B`
   (eliminating Table 4a's 5k/1k asymmetry completely).
"""
import gc
import json
import math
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
OUT_JSON = f"{SCRATCH}/paper_fixes_r4.json"

sys.path.insert(0, LAB)
from wisetrim_lab import capture, data, edits, graft, mps_gdn, write  # noqa: E402


class _SubBB:
    def __init__(self, layers): self.layers = layers


def calc_ece(hit, conf, bins=10):
    edge = np.minimum((conf * bins).astype(int), bins - 1)
    return float(sum(abs(hit[edge == b].mean() - conf[edge == b].mean()) * (edge == b).mean() for b in range(bins) if (edge == b).any()))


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
        if ref is None: continue
        out[f"vs_{rname}"] = {
            "delta_ci": paired_group_ci(res["hit"], ref["hit"], groups),
            "changed": round(float(np.mean([p != q for p, q in zip(res["pick"], ref["pick"])])), 4),
            "r2w": round(float(((ref["hit"] == 1) & (res["hit"] == 0)).mean()), 4),
        }
    return out


def automation_line(dev_rows, dev_res, ood_res, target=0.95):
    groups = sorted({r["group_id"] for r in dev_rows})
    rng = random.Random(0); rng.shuffle(groups)
    cal_g = set(groups[:len(groups) // 2])
    cal_m = np.array([r["group_id"] in cal_g for r in dev_rows])
    eval_m = ~cal_m
    c_cal, h_cal = dev_res["conf"][cal_m], dev_res["hit"][cal_m]
    best_th = None
    for th in np.linspace(0.50, 0.995, 200):
        m = c_cal >= th
        if m.sum() >= 20 and h_cal[m].mean() >= target:
            best_th = float(th); break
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


def pack_1b(blk, mlp, idx, G, U, Dn):
    return {
        "block": blk, "neurons": idx, "gate": G, "up": U, "down": Dn, "was": edits.rows_sha(mlp, idx),
        "old": [mlp.gate_proj.weight[idx].detach().cpu().clone(),
                mlp.up_proj.weight[idx].detach().cpu().clone(),
                mlp.down_proj.weight[:, idx].detach().cpu().clone()],
    }


def save_res(res):
    json.dump(res, open(OUT_JSON, "w"), indent=2)


def eval_lm_perplexity(model, texts):
    """Exact causal LM perplexity over raw prose texts (no option-choice prompt wrapper)."""
    nll_sum, tok_cnt = 0.0, 0
    with torch.inference_mode():
        for txt in texts:
            ids = model.tok.encode(txt, add_special_tokens=True)
            if len(ids) < 8:
                continue
            ids = ids[:256]
            inp = torch.tensor([ids], device=model.device)
            out = model.backbone(input_ids=inp, use_cache=False).last_hidden_state
            logits = model.head(out[:, :-1, :]).float()
            targets = inp[:, 1:]
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="sum")
            nll_sum += float(loss.item())
            tok_cnt += int(targets.numel())
    mean_nll = nll_sum / max(1, tok_cnt)
    return {"tokens": tok_cnt, "mean_nll": round(mean_nll, 5), "ppl": round(math.exp(mean_nll), 3)}


def measure_transfer_diag(model, fmt, labels, X_b, y_b, Xneg_b, Xh_b, blk, seen_next, probe_rows, theta=None, theta_q=0.05, theta_margin=0.8):
    """Measure exact M_diag, off_diag, z_sig, z_emp, and SNR for block -> block+1."""
    from sklearn.linear_model import LogisticRegression
    K = len(labels)
    d_model = X_b.shape[1]
    n_ch = K + 1
    mlp_b = model.backbone.layers[blk].mlp
    mlp_n = model.backbone.layers[blk + 1].mlp
    sn_f = seen_next.float()
    _, V_eigh = torch.linalg.eigh(sn_f.T @ sn_f)
    E = V_eigh[:, :n_ch].T.contiguous()
    s_next = float(sn_f.pow(2).mean().sqrt().clamp(min=1e-6))

    sub_rows = probe_rows[:min(32, len(probe_rows))]
    sub_tail = write.Tail(model, sub_rows, fmt, blk)
    def _cap(inj=None):
        got, lens_cur = [], [None]
        hk_in = mlp_n.register_forward_pre_hook(lambda m, i: got.append(i[0].detach().float().cpu()))
        hk_inj = None
        if inj is not None:
            def _hi(m, i, o):
                o = o.clone()
                if lens_cur[0] is None:
                    o[:, -1, :] = o[:, -1, :] + inj.to(o.dtype).to(o.device)
                else:
                    for bi, L in enumerate(lens_cur[0]):
                        o[bi, L - 1] = o[bi, L - 1] + inj.to(o.dtype).to(o.device)
                return o
            hk_inj = mlp_b.register_forward_hook(_hi)
        try:
            with torch.inference_mode():
                if getattr(sub_tail, "_batches", None) is not None:
                    for grp, lens, h_cpu, pe_cpu in sub_tail._batches:
                        lens_cur[0] = lens
                        h = h_cpu.to(model.device)
                        pe = tuple(t.to(model.device) for t in pe_cpu) if pe_cpu is not None else None
                        for lyr in model.backbone.layers[blk:blk + 2]:
                            o = lyr(h, position_embeddings=pe) if pe is not None else lyr(h)
                            h = o[0] if isinstance(o, tuple) else o
                    return torch.stack([x[bi, lens[bi] - 1] for (grp, lens, _, _), x in zip(sub_tail._batches, got) for bi in range(len(grp))])
                for i in range(len(sub_rows)):
                    lens_cur[0] = None
                    args, kw = write._to(sub_tail._ensure_single(model, i), model.device)
                    h, rest = (args[0], args[1:]) if args else (kw.pop("hidden_states"), ())
                    for lyr in model.backbone.layers[blk:blk + 2]:
                        o = lyr(h, *rest, **kw)
                        h = o[0] if isinstance(o, tuple) else o
                return torch.stack([x[0, -1] for x in got])
        finally:
            hk_in.remove()
            if hk_inj is not None: hk_inj.remove()

    x0 = _cap(None)
    M = torch.zeros(n_ch, n_ch)
    ps = 0.25 * s_next
    for j in range(n_ch):
        xj = _cap(E[j] * ps)
        M[:, j] = ((xj - x0) @ E.T).mean(0) / ps
    m_diag = float(M.diag().mean())
    m_off = float((M - torch.diag(M.diag())).abs().mean())

    Xb_f, Xneg_f, Xh_f = X_b.float(), Xneg_b.float(), Xh_b.float()
    s_b = float(Xb_f.pow(2).mean().sqrt().clamp(min=1e-6))
    X_bias = torch.cat([Xb_f[:min(5000, len(Xb_f))], Xneg_f[:min(8000, len(Xneg_f))]]) / s_b
    w_bias = torch.linalg.lstsq(X_bias, torch.ones(len(X_bias), 1)).solution[:, 0] / s_b
    n_neg_g = min(len(Xneg_f), max(len(Xb_f), 4000))
    xb = torch.cat([Xb_f, Xneg_f[:n_neg_g]]) / s_b
    yb = np.concatenate([np.ones(len(Xb_f), dtype=int), np.zeros(n_neg_g, dtype=int)])
    w_g = torch.tensor(LogisticRegression(C=0.2, fit_intercept=False, max_iter=400).fit(xb.numpy(), yb).coef_[0], dtype=torch.float32) / s_b
    if theta is None:
        t_held = Xh_f @ w_g; t_neg = Xneg_f[:min(4000, len(Xneg_f))] @ w_g
        th_hi = float(torch.quantile(t_held, theta_q)) - float(theta_margin)
        th_lo = float(torch.quantile(t_neg, 0.99)) + 0.5
        theta = max(th_lo, min(th_hi, float(t_held.median()) - 1.0)) if th_hi > th_lo else 0.5 * (th_lo + th_hi)
    clf = LogisticRegression(C=0.02, fit_intercept=False, max_iter=500).fit((Xb_f / s_b).numpy(), y_b.numpy())
    W_cls = torch.tensor(clf.coef_, dtype=torch.float32) / s_b
    g_plus = 3.5 * w_g - (3.5 * theta) * w_bias
    g_minus = 3.5 * w_g - (3.5 * theta + 1.0) * w_bias
    phi_tr = (F.silu(Xb_f @ g_plus) - F.silu(Xb_f @ g_minus)).clamp(0.0, 1.15)
    lg_tr = Xb_f @ W_cls.T
    wb_tr = (Xb_f @ w_bias).unsqueeze(-1)
    s_tr = torch.cat([0.04 * phi_tr.unsqueeze(-1) * lg_tr, 0.20 * phi_tr.unsqueeze(-1) * wb_tr], dim=-1)
    Z_tr = s_tr @ M.T
    z_sig = float(Z_tr.pow(2).mean().sqrt().clamp(min=1e-6))
    z_emp = float((sn_f @ E.T).pow(2).mean().sqrt().clamp(min=1e-6))
    return {
        "block_pair": f"{blk}->{blk+1}", "m_diag": round(m_diag, 3), "m_off": round(m_off, 4),
        "s_b": round(s_b, 3), "s_next": round(s_next, 3), "z_sig": round(z_sig, 4),
        "z_emp": round(z_emp, 4), "snr": round(z_sig / z_emp, 1), "theta": round(float(theta), 2),
    }


def run_part1_temp_and_ppl(res):
    if "part1_oos_temp_3seed" in res and "part2_lm_perplexity" in res:
        return
    os.chdir(LAB)
    fmt = "A: {history}\nB: {utterance}"
    model = capture.Model(ONEJEV, None, layers=[12], dtype="bfloat16")
    mps_gdn.install()

    train_all = data.load(f"{RUN}/train.jsonl")
    dev_all = data.load(f"{RUN}/dev.jsonl")
    test_all = data.load(f"{RUN}/test.jsonl")
    novel_dev = data.load(f"{RUN}/novel_dev.jsonl")
    novel_seal = data.load(f"{RUN}/novel_seal.jsonl")
    unseen_fam = data.load(f"{LAB}/runs/skill/unseen_measure.jsonl")
    pool_p = data.load(f"{LAB}/runs/skill/pool2_rows.jsonl")
    fin_all = data.load(f"{LAB}/data/finance.jsonl")
    fast_all = data.load(f"{LAB}/data/fastfood.jsonl")
    ret0_dev = data.load(f"{RUN}/retention_0_dev.jsonl")
    ret0_seal = data.load(f"{RUN}/retention_0_seal.jsonl")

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
    test_2180 = [byid[i] for i in r22["test, half A"]["ids"]]
    seal_far_192 = [byid[i] for i in r22["sealed far set"]["ids"]]

    saved_b = torch.load(f"{SCRATCH}/onejev_full_tails_b12.pt", map_location="cpu", weights_only=False)
    SPLITS = {"dev_2242": dev_rows, "test_2180": test_2180, "clinc_dev_708": clinc_dev_rows, "novel_seal_192": seal_far_192}
    tails = {}
    for sname, srows in SPLITS.items():
        t_obj = write.Tail.__new__(write.Tail)
        t_obj.k, t_obj.rows, t_obj.fmt, t_obj.state, t_obj.ok = 12, srows, fmt, [], True
        t_obj._batches = saved_b[sname]
        tails[sname] = t_obj

    mps_gdn.fuse_model(_SubBB(model.backbone.layers[14:]))
    mlp12 = model.backbone.layers[12].mlp
    mlp13 = model.backbone.layers[13].mlp
    idx12, _ = graft.unused(mlp12, torch.cat([X12[:2000], Xneg12[:8000]]), 64)

    # 1. STRICTLY OUT-OF-SAMPLE 3-SEED TEMPERATURE SCALING (fit T ONLY on cal_g = 50% of dev conversations!)
    if "part1_oos_temp_3seed" not in res:
        print("=== PART 1: Strictly Out-of-Sample 3-Seed Temperature Scaling (fit T on cal_g only!) ===", flush=True)
        groups = sorted({r["group_id"] for r in dev_rows})
        rng = random.Random(0); rng.shuffle(groups)
        cal_g = set(groups[:len(groups) // 2])
        cal_idx = [i for i, r in enumerate(dev_rows) if r["group_id"] in cal_g]
        eval_idx = [i for i, r in enumerate(dev_rows) if r["group_id"] not in cal_g]
        dev_eval_rows = [dev_rows[i] for i in eval_idx]

        ts_out = {"cal_n": len(cal_idx), "eval_n": len(eval_idx), "seeds": {}}
        for sd in (0, 1, 2):
            G, U, Dn = graft.fit(X12, D12[y_solve], Xneg12, 64, lam=10.0, steps=3000, device=model.device,
                                 batch=4096, wd=1e-2, gate_reg=0.05, bias_init=1.0, subspace=D12, loss="ce",
                                 labels_y=y_solve, distill=True, distill_temp=0.35, distill_C=0.05, seed=sd, log=lambda _: None)
            tmp = f"{SCRATCH}/_tmp_r4_ts{sd}.pt"
            torch.save(pack_1b(12, mlp12, idx12, G, U, Dn), tmp)
            with torch.no_grad(): edits.graft(model, tmp)
            try:
                lg_map = {sn: score_tail(model, tails[sn]) for sn in SPLITS}
            finally:
                with torch.no_grad(): edits.ungraft(model, tmp)
                os.remove(tmp)
            # Fit T strictly on cal_idx ONLY!
            cal_lg = torch.stack([lg_map["dev_2242"][i] for i in cal_idx])
            cal_y = torch.tensor([dev_rows[i]["options"].index(dev_rows[i]["gold"]) for i in cal_idx])
            best_T, best_nll = 1.0, 1e9
            for T_c in np.linspace(0.5, 2.0, 151):
                nll = float(F.cross_entropy(cal_lg / float(T_c), cal_y))
                if nll < best_nll:
                    best_nll, best_T = nll, float(T_c)
            eval_lg = [lg_map["dev_2242"][i] for i in eval_idx]
            u_dev_eval = eval_logits(dev_eval_rows, eval_lg, T=1.0)
            s_dev_eval = eval_logits(dev_eval_rows, eval_lg, T=best_T)
            u_dev_all = eval_logits(dev_rows, lg_map["dev_2242"], T=1.0)
            s_dev_all = eval_logits(dev_rows, lg_map["dev_2242"], T=best_T)
            u_test = eval_logits(test_2180, lg_map["test_2180"], T=1.0)
            s_test = eval_logits(test_2180, lg_map["test_2180"], T=best_T)
            u_ood = eval_logits(clinc_dev_rows, lg_map["clinc_dev_708"], T=1.0)
            s_ood = eval_logits(clinc_dev_rows, lg_map["clinc_dev_708"], T=best_T)
            u_seal = eval_logits(seal_far_192, lg_map["novel_seal_192"], T=1.0)
            s_seal = eval_logits(seal_far_192, lg_map["novel_seal_192"], T=best_T)
            u_auto = automation_line(dev_rows, u_dev_all, u_ood)
            s_auto = automation_line(dev_rows, s_dev_all, s_ood)
            ts_out["seeds"][f"seed_{sd}"] = {
                "T": round(best_T, 3),
                "unscaled": {"dev_eval_ece": u_dev_eval["ece"], "test_ece": u_test["ece"], "ood_ece": u_ood["ece"], "seal_ece": u_seal["ece"], "automation": u_auto},
                "scaled": {"dev_eval_ece": s_dev_eval["ece"], "test_ece": s_test["ece"], "ood_ece": s_ood["ece"], "seal_ece": s_seal["ece"], "automation": s_auto},
            }
            print(f"  [OOS temp s{sd}] T={best_T:.3f} dev_eval_ece={u_dev_eval['ece']:.3f}->{s_dev_eval['ece']:.3f} "
                  f"test_ece={u_test['ece']:.3f}->{s_test['ece']:.3f} ood_ece={u_ood['ece']:.3f}->{s_ood['ece']:.3f} "
                  f"seal_ece={u_seal['ece']:.3f}->{s_seal['ece']:.3f} auto_dev={u_auto['dev_auto']}->{s_auto['dev_auto']} auto_ood={u_auto['ood_auto']}->{s_auto['ood_auto']}", flush=True)
        res["part1_oos_temp_3seed"] = ts_out
        save_res(res)

    # 2. GENERAL LM PERPLEXITY PRESERVATION CHECK (200 unseen-family prose texts, raw next-token PPL)
    if "part2_lm_perplexity" not in res:
        print("\n=== PART 2: General LM Next-Token Perplexity Preservation Check (200 unseen texts) ===", flush=True)
        texts = []
        seen_t = set()
        for r in unseen_fam:
            t = (r.get("utterance") or "").strip()
            if len(t) >= 40 and t not in seen_t:
                seen_t.add(t); texts.append(t)
            if len(texts) >= 200:
                break
        ppl_out = {"n_texts": len(texts)}
        ppl_out["untouched"] = eval_lm_perplexity(model, texts)
        print(f"  [PPL untouched] {ppl_out['untouched']}", flush=True)

        # Distill-Graft b12 (seed 0)
        G12, U12, Dn12 = graft.fit(X12, D12[y_solve], Xneg12, 64, lam=10.0, steps=3000, device=model.device,
                                   batch=4096, wd=1e-2, gate_reg=0.05, bias_init=1.0, subspace=D12, loss="ce",
                                   labels_y=y_solve, distill=True, distill_temp=0.35, distill_C=0.05, seed=0, log=lambda _: None)
        p12 = f"{SCRATCH}/_tmp_r4_ppl12.pt"
        torch.save(pack_1b(12, mlp12, idx12, G12, U12, Dn12), p12)
        with torch.no_grad(): edits.graft(model, p12)
        ppl_out["distill_b12"] = eval_lm_perplexity(model, texts)
        print(f"  [PPL distill_b12] {ppl_out['distill_b12']}", flush=True)
        with torch.no_grad(): edits.ungraft(model, p12)

        # Distill-Graft b13 (seed 0)
        c13 = torch.load(f"{SCRATCH}/onejev_b13_equal10k.pt", map_location="cpu", weights_only=False)
        X13, X13neg = c13["X13"].float(), c13["X13neg"].float()
        idx13, _ = graft.unused(mlp13, torch.cat([X13[:2000], X13neg[:8000]]), 64)
        G13, U13, Dn13 = graft.fit(X13, D13[y_solve], X13neg, 64, lam=10.0, steps=3000, device=model.device,
                                   batch=4096, wd=1e-2, gate_reg=0.05, bias_init=1.0, subspace=D13, loss="ce",
                                   labels_y=y_solve, distill=True, distill_temp=0.35, distill_C=0.05, seed=0, log=lambda _: None)
        p13 = f"{SCRATCH}/_tmp_r4_ppl13.pt"
        torch.save(pack_1b(13, mlp13, idx13, G13, U13, Dn13), p13)
        with torch.no_grad(): edits.graft(model, p13)
        ppl_out["distill_b13"] = eval_lm_perplexity(model, texts)
        print(f"  [PPL distill_b13] {ppl_out['distill_b13']}", flush=True)
        with torch.no_grad(): edits.ungraft(model, p13)
        os.remove(p13)

        # Fixed Cascade-Safe (seed 0) + persist Decision-0.8B transfer diagnostics in JSON!
        fit_id_set = set(tab12["ids"])
        held_tr = [r for r in train_all if r["id"] not in fit_id_set][:300]
        sn_a, sn_o = graft.inputs(model, held_tr[:200] + pool_p[:200], fmt, mlp13, others=4)
        seen_next_full = torch.cat([sn_a, sn_o])
        td_dec = measure_transfer_diag(model, fmt, labels, X12, y_solve, Xneg12, Xh12, 12, seen_next_full, held_tr[:32], theta=2.0)
        res.setdefault("transfer_diagnostics", {})["decision_08b_airline"] = td_dec
        print(f"  [Transfer diag Decision-0.8B] {td_dec}", flush=True)

        obj_cs = graft.cascade(model, fmt, labels, X12, y_solve, Xneg12, Xh12, D13, 12, seen_next_full, held_tr[:32],
                               theta=2.0, alpha_g=3.5, C=0.02, rho=0.04, rho_g=0.20, tau=0.10, dose=1.08,
                               n_dec=128, steps=3000, cancel_scratch=True, seed=0, log=lambda _: None)
        pcs = f"{SCRATCH}/_tmp_r4_pplcs.pt"
        torch.save(obj_cs, pcs)
        with torch.no_grad(): edits.graft(model, pcs)
        ppl_out["cascade_safe"] = eval_lm_perplexity(model, texts)
        print(f"  [PPL cascade_safe] {ppl_out['cascade_safe']}", flush=True)
        with torch.no_grad(): edits.ungraft(model, pcs)
        os.remove(pcs)
        os.remove(p12)

        res["part2_lm_perplexity"] = ppl_out
        save_res(res)

    del model, tails; gc.collect()
    if torch.backends.mps.is_available(): torch.mps.empty_cache()


def run_part3_qwen25_depth_transfer(res):
    if "part3_qwen25_within_model_transfer" in res:
        return
    print("\n=== PART 3: Within-Model Transfer Law Sweep on Qwen/Qwen2.5-1.5B-Instruct (b6->7, b14->15, b20->21) ===", flush=True)
    fmt = "A: {history}\nB: {utterance}"
    repo = "Qwen/Qwen2.5-1.5B-Instruct"
    rev = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
    model = capture.Model(repo, rev, layers=[0], dtype="bfloat16", chat_template="own")
    train_all = data.load(f"{RUN}/train.jsonl")
    pool_p = data.load(f"{LAB}/runs/skill/pool2_rows.jsonl")[:250]
    fast_tr = data.load(f"{LAB}/data/fastfood.jsonl")[:150]
    labels = sorted(train_all[0]["options"])
    rng = random.Random(0); tr_pool = train_all[:]; rng.shuffle(tr_pool)
    solve_s = tr_pool[:2000]  # 2k rows sufficient for exact M_diag / SNR measurement across 3 depths
    held_s = tr_pool[5000:5300]
    y_s = torch.tensor([labels.index(r["gold"]) for r in solve_s])

    out = {}
    for blk in (6, 14, 20):
        mlp_b, mlp_n = model.backbone.layers[blk].mlp, model.backbone.layers[blk + 1].mlp
        Xb, Xbo = graft.inputs(model, solve_s, fmt, mlp_b, others=2)
        Xhb, _ = graft.inputs(model, held_s, fmt, mlp_b, others=0)
        Xp, Xpo = graft.inputs(model, pool_p + fast_tr, fmt, mlp_b, others=2)
        Xneg = torch.cat([Xp, Xbo, Xpo])
        sn_a, sn_o = graft.inputs(model, held_s[:250] + pool_p[:250], fmt, mlp_n, others=4)
        seen_n = torch.cat([sn_a, sn_o])
        td = measure_transfer_diag(model, fmt, labels, Xb, y_s, Xneg, Xhb, blk, seen_n, held_s[:32])
        out[f"b{blk}_to_{blk+1}"] = td
        print(f"  [Qwen2.5 b{blk}->{blk+1}] {td}", flush=True)
    res["part3_qwen25_within_model_transfer"] = out
    save_res(res)
    del model; gc.collect()
    if torch.backends.mps.is_available(): torch.mps.empty_cache()


def run_part4_qwen35_equal10k_cascade(res):
    if "part4_qwen35_equal10k_cascade" in res:
        return
    print("\n=== PART 4: Strictly Equal-10k / Full-2.2k 3-Seed Fixed Cascade on Public Qwen/Qwen3.5-0.8B ===", flush=True)
    os.chdir(LAB)
    ns = {}
    exec(open(f"{CF}/variants_src.txt").read().replace('DESCS = {"human": HUMAN,', "DESCS = {"), ns)
    fmt = "A: {history}\nB: {utterance}"
    repo = "Qwen/Qwen3.5-0.8B"
    rev = "2fc06364715b967f1860aea9cf38778875588b17"
    model = capture.Model(repo, rev, layers=[12], dtype="bfloat16", chat_template="own")
    mps_gdn.install()
    mps_gdn.fuse_model(_SubBB(model.backbone.layers[14:]))

    train_all = data.load(f"{RUN}/train.jsonl")
    dev_all = data.load(f"{RUN}/dev.jsonl")
    test_all = data.load(f"{RUN}/test.jsonl")
    novel_dev = data.load(f"{RUN}/novel_dev.jsonl")
    novel_seal = data.load(f"{RUN}/novel_seal.jsonl")
    unseen_fam = data.load(f"{LAB}/runs/skill/unseen_measure.jsonl")
    pool_p = data.load(f"{LAB}/runs/skill/pool2_rows.jsonl")
    fast_all = data.load(f"{LAB}/data/fastfood.jsonl")
    ret0_dev = data.load(f"{RUN}/retention_0_dev.jsonl")
    ret0_seal = data.load(f"{RUN}/retention_0_seal.jsonl")

    every = train_all + dev_all + test_all + novel_dev + novel_seal
    byid = {r["id"]: r for r in every}
    labels = sorted(train_all[0]["options"])
    tab12 = torch.load(f"{CF}/h113/h113_table.pt", map_location="cpu", weights_only=False)
    r19 = json.load(open(f"{CF}/h119/h119_rows.json"))
    r22 = json.load(open(f"{CF}/h122/h122_rows.json"))

    fit_ids = tab12["ids"]
    fit_rows = [byid[i] for i in fit_ids]
    y_solve = torch.tensor([labels.index(r["gold"]) for r in fit_rows])
    fs = graft.formats({"questions": ns["MORE"][:3], "descriptions": [ns["DESCS"]["a"], ns["DESCS"]["b"]]})
    rng_f = random.Random(5)
    fit_rows_12fmt = [graft.reword(r, rng_f.choice(fs)) for r in fit_rows]

    fit_id_set = set(fit_ids)
    held_tr = [r for r in train_all if r["id"] not in fit_id_set][:300]
    by_lbl = {l: [] for l in labels}
    for r in [r for r in train_all if r["id"] not in fit_id_set][300:]:
        if len(by_lbl[r["gold"]]) < 25: by_lbl[r["gold"]].append(r)
    small_s = [r for l in labels for r in by_lbl[l]]

    mlp12, mlp13 = model.backbone.layers[12].mlp, model.backbone.layers[13].mlp
    t0 = time.time()
    D13 = write.vectors(model, small_s, fmt, model.backbone.layers[13], labels, passes=8, cap=0.6, batch=16, log=lambda _: None).detach().cpu()
    Xb, Xbo = graft.inputs(model, fit_rows_12fmt, fmt, mlp12, others=4)
    Xhb, _ = graft.inputs(model, held_tr, fmt, mlp12, others=0)
    ret_ids = {r["id"] for r in (ret0_dev + ret0_seal)}
    fast_tr = [r for r in fast_all if r["id"] not in ret_ids][:400]
    Xp, Xpo = graft.inputs(model, pool_p[:2000] + fast_tr, fmt, mlp12, others=4)
    Xneg = torch.cat([Xp, Xbo, Xpo])
    sn_a, sn_o = graft.inputs(model, held_tr[:250] + pool_p[:250], fmt, mlp13, others=4)
    seen_n = torch.cat([sn_a, sn_o])
    print(f"  Qwen3.5 equal-10k captured: Xb={Xb.shape}, Xneg={Xneg.shape}, seen_n={seen_n.shape} [{time.time()-t0:.0f}s]", flush=True)

    td_q35 = measure_transfer_diag(model, fmt, labels, Xb, y_solve, Xneg, Xhb, 12, seen_n, held_tr[:32])
    res.setdefault("transfer_diagnostics", {})["qwen35_08b_equal10k"] = td_q35
    print(f"  [Transfer diag Qwen3.5 10k] {td_q35}", flush=True)

    SPLITS = {
        "dev_2242": [byid[i] for i in r19["airline dev"]["ids"]],
        "test_2180": [byid[i] for i in r22["test, half A"]["ids"]],
        "clinc_dev_708": [byid[i] for i in r19["far wordings (CLINC, six shared intents)"]["ids"]],
        "novel_seal_192": [byid[i] for i in r22["sealed far set"]["ids"]],
        "unseen_300": unseen_fam,
    }
    tails = {sn: write.Tail(model, sr, fmt, 12) for sn, sr in SPLITS.items()}
    ref_unt = {sn: eval_logits(sr, score_tail(model, tails[sn])) for sn, sr in SPLITS.items()}
    out = {"n_solve": len(Xb), "n_neg": len(Xneg), "seen_next_n": len(seen_n), "transfer_diag": td_q35,
           "cascade_safe": {}, "cascade_bal": {}}
    for mname, th_q, th_m, ds in [("cascade_safe", 0.05, 0.8, 1.08), ("cascade_bal", 0.01, 1.5, 1.35)]:
        for sd in (0, 1, 2):
            obj = graft.cascade(model, fmt, labels, Xb, y_solve, Xneg, Xhb, D13, 12, seen_n, held_tr[:32],
                                theta=None, theta_q=th_q, theta_margin=th_m, alpha_g=3.5, C=0.02, rho=0.04, rho_g=0.20,
                                tau=0.10, dose=ds, n_dec=128, steps=3000, cancel_scratch=True, seed=sd, log=print if sd == 0 else (lambda _: None))
            tmp = f"{SCRATCH}/_tmp_r4_q35_{mname}_{sd}.pt"
            torch.save(obj, tmp)
            with torch.no_grad(): edits.graft(model, tmp)
            try:
                cur = {sn: summarize(sr, eval_logits(sr, score_tail(model, tails[sn])), {"unt": ref_unt[sn]}) for sn, sr in SPLITS.items()}
                cur["theta"] = obj["meta"]["theta"]
            finally:
                with torch.no_grad(): edits.ungraft(model, tmp)
                os.remove(tmp)
            out[mname][f"seed_{sd}"] = cur
            print(f"  [Qwen3.5 10k {mname} s{sd}] dev={cur['dev_2242']['acc']*100:.1f}% test={cur['test_2180']['acc']*100:.1f}% "
                  f"ood={cur['clinc_dev_708']['acc']*100:.1f}% seal={cur['novel_seal_192']['acc']*100:.1f}% "
                  f"unseen={cur['unseen_300']['vs_unt']['changed']*100:.1f}%({cur['unseen_300']['vs_unt']['r2w']*100:.1f}%) "
                  f"ece={cur['dev_2242']['ece']:.3f}/{cur['clinc_dev_708']['ece']:.3f}", flush=True)
    res["part4_qwen35_equal10k_cascade"] = out
    save_res(res)
    del model, tails; gc.collect()
    if torch.backends.mps.is_available(): torch.mps.empty_cache()


def main():
    t0 = time.time()
    res = json.load(open(OUT_JSON)) if os.path.exists(OUT_JSON) else {}
    run_part1_temp_and_ppl(res)
    run_part3_qwen25_depth_transfer(res)
    run_part4_qwen35_equal10k_cascade(res)
    res["total_seconds"] = round(time.time() - t0, 1)
    save_res(res)
    print(f"\nALL ROUND-4 CLEAR-ACCEPT EXPERIMENTS COMPLETE in {res['total_seconds']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
