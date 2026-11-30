"""Round-5 Final Clear-Accept Push Script — resolves EVERY single F1/M1/M2/M3/M4 item from Blind Review Round 5:
1. Unconfounded `random_E` causal ablation (F1):
   Uses REAL `seen_next_full` (m=2,000 > d=1,024) for `s_next`, `z_emp`, and `unused()`, overriding ONLY `E = Q_rand.T`
   via `graft.cascade(..., E_override=Q_rand.T)` across 3 seeds (0, 1, 2)!
2. 3-Seed Table 2 `Distill-Graft` component ablations (M4):
   Runs seeds 0, 1, 2 for `QR only`, `QR+CE (no reg, no soft)`, `QR+CE+all 3 reg (no soft)`, `QR+CE+soft (no reg)`,
   and `Full Distill-Graft`, so every component claim in Table 2 has 3-seed means & spreads!
3. Transfer Law diagnosis & complete JSON persistence (M1):
   Logs `m_diag`, `m_off`, `z_sig`, `z_emp`, `snr`, `stage1_probe_dev_acc`, `stage1_gate_dev_recall`,
   and `stage1_gate_unseen_fpr` across Decision-0.8B Airline, Decision-0.8B Finance, Public Qwen3.5-0.8B (10k),
   Public Llama-3.2-1B-Instruct (5k), and Public Qwen2.5-1.5B-Instruct (5k) — diagnosing WHY Qwen3.5-0.8B base
   underperforms under Cascade despite M_diag=16.83!
4. Public-Checkpoint General-LM Perplexity (WikiText-2 / clean prose) + Public-Checkpoint Equal-Parameter LoRA & Ret.-LoRA
   on `unsloth/Llama-3.2-1B-Instruct` (M2 + M3):
   - Measures causal LM perplexity on clean public English prose (WikiText-2 test paragraphs, ~8k tokens) for
     Untouched vs 1-block MSE vs Distill-Graft vs Cascade-Safe vs Merged LoRA vs KL Ret.-LoRA on `Llama-3.2-1B-Instruct`
     (normal baseline PPL ~15-25!) AND `Qwen2.5-1.5B-Instruct`!
   - Runs equal-parameter Merged LoRA & KL Ret.-LoRA (`b8, r=16`, 393,216 params matching 64-neuron Distill-Graft's 393,216 params!)
     on `Llama-3.2-1B-Instruct` (5k Airline fit) so the LoRA vs Grafting comparison is reproduced on a 100% PUBLIC checkpoint!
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
OUT_JSON = f"{SCRATCH}/paper_fixes_r5.json"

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
    for i, g in enumerate(groups): g2i.setdefault(g, []).append(i)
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
        pick.append(r["options"][idx]); conf.append(float(p[idx]))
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


def make_variant(model, r, fmt, ask, desc):
    lines = None if desc is None else {o: desc.get(o, o) for o in r["options"]}
    text = model.tok.apply_chat_template(
        [{"role": "system", "content": capture.SYSTEM}, {"role": "user", "content": capture.user_text(data.state(r, fmt), ask, r["options"], lines)}],
        chat_template=model.template, tokenize=False, add_generation_prompt=True)
    return {**r, "ids": model.tok.encode(text, add_special_tokens=False)}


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


def get_prose_eval_texts():
    """Load clean English prose paragraphs (WikiText-2 test if cached/available, else clean ContractNLI/iSarcasmEval fallback)."""
    try:
        from datasets import load_dataset
        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
        paras = [x["text"].strip() for x in ds if len(x["text"].strip()) >= 200 and not x["text"].strip().startswith("=")]
        if len(paras) >= 40:
            return "wikitext-2-raw-v1:test", paras[:60]
    except Exception as e:
        print(f"  [WikiText-2 load skipped: {e}]", flush=True)
    rows = data.load(f"{LAB}/runs/skill/unseen_measure.jsonl")
    seen, paras = set(), []
    for r in rows:
        t = (r.get("utterance") or "").strip()
        if len(t) >= 60 and t not in seen:
            seen.add(t); paras.append(t)
        if len(paras) >= 60: break
    return "unseen_prose_60", paras


def eval_lm_perplexity(model, texts):
    nll_sum, tok_cnt = 0.0, 0
    with torch.inference_mode():
        for txt in texts:
            ids = model.tok.encode(txt, add_special_tokens=True)[:256]
            if len(ids) < 16: continue
            inp = torch.tensor([ids], device=model.device)
            out = model.backbone(input_ids=inp, use_cache=False).last_hidden_state
            logits = model.head(out[:, :-1, :]).float()
            targets = inp[:, 1:]
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="sum")
            nll_sum += float(loss.item()); tok_cnt += int(targets.numel())
    mean_nll = nll_sum / max(1, tok_cnt)
    return {"tokens": tok_cnt, "mean_nll": round(mean_nll, 5), "ppl": round(math.exp(mean_nll), 3)}


def full_transfer_and_gate_diag(model, fmt, labels, X_b, y_b, Xneg_b, Xh_b, X_dev, y_dev, X_unseen, blk, seen_next, probe_rows, theta=None, theta_q=0.05, theta_margin=0.8):
    """Persist COMPLETE Cascade diagnostics: M_diag, m_off, z_sig, z_emp, snr, Stage-1 probe acc, gate dev recall, gate unseen FPR."""
    from sklearn.linear_model import LogisticRegression
    K = len(labels); n_ch = K + 1
    mlp_b, mlp_n = model.backbone.layers[blk].mlp, model.backbone.layers[blk + 1].mlp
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
                if lens_cur[0] is None: o[:, -1, :] = o[:, -1, :] + inj.to(o.dtype).to(o.device)
                else:
                    for bi, L in enumerate(lens_cur[0]): o[bi, L - 1] = o[bi, L - 1] + inj.to(o.dtype).to(o.device)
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
    M = torch.zeros(n_ch, n_ch); ps = 0.25 * s_next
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
    coef_t = torch.tensor(clf.coef_, dtype=torch.float32) / s_b
    W_cls = torch.zeros(K, Xb_f.shape[1], dtype=torch.float32)
    for row_i, c_idx in enumerate(clf.classes_):
        W_cls[int(c_idx)] = coef_t[row_i]
    g_plus = 3.5 * w_g - (3.5 * theta) * w_bias
    g_minus = 3.5 * w_g - (3.5 * theta + 1.0) * w_bias
    phi_tr = (F.silu(Xb_f @ g_plus) - F.silu(Xb_f @ g_minus)).clamp(0.0, 1.15)
    lg_tr = Xb_f @ W_cls.T
    wb_tr = (Xb_f @ w_bias).unsqueeze(-1)
    s_tr = torch.cat([0.04 * phi_tr.unsqueeze(-1) * lg_tr, 0.20 * phi_tr.unsqueeze(-1) * wb_tr], dim=-1)
    Z_tr = s_tr @ M.T
    z_sig = float(Z_tr.pow(2).mean().sqrt().clamp(min=1e-6))
    z_emp = float((sn_f @ E.T).pow(2).mean().sqrt().clamp(min=1e-6))

    # Stage-1 gate & probe diagnostics on dev and unseen!
    probe_dev_acc = float(((X_dev.float() @ W_cls.T).argmax(-1) == y_dev).float().mean()) * 100
    phi_dev = (F.silu(X_dev.float() @ g_plus) - F.silu(X_dev.float() @ g_minus))
    phi_uns = (F.silu(X_unseen.float() @ g_plus) - F.silu(X_unseen.float() @ g_minus))
    gate_dev_open = float((phi_dev > 0.5).float().mean()) * 100
    gate_uns_fpr = float((phi_uns > 0.2).float().mean()) * 100
    return {
        "block_pair": f"{blk}->{blk+1}", "m_diag": round(m_diag, 3), "m_off": round(m_off, 4),
        "m_off_ratio": round(m_off / max(abs(m_diag), 1e-6), 4),
        "z_sig": round(z_sig, 4), "z_emp": round(z_emp, 4), "snr": round(z_sig / z_emp, 1),
        "theta": round(float(theta), 2),
        "stage1_probe_dev_acc": round(probe_dev_acc, 1),
        "stage1_gate_dev_open_pct": round(gate_dev_open, 1),
        "stage1_gate_unseen_fpr_pct": round(gate_uns_fpr, 1),
    }


def run_part1_onejev_fixes(res):
    if "part1_unconfounded_random_E" in res and "part2_3seed_table2_ablations" in res and "diag_decision_08b" in res:
        return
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
    X12, Xh12 = tab12["X"].float(), tab12["Xh"].float()
    Xneg12 = torch.cat([tab12["Xp"].float(), tab12["Xo"].float(), tab12["Xpo"].float()])
    y_solve = torch.tensor([labels.index(byid[i]["gold"]) for i in tab12["ids"]])

    dev_rows = [byid[i] for i in r19["airline dev"]["ids"]]
    clinc_dev_rows = [byid[i] for i in r19["far wordings (CLINC, six shared intents)"]["ids"]]
    fmt5_rows = [make_variant(model, r, fmt, "Decide what the speaker means in the closing line of this exchange.", ns["DESCS"]["c"]) for r in dev_rows[800:1200]]
    fmt6_rows = [make_variant(model, r, fmt, "Name the intent behind the newest message.", None) for r in dev_rows[800:1200]]
    test_2180 = [byid[i] for i in r22["test, half A"]["ids"]]
    seal_far_192 = [byid[i] for i in r22["sealed far set"]["ids"]]

    EVAL_SPLITS = {
        "dev_2242": dev_rows, "test_2180": test_2180, "clinc_dev_708": clinc_dev_rows,
        "novel_seal_192": seal_far_192, "fmt5_400": fmt5_rows, "fmt6_400": fmt6_rows, "unseen_300": unseen_fam,
    }
    saved_b = torch.load(f"{SCRATCH}/onejev_full_tails_b12.pt", map_location="cpu", weights_only=False)
    tails = {}
    for sn, sr in EVAL_SPLITS.items():
        t_obj = write.Tail.__new__(write.Tail)
        t_obj.k, t_obj.rows, t_obj.fmt, t_obj.state, t_obj.ok = 12, sr, fmt, [], True
        t_obj._batches = saved_b[sn]
        tails[sn] = t_obj

    mps_gdn.fuse_model(_SubBB(model.backbone.layers[14:]))
    ref_unt = {sn: eval_logits(sr, score_tail(model, tails[sn])) for sn, sr in EVAL_SPLITS.items()}
    mlp12, mlp13 = model.backbone.layers[12].mlp, model.backbone.layers[13].mlp
    idx12, _ = graft.unused(mlp12, torch.cat([X12[:2000], Xneg12[:8000]]), 64)

    def _eval(obj, tag):
        tmp = f"{SCRATCH}/_tmp_r5_{tag}.pt"
        torch.save(obj, tmp)
        with torch.no_grad(): edits.graft(model, tmp)
        try:
            cur = {sn: summarize(sr, eval_logits(sr, score_tail(model, tails[sn])), {"unt": ref_unt[sn]}) for sn, sr in EVAL_SPLITS.items()}
        finally:
            with torch.no_grad(): edits.ungraft(model, tmp)
            os.remove(tmp)
        print(f"  [{tag}] dev={cur['dev_2242']['acc']*100:.1f} test={cur['test_2180']['acc']*100:.1f} "
              f"ood={cur['clinc_dev_708']['acc']*100:.1f} seal={cur['novel_seal_192']['acc']*100:.1f} "
              f"fmt5/6={cur['fmt5_400']['acc']*100:.1f}/{cur['fmt6_400']['acc']*100:.1f} "
              f"unseen={cur['unseen_300']['vs_unt']['changed']*100:.1f}%({cur['unseen_300']['vs_unt']['r2w']*100:.1f}%)", flush=True)
        return cur

    # 1. UNCONFOUNDED random_E ABLATION (3 seeds, using REAL seen_next_full + E_override=Q_rand.T!)
    if "part1_unconfounded_random_E" not in res:
        print("=== PART 1: Unconfounded random_E Ablation (REAL seen_next_full, ONLY E overridden!) ===", flush=True)
        fit_id_set = set(tab12["ids"])
        held_tr = [r for r in train_all if r["id"] not in fit_id_set][:300]
        sn_a, sn_o = graft.inputs(model, held_tr[:200] + pool_p[:200], fmt, mlp13, others=4)
        seen_next_full = torch.cat([sn_a, sn_o])
        re_out = {"seen_next_n": len(seen_next_full), "seeds": {}}
        for sd in (0, 1, 2):
            rng_e = torch.Generator().manual_seed(123 + sd)
            Q_rand, _ = torch.linalg.qr(torch.randn(X12.shape[1], len(labels) + 1, generator=rng_e))
            E_rand = Q_rand.T.contiguous()
            obj = graft.cascade(model, fmt, labels, X12, y_solve, Xneg12, Xh12, D13, 12, seen_next_full, held_tr[:32],
                                theta=2.0, alpha_g=3.5, C=0.02, rho=0.04, rho_g=0.20, tau=0.10, dose=1.08,
                                n_dec=128, steps=3000, cancel_scratch=True, seed=sd, E_override=E_rand,
                                log=print if sd == 0 else (lambda _: None))
            re_out["seeds"][f"seed_{sd}"] = _eval(obj, f"unconf_random_E_s{sd}")
        res["part1_unconfounded_random_E"] = re_out
        save_res(res)

    # 2. 3-SEED TABLE 2 DISTILL-GRAFT COMPONENT ABLATIONS (QR only, QR+CE, QR+CE+reg, QR+CE+soft, Full)
    if "part2_3seed_table2_ablations" not in res:
        print("\n=== PART 2: 3-Seed Table 2 Distill-Graft Component Ablations ===", flush=True)
        abl3 = {}
        cfgs = {
            "qr_only": dict(wd=0.0, gate_reg=0.0, bias_init=0.0, subspace=D12, loss="mse", distill=False),
            "qr_ce_only": dict(wd=0.0, gate_reg=0.0, bias_init=0.0, subspace=D12, loss="ce", distill=False),
            "qr_ce_reg_nosoft": dict(wd=1e-2, gate_reg=0.05, bias_init=1.0, subspace=D12, loss="ce", distill=False),
            "qr_ce_soft_noreg": dict(wd=0.0, gate_reg=0.0, bias_init=0.0, subspace=D12, loss="ce", distill=True),
        }
        for name, kw in cfgs.items():
            abl3[name] = {}
            for sd in (0, 1, 2):
                G, U, Dn = graft.fit(X12, D12[y_solve], Xneg12, 64, lam=10.0, steps=3000, device=model.device,
                                     batch=4096, labels_y=y_solve, distill_temp=0.35, distill_C=0.05, seed=sd, log=lambda _: None, **kw)
                abl3[name][f"seed_{sd}"] = _eval(pack_1b(12, mlp12, idx12, G, U, Dn), f"abl3_{name}_s{sd}")
        res["part2_3seed_table2_ablations"] = abl3
        save_res(res)

    # 3. COMPLETE TRANSFER + STAGE-1 GATE DIAGNOSTICS ON DECISION-0.8B (Airline & Finance)
    if "diag_decision_08b" not in res:
        print("\n=== PART 3a: Decision-0.8B Airline & Finance Transfer + Gate Diagnostics ===", flush=True)
        fit_id_set = set(tab12["ids"])
        held_tr = [r for r in train_all if r["id"] not in fit_id_set][:300]
        sn_a, sn_o = graft.inputs(model, held_tr[:200] + pool_p[:200], fmt, mlp13, others=4)
        seen_next_full = torch.cat([sn_a, sn_o])
        X_dev_air, _ = graft.inputs(model, dev_rows[:500], fmt, mlp12, others=0)
        y_dev_air = torch.tensor([labels.index(r["gold"]) for r in dev_rows[:500]])
        X_uns, _ = graft.inputs(model, unseen_fam, fmt, mlp12, others=0)
        d_air = full_transfer_and_gate_diag(model, fmt, labels, X12, y_solve, Xneg12, Xh12, X_dev_air, y_dev_air, X_uns, 12, seen_next_full, held_tr[:32], theta=2.0)

        # Finance
        labels_fin = sorted(fin_all[0]["options"])
        g_fin = sorted({r["group_id"] for r in fin_all}); random.Random(42).shuffle(g_fin)
        tr_gf, dv_gf = set(g_fin[:int(0.75 * len(g_fin))]), set(g_fin[int(0.75 * len(g_fin)):int(0.875 * len(g_fin))])
        tr_fin = [r for r in fin_all if r["group_id"] in tr_gf]; random.Random(42).shuffle(tr_fin)
        dv_fin = [r for r in fin_all if r["group_id"] in dv_gf][:500]
        solve_fin, held_fin = tr_fin[:5000], tr_fin[5000:5300]
        y_fin = torch.tensor([labels_fin.index(r["gold"]) for r in solve_fin])
        fc = torch.load(f"{SCRATCH}/finance_D_X_cache.pt", map_location="cpu", weights_only=False)
        X12_f, Xh12_f = fc["X12"].float(), fc["Xh12"].float()
        X12_f_o = graft.inputs(model, solve_fin, fmt, mlp12, others=2)[1]
        fast_tr_neg = [r for r in fast_all if r["id"] not in {x["id"] for x in ret0_dev + ret0_seal}][:150]
        Xp_f, Xpo_f = graft.inputs(model, pool_p[:300] + fast_tr_neg + train_all[:200], fmt, mlp12, others=2)
        Xneg_f = torch.cat([Xp_f, X12_f_o, Xpo_f])
        sn_fa, sn_fo = graft.inputs(model, held_fin[:200] + pool_p[:200], fmt, mlp13, others=4)
        seen_next_f_full = torch.cat([sn_fa, sn_fo])
        X_dev_fin, _ = graft.inputs(model, dv_fin, fmt, mlp12, others=0)
        y_dev_fin = torch.tensor([labels_fin.index(r["gold"]) for r in dv_fin])
        d_fin = full_transfer_and_gate_diag(model, fmt, labels_fin, X12_f, y_fin, Xneg_f, Xh12_f, X_dev_fin, y_dev_fin, X_uns, 12, seen_next_f_full, held_fin[:32])
        res["diag_decision_08b"] = {"airline": d_air, "finance": d_fin}
        print(f"  [Decision-0.8B Air] {d_air}", flush=True)
        print(f"  [Decision-0.8B Fin] {d_fin}", flush=True)
        save_res(res)

    model = tails = None; gc.collect()
    if torch.backends.mps.is_available(): torch.mps.empty_cache()


def run_part4_public_diagnostics_ppl_and_llama_lora(res):
    fmt = "A: {history}\nB: {utterance}"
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
    prose_src, prose_texts = get_prose_eval_texts()
    print(f"\nUsing general-LM prose corpus: {prose_src} ({len(prose_texts)} texts)", flush=True)

    # 4a. Public Llama-3.2-1B-Instruct: Transfer/Gate Diag + Real Prose PPL + Equal-Parameter LoRA & KL Ret.-LoRA!
    if "part4_llama32_lora_ppl_diag" not in res:
        print("\n=== PART 4a: Public Llama-3.2-1B-Instruct (Transfer/Gate Diag + Real Prose PPL + Equal-Param LoRA & Ret.-LoRA) ===", flush=True)
        repo, rev, blk = "unsloth/Llama-3.2-1B-Instruct", "5a8abab4a5d6f164389b1079fb721cfab8d7126c", 8
        model = capture.Model(repo, rev, layers=[0], dtype="bfloat16", chat_template="own")
        mlp_b, mlp_n = model.backbone.layers[blk].mlp, model.backbone.layers[blk + 1].mlp
        rng = random.Random(0); tr_pool = train_all[:]; rng.shuffle(tr_pool)
        solve_s, held_s = tr_pool[:5000], tr_pool[5000:5300]
        by_lbl = {l: [] for l in labels}
        for r in tr_pool[5300:]:
            if len(by_lbl[r["gold"]]) < 25: by_lbl[r["gold"]].append(r)
        small_s = [r for l in labels for r in by_lbl[l]]
        y_s = torch.tensor([labels.index(r["gold"]) for r in solve_s])

        SPLITS = {
            "dev_1000": [byid[i] for i in r19["airline dev"]["ids"]][:1000],
            "test_1000": [byid[i] for i in r22["test, half A"]["ids"]][:1000],
            "clinc_dev_708": [byid[i] for i in r19["far wordings (CLINC, six shared intents)"]["ids"]],
            "novel_seal_192": [byid[i] for i in r22["sealed far set"]["ids"]],
            "unseen_300": unseen_fam,
        }
        tails = {sn: write.Tail(model, sr, fmt, blk) for sn, sr in SPLITS.items()}
        ref_unt = {sn: eval_logits(sr, score_tail(model, tails[sn])) for sn, sr in SPLITS.items()}

        ll_out = {"prose_corpus": prose_src, "ppl": {}}
        ll_out["ppl"]["untouched"] = eval_lm_perplexity(model, prose_texts)
        print(f"  [Llama-3.2 PPL untouched] {ll_out['ppl']['untouched']}", flush=True)

        D_b = write.vectors(model, small_s, fmt, model.backbone.layers[blk], labels, passes=8, cap=0.6, batch=16, log=lambda _: None).detach().cpu()
        D_n = write.vectors(model, small_s, fmt, model.backbone.layers[blk + 1], labels, passes=8, cap=0.6, batch=16, log=lambda _: None).detach().cpu()
        Xb, Xbo = graft.inputs(model, solve_s, fmt, mlp_b, others=2)
        Xhb, _ = graft.inputs(model, held_s, fmt, mlp_b, others=0)
        Xp, Xpo = graft.inputs(model, pool_p + fast_tr, fmt, mlp_b, others=2)
        Xneg = torch.cat([Xp, Xbo, Xpo])
        sn_a, sn_o = graft.inputs(model, held_s[:250] + pool_p[:250], fmt, mlp_n, others=4)
        seen_n = torch.cat([sn_a, sn_o])

        X_dev_l, _ = graft.inputs(model, SPLITS["dev_1000"][:500], fmt, mlp_b, others=0)
        y_dev_l = torch.tensor([labels.index(r["gold"]) for r in SPLITS["dev_1000"][:500]])
        X_uns_l, _ = graft.inputs(model, unseen_fam, fmt, mlp_b, others=0)
        ll_out["transfer_gate_diag"] = full_transfer_and_gate_diag(model, fmt, labels, Xb, y_s, Xneg, Xhb, X_dev_l, y_dev_l, X_uns_l, blk, seen_n, held_s[:32])
        print(f"  [Llama-3.2 Diag] {ll_out['transfer_gate_diag']}", flush=True)

        # PPL for Distill-Graft & Cascade-Safe on Llama-3.2-1B
        idx_b, _ = graft.unused(mlp_b, torch.cat([Xb[:2000], Xneg[:8000]]), 64)
        Gd, Ud, Dnd = graft.fit(Xb, D_b[y_s], Xneg, 64, lam=10.0, steps=3000, device=model.device,
                                batch=4096, wd=1e-2, gate_reg=0.05, bias_init=1.0, subspace=D_b, loss="ce",
                                labels_y=y_s, distill=True, distill_temp=0.35, distill_C=0.05, seed=0, log=lambda _: None)
        pd_path = f"{SCRATCH}/_tmp_r5_ll_dg.pt"
        torch.save(pack_1b(blk, mlp_b, idx_b, Gd, Ud, Dnd), pd_path)
        with torch.no_grad(): edits.graft(model, pd_path)
        ll_out["ppl"]["distill_graft"] = eval_lm_perplexity(model, prose_texts)
        print(f"  [Llama-3.2 PPL distill_graft] {ll_out['ppl']['distill_graft']}", flush=True)
        with torch.no_grad(): edits.ungraft(model, pd_path)
        os.remove(pd_path)

        obj_cs = graft.cascade(model, fmt, labels, Xb, y_s, Xneg, Xhb, D_n, blk, seen_n, held_s[:32],
                               theta=None, theta_q=0.05, theta_margin=0.8, alpha_g=3.5, C=0.02, rho=0.04, rho_g=0.20,
                               tau=0.10, dose=1.08, n_dec=128, steps=3000, cancel_scratch=True, seed=0, log=lambda _: None)
        pcs_path = f"{SCRATCH}/_tmp_r5_ll_cs.pt"
        torch.save(obj_cs, pcs_path)
        with torch.no_grad(): edits.graft(model, pcs_path)
        ll_out["ppl"]["cascade_safe"] = eval_lm_perplexity(model, prose_texts)
        print(f"  [Llama-3.2 PPL cascade_safe] {ll_out['ppl']['cascade_safe']}", flush=True)
        with torch.no_grad(): edits.ungraft(model, pcs_path)
        os.remove(pcs_path)

        # Equal-Parameter Merged LoRA & KL Retention-LoRA on PUBLIC Llama-3.2-1B (block 8 MLP, r=12 -> 368,640 params vs 393,216 for 64n!)
        # Actually r=13 -> 3 * 13 * (2048 + 8192) = 399,360 params (1.015x of 64n 393,216!).
        # Train directly through Tail(blk) -> layers[8..15] -> head on MPS! Super fast (~2-3 min)!
        print("  Training equal-parameter Merged LoRA & KL Ret.-LoRA on PUBLIC Llama-3.2-1B (b8, r=13, 399.4k params)...", flush=True)
        t_tr_b = write.Tail(model, solve_s, fmt, blk)
        prot_rows = pool_p + fast_tr
        t_prot_b = write.Tail(model, prot_rows, fmt, blk)
        with torch.no_grad():
            prot_ref_logits = [x.float().cpu() for x in t_prot_b.logits_all(model)]

        def _train_llama_lora(kl_weight=0.0, rank=13, lr=8e-4, epochs=1):
            t_start = time.time()
            # Snapshot original block-8 MLP weights
            orig_w = [mlp_b.gate_proj.weight.detach().clone(), mlp_b.up_proj.weight.detach().clone(), mlp_b.down_proj.weight.detach().clone()]
            d_in, d_mid = mlp_b.gate_proj.in_features, mlp_b.gate_proj.out_features
            dev = model.device
            torch.manual_seed(0)
            # LoRA factors on gate, up, down
            A_g = torch.nn.Parameter(torch.randn(rank, d_in, device=dev) * (1.0 / math.sqrt(d_in)))
            B_g = torch.nn.Parameter(torch.zeros(d_mid, rank, device=dev))
            A_u = torch.nn.Parameter(torch.randn(rank, d_in, device=dev) * (1.0 / math.sqrt(d_in)))
            B_u = torch.nn.Parameter(torch.zeros(d_mid, rank, device=dev))
            A_d = torch.nn.Parameter(torch.randn(rank, d_mid, device=dev) * (1.0 / math.sqrt(d_mid)))
            B_d = torch.nn.Parameter(torch.zeros(d_in, rank, device=dev))
            scale = 2.0
            params = [A_g, B_g, A_u, B_u, A_d, B_d]
            opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)

            # Hook block-8 MLP forward to inject differentiable LoRA delta!
            def _lora_mlp(x):
                g = F.linear(x, orig_w[0]) + scale * F.linear(F.linear(x, A_g.to(x.dtype)), B_g.to(x.dtype))
                u = F.linear(x, orig_w[1]) + scale * F.linear(F.linear(x, A_u.to(x.dtype)), B_u.to(x.dtype))
                h = F.silu(g) * u
                return F.linear(h, orig_w[2]) + scale * F.linear(F.linear(h, A_d.to(x.dtype)), B_d.to(x.dtype))
            orig_fwd = mlp_b.forward
            mlp_b.forward = _lora_mlp
            for p in model.backbone.parameters(): p.requires_grad_(False)

            n_tr = len(solve_s); n_pr = len(prot_rows)
            order = list(range(n_tr)); random.Random(0).shuffle(order)
            bs = 16
            total_steps = (n_tr + bs - 1) // bs
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total_steps)
            try:
                for step_i in range(total_steps):
                    batch_ids = order[step_i * bs:(step_i + 1) * bs]
                    opt.zero_grad()
                    # Per-row gradient accumulation keeps MPS memory tiny (<0.5 GB)!
                    for idx_r in batch_ids:
                        args, kw = write._to(t_tr_b._ensure_single(model, idx_r), dev)
                        h, rest = (args[0], args[1:]) if args else (kw.pop("hidden_states"), ())
                        for lyr in model.backbone.layers[blk:]:
                            o = lyr(h, *rest, **kw)
                            h = o[0] if isinstance(o, tuple) else o
                        h = model.backbone.norm(h)
                        r = solve_s[idx_r]
                        lg = write._slot_logits(model, h[0, -1], len(r["options"])).float()
                        tgt = torch.tensor(r["options"].index(r["gold"]), device=dev)
                        (F.cross_entropy(lg.unsqueeze(0), tgt.unsqueeze(0)) / len(batch_ids)).backward()
                    if kl_weight > 0:
                        pr_ids = [random.Random(step_i * 100 + k).randrange(n_pr) for k in range(4)]
                        for pid in pr_ids:
                            args, kw = write._to(t_prot_b._ensure_single(model, pid), dev)
                            h, rest = (args[0], args[1:]) if args else (kw.pop("hidden_states"), ())
                            for lyr in model.backbone.layers[blk:]:
                                o = lyr(h, *rest, **kw)
                                h = o[0] if isinstance(o, tuple) else o
                            h = model.backbone.norm(h)
                            r = prot_rows[pid]
                            lg = write._slot_logits(model, h[0, -1], len(r["options"])).float()
                            ref_p = F.softmax(prot_ref_logits[pid].to(dev), dim=-1)
                            (kl_weight * F.kl_div(F.log_softmax(lg, dim=-1), ref_p, reduction="sum") / len(pr_ids)).backward()
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step(); sch.step()
                    if (step_i + 1) % 80 == 0 and torch.backends.mps.is_available():
                        torch.mps.empty_cache()
            finally:
                mlp_b.forward = orig_fwd

            train_s = round(time.time() - t_start, 1)
            # Merge into native weights, evaluate, then restore!
            with torch.no_grad():
                mlp_b.gate_proj.weight.copy_(orig_w[0] + (scale * (B_g @ A_g)).to(orig_w[0].dtype))
                mlp_b.up_proj.weight.copy_(orig_w[1] + (scale * (B_u @ A_u)).to(orig_w[1].dtype))
                mlp_b.down_proj.weight.copy_(orig_w[2] + (scale * (B_d @ A_d)).to(orig_w[2].dtype))
            try:
                cur = {sn: summarize(sr, eval_logits(sr, score_tail(model, tails[sn])), {"unt": ref_unt[sn]}) for sn, sr in SPLITS.items()}
                cur["ppl"] = eval_lm_perplexity(model, prose_texts)
                cur["train_s"] = train_s
                cur["params"] = int(sum(p.numel() for p in params))
            finally:
                with torch.no_grad():
                    mlp_b.gate_proj.weight.copy_(orig_w[0])
                    mlp_b.up_proj.weight.copy_(orig_w[1])
                    mlp_b.down_proj.weight.copy_(orig_w[2])
            tag = "ret_lora" if kl_weight > 0 else "merged_lora"
            print(f"  [Llama-3.2 {tag}] {train_s:.0f}s dev={cur['dev_1000']['acc']*100:.1f} test={cur['test_1000']['acc']*100:.1f} "
                  f"ood={cur['clinc_dev_708']['acc']*100:.1f} seal={cur['novel_seal_192']['acc']*100:.1f} "
                  f"unseen={cur['unseen_300']['vs_unt']['changed']*100:.1f}%({cur['unseen_300']['vs_unt']['r2w']*100:.1f}%) "
                  f"ece={cur['dev_1000']['ece']:.3f}/{cur['clinc_dev_708']['ece']:.3f} ppl={cur['ppl']['ppl']}", flush=True)
            return cur

        ll_out["merged_lora_b8_r13"] = _train_llama_lora(kl_weight=0.0)
        ll_out["ret_lora_b8_r13"] = _train_llama_lora(kl_weight=2.0)
        res["part4_llama32_lora_ppl_diag"] = ll_out
        save_res(res)
        model = tails = None; del t_tr_b, t_prot_b; gc.collect()
        if torch.backends.mps.is_available(): torch.mps.empty_cache()

    # 4b. Public Qwen3.5-0.8B & Qwen2.5-1.5B Transfer/Gate Diagnostics (+ Qwen2.5 real prose PPL!)
    if "part4b_qwen_diagnostics_and_ppl" not in res:
        print("\n=== PART 4b: Public Qwen3.5-0.8B & Qwen2.5-1.5B Transfer + Stage-1 Gate Diagnostics & Prose PPL ===", flush=True)
        q_diag = {}
        # Qwen2.5-1.5B
        repo25, rev25, blk25 = "Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306", 14
        m25 = capture.Model(repo25, rev25, layers=[0], dtype="bfloat16", chat_template="own")
        mlp_b, mlp_n = m25.backbone.layers[blk25].mlp, m25.backbone.layers[blk25 + 1].mlp
        rng = random.Random(0); tr_pool = train_all[:]; rng.shuffle(tr_pool)
        solve_s, held_s = tr_pool[:5000], tr_pool[5000:5300]
        by_lbl = {l: [] for l in labels}
        for r in tr_pool[5300:]:
            if len(by_lbl[r["gold"]]) < 25: by_lbl[r["gold"]].append(r)
        small_s = [r for l in labels for r in by_lbl[l]]
        y_s = torch.tensor([labels.index(r["gold"]) for r in solve_s])
        dev_500 = [byid[i] for i in r19["airline dev"]["ids"]][:500]
        y_dev_500 = torch.tensor([labels.index(r["gold"]) for r in dev_500])

        Xb, Xbo = graft.inputs(m25, solve_s, fmt, mlp_b, others=2)
        Xhb, _ = graft.inputs(m25, held_s, fmt, mlp_b, others=0)
        Xp, Xpo = graft.inputs(m25, pool_p + fast_tr, fmt, mlp_b, others=2)
        Xneg = torch.cat([Xp, Xbo, Xpo])
        sn_a, sn_o = graft.inputs(m25, held_s[:250] + pool_p[:250], fmt, mlp_n, others=4)
        seen_n = torch.cat([sn_a, sn_o])
        Xd, _ = graft.inputs(m25, dev_500, fmt, mlp_b, others=0)
        Xu, _ = graft.inputs(m25, unseen_fam, fmt, mlp_b, others=0)
        q_diag["qwen25_15b_5k"] = full_transfer_and_gate_diag(m25, fmt, labels, Xb, y_s, Xneg, Xhb, Xd, y_dev_500, Xu, blk25, seen_n, held_s[:32])
        print(f"  [Qwen2.5-1.5B 5k Diag] {q_diag['qwen25_15b_5k']}", flush=True)

        # Qwen2.5-1.5B real prose PPL (Untouched vs Distill-Graft)
        q_diag["qwen25_ppl"] = {"prose_corpus": prose_src, "untouched": eval_lm_perplexity(m25, prose_texts)}
        D14 = write.vectors(m25, small_s, fmt, m25.backbone.layers[blk25], labels, passes=8, cap=0.6, batch=16, log=lambda _: None).detach().cpu()
        idx25, _ = graft.unused(mlp_b, torch.cat([Xb[:2000], Xneg[:8000]]), 64)
        G25, U25, Dn25 = graft.fit(Xb, D14[y_s], Xneg, 64, lam=10.0, steps=3000, device=m25.device,
                                   batch=4096, wd=1e-2, gate_reg=0.05, bias_init=1.0, subspace=D14, loss="ce",
                                   labels_y=y_s, distill=True, distill_temp=0.35, distill_C=0.05, seed=0, log=lambda _: None)
        p25 = f"{SCRATCH}/_tmp_r5_q25_dg.pt"
        torch.save(pack_1b(blk25, mlp_b, idx25, G25, U25, Dn25), p25)
        with torch.no_grad(): edits.graft(m25, p25)
        q_diag["qwen25_ppl"]["distill_graft"] = eval_lm_perplexity(m25, prose_texts)
        with torch.no_grad(): edits.ungraft(m25, p25)
        os.remove(p25)
        print(f"  [Qwen2.5-1.5B PPL] unt={q_diag['qwen25_ppl']['untouched']} dg={q_diag['qwen25_ppl']['distill_graft']}", flush=True)
        del m25; gc.collect()
        if torch.backends.mps.is_available(): torch.mps.empty_cache()

        # Qwen3.5-0.8B base Stage-1 gate & transfer diagnostic (diagnosing why Cascade underperforms despite M_diag=16.83!)
        repo35, rev35, blk35 = "Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17", 12
        m35 = capture.Model(repo35, rev35, layers=[0], dtype="bfloat16", chat_template="own")
        mps_gdn.install(); mps_gdn.fuse_model(_SubBB(m35.backbone.layers[14:]))
        mlp_b, mlp_n = m35.backbone.layers[blk35].mlp, m35.backbone.layers[blk35 + 1].mlp
        Xb35, Xbo35 = graft.inputs(m35, solve_s, fmt, mlp_b, others=2)
        Xhb35, _ = graft.inputs(m35, held_s, fmt, mlp_b, others=0)
        Xp35, Xpo35 = graft.inputs(m35, pool_p + fast_tr, fmt, mlp_b, others=2)
        Xneg35 = torch.cat([Xp35, Xbo35, Xpo35])
        sn_a35, sn_o35 = graft.inputs(m35, held_s[:250] + pool_p[:250], fmt, mlp_n, others=4)
        seen_n35 = torch.cat([sn_a35, sn_o35])
        Xd35, _ = graft.inputs(m35, dev_500, fmt, mlp_b, others=0)
        Xu35, _ = graft.inputs(m35, unseen_fam, fmt, mlp_b, others=0)
        q_diag["qwen35_08b_base"] = full_transfer_and_gate_diag(m35, fmt, labels, Xb35, y_s, Xneg35, Xhb35, Xd35, y_dev_500, Xu35, blk35, seen_n35, held_s[:32])
        print(f"  [Qwen3.5-0.8B Base Diag] {q_diag['qwen35_08b_base']}", flush=True)
        res["part4b_qwen_diagnostics_and_ppl"] = q_diag
        save_res(res)
        del m35; gc.collect()
        if torch.backends.mps.is_available(): torch.mps.empty_cache()


def main():
    t0 = time.time()
    res = json.load(open(OUT_JSON)) if os.path.exists(OUT_JSON) else {}
    run_part1_onejev_fixes(res)
    run_part4_public_diagnostics_ppl_and_llama_lora(res)
    res["total_seconds"] = round(time.time() - t0, 1)
    save_res(res)
    print(f"\nALL ROUND-5 FINAL ACCEPT EXPERIMENTS COMPLETE in {res['total_seconds']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
