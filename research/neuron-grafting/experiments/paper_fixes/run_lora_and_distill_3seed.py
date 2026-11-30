"""Complete OneJev 0.8B missing 3-seed runs + memory-safe equal-parameter Merged LoRA / Retention-LoRA.

Reuses cached `onejev_full_tails_b12.pt` (loads in ~2s) and fuses read-only downstream layers[14:] for eval.
Runs:
1. 3-seed 1-block MSE graft (64n, 196,608 params, 10k equal-data)
2. 3-seed 1-block Subspace Probe-Distilled graft (64n, 196,608 params, 10k equal-data)
3. 3-seed 1-block Subspace Probe-Distilled graft +w4x (64n, symmetric +w4x ablation)
4. Memory-safe (micro-batch=4, grad_accum=4) Equal-Parameter Merged LoRA & Retention-LoRA:
   - b12 rank=14 (193,536 params, matched to 64-neuron single-block graft)
   - b12+b13 rank=17 (470,016 params, matched to 152-neuron cascade)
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
MODEL_PATH = os.environ.get("DECISION_08B", os.path.abspath(os.path.join(LAB, "..", "wisetrim-decision-0.8b", "model")))  # private checkpoint: a sibling checkout, or set DECISION_08B
OUT_JSON = f"{SCRATCH}/paper_fixes_onejev_part2.json"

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
            "w2r": round(float(((ref["hit"] == 0) & (res["hit"] == 1)).mean()), 4),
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
        "threshold": round(best_th, 3),
        "dev_n": int(eval_m.sum()),
        "dev_auto": round(float(em.mean()) * 100, 1),
        "dev_prec": round(float(dev_res["hit"][eval_m][em].mean()) * 100, 1) if em.any() else None,
        "ood_auto": round(float(om.mean()) * 100, 1),
        "ood_prec": round(float(ood_res["hit"][om].mean()) * 100, 1) if om.any() else None,
    }


def score_tail(model, tail):
    return [x.float().cpu() for x in tail.logits_all(model)]


def train_lora_lowmem(model, fmt, solve_rows, protect_rows, layers, rank, retention_weight=0.0,
                      lr=8e-4, epochs=1, micro_bs=4, grad_accum=4, seed=0):
    """Memory-safe equal-parameter LoRA on specified MLP layers (peak MPS RAM < 3.5 GiB).
    Requires UN-FUSED layers[12:] so standard PyTorch autograd runs cleanly!"""
    torch.manual_seed(seed)
    rng = random.Random(seed)
    dev = model.device
    P = {}
    hooks = []
    for bi in layers:
        mlp = model.backbone.layers[bi].mlp
        for name in ("gate_proj", "up_proj", "down_proj"):
            lin = getattr(mlp, name)
            A = (torch.randn(rank, lin.in_features, device=dev) / (lin.in_features ** 0.5)).requires_grad_()
            B = torch.zeros(lin.out_features, rank, device=dev, requires_grad=True)
            P[(bi, name)] = (A, B)
    params = [p for ab in P.values() for p in ab]
    n_params = sum(p.numel() for p in params)

    def _attach():
        for (bi, name), (A, B) in P.items():
            lin = getattr(model.backbone.layers[bi].mlp, name)
            hooks.append(lin.register_forward_hook(lambda m, i, o, A=A, B=B: o + ((i[0].float() @ A.T) @ B.T).to(o.dtype)))

    def _detach():
        for hk in hooks:
            hk.remove()
        hooks.clear()

    # Pre-cache protect rows once (256 rows, micro-batches of 4)
    prot_batches = []
    if retention_weight > 0:
        prot_sub = protect_rows[:256]
        pt = write.Tail(model, prot_sub, fmt, 12)
        with torch.inference_mode():
            base_lgs = score_tail(model, pt)
        for grp, lens, h_cpu, pe_cpu in pt._batches:
            for s0 in range(0, len(grp), micro_bs):
                sub_g = grp[s0:s0 + micro_bs]
                sub_l = lens[s0:s0 + micro_bs]
                max_l = max(sub_l)
                sub_h = h_cpu[s0:s0 + micro_bs, :max_l].clone()
                sub_pe = tuple(t[:, :max_l].clone() if t.ndim == 3 and t.shape[0] == 1 else t[s0:s0 + micro_bs, :max_l].clone() for t in pe_cpu) if pe_cpu is not None else None
                sub_ref = [base_lgs[idx] for idx in sub_g]
                prot_batches.append((sub_l, sub_h, sub_pe, sub_ref))
        del pt

    eff_bs = micro_bs * grad_accum
    n_opt_steps = max(1, epochs * ((len(solve_rows) + eff_bs - 1) // eff_bs))
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, n_opt_steps)

    t0 = time.time()
    micro_i = 0
    opt_i = 0
    opt.zero_grad(set_to_none=True)
    for ep in range(epochs):
        order = solve_rows[:]
        rng.shuffle(order)
        chunk_sz = 1000
        for c0 in range(0, len(order), chunk_sz):
            sub = order[c0:c0 + chunk_sz]
            _detach()
            tail = write.Tail(model, sub, fmt, 12)
            # Slice tail batches into micro-batches of <= micro_bs
            mb_list = []
            for grp, lens, h_cpu, pe_cpu in tail._batches:
                for s0 in range(0, len(grp), micro_bs):
                    sub_g = grp[s0:s0 + micro_bs]
                    sub_l = lens[s0:s0 + micro_bs]
                    max_l = max(sub_l)
                    sub_h = h_cpu[s0:s0 + micro_bs, :max_l]
                    sub_pe = tuple(t[:, :max_l] if t.ndim == 3 and t.shape[0] == 1 else t[s0:s0 + micro_bs, :max_l] for t in pe_cpu) if pe_cpu is not None else None
                    mb_list.append((sub_g, sub_l, sub_h, sub_pe))
            rng.shuffle(mb_list)
            _attach()
            for sub_g, sub_l, sub_h, sub_pe in mb_list:
                h = sub_h.to(dev)
                pe = tuple(t.to(dev) for t in sub_pe) if sub_pe is not None else None
                for lyr in model.backbone.layers[12:]:
                    out = lyr(h, position_embeddings=pe) if pe is not None else lyr(h)
                    h = out[0] if isinstance(out, tuple) else out
                ar = torch.arange(len(sub_g), device=dev)
                end = torch.tensor([L - 1 for L in sub_l], device=dev)
                hf = model.backbone.norm(h)[ar, end]
                lg = model.slot_logits(hf)
                losses = []
                for k_i, r_idx in enumerate(sub_g):
                    r = sub[r_idx]
                    k_opt = len(r["options"])
                    g = r["options"].index(r["gold"])
                    losses.append(-F.log_softmax(lg[k_i, :k_opt], -1)[g])
                loss = torch.stack(losses).mean() / grad_accum
                loss.backward()
                del h, hf, lg, loss

                if retention_weight > 0 and prot_batches:
                    p_l, p_h, p_pe, p_ref = prot_batches[micro_i % len(prot_batches)]
                    ph = p_h.to(dev)
                    ppe = tuple(t.to(dev) for t in p_pe) if p_pe is not None else None
                    for lyr in model.backbone.layers[12:]:
                        pout = lyr(ph, position_embeddings=ppe) if ppe is not None else lyr(ph)
                        ph = pout[0] if isinstance(pout, tuple) else pout
                    par = torch.arange(len(p_l), device=dev)
                    pend = torch.tensor([L - 1 for L in p_l], device=dev)
                    plg = model.slot_logits(model.backbone.norm(ph)[par, pend])
                    kl_list = []
                    for k_i, ref_l in enumerate(p_ref):
                        ref_d = ref_l.to(dev)
                        cur_l = plg[k_i, :len(ref_d)]
                        kl_list.append(F.kl_div(F.log_softmax(cur_l, -1), torch.softmax(ref_d, -1), reduction="sum"))
                    kl_loss = (retention_weight * torch.stack(kl_list).mean()) / grad_accum
                    kl_loss.backward()
                    del ph, plg, kl_loss

                micro_i += 1
                if micro_i % grad_accum == 0:
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
                    sch.step()
                    opt.zero_grad(set_to_none=True)
                    opt_i += 1
                    if dev.type == "mps" and opt_i % 16 == 0:
                        torch.mps.empty_cache()
            del tail, mb_list
            gc.collect()
            if dev.type == "mps":
                torch.mps.empty_cache()
    if micro_i % grad_accum != 0:
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
    _detach()
    train_s = round(time.time() - t0, 1)
    deltas = {}
    with torch.no_grad():
        for (bi, name), (A, B) in P.items():
            deltas[(bi, name)] = (B.detach().float() @ A.detach().float()).cpu()
    P = params = opt = None
    if dev.type == "mps":
        torch.mps.empty_cache()
    return deltas, n_params, train_s


def apply_deltas(model, deltas, sign=1.0):
    with torch.no_grad():
        for (bi, name), dW in deltas.items():
            w = getattr(model.backbone.layers[bi].mlp, name).weight
            w.add_((sign * dW).to(w.device, dtype=w.dtype))


def main():
    t0 = time.time()
    os.chdir(LAB)
    ns = {}
    exec(open(f"{CF}/variants_src.txt").read().replace('DESCS = {"human": HUMAN,', "DESCS = {"), ns)
    fmt = "A: {history}\nB: {utterance}"
    model = capture.Model(MODEL_PATH, None, layers=[12], dtype="bfloat16")
    # Freeze base model weights so autograd never stores param grads for frozen layers!
    for p in model.backbone.parameters():
        p.requires_grad_(False)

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
    pool_p = data.load(f"{LAB}/runs/skill/pool2_rows.jsonl")[:200]

    every = train_all + dev_all + test_all + novel_dev + novel_seal
    byid = {r["id"]: r for r in every}
    labels = sorted(train_all[0]["options"])

    tab12 = torch.load(f"{CF}/h113/h113_table.pt", map_location="cpu", weights_only=False)
    r19 = json.load(open(f"{CF}/h119/h119_rows.json"))
    r22 = json.load(open(f"{CF}/h122/h122_rows.json"))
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
    Xneg12 = torch.cat([tab12["Xp"].float(), tab12["Xo"].float(), tab12["Xpo"].float()])
    D12 = tab12["D"].float()
    Xw4, yw4 = Xw.repeat(4, 1), yw.repeat(4)

    dev_rows = [byid[i] for i in r19["airline dev"]["ids"]]
    clinc_dev_rows = [byid[i] for i in r19["far wordings (CLINC, six shared intents)"]["ids"]]
    fmt5_rows = [make_variant(model, r, fmt, "Decide what the speaker means in the closing line of this exchange.", ns["DESCS"]["c"])
                 for r in dev_rows[800:1200]]
    fmt6_rows = [make_variant(model, r, fmt, "Name the intent behind the newest message.", None)
                 for r in dev_rows[800:1200]]
    test_2180 = [byid[i] for i in r22["test, half A"]["ids"]]
    seal_far_192 = [byid[i] for i in r22["sealed far set"]["ids"]]

    EVAL_SPLITS = {
        "dev_2242": dev_rows,
        "clinc_dev_708": clinc_dev_rows,
        "fmt5_400": fmt5_rows,
        "fmt6_400": fmt6_rows,
        "unseen_300": unseen_fam,
        "ret0_dev_124": ret0_dev,
        "ret1_dev_150": ret1_dev,
        "test_2180": test_2180,
        "novel_seal_192": seal_far_192,
        "ret0_seal_181": ret0_seal,
        "ret1_seal_159": ret1_seal,
        "clinc_fin_300": clinc_fin,
    }

    saved_b = torch.load(f"{SCRATCH}/onejev_full_tails_b12.pt", map_location="cpu", weights_only=False)
    tails = {}
    for sname, srows in EVAL_SPLITS.items():
        t_obj = write.Tail.__new__(write.Tail)
        t_obj.k, t_obj.rows, t_obj.fmt, t_obj.state, t_obj.ok = 12, srows, fmt, [], True
        t_obj._batches = saved_b[sname]
        tails[sname] = t_obj

    # FIRST: Run LoRA while layers[12:] are UNFUSED (standard PyTorch autograd works!)
    ref_unt = {sn: eval_logits(srows, score_tail(model, tails[sn])) for sn, srows in EVAL_SPLITS.items()}
    results = {}

    print("=== PART A: Memory-Safe Equal-Parameter Merged LoRA & Retention-LoRA ===", flush=True)
    prot_rows = pool_p + ret0_dev[:100] + ret1_dev[:100]
    lora_configs = [
        ("lora_b12_r14", [12], 14, 0.0),         # 193,536 params (matched to 64n single-block 196,608)
        ("lora_ret_b12_r14", [12], 14, 2.0),     # 193,536 params + KL retention
        ("lora_b12_13_r17", [12, 13], 17, 0.0),  # 470,016 params (matched to 152n cascade 466,944)
        ("lora_ret_b12_13_r17", [12, 13], 17, 2.0),
    ]
    for lname, lyrs, rk, rw in lora_configs:
        deltas, n_p, tr_s = train_lora_lowmem(model, fmt, fit_rows_12fmt, prot_rows, lyrs, rk,
                                              retention_weight=rw, lr=8e-4, epochs=1, micro_bs=4, grad_accum=4, seed=0)
        apply_deltas(model, deltas, +1.0)
        try:
            out_l = {"params": n_p, "train_s": tr_s, "layers": lyrs, "rank": rk, "retention_weight": rw}
            res_map = {}
            for sn, srows in EVAL_SPLITS.items():
                res_map[sn] = eval_logits(srows, score_tail(model, tails[sn]))
                out_l[sn] = summarize(srows, res_map[sn], {"unt": ref_unt[sn]})
            out_l["automation"] = automation_line(dev_rows, res_map["dev_2242"], res_map["clinc_dev_708"])
        finally:
            apply_deltas(model, deltas, -1.0)
        results[lname] = out_l
        print(f"  [{lname}] ({n_p}p, {tr_s}s) dev={out_l['dev_2242']['acc']*100:.1f}% test2180={out_l['test_2180']['acc']*100:.1f}% "
              f"ood={out_l['clinc_dev_708']['acc']*100:.1f}% seal={out_l['novel_seal_192']['acc']*100:.1f}% "
              f"fmt5={out_l['fmt5_400']['acc']*100:.1f}% fmt6={out_l['fmt6_400']['acc']*100:.1f}% "
              f"unseen_chg={out_l['unseen_300']['vs_unt']['changed']*100:.1f}%(r2w={out_l['unseen_300']['vs_unt']['r2w']*100:.1f}%) "
              f"ret1={out_l['ret1_dev_150']['acc']*100:.1f}% ece={out_l['dev_2242']['ece']:.3f}", flush=True)
        json.dump(results, open(OUT_JSON, "w"), indent=2)

    # NOW fuse read-only layers[14:] for fast eval of 3-seed single-block grafts!
    mps_gdn.fuse_model(_SubBB(model.backbone.layers[14:]))
    mlp12 = model.backbone.layers[12].mlp
    idx12, sh12 = graft.unused(mlp12, torch.cat([X12[:2000], Xneg12[:8000]]), 64)

    def _eval_1b(G, U, Dn, tag):
        obj = {"block": 12, "neurons": idx12, "gate": G, "up": U, "down": Dn,
               "was": edits.rows_sha(mlp12, idx12),
               "old": [mlp12.gate_proj.weight[idx12].detach().cpu(), mlp12.up_proj.weight[idx12].detach().cpu(), mlp12.down_proj.weight[:, idx12].detach().cpu()]}
        tmp = f"{SCRATCH}/_tmp_{tag}.pt"
        torch.save(obj, tmp)
        with torch.no_grad():
            edits.graft(model, tmp)
        try:
            out_m = {"unused_share": sh12}
            res_map = {}
            for sn, srows in EVAL_SPLITS.items():
                res_map[sn] = eval_logits(srows, score_tail(model, tails[sn]))
                out_m[sn] = summarize(srows, res_map[sn], {"unt": ref_unt[sn]})
            out_m["automation"] = automation_line(dev_rows, res_map["dev_2242"], res_map["clinc_dev_708"])
        finally:
            with torch.no_grad():
                edits.ungraft(model, tmp)
            os.remove(tmp)
        print(f"  [{tag}] dev={out_m['dev_2242']['acc']*100:.1f}% test2180={out_m['test_2180']['acc']*100:.1f}% "
              f"ood={out_m['clinc_dev_708']['acc']*100:.1f}% seal={out_m['novel_seal_192']['acc']*100:.1f}% "
              f"fmt5={out_m['fmt5_400']['acc']*100:.1f}% fmt6={out_m['fmt6_400']['acc']*100:.1f}% "
              f"unseen_chg={out_m['unseen_300']['vs_unt']['changed']*100:.1f}% ece={out_m['dev_2242']['ece']:.3f} ood_ece={out_m['clinc_dev_708']['ece']:.3f}", flush=True)
        return out_m

    print("=== PART B: 3-Seed Single-Block MSE, Distill-Graft (10k), and Distill-Graft (+w4x) ===", flush=True)
    results["one_block_mse_10k_3seed"] = {}
    for sd in (0, 1, 2):
        G, U, Dn = graft.fit(X12, D12[y_solve], Xneg12, 64, lam=10.0, steps=3000, device=model.device,
                             batch=4096, wd=0.0, gate_reg=0.0, bias_init=0.0, seed=sd, log=lambda _: None)
        results["one_block_mse_10k_3seed"][f"seed_{sd}"] = _eval_1b(G, U, Dn, f"1b_mse_s{sd}")
    json.dump(results, open(OUT_JSON, "w"), indent=2)

    results["distill_1block_10k_3seed"] = {}
    for sd in (0, 1, 2):
        G, U, Dn = graft.fit(X12, D12[y_solve], Xneg12, 64, lam=10.0, steps=3000, device=model.device,
                             batch=4096, wd=1e-2, gate_reg=0.05, bias_init=1.0, subspace=D12,
                             loss="ce", labels_y=y_solve, distill=True, distill_temp=0.35, distill_C=0.05, seed=sd, log=lambda _: None)
        results["distill_1block_10k_3seed"][f"seed_{sd}"] = _eval_1b(G, U, Dn, f"distill_10k_s{sd}")
    json.dump(results, open(OUT_JSON, "w"), indent=2)

    X12_w4, y12_w4 = torch.cat([X12, Xw4]), torch.cat([y_solve, yw4])
    results["distill_1block_10k_w4x_3seed"] = {}
    for sd in (0, 1, 2):
        G, U, Dn = graft.fit(X12_w4, D12[y12_w4], Xneg12, 64, lam=10.0, steps=3000, device=model.device,
                             batch=4096, wd=1e-2, gate_reg=0.05, bias_init=1.0, subspace=D12,
                             loss="ce", labels_y=y12_w4, distill=True, distill_temp=0.35, distill_C=0.05, seed=sd, log=lambda _: None)
        results["distill_1block_10k_w4x_3seed"][f"seed_{sd}"] = _eval_1b(G, U, Dn, f"distill_w4x_s{sd}")

    results["total_seconds"] = round(time.time() - t0, 1)
    json.dump(results, open(OUT_JSON, "w"), indent=2)
    print(f"\nPART 2 COMPLETE in {results['total_seconds']}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
