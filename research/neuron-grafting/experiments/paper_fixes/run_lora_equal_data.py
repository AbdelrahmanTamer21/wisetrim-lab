"""Equal-parameter Merged LoRA & Retention-LoRA on OneJev 0.8B (10k equal-data, micro_bs=8, grad_accum=2).
Logs progress every 2,000 rows so runtime is transparent.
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
from torch.utils.checkpoint import checkpoint

LAB = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
CF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cf_iter")
SCRATCH = os.path.dirname(os.path.abspath(__file__))
RUN = f"{LAB}/runs/multidogo-airline-ea0936679dd5"
MODEL_PATH = os.environ.get("DECISION_08B", os.path.abspath(os.path.join(LAB, "..", "wisetrim-decision-0.8b", "model")))  # private checkpoint: a sibling checkout, or set DECISION_08B
OUT_JSON = f"{SCRATCH}/paper_fixes_onejev_lora.json"

sys.path.insert(0, LAB)
from wisetrim_lab import capture, data, graft, mps_gdn, write  # noqa: E402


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
        "threshold": round(best_th, 3), "dev_n": int(eval_m.sum()),
        "dev_auto": round(float(em.mean()) * 100, 1),
        "dev_prec": round(float(dev_res["hit"][eval_m][em].mean()) * 100, 1) if em.any() else None,
        "ood_auto": round(float(om.mean()) * 100, 1),
        "ood_prec": round(float(ood_res["hit"][om].mean()) * 100, 1) if om.any() else None,
    }


def score_tail(model, tail):
    return [x.float().cpu() for x in tail.logits_all(model)]


def train_lora_chunked(model, fmt, solve_rows, protect_rows, layers, rank, retention_weight=0.0,
                       lr=8e-4, micro_bs=8, grad_accum=2, seed=0):
    """Equal-parameter LoRA on MLP layers, checkpointing frozen blocks 0..11 once across configs."""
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

    # Pre-cache protect rows once
    prot_batches = []
    if retention_weight > 0:
        prot_sub = protect_rows[:256]
        pt = write.Tail(model, prot_sub, fmt, 12)
        with torch.inference_mode():
            base_lgs = score_tail(model, pt)
        for grp, lens, h_cpu, pe_cpu in pt._batches:
            for s0 in range(0, len(grp), micro_bs):
                sub_g, sub_l = grp[s0:s0 + micro_bs], lens[s0:s0 + micro_bs]
                max_l = max(sub_l)
                sub_h = h_cpu[s0:s0 + micro_bs, :max_l].clone()
                sub_pe = tuple(t[:, :max_l].clone() if t.ndim == 3 and t.shape[0] == 1 else t[s0:s0 + micro_bs, :max_l].clone() for t in pe_cpu) if pe_cpu is not None else None
                prot_batches.append((sub_l, sub_h, sub_pe, [base_lgs[idx] for idx in sub_g]))
        del pt

    eff_bs = micro_bs * grad_accum
    n_opt_steps = max(1, (len(solve_rows) + eff_bs - 1) // eff_bs)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, n_opt_steps)

    t0 = time.time()
    micro_i = 0
    opt.zero_grad(set_to_none=True)
    order = solve_rows[:]
    rng.shuffle(order)
    chunk_sz = 2000
    for c0 in range(0, len(order), chunk_sz):
        sub = order[c0:c0 + chunk_sz]
        _detach()
        tail = write.Tail(model, sub, fmt, 12)
        mb_list = []
        for grp, lens, h_cpu, pe_cpu in tail._batches:
            for s0 in range(0, len(grp), micro_bs):
                sub_g, sub_l = grp[s0:s0 + micro_bs], lens[s0:s0 + micro_bs]
                max_l = max(sub_l)
                sub_h = h_cpu[s0:s0 + micro_bs, :max_l]
                sub_pe = tuple(t[:, :max_l] if t.ndim == 3 and t.shape[0] == 1 else t[s0:s0 + micro_bs, :max_l] for t in pe_cpu) if pe_cpu is not None else None
                mb_list.append((sub_g, sub_l, sub_h, sub_pe))
        rng.shuffle(mb_list)
        _attach()
        for sub_g, sub_l, sub_h, sub_pe in mb_list:
            h = sub_h.to(dev)
            pe = tuple(t.to(dev) for t in sub_pe) if sub_pe is not None else None
            for li, lyr in enumerate(model.backbone.layers[12:], start=12):
                def _run_lyr(x, _lyr=lyr, _pe=pe):
                    out = _lyr(x, position_embeddings=_pe) if _pe is not None else _lyr(x)
                    return out[0] if isinstance(out, tuple) else out
                h = checkpoint(_run_lyr, h, use_reentrant=False) if (li >= 13 and h.requires_grad) else _run_lyr(h)
            ar = torch.arange(len(sub_g), device=dev)
            end = torch.tensor([L - 1 for L in sub_l], device=dev)
            hf = model.backbone.norm(h)[ar, end]
            lg = model.slot_logits(hf)
            losses = [-F.log_softmax(lg[k_i, :len(sub[r_idx]["options"])], -1)[sub[r_idx]["options"].index(sub[r_idx]["gold"])]
                      for k_i, r_idx in enumerate(sub_g)]
            (torch.stack(losses).mean() / grad_accum).backward()
            del h, hf, lg

            if retention_weight > 0 and prot_batches:
                p_l, p_h, p_pe, p_ref = prot_batches[micro_i % len(prot_batches)]
                ph = p_h.to(dev)
                ppe = tuple(t.to(dev) for t in p_pe) if p_pe is not None else None
                for li, lyr in enumerate(model.backbone.layers[12:], start=12):
                    def _run_plyr(x, _lyr=lyr, _pe=ppe):
                        pout = _lyr(x, position_embeddings=_pe) if _pe is not None else _lyr(x)
                        return pout[0] if isinstance(pout, tuple) else pout
                    ph = checkpoint(_run_plyr, ph, use_reentrant=False) if (li >= 13 and ph.requires_grad) else _run_plyr(ph)
                par = torch.arange(len(p_l), device=dev)
                pend = torch.tensor([L - 1 for L in p_l], device=dev)
                plg = model.slot_logits(model.backbone.norm(ph)[par, pend])
                kl_list = [F.kl_div(F.log_softmax(plg[k_i, :len(ref_l)], -1), torch.softmax(ref_l.to(dev), -1), reduction="sum")
                           for k_i, ref_l in enumerate(p_ref)]
                ((retention_weight * torch.stack(kl_list).mean()) / grad_accum).backward()
                del ph, plg

            micro_i += 1
            if micro_i % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); sch.step(); opt.zero_grad(set_to_none=True)
                if dev.type == "mps" and (micro_i // grad_accum) % 16 == 0:
                    torch.mps.empty_cache()
        del tail, mb_list
        gc.collect()
        if dev.type == "mps":
            torch.mps.empty_cache()
        print(f"    chunk {min(c0 + chunk_sz, len(order))}/{len(order)} done [{time.time() - t0:.0f}s]", flush=True)
    if micro_i % grad_accum != 0:
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
    _detach()
    train_s = round(time.time() - t0, 1)
    deltas = {(bi, name): (B.detach().float() @ A.detach().float()).cpu() for (bi, name), (A, B) in P.items()}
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
    mps_gdn.install()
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
    tab12 = torch.load(f"{CF}/h113/h113_table.pt", map_location="cpu", weights_only=False)
    r19 = json.load(open(f"{CF}/h119/h119_rows.json"))
    r22 = json.load(open(f"{CF}/h122/h122_rows.json"))

    fit_rows = [byid[i] for i in tab12["ids"]]
    fs = graft.formats({"questions": ns["MORE"][:3], "descriptions": [ns["DESCS"]["a"], ns["DESCS"]["b"]]})
    rng_f = random.Random(5)
    fit_rows_12fmt = [graft.reword(r, rng_f.choice(fs)) for r in fit_rows]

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

    ref_unt = {sn: eval_logits(srows, score_tail(model, tails[sn])) for sn, srows in EVAL_SPLITS.items()}
    prot_rows = pool_p + ret0_dev[:100] + ret1_dev[:100]
    results = {}

    # 3 equal-parameter LoRA baselines matching 64n single-block (194K) and 152n cascade (470K)!
    configs = [
        ("lora_b12_r14", [12], 14, 0.0),          # 193,536 params (matched to 64n Distill-Graft)
        ("lora_ret_b12_r14", [12], 14, 2.0),      # 193,536 params + KL retention
        ("lora_ret_b12_13_r17", [12, 13], 17, 2.0),  # 470,016 params + KL retention (matched to 152n Cascade)
    ]
    for lname, lyrs, rk, rw in configs:
        print(f"=== Training {lname} (layers={lyrs}, r={rk}, ret_w={rw}) ===", flush=True)
        deltas, n_p, tr_s = train_lora_chunked(model, fmt, fit_rows_12fmt, prot_rows, lyrs, rk,
                                               retention_weight=rw, lr=8e-4, micro_bs=16, grad_accum=1, seed=0)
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
              f"ret0={out_l['ret0_dev_124']['acc']*100:.1f}% ret1={out_l['ret1_dev_150']['acc']*100:.1f}% ece={out_l['dev_2242']['ece']:.3f}", flush=True)
        json.dump(results, open(OUT_JSON, "w"), indent=2)

    results["total_seconds"] = round(time.time() - t0, 1)
    json.dump(results, open(OUT_JSON, "w"), indent=2)
    print(f"\nALL LORA DONE in {results['total_seconds']}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
