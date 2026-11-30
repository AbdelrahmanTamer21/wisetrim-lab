"""Model-agnostic inference profiler & optimization benchmark (`wisetrim-lab profile <config>`).

Measures where forward-pass time actually goes on ANY Hugging Face causal LM (Qwen3.5/OneJev GDN-hybrid,
Llama, SmolLM, Mistral, Gemma, etc.) on MPS, CUDA, or CPU, then benchmarks concrete inference optimizations
with exact output-parity verification (`max|logit_diff|`, `agree%`) and outputs ranked recommendations:

  1. Op-category profiler: Tokenize, Embedding, Linear GEMMs, GDN/Linear-Attn, Full Attention, MLP, Norm, LM Head.
  2. Optimization matrix on real dev prompts:
     - `stock_full_head`: bs=1, full vocabulary LM head
     - `slot_head`: bs=1, option-letter slot projection (26 rows vs full vocab)
     - `fused_mps`: projection + Metal kernel fusion (`mps_gdn.fuse_model`) on MPS bf16 Qwen3.5/Qwen3-Next
     - `prefix_cache`: shared static prefix replay + last-token-only final block (`mps_gdn.run_with_prefix`)
     - `micro_batch`: throughput scaling (`bs = 1, 4, 8, 16, 32`) with p50/p95 ms, req/s, and parity vs bs=1
  3. Hardware- and bottleneck-aware recommendations tailored to `--target-rps` / `--max-p95-ms`, saved to `profile.json`.
"""
import json
import os
import statistics
import time

import torch

from . import capture, data, mps_gdn


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def _mem_mb(device):
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated() / 1e6
    if device.type == "mps" and hasattr(torch.mps, "current_allocated_memory"):
        return torch.mps.current_allocated_memory() / 1e6
    return 0.0


def _module_bucket(name, mod):
    cls = type(mod).__name__.lower()
    low = name.lower()
    if isinstance(mod, torch.nn.Embedding) or "embed" in low:
        return "embedding"
    if isinstance(mod, torch.nn.Linear):
        return "linear_gemm"
    if "norm" in cls or "norm" in low:
        return "norm"
    if "conv" in cls or "conv" in low:
        return "conv"
    if "linear_attn" in low or "deltanet" in cls or "gdn" in cls or "ssm" in cls or "mamba" in cls:
        return "linear_attn_mixer"
    if "self_attn" in low or "attention" in cls:
        return "full_attention"
    if "mlp" in low or "swiglu" in cls or "silu" in cls or "gelu" in cls:
        return "mlp_act"
    return "other"


def inspect_architecture(model):
    """Inspect model architecture metadata generically across Hugging Face causal LMs."""
    bb = model.backbone
    layers = getattr(bb, "layers", [])
    n_layers = len(layers)
    n_gdn = sum(1 for l in layers if hasattr(l, "linear_attn"))
    n_attn = sum(1 for l in layers if hasattr(l, "self_attn"))
    n_swiglu = sum(1 for l in layers if hasattr(l, "mlp") and hasattr(l.mlp, "gate_proj") and hasattr(l.mlp, "up_proj"))
    cfg = getattr(bb, "config", None)
    hidden = getattr(cfg, "hidden_size", None)
    vocab = getattr(cfg, "vocab_size", None) or (model.head.weight.shape[0] if hasattr(model.head, "weight") else None)
    params_m = sum(p.numel() for p in bb.parameters()) / 1e6
    return {
        "model_type": getattr(cfg, "model_type", type(bb).__name__),
        "device": str(model.device),
        "dtype": str(model.dtype),
        "params_m": round(params_m, 1),
        "n_layers": n_layers,
        "n_linear_attn": n_gdn,
        "n_full_attn": n_attn,
        "n_swiglu_mlp": n_swiglu,
        "hidden_size": hidden,
        "vocab_size": vocab,
    }


def profile_ops(model, token_ids_list, reps=3):
    """Profile leaf-module + mixer categories across one or more token id sequences with device syncs.

    Returns dict with `total_ms`, `categories` ({bucket: {ms, pct, calls}}), and `top_modules`.
    """
    bb = model.backbone
    dev = model.device
    sample = token_ids_list[0]
    inp = torch.tensor([sample], dtype=torch.long, device=dev)
    k = len(model.slot_ids)

    # Identify leaf modules (no children) so times don't double-count parent containers.
    leaf_mods = [(n, m) for n, m in bb.named_modules() if len(list(m.children())) == 0]
    totals = {}
    calls = {}
    starts = {}
    hooks = []

    def pre(name):
        def _fn(m, i):
            _sync(dev)
            starts[name] = time.perf_counter()
        return _fn

    def post(name):
        def _fn(m, i, o):
            _sync(dev)
            dt = (time.perf_counter() - starts[name]) * 1000.0
            totals[name] = totals.get(name, 0.0) + dt
            calls[name] = calls.get(name, 0) + 1
        return _fn

    # Warmup unhooked once
    with torch.inference_mode():
        out = bb(input_ids=inp, use_cache=False)
        _ = model.slot_logits(out.last_hidden_state[:, -1], k)
        _sync(dev)

    for name, mod in leaf_mods:
        hooks.append(mod.register_forward_pre_hook(pre(name)))
        hooks.append(mod.register_forward_hook(post(name)))

    try:
        t_head_full = 0.0
        t_head_slot = 0.0
        wall_ms = 0.0
        with torch.inference_mode():
            for _ in range(reps):
                _sync(dev)
                t0 = time.perf_counter()
                out = bb(input_ids=inp, use_cache=False)
                _sync(dev)
                wall_ms += (time.perf_counter() - t0) * 1000.0
                h_last = out.last_hidden_state[:, -1]
                t1 = time.perf_counter()
                _ = model.head(h_last)
                _sync(dev)
                t_head_full += (time.perf_counter() - t1) * 1000.0
                t2 = time.perf_counter()
                _ = model.slot_logits(h_last, k)
                _sync(dev)
                t_head_slot += (time.perf_counter() - t2) * 1000.0
    finally:
        for hk in hooks:
            hk.remove()

    # Aggregate into buckets + detect residual unhooked time (e.g. GDN recurrence / SDPA ops inside mixers)
    buckets = {}
    mod_map = dict(leaf_mods)
    leaf_sum = 0.0
    for name, dt in totals.items():
        avg = dt / reps
        leaf_sum += avg
        b = _module_bucket(name, mod_map[name])
        cur = buckets.setdefault(b, {"ms": 0.0, "calls": 0})
        cur["ms"] += avg
        cur["calls"] += calls[name] // reps

    avg_wall = wall_ms / reps
    unhooked = max(0.0, avg_wall - leaf_sum)
    if unhooked > 0.05:
        key = "mixer_recurrence_and_attn" if any(hasattr(l, "linear_attn") for l in getattr(bb, "layers", [])) else "attn_and_ops_overhead"
        buckets[key] = {"ms": unhooked, "calls": len(getattr(bb, "layers", []))}
    buckets["lm_head_slot"] = {"ms": t_head_slot / reps, "calls": 1}

    denom = max(avg_wall + t_head_slot / reps, 1e-6)
    summary = {}
    for b, v in sorted(buckets.items(), key=lambda kv: -kv[1]["ms"]):
        summary[b] = {"ms": round(v["ms"], 2), "pct": round(100.0 * v["ms"] / denom, 1), "calls": v["calls"]}

    return {
        "prompt_tokens": len(sample),
        "synced_forward_ms": round(avg_wall, 2),
        "lm_head_full_ms": round(t_head_full / reps, 2),
        "lm_head_slot_ms": round(t_head_slot / reps, 2),
        "categories": summary,
    }


def _common_prefix_len(seqs):
    if not seqs:
        return 0
    m = min(len(s) for s in seqs)
    i = 0
    first = seqs[0]
    while i < m and all(s[i] == first[i] for s in seqs[1:]):
        i += 1
    return i


def _pad_right(seqs, pad_id, device):
    T = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), T), pad_id, dtype=torch.long, device=device)
    ends = torch.empty(len(seqs), dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        ends[i] = len(s) - 1
    return ids, ends


def _time_fn(fn, device, warmup=2, iters=8):
    for _ in range(warmup):
        out = fn()
        _sync(device)
    times = []
    for _ in range(iters):
        _sync(device)
        t0 = time.perf_counter()
        out = fn()
        _sync(device)
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    p50 = statistics.median(times)
    p95 = times[int(0.95 * (len(times) - 1))]
    return p50, p95, out


def _encode_row(model, r, state_fmt="{utterance}"):
    return model.ids(data.state(r, state_fmt), r["instruction"], r["options"], r.get("descriptions"))


def bench_optimizations(model, rows, batches=(1, 4, 8, 16), iters=8, state_fmt="{utterance}", log=print):
    """Benchmark concrete inference speedups and check exact logit parity against stock bs=1."""
    dev = model.device
    k = len(rows[0]["options"])
    tok = getattr(model, "tok", None)
    pad_id = getattr(tok, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tok, "eos_token_id", None) or 0
    t_tok0 = time.perf_counter()
    seqs = [_encode_row(model, r, state_fmt) for r in rows]
    tok_ms = (time.perf_counter() - t_tok0) * 1000.0 / max(len(rows), 1)
    mean_toks = sum(len(s) for s in seqs) / max(len(seqs), 1)
    prefix_len = _common_prefix_len(seqs)

    # Reference logits for parity: stock bs=1 slot_logits on first min(8, len(rows)) prompts
    n_ref = min(8, len(rows))
    ref_logits = []
    with torch.inference_mode():
        for s in seqs[:n_ref]:
            inp = torch.tensor([s], dtype=torch.long, device=dev)
            h = model.backbone(input_ids=inp, use_cache=False).last_hidden_state[:, -1]
            ref_logits.append(model.slot_logits(h, k)[0].float().cpu())
    ref_mat = torch.stack(ref_logits)  # [n_ref, k]
    ref_pred = ref_mat.argmax(-1)

    def _parity(mat):
        m = min(mat.shape[0], n_ref)
        mat = mat[:m].float().cpu()
        diff = float((mat - ref_mat[:m]).abs().max().item())
        agree = float((mat.argmax(-1) == ref_pred[:m]).float().mean().item())
        return round(diff, 4), round(agree, 4)

    results = []
    # 1. Stock bs=1 with full LM head
    inp1 = torch.tensor([seqs[0]], dtype=torch.long, device=dev)
    def _stock_full():
        with torch.inference_mode():
            h = model.backbone(input_ids=inp1, use_cache=False).last_hidden_state[:, -1]
            return model.head(h)[:, model.slot_ids[:k]]
    p50_base, p95_base, _ = _time_fn(_stock_full, dev, warmup=2, iters=iters)
    with torch.inference_mode():  # the full head against the slot head on the same rows: measured, not assumed
        full = [model.head(model.backbone(input_ids=torch.tensor([s], dtype=torch.long, device=dev), use_cache=False)
                           .last_hidden_state[:, -1])[0, model.slot_ids[:k]] for s in seqs[:n_ref]]
    md, ag = _parity(torch.stack(full))
    results.append({
        "name": "stock_full_head", "batch": 1, "p50_ms": round(p50_base, 2), "p95_ms": round(p95_base, 2),
        "rps": round(1000.0 / max(p50_base, 1e-6), 1), "speedup": 1.0,
        "max_logit_diff": md, "agree": ag, "mem_mb": round(_mem_mb(dev), 1),
    })

    # 2. Stock bs=1 with option-slot LM head
    def _slot_only():
        with torch.inference_mode():
            h = model.backbone(input_ids=inp1, use_cache=False).last_hidden_state[:, -1]
            return model.slot_logits(h, k)
    p50, p95, _ = _time_fn(_slot_only, dev, warmup=2, iters=iters)
    results.append({
        "name": "slot_head", "batch": 1, "p50_ms": round(p50, 2), "p95_ms": round(p95, 2),
        "rps": round(1000.0 / max(p50, 1e-6), 1), "speedup": round(p50_base / max(p50, 1e-6), 2),
        "max_logit_diff": 0.0, "agree": 1.0, "mem_mb": round(_mem_mb(dev), 1),  # this row is the parity reference itself
    })

    # 3. Fused MPS kernels + projection fusion (when MPS bf16 Qwen3.5/Qwen3-Next)
    fused_ok = False
    prefix_obj = None
    can_mps_fuse = (dev.type == "mps" and model.dtype == "bfloat16"
                    and any(hasattr(l, "linear_attn") for l in getattr(model.backbone, "layers", [])))
    try:
        if can_mps_fuse:
            fg, fm, fa = mps_gdn.fuse_model(model.backbone)
            fused_ok = (fg + fm + fa) > 0
            if fused_ok:
                def _fused_bs1():
                    with torch.inference_mode():
                        h = model.backbone(input_ids=inp1, use_cache=False).last_hidden_state[:, -1]
                        return model.slot_logits(h, k)
                p50, p95, _ = _time_fn(_fused_bs1, dev, warmup=2, iters=iters)
                with torch.inference_mode():
                    outs = [model.slot_logits(model.backbone(input_ids=torch.tensor([s], dtype=torch.long, device=dev),
                                                             use_cache=False).last_hidden_state[:, -1], k)[0] for s in seqs[:n_ref]]
                md, ag = _parity(torch.stack(outs))
                results.append({
                    "name": f"fused_mps({fg}g/{fm}m/{fa}a)", "batch": 1, "p50_ms": round(p50, 2), "p95_ms": round(p95, 2),
                    "rps": round(1000.0 / max(p50, 1e-6), 1), "speedup": round(p50_base / max(p50, 1e-6), 2),
                    "max_logit_diff": md, "agree": ag, "mem_mb": round(_mem_mb(dev), 1),
                })

                # 4. Prefix cache + last-token final block (if shared prefix >= 8 tokens)
                if prefix_len >= 8 and all(len(s) > prefix_len for s in seqs):
                    p_ids = torch.tensor([seqs[0][:prefix_len]], dtype=torch.long, device=dev)
                    with torch.inference_mode():
                        _, prefix_obj = mps_gdn.run_with_prefix(model.backbone, p_ids, record=True)
                    suf0 = torch.tensor([seqs[0][prefix_len:]], dtype=torch.long, device=dev)
                    end0 = torch.tensor([suf0.shape[1] - 1], dtype=torch.long, device=dev)
                    def _pref_bs1():
                        with torch.inference_mode():
                            h = mps_gdn.run_with_prefix(model.backbone, suf0, prefix=prefix_obj, ends=end0)
                            return model.slot_logits(h, k)
                    p50, p95, _ = _time_fn(_pref_bs1, dev, warmup=2, iters=iters)
                    with torch.inference_mode():
                        sufs = [s[prefix_len:] for s in seqs[:n_ref]]
                        ids_r, ends_r = _pad_right(sufs, pad_id, dev)
                        h_r = mps_gdn.run_with_prefix(model.backbone, ids_r, prefix=prefix_obj, ends=ends_r)
                        md, ag = _parity(model.slot_logits(h_r, k))
                    results.append({
                        "name": f"prefix_cache(P={prefix_len})+last_tok", "batch": 1, "p50_ms": round(p50, 2), "p95_ms": round(p95, 2),
                        "rps": round(1000.0 / max(p50, 1e-6), 1), "speedup": round(p50_base / max(p50, 1e-6), 2),
                        "max_logit_diff": md, "agree": ag, "mem_mb": round(_mem_mb(dev), 1),
                    })

        # 5. Micro-batching scaling sweep
        for bs in batches:
            if bs <= 1:
                continue
            batch_seqs = [seqs[i % len(seqs)] for i in range(bs)]
            if prefix_obj is not None:
                ids_b, ends_b = _pad_right([s[prefix_len:] for s in batch_seqs], pad_id, dev)
                def _run_b():
                    with torch.inference_mode():
                        h = mps_gdn.run_with_prefix(model.backbone, ids_b, prefix=prefix_obj, ends=ends_b)
                        return model.slot_logits(h, k)
                label = f"prefix+batch(bs={bs})"
            else:
                ids_b, ends_b = _pad_right(batch_seqs, pad_id, dev)
                ar_b = torch.arange(bs, device=dev)
                def _run_b():
                    with torch.inference_mode():
                        h = model.backbone(input_ids=ids_b, use_cache=False).last_hidden_state[ar_b, ends_b]
                        return model.slot_logits(h, k)
                label = f"batch(bs={bs})"
            p50, p95, out_b = _time_fn(_run_b, dev, warmup=2, iters=max(4, iters // 2))
            rps = bs * 1000.0 / max(p50, 1e-6)
            md, ag = _parity(out_b) if bs >= n_ref else _parity(out_b[:min(bs, n_ref)])
            results.append({
                "name": label, "batch": bs, "p50_ms": round(p50, 2), "p95_ms": round(p95, 2),
                "rps": round(rps, 1), "speedup": round(rps / max(results[0]["rps"], 1e-6), 2),
                "max_logit_diff": md, "agree": ag, "mem_mb": round(_mem_mb(dev), 1),
            })
    finally:
        if fused_ok:
            mps_gdn.unfuse_model(model.backbone)

    return {
        "tokenize_ms_per_row": round(tok_ms, 3),
        "mean_prompt_tokens": round(mean_toks, 1),
        "common_prefix_tokens": prefix_len,
        "runs": results,
    }


def recommend_inference(arch, op_profile, bench, target_rps=None, max_p95_ms=None):
    """Turn op breakdown + benchmark matrix into concrete, ranked recommendations."""
    recs = []
    cats = op_profile.get("categories", {})
    runs = bench.get("runs", [])
    valid = [r for r in runs if r.get("agree", 1.0) >= 0.99 and r.get("max_logit_diff", 0.0) <= 0.15]
    if not valid:
        valid = runs

    best_rps = max(valid, key=lambda r: r["rps"]) if valid else None
    if max_p95_ms is not None:
        under_sla = [r for r in valid if r["p95_ms"] <= max_p95_ms]
        best_sla = max(under_sla, key=lambda r: r["rps"]) if under_sla else min(valid, key=lambda r: r["p95_ms"])
    else:
        best_sla = best_rps

    if best_sla:
        recs.append({
            "priority": 1,
            "area": "serving_config",
            "action": f"Serve with `{best_sla['name']}` ({best_sla['rps']} req/s, p50={best_sla['p50_ms']} ms, p95={best_sla['p95_ms']} ms, {best_sla['speedup']}x vs stock).",
        })

    if op_profile.get("lm_head_full_ms", 0) > max(1.0, 2.0 * op_profile.get("lm_head_slot_ms", 0)):
        recs.append({
            "priority": 2,
            "area": "lm_head",
            "action": f"Use option-slot LM head projection (`slot_logits`, the option rows only vs {arch.get('vocab_size')} vocab): cuts head from {op_profile['lm_head_full_ms']} ms to {op_profile['lm_head_slot_ms']} ms.",
        })

    if bench.get("common_prefix_tokens", 0) >= 16:
        pct_p = round(100.0 * bench["common_prefix_tokens"] / max(bench.get("mean_prompt_tokens", 1.0), 1.0), 1)
        recs.append({
            "priority": 3,
            "area": "prefix_cache",
            "action": f"Cache the shared {bench['common_prefix_tokens']}-token prefix ({pct_p}% of prompt tokens) once at startup and replay read-only across batches.",
        })

    lin_pct = cats.get("linear_gemm", {}).get("pct", 0.0)
    if lin_pct >= 40.0:
        dev = arch.get("device", "")
        if "mps" in dev:
            hint = "For >2x beyond PyTorch MPS bf16, move to MLX/CoreML/llama.cpp with INT4/INT8 weights or Metal 4 NAX GEMMs, or prune idle MLP neurons via `wisetrim-lab census`."
        elif "cuda" in dev:
            hint = "Enable CUDA graphs, FP8/INT8/AWQ quantization, or TensorRT-LLM / vLLM to break the GEMM ceiling."
        else:
            hint = "Use INT4/INT8 quantized weights (llama.cpp / ONNX Runtime) to cut memory-bandwidth-bound GEMMs."
        recs.append({
            "priority": 4,
            "area": "linear_gemm",
            "action": f"Linear GEMMs are {lin_pct}% of forward time (dominant bottleneck). {hint}",
        })

    mix_pct = cats.get("mixer_recurrence_and_attn", {}).get("pct", 0.0) + cats.get("linear_attn_mixer", {}).get("pct", 0.0)
    if mix_pct >= 18.0:
        if "mps" in arch.get("device", ""):
            recs.append({
                "priority": 5,
                "area": "mixer",
                "action": f"Mixer/recurrence takes {mix_pct}% of forward time. Keep `mps_gdn.fuse_model()` active (6 fused Metal shaders + 4-token SRAM GDN loop).",
            })
        elif "cuda" in arch.get("device", ""):
            recs.append({
                "priority": 5,
                "area": "mixer",
                "action": f"Mixer/recurrence takes {mix_pct}% of forward time. Use the flash-linear-attention / causal-conv1d kernels on CUDA.",
            })

    if target_rps is not None and best_rps and best_rps["rps"] < target_rps:
        recs.append({
            "priority": 6,
            "area": "capacity_gap",
            "action": f"Peak single-process throughput ({best_rps['rps']} req/s) is below target ({target_rps} req/s). Combine micro-batching at batch size {best_rps['batch']} with INT4/INT8 quantization or multi-worker serving.",
        })

    return {"best_overall": best_rps, "best_under_sla": best_sla, "recommendations": recs}


def _load_sample_rows(cfg, out, n_prompts=16):
    dev_path = os.path.join(out, "dev.jsonl")
    if os.path.exists(dev_path):
        rows = data.load(dev_path)[:n_prompts]
    elif os.path.exists(cfg["data"]["rows"]):
        rows = data.load(cfg["data"]["rows"])[:n_prompts]
    else:
        opts = cfg["task"].get("options", ["yes", "no"])
        instr = cfg["task"].get("instruction", "Which option applies?")
        rows = [{"id": f"syn_{i}", "group_id": f"g{i}", "utterance": f"Sample user message #{i} asking about their order.",
                 "history": "", "instruction": instr, "options": opts} for i in range(n_prompts)]
    if cfg["task"].get("clean"):
        rows = data.clean_rows(rows)
    return rows


def main(cfg, out, batches=(1, 4, 8, 16, 32), n_prompts=16, iters=8, target_rps=None, max_p95_ms=None, log=print):
    """Profile any config's model, benchmark inference optimizations with parity checks, and save profile.json."""
    rows = _load_sample_rows(cfg, out, n_prompts=n_prompts)
    mcfg = cfg["model"]
    log(f"profile: loading {mcfg['path']} ({mcfg.get('dtype', 'bfloat16')}) on {mcfg.get('device') or 'auto'}...")
    model = capture.Model(mcfg["path"], mcfg.get("revision"), layers="auto", device=mcfg.get("device"),
                          dtype=mcfg.get("dtype", "bfloat16"), chat_template=mcfg.get("chat_template", "qwen3_5"))
    arch = inspect_architecture(model)
    log(f"arch: {arch['model_type']} | {arch['params_m']}M params | {arch['n_layers']}L "
        f"({arch['n_linear_attn']} GDN / {arch['n_full_attn']} Attn / {arch['n_swiglu_mlp']} SwiGLU) | "
        f"device={arch['device']} dtype={arch['dtype']}")

    state_fmt = cfg["task"]["state_format"]
    seqs = [_encode_row(model, r, state_fmt) for r in rows[:min(4, len(rows))]]
    op_prof = profile_ops(model, seqs, reps=3)
    log(f"\n--- Op-Category Breakdown (T={op_prof['prompt_tokens']} toks, synced fwd={op_prof['synced_forward_ms']} ms) ---")
    for cat, info in op_prof["categories"].items():
        log(f"  {cat:<26} {info['ms']:>7.2f} ms  ({info['pct']:>5.1f}%)  [{info['calls']} calls]")
    log(f"  LM head: full={op_prof['lm_head_full_ms']:.2f} ms vs slot={op_prof['lm_head_slot_ms']:.2f} ms")

    bench = bench_optimizations(model, rows, batches=batches, iters=iters, state_fmt=state_fmt, log=log)
    log(f"\n--- Optimization Matrix (mean T={bench['mean_prompt_tokens']} toks, shared prefix={bench['common_prefix_tokens']}, tokenize={bench['tokenize_ms_per_row']} ms) ---")
    log(f"  {'config':<32} {'bs':>3} {'p50 ms':>8} {'p95 ms':>8} {'req/s':>7} {'x':>5} {'|diff|':>7} {'agree':>6}")
    for r in bench["runs"]:
        log(f"  {r['name']:<32} {r['batch']:>3} {r['p50_ms']:>8.2f} {r['p95_ms']:>8.2f} "
            f"{r['rps']:>7.1f} {r['speedup']:>4.2f}x {r['max_logit_diff']:>7.4f} {r['agree']:>6.3f}")

    advice = recommend_inference(arch, op_prof, bench, target_rps=target_rps, max_p95_ms=max_p95_ms)
    log("\n--- Ranked Recommendations ---")
    for rec in advice["recommendations"]:
        log(f"  {rec['priority']}. [{rec['area']}] {rec['action']}")

    report = {"architecture": arch, "op_profile": op_prof, "benchmark": bench, "advice": advice}
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "profile.json")
    with open(path, "w") as fh:
        json.dump(report, fh, indent=2)
    log(f"\nsaved {path}")
    return report
