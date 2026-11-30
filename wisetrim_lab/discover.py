"""wisetrim-lab discover <config>: automatically find the best weight-editing method for ANY model, task, and regression budget.

    wisetrim-lab discover my.toml                                 # balanced (<=1% ret loss, <=2.5% far drop)
    wisetrim-lab discover my.toml --profile strict                # strict   (0.0% ret loss, <=1% far drop)
    wisetrim-lab discover my.toml --profile max-accuracy          # max-acc  (<=2.5% ret loss, <=6% far drop)
    wisetrim-lab discover my.toml --max-ret-loss 0.01 --max-far-drop 0.03

Workflow (dev/train only — never touches sealed test sets):
  1. Depth scan: captures MLP inputs at 4 depth-proportional blocks (25%, 50%, 67%, 75% of model depth) in one
     forward pass and ranks linear separability on held train rows so block choice adapts to any model size.
  2. Multi-method candidate build (from cached activations):
       - `write`         : closed-form ridge MLP column write (best for tiny datasets or non-SwiGLU MLPs)
       - `graft_ce`      : single-block subspace-locked Hybrid MSE+CE SwiGLU graft
       - `graft_distill` : single-block probe-distilled SwiGLU graft (convex L2 teacher targets)
       - `cascade_strict` / `cascade_balanced` / `cascade_peak`: co-designed 2-block residual cascade (`b -> b+1`)
         calibrated automatically from held-out gate quantiles (strict, balanced, aggressive operating points)
  3. Real-weight screening on dev, an automatic option-letter-shuffled anti-overfitting split (`dev_shuf`),
     retention dev rows, and `novel_dev.jsonl` (if present), using fast batched `write.Tail.logits_all()`.
  4. Pareto frontier + profile recommendations saved to `<run>/discover.json` with a ready-to-paste `[[candidate]]`.
"""
import gc
import json
import os
import random
import time

import numpy as np
import torch

from . import capture as cap_mod
from . import data, edits, graft, ledger, search, write
from .pipeline import peak_gb

PROFILES = {
    "strict":       {"ret_loss_max": 0.000, "ret_drop_max": 0.005, "far_drop_max": 0.010, "shuf_gap_max": 0.03, "regression_weight": 2.0},
    "balanced":     {"ret_loss_max": 0.010, "ret_drop_max": 0.010, "far_drop_max": 0.025, "shuf_gap_max": 0.04, "regression_weight": 0.5},
    "max-accuracy": {"ret_loss_max": 0.025, "ret_drop_max": 0.025, "far_drop_max": 0.060, "shuf_gap_max": 0.06, "regression_weight": 0.1},
}


def has_swiglu_mlp(layer):
    """True when `layer.mlp` has bias-free `gate_proj`, `up_proj`, `down_proj` (Qwen/Llama/Mistral/Gemma/etc.)."""
    mlp = getattr(layer, "mlp", None)
    if mlp is None:
        return False
    return all(hasattr(mlp, k) and getattr(getattr(mlp, k), "bias", 0) is None for k in ("gate_proj", "up_proj", "down_proj"))


def candidate_blocks(n_layers):
    """Depth-proportional candidate blocks that work on any transformer depth (6 to 80+ layers)."""
    if n_layers <= 2:
        return [0]
    raw = [round(n_layers * f) for f in (0.25, 0.50, 0.67, 0.75)]
    # Keep block <= n_layers - 2 when possible so a b -> b+1 cascade has room.
    return sorted({max(0, min(n_layers - 2, b)) for b in raw})


def shuffle_rows(rows, seed=0, limit=200):
    """Return a deterministic option-letter-shuffled copy of up to `limit` rows (catches letter-slot memorization)."""
    rng = random.Random(seed)
    step = max(1, len(rows) // max(1, limit))
    picked = rows[::step][:limit]
    out = []
    for r in picked:
        opts = list(r["options"])
        if len(opts) > 1:
            # Ensure permutation actually moves options when possible.
            for _ in range(4):
                rng.shuffle(opts)
                if opts != list(r["options"]):
                    break
        out.append({**r, "options": opts})
    return out


def scan_blocks(model, train_rows, held_rows, fmt, labels, blocks=None, max_train=2000, log=print):
    """Single-pass multi-block linear probe scan: ranks candidate blocks by held-row linear intent separability."""
    from sklearn.linear_model import LogisticRegression

    n_layers = len(model.backbone.layers)
    blks = list(blocks) if blocks else candidate_blocks(n_layers)
    blks = [b for b in blks if 0 <= b < n_layers and getattr(model.backbone.layers[b], "mlp", None) is not None]
    assert blks, "no blocks with an MLP module found to scan"

    tr = train_rows[:min(max_train, len(train_rows))]
    he = held_rows[:min(400, len(held_rows))]
    y_tr = np.array([labels.index(r["gold"]) for r in tr])
    y_he = np.array([labels.index(r["gold"]) for r in he])

    def _grab_multi(rows):
        cur = {}
        hks = [model.backbone.layers[b].mlp.register_forward_pre_hook(lambda mod, inp, b=b: cur.__setitem__(b, inp[0])) for b in blks]
        out = {b: [None] * len(rows) for b in blks}
        no_mask = getattr(model, "_no_mask", None)
        pad = getattr(getattr(model, "tok", None), "pad_token_id", 0) or 0
        try:
            with torch.inference_mode():
                if no_mask is not None and len(rows) > 1 and getattr(model.device, "type", "cpu") != "cpu":
                    seqs = [write._ids(model, r, fmt) for r in rows]
                    order = sorted(range(len(rows)), key=lambda i: len(seqs[i]))
                    i = 0
                    while i < len(order):
                        j = i + 1
                        while j < len(order) and (j - i + 1) * len(seqs[order[j]]) <= 4096:
                            j += 1
                        grp = order[i:j]
                        x = torch.full((len(grp), len(seqs[grp[-1]])), pad, dtype=torch.long, device=model.device)
                        for bi, k in enumerate(grp):
                            s = seqs[k]
                            x[bi, :len(s)] = torch.tensor(s, dtype=torch.long, device=model.device)
                        model.rows = [rows[k] for k in grp]
                        model.backbone(input_ids=x, use_cache=False, attention_mask=no_mask)
                        for b in blks:
                            gx = cur[b]
                            for bi, k in enumerate(grp):
                                out[b][k] = gx[bi, len(seqs[k]) - 1].float().cpu()
                        i = j
                else:
                    for idx, r in enumerate(rows):
                        ids = write._ids(model, r, fmt)
                        model.rows = [r]
                        kw = {"attention_mask": no_mask} if no_mask is not None else {}
                        model.backbone(input_ids=torch.tensor([ids], device=model.device), use_cache=False, **kw)
                        for b in blks:
                            out[b][idx] = cur[b][0, -1].float().cpu()
        finally:
            for h in hks:
                h.remove()
        return {b: torch.stack(out[b]) for b in blks}

    t0 = time.perf_counter()
    H_tr = _grab_multi(tr)
    H_he = _grab_multi(he)
    scores = []
    for b in blks:
        mu, sd = H_tr[b].mean(0), H_tr[b].std(0).clamp(min=1e-6)
        clf = LogisticRegression(C=0.05, max_iter=300).fit(((H_tr[b] - mu) / sd).numpy(), y_tr)
        acc = float((clf.predict(((H_he[b] - mu) / sd).numpy()) == y_he).mean())
        scores.append({"block": b, "probe_acc": round(acc, 4), "swiglu": has_swiglu_mlp(model.backbone.layers[b])})
    scores.sort(key=lambda s: (-s["probe_acc"], abs(s["block"] - n_layers // 2)))
    log(f"discover depth scan ({len(tr)} train -> {len(he)} held in {time.perf_counter() - t0:.1f}s): "
        + ", ".join(f"b{s['block']}={s['probe_acc']:.3f}" for s in scores))
    return scores


def recommend_profiles(res, base_hits, splits, groups, budgets_by_profile=None):
    """Pick the best candidate for every user profile (strict, balanced, max-accuracy) honoring shuffle-gap & safety budgets."""
    profiles = budgets_by_profile or PROFILES
    out = {}
    for pname, bud in profiles.items():
        shuf_max = bud.get("shuf_gap_max")
        eligible = [
            e for e in res
            if shuf_max is None or float(e.get("shuf_gap", 0.0) or 0.0) <= shuf_max
        ]
        if not eligible:
            out[pname] = None
            continue
        P = search.procedure(
            eligible, base_hits, splits,
            kl_max=bud.get("kl_max"),
            changed_max=bud.get("changed_max"),
            ret_loss_max=bud.get("ret_loss_max"),
            ret_drop_max=bud.get("ret_drop_max"),
            far_drop_max=bud.get("far_drop_max"),
            ece_max=bud.get("ece_max"),
            regression_weight=bud.get("regression_weight", 0.0),
        )
        idx = search.pick(eligible, base_hits, P, groups)  # the search's own rule: no setting is named that it would not pick
        if idx is None:
            out[pname] = None
        else:
            e = eligible[idx]
            out[pname] = {
                "name": e["name"], "method": e["method"], "args": e["args"],
                "dev_acc": round(float(e["hits"].mean()), 4),
                "shuf_acc": None if "shuf_acc" not in e else round(float(e["shuf_acc"]), 4),
                "shuf_gap": round(float(e.get("shuf_gap", 0.0) or 0.0), 4),
                "max_regression": round(search._reg_cost(e), 4),
                "ret_r2w": round(float(e.get("ret_r2w", 0.0) or 0.0), 4),
                "ret_delta": round(float(e.get("ret_delta", 0.0) or 0.0), 4),
                **({"far_acc": round(float(e["far_acc"]), 4), "far_delta": round(float(e["far_delta"]), 4)} if "far_acc" in e else {}),
                "ece": round(float(e.get("ece", 0.0) or 0.0), 4),
            }
    return out


def _fit_candidates(model, cfg, out, labels, solve_rows, held, small, protect, block, methods):
    """Build candidate edit files in `<out>/discover/` for the chosen `block` and requested `methods`."""
    wc, gc, fmt = cfg.get("write", {}), cfg.get("graft", {}), cfg["task"]["state_format"]
    ddir = os.path.join(out, "discover")
    os.makedirs(ddir, exist_ok=True)
    fs = graft.formats(gc)
    small_s, solve_s = graft.spread(small, fs), graft.spread(solve_rows, fs)
    gold = lambda rows: torch.tensor([labels.index(r["gold"]) for r in rows])
    y_solve = gold(solve_s)

    mlp = model.backbone.layers[block].mlp
    can_swiglu = has_swiglu_mlp(model.backbone.layers[block])
    can_cascade = can_swiglu and (block + 1 < len(model.backbone.layers)) and has_swiglu_mlp(model.backbone.layers[block + 1])

    tab = graft.table_for(model, cfg, out, block)
    v = graft.label_vectors(tab, model, cfg, out, block, labels, small_s, held, solve_s[:1500], fs)
    D, ceil = v["D"], v["ceil"]
    X, Xo = tab.inputs(solve_s)
    Xh = tab.inputs(held)[0]
    Xp, Xpo = tab.inputs(protect) if protect else (X[:0], X[:0])
    Xt = tab.once("text", graft._sha(open(gc["text"]).read()), lambda: graft.prose(model, gc["text"], mlp)) if gc.get("text") else X[:0]
    Xneg = torch.cat([Xp, Xo, Xpo, Xt])
    w = torch.cat([graft.weights(Xp, protect, gc.get("balance", "rows")), torch.ones(len(Xo) + len(Xpo) + len(Xt))])
    seen_b = torch.cat([X, Xo, Xp, Xpo, Xt])

    built = []

    if "write" in methods:
        mod = mlp.down_proj if hasattr(mlp, "down_proj") else next(
            (m for n, m in mlp.named_modules() if isinstance(m, torch.nn.Linear) and m.out_features == X.shape[1]), None
        )
        if mod is not None:
            s_cov = {"sum": torch.zeros(mod.in_features, mod.in_features, dtype=torch.float64), "n": 0}
            K = write.keys(model, solve_s, fmt, mod, s_cov)
            Kp = write.keys(model, protect, fmt, mod, s_cov, every=True) if protect else K[:0]
            cov = (s_cov["sum"] / max(1, s_cov["n"])).float()
            cols = write.columns(K, cov, wc.get("columns", 512))
            dW = write.solve(K[:, cols], D[y_solve], Kp[:, cols], cov[cols][:, cols], wc.get("lam", 3.0))
            p = os.path.join(ddir, f"b{block}_write.pt")
            torch.save({"module": f"layers.{block}.mlp.down_proj", "columns": cols, "delta": dW}, p)
            built.append({"name": f"b{block}_write", "method": "write", "path": p, "dose": 1.0})

    extra_X, extra_y = None, None
    ex_cfg = cfg.get("extra", {})
    if ex_cfg.get("rows"):
        ex_rows = [r for fp in ex_cfg["rows"] if os.path.exists(fp) for r in data.load(fp)]
        if ex_rows:
            Xw, _ = graft.inputs(model, ex_rows, fmt, mlp)
            yw = gold(ex_rows)
            copies = int(gc.get("extra_copies", ex_cfg.get("copies", 4)))
            extra_X, extra_y = Xw.repeat(copies, 1), yw.repeat(copies)
    X_fit = torch.cat([X, extra_X]) if extra_X is not None else X
    y_fit = torch.cat([y_solve, extra_y]) if extra_y is not None else y_solve

    if can_swiglu and ("graft_ce" in methods or "graft_distill" in methods):
        n_neu = int(gc.get("neurons", 64))
        idx, _ = graft.unused(mlp, seen_b, n_neu)
        orig = [mlp.gate_proj.weight[idx].detach().cpu(), mlp.up_proj.weight[idx].detach().cpu(), mlp.down_proj.weight[:, idx].detach().cpu()]
        was = edits.rows_sha(mlp, idx)
        val_arg = (Xh, D[gold(held)], gold(held), D) if len(Xh) else None

        if "graft_ce" in methods:
            G, U, Dn = graft.fit(
                X_fit, D[y_fit], Xneg, n_neu, gc.get("lam", 10.0), gc.get("steps", 2500),
                device=model.device, w=w, wd=gc.get("wd", 0.01), gate_reg=gc.get("gate_reg", 0.05),
                bias_init=gc.get("bias_init", 1.0), subspace=D, loss="ce", labels_y=y_fit, val=val_arg, log=lambda _: None,
            )
            p = os.path.join(ddir, f"b{block}_graft_ce.pt")
            torch.save({"block": block, "neurons": idx, "gate": G, "up": U, "down": Dn, "was": was, "old": orig, "vectors": D, "labels": labels}, p)
            built.append({"name": f"b{block}_graft_ce", "method": "graft_ce", "path": p, "dose": 1.0})

        if "graft_distill" in methods:
            G, U, Dn = graft.fit(
                X_fit, D[y_fit], Xneg, n_neu, gc.get("lam", 10.0), gc.get("steps", 2500),
                device=model.device, w=w, wd=gc.get("wd", 0.01), gate_reg=gc.get("gate_reg", 0.05),
                bias_init=gc.get("bias_init", 1.0), subspace=D, loss="ce", labels_y=y_fit, val=val_arg,
                distill=True, log=lambda _: None,
            )
            p = os.path.join(ddir, f"b{block}_graft_distill.pt")
            torch.save({"block": block, "neurons": idx, "gate": G, "up": U, "down": Dn, "was": was, "old": orig, "vectors": D, "labels": labels}, p)
            built.append({"name": f"b{block}_graft_distill", "method": "graft_distill", "path": p, "dose": 1.0})

    if can_cascade and "cascade" in methods:
        next_b = block + 1
        tab_n = graft.table_for(model, cfg, out, next_b)
        vn = graft.label_vectors(tab_n, model, cfg, out, next_b, labels, small_s, held, solve_s[:1500], fs)
        D_next = vn["D"]
        Xn_seen, Xno_seen = tab_n.inputs(held + protect[:min(400, len(protect))])
        seen_next = torch.cat([Xn_seen, Xno_seen])

        # 3 automatically quantile-calibrated Pareto operating points (strict -> balanced -> peak).
        cascade_specs = [
            ("cascade_strict",   dict(theta_q=0.10, theta_margin=0.4, dose=1.05, tau=0.12)),
            ("cascade_balanced", dict(theta_q=0.05, theta_margin=1.0, dose=1.20, tau=0.10)),
            ("cascade_peak",     dict(theta_q=0.02, theta_margin=1.8, dose=1.35, tau=0.08)),
        ]
        for cname, ckw in cascade_specs:
            obj = graft.cascade(
                model, fmt, labels, X, y_solve, Xneg, Xh, D_next, block, seen_next, held[:32],
                extra_X=extra_X, extra_y=extra_y, n_dec=int(gc.get("decoder_neurons", 128)),
                steps=int(gc.get("steps", 3000)), log=lambda s: print(f"  [{cname}] {s}", flush=True), **ckw,
            )
            p = os.path.join(ddir, f"b{block}_b{next_b}_{cname}.pt")
            torch.save(obj, p)
            built.append({"name": f"b{block}_b{next_b}_{cname}", "method": cname, "path": p, "dose": 1.0})

    return built, ceil


def main(cfg, out, profile="balanced", ret_loss_max=None, ret_drop_max=None, far_drop_max=None,
         shuf_gap_max=None, methods=None, blocks=None):
    dc = cfg.get("discover", {})
    fmt = cfg["task"]["state_format"]
    assert os.path.exists(os.path.join(out, "train.jsonl")), "run `wisetrim-lab run <config> --stage prepare` first"
    dev = data.load(os.path.join(out, "dev.jsonl"))
    dev_shuf = shuffle_rows(dev, seed=0, limit=int(dc.get("shuffle_rows", 200)))
    rt = cfg.get("retention", {})
    ret = [r for i in range(len(rt.get("rows", []))) for r in data.load(os.path.join(out, f"retention_{i}_dev.jsonl"))]
    if not ret:
        print("warning: no [retention] rows, so no profile limits what an edit breaks on other tasks (ret_loss and ret_drop are unmeasured)", flush=True)
    far_path = os.path.join(out, "novel_dev.jsonl")
    far = data.load(far_path) if os.path.exists(far_path) else []

    model, labels, solve_rows, held, small, protect = write.setup(cfg, out)
    scan_blks = blocks or dc.get("blocks")
    scan = scan_blocks(model, solve_rows, held, fmt, labels, blocks=scan_blks)
    best_block = scan[0]["block"]

    chosen_methods = list(methods) if methods else list(dc.get("methods", ["write", "graft_ce", "graft_distill", "cascade"]))
    print(f"discover: selected block {best_block} (probe {scan[0]['probe_acc']:.3f}); building methods {chosen_methods}", flush=True)
    candidates, ceil = _fit_candidates(model, cfg, out, labels, solve_rows, held, small, protect, best_block, chosen_methods)
    assert candidates, "no compatible candidate edits could be built for this model"

    # Build A/B conversation splits for anti-overfitting selection inside dev.
    pos = {r["id"]: i for i, r in enumerate(dev)}
    splits = []
    for k in range(int(dc.get("splits", 20))):
        sl = data.split(dev, {"A": 0.4, "B": 0.6}, f"discover:{k}")
        if sl["A"] and sl["B"]:
            splits.append((np.array([pos[r["id"]] for r in sl["A"]]), np.array([pos[r["id"]] for r in sl["B"]])))

    # Score untouched baseline + all candidates as real pasted weights using batched Tail from best_block!
    td = write.Tail(model, dev, fmt, best_block)
    ts = write.Tail(model, dev_shuf, fmt, best_block)
    tr = write.Tail(model, ret, fmt, best_block) if ret else None
    tf = write.Tail(model, far, fmt, best_block) if far else None
    use_tail = all(t is None or t.ok for t in (td, ts, tr, tf))
    if not use_tail:
        td = ts = tr = tf = None

    base_d = search.score(model, dev, fmt, tail=td)
    base_s = search.score(model, dev_shuf, fmt, tail=ts)
    base_r = search.score(model, ret, fmt, tail=tr) if ret else None
    base_f = search.score(model, far, fmt, tail=tf) if far else None
    print(f"discover baseline: dev={base_d['hit'].mean():.4f} shuf={base_s['hit'].mean():.4f}"
          + (f" ret={base_r['hit'].mean():.4f}" if base_r else "")
          + (f" far={base_f['hit'].mean():.4f}" if base_f else ""), flush=True)

    base_cpu = {k: v.detach().cpu().clone() for k, v in cap_mod.tensors((model.backbone, model.head)).items()}
    res = []
    for c in candidates:
        with torch.no_grad():
            edits.apply(model, c["path"], dose=c["dose"])
        m_edit = cap_mod.edit_stats(base_cpu, (model.backbone, model.head))
        sd = search.score(model, dev, fmt, tail=td)
        ss = search.score(model, dev_shuf, fmt, tail=ts)
        same = float(sd["hit"][[pos[r["id"]] for r in dev_shuf]].mean())  # the shuffled rows in their own order: one population on both sides of the gap
        e = {
            "name": c["name"], "method": c["method"],
            "args": {"path": c["path"], "dose": c["dose"]},
            "hits": sd["hit"], "kl": None,
            "shuf_acc": float(ss["hit"].mean()),
            "shuf_gap": max(0.0, same - float(ss["hit"].mean())),
            "params_changed": m_edit["params_changed"],
            **search.regress(sd, base_d, dev),
        }
        if ret:
            sr = search.score(model, ret, fmt, tail=tr)
            gr = search.regress(sr, base_r, ret)
            e.update(ret_delta=float((sr["hit"] - base_r["hit"]).mean()), ret_r2w=gr["lost"], ret_changed=gr["changed"], ret_ece=gr["ece"])
        if far:
            sf = search.score(model, far, fmt, tail=tf)
            gf = search.regress(sf, base_f, far)
            e.update(far_acc=float(sf["hit"].mean()), far_delta=float((sf["hit"] - base_f["hit"]).mean()), far_r2w=gf["lost"])
        # Restore untouched weights in-place.
        cur_t = cap_mod.tensors((model.backbone, model.head))
        with torch.no_grad():
            for ck in m_edit["changed"]:
                cur_t[ck].copy_(base_cpu[ck].to(cur_t[ck].device))
        res.append(e)
        print(f"  {c['name']:<26} dev={e['hits'].mean():.4f} shuf={e['shuf_acc']:.4f}(gap {e['shuf_gap']:+.3f}) ece={e['ece']:.3f}"
              + (f" ret_d={e['ret_delta']:+.3f}(L{e['ret_r2w']:.3f})" if ret else "")
              + (f" far={e['far_acc']:.4f}({e['far_delta']:+.3f})" if far else ""), flush=True)

    # User-specified custom profile overrides defaults when provided.
    user_bud = dict(PROFILES.get(profile, PROFILES["balanced"]))
    if ret_loss_max is not None:
        user_bud["ret_loss_max"] = float(ret_loss_max)
    if ret_drop_max is not None:
        user_bud["ret_drop_max"] = float(ret_drop_max)
    if far_drop_max is not None:
        user_bud["far_drop_max"] = float(far_drop_max)
    if shuf_gap_max is not None:
        user_bud["shuf_gap_max"] = float(shuf_gap_max)

    all_profiles = {**PROFILES, "requested": user_bud}
    groups = [r["group_id"] for r in dev]
    recs = recommend_profiles(res, base_d["hit"], splits, groups, budgets_by_profile=all_profiles)
    front = search.pareto_frontier(res)

    print("\n=== DISCOVER PARETO FRONTIER (accuracy vs worst-case regression) ===")
    for pt in front:
        far_s = f" far={pt['far_acc']:.4f}({pt['far_delta']:+.3f})" if "far_acc" in pt else ""
        print(f"  dev={pt['dev_acc']:.4f} | max_reg={pt['max_regression']:.4f} (ret_r2w={pt['ret_r2w']:.4f}{far_s}) | ece={pt['ece']:.3f} | {os.path.basename(pt['args']['path'])}")

    print("\n=== RECOMMENDATIONS BY USE-CASE PROFILE ===")
    for pname in ("strict", "balanced", "max-accuracy", "requested"):
        r = recs.get(pname)
        tag = f" ({profile})" if pname == "requested" else ""
        if r is None:
            print(f"  {pname + tag:<24}: nothing to recommend: no candidate is both inside the budget and ahead of the "
                  "untouched model on at least half the dev splits (relax --max-ret-loss / --max-far-drop, or it is no gain)")
        else:
            print(f"  {pname + tag:<24}: {r['name']:<26} dev={r['dev_acc']:.4f} shuf={r['shuf_acc']:.4f} max_reg={r['max_regression']:.4f} ece={r['ece']:.3f}")

    pick_rec = recs.get("requested")
    for e in res:
        e["dev_acc"] = float(e.pop("hits").mean())
    report = {
        "block": best_block, "ceiling": float(ceil), "depth_scan": scan,
        "base_dev_acc": float(base_d["hit"].mean()), "base_shuf_acc": float(base_s["hit"].mean()),
        **({"base_ret_acc": float(base_r["hit"].mean())} if base_r else {}),
        **({"base_far_acc": float(base_f["hit"].mean())} if base_f else {}),
        "profile": profile, "requested_budget": user_bud,
        "pareto": front, "recommendations": recs, "candidates": res, "peak_gb": round(peak_gb(), 2),
    }
    out_json = os.path.join(out, "discover.json")
    json.dump(report, open(out_json, "w"), indent=2, default=str)
    ledger.rec(kind="discover", task=cfg["task"]["id"], run=out, block=best_block,
               n_candidates=len(res), pick=pick_rec and pick_rec["args"])
    if pick_rec:
        print(f'''\nsaved {out_json}. Next: add this candidate to your config, then run `prereg` and `run` for the sealed test:

[[candidate]]
name = "{pick_rec['name']}"
edit = "wisetrim_lab.edits:apply"
args = {{ path = "{pick_rec['args']['path']}", dose = {pick_rec['args']['dose']} }}''')
    else:
        print(f"\nsaved {out_json}. No candidate met the {profile!r} budget; inspect `pareto` in {out_json}.")
    del model, base_cpu
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return report
