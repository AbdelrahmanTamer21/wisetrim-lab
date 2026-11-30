"""wisetrim-lab scout <config>: a map of every block from one gradient pass, before any block is paid for.

    [scout]
    held = 150                 # held train rows each block's one-step push is tried on
    max_tokens = 384           # longer prompts are skipped in the gradient pass (memory)

`graft` and `explore` pay for a block before they know what it is worth: label vectors fitted by eight gradient passes,
then every row read there (about half an hour a block on a 0.8B model). The scout asks every block the two
questions a graft depends on, for about the price of one of them:
  push    can a vector added after this block make the model pick a label? One backward pass per row gives, at every
          block at once, the direction that raises the right answer. Its mean over a label's rows, scaled to the
          [write] cap, is a label vector fitted with a single step; it is added by hand on held rows (`write.ceiling`).
  read    can the label be read from what this block's MLP sees? A linear probe on the MLP's input at the answer
          position (5-fold), the same input a graft's detector reads.
A block is worth paying for when both are high. The one-step push is a floor for the fitted one, not its value: use
the map to choose which blocks go into `[explore] blocks`, and let `search` decide between them.
Only train rows are read. Writes scout.json to the run dir.
"""
import json
import os

import numpy as np
import torch

from . import graft, pipeline, write


def passes(model, rows, fmt, labels, log=print):
    """One forward and one backward pass per row. Per block: the sum over each label's rows of d log p(gold) / d (the
    block's output at the written position) [blocks, labels, hidden], the mean size of that output [blocks], and the
    MLP's input there [blocks, rows, hidden]."""
    layers = model.backbone.layers
    acts, xin = {}, {}
    hooks = [model.backbone.get_input_embeddings().register_forward_hook(lambda m, i, o: o.requires_grad_(True))]  # puts every activation in the graph
    for b, layer in enumerate(layers):
        hooks.append(layer.register_forward_hook(lambda m, i, o, b=b: acts.__setitem__(b, o[0] if isinstance(o, tuple) else o)))
        hooks.append(layer.mlp.register_forward_pre_hook(lambda m, i, b=b: xin.__setitem__(b, i[0])))
    hid = model.head.in_features
    G, size, X = torch.zeros(len(layers), len(labels), hid), torch.zeros(len(layers)), [[] for _ in layers]
    try:
        for j, r in enumerate(rows):
            lg, at = write._logits(model, r, fmt), write._at(model, r, fmt)
            grads = torch.autograd.grad(torch.log_softmax(lg, -1)[r["options"].index(r["gold"])], [acts[b] for b in range(len(layers))])
            for b in range(len(layers)):
                G[b, labels.index(r["gold"])] += grads[b][0, at].float().cpu()
                size[b] += float(acts[b][0, at].detach().float().norm())
                X[b].append(xin[b][0, at].detach().float().cpu())
            acts.clear(); xin.clear(); del grads, lg
            getattr(model, "_cap", {}).clear()  # the capture hooks hold graph slices too
            if model.device.type == "mps":
                from . import capture as cap_mod
                cap_mod._MPS[0] = max(cap_mod._MPS[0], torch.mps.driver_allocated_memory())
                if j % 50 == 49:
                    torch.mps.empty_cache()
            if j % 100 == 99:
                log(f"scout rows {j + 1}/{len(rows)}")
    finally:
        for h in hooks:
            h.remove()
    return G, size / len(rows), torch.stack([torch.stack(x) for x in X])


def read(X, y, folds=5):
    """How often a linear probe on X names the label, on rows it was not fitted on."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    X = (X - X.mean(0)) / X.std(0).clamp(min=1e-6)
    k = min(folds, int(np.bincount(y).min()))
    return float(cross_val_score(LogisticRegression(C=0.01, max_iter=300), X.numpy(), y, cv=StratifiedKFold(k, shuffle=True, random_state=0)).mean()) if k > 1 else float("nan")


def main(cfg, out):
    wc, sc, fmt = cfg.get("write", {}), cfg.get("scout", {}), cfg["task"]["state_format"]
    model, labels, _, held, small, _ = write.setup(cfg, out)
    small = [r for r in graft.spread(small, graft.formats(cfg.get("graft", {}))) if len(write._ids(model, r, fmt)) <= sc.get("max_tokens", 384)]
    held = held[:sc.get("held", 150)]
    G, size, X = passes(model, small, fmt, labels)
    y = np.array([labels.index(r["gold"]) for r in small])
    Lh = write.label_logits(model, held, fmt, labels)
    base = float((Lh.argmax(-1) == torch.tensor([labels.index(r["gold"]) for r in held])).float().mean())
    rows = []
    for b, layer in enumerate(model.backbone.layers):
        D = wc.get("cap", 0.6) * size[b] * G[b] / G[b].norm(dim=-1, keepdim=True).clamp(min=1e-12)  # one step: the mean gradient, at the cap
        rows.append({"block": b, "push": write.ceiling(model, held, fmt, layer, labels, D.to(model.device)), "read": read(X[b], y)})
        print(f"block {b:>2}: one-step push {rows[-1]['push']:.3f} (untouched {base:.3f}) | label read from the MLP's input {rows[-1]['read']:.3f}", flush=True)
    best = sorted(rows, key=lambda r: -min(r["push"], r["read"]))[:3]
    json.dump({"untouched": base, "rows": len(small), "held": len(held), "blocks": rows}, open(os.path.join(out, "scout.json"), "w"), indent=1)
    print(f"{len(small)} rows, one gradient pass each; {len(held)} held rows per block; peak {pipeline.peak_gb():.1f} GB")
    print(f'''saved {os.path.join(out, "scout.json")}. A graft needs both: a push that works and a label it can read. Pay for these blocks first:

[explore]
blocks = {sorted(r["block"] for r in best)}''')
