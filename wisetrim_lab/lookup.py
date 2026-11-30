"""wisetrim-lab lookup <config>: many facts of one kind as a lookup, added as new neurons. No gradient step.

    [lookup]
    block = 4                  # default: the [write] block. Early blocks suit facts keyed on a name
    reach = 0.98               # the threshold is the similarity this share of fit rows reaches against a key made of
                               # their subject's other rows; 0.95 is stricter and cost recall on real-word subjects
    width = 0.02               # how wide the step from "nothing" to "the fact" is, in similarity

Every train row carries "subject", the text its fact is keyed on, and each subject appears in two or more sentences
with one answer. A fitted fact graft (`graft`) is the smaller edit for a few dozen facts. With hundreds of names of
one kind it stops telling a written name from a look-alike (2,222 facts: 94% of unseen names written on, with more
steps, more neurons or more weight on the look-alikes alike; H117g, H117i), although the names sit apart where it
reads them. This builds what the fit does not find:
  key        per subject, the mean direction of the MLP's input at the subject over its sentences.
  step       two units of the MLP's own form, silu(g.x) * (u.x), the second shifted: their difference is 0 below a
             similarity threshold and the subject's label vector above it.
  threshold  the MLP has no bias. The threshold rides on a direction fitted in closed form (ridge) to read each
             input's own length, so the gate is length * (similarity - threshold) on every input. Two other
             carriers failed: the inputs' mean direction swings by 30%, and whitened keys leak (H117k).
The units are added, not pasted: two per subject is more than a block has idle (`edits.widen`), so no existing
weight changes and the control is the untouched model. Measured (H117l, 2,222 facts, 5 s to build): 0.942 to 0.983 on
the fact questions, no answer changed on four other-task sets, 5.6% on names nothing was written about (fitted:
47.8%); real-word subjects lower than fitted (0.908 against 1.000). The MLP of that block is then wider than the
model's config says: the checkpoint is served with the edit applied at load. Writes lookup.pt to the run dir.
"""
import os

import torch

from . import graft, write


def build(groups, vecs, every, reach=0.98, width=0.02, c=4.0):
    """(gate, up, down) of two units per subject, and the numbers behind them. `groups`: per subject its MLP inputs
    [sentences, hidden]; `vecs` [subjects, hidden]: what each writes; `every`: inputs of every kind the block sees
    (the length direction is fitted on them)."""
    unit = lambda X: X / X.norm(dim=-1, keepdim=True)
    keys = torch.stack([unit(unit(g).mean(0, keepdim=True))[0] for g in groups])
    loo = torch.cat([(unit(g) * unit(unit(g).sum(0, keepdim=True) - unit(g))).sum(-1) for g in groups])  # each row against a key made of its other sentences
    C = (every.T @ every / len(every)).double()
    wn = torch.linalg.solve(C + 1e-4 * C.diagonal().mean() * torch.eye(len(C), dtype=torch.float64),
                            (every.double() * every.norm(dim=-1, keepdim=True).double()).mean(0)).float()  # wn . x reads the length of x
    lens = torch.stack([(g @ wn).mean() for g in groups])[:, None]  # each subject's own length: its step and its write are scaled to it
    theta = min(float(loo.quantile(1 - reach)), 1 - 2 * width)  # identical sentences would ask for a similarity of 1: leave the step its room
    g0 = c / (width * lens) * (keys - theta * wn)
    info = {"threshold": theta, "units": 2 * len(keys), "length read, 5% / 95% of true": [float(v) for v in ((every @ wn) / every.norm(dim=-1)).quantile(torch.tensor([0.05, 0.95]))]}
    return (torch.cat([g0, g0 - c * wn / lens]), (wn / lens).repeat(2, 1), torch.cat([vecs.T / c, -vecs.T / c], 1)), info


def main(cfg, out):
    wc, lc, fmt = cfg.get("write", {}), cfg.get("lookup", {}), cfg["task"]["state_format"]
    model, labels, rows, held, small, protect = write.setup(cfg, out)
    assert all("subject" in r for r in rows + held), 'lookup: every train row needs "subject", the text its fact is keyed on'
    block = lc.get("block", wc.get("block", 4))
    mlp, tab = model.backbone.layers[block].mlp, graft.table_for(model, cfg, out, block)
    D = graft.label_vectors(tab, model, cfg, out, block, labels, small, held, rows[:1500], [(None, None)])["D"]
    (X, Xo), (Xp, Xpo), Xh = tab.inputs(rows), tab.inputs(protect), tab.inputs(held)[0]
    by = {}
    for i, r in enumerate(rows):
        by.setdefault(r["subject"], []).append(i)
    bad = [s for s, ix in by.items() if len(ix) < 2 or len({rows[i]["gold"] for i in ix}) > 1]
    assert not bad, f"lookup: each subject needs two or more sentences and one answer; not so for {bad[:5]} ({len(bad)} subjects)"
    subj = sorted(by)
    g, info = build([X[by[s]] for s in subj], D[[labels.index(rows[by[s][0]]["gold"]) for s in subj]], torch.cat([X, Xo, Xp, Xpo]), lc.get("reach", 0.98), lc.get("width", 0.02))
    vn = float(D.norm(dim=-1).mean())
    hx = [i for i, r in enumerate(held) if r["subject"] in by]  # held sentences of written subjects
    Vh = D[[labels.index(held[i]["gold"]) for i in hx]]
    near = float(((graft.net(Xh[hx], *g) - Vh).norm(dim=-1) / Vh.norm(dim=-1) < 0.3).float().mean()) if hx else float("nan")
    quiet = torch.cat([Xo, Xp, Xpo])
    leak = float((graft.net(quiet, *g).norm(dim=-1) > 0.1 * vn).float().mean()) if len(quiet) else float("nan")
    path = os.path.join(out, "lookup.pt")
    torch.save({"block": block, "append": True, "width": mlp.gate_proj.out_features, "gate": g[0], "up": g[1], "down": g[2]}, path)
    print(f"block {block}: {len(subj)} subjects as {info['units']} new neurons ({sum(t.numel() for t in g):,} weights), threshold {info['threshold']:.3f}; the length direction reads "
          f"{info['length read, 5% / 95% of true'][0]:.3f} to {info['length read, 5% / 95% of true'][1]:.3f} of true\n"
          f"offline: {near:.3f} of {len(hx)} held sentences within 0.3 of the fact's vector; {leak:.1%} of {len(quiet)} other positions and other tasks' answers written on\n"
          f'saved {path}. Only real weights on dev decide:\n\n[search]\nedit = "wisetrim_lab.edits:apply"\ngrid = {{ path = ["{path}"] }}')
