"""wisetrim-lab census <config>: how much each MLP neuron adds, so that idle ones can host a graft or be pruned.

    [census]
    n = 200                    # train rows of the task read (seeded sample)
    keep = 300                 # other tasks' rows read: the retention files' train side and the [write] protect rows
    taylor = 200               # of those rows, how many also get a gradient pass (0: skip it)

Two scores per neuron of every block, [blocks, neurons]:
  energy   its mean squared firing times the squared size of its output column, over every position of the prompts:
           how much it adds to the residual stream. Forward passes only. The measure `graft` picks its slots by.
  keep     |firing x gradient| of the model's own answer margin (`locate`): how much the answers move with it.
Writes census.pt to the run dir and prints, per block, the share of output the idlest neurons carry, then the
[search] block that screens `wisetrim_lab.edits:prune` with its random control. Take the census on the model you
will prune: after a graft, the grafted neurons are no longer idle on the task's rows, and the census has to see that.
Only train rows, the retention files' train side and protect rows are read.
Measured (H112, 0.8B decision model): the same share pruned in every block is never free (5% changed 3 to 11% of
answers); the idle neurons sit in the last block (83% of it under a hundredth of its mean, 1.2% of the model's
weights). Zeroing those: no measurable accuracy or calibration change on five sets, 0.3 to 5.7% of answers changed;
with a census that had not read two of the tasks, 11% changed on one of them (H112b, H112c). So let the census read
every task you want to keep, and screen the prune beside its random control.
"""
import os
import random

import torch

from . import write


def energy(model, rows, fmt, log=print, batch_tokens=4096):
    """[blocks, neurons] float64: mean squared firing x squared output-column size, over every position of `rows`."""
    mlps = [layer.mlp for layer in model.backbone.layers]
    tot, n = [torch.zeros(m.down_proj.in_features, dtype=torch.float64) for m in mlps], [0]
    cur_lens = [None]

    def hook(b):
        def f(mod, i):
            x = i[0]
            lens = cur_lens[0]
            if lens is None:
                tot[b] += x[0].float().pow(2).sum(0).cpu().double()
                n[0] += x.shape[1] if b == 0 else 0
            else:
                acc = torch.zeros(x.shape[-1], device=x.device, dtype=torch.float32)
                for bi, L in enumerate(lens):
                    acc += x[bi, :L].float().pow(2).sum(0)
                tot[b] += acc.cpu().double()
                if b == 0:
                    n[0] += sum(lens)
        return f
    hooks = [m.down_proj.register_forward_pre_hook(hook(b)) for b, m in enumerate(mlps)]
    no_mask = getattr(model, "_no_mask", None)
    try:
        if no_mask is not None and len(rows) > 1 and getattr(model.device, "type", "cpu") != "cpu":
            seqs = [write._ids(model, r, fmt) for r in rows]
            order = sorted(range(len(rows)), key=lambda i: len(seqs[i]))
            pad = getattr(getattr(model, "tok", None), "pad_token_id", 0) or 0
            i, done = 0, 0
            with torch.inference_mode():
                while i < len(order):
                    j = i + 1
                    while j < len(order) and (j - i + 1) * len(seqs[order[j]]) <= batch_tokens:
                        j += 1
                    grp = order[i:j]
                    lens = [len(seqs[k]) for k in grp]
                    x = torch.full((len(grp), lens[-1]), pad, dtype=torch.long, device=model.device)
                    for bi, k in enumerate(grp):
                        x[bi, :lens[bi]] = torch.tensor(seqs[k], dtype=torch.long, device=model.device)
                    model.rows = [rows[k] for k in grp]
                    cur_lens[0] = lens
                    model.backbone(input_ids=x, use_cache=False, attention_mask=no_mask)
                    cur_lens[0] = None
                    done += len(grp)
                    if done // 200 > (done - len(grp)) // 200:
                        log(f"census rows {done}/{len(rows)}")
                    i = j
        else:
            for j, r in enumerate(rows):
                with torch.inference_mode():
                    write._logits(model, r, fmt)
                if j % 200 == 199:
                    log(f"census rows {j + 1}/{len(rows)}")
    finally:
        cur_lens[0] = None
        for h in hooks:
            h.remove()
    assert n[0], "no rows to take a census on"
    return torch.stack([t / n[0] * m.down_proj.weight.detach().float().pow(2).sum(0).cpu().double() for t, m in zip(tot, mlps)])


def idle_share(E, share):
    """Per block: the share of the block's output energy that its idlest `share` of neurons carry."""
    k = int(round(share * E.shape[1]))
    return E.sort(-1).values[:, :k].sum(-1) / E.sum(-1)


def summary(E):
    lines = ["block  output carried by the idlest 10% / 25% / 50% of neurons   neurons that carry 99%"]
    for b in range(E.shape[0]):
        top = E[b].sort(descending=True).values.cumsum(0) / E[b].sum()
        lines.append(f"{b:>5}  {100 * float(idle_share(E, 0.1)[b]):5.2f}% / {100 * float(idle_share(E, 0.25)[b]):5.2f}% / "
                     f"{100 * float(idle_share(E, 0.5)[b]):5.2f}%                          {100 * float((top < 0.99).sum() + 1) / E.shape[1]:5.1f}%")
    return "\n".join(lines)


def main(cfg, out):
    from . import locate, pipeline
    cc, fmt = cfg.get("census", {}), cfg["task"]["state_format"]
    # the rows a write may read: train rows, and other tasks' rows that no dev or sealed set measures on (a census
    # taken on retention dev would pick the neurons on the rows `search` then scores the prune on)
    model, _, train, _, _, keep = write.setup(cfg, out)
    keep = keep[:]
    random.Random(1).shuffle(keep)
    rows = train[:cc.get("n", 200)] + keep[:cc.get("keep", 300)]
    c = {"energy": energy(model, rows, fmt), "n": len(rows)}
    if cc.get("taylor", 200):
        random.Random(2).shuffle(rows)
        c["keep"] = locate.scores(model, rows[:1], rows[:cc.get("taylor", 200)], fmt)["keep"]
    path = os.path.join(out, "census.pt")
    torch.save(c, path)
    print(summary(c["energy"]))
    print(f"census on {len(rows)} prompts, peak {pipeline.peak_gb():.1f} GB")
    print(f'''saved {path}. Screen a prune on dev, with the random control beside it:

[search]
edit = "wisetrim_lab.edits:prune"
args = {{ path = "{path}" }}
grid = {{ under = [0.01, 0.03, 0.1], by = ["energy"{', "keep"' if "keep" in c else ""}] }}   # or share = [...]: the same share of every block

[[candidate]]                # the control: as many random neurons in the same blocks
name = "prune-random"
edit = "wisetrim_lab.edits:prune"
args = {{ path = "{path}", under = 0.01, seed = 0 }}''')
