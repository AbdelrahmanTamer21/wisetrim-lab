"""wisetrim-lab explore <config>: every way this harness can put the skill into weights, side by side, from one capture.

    [explore]
    blocks = [4, 12]           # default: the [write] block. Early blocks suit facts keyed on a name, middle ones a labelling skill
    arms = [                   # default: the six below. Any [write] or [graft] solve setting can be an arm key
      { method = "write" },
      { method = "write", columns = 512 },
      { method = "graft", neurons = 16 },
      { method = "graft", neurons = 64 },
      { method = "graft", neurons = 64, balance = "tasks" },
      { method = "graft", neurons = 64, balance = "clusters" },
      { method = "graft", neurons = 128, blocks = [12] },   # an arm for some blocks only
    ]
    stacks = [["b12_graft_64", "b4_graft_16"]]    # arms of this run pasted together as one candidate: different blocks,
                                                  # each with its own number of neurons

This is the tool for finding what suits one model and task: any block, any number of neurons, any [write] or [graft]
solve setting (and `rows`, fewer task rows) is an arm, and arms at different blocks can be stacked into one candidate.
The model is read once per block (label vectors and MLP inputs go to that block's table) and every arm is then
fitted offline; a later run with more arms or blocks fits only what is new, and `search` scores only the new files. A quarter
of the protected task families is kept out of each arm's first fit: what the arm writes at their answers is the nearest
offline stand-in for "a task nobody protected". The arm is then fitted again with every family and saved to
<run>/explore/, and the printed [search] block scores all the saved files as real weights on dev.

Read the table within one method. Across methods it does not rank: on the 0.8B general model the linear write and the
graft pointed at the right label equally often offline (0.88 and 0.89) and scored 0.725 and 0.85 as weights (H80,
H81). Only the search decides between methods. No arm is removed for losing on one model: a method that is second
here can be first on another model or task, and the table is how you find out on yours.
"""
import json
import os
import random

import torch

from . import graft, write

ARMS = [
    {"method": "write"},
    {"method": "write", "columns": 512},
    {"method": "graft", "neurons": 16},
    {"method": "graft", "neurons": 64},
    {"method": "graft", "neurons": 64, "distill": True},
    {"method": "graft", "neurons": 64, "balance": "tasks"},
    {"method": "cascade", "dose": 1.10},
]


def main(cfg, out):
    wc, gc, ec, fmt = cfg.get("write", {}), cfg.get("graft", {}), cfg.get("explore", {}), cfg["task"]["state_format"]
    model, labels, solve_rows, held, small, protect = write.setup(cfg, out)
    fams = sorted({r["task_id"] for r in protect})
    random.Random(0).shuffle(fams)
    left = set(fams[:len(fams) // 4])
    kept, unseen = ([r for r in protect if (r["task_id"] in left) == b] for b in (False, True))
    if not unseen:
        print("fewer than four task families in the protected rows: nothing to leave out, so the 'families it never saw' columns are empty")
    fs = graft.formats(gc)
    small, solve_rows = graft.spread(small, fs), graft.spread(solve_rows, fs)
    gold = lambda rows: torch.tensor([labels.index(r["gold"]) for r in rows])
    os.makedirs(os.path.join(out, "explore"), exist_ok=True)
    arms, book = ec.get("arms", ARMS), os.path.join(out, "explore.json")
    done = {r["arm"]: r for r in json.load(open(book))} if os.path.exists(book) else {}  # earlier rounds: an arm fitted before is not fitted again
    table = []
    for block in ec.get("blocks", [wc.get("block", len(model.backbone.layers) // 2)]):
        mlp = model.backbone.layers[block].mlp
        mod, tab = mlp.down_proj, graft.table_for(model, cfg, out, block)
        v = graft.label_vectors(tab, model, cfg, out, block, labels, small, held, solve_rows[:1500], fs)
        D, ceil = v["D"], v["ceil"]
        V, vn = D[gold(solve_rows)], float(D.norm(dim=-1).mean())
        size = lambda o, vn=vn: float(o.pow(2).sum(-1).mean().sqrt()) / vn if len(o) else None  # as a share of a label vector
        X, Xo = tab.inputs(solve_rows)
        Xh = tab.inputs(held)[0]
        (Xp, Xpo), (Xu, Xuo) = (tab.inputs(rs) if rs else (X[:0], X[:0]) for rs in (kept, unseen))
        Xt = tab.once("text", graft._sha(open(gc["text"]).read()), lambda: graft.prose(model, gc["text"], mlp)) if gc.get("text") else X[:0]  # ordinary text every graft arm stays silent on
        K = None  # the linear write's keys and covariance: read only if an arm asks for them (a pass per row, not stored)
        unused_order = None  # cached energy-sorted neuron order per block (avoids rescanning 50k rows per arm)
        print(f"block {block}: ceiling {ceil:.3f} on {len(held)} held train rows; {len(solve_rows)} solve rows in {len(fs)} prompt format(s), "
              f"{len(kept)} protected rows of {len(fams) - len(left)} families, {len(unseen)} rows of {len(left)} families left out; "
              f"{tab.new} prompts passed through the model for this block", flush=True)
        for arm in arms:
            if block not in arm.get("blocks", [block]):  # an arm may be for some blocks only: each block can have its own sizes
                continue
            arm = {k: v for k, v in arm.items() if k != "blocks"}
            name = f"b{block}_" + "_".join(str(v) for v in arm.values())
            assert name not in {r["arm"] for r in table}, f"[explore] two arms would both be saved as {name}.pt: {arm} (the name is the arm's values in order: change one)"
            key = graft._sha(2, arm, block, tab.T["key"], len(solve_rows), len(kept), len(unseen), sorted(gc.items(), key=str), sorted(wc.items(), key=str))
            path = os.path.join(out, "explore", name + ".pt")
            if done.get(name, {}).get("key") == key and os.path.exists(path):
                table.append(done[name])
                print(f"  {name:<28} right label {'-' if done[name]['right'] is None else format(done[name]['right'], '.3f')} (fitted in an earlier round)", flush=True)
                continue
            if arm["method"] == "write" and K is None:
                s1, s2 = ({"sum": torch.zeros(mod.in_features, mod.in_features, dtype=torch.float64), "n": 0} for _ in range(2))
                K, Kh = write.keys(model, solve_rows, fmt, mod, s1), write.keys(model, held, fmt, mod)
                Kp, Ku = (write.keys(model, rs, fmt, mod, s, every=True) if rs else K[:0] for rs, s in ((kept, s1), (unseen, s2)))
            for final in (False, True):  # first without the left-out families (measured), then with them (saved)
                if arm["method"] == "write":
                    cov = ((s1["sum"] + final * s2["sum"]) / (s1["n"] + final * s2["n"])).float()
                    cols = write.columns(K, cov, arm.get("columns", wc.get("columns")))
                    dW = write.solve(K[:, cols], V, torch.cat([Kp, Ku] if final else [Kp])[:, cols], cov[cols][:, cols], arm.get("lam", wc.get("lam", 3.0)))
                    f = lambda k, x, cols=cols, dW=dW: k[:, cols] @ dW.T
                    rest = float((dW @ cov[cols][:, cols] @ dW.T).trace().clamp(min=0).sqrt()) / vn
                    file = {"module": f"layers.{block}.mlp.down_proj", "columns": cols, "delta": dW}
                elif arm["method"] == "cascade":
                    if not final:
                        # A cascade has no offline stand-in for these columns (its second block reads the first through
                        # the model): they stay empty, and only the search scores it.
                        row = {"arm": name, **arm, "block": block, "ceiling": ceil, "key": key,
                               "right": None, "unseen_size": None, "unseen_over_tenth": None, "elsewhere": None, "weights": 0}
                        continue
                    next_b = block + 1
                    assert next_b < len(model.backbone.layers), f"cascade arm at block {block} needs block + 1 < {len(model.backbone.layers)}"
                    tab_n = graft.table_for(model, cfg, out, next_b)
                    vn_next = graft.label_vectors(tab_n, model, cfg, out, next_b, labels, small, held, solve_rows[:1500], fs)
                    Xn_s, Xno_s = tab_n.inputs(held + (kept + unseen)[:min(400, len(kept) + len(unseen))])
                    Xneg_all = torch.cat([Xp, Xu, Xo, Xpo, Xt, Xuo])
                    file = graft.cascade(
                        model, fmt, labels, X[:arm.get("rows", len(X))], gold(solve_rows[:arm.get("rows", len(X))]),
                        Xneg_all, Xh, vn_next["D"], block, torch.cat([Xn_s, Xno_s]), held[:32],
                        theta=arm.get("theta"), theta_q=arm.get("theta_q", 0.05), theta_margin=arm.get("theta_margin", 0.8),
                        dose=arm.get("dose", 1.10), tau=arm.get("tau", 0.10),
                        n_dec=arm.get("decoder_neurons", gc.get("decoder_neurons", 128)),
                        steps=arm.get("steps", gc.get("steps", 3000)), log=lambda s: None,
                    )
                    row["weights"] = sum(v.numel() for blk in file["blocks"] for v in blk.values() if torch.is_tensor(v) and v.is_floating_point())
                else:
                    assert arm["method"] == "graft", f"[explore] arm method must be write, graft or cascade, not {arm['method']!r}"
                    Xa, other = torch.cat([Xp, Xu] if final else [Xp]), torch.cat([Xo, Xpo, Xt, Xuo] if final else [Xo, Xpo, Xt])
                    w = torch.cat([graft.weights(Xa, kept + unseen if final else kept, arm.get("balance", gc.get("balance", "rows"))), torch.ones(len(other))])
                    n = arm.get("rows", len(X))  # fewer task rows: how much data this graft needs
                    use_sub = arm.get("subspace", gc.get("subspace", True))
                    loss_m = arm.get("loss", gc.get("loss", "ce" if use_sub else "mse"))
                    G, U, Dn = graft.fit(X[:n], V[:n], torch.cat([Xa, other]), arm.get("neurons", gc.get("neurons", 64)), arm.get("lam", gc.get("lam", 10.0)),
                                         arm.get("steps", gc.get("steps", 3000)), device=model.device, log=lambda s: None, w=w,
                                         solo=arm.get("solo", gc.get("solo", 0.0)), noise=arm.get("noise", gc.get("noise", 0.0)), batch=arm.get("batch", gc.get("batch")),
                                         wd=arm.get("wd", gc.get("wd", 0.01)), gate_reg=arm.get("gate_reg", gc.get("gate_reg", 0.05)),
                                         bias_init=arm.get("bias_init", gc.get("bias_init", 1.0)),
                                         subspace=D if use_sub else None, loss=loss_m,
                                         labels_y=gold(solve_rows[:n]) if (loss_m == "ce" or arm.get("distill", False)) else None,
                                         val=(Xh, D[gold(held)], gold(held), D) if len(Xh) else None,
                                         hard_neg=arm.get("hard_neg", gc.get("hard_neg", 0.0)),
                                         distill=arm.get("distill", gc.get("distill", False)))
                    f = lambda k, x, G=G, U=U, Dn=Dn: graft.net(x, G, U, Dn)
                    rest = size(f(None, other))
                    if final:
                        if unused_order is None:
                            unused_order = graft.unused(mlp, torch.cat([X, Xa, other]), mlp.gate_proj.out_features)[0]
                        file = {"block": block, "neurons": unused_order[:len(G)], "gate": G, "up": U, "down": Dn}
                    else:
                        file = {"block": block, "neurons": torch.arange(len(G)), "gate": G, "up": U, "down": Dn}
                if not final:
                    at = f(Ku if arm["method"] == "write" else None, Xu)
                    row = {"arm": name, **arm, "block": block, "ceiling": ceil, "key": key,
                           "right": float(((f(Kh if arm["method"] == "write" else None, Xh) @ D.T).argmax(-1) == gold(held)).float().mean()),
                           "unseen_size": size(at), "unseen_over_tenth": float((at.norm(dim=-1) > 0.1 * vn).float().mean()) if len(at) else None,
                           "elsewhere": rest, "weights": sum(v.numel() for v in file.values() if torch.is_tensor(v) and v.is_floating_point())}
            row["path"] = path
            torch.save(file, path)
            table.append(row)
            show = lambda v, fm: "-" if v is None else format(v, fm)
            print(f"  {name:<28} right label {show(row['right'], '.3f')} | families it never saw: size {show(row['unseen_size'], '.3f')}, over a tenth of a label "
                  f"vector on {show(row['unseen_over_tenth'], '.1%')} | other positions {show(row['elsewhere'], '.3f')} | {row['weights']:,} weights", flush=True)
    by = {r["arm"]: r for r in table}
    stacks = []
    for names in ec.get("stacks", []):  # one candidate made of arms at different blocks, each fitted on the untouched model
        assert all(n in by for n in names), f"[explore] stacks: {[n for n in names if n not in by]} is not an arm of this run; arms are {sorted(by)}"
        assert len({by[n]["block"] for n in names}) == len(names), f"[explore] stacks: {names} puts two arms in one block (they would take the same neurons)"
        stacks.append({"arm": "+".join(names), "stack": names, "path": [by[n]["path"] for n in names], "weights": sum(by[n]["weights"] for n in names)})
        print(f"  {stacks[-1]['arm']}: {len(names)} arms as one candidate, {stacks[-1]['weights']:,} weights", flush=True)
    with open(book, "w") as fh:
        json.dump(list({**done, **by}.values()), fh, indent=1)  # arms of earlier rounds stay in the book
    print(f'''saved {len(table)} candidates and {book}. Within one method, prefer the right label with the least written at
families it never saw. Between methods only real weights on dev decide:

[search]
edit = "wisetrim_lab.edits:apply"
grid = {{ path = {json.dumps([r["path"] for r in table + stacks])} }}''')
