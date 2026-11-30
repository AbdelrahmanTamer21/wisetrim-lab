"""H113: updating a graft that is already in the model, as labelled rows arrive in stages (predictions: prereg.md).
Run from the harness root: PYTHONPATH=. python -P <this file> <out.json>. SMOKE=1 for a tiny pass. The activation
table is kept in h113_table.pt, so a second run skips the capture."""
import json
import os
import sys
import time

import torch

from wisetrim_lab import graft, pipeline, write

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import evalkit as K  # noqa: E402

SMOKE, quiet = bool(os.environ.get("SMOKE")), lambda s: None
STAGES = [10, 20, 40] if SMOKE else [1000, 3000, 10000]
FMT, model, labels, solve, held, small, protect, ns = K.airline(SMOKE, STAGES[-1])
layer = model.backbone.layers[12]
mlp = layer.mlp
gold = lambda rows: torch.tensor([labels.index(r["gold"]) for r in rows])

TAB = os.path.join(HERE, "h113_table_smoke.pt" if SMOKE else "h113_table.pt")
if os.path.exists(TAB):
    T = torch.load(TAB, weights_only=True)
    assert T["ids"] == [r["id"] for r in solve], "the stored table is for other rows"
else:
    grab = {}  # the early stop reads what a whole pass reads
    hook = mlp.register_forward_pre_hook(lambda mod, i: grab.__setitem__("x", i[0][0].float()))
    with torch.inference_mode():
        write._logits(model, solve[0], FMT)
    hook.remove()
    assert torch.equal(grab["x"], write.reach(model, solve[0], FMT, mlp)), "the early stop reads another tensor than a whole pass"
    t = time.time()
    D = write.vectors(model, small, FMT, layer, labels, 1 if SMOKE else 8, 0.6, log=quiet)
    print(f"label vectors on {len(small)} rows: {time.time() - t:.0f} s", flush=True)
    t = time.time()
    T = {"D": D.float().cpu(), "ceiling": write.ceiling(model, held, FMT, layer, labels, D), "ids": [r["id"] for r in solve]}
    print(f"ceiling on {len(held)} rows: {time.time() - t:.0f} s ({(time.time() - t) / len(held):.3f} s a row, whole passes)", flush=True)
    for k, rows in (("X", solve), ("Xh", held), ("Xp", protect)):
        t = time.time()
        T[k], T[k + "o"] = graft.inputs(model, rows, FMT, mlp)
        print(f"captured {k}: {len(rows)} rows, {time.time() - t:.0f} s ({(time.time() - t) / len(rows):.3f} s a row, stopped at block 12)", flush=True)
    torch.save(T, TAB)
D, X, Xo, Xh, Xho, Xp, Xpo = (T[k] for k in ("D", "X", "Xo", "Xh", "Xho", "Xp", "Xpo"))
assert len(Xo) == 4 * len(X), "four other positions per task row, in row order"
y, yh = gold(solve), gold(held)
idx, share = graft.unused(mlp, torch.cat([X, Xo, Xp, Xpo]), 128)  # idlest first: 64 for version 1, 32 more at each growth
print(f"ceiling of the label vectors {T['ceiling']:.3f} on {len(held)} held rows; the 64 / 96 / 128 idlest neurons of block 12 carry "
      f"{share:.1e} of its output (128)", flush=True)
neg = lambda lo, hi: torch.cat([Xp, Xo[4 * lo:4 * hi], Xpo])
size = lambda out: float(out.norm(dim=-1).mean() / D.norm(dim=-1).mean())


def fit(rows, lo, hi, n=64, steps=3000, V=None, **kw):
    """A graft on task rows `rows`; the other positions of rows lo..hi are in the stay-silent set beside the protected rows."""
    t = time.time()
    g = graft.fit(X[rows], D[y[rows]] if V is None else V, neg(lo, hi), n, 10.0, 30 if SMOKE else steps, device=model.device, log=quiet, **kw)
    return {"g": g, "sec": round(time.time() - t, 1), "rows": len(rows)}


def join(a, b):
    return tuple(torch.cat([p, q], 1 if i == 2 else 0) for i, (p, q) in enumerate(zip(a, b)))


def paste(g):
    return K.paste(model, 12, idx[:len(g[0])], g, os.path.join(HERE, "h113_tmp.pt"))


def take_out(path):
    K.take_out(model, path)
    assert all(torch.equal(getattr(mlp, k).weight, w) for k, w in ORIG.items()), "the model was not restored"


ORIG = {k: getattr(mlp, k).weight.detach().clone() for k in ("gate_proj", "up_proj", "down_proj")}
a, b, c = STAGES
ar = torch.arange
G, prev = {"version 1": fit(ar(a), 0, a)}, {}
v1 = G["version 1"]["g"]
G[f"steps only {b}"] = fit(ar(a), 0, a, steps=1000, start=v1)
# own answers: version 1, in the model, labels the new rows of stage 2; the confident ones join the fit with those labels
path = paste(v1)
p = torch.softmax(write.label_logits(model, solve[a:b], FMT, labels), -1)
take_out(path)
conf, own = p.max(-1)
sure = (conf >= 0.9).nonzero().flatten()
rows = torch.cat([ar(a), a + sure])
G[f"own answers {b}"] = {**fit(rows, 0, b, steps=1000, start=v1, V=D[torch.cat([y[:a], own[sure]])]),
                         "kept": round(len(sure) / (b - a), 3), "kept labels right": round(float((own[sure] == y[a:b][sure]).float().mean()), 3)}
last = {m: ("version 1", v1) for m in ("refit", "warm", "warm, new rows only", "grow")}
for lo, hi in ((a, b), (b, c)):
    for mode in list(last):
        name, g0 = last[mode]
        if mode == "refit":
            new = fit(ar(hi), 0, hi)
        elif mode == "warm":
            new = fit(ar(hi), 0, hi, steps=1000, start=g0)
        elif mode == "warm, new rows only":
            new = fit(ar(lo, hi), lo, hi, steps=1000, start=g0)
        else:  # the earlier neurons stay as they are; 32 more learn what is still missing
            new = fit(ar(hi), 0, hi, n=32, steps=1500, have=(graft.net(X[:hi], *g0), graft.net(neg(0, hi), *g0)))
            new["g"] = join(g0, new["g"])
        G[f"{mode} {hi}"], prev[f"{mode} {hi}"] = new, name
        last[mode] = (f"{mode} {hi}", new["g"])
prev.update({f"steps only {b}": "version 1", f"own answers {b}": "version 1"})
for name, v in G.items():  # what the fit says without the model: free, and the first thing an update is judged by
    w = lambda x: graft.net(x, *v["g"])
    v["offline"] = {"right label on held rows": round(float(((w(Xh) @ D.T).argmax(-1) == yh).float().mean()), 3), "size there": round(size(w(Xh)), 3),
                    "size at other tasks' answers": round(size(w(Xp)), 4), "size at other positions": round(size(w(Xho)), 4), "neurons": len(v["g"][0])}
    print(f"{name}: {v['rows']} rows, {v['sec']} s, " + json.dumps({k: v[k] for k in v if k not in ("g", "sec", "rows")}), flush=True)

sets = K.sets(model, FMT, ns, SMOKE, solve + held + small)
t = time.time()
SUF = {k: write.Tail(model, rows, FMT, 12) for k, rows in sets.items()}  # blocks 0 to 11 run once per row; every version is scored from block 12 on
n = sum(map(len, sets.values()))
print(f"states entering block 12 for {n} rows: {time.time() - t:.0f} s", flush=True)
t = time.time()
assert all(t.ok for t in SUF.values()), "scoring from block 12 differs from whole passes"
looks = {"untouched": {k: K.look(model, rows, FMT, SUF[k]) for k, rows in sets.items()}}
print(f"one look at {n} rows from block 12: {time.time() - t:.0f} s ({(time.time() - t) / n:.3f} s a row)", flush=True)
out = {"untouched": {k: {"acc": round(float(v["hit"].mean()), 4), "ece": round(K.ece(v["hit"], v["conf"]), 4), "rows": len(v["pick"])} for k, v in looks["untouched"].items()}}
print("untouched: " + json.dumps(out["untouched"]), flush=True)
for name, v in G.items():
    path = paste(v["g"])
    looks[name] = {k: K.look(model, rows, FMT, SUF[k]) for k, rows in sets.items()}
    take_out(path)
    out[name] = {"fit": {k: v[k] for k in v if k != "g"}, "against untouched": {k: K.against(looks[name][k], looks["untouched"][k]) for k in sets}}
    if name in prev:
        out[name]["previous version"] = prev[name]
        out[name]["against the previous version"] = {k: {q: K.against(looks[name][k], looks[prev[name]][k])[q] for q in ("changed", "lost", "won")} for k in sets}
    print(name + ": " + json.dumps(out[name]), flush=True)
    json.dump(out, open(sys.argv[1], "w"), indent=1)
torch.save({k: v["g"] for k, v in G.items()} | {"neurons": idx, "D": D, "labels": labels}, os.path.join(HERE, "h113_grafts_smoke.pt" if SMOKE else "h113_grafts.pt"))
os.remove(os.path.join(HERE, "h113_tmp.pt"))
print(f"done, peak {pipeline.peak_gb():.1f} GB", flush=True)
