"""H120 confirmation: a graft fitted with other fit settings (FIT, JSON of graft.fit keywords, "n" = neurons), scored
through the model exactly as H119: same rows, same sets, three seeds, every row's logits kept. The untouched model's
answers must equal the ones H119 kept. Run from the harness root: PYTHONPATH=. python -P <this file>. SMOKE=1 for a tiny pass."""
import json
import os
import sys
import time

import numpy as np
import torch

from wisetrim_lab import data, graft, pipeline, stats, write

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import evalkit as K  # noqa: E402

SMOKE, quiet, t0 = bool(os.environ.get("SMOKE")), (lambda s: None), time.time()
KW = json.loads(os.environ.get("FIT", "{}"))
N, TAG = KW.pop("n", 64), os.environ.get("TAG", "h120")
OLD = None if SMOKE else json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "h119_rows.json")))
SEEDS, STEPS, cut = ((0,), 30, lambda rows, n: rows[:8]) if SMOKE else ((0, 1, 2), 3000, lambda rows, n: rows[:n])
FMT, model, labels, solve, held, small, protect, ns = K.airline(SMOKE, 40 if SMOKE else 10000)
T = torch.load(os.path.join(HERE, "h113_table_smoke.pt" if SMOKE else "h113_table.pt"), weights_only=True)
assert T["ids"] == [r["id"] for r in solve], "H113's table is for other rows"
D, X, Xo, Xp, Xpo = (T[k] for k in ("D", "X", "Xo", "Xp", "Xpo"))
y, neg, mlp = torch.tensor([labels.index(r["gold"]) for r in solve]), torch.cat([Xp, Xo, Xpo]), model.backbone.layers[12].mlp
ORIG = {k: getattr(mlp, k).weight.detach().clone() for k in ("gate_proj", "up_proj", "down_proj")}
idx, _ = graft.unused(mlp, torch.cat([X, Xo, Xp, Xpo]), N)
ARMS = {}
if os.environ.get("GRAFTS"):  # grafts an earlier run fitted and kept: nothing is fitted here
    ARMS = torch.load(os.path.join(HERE, os.environ["GRAFTS"]), weights_only=True)
    kept = ARMS.pop("neurons")
    assert SMOKE or torch.equal(kept, idx), "the kept grafts are for other neurons"  # the smoke table is too small to pick the same neurons
    idx = kept
else:
    for s in SEEDS:
        t = time.time()
        ARMS[f"graft, seed {s}"] = graft.fit(X, D[y], neg, N, KW.get("lam", 10.0), KW.get("steps", STEPS), seed=s, device=model.device, log=quiet, **{k: v for k, v in KW.items() if k not in ("lam", "steps")})
        print(f"seed {s}: fitted on {len(X)} rows in {time.time() - t:.0f} s", flush=True)
    ARMS = {f"{k}, strength {a:g}": (g[0], g[1], g[2] * a) for k, g in ARMS.items() for a in map(float, os.environ.get("STRENGTHS", "1").split(","))}
    torch.save({k: [p.cpu() for p in g] for k, g in ARMS.items()} | {"neurons": idx}, os.path.join(HERE, TAG + ("_smoke" if SMOKE else "") + "_grafts.pt"))

# rows: nothing here is a fit row; the offset rows are train rows no fit used
fit_ids = {r["id"] for r in solve + held + small}
dev = data.load(f"{K.RUN}/dev.jsonl")
late = dev[800:1200]  # the first 800 dev rows carried every earlier look
SETS = {"airline dev": cut(dev, len(dev)),
        "airline dev 800 to 1200, format 5": [K.variant(model, r, FMT, "Decide what the speaker means in the closing line of this exchange.", ns["DESCS"]["c"]) for r in cut(late, 400)],
        "airline dev 800 to 1200, format 6": [K.variant(model, r, FMT, "Name the intent behind the newest message.", None) for r in cut(late, 400)],
        "families never in the stay-silent rows": cut(data.load("runs/skill/unseen_measure.jsonl"), 300),
        "far wordings (CLINC, six shared intents)": cut(data.load(f"{K.RUN}/novel_dev.jsonl"), 708),
        "sibling domain 1": cut(data.load(f"{K.RUN}/retention_0_dev.jsonl"), 200), "sibling domain 2": cut(data.load(f"{K.RUN}/retention_1_dev.jsonl"), 200)}
stay = {(r["task_id"], r["group_id"]) for r in protect} | {r["id"] for r in protect}
clean = SETS["families never in the stay-silent rows"]
assert not any(r["id"] in stay or (r["task_id"], r["group_id"]) in stay for r in clean) and not {r["task_id"] for r in clean} & {r["task_id"] for r in protect}, \
    "the clean set shares a row, a conversation or a task family with the stay-silent rows"
if os.environ.get("SEAL"):  # H122: half of the test conversations and the sealed far set; the look goes to the ledger first
    import random
    from wisetrim_lab import ledger
    test = data.load(f"{K.RUN}/test.jsonl")
    convs = sorted({r["group_id"] for r in test})
    random.Random(0).shuffle(convs)
    half = set(convs[:len(convs) // 2])
    SETS = {"test, half A": [r for r in test if r["group_id"] in half], "sealed far set": data.load(f"{K.RUN}/novel_seal.jsonl")}
    if SMOKE:
        SETS = {k: dev[:8] for k in SETS}  # a smoke pass never reads a sealed row
    else:
        print(ledger.open_tests([(k, rows, ledger.sha(f"{K.RUN}/{f}.jsonl")) for (k, rows), f in zip(SETS.items(), ("test", "novel_seal"))],
                                ledger.sha(os.path.join(HERE, os.environ["GRAFTS"])), reason=os.environ["SEAL"]), flush=True)
assert not fit_ids & {r["id"] for rows in SETS.values() for r in rows}, "a fit row is in a scored set"
tmp = os.path.join(HERE, TAG + "_tmp.pt")


def score(rows, names):
    """Option logits per row for the untouched model and each named arm, blocks 0 to 11 run once."""
    tail = write.Tail(model, rows, FMT, 12)
    assert tail.ok, "scoring from block 12 differs from whole passes"
    res = {}
    for name in ["untouched"] + names:
        path = K.paste(model, 12, idx, ARMS[name], tmp) if name != "untouched" else None
        with torch.inference_mode():
            res[name] = [tail.logits(model, i).float().cpu() for i in range(len(rows))]
        path and K.take_out(model, path)
        assert all(torch.equal(getattr(mlp, k).weight, w) for k, w in ORIG.items()), "the model was not restored"
    return res


def read(rows, logits):
    pick = [r["options"][int(l.argmax())] for r, l in zip(rows, logits)]
    return {"pick": pick, "hit": np.array([p == r["gold"] for p, r in zip(pick, rows)], float), "conf": np.array([float(torch.softmax(l, -1).max()) for l in logits])}


def beside(rows, x, u):
    groups, pts = [r["group_id"] for r in rows], lambda v: [round(100 * q, 1) for q in v]
    return {"acc": round(float(x["hit"].mean()), 4), "calibration error": round(K.ece(x["hit"], x["conf"]), 4),
            "against untouched, points [95%, by conversation]": pts(stats.boot_mean(x["hit"] - u["hit"], groups)),
            "answers changed": round(float(np.mean([p != q for p, q in zip(x["pick"], u["pick"])])), 4),
            "right to wrong": round(float(((u["hit"] == 1) & (x["hit"] == 0)).mean()), 4), "wrong to right": round(float(((u["hit"] == 0) & (x["hit"] == 1)).mean()), 4)}


every = list(ARMS)
out, kept, logit = {"seconds": {}}, {}, {}
for name, rows in SETS.items():
    t = time.time()
    logit[name] = score(rows, every)
    looks = {a: read(rows, l) for a, l in logit[name].items()}
    assert SMOKE or name not in OLD or looks["untouched"]["pick"] == OLD[name]["untouched"], "the untouched model answers differently from H119"
    kept[name] = {"ids": [r["id"] for r in rows], "gold": [r["gold"] for r in rows], **{a: v["pick"] for a, v in looks.items()}}
    out[name] = {"rows": len(rows), "conversations": len({r["group_id"] for r in rows}), "untouched": {"acc": round(float(looks["untouched"]["hit"].mean()), 4),
                 "calibration error": round(K.ece(looks["untouched"]["hit"], looks["untouched"]["conf"]), 4)}, **{a: beside(rows, v, looks["untouched"]) for a, v in looks.items() if a != "untouched"}}
    out["seconds"][name] = round(time.time() - t)
    print(name + ": " + json.dumps(out[name]), flush=True)
    json.dump(out, open(os.path.join(HERE, TAG + ("_smoke" if SMOKE else "") + ".json"), "w"), indent=1)

torch.save(logit, os.path.join(HERE, TAG + ("_smoke" if SMOKE else "") + "_logits.pt"))  # every row's option logits: later questions need no model pass

out["seconds"]["all"], out["peak GB"] = round(time.time() - t0), round(pipeline.peak_gb(), 1)
json.dump(out, open(os.path.join(HERE, TAG + ("_smoke" if SMOKE else "") + ".json"), "w"), indent=1)
json.dump(kept, open(os.path.join(HERE, TAG + ("_smoke" if SMOKE else "") + "_rows.json"), "w"))
os.path.exists(tmp) and os.remove(tmp)
print(f"done in {out['seconds']['all']} s, peak {out['peak GB']} GB", flush=True)
