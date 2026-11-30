"""H119: the 12-format airline graft measured again where two audits found the first account weak: three fit seeds, all
2,242 dev rows with every row's answer kept, intervals over conversations, offsets on the same rows, and a regression
set of task families that were never in the graft's stay-silent rows. Needs H113's table (h113_table.pt): no fit
row passes through the model. Run from the harness root: PYTHONPATH=. python -P <this file>. SMOKE=1 for a tiny pass."""
import collections
import json
import os
import random
import sys
import time

import numpy as np
import torch

from wisetrim_lab import data, graft, pipeline, stats, write

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import evalkit as K  # noqa: E402

SMOKE, quiet, t0 = bool(os.environ.get("SMOKE")), (lambda s: None), time.time()
STEM = os.environ.get("STEM", "h119")  # another checkpoint (MODEL, see evalkit.airline) writes under its own name
assert not os.environ.get("MODEL") or STEM != "h119", "set STEM with MODEL, or H119's files are overwritten"
name_of = lambda tail, ext: os.path.join(HERE, f"{STEM}{tail}_smoke.{ext}" if SMOKE else f"{STEM}{tail}.{ext}")
SEEDS, STEPS, cut = ((0,), 30, lambda rows, n: rows[:8]) if SMOKE else ((0, 1, 2), 3000, lambda rows, n: rows[:n])
FMT, model, labels, solve, held, small, protect, ns = K.airline(SMOKE, 40 if SMOKE else 10000)
T = K.table(os.path.join(HERE, os.environ.get("TABLE", "h113_table_smoke.pt" if SMOKE else "h113_table.pt")), model, FMT, labels, solve, held, small, protect, SMOKE)
print(f"right label vector by hand: {T['ceiling']:.3f} on {len(held)} held rows", flush=True)
D, X, Xo, Xp, Xpo = (T[k] for k in ("D", "X", "Xo", "Xp", "Xpo"))
y, neg, mlp = torch.tensor([labels.index(r["gold"]) for r in solve]), torch.cat([Xp, Xo, Xpo]), model.backbone.layers[12].mlp
ORIG = {k: getattr(mlp, k).weight.detach().clone() for k in ("gate_proj", "up_proj", "down_proj")}
idx, _ = graft.unused(mlp, torch.cat([X, Xo, Xp, Xpo]), 64)
ARMS = {}
for s in SEEDS:
    t = time.time()
    ARMS[f"graft, seed {s}"] = graft.fit(X, D[y], neg, 64, 10.0, STEPS, seed=s, device=model.device, log=quiet)
    print(f"seed {s}: fitted on {len(X)} rows in {time.time() - t:.0f} s", flush=True)
g0 = ARMS[f"graft, seed {SEEDS[0]}"]
ARMS["same neurons erased"] = (g0[0], g0[1], torch.zeros_like(g0[2]))
torch.save({k: [p.cpu() for p in g] for k, g in ARMS.items()} | {"neurons": idx}, os.path.join(HERE, f"{STEM}_grafts.pt"))

# rows: nothing here is a fit row; the offset rows are train rows no fit used
fit_ids = {r["id"] for r in solve + held + small}
dev, train = data.load(f"{K.RUN}/dev.jsonl"), data.load(f"{K.RUN}/train.jsonl")
spare = [r for r in train if r["id"] not in fit_ids]
random.Random(0).shuffle(spare)
late = dev[800:1200]  # the first 800 dev rows carried every earlier look
SETS = {"airline dev": cut(dev, len(dev)), "offset rows (train)": cut(spare, 1500),
        "airline dev 800 to 1200, format 5": [K.variant(model, r, FMT, "Decide what the speaker means in the closing line of this exchange.", ns["DESCS"]["c"]) for r in cut(late, 400)],
        "airline dev 800 to 1200, format 6": [K.variant(model, r, FMT, "Name the intent behind the newest message.", None) for r in cut(late, 400)],
        "families never in the stay-silent rows": cut(data.load("runs/skill/unseen_measure.jsonl"), 300),
        "far wordings (CLINC, six shared intents)": cut(data.load(f"{K.RUN}/novel_dev.jsonl"), 708),
        "sibling domain 1": cut(data.load(f"{K.RUN}/retention_0_dev.jsonl"), 200), "sibling domain 2": cut(data.load(f"{K.RUN}/retention_1_dev.jsonl"), 200)}
stay = {(r["task_id"], r["group_id"]) for r in protect} | {r["id"] for r in protect}
clean = SETS["families never in the stay-silent rows"]
assert not any(r["id"] in stay or (r["task_id"], r["group_id"]) in stay for r in clean) and not {r["task_id"] for r in clean} & {r["task_id"] for r in protect}, \
    "the clean set shares a row, a conversation or a task family with the stay-silent rows"
assert not fit_ids & {r["id"] for rows in SETS.values() for r in rows}, "a fit row is in a scored set"
tmp = os.path.join(HERE, f"{STEM}_tmp.pt")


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


def by_label(rows, logits):
    L = torch.zeros(len(rows), len(labels))
    for i, (r, l) in enumerate(zip(rows, logits)):
        L[i, [labels.index(o) for o in r["options"]]] = l
    return L


every, first = list(ARMS), [f"graft, seed {SEEDS[0]}"]
out, kept, logit = {"seconds": {}}, {}, {}
for name, rows in SETS.items():
    t = time.time()
    logit[name] = score(rows, first if name.startswith("offset") else every)
    looks = {a: read(rows, l) for a, l in logit[name].items()}
    kept[name] = {"ids": [r["id"] for r in rows], "gold": [r["gold"] for r in rows], **{a: v["pick"] for a, v in looks.items()}}
    out[name] = {"rows": len(rows), "conversations": len({r["group_id"] for r in rows}), "untouched": {"acc": round(float(looks["untouched"]["hit"].mean()), 4),
                 "calibration error": round(K.ece(looks["untouched"]["hit"], looks["untouched"]["conf"]), 4)}, **{a: beside(rows, v, looks["untouched"]) for a, v in looks.items() if a != "untouched"}}
    out["seconds"][name] = round(time.time() - t)
    print(name + ": " + json.dumps(out[name]), flush=True)
    json.dump(out, open(name_of("", "json"), "w"), indent=1)

torch.save(logit, name_of("_logits", "pt"))  # every row's option logits: later questions need no model pass

# the airline rows in detail: seeds, the easier first 800 rows, offsets, each label, words seen in train
rows, groups = SETS["airline dev"], [r["group_id"] for r in SETS["airline dev"]]
yd, yt = (torch.tensor([labels.index(r["gold"]) for r in rs]) for rs in (rows, SETS["offset rows (train)"]))
L = {a: by_label(rows, l) for a, l in logit["airline dev"].items()}
hit = {a: (v.argmax(1) == yd).float().numpy() for a, v in L.items()}
for a in ("untouched", first[0]):  # one offset per label, fitted on train rows from the same model's logits
    b = write.offsets(by_label(SETS["offset rows (train)"], logit["offset rows (train)"][a]), yt)
    L[a + " + offsets"] = L[a] + b
    hit[a + " + offsets"] = (L[a + " + offsets"].argmax(1) == yd).float().numpy()
table = collections.defaultdict(collections.Counter)
for r in train:
    table[r["utterance"].lower().strip()][r["gold"]] += 1
top = collections.Counter(r["gold"] for r in train).most_common(1)[0][0]
seen = np.array([r["utterance"].lower().strip() in table for r in rows])
hit["table of train utterances"] = np.array([(table[r["utterance"].lower().strip()].most_common(1)[0][0] if s else top) == r["gold"] for r, s in zip(rows, seen)], float)
hit["always the commonest label"] = np.array([r["gold"] == top for r in rows], float)
hit["bag of words on the graft's fit rows"] = np.array([p == r["gold"] for p, r in zip(K.bag_of_words(solve, rows, 300 if SMOKE else 2000), rows)], float)
far = SETS["far wordings (CLINC, six shared intents)"]
out["far wordings (CLINC, six shared intents)"]["bag of words on the graft's fit rows"] = round(float(np.mean([p == r["gold"] for p, r in zip(K.bag_of_words(solve, far, 300 if SMOKE else 2000), far)])), 4)
ci = lambda v, m=None: [round(100 * q, 1) for q in stats.boot_mean(v if m is None else v[m], groups if m is None else [g for g, k in zip(groups, m) if k])]
early = np.arange(len(rows)) < 800
seeds = [float(hit[f"graft, seed {s}"].mean()) for s in SEEDS]
recall = lambda a: {lab: round(float(hit[a][(yd == i).numpy()].mean()), 3) for i, lab in enumerate(labels) if (yd == i).any()}
out["airline dev in detail"] = {
    "accuracy [95%, by conversation]": {a: ci(v) for a, v in hit.items()},
    "graft seeds": {"each": [round(s, 4) for s in seeds], "mean": round(float(np.mean(seeds)), 4), "spread, points": round(100 * (max(seeds) - min(seeds)), 1)},
    "gain over untouched, points": {a: ci(hit[a] - hit["untouched"]) for a in hit if a != "untouched"},
    "graft seed 0 over offsets alone, points": ci(hit[first[0]] - hit["untouched + offsets"]),
    "graft + offsets over graft, points": ci(hit[first[0] + " + offsets"] - hit[first[0]]),
    "first 800 rows / the rest": {a: [round(float(v[early].mean()), 4), round(float(v[~early].mean()), 4) if (~early).any() else None] for a, v in hit.items()},
    "words seen in train / not seen": {"share seen": round(float(seen.mean()), 4), **{a: [round(float(v[seen].mean()), 4), round(float(v[~seen].mean()), 4) if (~seen).any() else None] for a, v in hit.items()}},
    "recall by label": {a: recall(a) for a in ("untouched", first[0], first[0] + " + offsets")},
    "mean recall over labels": {a: round(float(np.mean(list(recall(a).values()))), 4) for a in hit if a in L}}
out["seconds"]["all"], out["peak GB"] = round(time.time() - t0), round(pipeline.peak_gb(), 1)
json.dump(out, open(name_of("", "json"), "w"), indent=1)
json.dump(kept, open(name_of("_rows", "json"), "w"))
os.path.exists(tmp) and os.remove(tmp)
print(json.dumps(out["airline dev in detail"], indent=1), f"\ndone in {out['seconds']['all']} s, peak {out['peak GB']} GB", flush=True)
