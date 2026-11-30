"""H119b: what explains the far-wording result, and every practice-row number of the paper under one tie rule (an
exact tie between two option logits goes to the option shown first, as in the served decision). No model pass: H119's
stored logits and answers, plus a bag of words fitted again with and without its history feature.
Run from the harness root: PYTHONPATH=. python -P <this file>"""
import collections
import json
import os
import sys

import numpy as np
import torch
from scipy.stats import beta

from wisetrim_lab import data, stats, write

HERE, RUN = os.path.dirname(os.path.abspath(__file__)), "runs/multidogo-airline-ea0936679dd5"
sys.path.insert(0, HERE)
import evalkit as K  # noqa: E402

STEM = os.environ.get("STEM", "h119")  # another checkpoint's run of h119_clean.py
H, R = (json.load(open(os.path.join(HERE, n))) for n in (f"{STEM}.json", f"{STEM}_rows.json"))
LOGIT = torch.load(os.path.join(HERE, f"{STEM}_logits.pt"), weights_only=True)
DEV, FAR, OFFS = "airline dev", "far wordings (CLINC, six shared intents)", "offset rows (train)"
FMT = sorted(k for k in H if "format" in k)
SEEDS = sorted(k for k in H[DEV] if k.startswith("graft, seed"))
S0, ERASED, UO, GO = SEEDS[0], "same neurons erased", "untouched + offsets", SEEDS[0] + " + offsets"
byid = {r["id"]: r for n in ("dev", "train", "novel_dev") for r in data.load(f"{RUN}/{n}.jsonl")}
labels = sorted(byid[R[DEV]["ids"][0]]["options"])
pts = lambda v: [round(100 * float(q), 1) for q in v]
count = lambda v: [int(v.sum()), len(v)]
rows_of = lambda name: [byid[i] for i in R[name]["ids"]]


def by_label(name, arm):
    """Logits in label order, for fitting offsets."""
    L = torch.zeros(len(R[name]["ids"]), len(labels))
    for i, (r, l) in enumerate(zip(rows_of(name), LOGIT[name][arm])):
        L[i, [labels.index(o) for o in r["options"]]] = l
    return L, torch.tensor([labels.index(r["gold"]) for r in rows_of(name)])


def picks(name, arm, b=None, only=None):
    """The label each row gets: highest option logit, first option on a tie; b adds one offset per label,
    only keeps a subset of labels in play. Checks the stored logits give back the answers the run kept."""
    rows = rows_of(name)
    assert all(len(r["options"]) == len(labels) for r in rows), "a row does not show every label"
    assert [r["options"][int(l.argmax())] for r, l in zip(rows, LOGIT[name][arm])] == R[name][arm], "stored logits and rows do not line up"
    out = []
    for r, l in zip(rows, LOGIT[name][arm]):
        idx = [labels.index(o) for o in r["options"]]
        l = l.float() + (b[idx] if b is not None else 0)
        if only is not None:
            l = l.masked_fill(torch.tensor([i not in only for i in idx]), -1e9)
        out.append(idx[int(l.argmax())])
    return np.array(out)


out = {"tie rule": "an exact tie between two option logits goes to the option shown first"}
off = {arm: write.offsets(*by_label(OFFS, arm)) for arm in ("untouched", S0)}
arms = lambda name, more=(): {a: picks(name, a) for a in ["untouched", ERASED] + SEEDS} | {UO: picks(name, "untouched", off["untouched"])} | {a: f() for a, f in more}

# 1. the practice rows in detail
rows, y = rows_of(DEV), np.array([labels.index(r["gold"]) for r in rows_of(DEV)])
groups, train = [r["group_id"] for r in rows], data.load(f"{RUN}/train.jsonl")
fit_rows, far_rows = [byid[i] for i in torch.load(os.path.join(HERE, os.environ.get("TABLE", "h113_table.pt")), weights_only=True)["ids"]], rows_of(FAR)
no_hist = lambda rs: [{**r, "history": ""} for r in rs]
BOW = {"bag of words": (fit_rows, rows, far_rows), "bag of words, message only": (no_hist(fit_rows), no_hist(rows), no_hist(far_rows))}
bow = {name: [np.array([labels.index(p) for p in K.bag_of_words(f, held)]) for held in (d, fr)] for name, (f, d, fr) in BOW.items()}
table = collections.defaultdict(collections.Counter)
for r in train:
    table[r["utterance"].lower().strip()][r["gold"]] += 1
top = collections.Counter(r["gold"] for r in train).most_common(1)[0][0]
seen = np.array([r["utterance"].lower().strip() in table for r in rows])
pick = arms(DEV, [(GO, lambda: picks(DEV, S0, off[S0]))]) | {k: v[0] for k, v in bow.items()}
pick["table of train utterances"] = np.array([labels.index(table[r["utterance"].lower().strip()].most_common(1)[0][0] if s else top) for r, s in zip(rows, seen)])
pick["always the commonest label"] = np.full(len(rows), labels.index(top))
hit = {a: (v == y).astype(float) for a, v in pick.items()}
for s in SEEDS + ["untouched", ERASED]:
    assert abs(hit[s].mean() - H[DEV][s if s != "untouched" else "untouched"]["acc"]) < 6e-5, "practice accuracy differs from the run's"
ci = lambda v, m=None: pts(stats.boot_mean(v if m is None else v[m], groups if m is None else [g for g, k in zip(groups, m) if k]))
early, late = np.arange(len(rows)) < 800, (np.arange(len(rows)) >= 800) & (np.arange(len(rows)) < 1200)
recall = lambda a: {lab: round(float(hit[a][y == i].mean()), 4) for i, lab in enumerate(labels) if (y == i).any()}
share = {lab: round(float((y == i).mean()), 4) for i, lab in enumerate(labels)}
seeds = [float(hit[s].mean()) for s in SEEDS]
out["practice rows"] = {
    "rows": len(rows), "conversations": len(set(groups)), "correct of rows": {a: count(v) for a, v in hit.items()},
    "accuracy, % [95%, by conversation]": {a: ci(v) for a, v in hit.items()},
    "graft seeds": {"each": [round(s, 5) for s in seeds], "mean": round(float(np.mean(seeds)), 5), "spread, points": round(100 * (max(seeds) - min(seeds)), 1)},
    "gain over untouched, points": {a: ci(hit[a] - hit["untouched"]) for a in hit if a != "untouched"},
    "graft seed 0 over offsets alone, points": ci(hit[S0] - hit[UO]), "graft + offsets over graft, points": ci(hit[GO] - hit[S0]),
    "first 800 rows / the rest": {a: [count(v[early]), count(v[~early])] for a, v in hit.items()},
    "message seen in train / not seen": {"seen rows": int(seen.sum()), **{a: [count(v[seen]), count(v[~seen])] for a, v in hit.items()}},
    "share of rows by label": share, "recall by label": {a: recall(a) for a in ("untouched", UO, S0, GO)},
    "mean recall over labels": {a: round(float(np.mean(list(recall(a).values()))), 4) for a in ("untouched", UO, ERASED, GO) + tuple(SEEDS)},
    "points of the graft's gain that come from each label": {lab: round(100 * share[lab] * (recall(S0)[lab] - recall("untouched")[lab]), 1) for lab in recall(S0)}}
out["practice rows"]["calibration error, ten bins"] = {  # confidence is the chosen option's probability; hits follow this file's tie rule
    a: round(K.ece(hit[a], np.array([float(torch.softmax(l.float(), -1).max()) for l in LOGIT[DEV][a]])), 4) for a in ["untouched"] + SEEDS}
for a, v in out["practice rows"]["calibration error, ten bins"].items():
    assert abs(v - H[DEV][a]["calibration error"]) < 0.01, "calibration error is far from the run's"

# 1b. where the gold option ranks for the untouched model, and what each route answers per label
rank = np.array([1 + int((l.float() > l.float()[r["options"].index(r["gold"])]).sum()) for r, l in zip(rows, LOGIT[DEV]["untouched"])])  # ties count for the model
out["practice rows"]["untouched model, rank of the gold option"] = {"top 1": count(rank <= 1), "top 2": count(rank <= 2), "top 3": count(rank <= 3), "mean reciprocal rank": round(float((1 / rank).mean()), 4)}
out["practice rows"]["per label: rows, answers given, of them right"] = {
    a: {lab: [int((y == i).sum()), int((pick[a] == i).sum()), int(((pick[a] == i) & (y == i)).sum())] for i, lab in enumerate(labels)} for a in ("untouched", UO, S0, "bag of words")}

# 2. the far set: every arm, what the wrong answers pick, recall by label
yf, gf = np.array([labels.index(r["gold"]) for r in far_rows]), [r["group_id"] for r in far_rows]
six = sorted(set(yf.tolist()))
fpick = arms(FAR, [(GO, lambda: picks(FAR, S0, off[S0]))]) | {k: v[1] for k, v in bow.items()}
fhit = {a: (v == yf).astype(float) for a, v in fpick.items()}
known = {"untouched": picks(FAR, "untouched", only=six), UO: picks(FAR, "untouched", off["untouched"], six), S0: picks(FAR, S0, only=six)}
bal = lambda h, yy: round(float(np.mean([h[yy == i].mean() for i in six])), 4)
out["far wordings"] = {
    "rows": len(yf), "labels that occur": [labels[i] for i in six], "options shown per row": len(labels), "correct of rows": {a: count(v) for a, v in fhit.items()},
    "against untouched, points [95%]": {a: pts(stats.boot_mean(v - fhit["untouched"], gf)) for a, v in fhit.items() if a != "untouched"},
    "graft seed 0 over offsets": pts(stats.boot_mean(fhit[S0] - fhit[UO], gf)),
    "share of wrong answers that are a label outside the six": {a: round(float(np.mean([p not in six for p in v[v != yf]])), 3) for a, v in fpick.items()},
    "correct of rows when only the six labels may be picked": {a: count(v == yf) for a, v in known.items()},
    "mean recall over the six labels": {a: bal(v, yf) for a, v in fhit.items()},
    "recall by label": {a: {labels[i]: round(float(fhit[a][yf == i].mean()), 3) for i in six} for a in ("untouched", UO, S0)}}
assert abs(fhit["bag of words"].mean() - H[FAR]["bag of words on the graft's fit rows"]) < 2e-3, "the bag of words here differs from the run's"

# 3. practice rows with the six far labels: home wording, far labels
m = np.isin(y, six)
gm = [g for g, k in zip(groups, m) if k]
out["practice rows with the six far labels"] = {
    "rows": int(m.sum()), "correct of rows": {a: count(v[m]) for a, v in hit.items()},
    "against untouched, points [95%]": {a: pts(stats.boot_mean(v[m] - hit["untouched"][m], gm)) for a, v in hit.items() if a != "untouched"},
    "mean recall over the six labels": {a: bal(v[m], y[m]) for a, v in hit.items()}}

# 3b. the same rows weighted to the far set's label frequencies (a reviewer: six labels in common is not the same mix)
wt = np.array([float((yf == i).mean() / (y[m] == i).mean()) for i in y[m]])  # mean 1 over these rows
out["practice rows with the six far labels"]["weighted to the far set's label frequencies, against untouched, points [95%]"] = {
    a: pts(stats.boot_mean(wt * (hit[a][m] - hit["untouched"][m]), gm)) for a in (UO, S0, "bag of words")}

# 4. the same 400 practice rows in the standard prompt and in the two formats no fit saw
assert all(R[k]["ids"] == [r["id"] for r in np.array(rows, dtype=object)[late]] for k in FMT), "the format sets are other rows"
gl, yl = [g for g, k in zip(groups, late) if k], y[late]
out["rows 800 to 1,200 by format"] = {"standard": {"correct of rows": {a: count(hit[a][late]) for a in ["untouched", UO] + SEEDS},
                                                   "graft over offsets, points [95%]": {s: pts(stats.boot_mean(hit[s][late] - hit[UO][late], gl)) for s in SEEDS}}}
for k in FMT:
    h = {a: (v == yl).astype(float) for a, v in arms(k).items()}
    out["rows 800 to 1,200 by format"][k.split(", ")[-1]] = {
        "correct of rows": {a: count(h[a]) for a in ["untouched", UO] + SEEDS}, "offsets against untouched, points [95%]": pts(stats.boot_mean(h[UO] - h["untouched"], gl)),
        "graft against untouched, points [95%]": {s: pts(stats.boot_mean(h[s] - h["untouched"], gl)) for s in SEEDS},
        "graft over offsets, points [95%]": {s: pts(stats.boot_mean(h[s] - h[UO], gl)) for s in SEEDS}}

# 5. changed answers as counts, with an exact 97.5% upper bound
out["changed answers"] = {}
for k in ("families never in the stay-silent rows", "sibling domain 1", "sibling domain 2", FAR):
    n = len(R[k]["ids"])
    out["changed answers"][k] = {"rows": n}
    for a in SEEDS + [ERASED]:
        c = sum(p != q for p, q in zip(R[k][a], R[k]["untouched"]))
        out["changed answers"][k][a] = {"count": c, "upper bound": round(float(beta.ppf(0.975, c + 1, n - c)), 4)}
json.dump(out, open(os.path.join(HERE, f"{STEM}b.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
