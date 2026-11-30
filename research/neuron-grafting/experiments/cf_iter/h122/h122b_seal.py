"""H122, offline: the held-out look (h122_rows.json, h122_logits.pt from h120_confirm.py with SEAL) beside the routes
that change no weight: offsets fitted on H119's offset rows, the bag of words on the graft's fit rows, the lookup table,
the commonest label. First option on a tie. No model pass. Run from the harness root."""
import collections
import json
import os
import sys

import numpy as np
import torch

from wisetrim_lab import data, stats, write

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import evalkit as K  # noqa: E402

RUN = "runs/multidogo-airline-ea0936679dd5"
R, L = json.load(open(os.path.join(HERE, "h122_rows.json"))), torch.load(os.path.join(HERE, "h122_logits.pt"), weights_only=True)
R9, L9 = json.load(open(os.path.join(HERE, "h119_rows.json"))), torch.load(os.path.join(HERE, "h119_logits.pt"), weights_only=True)
train = data.load(f"{RUN}/train.jsonl")
every = [r for n in ("test", "novel_seal", "train", "dev") for r in data.load(f"{RUN}/{n}.jsonl")]
byid = {r["id"]: r for r in every}
assert len(byid) == len(every), "two rows share an id across the files"
labels = sorted(train[0]["options"])
fit_rows = [byid[i] for i in torch.load(os.path.join(HERE, "h113_table.pt"), weights_only=True)["ids"]]
OFFS = "offset rows (train)"


def label_order(rows, logits):
    out = torch.zeros(len(rows), len(labels))
    for i, (r, l) in enumerate(zip(rows, logits)):
        out[i, [labels.index(o) for o in r["options"]]] = l.float()
    return out


off_rows = [byid[i] for i in R9[OFFS]["ids"]]
b = write.offsets(label_order(off_rows, L9[OFFS]["untouched"]), torch.tensor([labels.index(r["gold"]) for r in off_rows]))
with_off = lambda rows, logits: [r["options"][int((l.float() + b[[labels.index(o) for o in r["options"]]]).argmax())] for r, l in zip(rows, logits)]
dev = [byid[i] for i in R9["airline dev"]["ids"]]  # the same offsets must give back the practice-row count the paper prints
assert sum(p == r["gold"] for p, r in zip(with_off(dev, L9["airline dev"]["untouched"]), dev)) == json.load(open(os.path.join(HERE, "h119b.json")))["practice rows"]["correct of rows"]["untouched + offsets"][0], "offsets differ from h119b's"
table = collections.defaultdict(collections.Counter)
for r in train:
    table[r["utterance"].lower().strip()][r["gold"]] += 1
top = collections.Counter(r["gold"] for r in train).most_common(1)[0][0]
pts = lambda v: [round(100 * float(q), 1) for q in v]
out = {"tie rule": "an exact tie between two option logits goes to the option shown first"}
for name, d in R.items():
    rows, gold, grp = [byid[i] for i in d["ids"]], np.array(d["gold"]), [byid[i]["group_id"] for i in d["ids"]]
    pick = {a: np.array(v) for a, v in d.items() if a not in ("ids", "gold")}
    for a in pick:  # the kept answers are the stored logits' first highest option
        assert [r["options"][int(l.argmax())] for r, l in zip(rows, L[name][a])] == list(pick[a]), "stored logits and answers do not line up"
    pick["untouched + offsets"] = np.array(with_off(rows, L[name]["untouched"]))
    pick["bag of words"] = np.array(K.bag_of_words(fit_rows, rows))
    seen = np.array([r["utterance"].lower().strip() in table for r in rows])
    pick["table of train utterances"] = np.array([table[r["utterance"].lower().strip()].most_common(1)[0][0] if s else top for r, s in zip(rows, seen)])
    pick["always the commonest label"] = np.full(len(rows), top)
    hit = {a: (v == gold).astype(float) for a, v in pick.items()}
    seeds = [a for a in hit if a.startswith("graft")]
    u = hit["untouched"]
    out[name] = {
        "rows": len(rows), "conversations": len(set(grp)), "message seen in train": int(seen.sum()),
        "correct of rows": {a: int(v.sum()) for a, v in hit.items()}, "accuracy, % [95%, by conversation]": {a: pts(stats.boot_mean(v, grp)) for a, v in hit.items()},
        "against untouched, points [95%, by conversation]": {a: pts(stats.boot_mean(v - u, grp)) for a, v in hit.items() if a != "untouched"},
        "graft seeds, %": {"each": [round(100 * float(hit[s].mean()), 1) for s in seeds], "mean": round(100 * float(np.mean([hit[s].mean() for s in seeds])), 1),
                           "spread, points": round(100 * float(max(hit[s].mean() for s in seeds) - min(hit[s].mean() for s in seeds)), 1)},
        "bag of words over the first seed, points [95%]": pts(stats.boot_mean(hit["bag of words"] - hit[seeds[0]], grp)),
        "first seed over offsets, points [95%]": pts(stats.boot_mean(hit[seeds[0]] - hit["untouched + offsets"], grp)),
        "answers changed from untouched": {a: int((pick[a] != pick["untouched"]).sum()) for a in seeds + ["same neurons erased"]},
        "mean recall over labels": {a: round(float(np.mean([hit[a][gold == lab].mean() for lab in sorted(set(gold))])), 4) for a in ["untouched", "untouched + offsets", "bag of words"] + seeds},
        "recall by label, untouched / first seed / bag of words": {lab: [int((gold == lab).sum())] + [round(float(hit[a][gold == lab].mean()), 3) for a in ("untouched", seeds[0], "bag of words")] for lab in sorted(set(gold))}}
json.dump(out, open(os.path.join(HERE, "h122b.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
