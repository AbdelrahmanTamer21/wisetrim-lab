"""The numbers the paper takes from half_b_confirm.json (grafts, the refit Ret.-LoRA, bag of words; not the side-head,
merged LoRA or two-block LoRA rows of Table 1). No model is loaded and no run folder is needed: the conversation of each
scored row and the wording-match flags are in half_b_rows.json, in the row order of the stored hits (delete it to rebuild
it from runs/ and data/). Per arm: mean and seed standard deviation on each set; far-wording accuracy on the messages
whose text is not one of the 275 wordings; the full test set (half A and half B together); 95% intervals for the
difference between two arms, resampling conversations (2,000 resamples, hits averaged over seeds first); and the wording
arm's difference on dev, far-wording dev and the sealed far set without the rows that share a wording's text.
Run: python half_b_tables.py"""
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_lora_equal_data import CF, LAB, RUN, group_ci  # noqa: E402
from wisetrim_lab import data  # noqa: E402

out = json.load(open(f"{HERE}/half_b_confirm.json"))
arms = {}
for key, val in out.items():
    for arm, sets in (val["arms"] if key == "half_b" else val).items() if key != "open_extra" else ():
        arms.setdefault(arm, {}).update(sets)
for arm, sets in out.get("open_extra", {}).items():
    arms[arm]["novel_seal_192"] = sets["novel_seal_192"]
fam = {}
for arm in arms:
    fam.setdefault(re.fullmatch(r"(.*?)(?:_s\d)?", arm).group(1), []).append(arm)

r19, r22 = json.load(open(f"{CF}/h119/h119_rows.json")), json.load(open(f"{CF}/h122/h122_rows.json"))
ids = {"dev_2242": r19["airline dev"]["ids"], "test_half_a_2180": r22["test, half A"]["ids"],
       "far_dev_708": r19["far wordings (CLINC, six shared intents)"]["ids"], "test_half_b_2098": out.get("half_b", {}).get("ids", []),
       "novel_seal_192": r22["sealed far set"]["ids"]}
ROWS = f"{HERE}/half_b_rows.json"
if not os.path.exists(ROWS):
    byid = {r["id"]: r for k in ("dev", "test", "novel_dev", "novel_seal") for r in data.load(f"{RUN}/{k}.jsonl")}
    said = {r["utterance"].strip().lower() for r in data.load(f"{LAB}/data/airline_wordings.jsonl")}
    json.dump({"conv": {k: [byid[i]["group_id"] for i in v] for k, v in ids.items()},
               "clean": {k: [byid[i]["utterance"].strip().lower() not in said for i in ids[k]]
                         for k in ("dev_2242", "far_dev_708", "novel_seal_192")}}, open(ROWS, "w"))
conv, cleans = json.load(open(ROWS))["conv"], {k: np.array(v) for k, v in json.load(open(ROWS))["clean"].items()}
clean = cleans["far_dev_708"]
hits = lambda arm, k: np.array([c == "1" for c in arms[arm][k]["hits"]], float)


def column(f, k):
    """Per-seed accuracy on set k: 'far_clean' is far_dev_708 without the wording texts, 'test_all' both test halves."""
    if k == "far_clean":
        return [100 * hits(a, "far_dev_708")[clean].mean() for a in fam[f]]
    if k == "test_all":
        return [100 * np.concatenate([hits(a, "test_half_a_2180"), hits(a, "test_half_b_2098")]).mean() for a in fam[f]]
    return [100 * arms[a][k]["acc"] for a in fam[f]]


def diff(f, g, k):
    """Accuracy of family f minus family g on set k with a 95% interval over conversations."""
    parts = ["test_half_a_2180", "test_half_b_2098"] if k == "test_all" else [k]
    d = np.concatenate([np.mean([hits(a, p) for a in fam[f]], 0) - np.mean([hits(a, p) for a in fam[g]], 0) for p in parts])
    m, lo, hi = group_ci(d, sum((conv[p] for p in parts), []))
    return f"{f} - {g} on {k}: {m:+.1f} [{lo:+.1f}, {hi:+.1f}]"


have_b = "half_b" in out
cols = ["dev_2242", "test_half_a_2180"] + (["test_half_b_2098", "test_all"] if have_b else []) + ["far_dev_708", "far_clean"]
print(f"far-wording messages whose text is not one of the 275 wordings: {int(clean.sum())} of {len(clean)}")
print(f"{'arm':22s} n  " + "  ".join(f"{c[:16]:>16s}" for c in cols))
for f in fam:
    cells = []
    for c in cols:
        ok = all(("test_half_b_2098" in arms[a] or c not in ("test_half_b_2098", "test_all")) and
                 ("far_dev_708" in arms[a] or not c.startswith("far")) and ("dev_2242" in arms[a] or c in ("test_half_b_2098",)) for a in fam[f])
        v = column(f, c) if ok and all(c in arms[a] or c in ("far_clean", "test_all") for a in fam[f]) else []
        cells.append(f"{np.mean(v):6.2f} +-{np.std(v, ddof=1):4.2f}    " if len(v) > 1 else (f"{v[0]:6.2f}           " if v else " " * 16))
    print(f"{f:22s} {len(fam[f])}  " + "  ".join(f"{c:>16s}" for c in cells))
pairs = [("distill_b12", "mse_b12"), ("distill_b13", "mse_b13"), ("distill_b12_w4x", "distill_b12"), ("distill_b13_w4x", "distill_b13"),
         ("kl_ret_lora_b12", "distill_b12"), ("kl_ret_lora_b12", "distill_b13"), ("kl_ret_lora_b12_w4x", "distill_b13_w4x"),
         ("bag_of_words", "distill_b13"), ("bag_of_words_w4x", "distill_b13_w4x")]
for k in (["test_half_b_2098", "test_all"] if have_b else []) + ["far_dev_708"]:
    for f, g in pairs:
        if f in fam and g in fam and all(k in arms[a] or k == "test_all" for a in fam[f] + fam[g]):
            print(diff(f, g, k))
if "open_extra" in out:
    print("unrelated answers changed (right to wrong) of 300, and the sealed far set, means over seeds:")
    for f in fam:
        e = [out["open_extra"][a] for a in fam[f] if a in out["open_extra"]]
        if e:
            print(f"  {f:22s} changed {100 * np.mean([x['unseen_300']['changed'] for x in e]):.1f}% "
                  f"({100 * np.mean([x['unseen_300']['r2w'] for x in e]):.1f}%)  sealed far {100 * np.mean([x['novel_seal_192']['acc'] for x in e]):.1f}")
print("wording arm minus the same graft without it, on the rows whose text is not one of the 275 wordings (seed means):")
for k, m in cleans.items():
    acc = lambda f: 100 * np.mean([hits(a, k)[m].mean() for a in fam[f]])
    print(f"  {k} ({int(m.sum())} of {len(m)} rows): " + ", ".join(f"block {b} {acc(f'distill_b{b}_w4x') - acc(f'distill_b{b}'):+.2f}" for b in (12, 13)))
