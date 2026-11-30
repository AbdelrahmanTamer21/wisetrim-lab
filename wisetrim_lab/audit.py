"""wisetrim-lab audit <config>: where the model's knowledge is weak, and whether the fact would help if it had it.

    [audit]
    rows = "facts.jsonl"       # harness rows; each also carries "note": the fact it needs, as one sentence.
                               # Optional per row: "area" (default: task_id) and "wording" (which phrasing this is)

Every row is asked twice: closed book (as it stands) and with its note as a line before the utterance. The two
numbers say which edit, if any, an area needs (H117):
  known                   closed book 0.90 or more on every wording: leave it alone.
  known in some wordings  0.90 over all rows and under it on one wording: not known; audit several wordings. One
                          area read as known on four wordings (0.925) is 0.858 over six and 0.520 on the weakest,
                          with 26 of 50 subjects right on every probe (H117).
  knowledge gap           the note adds 15 points or more and reaches 0.85: the model can use the fact and does not
                          have it. A fact graft is worth fitting (`graft`, rows that carry "subject").
  skill missing           under 0.70 even with the note: the fact is not what is missing. A fact graft alone leaves
                          such a decision where it was (0.493, H117b); a skill graft fitted on the model that
                          already carries the facts moved it (0.500 -> 0.929, H117e).
The note in the prompt is a measurement, not the fix: a prompt that carries every fact grows with them (222 lines:
2,471 tokens and 0.794 right, H117b). Reads only the rows file. Writes audit.json to the run dir.
"""
import json
import os

import torch

from . import data, stats, write


def reading(closed, book, worst):
    """The verdict for one area: accuracy closed book, with the note, and closed book on its weakest wording."""
    if worst >= 0.90:
        return "known"
    if closed >= 0.90:
        return "known in some wordings"
    if book < 0.70:
        return "skill missing"
    return "knowledge gap" if book - closed >= 0.15 and book >= 0.85 else "mixed"


def table(rows, closed, book):
    """Per area: {closed, book, gap (points, with a bootstrap over subjects), worst wording, reading, per subject
    [right closed, right with the note, probes]} from one hit per row for each of the two ways of asking."""
    out = {}
    for area in sorted({r.get("area", r["task_id"]) for r in rows}):
        ix = [i for i, r in enumerate(rows) if r.get("area", r["task_id"]) == area]
        c, b = [closed[i] for i in ix], [book[i] for i in ix]
        by, subj = {}, {}
        for i in ix:
            by.setdefault(rows[i].get("wording", 0), []).append(closed[i])
            s = subj.setdefault(rows[i]["group_id"], [0, 0, 0])
            s[0] += closed[i]; s[1] += book[i]; s[2] += 1
        worst = min(by, key=lambda w: sum(by[w]) / len(by[w]))
        gap = stats.boot_mean([y - x for x, y in zip(c, b)], [rows[i]["group_id"] for i in ix])
        o = out[area] = {"rows": len(ix), "closed": sum(c) / len(c), "book": sum(b) / len(b), "gap": [round(100 * g, 1) for g in gap],
                         "worst wording": [worst, sum(by[worst]) / len(by[worst])], "per subject": subj}
        o["reading"] = reading(o["closed"], o["book"], o["worst wording"][1])
    return out


def main(cfg, out):
    ac, fmt = cfg.get("audit", {}), cfg["task"]["state_format"]
    assert ac.get("rows"), '[audit] rows = "<file>.jsonl" is needed: labelled rows that each carry "note", the fact as one sentence'
    rows = data.load(ac["rows"])
    assert all(isinstance(r.get("note"), str) and r["note"].strip() for r in rows), f'{ac["rows"]}: every row needs "note", the fact it depends on as one sentence'
    model = write.model_of(cfg)

    def hits(rs):
        if getattr(model, "_no_mask", None) is not None and len(rs) > 1 and hasattr(model, "many"):
            seqs = [write._ids(model, r, fmt) for r in rs]
            order = sorted(range(len(rs)), key=lambda i: len(seqs[i]))
            out_h = [0] * len(rs)
            i = 0
            with torch.inference_mode():
                while i < len(order):
                    j = i + 1
                    while j < len(order) and (j - i + 1) * len(seqs[order[j]]) <= 4096:
                        j += 1
                    grp = order[i:j]
                    model.rows = [rs[k] for k in grp]
                    res = model.many([seqs[k] for k in grp], [len(rs[k]["options"]) for k in grp])
                    for k, (_, lg) in zip(grp, res):
                        out_h[k] = int(int(lg.argmax()) == rs[k]["options"].index(rs[k]["gold"]))
                    i = j
            return out_h
        with torch.inference_mode():
            return [int(int(write._logits(model, r, fmt).argmax()) == r["options"].index(r["gold"])) for r in rs]
    t = table(rows, hits(rows), hits([{**r, "utterance": f"Note: {r['note']}\n{r['utterance']}"} for r in rows]))
    for area, o in t.items():
        sure = sum(s[0] == s[2] for s in o["per subject"].values())
        print(f"{area:<24} closed book {o['closed']:.3f}, with the note {o['book']:.3f} ({o['gap'][0]:+.1f} points [{o['gap'][1]:+.1f}, {o['gap'][2]:+.1f}]); "
              f"weakest wording {o['worst wording'][0]}: {o['worst wording'][1]:.3f}; {sure} of {len(o['per subject'])} subjects right on every probe -> {o['reading']}", flush=True)
    with open(os.path.join(out, "audit.json"), "w") as fh:
        json.dump(t, fh, indent=1)
    print(f"{2 * len(rows)} prompts; saved {os.path.join(out, 'audit.json')}. The subjects to write are the ones not right on every probe ('per subject').")
