"""Convert public MultiDoGO intent data (one parquet per domain and split, columns conversationId, turnNumber,
sentenceNumber, utteranceId, utterance, intent) into WiseTrim Lab rows.

MultiDoGO: Peskov et al. 2019, "Multi-Domain Goal-Oriented Dialogues", github.com/awslabs/multi-domain-goal-oriented-
dialogues-dataset. History is the previous six customer turns, as in the research ("Turn n: text ...").
Usage: python examples/multidogo.py <parquet_dir> <domain> <out.jsonl> [<domain2> <out2.jsonl> ...]
"""
import json
import sys

import pandas as pd

INS = "What intent does the current (last) utterance express? Use earlier dialogue when available."


def rows(root, dom):
    keys = sorted(k for k in set(pd.read_parquet(f"{root}/{dom}_train.parquet")["intent"].dropna()) if "<div>" not in k)
    out = []
    for split in ("train", "dev", "test"):  # the harness re-splits by conversation; the source split is kept only in the id
        d = pd.read_parquet(f"{root}/{dom}_{split}.parquet").sort_values(["conversationId", "turnNumber", "sentenceNumber"])
        for cid, g in d.groupby("conversationId", sort=False):
            hist = []
            for _, x in g.iterrows():
                if x["intent"] in keys and isinstance(x["utterance"], str) and x["utterance"].strip():  # 21 airline rows have no text
                    out.append({"id": f"mdg:{dom}:{split}:{x['utteranceId']}", "group_id": f"{dom}:{cid}", "task_id": f"multidogo-{dom}",
                                "utterance": x["utterance"], "history": " ".join("Turn %d: %s" % t for t in hist[-6:]), "lang": "en",
                                "instruction": INS, "options": keys, "descriptions": {k: k for k in keys}, "gold": x["intent"]})
                hist.append((x["turnNumber"], x["utterance"]))
    return out


if __name__ == "__main__":
    root, pairs = sys.argv[1], sys.argv[2:]
    for dom, path in zip(pairs[::2], pairs[1::2]):
        rs = rows(root, dom)
        open(path, "w").writelines(json.dumps(r) + "\n" for r in rs)
        print(dom, len(rs), "rows", len({r["group_id"] for r in rs}), "conversations ->", path)
