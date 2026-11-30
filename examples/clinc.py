"""Never-seen wordings for a MultiDoGO task: CLINC150 (Larson et al. 2019; crowd-written, public) mapped by a fixed
rule onto the task's intents that it shares by name. Only exact intent matches are mapped (damaged_card is not
replacecard, report_fraud is not disputecharge). Rows are single-turn, in the task's schema, for the config's [novel] set.
Usage: python examples/clinc.py <task_rows.jsonl> <out.jsonl>
"""
import json
import sys

import datasets

MAP = {"greeting": "openinggreeting", "goodbye": "closinggreeting", "thank_you": "thankyou", "yes": "confirmation",
       "no": "rejection", "book_flight": "bookflight",  # airline
       "report_lost_card": "reportlostcard", "balance": "checkbalance", "transfer": "transfermoney",  # finance
       "routing": "getroutingnumber", "order_checks": "orderchecks"}

if __name__ == "__main__":
    ref = json.loads(open(sys.argv[1]).readline())
    d = datasets.load_dataset("clinc/clinc_oos", "plus")
    names = d["train"].features["intent"].names
    out = []
    for split in ("train", "validation", "test"):
        for i, r in enumerate(d[split]):
            lab = MAP.get(names[r["intent"]])
            if lab in ref["options"]:
                out.append({"id": f"clinc:{split}:{i}", "group_id": f"clinc:{split}:{i}", "task_id": ref["task_id"],
                            "utterance": r["text"], "history": "", "lang": "en", "instruction": ref["instruction"],
                            "options": ref["options"], "descriptions": ref.get("descriptions"), "gold": lab})
    open(sys.argv[2], "w").writelines(json.dumps(r) + "\n" for r in out)
    print(len(out), "rows ->", sys.argv[2])
