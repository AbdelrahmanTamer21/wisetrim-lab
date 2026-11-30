"""Turn a {label: [wording, ...]} JSON file (a company's own varied examples per intent) into rows for [extra].
Options, instruction and task id are copied from one existing row of the task.
Usage: python examples/wordings.py <wordings.json> <task_rows.jsonl> <out.jsonl>
"""
import json
import sys

if __name__ == "__main__":
    W = {k: v for k, v in json.load(open(sys.argv[1])).items() if not k.startswith("_")}
    ref = json.loads(open(sys.argv[2]).readline())
    unknown = set(W) - set(ref["options"])
    assert not unknown, f"labels not in the task: {unknown}"
    out = [{"id": f"extra:{k}:{i}", "group_id": f"extra:{k}:{i}", "task_id": ref["task_id"], "utterance": u, "history": "",
            "lang": "en", "instruction": ref["instruction"], "options": ref["options"], "descriptions": ref.get("descriptions"), "gold": k}
           for k, us in W.items() for i, u in enumerate(us)]
    open(sys.argv[3], "w").writelines(json.dumps(r) + "\n" for r in out)
    print(len(out), "rows ->", sys.argv[3])
