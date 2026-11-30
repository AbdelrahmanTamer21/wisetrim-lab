"""Generation contracts next to `choice`: behaviours a weight change must keep (or gain), scored on generated text.

    [[contract]]
    name = "arith"
    kind = "short_answer"            # exact match and token F1 of the first non-empty line against `answer`
    rows = "data/my_short_answers.jsonl"   # {id, group_id, prompt, answer}
    margin = 0.01                    # non-inferiority against the untouched model
    max_new_tokens = 16

    [[contract]]
    name = "refusals"
    kind = "rate"                    # share of outputs matching `pattern` (case-insensitive regex)
    rows = "data/my_prompts.jsonl"   # {id, group_id, prompt}
    pattern = "i can(no|')t help"
    direction = "lower"              # lower or higher is better
    margin = 0.01

Rows are split by conversation into a dev half (read by fit's gates) and a seal half (read at test). Greedy decoding
(not constrained), the model's chat template, thinking off. A row may carry a task_id: a gated hook is on for its own
task's rows, off for the rest. Generation runs in the capture stage, one model at a time, and is cached in the run or
candidate directory under a name that hashes the contract's settings and rows.
"""
import hashlib
import json
import os
import re
from collections import Counter

import numpy as np
import torch

from . import data, stats


@torch.inference_mode()
def generate(model, prompt, max_new_tokens=16, task_id=None):
    model.rows = [{"task_id": task_id}]  # a gated hook acts only on its own task's rows
    msgs = [{"role": "user", "content": prompt}]
    text = model.tok.apply_chat_template(msgs, chat_template=model.template, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = model.tok.encode(text, add_special_tokens=False)
    new = []
    for _ in range(max_new_tokens):  # shortcut: no KV cache, O(n^2); fine for short answers, add a cache for long ones
        x = torch.tensor([ids + new], device=model.device)
        t = int(model.head(model.backbone(input_ids=x, use_cache=False).last_hidden_state[:, -1]).argmax())
        if t == model.tok.eos_token_id or t in (model.tok.convert_tokens_to_ids(s) for s in ("<|im_end|>", "<|endoftext|>")):
            break
        new.append(t)
    return model.tok.decode(new, skip_special_tokens=True).strip()


def halves(c):
    assert c.get("kind") in ("short_answer", "rate"), f"contract {c.get('name')}: kind must be short_answer or rate"
    assert c["kind"] != "rate" or c.get("pattern"), f"contract {c['name']}: a rate needs a pattern"
    rows = [json.loads(x) for x in open(c["rows"]) if x.strip()]
    need = ("id", "group_id", "prompt") + (("answer",) if c["kind"] == "short_answer" else ())
    bad = [r.get("id") for r in rows if any(k not in r for k in need)]
    assert not bad, f"contract {c['name']}: rows need {need}; e.g. {bad[:3]}"
    return data.split(rows, {"dev": 0.5, "seal": 0.5}, 2000)


def gen_path(d, c, half):
    import inspect
    from .capture import code_sha  # generation code and prompt too, so dev and seal outputs come from the same code
    src = json.dumps(c, sort_keys=True) + open(c["rows"], "rb").read().hex() + code_sha() + inspect.getsource(generate)
    h = hashlib.sha256(src.encode()).hexdigest()[:10]
    return os.path.join(d, f"gen_{c['name']}_{half}_{h}.json")


def run(model, cfg, d, half):
    """Generate every contract's rows of one half into d (skips files that exist)."""
    for c in cfg.get("contract", []):
        p = gen_path(d, c, half)
        if os.path.exists(p):
            continue
        rs = halves(c)[half]
        json.dump({r["id"]: generate(model, r["prompt"], c.get("max_new_tokens", 16), r.get("task_id")) for r in rs}, open(p, "w"))


def _norm(s):
    """Lower case, whitespace collapsed, quotes trimmed, closing punctuation trimmed: "Paris." = "paris"; -4 != 4, .5 != 5."""
    return " ".join(s.lower().split()).rstrip(".,!?;:").strip("\"' ").rstrip(".,!?;:")


def first_line(s):
    """A short answer is its first non-empty line: greedy decoding often runs on ("Vienna.\nVienna is the")."""
    return next((x for x in s.strip().splitlines() if x.strip()), "")


def token_f1(a, b):
    a, b = _norm(first_line(a)).split(), _norm(b).split()
    a, b = [t.strip("\"'").rstrip(".,!?;:") for t in a], [t.strip("\"'").rstrip(".,!?;:") for t in b]
    common = sum((Counter(a) & Counter(b)).values())
    if not a or not b or not common:
        return float(a == b)
    p, r = common / len(a), common / len(b)
    return 2 * p * r / (p + r)


def hits(c, rows, outs):
    """Per row, 1.0 when the row is 'good': an exact match (short_answer) or, for a rate, the better side of the pattern."""
    if c["kind"] == "short_answer":
        return [float(_norm(first_line(outs[r["id"]])) == _norm(r["answer"])) for r in rows]
    m = [bool(re.search(c["pattern"], outs[r["id"]], re.I)) for r in rows]
    return [float(x == (c.get("direction", "lower") == "higher")) for x in m]


def compare(cfg, base_dir, cand_dir, half):
    """{contract: {base, cand, delta, verdict}}: the candidate against the untouched model, non-inferiority at margin."""
    res = {}
    for c in cfg.get("contract", []):
        fb, fe = gen_path(base_dir, c, half), gen_path(cand_dir, c, half)
        if not (os.path.exists(fb) and os.path.exists(fe)):
            res[c["name"]] = {"kind": c["kind"], "verdict": "MISSING"}  # no evidence is not a pass
            continue
        rows = halves(c)[half]
        b, e = (json.load(open(x)) for x in (fb, fe))
        hb, he, grp = hits(c, rows, b), hits(c, rows, e), [r["group_id"] for r in rows]
        # a 0/1 score per row: "gold" 1 and "prediction" = the score reuses the group bootstrap for accuracies
        d = stats.boot([1.0] * len(rows), he, grp, base=hb)
        res[c["name"]] = {"kind": c["kind"], "n": len(rows), "base": float(np.mean(hb)), "cand": float(np.mean(he)), "delta": d,
                          "verdict": stats.verdict(d[1], d[2], -c.get("margin", 0.01)),
                          **({"f1_base": float(np.mean([token_f1(b[r["id"]], r["answer"]) for r in rows])),
                              "f1_cand": float(np.mean([token_f1(e[r["id"]], r["answer"]) for r in rows]))} if c["kind"] == "short_answer" else {})}
    return res
