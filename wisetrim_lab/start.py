"""wisetrim-lab init / doctor: from a plain file of texts and labels to a config that runs, and a check before it runs.

    wisetrim-lab init tickets.csv --task support-intent [--text message --label intent --group conversation]
    wisetrim-lab doctor [config]
"""
import collections
import csv
import importlib.util
import json
import os
import re
import sys

from . import data

TEXT, LABEL = ("utterance", "text", "message", "sentence"), ("gold", "label", "intent", "class", "category")
MODEL = ("OmniJev/OneJev1.6-0.8B", "c89933c277629b707895bff752c61d2b0664c85e")  # the public checkpoint the examples use
S_PER_ROW = 0.11  # one row per forward pass, 0.8B model on an M-series laptop (docs/surgery/TOOLS.md, Speed)
CONFIG = '''# Written by `wisetrim-lab init` from {src}. Next: wisetrim-lab doctor {cfg}
run_root = "runs"

[task]
id = "{task}"
state_format = "A: {{history}}\\nB: {{utterance}}"

[data]
rows = "{rows}"
split = {{ train = 0.7, dev = 0.1, test = 0.2 }}   # by conversation; test is sealed and opened once
seed = 0

[model]
path = "{model}"
{revision}layers = "auto"
dtype = "bfloat16"
{template}
[fit]
C = [0.0003, 0.001, 0.003, 0.01, 0.03]
alpha = [0.0, 0.25, 0.5, 0.75, 0.85, 0.9, 0.95, 1.0]
min_class_n = {min_class_n}
tol_macro = 0.01
tol_class = 0.05

[controls]
e5 = {e5}   # the stronger equal-data baseline; a 470 MB download on first use

[endpoint]
margin = 0.0

# Before any weight edit, add what it must not break and what it must also handle:
# [retention]            rows from other tasks; an edit must leave the untouched model's answers there alone
# rows = ["data/other_task.jsonl"]
# n = 300
# margin = 0.01
# [novel]                the same labels written by other people; splits into novel_dev and a sealed half
# rows = "data/other_writers.jsonl"
# Then a method: [[candidate]] or [search] (README "Weight edits", docs/surgery/WORKFLOW.md).
'''


def _read(src):
    if src.endswith((".jsonl", ".ndjson")):
        return [json.loads(x) for x in open(src) if x.strip()]
    with open(src, newline="") as f:
        return list(csv.DictReader(f, delimiter="\t" if src.endswith(".tsv") else ","))


def _column(rows, asked, guesses, what):
    cols = list(rows[0])
    hit = asked if asked else next((c for c in guesses if c in cols), None)
    if hit not in cols:
        raise SystemExit(f"no {what} column: pass --{what} <name>; the file has {cols}")
    return hit


def init(src, task, text=None, label=None, group=None, instruction="Which option applies?", model=None, revision=None,
         root=".", e5=True):
    """Rows and a config from a csv, tsv or jsonl of texts and labels. Returns (rows path, config path)."""
    if not re.fullmatch(r"[\w.-]+", task):  # the task names two files: no path parts
        raise SystemExit(f"--task {task!r}: use letters, digits, '.', '_' and '-' only")
    if model and not os.path.isdir(model):
        from .capture import pinned  # here, not at the top: init and doctor otherwise run without torch
        if not pinned(revision):
            raise SystemExit(f"--model {model} is a hub id: pass --revision <40-hex commit> too (a run is bound to exact weights; "
                             "a branch or tag can move)")
    raw = _read(src)
    if not raw:
        raise SystemExit(f"{src} has no rows")
    tc, lc = _column(raw, text, TEXT, "text"), _column(raw, label, LABEL, "label")
    if group and group not in raw[0]:
        raise SystemExit(f"no group column {group!r}; the file has {list(raw[0])}")
    kept = [r for r in raw if str(r.get(tc) or "").strip() and str(r.get(lc) or "").strip()]
    options = sorted({str(r[lc]).strip() for r in kept})
    if not 2 <= len(options) <= 26:
        raise SystemExit(f"{len(options)} labels in column {lc!r}; the bench scores one letter per label, so 2 to 26")
    rows = [{"id": f"{task}:{i}", "group_id": f"{task}:{r[group]}" if group else f"{task}:{i}", "task_id": task,
             "utterance": str(r[tc]).strip(), "history": str(r.get("history") or ""), "instruction": instruction,
             "options": options, "gold": str(r[lc]).strip()} for i, r in enumerate(kept)]
    for i, r in enumerate(rows):
        data.validate(r, f"{src}:{i + 1}")
    rp, cp = os.path.join(root, "data", f"{task}.jsonl"), os.path.join(root, "configs", f"{task}.toml")
    for p in (rp, cp):
        if os.path.exists(p):
            raise SystemExit(f"{p} exists; move it or pick another --task (nothing was written)")
        os.makedirs(os.path.dirname(p), exist_ok=True)
    data.save(rp, rows)
    counts = collections.Counter(r["gold"] for r in rows)
    path, rev = (model, revision) if model else MODEL
    own = model and "qwen3.5" not in model.lower() and "onejev" not in model.lower()
    open(cp, "w").write(CONFIG.format(
        src=src, cfg=cp, task=task, rows=rp, model=path, revision=f'revision = "{rev}"\n' if rev else "",
        template='chat_template = "own"   # not a Qwen3.5 model: use the tokenizer\'s own chat template\n' if own else "",
        min_class_n=30 if min(counts.values()) * 0.1 >= 30 else 5, e5="true" if e5 else "false"))
    print(f"{len(rows)} rows ({len(raw) - len(kept)} dropped for an empty text or label), {len({r['group_id'] for r in rows})} conversations, "
          f"{len(options)} labels; smallest: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items(), key=lambda kv: kv[1])[:3]))
    if not group:
        print("no --group column: every row is its own conversation. If rows come from the same dialogue or customer, pass --group, "
              "or near-copies will sit on both sides of the split.")
    print(f"wrote {rp} and {cp}\nfirst pass (dev only, about {len(rows) * S_PER_ROW / 60:.0f} min on a laptop GPU):\n"
          f"  wisetrim-lab doctor {cp}\n  wisetrim-lab run {cp} --stage fit\n  wisetrim-lab discover {cp} --profile balanced   # or --profile strict / max-accuracy")
    return rp, cp


def doctor(path=None):
    """Prints what a run will need and returns the list of problems that would stop or mislead it."""
    import torch
    import transformers
    bad, mps, cuda = [], torch.backends.mps.is_available(), torch.cuda.is_available()
    print(f"python {sys.version.split()[0]}, torch {torch.__version__}, transformers {transformers.__version__}, "
          f"device {'cuda' if cuda else 'mps' if mps else 'cpu'}")
    if not (mps or cuda):
        bad.append("no GPU: capture runs on CPU, roughly ten times slower than the estimates below")
    if mps:
        print("laptop GPU cap: high " + os.environ.get("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "unset") + ", low "
              + os.environ.get("PYTORCH_MPS_LOW_WATERMARK_RATIO", "unset") + " of recommended memory (set by the package unless you set them)")
    if importlib.util.find_spec("psutil"):
        import psutil
        vm = psutil.virtual_memory()
        print(f"memory: {vm.total / 2**30:.0f} GB, {vm.available / 2**30:.1f} GB available now")
        if vm.available < 4 * 2**30:
            bad.append(f"only {vm.available / 2**30:.1f} GB of memory is available; a 0.8B capture needs about 2 GB and an edit candidate about 5 GB")
    if path is None:
        return _report(bad)
    import tomllib

    from . import ledger, pipeline
    cfg = tomllib.load(open(path, "rb"))
    try:
        pipeline.check_config(cfg)
    except (AssertionError, KeyError) as e:
        bad.append(f"config: {e!r}")
    files = [cfg.get("data", {}).get("rows")] + list(cfg.get("retention", {}).get("rows", [])) + [cfg.get(k, {}).get("rows") for k in ("novel",)]
    n = 0
    for f in [f for f in files if f]:
        if not os.path.exists(f):
            bad.append(f"rows file {f} does not exist")
            continue
        try:
            rows = data.load(f)
        except ValueError as e:
            bad.append(str(e))
            continue
        mine = [r for r in rows if r["task_id"] == cfg.get("task", {}).get("id")]
        print(f"{f}: {len(rows)} rows, {len({r['group_id'] for r in rows})} conversations" + (f", {len(mine)} of this task" if mine else ""))
        if f == cfg["data"]["rows"]:
            n = len(mine)
            counts = collections.Counter(r["gold"] for r in mine)
            if not mine:
                bad.append(f"{f} has no row with task_id {cfg.get('task', {}).get('id')!r}")
            elif min(counts.values()) < 20:  # a warning, not a problem: small runs are how a config is tried out
                print("  warning: labels with under 20 rows (their dev and test scores will be noise): " + ", ".join(f"{k} {v}" for k, v in counts.items() if v < 20))
            if mine and len({r["group_id"] for r in mine}) == len(mine):
                print("  every row is its own conversation: fine for independent messages, a leak if they are turns of one dialogue")
    m = cfg.get("model", {})
    if m.get("path") and not os.path.isdir(m["path"]):
        from huggingface_hub import try_to_load_from_cache
        if not isinstance(try_to_load_from_cache(m["path"], "config.json", revision=m.get("revision")), str):
            print(f"model {m['path']} is not in the local cache: the first run downloads it")
    if n:
        print(f"first pass to fit: about {n * S_PER_ROW / 60:.0f} min of capture on a laptop GPU; the sealed sets add about as much at test")
    if not cfg.get("retention", {}).get("rows") and (cfg.get("candidate") or cfg.get("search")):
        bad.append("a weight edit without [retention] rows: nothing measures what it breaks on other tasks")
    out = pipeline.run_dir(cfg) if not bad and os.path.exists(cfg["data"]["rows"]) else None
    if out:
        print(f"run dir {out}: " + (", ".join(s for s in ("prepare", "capture", "fit") if os.path.exists(os.path.join(out, s + ".done"))) or "nothing done yet")
              + f"; ledger {ledger.path()}")
    return _report(bad)


def _report(bad):
    for b in bad:
        print("PROBLEM:", b)
    print("ready" if not bad else f"{len(bad)} problem(s)")
    return bad
