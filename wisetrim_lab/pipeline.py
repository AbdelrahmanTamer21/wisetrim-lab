"""The run: prepare -> sets -> capture -> fit -> (prereg) -> test.

- prepare: split the task's rows by conversation; option-order and history variants.
- sets:    [novel] never-seen wordings (dev / seal), [extra] wordings, [retention] other tasks (dev / seal halves),
           wording novelty. Regenerated, with their captures dropped, whenever their settings or sources change.
- capture: the base model on every set; each [[candidate]] on the dev side only (dev, its variants, novel_dev,
           retention dev halves). Sealed sets are captured for a candidate only at test, and only if it is served,
           a control, or named by an endpoint.
- fit:     probe, alpha/T, controls, defer head; every method scored on dev; leak gates (calibration, flips,
           retention, edit size) decide which methods may be served; the served method is picked among them.
- test:    needs a pre-registration that binds this config, code and fit (`wisetrim-lab prereg`); opens the sealed
           sets through the ledger; scores only what the endpoints need; every endpoint must pass.

Run directory: runs/<task>-<hash of task, data, augment, model + the data file>. Candidate directories add the hash
of the candidate's spec and its edit or hook source file.
"""
import gc
import hashlib
import inspect
import json
import os
import resource
import sys
import time
from collections import Counter

import numpy as np
import torch

from . import capture as cap_mod
from . import code_layer, contracts, controls, data, ledger, report, stats, understand
from .capture import pinned

DEPENDS = {"prepare": ("task", "data", "augment"), "capture": ("task", "data", "augment", "model"),
           "fit": ("task", "data", "augment", "model", "fit", "controls", "novel", "extra", "candidate", "retention", "keep", "budget",
                   "contract")}
REFS = ("model", "layer", "control")  # always scored next to the served method
SEALED = ("test", "test_rev", "test_shuf", "test_nohist", "test_swap", "novel_seal")


# ---------- small helpers ----------

def peak_gb():
    """Peak RSS plus the peak Metal allocation seen by capture (Metal buffers are not in ru_maxrss)."""
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return (r / (1 << 30) if sys.platform == "darwin" else r / (1 << 20)) + cap_mod.mps_peak() / (1 << 30)


def _hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:12]


def stage_hash(cfg, stage, out=None):
    """Settings a stage depends on. Fit also depends on the code, the derived sets and each candidate's identity."""
    h = {k: cfg.get(k) for k in DEPENDS[stage]}
    if stage == "fit" and out:
        mk = os.path.join(out, "sets.key")
        h.update(code=code_sha(cfg, fit_only=True), sets=open(mk).read() if os.path.exists(mk) else None, cands=[d for _, d in candidates(cfg, out)],
                 # fit estimates each endpoint's power from its comparison; the margin is applied at prereg
                 endpoints=[{k: e[k] for k in ("method", "vs", "rows")} for e in endpoints(cfg)])
    return _hash(h)


def path_sig(v):
    """Identity of files or directories named anywhere in a candidate's args (a direction tensor, a local donor in a
    list of donors), else None. shortcut: a directory is identified by its files' names, sizes and mtimes, not contents."""
    if isinstance(v, dict):
        s = {k: path_sig(x) for k, x in v.items()}
        return {k: x for k, x in s.items() if x is not None} or None
    if isinstance(v, (list, tuple)):
        s = [path_sig(x) for x in v]
        return s if any(x is not None for x in s) else None
    if not isinstance(v, str) or not os.path.exists(v):
        return None
    if os.path.isfile(v):
        return ledger.sha(v)
    return sorted((f, os.path.getsize(os.path.join(v, f)), int(os.path.getmtime(os.path.join(v, f)))) for f in os.listdir(v))


def run_dir(cfg):
    local = path_sig(cfg["model"]["path"]) if os.path.isdir(cfg["model"]["path"]) else None  # local weights: their files count
    key = {k: cfg.get(k) for k in DEPENDS["capture"]}
    key["model"] = {k: v for k, v in (key["model"] or {}).items() if k != "batch_size"}  # batch_ok keeps answers equal
    h = hashlib.sha256((json.dumps(key, sort_keys=True) + ledger.sha(cfg["data"]["rows"])
                        + (json.dumps(local) if local else "")).encode())
    return os.path.join(cfg.get("run_root", "runs"), f"{cfg['task']['id']}-{h.hexdigest()[:12]}")


def source_file(spec):
    """'path/file.py:fn' or 'package.module:fn' -> the source file it loads."""
    mod = spec.rsplit(":", 1)[0]
    if mod.endswith(".py"):
        return mod
    import importlib
    return inspect.getsourcefile(importlib.import_module(mod))


def _load(d, k):
    return data.load(os.path.join(d, k + ".jsonl")) if os.path.exists(os.path.join(d, k + ".jsonl")) else None, cap_mod.load(os.path.join(d, f"cap_{k}.pt"))


def has(d, k):
    """A capture of set k exists and was made by the current capture code (a stale one counts as missing unless
    WISETRIM_TRUST_CAPTURES=1)."""
    p = os.path.join(d, f"cap_{k}.pt")
    if not os.path.exists(p):
        return False
    if os.environ.get("WISETRIM_TRUST_CAPTURES") == "1":
        return True
    return cap_mod.load(p, mmap=True).get("code") == cap_mod.code_sha()


def _allow_unpinned(obj=None):
    return os.environ.get("WISETRIM_ALLOW_UNPINNED") == "1" or bool((obj or {}).get("allow_unpinned"))


def check_config(cfg):
    assert "ledger" not in cfg, "one ledger per working tree: remove `ledger =` from the config (WISETRIM_LEDGER is for tests only)"
    m = cfg.get("model", {})
    assert pinned(m.get("revision")) or os.path.isdir(m.get("path", "")) or _allow_unpinned(m), \
        "pin the model's revision to a 40-hex commit for a hub checkpoint (or set allow_unpinned = true / WISETRIM_ALLOW_UNPINNED=1)"
    assert endpoints(cfg), "declare at least one endpoint"
    e5r = cfg.get("controls", {}).get("e5_revision")
    assert e5r is None or pinned(e5r) or _allow_unpinned(cfg.get("controls")), "controls.e5_revision must be a 40-hex commit"
    for e in endpoints(cfg):
        assert e["rows"] in ("test", "test_far", "novel_seal", "novel_seal_far"), f"endpoint rows {e['rows']!r}"
        assert not e["rows"].startswith("novel") or cfg.get("novel", {}).get("rows"), "a novel_seal endpoint needs a [novel] set"
        assert e["vs"] in REFS + ("probe-only", "defer") or e["vs"].startswith("cand:"), f"endpoint vs {e['vs']!r}"
        assert 0 <= e["power_min"] <= 1, "endpoint power_min must be in [0, 1]"
    rt = cfg.get("retention", {})
    assert 0 < rt.get("dev_fraction", 0.5) < 1, "retention dev_fraction must be in (0, 1)"


def endpoints(cfg):
    """[[endpoint]] entries; a plain [endpoint] table (or none) means one: served minus control on test."""
    e = cfg.get("endpoint", {})
    if isinstance(e, dict):
        return [{"method": "served", "vs": "control", "rows": "test", "margin": e.get("margin", 0.0), "power_min": e.get("power_min", 0.5)}]
    return [{"method": x.get("method", "served"), "vs": x.get("vs", "control"), "rows": x.get("rows", "test"), "margin": x.get("margin", 0.0),
             "power_min": x.get("power_min", 0.5)} for x in e]


# ---------- candidates ----------

def candidates(cfg, out):
    """[(spec, directory)]. A candidate is an edited checkpoint, an edit function applied to the base model, or a
    gated forward hook on the base model. role = "control" makes it a bar to beat instead of a method to serve."""
    cs = cfg.get("candidate", [])
    names = set()
    res = []
    for c in cs:
        kinds = [k for k in ("checkpoint", "edit", "hook") if k in c]
        assert len(kinds) == 1, f"candidate {c.get('name')}: give exactly one of checkpoint, edit or hook"
        assert c["name"] not in ("model", "layer", "probe-only", "control", "defer", "served"), f"candidate name {c['name']!r} is reserved"
        assert c["name"] not in names, "candidate names must be unique"
        names.add(c["name"])
        if "checkpoint" in c:
            ck = c["checkpoint"]
            assert pinned(ck.get("revision")) or os.path.isdir(ck["path"]) or _allow_unpinned(ck), \
                f"candidate {c['name']}: pin a 40-hex commit for a hub checkpoint (or set allow_unpinned = true / WISETRIM_ALLOW_UNPINNED=1)"
        key = {"spec": c, "args": path_sig(c.get("args") or {})}
        if kinds[0] in ("edit", "hook"):
            key["source"] = ledger.sha(source_file(c[kinds[0]]))  # editing the function invalidates its captures
        if "checkpoint" in c and os.path.isdir(c["checkpoint"]["path"]):
            p = c["checkpoint"]["path"]
            key["files"] = sorted((f, os.path.getsize(os.path.join(p, f)), int(os.path.getmtime(os.path.join(p, f)))) for f in os.listdir(p))
        res.append((c, os.path.join(out, f"cand-{c['name']}-{_hash(key)}")))
    return res


def cand_by_name(cfg, out, name):
    return next((c, d) for c, d in candidates(cfg, out) if c["name"] == name)


def sealed(k):
    """Sets read only at test; they are captured there, before the look is recorded (a capture reads no score)."""
    return k in SEALED or (k.startswith("retention_") and k.endswith("_seal"))


def fit_side(k):
    return k in ("dev", "dev_rev", "dev_shuf", "novel_dev") or (k.startswith("retention_") and k.endswith("_dev"))


# ---------- prepare / sets ----------

def task_rows(cfg, path, empty_ok=False):
    """This task's rows from a source file, through the input cleaner when `[task] clean = true`."""
    rows = [r for r in data.load(path, empty_ok) if r["task_id"] == cfg["task"]["id"]]
    return data.clean_rows(rows) if cfg["task"].get("clean") else rows


def prepare(cfg, out):
    rows = task_rows(cfg, cfg["data"]["rows"])
    seed = cfg["data"].get("seed", 0)
    sp = {k: data.reorder(v, "shuf", seed=seed) for k, v in data.split(rows, cfg["data"]["split"], seed).items()}
    files = dict(sp)
    files["test_rev"], files["test_shuf"] = data.reorder(sp["test"], "rev"), data.reorder(sp["test"], "shuf", seed=7)
    files["test_nohist"], files["test_swap"] = understand.variants(sp["test"])
    if cfg.get("augment", {}).get("history_free"):
        files["train_nohist"] = data.history_free(sp["train"])
    for k, v in files.items():
        data.save(os.path.join(out, k + ".jsonl"), v)
    man = data.manifest(files)
    json.dump(man, open(os.path.join(out, "manifest.json"), "w"), indent=1)
    for k, v in man.items():
        print(f"{k:12s} rows {v['rows']:6d} groups {v['groups']:5d}")


def _drop(out, names):
    """Remove derived files and their captures in the run and every candidate directory."""
    dirs = [out] + [os.path.join(out, d) for d in os.listdir(out) if d.startswith("cand-")]
    for d in dirs:
        for f in os.listdir(d):
            base = f[4:-3] if f.startswith("cap_") and f.endswith(".pt") else f[:-6] if f.endswith(".jsonl") and d == out else None
            if base and any(base == n or base.startswith(n) for n in names):
                os.remove(os.path.join(d, f))


def _expose(cfg, out, i, dev):
    """The retention dev half is read by fit: record that exposure once, so the source task's later sealed sets see it."""
    src = ledger.group_keys(dev)
    if not any(e.get("status") == "exposure" and e.get("run") == out and e.get("set") == f"retention_{i}_dev"
               and e.get("src_groups") == src for e in ledger.records("test_look")):
        ledger.rec(kind="test_look", set=f"retention_{i}_dev", groups=[], src_groups=src, keep_scope=cfg["task"]["id"],
                   n=len(dev), status="exposure", run=out)


def sets(cfg, out):
    """[novel], [extra], [retention] and dev variants; regenerated when their settings or sources change."""
    nv, ex, rt = cfg.get("novel", {}), cfg.get("extra", {}), cfg.get("retention", {})
    srcs = ([nv["rows"]] if nv.get("rows") else []) + ex.get("rows", []) + rt.get("rows", []) + [c["rows"] for c in cfg.get("contract", [])]
    key = _hash({"novel": nv, "extra": ex, "retention": rt, "split": cfg["data"].get("split"), "seed": cfg["data"].get("seed", 0),
                 "files": {p: ledger.sha(p) for p in srcs}, "v": 2})
    mark = os.path.join(out, "sets.key")
    if not os.path.exists(mark):  # runs made before sets.key: drop the old single-half retention files
        _drop(out, ["retention_"])
    elif open(mark).read() != key:
        print("sets: settings or sources changed; regenerating novel, extra and retention sets and dropping their captures")
        _drop(out, ["novel_", "train_extra", "retention_"])
    train = data.load(os.path.join(out, "train.jsonl"))
    labels = set(train[0]["options"])
    dev = data.load(os.path.join(out, "dev.jsonl"))
    for k, v in (("dev_rev", data.reorder(dev, "rev")), ("dev_shuf", data.reorder(dev, "shuf", seed=7))):
        if not os.path.exists(os.path.join(out, k + ".jsonl")):
            data.save(os.path.join(out, k + ".jsonl"), v)
    if nv.get("rows") and not os.path.exists(os.path.join(out, "novel_seal.jsonl")):
        ext = task_rows(cfg, nv["rows"])
        bad = [r["id"] for r in ext if set(r["options"]) != labels]
        assert not bad, f"{len(bad)} novel rows have a label set other than the task's, e.g. {bad[:2]}"
        f = nv.get("dev_fraction", 0.8)
        for k, v in data.split(ext, {"novel_dev": f, "novel_seal": 1 - f}, nv.get("seed", 0)).items():
            data.save(os.path.join(out, k + ".jsonl"), data.reorder(v, "shuf", seed=cfg["data"].get("seed", 0)))
            print(f"{k:12s} rows {len(v):6d} (never-seen wordings)")
    if ex.get("rows") and not os.path.exists(os.path.join(out, "train_extra.jsonl")):
        rows = [r for p in ex["rows"] for r in task_rows(cfg, p)]
        bad = [r["id"] for r in rows if set(r["options"]) != labels]
        assert not bad, f"{len(bad)} extra rows have a label set other than the task's, e.g. {bad[:2]}"
        copies = [{**r, "id": f"{r['id']}<COPY{c}>"} for c in range(ex.get("copies", 4)) for r in data.reorder(rows, "shuf", seed=100 + c)]
        data.save(os.path.join(out, "train_extra.jsonl"), copies)
        print(f"train_extra  rows {len(copies):6d} ({len(rows)} wordings x {ex.get('copies', 4)} option orders)")
    if ex.get("rows"):  # on every run, not only when the file is made: training on a sealed conversation is a leak
        refuse_sealed(out, data.load(os.path.join(out, "train_extra.jsonl")))
    for i, p in enumerate(rt.get("rows", [])):
        if os.path.exists(os.path.join(out, f"retention_{i}_dev.jsonl")):
            have = [r for h in ("dev", "seal") for r in data.load(os.path.join(out, f"retention_{i}_{h}.jsonl"))]
            seen = ledger.looks(have, fields=("groups",))  # checked on every run: another task may have opened them since
            assert not seen, f"retention {p}: {len(seen)} sealed look(s) share conversations with these rows; set [retention] split / seed to that task's"
            _expose(cfg, out, i, data.load(os.path.join(out, f"retention_{i}_dev.jsonl")))  # halves made before exposure records
            continue
        rows = [r for r in data.load(p) if r["task_id"] != cfg["task"]["id"]]
        # only the other task's own train split (its sealed rows stay sealed), whole conversations, seeded. The other
        # task's split is [retention] split / seed when given, else this config's
        own = data.split(rows, rt.get("split", cfg["data"]["split"]), rt.get("seed", cfg["data"].get("seed", 0)))["train"]
        size = Counter(r["group_id"] for r in own)
        take, n = set(), 0
        for g in sorted(size, key=lambda g: data._h(f"retention:{os.path.basename(p)}:{g}")):  # by file, not list position
            if n >= rt.get("n", 1000):
                break
            take.add(g); n += size[g]
        picked = [r for r in own if r["group_id"] in take]
        f = rt.get("dev_fraction", 0.5)
        halves = data.split(picked, {"dev": f, "seal": 1 - f}, f"retention:{os.path.basename(p)}")
        assert all(halves.values()), f"retention {p}: too few conversations for both a dev and a seal half"
        seen = ledger.looks(picked, fields=("groups",))  # another task's sealed rows: its split differs from [retention] split
        assert not seen, f"retention {p}: {len(seen)} sealed look(s) share conversations with these rows; set [retention] split / seed to that task's"
        _expose(cfg, out, i, halves["dev"])
        for k, v in halves.items():
            data.save(os.path.join(out, f"retention_{i}_{k}.jsonl"), v)
        print(f"retention_{i:<2d} {len(picked)} rows from {p} (train split only), {f:.0%} dev / {1 - f:.0%} seal")
    open(mark, "w").write(key)
    names = [k for k in ("dev", "test", "novel_dev", "novel_seal") if os.path.exists(os.path.join(out, k + ".jsonl"))]
    seen = train + (data.load(os.path.join(out, "train_extra.jsonl")) if ex.get("rows") else [])  # far = far from all training text
    nov = understand.novelty(seen, [r for k in names for r in data.load(os.path.join(out, k + ".jsonl"))])
    json.dump(nov, open(os.path.join(out, "novelty.json"), "w"))
    for k in names:
        c = np.array([nov[r["id"]]["cos"] for r in data.load(os.path.join(out, k + ".jsonl"))])
        print(f"novelty {k:10s} n={len(c):5d} far(<{understand.FAR}) {int((c < understand.FAR).sum()):5d} exact {int((c >= 0.999).sum()):5d}")


# ---------- capture ----------

def load_model(cfg, c=None):
    m = cfg["model"]
    kw = dict(layers=m.get("layers", "auto"), device=m.get("device"), dtype=m.get("dtype", "bfloat16"),
              chat_template=m.get("chat_template", "qwen3_5"), batch_size=m.get("batch_size", "auto"))
    if c is None:
        return cap_mod.Model(m["path"], m.get("revision"), **kw)
    if "checkpoint" in c:
        return cap_mod.Model(c["checkpoint"]["path"], c["checkpoint"].get("revision"), **kw)
    if "edit" in c:
        return cap_mod.Model(m["path"], m.get("revision"), edit=c["edit"], edit_args=c.get("args"), **kw)
    return cap_mod.Model(m["path"], m.get("revision"), hook=c["hook"], hook_args=c.get("args"), hook_task=cfg["task"]["id"], **kw)


def capture_into(cfg, out, c, d, names, half="dev"):
    """Capture the listed sets, and generate the [[contract]] rows of one half, with one model (the base when c is
    None), then free it."""
    todo = [k for k in names if not has(d, k)]
    gen = [x for x in cfg.get("contract", []) if not os.path.exists(contracts.gen_path(d, x, half))]
    if not todo and not gen:
        return
    model = load_model(cfg, c)
    if c is not None and getattr(model, "edit", None):
        json.dump(model.edit, open(os.path.join(d, "edit.json"), "w"), indent=1)
        print(f"edit {c['name']}: { {k: v for k, v in model.edit.items() if k != 'changed'} }")
    for k in todo:
        p, t0 = os.path.join(d, f"cap_{k}.pt"), time.time()
        rows = data.load(os.path.join(out, k.removesuffix(OPEN) + ".jsonl"))
        if k.endswith(OPEN):  # the gate forced open: other tasks' rows presented as this task's, as a router false fire would
            rows = [{**r, "task_id": cfg["task"]["id"]} for r in rows]
        cap_mod.capture(model, rows, cfg["task"]["state_format"], p + ".part")
        os.replace(p + ".part", p)
        print(f"captured {os.path.basename(d)}/{k} in {time.time() - t0:.0f}s, peak {peak_gb():.2f} GB", flush=True)
    if gen:
        contracts.run(model, cfg, d, half)
        print(f"generated {len(gen)} contract set(s), {half} half, in {os.path.basename(d)}", flush=True)
    del model
    gc.collect()  # one model in memory at a time
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


OPEN = "_open"


def opened(c, names):
    """A gated hook is also captured on the retention sets with its gate forced open."""
    return names + [k + OPEN for k in names if "hook" in c and k.startswith("retention_")]


def capture(cfg, out):
    names = sorted(f[:-6] for f in os.listdir(out) if f.endswith(".jsonl") and not sealed(f[:-6]))  # what fit reads
    capture_into(cfg, out, None, out, names)
    for c, d in candidates(cfg, out):
        os.makedirs(d, exist_ok=True)
        capture_into(cfg, out, c, d, opened(c, [k for k in names if fit_side(k)]))


# ---------- scoring ----------

def e5_id(cfg, ctrls):
    """The e5 weights used: the hub commit, or a local directory's file signature."""
    if "e5" not in ctrls:
        return None
    p = cfg.get("controls", {}).get("e5_path", "intfloat/multilingual-e5-small")
    return ledger.sha_text(json.dumps(path_sig(p))) if os.path.isdir(p) else ctrls["e5"]["encoder"].commit


def _ctrl(cfg, out, name):
    c = torch.load(os.path.join(out, f"control_{name}.pt"), weights_only=False)  # our own file from fit()
    if name == "e5":
        F = json.load(open(os.path.join(out, "fit.json")))
        p = cfg.get("controls", {}).get("e5_path", "intfloat/multilingual-e5-small")
        c["encoder"] = controls.E5(p, revision=None if os.path.isdir(p) else F.get("e5_commit"))
        assert e5_id(cfg, {"e5": c}) == F.get("e5_commit"), "the e5 control loaded other weights than at fit"
    return c


def cand_scores(d, name, ids):
    cc = cap_mod.load(os.path.join(d, f"cap_{name}.pt"))
    assert cc["ids"] == list(ids), f"{d}: capture of {name} does not match the set"
    return [(o, code_layer.logsoftmax(lg)) for o, lg in zip(cc["options"], cc["logits"])]


def fuse_name(b):
    """A fusion setting is one number b (layer and control, weights 1 - b and b) or three weights [probe, control,
    model] (a stack: the model's own reading stays in the mix, which is what carries wording nobody trained on, H54)."""
    return f"fuse b={b}" if isinstance(b, (int, float)) else "stack " + "/".join(f"{x:g}" for x in b)


def scores(cfg, out, name, A, ctrl, betas, nov, want=None, defer_mask=None, loaded=None):
    """{method: [(options, logp over options)]} on one set (or on `loaded` = (rows, capture)). `want` limits the methods."""
    rows, cap = loaded or _load(out, name)
    w = (lambda m: True) if want is None else (lambda m: m in want)
    P = code_layer.as_probe(A)
    lay = code_layer.predict_all(cap, P, A["alpha"], A["T"])
    S = {"layer": lay}
    if w("model") or w("defer"):
        S["model"] = [(o, code_layer.logsoftmax(lg)) for o, lg in zip(cap["options"], cap["logits"])]
    if w("probe-only"):
        S["probe-only"] = code_layer.predict_all(cap, P, 1.0)
    order = {r["id"]: r for r in rows}
    rs = [order[i] for i in cap["ids"]]
    if ctrl is not None and (w("control") or any(w(fuse_name(b)) for b in betas)):
        cl = controls.logp_rows(ctrl, rs) if not isinstance(ctrl, str) else [s for _, s in cand_scores(ctrl, name, cap["ids"])]
        S["control"] = [(r["options"], np.asarray(v)) for r, v in zip(rs, cl)]
        for b in betas:
            if not w(fuse_name(b)):
                continue
            if isinstance(b, (int, float)):
                S[fuse_name(b)] = [(o, code_layer.logsoftmax((1 - b) * s + b * np.asarray(c))) for (o, s), c in zip(lay, cl)]
            else:
                pr, Ts = code_layer.predict_all(cap, P, 1.0, A["T"]), A.get("fuse_T", {}).get(fuse_name(b), 1.0)
                S[fuse_name(b)] = [(o, code_layer.logsoftmax((b[0] * p + b[1] * np.asarray(c) + b[2] * code_layer.logsoftmax(lg)) / Ts))
                                   for (o, p), c, lg in zip(pr, cl, cap["logits"])]
    if w("defer") and ("defer_coef" in A or defer_mask is not None):
        if defer_mask is None:
            X = code_layer.defer_feats(lay, cap["logits"], [nov[i]["cos"] for i in _base_ids(cap["ids"])], P["classes"])
            defer_mask = code_layer.defer_mask((P["defer_coef"], float(P["defer_intercept"])), X)
        S["defer"] = [m if k else y for m, y, k in zip(S["model"], lay, defer_mask)]
    for c, d in candidates(cfg, out):
        k = "cand:" + c["name"]
        if w(k) and has(d, name):
            S[k] = cand_scores(d, name, cap["ids"])
    return S, cap, rs


def _base_ids(ids):
    """Variant ids map back to the base row's novelty (same utterance)."""
    return [i.replace("<NOHIST>", "").replace("<SWAP>", "") for i in ids]


def preds(scored):
    return [o[int(np.argmax(s))] for o, s in scored]


def acc(scored, gold):
    return float(np.mean([p == g for p, g in zip(preds(scored), gold)]))


def flip_rate(a, b, ids_a, ids_b):
    pa = dict(zip(ids_a, preds(a)))
    return float(np.mean([pa[i] != p for i, p in zip(ids_b, preds(b))]))


# ---------- fit ----------

def train_cap(cfg, out):
    """(rows, capture, names) of everything the probe trains on: train plus the history-free and [extra] copies."""
    tr, ctr = _load(out, "train")
    extra = ["train_nohist"] * bool(cfg.get("augment", {}).get("history_free")) + ["train_extra"] * bool(cfg.get("extra", {}).get("rows"))
    for k in extra:
        tr2, ctr2 = _load(out, k)
        tr = tr + tr2
        ctr = {"ids": ctr["ids"] + ctr2["ids"], "options": ctr["options"] + ctr2["options"], "gold": ctr["gold"] + ctr2["gold"],
               "logits": ctr["logits"] + ctr2["logits"], "h": torch.cat([ctr["h"], ctr2["h"]]), "layers": ctr["layers"]}
    return tr, ctr, extra


def pick_served(ev, qualified, key, tie=0.0):
    """The served method: highest ev[m][key] among the qualified ones. With tie > 0 and key = novel_far, every method
    within `tie` of the best far accuracy counts as tied, and dev accuracy decides: a few hundred far rows cannot
    separate methods one row apart (H54: 0.9206 against 0.9153 on 189 rows chose a method 1.4 dev points lower)."""
    if not qualified:
        return "layer"
    val = lambda m: ev[m].get(key) or 0
    if tie and key == "novel_far":
        top = max(val(m) for m in qualified)
        return max((m for m in qualified if val(m) >= top - tie), key=lambda m: (ev[m].get("dev_acc", 0), m == "layer"))
    return max(qualified, key=lambda m: (val(m), m == "layer"))


def fit(cfg, out):
    names = sorted(x[:-6] for x in os.listdir(out) if x.endswith(".jsonl"))
    gaps = [k for k in names if not sealed(k) and not has(out, k)] + [f"{os.path.basename(d)}/{k}" for c, d in candidates(cfg, out)
                                                       for k in opened(c, [k for k in names if fit_side(k)]) if not has(d, k)]
    assert not gaps, f"capture first: no capture for {gaps[:5]}{' ...' if len(gaps) > 5 else ''}"
    code = cap_mod.code_sha()
    f = cfg.get("fit", {})
    keep, budget = cfg.get("keep", {}), cfg.get("budget", {})
    tr, ctr, extra = train_cap(cfg, out)
    dv, cdv = _load(out, "dev")
    print(f"training rows: {len(tr)} ({', '.join(['train'] + extra)})")
    grp = {r["id"]: r["group_id"] for r in tr}
    X, y, g = code_layer.feats(ctr), ctr["gold"], [grp[i] for i in ctr["ids"]]
    classes = list(tr[0]["options"])
    P = code_layer.fit_probe(X, y, g, f.get("C", [0.0003, 0.001, 0.003, 0.01, 0.03]), f.get("folds", 5), classes=classes)
    alpha, T, grid = code_layer.pick(cdv, P, f.get("alpha", [0.0, 0.25, 0.5, 0.75, 0.85, 0.9, 0.95, 1.0]),
                                     f.get("min_class_n", 30), f.get("tol_macro", 0.01), f.get("tol_class", 0.05))
    for r in grid:
        print("alpha %-5g dev acc %.4f macro-F1 %.4f worst class %+.3f %s" % (r["alpha"], r["acc"], r["macro_f1"], r["worst_class_delta"], "ok" if r["ok"] else "fails"))
    print(f"PICK alpha={alpha} T={T:.2f} C={P['C']}")
    A = code_layer.artifact(cfg["task"]["id"], P, alpha, T, ctr["layers"])
    ys = list(np.random.RandomState(0).permutation(y))  # sham: same C on shuffled labels must sit far below the real probe
    S = code_layer.fit_probe(X, ys, g, [P["C"]], f.get("folds", 5), classes=classes)
    sham_acc = acc(code_layer.predict_all(cdv, S, 1.0), cdv["gold"])
    real_acc = acc(code_layer.predict_all(cdv, P, 1.0), cdv["gold"])
    print(f"sham probe dev acc {sham_acc:.3f} vs real probe-only {real_acc:.3f}")
    major = max(cdv["gold"].count(x) for x in set(cdv["gold"])) / len(cdv["gold"])
    sham_warning = sham_acc >= major + 0.1
    if sham_warning:
        print(f"warning: shuffled-label probe {sham_acc:.3f} sits above majority class {major:.3f} + 0.10; "
              "check for group leakage or small/imbalanced dev set (continuing instead of aborting)")
    if real_acc < major + 0.1:
        print(f"warning: the probe {real_acc:.3f} barely beats the majority class {major:.3f}; rung 1 has little to offer here")

    # controls: TF-IDF, e5 and any candidate with role = "control" (e.g. an equal-data LoRA), best on dev is the bar
    ctrls = {"tfidf": controls.tfidf(tr, dv)}
    if cfg.get("controls", {}).get("e5", True):
        ctrls["e5"] = controls.e5(tr, dv, controls.E5(cfg.get("controls", {}).get("e5_path", "intfloat/multilingual-e5-small"),
                                                       revision=cfg.get("controls", {}).get("e5_revision")))
    for k, v in ctrls.items():
        torch.save({a: b for a, b in v.items() if a != "encoder"}, os.path.join(out, f"control_{k}.pt"), pickle_protocol=4)
    ctrl_dev = {k: v["dev_acc"] for k, v in ctrls.items()}
    for c, d in candidates(cfg, out):
        if c.get("role") == "control":
            ctrl_dev["cand:" + c["name"]] = acc(cand_scores(d, "dev", cdv["ids"]), cdv["gold"])
    best = max(ctrl_dev, key=ctrl_dev.get)
    ctrl = cand_by_name(cfg, out, best[5:])[1] if best.startswith("cand:") else ctrls[best]
    print("controls on dev: " + ", ".join(f"{k} {v:.4f}" for k, v in ctrl_dev.items()) + f" -> bar: {best}")

    nov = json.load(open(os.path.join(out, "novelty.json")))
    betas = f.get("fuse", [0.25, 0.5, 0.75])
    has_novel = has(out, "novel_dev")

    # defer head: fitted on dev + novel_dev; its dev numbers are out-of-fold
    defer, oof_masks, var_masks = {}, {}, {}
    if has_novel and f.get("defer", True):
        Pp, parts = code_layer.as_probe(A), []
        for k in ("dev", "novel_dev"):
            rs, c = _load(out, k)
            lay = code_layer.predict_all(c, Pp, alpha, T)
            Xd = code_layer.defer_feats(lay, c["logits"], [nov[i]["cos"] for i in c["ids"]], Pp["classes"])
            gid = {r["id"]: r["group_id"] for r in rs}
            parts.append((k, Xd, np.array(c["gold"]), np.array(preds([(o, code_layer.logsoftmax(lg)) for o, lg in zip(c["options"], c["logits"])])),
                          np.array(preds(lay)), [gid[i] for i in c["ids"]]))
        Xd = np.vstack([p[1] for p in parts]); gold = np.concatenate([p[2] for p in parts])
        pm, pl = np.concatenate([p[3] for p in parts]), np.concatenate([p[4] for p in parts])
        src = np.concatenate([[p[0]] * len(p[2]) for p in parts]); grps = sum((p[5] for p in parts), [])
        yd = (pm == gold) & (pl != gold)
        wd = np.where(src == "novel_dev", (src == "dev").sum() / max((src == "novel_dev").sum(), 1), 1.0)
        oof, heads = code_layer.defer_oof(Xd, yd, wd, grps, heads=True)
        oof_masks = {k: oof[src == k] for k, *_ in parts}
        for v in ("dev_rev", "dev_shuf"):  # each dev row's variant is decided by the same fold head as the row itself
            _, cv = _load(out, v)
            assert cv["ids"] == _load(out, "dev")[1]["ids"], f"{v} rows are not in dev's order"
            Xv = code_layer.defer_feats(code_layer.predict_all(cv, Pp, alpha, T), cv["logits"], [nov[i]["cos"] for i in cv["ids"]], Pp["classes"])
            var_masks[v] = np.array([code_layer.defer_mask(heads[j], Xv[j:j + 1])[0] for j in range(len(Xv))])
        head = code_layer.fit_defer(Xd, yd, wd)
        if head is not None:
            A.update({"defer_coef": torch.tensor(head[0], dtype=torch.float32), "defer_intercept": torch.tensor(head[1]),
                      "seen": sorted({data.norm(r["utterance"]) for r in tr})})
        defer = {"rows": len(yd), "helps": int(yd.sum()), "head": head is not None}
        print(f"defer head: {defer}")

    # every method on dev: accuracy, far accuracy on novel_dev, calibration, option-order flips
    served_pool = ["layer"] + [fuse_name(b) for b in betas] + (["defer"] if defer.get("head") else []) + \
                  ["cand:" + c["name"] for c, _ in candidates(cfg, out) if c.get("role") != "control"]
    want = set(served_pool) | {"model", "probe-only", "control"} | {"cand:" + c["name"] for c, _ in candidates(cfg, out)}
    stacks = {fuse_name(b) for b in betas if not isinstance(b, (int, float))}
    if stacks:  # a stack sums three log-scores, so its confidence needs its own dev temperature, as the layer has (H54)
        raw, c0, _ = scores(cfg, out, "dev", A, ctrl, betas, nov, stacks)
        A["fuse_T"] = {m: code_layer.fit_T(raw[m], c0["gold"]) for m in stacks}
    ev = {m: {} for m in want}
    Sd, cd, rd = scores(cfg, out, "dev", A, ctrl, betas, nov, want, oof_masks.get("dev"))
    for m, s in Sd.items():
        ev[m].update(dev_acc=acc(s, cd["gold"]), dev_ece=stats.calibration(cd["gold"], s)["ece"])
    for v in ("dev_rev", "dev_shuf"):
        Sv, cv, _ = scores(cfg, out, v, A, ctrl, betas, nov, want, var_masks.get(v))
        for m, s in Sv.items():
            ev[m].setdefault("flips", []).append(flip_rate(Sd[m], s, cd["ids"], cv["ids"]))
    if has_novel:
        Sn, cn, rn = scores(cfg, out, "novel_dev", A, ctrl, betas, nov, want, oof_masks.get("novel_dev"))
        far = np.array([nov[i]["cos"] < understand.FAR for i in cn["ids"]])
        for m, s in Sn.items():
            hit = np.array([p == q for p, q in zip(preds(s), cn["gold"])])
            ev[m].update(novel_acc=float(hit.mean()), novel_far=float(hit[far].mean()) if far.any() else None, n_far=int(far.sum()))
    for m in ev:
        if "flips" in ev[m]:
            ev[m]["flips"] = float(np.mean(ev[m]["flips"]))

    # leak gates on dev (and on retention dev halves for weight changes); only methods that pass may be served
    ret = retention(cfg, out, "dev")
    for k, r in ret["sets"].items():  # a CI wider than the margin cannot PASS: say so now, not after the sealed look
        for m, x in r.items():
            if m.startswith("cand:") and x["verdict"] == "INCONCLUSIVE":
                hw = (x["delta"][2] - x["delta"][1]) / 2
                print(f"{k} {m}: INCONCLUSIVE, CI half-width {hw:.3f} vs margin {ret['margin']}; a PASS needs about "
                      f"{(hw / ret['margin']) ** 2:.1f}x the retention rows ([retention] n) or a wider margin")
    other = [r for i in range(len(cfg.get("retention", {}).get("rows", []))) for r in data.load(os.path.join(out, f"retention_{i}_dev.jsonl"))]
    rtr = controls.router(data.load(os.path.join(out, "train.jsonl")), other, dv) if other else None
    if rtr:
        print(f"router (TF-IDF proxy for the task-id gate): false fires {rtr['false_fire'][0]:.3f} (near misses "
              f"{rtr['false_fire_near'][0]:.3f}), misses on dev {rtr['miss'][0]:.3f}")
    tol = f.get("fuse_tol", 0.005)
    gates = {}
    for m in served_pool:
        e, gm = ev[m], {}
        ref = "model" if m.startswith("cand:") else "layer"  # a weight change is held to the model it changes
        gm["dev_floor"] = e["dev_acc"] >= ev["layer"]["dev_acc"] - tol
        gm["calibration"] = e["dev_ece"] <= ev[ref]["dev_ece"] + keep.get("ece_rise_max", 0.02)
        gm["flips"] = e.get("flips", 0.0) <= ev[ref].get("flips", 0.0) + keep.get("flip_rise_max", 0.01)
        if m.startswith("cand:"):
            c_, d_ = cand_by_name(cfg, out, m[5:])
            for k, r in ret["sets"].items():
                gm[f"retention {k}"] = _kept(r, m, keep, ret["margin"])
                o = r.get(m, {}).get("open")
                if o and o["router_ffr_max"] < 1:  # damage when misrouted: a router must false-fire below the limit
                    gm[f"router {k}"] = rtr is not None and rtr["false_fire"][2] <= o["router_ffr_max"]
            for k, r in contracts.compare(cfg, out, d_, "dev").items():
                gm[f"contract {k}"] = r["verdict"] == "PASS"
            if budget.get("max_params_changed") is not None and "hook" not in c_:  # a hook changes no weight
                ej = os.path.join(d_, "edit.json")
                e_ = json.load(open(ej)) if os.path.exists(ej) else None  # a whole checkpoint is not diffed: unverifiable
                gm["edit size"] = e_ is not None and e_["params_changed"] / e_["params"] <= budget["max_params_changed"]
        gates[m] = gm
    qualified = [m for m in served_pool if all(gates[m].values())]
    key = "novel_far" if has_novel and ev["layer"].get("n_far") else "dev_acc"  # no far rows: novel_far is None for all
    served = pick_served(ev, qualified, key, f.get("far_tie", 0.0))
    for m in sorted(ev, key=lambda m: -ev[m].get("dev_acc", 0)):
        e = ev[m]
        print(f"DEV {m:16s} acc {e.get('dev_acc', float('nan')):.4f} ece {e.get('dev_ece', float('nan')):.3f} flips {e.get('flips', float('nan')):.3f}"
              + (f" novel far {e['novel_far']:.4f}" if e.get("novel_far") is not None else "")
              + ("" if m not in gates else "  gates: " + ("PASS" if all(gates[m].values()) else "FAIL " + ",".join(k for k, v in gates[m].items() if not v))))
    print(f"SERVED {served} (rule: highest {key}" + (f" on {ev['layer']['n_far']} far rows" if key == "novel_far" else "")
          + (f", ties within {f['far_tie']} broken by dev accuracy" if f.get("far_tie") and key == "novel_far" else "")
          + f" among {len(qualified)} of {len(served_pool)} methods passing every gate)")
    # each endpoint's dev-side analogue (test -> dev, novel_seal -> novel_dev, _far -> far rows): prereg scales its SE
    power = []
    for e in endpoints(cfg):
        S_, c_, r_ = (Sd, cd, rd) if e["rows"].startswith("test") else (Sn, cn, rn) if has_novel else (None, None, None)
        m, b = (served if e["method"] == "served" else e["method"]), e["vs"]
        tag = {k: e[k] for k in ("method", "vs", "rows")}
        if S_ is None or m not in S_ or b not in S_:
            power.append({**tag, "none": "no dev analogue"})
            continue
        grp = [r["group_id"] for r in r_]
        ix = [i for i, x in enumerate(_base_ids(c_["ids"])) if not e["rows"].endswith("_far") or nov[x]["cos"] < understand.FAR]
        if len({grp[i] for i in ix}) < 2:
            power.append({**tag, "none": "fewer than 2 dev conversations"})
            continue
        pm, pb = preds(S_[m]), preds(S_[b])
        d = stats.boot([c_["gold"][i] for i in ix], [pm[i] for i in ix], [grp[i] for i in ix], base=[pb[i] for i in ix])
        power.append({**tag, "dev_delta": d[0], "se_dev": (d[2] - d[1]) / 3.92, "groups": len({grp[i] for i in ix})})
    A["served"] = served
    torch.save(A, os.path.join(out, "layer.pt"))
    assert "e5" not in ctrls or e5_id(cfg, ctrls), "could not identify the e5 weights (no hub commit); pin controls.e5_revision"
    json.dump({"capture_code": code, "e5_commit": e5_id(cfg, ctrls), "alpha": alpha, "T": T, "C": P["C"], "cv": P["cv"], "grid": grid, "sham_dev": sham_acc, "sham_warning": sham_warning, "probe_dev": real_acc,
               "controls_dev": ctrl_dev, "best_control": best, "betas": betas, "served": served, "served_pool": served_pool,
               "qualified": qualified, "gates": gates, "dev_eval": ev, "retention_dev": ret, "router": rtr, "defer": defer,
               "rule": f"highest {key} among methods passing every gate (far_tie {f.get('far_tie', 0.0)}); dev floor layer - {tol}", "power": power, "peak_gb": peak_gb()},
              open(os.path.join(out, "fit.json"), "w"), indent=1, default=float)


def retention(cfg, out, half, want=None):
    """Other tasks' rows (one half): each weight-changing candidate against the untouched model. Accuracy delta with
    non-inferiority at the margin, calibration rise, answers changed, right-to-wrong and wrong-to-right shares, and the
    KL of the option distributions."""
    res, mg = {}, cfg.get("retention", {}).get("margin", 0.01)
    for i, p in enumerate(cfg.get("retention", {}).get("rows", [])):
        k = f"retention_{i}_{half}"
        if not has(out, k):
            res[k] = {"source": p, "missing": True}
            continue
        rs, base = _load(out, k)
        gold, grp = base["gold"], [r["group_id"] for r in rs]
        bs = [(o, code_layer.logsoftmax(lg)) for o, lg in zip(base["options"], base["logits"])]
        mp, ece0 = preds(bs), stats.calibration(gold, bs)["ece"]
        e = {"source": p, "n": len(gold), "tasks": sorted({r["task_id"] for r in rs}), "model": stats.boot(gold, mp, grp), "model_ece": ece0}
        for c, d in candidates(cfg, out):
            if want is not None and "cand:" + c["name"] not in want:
                continue
            if not has(d, k):
                continue
            cs = cand_scores(d, k, base["ids"])
            cp = preds(cs)
            dl = stats.boot(gold, cp, grp, base=mp)
            kl = float(np.mean([float((np.exp(a) * (a - b)).sum()) for (_, a), (_, b) in zip(bs, cs)]))
            e["cand:" + c["name"]] = {"acc": stats.boot(gold, cp, grp), "delta": dl, "verdict": stats.verdict(dl[1], dl[2], -mg),
                                      "ece_rise": stats.calibration(gold, cs)["ece"] - ece0,
                                      "changed": float(np.mean([a != b for a, b in zip(cp, mp)])), "kl": kl,
                                      # per-row flips (Harmon et al. 2025): net accuracy hides losses offset by gains
                                      "r2w": float(np.mean([m == g != c for m, c, g in zip(mp, cp, gold)])),
                                      "w2r": float(np.mean([c == g != m for m, c, g in zip(mp, cp, gold)]))}
            if has(d, k + OPEN):  # the gate is an oracle here (task id); a real router false-fires on other tasks
                op = preds(cand_scores(d, k + OPEN, base["ids"]))
                do = stats.boot(gold, op, grp, base=mp)
                e["cand:" + c["name"]]["open"] = {"delta": do, "verdict": stats.verdict(do[1], do[2], -mg),
                                                  "r2w": float(np.mean([m == g != o for m, o, g in zip(mp, op, gold)])),
                                                  # damage ~ false-fire rate x open-gate damage; the rate that keeps it in the margin
                                                  "router_ffr_max": 1.0 if do[1] >= -mg else mg / -do[1]}
        res[k] = e
    return {"margin": mg, "sets": res}


# ---------- prereg / test ----------

FIT_FREE = ("report.py", "cli.py", "search.py", "diagnose.py", "__main__.py", "start.py", "locate.py")  # read after fit or not at all by it


def code_sha(cfg, fit_only=False):
    """The package's code (and each candidate's edit or hook source). fit_only leaves out modules fit never runs, so a
    report or CLI edit asks for a new pre-registration but not a refit."""
    pkg = os.path.dirname(__file__)
    files = sorted(os.path.join(pkg, f) for f in os.listdir(pkg) if f.endswith((".py", ".jinja")) and not (fit_only and f in FIT_FREE))
    files += sorted({source_file(c[k]) for c in cfg.get("candidate", []) for k in ("edit", "hook") if k in c})
    return ledger.sha_text("".join(ledger.sha(p) for p in files))


def binding(cfg, out):
    """Hashes of what a sealed result depends on: config, code, the dev choices, and the inputs behind them (the derived
    sets and their sources, the split manifest, the fitted controls, each candidate's identity)."""
    deps = [ledger.sha(os.path.join(out, f)) for f in sorted(os.listdir(out)) if f in ("sets.key", "manifest.json") or f.startswith("control_")]
    return {"config": ledger.sha_text(json.dumps(cfg, sort_keys=True, default=str)), "code": code_sha(cfg),
            "fit": ledger.sha_text(ledger.sha(os.path.join(out, "fit.json")) + ledger.sha(os.path.join(out, "layer.pt"))),
            "deps": ledger.sha_text("".join(deps) + json.dumps([d for _, d in candidates(cfg, out)]))}


def fit_fresh(cfg, out):
    done = os.path.join(out, "fit.done")
    if not (os.path.exists(done) and open(done).read().split()[0] == stage_hash(cfg, "fit", out)):
        raise SystemExit("the fit is stale: config, code, sets or candidates changed since it ran; run `wisetrim-lab run <config> --stage fit`")


def endpoint_power(cfg, out, F):
    """Per endpoint: the dev effect, its SE scaled to the sealed set's conversations, and the chance of a PASS if the
    dev effect were true. Optimistic: the served method was picked on dev. {"none": why} when there is no estimate.
    Only the sealed rows' conversation ids and wording novelty (from train) are read, never a score or a label."""
    tags = [{k: e[k] for k in ("method", "vs", "rows")} for e in endpoints(cfg)]
    got = F.get("power") or []
    if [{k: p.get(k) for k in ("method", "vs", "rows")} for p in got] != tags:
        raise SystemExit("the endpoints changed since fit (method, vs or rows): run `wisetrim-lab run <config> --stage fit` again")
    nov = json.load(open(os.path.join(out, "novelty.json")))
    res = []
    for e, p in zip(endpoints(cfg), got):
        k = "test" if e["rows"].startswith("test") else "novel_seal"
        path = os.path.join(out, k + ".jsonl")
        if "none" in p or not os.path.exists(path):
            res.append({"none": p.get("none", f"no {k} set")})
            continue
        far = e["rows"].endswith("_far")
        g = len({r["group_id"] for r in data.load(path) if not far or nov[r["id"]]["cos"] < understand.FAR})
        if g < 2:
            res.append({"none": f"{g} sealed conversation(s) on {e['rows']}"})
            continue
        se = p["se_dev"] * (p["groups"] / g) ** 0.5
        res.append({"dev_delta": p["dev_delta"], "sealed_groups": g, "se": se, "mde": e["margin"] + 2.80 * se,
                    "power": stats.power(p["dev_delta"], se, e["margin"])})
    return res


def refuse_sealed(out, rows, allow=False, what=""):
    """Rows from this run's sealed conversations are refused. With `allow` they pass and the look goes on the ledger,
    so a later sealed look over those conversations counts as exploratory, not confirmatory."""
    seal_sets = [k for k in os.listdir(out) if k.endswith(".jsonl") and sealed(k[:-6])]
    sealed_ = {(r["task_id"], r["group_id"]) for k in seal_sets for r in data.load(os.path.join(out, k))}
    hit = sealed_ & {(r["task_id"], r["group_id"]) for r in rows}
    if hit and allow:
        seen = [r for r in rows if (r["task_id"], r["group_id"]) in hit]
        ledger.rec(kind="test_look", set=f"{what} --allow-sealed", task=seen[0]["task_id"], groups=ledger.group_keys(seen),
                   n=len(seen), status="exploratory", reason=f"{what} --allow-sealed", run=out)
        return True
    assert not hit, (f"{len(hit)} conversation(s) of these rows belong to this run's sealed sets: training on them leaks the "
                     "test, and scoring or predicting on them is a look outside the ledger")


def score(cfg, out, src, by="category", allow_sealed=False):
    """Accuracy of the untouched model, the layer, the best equal-data control and the served method on labelled rows
    from outside the run (a stress set), overall and by the row field `by`. The control is always in the table: a
    lead over the model alone says nothing for reading the model (H49). Not a sealed look: this run's sealed
    conversations are refused unless allow_sealed=True, so every number here is exploratory. The capture is
    cached per source file under <run>/score/."""
    fit_fresh(cfg, out)
    F = json.load(open(os.path.join(out, "fit.json")))
    A = torch.load(os.path.join(out, "layer.pt"), weights_only=True)
    rows = task_rows(cfg, src, empty_ok=True)  # real traffic has empty messages, and predict answers them
    assert rows, f"{src}: no rows of task {cfg['task']['id']}"
    assert len({r["id"] for r in rows}) == len(rows), "row ids must be unique"
    unk = sorted({o for r in rows for o in r["options"]} ^ set(A["classes"]))
    assert not unk, f"rows and fit disagree on the label set: {unk[:5]}"
    looked = refuse_sealed(out, rows, allow_sealed, "score")
    d = os.path.join(out, "score")
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, f"cap_{ledger.sha(src)[:12]}{'_clean' if cfg['task'].get('clean') else ''}.pt")
    if not os.path.exists(p):
        cap_mod.capture(load_model(cfg), rows, cfg["task"]["state_format"], p)
    cap = cap_mod.load(p)
    assert cap["ids"] == [r["id"] for r in rows] and cap.get("code") == cap_mod.code_sha(), f"{p}: stale capture; delete it"
    ex = os.path.join(out, "train_extra.jsonl")
    nov = understand.novelty(data.load(os.path.join(out, "train.jsonl")) + (data.load(ex) if os.path.exists(ex) else []), rows)
    best = F["best_control"]
    pool = ["model", "layer", "control"] + [m for m in F["served_pool"] if m != "layer"]  # every method fit could serve
    name = os.path.basename(p)[4:-3]  # cap_<name>.pt: a candidate's capture of these rows gets the same name
    for m in sorted({x for x in pool + [best] if x.startswith("cand:")}):  # a candidate reads the rows through its own weights
        c, dc = cand_by_name(cfg, out, m[5:])
        if not has(dc, name):
            cap_mod.capture(load_model(cfg, c), rows, cfg["task"]["state_format"], os.path.join(dc, f"cap_{name}.pt"))
    ctrl = cand_by_name(cfg, out, best[5:])[1] if best.startswith("cand:") else _ctrl(cfg, out, best)
    S, _, rs = scores(cfg, out, name, A, ctrl, F["betas"], nov, set(pool), loaded=(rows, cap))
    arms = [m for m in pool if m in S]
    if F["served"] not in arms:
        print(f"warning: no column for the served method {F['served']}: nothing scores it on outside rows", flush=True)
    hit = {m: np.array([p_ == r["gold"] for p_, r in zip(preds(S[m]), rs)]) for m in arms}
    key = np.array([str(r.get(by, "all")) for r in rs])
    res = {"rows": len(rs), "by": by, "served": F["served"], "control": best, "groups": {}}
    print(f"served: {F['served']}\n{'exploratory, look recorded' if looked else 'exploratory, no ledger entry':32s} {'n':>6s} " + " ".join(f"{m.replace('stack ', 's').replace('fuse b=', 'f'):>10s}" for m in arms))
    groups = ["ALL"] + sorted(set(key)) * (len(set(key)) > 1)
    for k in groups:
        mask = np.ones(len(rs), bool) if k == "ALL" else key == k
        res["groups"][k] = {"n": int(mask.sum()), **{m: float(hit[m][mask].mean()) for m in arms}}
        print(f"{k:32s} {int(mask.sum()):6d} " + " ".join(f"{hit[m][mask].mean():10.3f}" for m in arms))
    # the claim is usually about one group (the unflagged rows), so every difference gets its interval per group
    pick = lambda xs, mask: [x for x, keep in zip(xs, mask) if keep]
    for a, b in (("layer", "control"), ("served", "control"), ("served", "layer")):
        ma = F["served"] if a == "served" else a
        if ma == b or ma not in S or b not in S or (a == "served" and ma == "layer"):
            continue
        print(f"{ma} minus {b}{f' ({best})' if b == 'control' else ''}, bootstrap by conversation:")
        for k in groups:
            mask = np.ones(len(rs), bool) if k == "ALL" else key == k
            dlt = stats.boot(pick([r["gold"] for r in rs], mask), pick(preds(S[ma]), mask), pick([r["group_id"] for r in rs], mask),
                             base=pick(preds(S[b]), mask))
            res["groups"][k][f"{a}_minus_{b}"] = dlt
            print(f"  {k:30s} {dlt[0]:+.3f} [{dlt[1]:+.3f}, {dlt[2]:+.3f}]")
    if "layer_minus_control" in res["groups"]["ALL"]:
        res["layer_minus_control"] = res["groups"]["ALL"]["layer_minus_control"]
    json.dump(res, open(os.path.join(d, f"score_{ledger.sha(src)[:12]}.json"), "w"), indent=1)
    return res


def predict(cfg, out, src, dst, allow_sealed=False):
    """Answers for new rows from the served method, as deployed: this task's rows get the served method; other tasks'
    rows get the untouched model, or the served candidate if it changes weights (a hook stays gated by task id).
    Reads no labels. Refuses rows from this run's sealed conversations unless allow_sealed=True."""
    fit_fresh(cfg, out)
    F = json.load(open(os.path.join(out, "fit.json")))
    A = torch.load(os.path.join(out, "layer.pt"), weights_only=True)
    srv, task, fmt = F["served"], cfg["task"]["id"], cfg["task"]["state_format"]
    rows = [{**json.loads(x), "gold": None} for x in open(src) if x.strip()]
    rows = [{**r, "gold": r["options"][0]} for r in rows]  # capture stores a gold field; a placeholder, never read
    if cfg["task"].get("clean"):  # the cleaner belongs to this task's serving path; other tasks' rows pass untouched
        rows = [data.clean_rows([r])[0] if r["task_id"] == task else r for r in rows]
    assert len({r["id"] for r in rows}) == len(rows), "row ids must be unique"
    refuse_sealed(out, rows, allow_sealed, "predict")
    unk = sorted({o for r in rows if r["task_id"] == task for o in r["options"]} - set(A["classes"]))
    assert not unk, f"this task's rows name labels the fit never saw: {unk[:5]}; refit with them, or send those rows as another task"
    d = os.path.join(out, "predict")
    os.makedirs(d, exist_ok=True)
    c = cand_by_name(cfg, out, srv[5:])[0] if srv.startswith("cand:") else None
    p = os.path.join(d, "cap.pt")
    model = load_model(cfg, c)
    cap_mod.capture(model, rows, fmt, p)
    del model
    gc.collect()
    cap = cap_mod.load(p)
    letters = [o[int(np.argmax(lg))] for o, lg in zip(cap["options"], cap["logits"])]
    pred = dict(zip(cap["ids"], letters))  # the model (or the candidate) for every row
    own = [i for i, r in enumerate(rows) if r["task_id"] == task]
    if own and c is None and srv != "model":
        sub = {"ids": [cap["ids"][i] for i in own], "options": [cap["options"][i] for i in own], "gold": [cap["gold"][i] for i in own],
               "logits": [cap["logits"][i] for i in own], "h": cap["h"][own], "layers": cap["layers"]}
        nov = understand.novelty(data.load(os.path.join(out, "train.jsonl")) + (data.load(os.path.join(out, "train_extra.jsonl"))
                                 if os.path.exists(os.path.join(out, "train_extra.jsonl")) else []), [rows[i] for i in own])
        best = F["best_control"]
        fused = srv.startswith(("fuse", "stack"))
        assert not (fused and best.startswith("cand:")), "a fusion with a candidate control is not servable here"
        ctrl = _ctrl(cfg, out, best) if fused else None
        S, _, _ = scores(cfg, out, "predict", A, ctrl, F["betas"], nov, {srv}, loaded=([rows[i] for i in own], sub))
        pred.update(zip(sub["ids"], preds(S[srv])))
    with open(dst, "w") as f:
        for r in rows:
            f.write(json.dumps({"id": r["id"], "pred": pred[r["id"]], "by": srv if r["task_id"] == task or c is not None and "hook" not in c
                                else "model"}) + "\n")
    print(f"predicted {len(rows)} rows: {len(own)} of task {task} by {srv}, {len(rows) - len(own)} others by "
          f"{srv if c is not None and 'hook' not in c else 'the untouched model'} -> {dst}")


def prereg(cfg, out, note, force=False):
    fit_fresh(cfg, out)
    F = json.load(open(os.path.join(out, "fit.json")))
    pw = endpoint_power(cfg, out, F)
    weak = []
    for e, p in zip(endpoints(cfg), pw):
        print(f"endpoint {e['method']} vs {e['vs']} on {e['rows']}: " + (f"power unknown ({p['none']})" if "none" in p else
              f"dev {p['dev_delta']:+.3f}, {p['sealed_groups']} sealed conversations, SE {p['se']:.3f}, needs a true effect "
              f"above {p['mde']:+.3f} for 80% power; chance of PASS at the dev effect {p['power']:.2f}"))
        if e["power_min"] > 0 and ("none" in p or p["power"] < e["power_min"]):  # unknown power is not enough power
            weak.append(f"{e['method']} vs {e['vs']} on {e['rows']} ("
                        + (p["none"] if "none" in p else f"{p['power']:.2f} < power_min {e['power_min']}") + ")")
    if weak and not force:
        raise SystemExit("underpowered endpoint(s), a sealed look would likely be spent on INCONCLUSIVE or FAIL: " + "; ".join(weak)
                         + ". Add conversations, widen the margin, pass --force, or set power_min = 0 on the endpoint.")
    if weak and force:
        print("warning (--force): proceeding with underpowered endpoint(s): " + "; ".join(weak))
    searches = [{"id": e.get("id"), "edit": e.get("edit", e["kind"]), "n_settings": e.get("n_settings", e.get("n_candidates")), "pick": e.get("pick")}
                for e in ledger.records() if e.get("kind") in ("search", "discover") and e.get("task") == cfg["task"]["id"]]
    e = ledger.rec(kind="prereg", task=cfg["task"]["id"], run=out, binding=binding(cfg, out), served=F["served"],
                   endpoints=endpoints(cfg), power=pw, bar=F["best_control"], n_methods=len(F["served_pool"]), searches=searches, note=note, forced=force)
    print(f"pre-registered {e['id']}: served {F['served']} (picked among {len(F['served_pool'])} methods"
          + (f"; {sum(s['n_settings'] for s in searches)} search settings tried before" if searches else "") + f"), endpoints {endpoints(cfg)}")
    return e


def _resolve(m, F):
    return F["served"] if m == "served" else m


def _kept(r, m, keep, margin=0.01):
    """Method m keeps one retention set: calibration error within limit, and not shown inferior.
    With keep.strict_retention=true, requires CI-proven PASS; otherwise allows INCONCLUSIVE when the point estimate
    stays within -margin (so small retention samples like n=300 do not auto-reject every weight edit)."""
    x = r.get(m)
    if not x or x["ece_rise"] > keep.get("ece_rise_max", 0.02):
        return False
    if keep.get("strict_retention", False):
        return x.get("verdict") == "PASS"
    if x.get("verdict") == "PASS":
        return True
    if x.get("verdict") == "FAIL":
        return False
    delta = x.get("delta")
    return delta is not None and delta[0] >= -margin


def acceptance(R, srv, keep):
    """The sealed checks behind ACCEPT. For a weight change they include what the fit gate asks on dev: calibration
    on every retention set and option-order flips no more frequent than the model it changes (council, 2026-11-12:
    both were recorded at test but did not decide)."""
    chk = {"endpoints": R["verdict"] == "PASS", "isolation": R["gate"]["pass"]}
    if srv.startswith("cand:"):
        ret_margin = R.get("retention", {}).get("margin", 0.01)
        for k, r in R["retention"]["sets"].items():
            chk[f"retention {k}"] = _kept(r, srv, keep, ret_margin)
        for k, r in R["contracts"].get(srv[5:], {}).items():
            chk[f"contract {k}"] = r["verdict"] == "PASS"
        for v in ("test_rev", "test_shuf"):
            ch = R["changes"].get(v, {})
            if srv in ch and "model" in ch:
                chk[f"flips {v}"] = ch[srv][0] <= ch["model"][0] + keep.get("flip_rise_max", 0.01)
    return chk


def test(cfg, out, relook=None):
    fit_fresh(cfg, out)
    F = json.load(open(os.path.join(out, "fit.json")))
    A = torch.load(os.path.join(out, "layer.pt"), weights_only=True)
    eps = endpoints(cfg)
    srv = F["served"]
    pre = ledger.find_prereg(binding(cfg, out))
    if pre is None and not relook:
        old = [e for e in ledger.records("prereg") if e.get("task") == cfg["task"]["id"]]
        b = binding(cfg, out)
        why = (" (changed since the last one: " + ", ".join(k for k in b if old[-1]["binding"].get(k) != b[k]) + ")") if old else ""
        raise SystemExit(f"no pre-registration matches this config, code and fit{why}: run `wisetrim-lab prereg <config>` "
                         "first, or pass --relook 'reason' for an exploratory look")
    need = {srv, *REFS} | {_resolve(e["method"], F) for e in eps} | {e["vs"] for e in eps}
    best = F["best_control"]
    # the candidates read at test: served, the control bar, or named by an endpoint. The same set decides their sealed
    # captures, the keep looks recorded and the retention and contract results reported
    req = {m for m in need | {best} if m.startswith("cand:")}
    # capturing reads no score, so it happens before the look is recorded and a crash here spends no look
    for c, d in candidates(cfg, out):
        if "cand:" + c["name"] in req:
            names = [k for k in (SEALED if "cand:" + c["name"] == srv else ("test", "novel_seal"))  # variants: served only
                     if os.path.exists(os.path.join(out, k + ".jsonl"))]
            names += [f"retention_{i}_seal" for i in range(len(cfg.get("retention", {}).get("rows", [])))]
            capture_into(cfg, out, c, d, opened(c, names), "seal")
    n_ret = len(cfg.get("retention", {}).get("rows", []))
    base_sealed = [k for k in SEALED if os.path.exists(os.path.join(out, k + ".jsonl"))] + [f"retention_{i}_seal" for i in range(n_ret)]
    capture_into(cfg, out, None, out, base_sealed, "seal")  # anything regenerated since capture, and the base's contract outputs
    # every sealed population read below is checked against the ledger first, then all are recorded together
    # keep sets (retention, contracts) are read only for candidates, and scoped to this task: another task may use the
    # same rows as its own keep set
    task = cfg["task"]["id"]
    looks = [(k, data.load(os.path.join(out, k + ".jsonl")), ledger.sha(os.path.join(out, k + ".jsonl")))
             for k in ("test", "novel_seal") if os.path.exists(os.path.join(out, k + ".jsonl"))]
    if req:
        looks += [(k, data.load(os.path.join(out, k + ".jsonl")), None, task) for k in (f"retention_{i}_seal" for i in range(n_ret))]
        looks += [(f"contract_{c_['name']}_seal", contracts.halves(c_)["seal"], None, task) for c_ in cfg.get("contract", [])]
    # the control (a hub download for e5) and every prediction come before the look: a crash there spends nothing
    ctrl = cand_by_name(cfg, out, best[5:])[1] if best.startswith("cand:") else _ctrl(cfg, out, best)
    nov = json.load(open(os.path.join(out, "novelty.json")))
    tr, te = data.load(os.path.join(out, "train.jsonl")), data.load(os.path.join(out, "test.jsonl"))
    pre_s = {k: scores(cfg, out, k, A, ctrl, F["betas"], nov, need) for k, *_ in looks if k in ("test", "novel_seal")}
    stab = [m for m in (srv, "model", "layer") if m in pre_s["test"][0] and m != "control"]
    pre_v = {v: scores(cfg, out, v, A, ctrl, F["betas"], nov, set(stab)) for v in ("test_rev", "test_shuf", "test_nohist", "test_swap")
             if data.load(os.path.join(out, v + ".jsonl"))}  # empty: no row has a history
    status = ledger.open_tests(looks, binding(cfg, out)["fit"], relook, pre)
    R = {"status": status, "served": srv, "fit": F, "endpoints": [], "prereg": pre}
    sets_ = {}
    for k in ("test", "novel_seal"):
        if k not in status:
            continue
        S, c, rs = pre_s[k]
        gold, grp = c["gold"], [r["group_id"] for r in rs]
        far = [i for i, x in enumerate(c["ids"]) if nov[x]["cos"] < understand.FAR]
        sets_[k] = (S, c, rs, gold, grp, far)
        P_ = {m: preds(s) for m, s in S.items()}
        R[k] = {"n": len(gold), "groups": len(set(grp)), "n_far": len(far),
                "acc": {m: stats.boot(gold, p, grp) for m, p in P_.items()},
                "far": {m: stats.boot([gold[i] for i in far], [p[i] for i in far], [grp[i] for i in far]) for m, p in P_.items()} if far else {},
                "calibration": {m: stats.calibration(gold, s) for m, s in S.items()},
                "bands": {}, "per_class": {}}
        cos = [nov[x]["cos"] for x in c["ids"]]
        for lo, hi in understand.BANDS:
            ix = [i for i, v in enumerate(cos) if lo <= v < hi]
            if ix:
                R[k]["bands"][understand.band_name(lo, hi)] = {"n": len(ix), **{m: float(np.mean([p[i] == gold[i] for i in ix])) for m, p in P_.items()}}
        for cl in sorted(set(gold), key=lambda x: -gold.count(x)):
            R[k]["per_class"][cl] = {"n": gold.count(cl), **{m: float(np.mean([p[i] == cl for i in range(len(gold)) if gold[i] == cl])) for m, p in P_.items()}}
        utt = {r["id"]: r["utterance"] for r in rs}
        R[k]["far_examples"] = [{"utterance": utt[c["ids"][i]], "nearest_train": nov[c["ids"][i]]["nearest"], "cos": cos[i], "gold": gold[i],
                                 "served": P_[srv][i]} for i in sorted(far, key=lambda i: cos[i])[:5]]
    # endpoints: all must pass
    for e in eps:
        k, sub = ("test" if e["rows"].startswith("test") else "novel_seal"), e["rows"].endswith("_far")
        if k not in sets_:
            R["endpoints"].append({**e, "verdict": "NO ROWS"})
            continue
        S, c, rs, gold, grp, far = sets_[k]
        ix = far if sub else range(len(gold))
        m, b = _resolve(e["method"], F), e["vs"]
        if not len(ix):
            R["endpoints"].append({**e, "resolved": m, "n": 0, "verdict": "NO ROWS"})
            continue
        if m not in S or b not in S:
            R["endpoints"].append({**e, "resolved": m, "verdict": "NOT AVAILABLE"})
            continue
        d = stats.boot([gold[i] for i in ix], [preds(S[m])[i] for i in ix], [grp[i] for i in ix], base=[preds(S[b])[i] for i in ix])
        R["endpoints"].append({**e, "resolved": m, "n": len(ix), "delta": d, "verdict": stats.verdict(d[1], d[2], e["margin"])})
    R["verdict"] = "PASS" if all(e["verdict"] == "PASS" for e in R["endpoints"]) else \
        "FAIL" if any(e["verdict"] == "FAIL" for e in R["endpoints"]) else "INCONCLUSIVE"
    # secondary on test: seen/unseen, stability under input edits (served and references)
    S, c, rs, gold, grp, _ = sets_["test"]
    um = dict(zip([r["id"] for r in te], understand.unseen_mask(tr, te)))
    R["unseen"] = {}
    for flag, nm in ((True, "unseen"), (False, "seen")):
        ix = [i for i, x in enumerate(c["ids"]) if um[x] == flag]
        if ix:
            R["unseen"][nm] = {m: (len(ix),) + stats.boot([gold[i] for i in ix], [preds(s)[i] for i in ix], [grp[i] for i in ix]) for m, s in S.items()}
    R["changes"] = {}
    for v, (Sv, cv, _) in pre_v.items():
        R["changes"][v] = {}
        for m in stab:
            if m in Sv:
                orig = dict(zip(c["ids"], preds(S[m])))
                new = dict(zip(cv["ids"], preds(Sv[m])))
                R["changes"][v][m] = (sum(orig[i] != p for i, p in new.items()) / len(new), len(new)) if v in ("test_rev", "test_shuf") \
                    else understand.change_rate(orig, new)
    R["retention"] = retention(cfg, out, "seal", req) if req else {}
    R["contracts"] = {c_["name"]: contracts.compare(cfg, out, d, "seal") for c_, d in candidates(cfg, out) if "cand:" + c_["name"] in req}
    R["edits"] = {c_["name"]: json.load(open(os.path.join(d, "edit.json"))) for c_, d in candidates(cfg, out) if os.path.exists(os.path.join(d, "edit.json"))}
    R["gate"] = gate_tests(cfg, A, te[0], c)
    # acceptance: the endpoints say the served method works; the sealed safety checks must also pass, and missing
    # evidence is a failure
    chk = acceptance(R, srv, cfg.get("keep", {}))
    R["acceptance"] = {"checks": chk, "verdict": "ACCEPT" if all(chk.values()) else "REJECT"}
    R["peak_gb"], R["ledger"] = peak_gb(), ledger.path()
    json.dump(R, open(os.path.join(out, "report.json"), "w"), indent=1, default=float)
    open(os.path.join(out, "report.md"), "w").write(report.markdown(cfg, R))
    ledger.rec(kind="result", task=cfg["task"]["id"], run=out, prereg=pre, status=status, served=srv, verdict=R["verdict"], acceptance=R["acceptance"]["verdict"],
               endpoints=[{k: e[k] for k in ("method", "resolved", "vs", "rows", "margin", "delta", "verdict") if k in e} for e in R["endpoints"]])
    print(open(os.path.join(out, "report.md")).read())


def gate_tests(cfg, A, row, cap):
    """Isolation of the code layer: another task passes through with identical scores, the right task with a foreign
    label is refused, and no retention row (another task) activates it."""
    h, lg = cap["h"][0], cap["logits"][0]
    out = {}
    s, active = code_layer.apply(A, A["task_id"] + "::other", row["options"], lg, h, recipe="layer")
    out["same_labels_other_task_passthrough"] = (not active) and np.array_equal(s, np.asarray(lg, dtype=np.float64))
    try:
        code_layer.apply(A, A["task_id"], row["options"][:-1] + ["__unknown__"], lg, h, recipe="layer")
        out["unknown_label_refused"] = False
    except code_layer.Refused:
        out["unknown_label_refused"] = True
    others = [r for p in cfg.get("retention", {}).get("rows", []) for r in data.load(p) if r["task_id"] != A["task_id"]]
    n_act = 0
    for r in others:
        try:
            n_act += code_layer.apply(A, r["task_id"], r["options"], np.zeros(len(r["options"])), h, recipe="layer")[1]
        except code_layer.Refused:
            n_act += 1  # a refusal on another task's request is also a false activation
    out["other_task_rows"], out["false_activations"] = len(others), n_act
    out["pass"] = out["same_labels_other_task_passthrough"] and out["unknown_label_refused"] and n_act == 0
    return out
