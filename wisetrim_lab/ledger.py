"""Campaign ledger and registry: one append-only JSONL for every look at a sealed set, every pre-registration and every
lesson.

- A sealed set is identified by its conversations (hashed group ids), not by a file hash, so a re-split, a reordering
  or a subset of an opened set still counts as a look at it.
- A look at rows that overlap any opened set is refused unless a reason is given; it is then exploratory.
- A confirmatory look also needs a pre-registration record, written before the look, that binds the config, the code
  and the frozen dev choices (fit.json).
- A conversation is keyed by (task_id, group_id): the same text asked as another task's question is another look.
- A keep set (retention or contract rows a task reads to check what a change broke) is keyed by the task that reads
  it, so two tasks may use the same rows as keep sets. Its rows' own keys are stored too (src_groups): a later sealed
  set of the task those rows came from still sees the exposure.
- All sealed sets of one test stage are checked first and recorded together, so a refusal spends nothing.
- One ledger per repository: `ledger.jsonl` beside the main checkout's .git, shared by every git worktree (outside git:
  the nearest ancestor holding a ledger or a pyproject.toml). A fresh clone starts empty: copy the ledger into it.
  WISETRIM_LEDGER points elsewhere, for tests and smoke runs only.
- A confirmatory look that crashed before its result was recorded may run again under the same pre-registration.
"""
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time


def path():
    if os.environ.get("WISETRIM_LEDGER"):
        return os.environ["WISETRIM_LEDGER"]
    try:  # every worktree of one repository shares the ledger beside the main checkout's .git
        common = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], capture_output=True,
                                text=True, check=True, cwd=os.path.dirname(os.path.abspath(__file__))).stdout.strip()
        return os.path.join(os.path.dirname(common), "ledger.jsonl")
    except (OSError, subprocess.CalledProcessError):
        pass
    d = os.path.abspath(os.getcwd())
    while True:
        if any(os.path.exists(os.path.join(d, f)) for f in ("ledger.jsonl", ".git", "pyproject.toml")):
            return os.path.join(d, "ledger.jsonl")
        if os.path.dirname(d) == d:
            return os.path.abspath("ledger.jsonl")
        d = os.path.dirname(d)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha_text(s):
    return hashlib.sha256(s.encode()).hexdigest()


def group_keys(rows):
    return sorted({sha_text(f"{r.get('task_id', '')}:{r['group_id']}")[:12] for r in rows})


def records(kind=None, ledger=None):
    p = ledger or path()
    if not os.path.exists(p):
        return []
    out = []
    for i, ln in enumerate(open(p), 1):
        if ln.strip():
            try:
                out.append(json.loads(ln))
            except json.JSONDecodeError:  # stderr: `registry list` prints records on stdout
                print(f"warning: {p}:{i}: unreadable line skipped (an interrupted write?)", file=sys.stderr, flush=True)
    return [e for e in out if kind is None or e.get("kind") == kind]


def keep_keys(rows, scope):
    return group_keys([{**r, "task_id": f"{scope}:keep:{r.get('task_id', '')}"} for r in rows])


def looks(rows, ledger=None, file_sha=None, scope=None, fields=("groups", "src_groups")):
    """Earlier looks that share a conversation with these rows (older entries carry only the file hash). A sealed set
    is matched against every earlier look's conversations, keep looks' source rows included; a keep set (scope = the
    task reading it) only against earlier keep looks of the same task."""
    keys = set(keep_keys(rows, scope)) | set(group_keys(rows)) if scope else set(group_keys(rows))  # keep: also a source's sealed look
    flds = ("groups",) if scope else fields
    return [e for e in records("test_look", ledger)
            if keys & {k for f in flds for k in e.get(f) or []} or (file_sha and e.get("set_sha") == file_sha)]


def open_tests(sets, artifact_sha, reason=None, prereg=None, ledger=None):
    """Record looks at several sets [(name, rows, file_sha, keep_scope or None)] before scoring: every set is checked
    first, then all are recorded. 'confirmatory' needs no overlapping earlier look and a pre-registration record."""
    sets = [tuple(s) + (None,) * (4 - len(s)) for s in sets]
    p = ledger or path()
    os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    with open(p + ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # check and append as one step: two test runs cannot both look first
        done = {e.get("prereg") for e in records("result", ledger)}
        # a confirmatory look under this same pre-registration and fit that never reached its result (a crash) is not
        # a prior look: the same binding gives the same answer, so running it again selects nothing
        retry = lambda e: prereg and e.get("prereg") == prereg and e.get("artifact_sha") == artifact_sha \
            and e.get("status") == "confirmatory" and prereg not in done
        prior = {name: [e for e in looks(rows, ledger, fs, sc) if not retry(e)] for name, rows, fs, sc in sets}
        hit = [n for n, x in prior.items() if x]
        if hit and not reason:
            raise SystemExit(f"{', '.join(hit)}: earlier look(s) share conversations with these rows (first {prior[hit[0]][0]['time']}); "
                             "nothing was recorded; pass --relook 'reason' to look again as exploratory")
        if prereg is None and not reason:
            raise SystemExit("no pre-registration matches this config, code and fit; run `wisetrim-lab prereg <config>` first, "
                             "or pass --relook 'reason' for an exploratory look")
        out = {}
        for name, rows, fs, sc in sets:  # a set nobody opened before stays confirmatory under a pre-registration
            out[name] = "confirmatory" if not prior[name] and prereg else "exploratory"
            _rec(p, kind="test_look", set=name, set_sha=fs, groups=keep_keys(rows, sc) if sc else group_keys(rows),
                 src_groups=group_keys(rows) if sc else None, keep_scope=sc, n=len(rows), artifact_sha=artifact_sha, reason=reason,
                 status=out[name], n_prior=len(prior[name]), prereg=prereg, ledger_path=os.path.abspath(p))
    return out


def open_test(rows, name, artifact_sha, reason=None, prereg=None, ledger=None, file_sha=None):
    return open_tests([(name, rows, file_sha)], artifact_sha, reason, prereg, ledger)[name]


def backfill(files, ledger=None):
    """Old looks carry only a file hash. For each one whose file is found among `files`, append its conversations, so a
    re-split or subset of an old sealed set is caught too. Returns the number of looks backfilled."""
    p = ledger or path()
    with open(p + ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _backfill(files, ledger, p)


def _backfill(files, ledger, p):
    have = {e.get("backfill_of") for e in records("test_look", ledger)}
    by_sha = {sha(f): f for f in files if os.path.exists(f)}
    n = 0
    for e in records("test_look", ledger):
        e.setdefault("id", sha_text(json.dumps(e, sort_keys=True))[:12])  # entries from before ids: a stable id from the line
        if not e.get("groups") and e.get("set_sha") in by_sha and e["id"] not in have:
            rows = [json.loads(x) for x in open(by_sha[e["set_sha"]]) if x.strip()]
            _rec(p, kind="test_look", set=e.get("set") or os.path.basename(by_sha[e["set_sha"]]), set_sha=e["set_sha"], groups=group_keys(rows),
                 n=len(rows), status="backfill", backfill_of=e["id"])
            n += 1
    return n


def find_prereg(binding, ledger=None):
    """The latest pre-registration whose binding (config, code and fit hashes) matches exactly, else None."""
    hits = [e for e in records("prereg", ledger) if e.get("binding") == binding]
    return hits[-1]["id"] if hits else None


def rec(ledger=None, **kw):
    p = ledger or path()
    os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    with open(p + ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _rec(p, **kw)


def _rec(p, **kw):
    """Append one record; the caller holds the lock."""
    e = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), **kw}
    e["id"] = sha_text(json.dumps(e, sort_keys=True))[:12]
    with open(p, "ab+") as f:
        n = f.seek(0, os.SEEK_END)
        cut = n and (f.seek(n - 1), f.read(1))[1] != b"\n"  # a write that died mid-line: do not glue this record to it
        f.write((b"\n" if cut else b"") + json.dumps(e).encode() + b"\n")
    return e
