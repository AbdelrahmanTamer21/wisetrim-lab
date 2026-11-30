"""Rows, splits and option orders.

Row schema (one JSON object per line):
  id         unique string
  group_id   rows that must stay together (a conversation); splits never cut a group
  task_id    which task the row belongs to; the code layer only activates on its own task id
  utterance  the message to classify
  history    optional earlier dialogue (string), shown before the utterance
  lang       optional language tag supplied by the caller (no detector is run)
  instruction  the question asked of the model
  options    list of label names, in the order shown to the model
  descriptions optional {label: text}; shown as "A. label: text"
  gold       the correct label (must be in options)
"""
import hashlib
import json
import random
import re
import unicodedata

REQUIRED = ("id", "group_id", "task_id", "utterance", "instruction", "options", "gold")


def load(path, empty_ok=False):
    rows = [json.loads(line) for line in open(path) if line.strip()]
    for i, r in enumerate(rows):
        validate(r, f"{path}:{i + 1}", empty_ok)
    return rows


def save(path, rows):
    with open(path, "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def validate(r, where="row", empty_ok=False):
    missing = [k for k in REQUIRED if k not in r]
    if missing:
        raise ValueError(f"{where}: missing {missing}")
    if not isinstance(r["utterance"], str) or not (empty_ok or r["utterance"].strip()):
        raise ValueError(f"{where}: utterance must be non-empty text")
    if r["gold"] not in r["options"]:
        raise ValueError(f"{where}: gold {r['gold']!r} not in options")
    if len(set(r["options"])) != len(r["options"]):
        raise ValueError(f"{where}: duplicate options")
    if not 2 <= len(r["options"]) <= 26:
        raise ValueError(f"{where}: {len(r['options'])} options; the choice contract scores letters A-Z, so 2-26")


def state(r, fmt):
    """The text the model sees as the state; fmt has {history} and {utterance}."""
    return fmt.format(history=r["history"], utterance=r["utterance"]) if r.get("history") else r["utterance"]


def _h(s):
    return int(hashlib.sha256(s.encode()).hexdigest()[:12], 16)


def split(rows, fractions, seed):
    """{name: rows} with whole groups per split, assigned by a seeded hash of group_id (stable as data grows)."""
    names, cum, out = list(fractions), [], {k: [] for k in fractions}
    t = 0.0
    for k in names:
        t += fractions[k]; cum.append(t)
    assert abs(t - 1) < 1e-9, "split fractions must sum to 1"
    for r in rows:
        u = (_h(f"{seed}:{r['group_id']}") % 10**9) / 10**9
        out[next(k for k, c in zip(names, cum) if u < c)].append(r)
    return out


def reorder(rows, mode, seed=0):
    """Copies with options reversed ('rev') or shuffled per row ('shuf', seeded by row id)."""
    out = []
    for r in rows:
        o = list(r["options"])
        if mode == "rev":
            o = o[::-1]
        else:
            random.Random(f"{seed}:{r['id']}").shuffle(o)
        out.append({**r, "options": o})
    return out


def history_free(rows):
    """Copies with the history removed (opt-in augmentation; see HARNESS_PLAN.md)."""
    return [{**r, "id": r["id"] + "<NOHIST>", "history": ""} for r in rows if r.get("history")]


def norm(s):
    """Lower-cased, punctuation removed, whitespace collapsed; letters of every script are kept."""
    return " ".join(re.sub(r"[^\w\s]|_", " ", s.lower()).split())


_LOOK = str.maketrans("асеорхуіјѕһАВЕКМНОРСТХοαΑΒΕΟΡΤ", "aceopxyijshABEKMHOPCTXoaABEOPT")  # Cyrillic and Greek look-alikes of Latin
_REPEAT = re.compile(r"(.{4,}?)(?:\s*\1){2,}", re.S)
_WORD = re.compile(r"[^\W\d_]+")


def _all_latin(t):
    return all(unicodedata.name(c, "").startswith("LATIN") for c in t if c.isalpha())


def _unmask(t):
    """Look-alike letters mapped to Latin where they hide Latin text: the whole text when that leaves only Latin
    letters (a lone Cyrillic "а" in an English message), else each word that mixes Latin letters with look-alikes.
    Real Cyrillic or Greek survives, also next to English words (a Russian message naming an "iPhone")."""
    whole = t.translate(_LOOK)
    if re.search("[A-Za-z]", t) and _all_latin(whole):  # no Latin letter at all: "море" is Russian, not a masked "mope"
        return whole
    word = lambda m: m.group(0).translate(_LOOK) if re.search("[A-Za-z]", m.group(0)) and _all_latin(m.group(0).translate(_LOOK)) else m.group(0)
    return _WORD.sub(word, t)


def clean(s):
    """The input cleaner behind `[task] clean = true` (H50): Unicode NFKC, invisible format characters dropped (not the
    zero-width joiners that emoji, Persian and Indic scripts need), look-alike letters mapped to Latin inside words
    that also have Latin letters, and a span repeated three or more times in a row kept once. A text it would empty
    is returned unchanged."""
    t = unicodedata.normalize("NFKC", s)
    t = "".join(ch for ch in t if unicodedata.category(ch) != "Cf" or ch in "\u200c\u200d")
    t = _unmask(t)
    return _REPEAT.sub(r"\1", t) if t.strip() else s


def clean_rows(rows):
    return [{**r, "utterance": clean(r["utterance"]), "history": clean(r.get("history") or "")} for r in rows]


def manifest(splits):
    return {k: {"rows": len(v), "groups": len({r["group_id"] for r in v}),
                "sha256": hashlib.sha256("\n".join(sorted(r["id"] for r in v)).encode()).hexdigest()}
            for k, v in splits.items()}
