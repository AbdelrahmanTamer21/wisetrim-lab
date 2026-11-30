"""Understanding checks that work on any task.

- seen / unseen: is the test utterance (lower-cased, punctuation stripped) also in train? Reported, never primary.
- flips: share of test rows whose prediction changes when the options are reversed or shuffled.
- stability: share of rows whose prediction changes when the history is removed or replaced by another group's
  history. A change-rate only: whether the gold label survives the edit is unknown, so no accuracy is claimed.
"""
import random

from .data import norm


def unseen_mask(train, test):
    seen = {norm(r["utterance"]) for r in train}
    return [norm(r["utterance"]) not in seen for r in test]


def variants(test, seed=0):
    """(no-history copies, swapped-history copies) of the test rows that have a history."""
    with_h = [r for r in test if r.get("history")]
    nohist = [{**r, "id": r["id"] + "<NOHIST>", "history": ""} for r in with_h]
    rng = random.Random(seed)
    donors = [r for r in with_h]
    swap = []
    for r in with_h:
        others = [d for d in rng.sample(donors, min(len(donors), 20)) if d["group_id"] != r["group_id"]]
        if others:
            swap.append({**r, "id": r["id"] + "<SWAP>", "history": others[0]["history"]})
    return nohist, swap


FAR = 0.5
BANDS = ((0.0, 0.4), (0.4, 0.5), (0.5, 0.7), (0.7, 0.999), (0.999, 1.01))


class Novelty:
    """Max cosine (char_wb 2-5 TF-IDF) of a message to any of the seen texts, and that text."""

    def __init__(self, seen_texts):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.tr = sorted({norm(t) for t in seen_texts})
        self.v = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True).fit(self.tr)
        self.M = self.v.transform(self.tr).T

    def __call__(self, texts):
        S = self.v.transform([norm(t) for t in texts]) @ self.M
        return S.max(1).toarray().ravel(), [self.tr[k] for k in S.argmax(1).A.ravel()]


def novelty(train, rows):
    """Wording novelty: per row, the max cosine (char_wb 2-5 TF-IDF) to any training utterance, and that utterance.
    'Far' (< FAR) means little shared wording; the meaning can and should still match a training intent."""
    mx, nn = Novelty([r["utterance"] for r in train])([r["utterance"] for r in rows])
    return {r["id"]: {"cos": round(float(m), 4), "nearest": k} for r, m, k in zip(rows, mx, nn)}


def band_name(lo, hi):
    return "exact" if lo >= 0.999 else f"[{lo:.1f}, {hi:.1f})"


def change_rate(orig, new):
    """orig: {id: pred}; new: {variant id: pred}; variant ids are the original id plus a <TAG> suffix."""
    pairs = [(orig[k.rsplit("<", 1)[0]], v) for k, v in new.items() if k.rsplit("<", 1)[0] in orig]
    return sum(a != b for a, b in pairs) / max(len(pairs), 1), len(pairs)
