"""Equal-data controls: the same training rows (and augmentations) as the code layer, tuned on the same dev set.

- TF-IDF: word 1-2 + char_wb 2-5 n-grams, separately on the utterance and the history, then logistic regression
- e5: multilingual-e5-small mean-pooled embeddings of the utterance and the history, then logistic regression
- sham: the probe refitted on shuffled training labels; must land near chance (a sanity assert, not a baseline)
- router: a cheap input router (does this request belong to the task?), to price the oracle task-id gate
"""
import os

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FunctionTransformer, make_pipeline, make_union

CS = (0.3, 1, 3, 10, 30)


def _utt(rows):
    return [r["utterance"] for r in rows]


def _hist(rows):
    return [r.get("history") or "__nohistory__" for r in rows]  # placeholder keeps single-turn tasks from an empty vocabulary


def _tfidf(C):
    side = lambda f: make_pipeline(FunctionTransformer(f), make_union(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)))
    return make_pipeline(make_union(side(_utt), side(_hist)), LogisticRegression(C=C, max_iter=3000))


def _pick(make, Xtr, ytr, Xdv, ydv, name):
    best = None
    for C in CS:
        m = make(C).fit(Xtr, ytr)
        a = float(np.mean(m.predict(Xdv) == np.array(ydv)))
        print(f"{name} C={C:<4g} dev acc {a:.4f}", flush=True)
        if best is None or a > best[0]:
            best = (a, C, m)
    return {"name": name, "dev_acc": best[0], "C": best[1], "model": best[2]}


def router(pos, neg, own_dev, folds=5, C=1.0):
    """The gates here read the row's task id, an oracle. This prices a real one: TF-IDF on utterance and history (not
    the options or instruction, which name the task outright), logistic regression, threshold 0.5, trained on this
    task's train rows against other tasks' rows. False fires are out of fold by conversation on the other tasks' rows,
    overall and on the fifth most similar to this task's wording (near misses); misses are on this task's dev rows."""
    from . import stats
    gs = sorted({r["group_id"] for r in neg})
    fold = {g: i % folds for i, g in enumerate(gs)}
    fire = np.zeros(len(neg))
    for k in range(min(folds, len(gs))):
        rest = [r for r in neg if fold[r["group_id"]] != k]
        te = [i for i, r in enumerate(neg) if fold[r["group_id"]] == k]
        m = _tfidf(C).fit(pos + rest, [1] * len(pos) + [0] * len(rest))
        fire[te] = m.predict([neg[i] for i in te])
    miss = 1 - _tfidf(C).fit(pos + neg, [1] * len(pos) + [0] * len(neg)).predict(own_dev)
    v = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True).fit(_utt(pos) + _utt(neg))
    sim = (v.transform(_utt(neg)) @ v.transform(_utt(pos)).T).max(1).toarray().ravel()
    near = sim >= np.quantile(sim, 0.8)
    grp = [r["group_id"] for r in neg]
    rate = lambda f, g: stats.boot([1.0] * len(f), list(f), g)  # share of 1s, grouped CI
    return {"false_fire": rate(fire, grp), "false_fire_near": rate(fire[near], [g for g, n in zip(grp, near) if n]),
            "miss": rate(miss, [r["group_id"] for r in own_dev]), "n_other": len(neg), "n_near": int(near.sum())}


def tfidf(train, dev):
    return _pick(_tfidf, train, [r["gold"] for r in train], dev, [r["gold"] for r in dev], "tfidf")


class E5:
    """shortcut: one forward per 64 rows on CPU/MPS, no caching across runs; fine at ~10k rows."""

    def __init__(self, path="intfloat/multilingual-e5-small", device=None, revision=None):
        import transformers
        kw = {"revision": revision} if revision else {}
        self.commit = None  # the exact hub weights, recorded in fit.json and checked at test (a local dir is signed instead)
        if not os.path.isdir(path):  # resolve the commit first and load exactly it (transformers 5 leaves _commit_hash empty)
            from huggingface_hub import hf_hub_download
            self.commit = os.path.basename(os.path.dirname(hf_hub_download(path, "config.json", **kw)))
            kw = {"revision": self.commit}
        self.device = torch.device(device or ("mps" if torch.backends.mps.is_available() else "cpu"))
        self.tok = transformers.AutoTokenizer.from_pretrained(path, **kw)
        self.m = transformers.AutoModel.from_pretrained(path, **kw).to(self.device).eval()

    @torch.inference_mode()
    def embed(self, texts, bs=64):
        uniq = list(dict.fromkeys(texts))  # augmented copies and empty histories repeat: embed each text once
        if len(uniq) < len(texts):
            ix = {t: i for i, t in enumerate(uniq)}
            return self.embed(uniq, bs)[[ix[t] for t in texts]]
        out = []
        for i in range(0, len(texts), bs):
            b = self.tok(["query: " + t for t in texts[i:i + bs]], padding=True, truncation=True, max_length=256, return_tensors="pt").to(self.device)
            h = self.m(**b).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1).float()
            out.append(torch.nn.functional.normalize((h * m).sum(1) / m.sum(1), dim=-1).cpu())
        return torch.cat(out).numpy()

    def features(self, rows):
        return np.concatenate([self.embed(_utt(rows)), self.embed(_hist(rows))], 1)


def e5(train, dev, enc=None):
    enc = enc or E5()
    Xtr, Xdv = enc.features(train), enc.features(dev)
    res = _pick(lambda C: LogisticRegression(C=C, max_iter=3000), Xtr, [r["gold"] for r in train], Xdv, [r["gold"] for r in dev], "e5")
    res["encoder"] = enc
    return res


def predict(ctrl, rows):
    X = ctrl["encoder"].features(rows) if "encoder" in ctrl else rows
    return [str(p) for p in ctrl["model"].predict(X)]


def logp_rows(ctrl, rows):
    """Per row, log-probabilities over that row's options (in its option order), renormalised over the options."""
    X = ctrl["encoder"].features(rows) if "encoder" in ctrl else rows
    lp = ctrl["model"].predict_log_proba(X)
    col = {str(c): i for i, c in enumerate(ctrl["model"].classes_)}
    out = []
    for r, row in zip(rows, lp):
        v = np.array([row[col[o]] if o in col else -30.0 for o in r["options"]])
        out.append(v - np.log(np.exp(v - v.max()).sum()) - v.max())
    return out
