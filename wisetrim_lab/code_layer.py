"""The code layer: a logistic probe on frozen residual features, mixed with the model's own option scores.

score(option) = (1 - alpha) * log p_model(option) + alpha * log p_probe(label of option), then / T and renormalised.
alpha = 1 is probe-only. Same family as the research's "+ g * log p_probe" with g = alpha / (1 - alpha), up to a scale T
absorbs. Options are matched to probe classes by label name, so the probe ignores which letter an option got.

The layer is active only for its own task id and exact label set: another task passes through untouched (identical
logits), and the right task with labels the probe never saw is refused rather than guessed.

Defer (optional, needs a [novel] set): a small logistic head that decides, per request, to keep the untouched model's
answer instead of the layer's. Its inputs are both sides' confidence and answer, and how far the message's wording is
from all training text. Company data alone cannot teach it (the model's general reading disagrees with company
conventions there), so it is fitted on dev + novel_dev, out-of-fold for the served-method choice.
"""
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from . import stats
from .understand import FAR, Novelty

DEFER_C, DEFER_P = 1.0, 0.5  # frozen from the airline exploration (V2_PROGRAM H35); not tuned per task


class Refused(ValueError):
    pass


def feats(cap, idx=None):
    h = cap["h"] if idx is None else cap["h"][idx]
    return h.float().flatten(1).numpy()


def logsoftmax(z):
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max(-1, keepdims=True)
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


UNSEEN = -30.0  # intercept for a label with no training row: the probe never picks it, and nothing crashes


def _std(X):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    return mu, sd, (X - mu) / sd


def fit_probe(X, y, groups, Cs, folds=5, seed=0, classes=None):
    """C by group k-fold log loss inside train (never dev; scaling fitted inside each fold), then the final fit on all
    of train. Returns one row of coefficients per class in `classes` (default: the training labels): a two-label
    probe gets two rows (sigmoid as a softmax), and a label with no training row gets a row it never wins."""
    y = np.asarray(y)
    cv = {}
    for C in Cs:
        ll = []
        for tr, te in GroupKFold(n_splits=folds).split(X, y, groups):
            mu, sd, Z = _std(X[tr])
            m = LogisticRegression(C=C, max_iter=3000).fit(Z, y[tr])
            P = m.predict_log_proba((X[te] - mu) / sd); col = {c: i for i, c in enumerate(m.classes_)}
            ll.append(-np.mean([P[i, col[t]] if t in col else UNSEEN for i, t in enumerate(y[te])]))
        cv[C] = float(np.mean(ll))
        print(f"probe C={C:<8g} group-CV log loss {cv[C]:.4f}", flush=True)
    C = min(cv, key=cv.get)
    mu, sd, Z = _std(X)
    m = LogisticRegression(C=C, max_iter=3000).fit(Z, y)
    seen = [str(c) for c in m.classes_]
    coef, b = m.coef_, m.intercept_
    if len(seen) == 2:  # sklearn stores one row for two labels: logit z for the second, so use (-z/2, +z/2)
        coef, b = np.vstack([-coef / 2, coef / 2]), np.array([-b[0] / 2, b[0] / 2])
    classes = [str(c) for c in (classes or seen)]
    assert set(seen) <= set(classes), f"training labels {set(seen) - set(classes)} are not in the task's options"
    W, B = np.zeros((len(classes), X.shape[1])), np.full(len(classes), UNSEEN)
    for i, c in enumerate(seen):
        W[classes.index(c)], B[classes.index(c)] = coef[i], b[i]
    return {"C": C, "cv": cv, "classes": classes, "mean": mu, "scale": sd, "coef": W, "intercept": B}


def probe_logp(P, X):
    return logsoftmax(((X - P["mean"]) / P["scale"]) @ P["coef"].T + P["intercept"])


def mix(model_logits, options, probe_row, classes, alpha, T=1.0):
    """Mixed log-probabilities over this row's options (in its option order)."""
    ix = {c: i for i, c in enumerate(classes)}
    lm = logsoftmax(model_logits)
    lp = np.array([probe_row[ix[o]] for o in options])
    return logsoftmax(((1 - alpha) * lm + alpha * lp) / T)


def predict_all(cap, P, alpha, T=1.0):
    """[(options, logp over options)] for every captured row (layer assumed active: caller checks the gate)."""
    lp = probe_logp(P, feats(cap))
    return [(o, mix(lg, o, row, P["classes"], alpha, T)) for o, lg, row in zip(cap["options"], cap["logits"], lp)]


def preds(scored):
    return [o[int(np.argmax(s))] for o, s in scored]


def pick(cap_dev, P, alphas, min_n, tol_macro, tol_class):
    """Dev-only pick: highest accuracy with macro-F1 >= base - tol_macro and per-class F1 >= base - tol_class for every
    class with dev n >= min_n. Then T by NLL on dev for the picked alpha (unclipped log-probs)."""
    gold = cap_dev["gold"]
    base = preds(predict_all(cap_dev, P, 0.0))
    b_mac, b_cls = stats.macro_f1(gold, base), stats.f1_by_class(gold, base)
    big = [c for c in set(gold) if gold.count(c) >= min_n]
    rows, best = [], None
    for a in alphas:
        p = preds(predict_all(cap_dev, P, a))
        acc, mac, cls = float(np.mean([x == y for x, y in zip(gold, p)])), stats.macro_f1(gold, p), stats.f1_by_class(gold, p)
        worst = min((cls[c] - b_cls[c] for c in big), default=0.0)
        ok = mac >= b_mac - tol_macro and worst >= -tol_class
        rows.append({"alpha": a, "acc": acc, "macro_f1": mac, "worst_class_delta": worst, "ok": ok})
        if ok and (best is None or acc > best["acc"] + 1e-9):
            best = rows[-1]
    best = best or rows[0]
    return best["alpha"], fit_T(predict_all(cap_dev, P, best["alpha"]), gold), rows


def fit_T(scored, gold):
    """The temperature that minimises NLL of [(options, log-scores)] on these rows (unclipped; argmax unchanged)."""
    Ts = np.concatenate([np.arange(0.3, 4.0, 0.05), np.arange(4.0, 40.01, 0.5)])
    nll = [-np.mean([logsoftmax(s / T)[o.index(g)] for (o, s), g in zip(scored, gold)]) for T in Ts]
    return float(Ts[int(np.argmin(nll))])


def artifact(task_id, P, alpha, T, layers):
    t = lambda a: torch.tensor(np.asarray(a, dtype=np.float32))
    return {"task_id": task_id, "classes": P["classes"], "layers": layers, "C": float(P["C"]), "alpha": float(alpha),
            "T": float(T), "mean": t(P["mean"]), "scale": t(P["scale"]), "coef": t(P["coef"]), "intercept": t(P["intercept"])}


def defer_feats(lay, model_logits, cos, classes):
    """Per row: layer and model top probability, wording novelty, far flag, agreement, one-hot of each side's answer."""
    ix, k = {c: i for i, c in enumerate(classes)}, len(classes)
    X = np.zeros((len(lay), 5 + 2 * k))
    for r, ((o, s), lg, c) in enumerate(zip(lay, model_logits, cos)):
        lm = logsoftmax(lg)
        a, b = o[int(np.argmax(s))], o[int(np.argmax(lm))]
        X[r, :5] = np.exp(np.max(s)), np.exp(lm.max()), c, c < FAR, a == b
        X[r, 5 + ix[a]] = X[r, 5 + k + ix[b]] = 1
    return X


def fit_defer(X, y, w):
    """(coef, intercept), or None when no training row would gain from deferring."""
    if y.all() or not y.any():
        return None
    m = LogisticRegression(C=DEFER_C, max_iter=3000).fit(X, y, sample_weight=w)
    return m.coef_[0], float(m.intercept_[0])


def defer_mask(head, X):
    return np.zeros(len(X), bool) if head is None else (X @ head[0] + head[1]) > np.log(DEFER_P / (1 - DEFER_P))


def defer_oof(X, y, w, groups, folds=5, heads=False):
    """Out-of-fold defer decisions, so dev numbers for the defer method are not fitted on themselves. heads=True also
    returns, per row, the head of the fold that held it out (to score variants of the same rows the same way)."""
    out, hs = np.zeros(len(y), bool), [None] * len(y)
    for tr, te in GroupKFold(n_splits=folds).split(X, y, groups):
        h = fit_defer(X[tr], y[tr], w[tr])
        out[te] = defer_mask(h, X[te])
        for i in te:
            hs[i] = h
    return (out, hs) if heads else out


_NOV = {}


def novelty_of(A, utterance):
    key = id(A["seen"])
    if key not in _NOV:
        _NOV.clear(); _NOV[key] = (A["seen"], Novelty(A["seen"]))  # holding the list keeps its id from being reused
    return float(_NOV[key][1]([utterance])[0][0])


def as_probe(A):
    return {k: (A[k].numpy().astype(np.float64) if isinstance(A[k], torch.Tensor) else A[k]) for k in A}


def apply(A, task_id, options, model_logits, h, utterance=None, recipe=None):
    """Serving path for one request. Returns (log-probs over options, active?). It serves the recipe chosen on dev
    (A["served"]): "layer", or "defer", which also needs the request's utterance to measure how far its wording is
    from training. Other served methods (a fusion with a control, a weight edit) are not code-layer recipes."""
    recipe = recipe or A.get("served", "layer")
    if recipe not in ("layer", "defer"):
        raise ValueError(f"served method {recipe!r} is not a code-layer recipe; serve it with its own model or control")
    if task_id != A["task_id"]:
        return np.asarray(model_logits, dtype=np.float64), False  # gate off: the model's own scores, untouched
    if set(options) != set(A["classes"]):
        raise Refused(f"task {task_id!r}: options {sorted(set(options) ^ set(A['classes']))} differ from the trained label set")
    P = as_probe(A)
    row = probe_logp(P, h.float().flatten().numpy()[None])[0]
    out = mix(model_logits, options, row, P["classes"], P["alpha"], P["T"])
    if recipe == "defer":
        if "defer_coef" not in A:
            raise ValueError("recipe 'defer' but this layer has no defer head")
        if utterance is None:
            raise ValueError("this layer has a defer head: pass the request's utterance")
        X = defer_feats([(options, out)], [model_logits], [novelty_of(A, utterance)], P["classes"])
        if defer_mask((P["defer_coef"], float(P["defer_intercept"])), X)[0]:
            return logsoftmax(model_logits), True  # deferred: the untouched model's answer
    return out, True
