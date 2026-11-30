"""Group bootstrap, three-way verdicts, endpoint power and per-class scores."""
import math
from collections import defaultdict

import numpy as np


def boot_mean(values, groups, n=2000, seed=0, ci=0.95):
    """Mean of per-item values with a bootstrap over whole groups: (point, lo, hi)."""
    d = defaultdict(lambda: [0.0, 0])
    for x, c in zip(values, groups):
        d[c][0] += float(x)
        d[c][1] += 1
    v = np.array(list(d.values()))
    rng = np.random.RandomState(seed)
    bs = [v[k, 0].sum() / v[k, 1].sum() for k in (rng.randint(0, len(v), len(v)) for _ in range(n))]
    a = 50 * (1 - ci)
    return float(v[:, 0].sum() / v[:, 1].sum()), float(np.percentile(bs, a)), float(np.percentile(bs, 100 - a))


def boot(gold, pred, groups, base=None, n=2000, seed=0, ci=0.95):
    """Accuracy of pred, or paired accuracy delta pred - base, with a bootstrap over whole groups: (point, lo, hi)."""
    # numpy bools do not subtract
    return boot_mean([float(p == g) - (float(base[i] == g) if base is not None else 0.0) for i, (g, p) in enumerate(zip(gold, pred))], groups, n, seed, ci)


def verdict(lo, hi, margin):
    return "PASS" if lo > margin else "FAIL" if hi < margin else "INCONCLUSIVE"


def power(delta, se, margin, z=1.96):
    """Chance that the 95% CI lower bound clears the margin if the true effect is `delta` (normal approximation)."""
    if se <= 0:
        return float(delta > margin)
    return 0.5 * (1 + math.erf(((delta - margin) / se - z) / math.sqrt(2)))


def f1_by_class(gold, pred):
    out = {}
    for c in set(gold):
        tp = sum(g == c and p == c for g, p in zip(gold, pred))
        fp = sum(g != c and p == c for g, p in zip(gold, pred))
        fn = sum(g == c and p != c for g, p in zip(gold, pred))
        out[c] = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    return out


def macro_f1(gold, pred):
    return float(np.mean(list(f1_by_class(gold, pred).values())))


def calibration(gold, scored, bins=10):
    """ECE (equal-width, 10 bins), NLL and Brier from [(options, logp)]."""
    conf, hit, nll, brier = [], [], [], []
    for (o, s), g in zip(scored, gold):
        p = np.exp(s); k = int(np.argmax(p)); y = np.array([x == g for x in o], dtype=float)
        conf.append(p[k]); hit.append(o[k] == g); nll.append(-s[o.index(g)]); brier.append(((p - y) ** 2).sum())
    conf, hit = np.array(conf), np.array(hit)
    b = np.minimum((conf * bins).astype(int), bins - 1)
    ece = sum((b == i).mean() * abs(conf[b == i].mean() - hit[b == i].mean()) for i in range(bins) if (b == i).any())
    return {"ece": float(ece), "nll": float(np.mean(nll)), "brier": float(np.mean(brier))}
