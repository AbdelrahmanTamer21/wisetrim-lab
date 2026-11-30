"""wisetrim-lab diagnose <config>: where the errors come from, on dev captures only (DIAGNOSE.md).

Needs the fit stage. Reads train, dev, dev_rev, dev_shuf and novel_dev captures; never a sealed set. Writes
diagnosis.json in the run directory and prints each error bucket with its label and the rung to start at.

Buckets (each dev or novel_dev row the model or the probe gets wrong):
- readout:          probe right, model wrong                          -> rung 1 (code layer); rung 3 to bake it in
- readout conflict: model right, probe wrong, on far wording           -> rung 1 with a defer head
- probe miss:       model right, probe wrong, on near wording          -> keep alpha below 1
- unresolved:       both wrong. A gap if the layer curve stays flat     -> data ([extra], retrieval) or rung 4-5
- format:           the model's answer flips when only the option order changes -> rung 0 first
A class whose errors split across buckets with none above 60% is labelled mixed; fewer than 5 errors, unknown.
"""
import json
import os

import numpy as np
from sklearn.linear_model import LogisticRegression

from . import code_layer, understand
from .pipeline import _load, has, preds, train_cap

RUNG = {"readout": "rung 1 (code layer); rung 3 if it must live in the weights", "readout conflict": "rung 1 with a defer head ([novel] set)",
        "unresolved": "a gap if the layer curve is flat: data first ([extra] wordings, retrieval), or a donor merge (rung 4) / training (rung 5)", "format": "rung 0 (prompt, descriptions)",
        "probe miss": "keep the model's say in the mix (alpha below 1)", "mixed": "split the class or look at its rows", "unknown": "too few errors to say"}


def layer_curve(ctr, cdv, C, classes):
    """Dev accuracy of a probe on each captured layer alone (same C as the fitted probe)."""
    out = {}
    for j, name in enumerate(ctr["layers"]):
        Xt, Xd = ctr["h"][:, j].float().numpy(), cdv["h"][:, j].float().numpy()
        mu, sd = Xt.mean(0), Xt.std(0) + 1e-6
        lr = LogisticRegression(C=C, max_iter=2000).fit((Xt - mu) / sd, ctr["gold"])
        out[str(name)] = float(np.mean(lr.predict((Xd - mu) / sd) == np.array(cdv["gold"])))
    return out


def buckets(gold, pm, pp, far, flip):
    b = []
    for g, m, p, f, fl in zip(gold, pm, pp, far, flip):
        if m == g and p == g:
            b.append(None)
        elif fl and m != g:
            b.append("format")
        elif p == g:
            b.append("readout")
        elif m == g:
            b.append("readout conflict" if f else "probe miss")  # near wording: the probe's own error; keep alpha below 1
        else:
            b.append("unresolved")
    return b


def label(bs):
    errs = [x for x in bs if x]
    if len(errs) < 5:
        return "unknown", {}
    share = {k: errs.count(k) / len(errs) for k in set(errs)}
    top = max(share, key=share.get)
    return (top if share[top] >= 0.6 else "mixed"), share


def main(cfg, out):
    assert os.path.exists(os.path.join(out, "layer.pt")), "run the fit stage first"
    from . import pipeline
    pipeline.fit_fresh(cfg, out)
    import torch
    A = torch.load(os.path.join(out, "layer.pt"), weights_only=True)
    P = code_layer.as_probe(A)
    F = json.load(open(os.path.join(out, "fit.json")))
    nov = json.load(open(os.path.join(out, "novelty.json")))
    _, ctr, _ = train_cap(cfg, out)
    R = {"layer_curve": layer_curve(ctr, _load(out, "dev")[1], F["C"], P["classes"]), "sets": {}}
    for k in ("dev", "novel_dev"):
        if not has(out, k):
            continue
        _, c = _load(out, k)
        model = [(o, code_layer.logsoftmax(lg)) for o, lg in zip(c["options"], c["logits"])]
        pm, pp = preds(model), preds(code_layer.predict_all(c, P, 1.0))
        flip = [False] * len(pm)
        if k == "dev":
            for v in ("dev_rev", "dev_shuf"):
                if has(out, v):
                    _, cv = _load(out, v)
                    pv = dict(zip(cv["ids"], preds([(o, code_layer.logsoftmax(lg)) for o, lg in zip(cv["options"], cv["logits"])])))
                    flip = [f or pv[i] != a for f, i, a in zip(flip, c["ids"], pm)]
        far = [nov[i]["cos"] < understand.FAR for i in c["ids"]]
        bs = buckets(c["gold"], pm, pp, far, flip)
        gold = np.array(c["gold"])
        S = {"n": len(gold), "model": float(np.mean(np.array(pm) == gold)), "probe": float(np.mean(np.array(pp) == gold)),
             "headroom_either": float(np.mean((np.array(pm) == gold) | (np.array(pp) == gold))), "flip_rate": float(np.mean(flip)),
             "buckets": {b: bs.count(b) for b in set(bs) if b}, "classes": {}}
        for cl in sorted(set(c["gold"]), key=lambda x: -c["gold"].count(x)):
            ix = [i for i, g in enumerate(c["gold"]) if g == cl]
            lab, share = label([bs[i] for i in ix])
            S["classes"][cl] = {"n": len(ix), "model": float(np.mean([pm[i] == cl for i in ix])), "probe": float(np.mean([pp[i] == cl for i in ix])),
                                "errors": sum(1 for i in ix if bs[i]), "label": lab, "share": share, "start_at": RUNG[lab]}
        R["sets"][k] = S
    json.dump(R, open(os.path.join(out, "diagnosis.json"), "w"), indent=1)
    print("layer curve (dev accuracy of a probe on one layer):", ", ".join(f"{k} {v:.3f}" for k, v in R["layer_curve"].items()))
    for k, S in R["sets"].items():
        print(f"\n{k}: n={S['n']} model {S['model']:.3f} probe {S['probe']:.3f} either {S['headroom_either']:.3f} "
              f"option-order flips {S['flip_rate']:.3f} buckets {S['buckets']}")
        for cl, v in S["classes"].items():
            if v["errors"]:
                print(f"  {cl:28s} n={v['n']:5d} model {v['model']:.2f} probe {v['probe']:.2f} errors {v['errors']:4d} "
                      f"{v['label']:16s} -> {v['start_at']}")
    return R
