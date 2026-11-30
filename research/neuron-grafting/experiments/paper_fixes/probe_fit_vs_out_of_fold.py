"""The Distill-Graft probe as graft.fit builds it (C=0.05, max_iter=400, T=0.35), scored on the rows it is fitted to and
out of fold. Training rows only. Run from the lab root; output of 2026-11-29: probe_fit_vs_out_of_fold.txt."""
import json, glob, warnings
import numpy as np, torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedKFold
warnings.filterwarnings("ignore")

def teacher(Xtr, ytr, Xte):
    mu, sd = Xtr.mean(0), Xtr.std(0).clamp(min=1e-6)
    clf = LogisticRegression(C=0.05, max_iter=400).fit(((Xtr - mu) / sd).numpy(), ytr)
    return clf.classes_, torch.tensor(clf.decision_function(((Xte - mu) / sd).numpy()), dtype=torch.float32)

def report(name, X, y, groups, D=None):
    X = X.float(); y = np.asarray(y)
    cls, lg = teacher(X, y, X)
    pred = cls[lg.argmax(-1).numpy()]
    P = torch.softmax(lg / 0.35, -1); top = P.max(-1).values
    out = {"rows": len(y), "classes": len(cls), "in_sample_acc": float((pred == y).mean()), "relabelled_rows": int((pred != y).sum()),
           "target_top_prob_mean": float(top.mean()), "share_top_prob_over_0.99": float((top > 0.99).float().mean()),
           "share_top_prob_under_0.9": float((top < 0.9).float().mean())}
    folds = GroupKFold(5).split(X, y, groups) if groups is not None else StratifiedKFold(5, shuffle=True, random_state=0).split(X, y)
    hit = np.zeros(len(y), bool)
    for tr, te in folds:
        c, l = teacher(X[tr], y[tr], X[te]); hit[te] = c[l.argmax(-1).numpy()] == y[te]
    out["out_of_fold_acc"] = float(hit.mean()); out["folds"] = "by conversation" if groups is not None else "stratified by label (no conversation ids in this file)"
    if D is not None:
        n = (P @ D.float()[torch.tensor(cls)]).norm(dim=-1)
        out["target_norm_mean_sd"] = [float(n.mean()), float(n.std())]
    print(name, json.dumps(out, indent=1), flush=True)

b = torch.load("research/neuron-grafting/experiments/paper_fixes/qwen35_10k_bundle.pt", map_location="cpu", weights_only=False)
report("public Qwen3.5-0.8B, block 13 (qwen35_10k_bundle.pt)", b["Xb"], b["y_solve"].numpy(), None, b["D13"])
t = torch.load("research/neuron-grafting/experiments/cf_iter/h113/h113_table.pt", map_location="cpu", weights_only=False)
rows = {}
for f in glob.glob("runs/multidogo-airline-ea0936679dd5/train*.jsonl"):
    for ln in open(f):
        r = json.loads(ln); rows[r["id"]] = r
ids = t["ids"]; miss = [i for i in ids if i not in rows]
print("h113 ids found among the run's training rows:", len(ids) - len(miss), "of", len(ids), flush=True)
if not miss:
    labels = sorted({o for r in rows.values() for o in r["options"]})
    y = np.array([labels.index(rows[i]["gold"]) for i in ids]); g = np.array([rows[i]["group_id"] for i in ids])
    report("Decision-0.8B, block 12 (h113_table.pt)", t["X"], y, g, t["D"])
