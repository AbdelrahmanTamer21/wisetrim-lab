"""Dev-only comparison (no test, no sealed set is loaded or scored):
  teacher: Distill-Graft with the paper's in-sample teacher, an out-of-fold teacher (5 folds by conversation), and no teacher
  band:    Cascade-Safe with the silence band from noise on E's own rows (paper) against noise on held-out rows
Three seeds each, on the private 0.8B checkpoint at block 12. Result: dev_teacher_and_band.json (2026-11-29).
The band arm ran on an earlier graft.cascade that took band="held_out". That option was removed on this result, so the
arm raises TypeError here and cannot be rerun from this repository."""
import json, os, sys, time, warnings
import numpy as np, torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.abspath(os.path.join(HERE, "../../../.."))
CF, PF, RUN = f"{LAB}/research/neuron-grafting/experiments/cf_iter", f"{LAB}/research/neuron-grafting/experiments/paper_fixes", f"{LAB}/runs/multidogo-airline-ea0936679dd5"
OUT = f"{HERE}/dev_teacher_and_band.json"
sys.path.insert(0, LAB); os.chdir(LAB)
from wisetrim_lab import capture, data, edits, graft, mps_gdn, write


class _Sub:
    def __init__(self, layers): self.layers = layers


def ece(hit, conf, bins=10):
    e = np.minimum((conf * bins).astype(int), bins - 1)
    return float(sum(abs(hit[e == b].mean() - conf[e == b].mean()) * (e == b).mean() for b in range(bins) if (e == b).any()))


def score(model, rows, tail):
    pick, conf = [], []
    for r, lg in zip(rows, tail.logits_all(model)):
        p = torch.softmax(lg.float().cpu(), -1); i = int(p.argmax()); pick.append(r["options"][i]); conf.append(float(p[i]))
    return {"pick": pick, "hit": np.array([p == r["gold"] for p, r in zip(pick, rows)], float), "conf": np.array(conf)}


t0 = time.time()
fmt = "A: {history}\nB: {utterance}"
model = capture.Model(os.environ.get("DECISION_08B", os.path.abspath(os.path.join(LAB, "..", "wisetrim-decision-0.8b", "model"))), None, layers=[12], dtype="bfloat16")
train, dev_all, novel_dev = (data.load(f"{RUN}/{k}.jsonl") for k in ("train", "dev", "novel_dev"))
byid = {r["id"]: r for r in train + dev_all + novel_dev}
labels = sorted(train[0]["options"])
tab = torch.load(f"{CF}/h113/h113_table.pt", map_location="cpu", weights_only=False)
r19 = json.load(open(f"{CF}/h119/h119_rows.json"))
fit_rows = [byid[i] for i in tab["ids"]]
y = torch.tensor([labels.index(r["gold"]) for r in fit_rows]); groups = np.array([r["group_id"] for r in fit_rows])
X, D, Xh = tab["X"].float(), tab["D"].float(), tab["Xh"].float()
Xneg = torch.cat([tab["Xp"].float(), tab["Xo"].float(), tab["Xpo"].float()])
d13 = torch.load(f"{PF}/onejev_D13.pt", map_location="cpu", weights_only=False); D13 = (d13["D13"] if "D13" in d13 else d13["D"]).float()
SETS = {"dev": [byid[i] for i in r19["airline dev"]["ids"]],
        "far_dev": [byid[i] for i in r19["far wordings (CLINC, six shared intents)"]["ids"]],
        "unrelated": data.load(f"{LAB}/runs/skill/unseen_measure.jsonl"),
        "sibling1_dev": data.load(f"{RUN}/retention_0_dev.jsonl"), "sibling2_dev": data.load(f"{RUN}/retention_1_dev.jsonl")}
tails = {k: write.Tail(model, v, fmt, 12) for k, v in SETS.items()}
print(f"tails built {time.time() - t0:.0f}s: " + ", ".join(f"{k} {len(v)}" for k, v in SETS.items()), flush=True)
mps_gdn.install(); mps_gdn.fuse_model(_Sub(model.backbone.layers[14:]))
base = {k: score(model, SETS[k], tails[k]) for k in SETS}
print("untouched: " + ", ".join(f"{k} {base[k]['hit'].mean():.3f}" for k in SETS), flush=True)
mlp12, mlp13 = model.backbone.layers[12].mlp, model.backbone.layers[13].mlp
idx12, _ = graft.unused(mlp12, torch.cat([X[:2000], Xneg[:8000]]), 64)
res = {"untouched": {k: float(base[k]["hit"].mean()) for k in SETS}, "arms": {}}


def measure(obj, arm, sd):
    tmp = f"{HERE}/_dev_tmp.pt"; torch.save(obj, tmp)
    with torch.no_grad(): edits.graft(model, tmp)
    try:
        out = {}
        for k in SETS:
            s = score(model, SETS[k], tails[k])
            out[k] = {"acc": float(s["hit"].mean()), "changed": float(np.mean([a != b for a, b in zip(s["pick"], base[k]["pick"])])),
                      "right_to_wrong": float(((base[k]["hit"] == 1) & (s["hit"] == 0)).mean()), "ece": ece(s["hit"], s["conf"])}
    finally:
        with torch.no_grad(): edits.ungraft(model, tmp)
        os.remove(tmp)
    res["arms"].setdefault(arm, {})[f"seed_{sd}"] = out
    json.dump(res, open(OUT, "w"), indent=1)
    print(f"  [{arm} s{sd}] dev {out['dev']['acc']:.4f} far {out['far_dev']['acc']:.4f} unrelated changed {out['unrelated']['changed']:.4f} "
          f"sib1 {out['sibling1_dev']['acc']:.4f} sib2 {out['sibling2_dev']['acc']:.4f} dev ece {out['dev']['ece']:.3f} ({time.time() - t0:.0f}s)", flush=True)


def pack(G, U, Dn):
    return {"block": 12, "neurons": idx12, "gate": G, "up": U, "down": Dn, "was": edits.rows_sha(mlp12, idx12),
            "old": [mlp12.gate_proj.weight[idx12].detach().cpu().clone(), mlp12.up_proj.weight[idx12].detach().cpu().clone(),
                    mlp12.down_proj.weight[:, idx12].detach().cpu().clone()]}


# the out-of-fold teacher: the same probe as graft.fit builds (C=0.05, 400 iterations), read on rows it was not fitted to
lg = torch.zeros(len(y), len(labels))
for tr, te in GroupKFold(5).split(X, y, groups):
    mu, sd_ = X[tr].mean(0), X[tr].std(0).clamp(min=1e-6)
    clf = LogisticRegression(C=0.05, max_iter=400).fit(((X[tr] - mu) / sd_).numpy(), y[tr].numpy())
    lg[torch.tensor(te)[:, None], torch.tensor(clf.classes_)[None, :]] = torch.tensor(clf.decision_function(((X[te] - mu) / sd_).numpy()), dtype=torch.float32)
V_oof, y_oof = torch.softmax(lg / 0.35, -1) @ D, lg.argmax(-1)
print(f"out-of-fold teacher: {float((y_oof == y).float().mean()):.4f} right, {int((y_oof != y).sum())} rows relabelled ({time.time() - t0:.0f}s)", flush=True)
kw = dict(lam=10.0, steps=3000, device=model.device, batch=4096, wd=1e-2, gate_reg=0.05, bias_init=1.0, subspace=D, loss="ce", log=lambda _: None)
for sd in (0, 1, 2):
    measure(pack(*graft.fit(X, D[y], Xneg, 64, labels_y=y, distill=True, distill_temp=0.35, distill_C=0.05, seed=sd, **kw)), "teacher_in_sample (paper)", sd)
    measure(pack(*graft.fit(X, V_oof, Xneg, 64, labels_y=y_oof, distill=False, seed=sd, **kw)), "teacher_out_of_fold", sd)
    measure(pack(*graft.fit(X, V_oof, Xneg, 64, labels_y=y, distill=False, seed=sd, **kw)), "teacher_out_of_fold_gold_labels", sd)
    measure(pack(*graft.fit(X, D[y], Xneg, 64, labels_y=y, distill=False, seed=sd, **kw)), "no_teacher", sd)

fit_ids = set(tab["ids"]); held_tr = [r for r in train if r["id"] not in fit_ids][:300]
pool_p = data.load(f"{LAB}/runs/skill/pool2_rows.jsonl")
sn_a, sn_o = graft.inputs(model, held_tr[:200] + pool_p[:200], fmt, mlp13, others=4)
seen_next = torch.cat([sn_a, sn_o])
for sd in (0, 1, 2):
    for band in ("fitted", "held_out"):
        logs = []
        obj = graft.cascade(model, fmt, labels, X, y, Xneg, Xh, D13, 12, seen_next, held_tr[:32], theta=2.0, alpha_g=3.5, C=0.02, rho=0.04,
                            rho_g=0.20, tau=0.10, dose=1.08, n_dec=128, steps=3000, cancel_scratch=True, seed=sd, log=logs.append, band=band)
        print("   " + next(l for l in logs if "Z_emp" in l), flush=True)
        measure(obj, f"cascade_safe_band_{band}" + (" (paper)" if band == "fitted" else ""), sd)
print(f"DONE {time.time() - t0:.0f}s -> {OUT}", flush=True)
