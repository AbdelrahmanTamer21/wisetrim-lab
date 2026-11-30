"""wisetrim-lab graft <config>: a labelling skill the model lacks, as a few gated neurons pasted over unused ones.

    [write]                    # shared with `write`: block, n, per_label, passes, cap, protect, max_tokens
    block = 12
    n = 10000
    protect = ["data/unrelated.jsonl"]

    [graft]
    neurons = 64               # 16 did as well as 256 on 11 labels (H81)
    lam = 10.0                 # weight of "stay silent" at other tasks' answers and at every other position
    steps = 3000
    balance = "rows"           # or "tasks" / "clusters": how the "stay silent" weight is shared over the protected rows
    text = "data/prose.txt"    # ordinary paragraphs, one per line: the graft must stay silent on them too
    noise = 0.1                # jitter of the task rows while fitting, as a share of the input size (default 0)
    solo = 0.0                 # above 0: every unit must be silent by itself on the silent rows
    batch = 4096               # each fit step reads this many stay-silent rows, drawn afresh (default: all of them).
                               # 64 neurons on 3,000 rows: 147 s -> 45 s, right label 0.883 -> 0.870 (one seed)
    repair = true              # the other neurons make up, in closed form, for the ones given up (default false)
    keep = false               # true: learn a change to the least-used neurons instead of overwriting them
    questions = ["Which intent best matches the customer's latest message?"]   # other wordings you will serve
    descriptions = [{ bookflight = "the customer wants to book a flight" }]   # other option descriptions you will serve
    update = "runs/x/graft.pt"      # more rows are in: refit this graft's own neurons from where they stand (default 1000
                               # steps); saved beside it as graft_v2.pt, then graft_v3.pt, ...

`write` adds a linear map to an MLP matrix, so it adds something at every position of every prompt and is only kept
small elsewhere by the solve. A neuron is a gate: it can be shut everywhere except where its detector fires. Steps:
  1. What to write: the label vectors of `write` (gradient descent on `per_label` rows per label).
  2. The detector: a small network of N units of the MLP's own form, silu(g.x) * (u.x) with output column d, fitted on
     stored activations x (the MLP's input) to give the row's label vector at the task's answer position and zero at
     other tasks' answer positions and at other positions. The model is not in the loop and none of its weights train.
  3. The paste: the N units replace the N neurons of that MLP with the least output energy.
What the model is asked is kept: every prompt's MLP input goes to graft_table_b<block>.pt in the run dir, each pass stops at the
grafted block, and the label vectors are stored beside them. A second run with other [graft] settings makes no forward
pass; one with more rows passes only the new prompts. The last line printed says where the time went.
`update`: the earlier graft's label vectors, neurons and "what was there before" are taken from its file, so the model
at hand may be the untouched one or the one that carries that graft, and the new file pastes over either.
`edits.ungraft` takes a graft out again, bit for bit.
Measured (H113, airline skill, 1,000 then 3,000 then 10,000 rows): starting from the earlier neurons matched a fit from
scratch on the task (0.865 against 0.863, 0.873 against 0.878) in a third of the fit time and lost slightly fewer
answers that were right before; `restart = true` fits the same neurons from scratch (2 points more on two unseen
prompt formats at 10,000 rows, within the spread between fits). Keep the earlier rows in: an update on the new rows
alone was 2.8 points lower when the new batch was twice the old one. Do not update without new labelled rows: 1,000
more steps on the same rows cost 6.5 points, and rows labelled by the grafted model itself added nothing.
A row may carry "subject" (a name in its text; or "at", a position from the end of its prompt): the graft then fires at
the name's last token, which is how a fact about a name is written where the name is read. Use an early block
(`[write] block = 4` on a 24-block model) and give it many look-alike names in `protect` (H82: 48 made-up facts,
0.21 -> 0.995 on wordings it never saw; 400 look-alike names took changed answers on unseen names from 18% to 3%).
`text`, `noise`, `repair`, `solo` (H86, 100 made-up facts for free-text answers on the public 0.8B base, 128 neurons):
without `text` the graft's drift on held-out prose was KL 0.030 (same likeliest token 91.9%); with it 0.0015 (97.5%),
level with removing the same neurons and writing nothing, for 3 to 5 facts of recall. `noise` 0.1 took "within
tolerance in an unseen sentence" from 0.93 to 0.97. `repair` cut the removed neurons' own drift by 15%, not more.
`solo` lowered recall and did not help on prose there; try it when the silent rows are few.
`keep` (H87, same run): the neurons keep their old work where the graft is silent, but the fit is harder: drift on prose
KL 0.0022 against 0.0015 for overwriting and 0.0013 for zeroing them, 77 screen facts against 80. Try it when the
least-used neurons still carry real work (a narrow MLP, or many neurons needed) and you can afford more fit steps.
`balance`: on our pool (36 task families of similar size) equal rows did best (9.6% of left-out families' rows over a
tenth of a label vector, against 10.3% for clusters and 11.9% for tasks, H83); try "tasks" or "clusters" when a few
big tasks dominate the protected rows. `wisetrim-lab explore` measures the variants side by side.
Writes graft.pt for `wisetrim_lab.edits:graft` and prints the [search] block. Needs an MLP of the gated form
(gate_proj, up_proj, down_proj, no biases) and one fixed label set.

Fit it on every prompt format you will serve (`questions`, `descriptions`; a row may also carry "ids", its prompt as
your serving code tokenises it). Measured (H81, 0.8B general model, airline intents 0.50): fitted on one format,
0.86 on that format and +1 to +3 points on a reworded question; fitted on four formats, 0.81-0.84 on those four,
+13 on a format it never saw, and five test sets of other tasks within 0.6 points with at most 1% of answers
changed (the linear write: 0.72, up to 2.5% changed). 64 neurons are 0.026% of the weights.
"""
import hashlib
import inspect
import json
import os
import random
import time

import torch
import torch.nn.functional as F

from . import capture as cap_mod
from . import data, write


def formats(gc):
    """Every (question, descriptions) the fit rows are spread over; (None, None) is the row as it stands."""
    return [(q, d) for q in [None] + gc.get("questions", []) for d in [None] + gc.get("descriptions", [])]


def reword(r, f):
    if "ids" in r or f == (None, None):
        return r
    return {**r, "instruction": f[0] or r["instruction"], "descriptions": f[1] or r.get("descriptions")}


def inputs(model, rows, fmt, mlp, others=4, seed=0):
    """The MLP's input at each row's written position (the answer position unless the row carries "at") [rows, hidden],
    and at `others` random other positions per row. Each pass stops at this MLP (`write.reach_batch`)."""
    rng, X, Xo = random.Random(seed), [], []
    xs = write.reach_batch(model, rows, fmt, mlp)
    for r, x in zip(rows, xs):
        at = len(x) + write._at(model, r, fmt)
        X.append(x[at])
        Xo.append(x[rng.sample([i for i in range(len(x)) if i != at], min(others, len(x) - 1))])
    return torch.stack(X), torch.cat(Xo)


def prose(model, path, mlp, most=128, limit=150):
    """The MLP's input at every position of ordinary text: one paragraph per line of `path`, the first `limit`
    paragraphs, `most` tokens each. Rows the graft must stay silent on that no task prompt looks like."""
    with open(path) as fh:
        lines = [ln.strip() for ln in fh if ln.strip()][:limit]
    rows = [{"ids": model.tok.encode(ln, add_special_tokens=False)[:most], "options": []} for ln in lines]
    return torch.cat(write.reach_batch(model, rows, None, mlp))


def _sha(*parts):
    return hashlib.sha256(repr(parts).encode()).hexdigest()[:16]


def _code_lines(obj):
    return "\n".join(ln.rstrip() for ln in inspect.getsource(obj).splitlines() if ln.strip() and not ln.strip().startswith("#"))


class Table:
    """What `graft` and `explore` read from the model at one block, kept in the run dir: the MLP's input for every prompt it
    has passed (found again by a hash of the prompt's tokens), and whatever else costs passes (`once`: the label
    vectors, the prose rows). A second run with other [graft] settings makes no forward pass, and one with more rows
    passes only the new prompts. Dropped when `key` (the model's files, the block) or the reading code changes."""
    def __init__(self, model, mlp, fmt, path, key):
        self.model, self.mlp, self.fmt, self.path, self.new = model, mlp, fmt, path, 0
        key = _sha(key, cap_mod.code_sha(), _code_lines(write._ids), _code_lines(write._at), _code_lines(write.reach),
                   _code_lines(inputs), _code_lines(prose))
        T = torch.load(path, weights_only=True) if os.path.exists(path) else {}
        self.T = T if T.get("key") == key else {"key": key, "sha": [], "X": None, "Xo": None, "kept": {}}
        self.at = {s: i for i, s in enumerate(self.T["sha"])}

    def inputs(self, rows, others=4):
        """`inputs` for these rows, passing only the prompts not in the table yet."""
        sha = [_sha(write._ids(self.model, r, self.fmt), r.get("at"), r.get("subject")) for r in rows]
        new = {s: r for s, r in zip(sha, rows) if s not in self.at}
        if new:
            X, Xo = inputs(self.model, list(new.values()), self.fmt, self.mlp, others)
            assert len(Xo) == others * len(X), f"a prompt is shorter than {others + 1} tokens"
            dt = self.mlp.down_proj.weight.dtype  # the model's own precision: the stored inputs are the ones it computed
            for k, v in (("X", X.to(dt)), ("Xo", Xo.view(len(X), others, -1).to(dt))):
                self.T[k] = v if self.T[k] is None else torch.cat([self.T[k], v])
            for s in new:
                self.at[s] = len(self.at)
            self.T["sha"] += list(new)
            self.new += len(new)
            torch.save(self.T, self.path)
        sel = torch.tensor([self.at[s] for s in sha], dtype=torch.long)
        return self.T["X"][sel].float(), self.T["Xo"][sel].flatten(0, 1).float()

    def once(self, name, key, make):
        """`make()`, or its stored value when `key` is the one it was made under."""
        if self.T["kept"].get(name, {}).get("key") != key:
            self.T["kept"][name] = {"key": key, "value": make()}
            torch.save(self.T, self.path)
        return self.T["kept"][name]["value"]


def net(X, G, U, Dn):
    return (F.silu(X @ G.T) * (X @ U.T)) @ Dn.T


def weights(X, rows, how, k=200):
    """A weight per protected answer row, mean 1. "rows": all equal. "tasks": every task family counts the same, however
    many rows it has. "clusters": every region of activation space (k-means on X) counts the same; needs no family names."""
    if how == "rows" or not len(X):
        return torch.ones(len(X))
    assert how in ("tasks", "clusters"), f"[graft] balance must be rows, tasks or clusters, not {how!r}"
    if how == "tasks":
        names = sorted({r["task_id"] for r in rows})
        lab = torch.tensor([names.index(r["task_id"]) for r in rows])
    else:
        C = X[torch.randperm(len(X), generator=torch.Generator().manual_seed(0))[:k]].clone()
        for _ in range(25):  # plain Lloyd: instant at a few thousand rows (e-means is the tool at billions)
            lab = torch.cdist(X, C).argmin(1)
            for j in lab.unique():
                C[j] = X[lab == j].mean(0)
    w = 1 / torch.bincount(lab)[lab].float()
    return w / w.mean()


def _length_dir(Xall, ridge=1e-3):
    """Closed-form direction `wn` on CPU such that `wn . x ~ 1` across `Xall` (virtual bias for bias-free SwiGLU)."""
    sub = Xall[::max(1, len(Xall) // 8192)].double().cpu()
    C = sub.T @ sub / max(len(sub), 1)
    rhs = sub.mean(0)
    wn = torch.linalg.solve(C + ridge * C.diagonal().mean().clamp(min=1e-8) * torch.eye(C.shape[0], dtype=torch.float64), rhs)
    return wn.float()


def fit(X, V, Xneg, n, lam, steps=3000, seed=0, device="cpu", log=print, w=None, solo=0.0, noise=0.0, keep=None,
        start=None, have=None, batch=None, wd=0.0, gate_reg=0.0, bias_init=0.0, subspace=None, loss="mse",
        labels_y=None, val=None, pos_w=None, hard_neg=0.0, distill=False, distill_temp=0.35, distill_C=0.05):
    """(gate [n, hidden], up [n, hidden], down [hidden, n]): net(X) = V on the task's rows, 0 on Xneg (`w`: a weight
    per Xneg row).
    Optional upgrades (all save to the exact native SwiGLU format):
      wd         AdamW weight decay on (G, U) to prevent memorizing prompt phrasing and reduce OOD drop.
      gate_reg   Direct penalty on positive gate pre-activations F.relu(Xb @ G.T)^2 on Xneg (shuts individual gates).
      bias_init  Initial offset `-bias_init * wn` on G (wn.x ~ 1 on the fitted rows): every gate starts about one unit
                 lower, on task and silent rows alike. It does not shut them.
      subspace   [K, hidden] label-vector basis D: factors Dn = Q @ C inside span(D) so zero orthogonal noise leaks.
      loss       "mse" (default) or "ce" (cross-entropy + norm control in span(D); requires `subspace` and `labels_y`).
      val        (Xh, Vh) or (Xh, Vh, yh, D): periodic held-out early stopping (restores best step).
      pos_w      Optional per-row positive weights (e.g. inverse class frequency for imbalanced tasks).
      hard_neg   Fraction (0..0.8) of each negative batch oversampled from the highest-firing negative outliers.
      distill    If True (with `subspace` and `labels_y`), fits a convex L2 linear probe on (X, labels_y) and uses
                 `softmax(lg_probe / distill_temp) @ D` as targets and the probe's own answers as labels. The probe is
                 read on the rows it was fitted to, so at the default temperature the targets are close to one-hot and
                 its mistakes become labels (10k airline rows: 96.9% there against 90.2% out of fold, 313 rows
                 relabelled); the log line gives both counts for a fit."""
    if distill and labels_y is not None and subspace is not None and len(X) >= 4:
        import numpy as np
        from sklearn.linear_model import LogisticRegression
        mu_p = X.float().mean(0)
        sd_p = X.float().std(0).clamp(min=1e-6)
        yn_p = labels_y.cpu().numpy() if torch.is_tensor(labels_y) else np.asarray(labels_y)
        if len(np.unique(yn_p)) >= 2:
            clf_p = LogisticRegression(C=float(distill_C), max_iter=400).fit(((X.float() - mu_p) / sd_p).numpy(), yn_p)
            lg_p = torch.tensor(clf_p.decision_function(((X.float() - mu_p) / sd_p).numpy()), dtype=torch.float32)
            if lg_p.ndim == 1:
                lg_p = torch.stack([-lg_p, lg_p], dim=-1)
            cls_idx = torch.tensor(clf_p.classes_, dtype=torch.long)
            V = torch.softmax(lg_p / float(distill_temp), dim=-1) @ subspace.detach().float().cpu()[cls_idx]
            new_y = cls_idx[lg_p.argmax(-1)]
            log(f"distill teacher: right on {float((new_y.numpy() == yn_p).mean()):.1%} of the {len(yn_p)} rows it was fitted to "
                f"(not a held-out figure); {int((new_y.numpy() != yn_p).sum())} rows take its label instead of their own")
            labels_y = new_y
    s, vn = float(X.pow(2).mean().sqrt()), float(V.norm(dim=-1).mean())  # the fit sees inputs of unit size
    dev = torch.device(device)
    # Auto-minibatch large stay-silent sets (>8192 rows) unless batch=0 or WISETRIM_FULL_BATCH=1: ~8-10x faster on MPS.
    if batch is None and len(Xneg) > 8192 and os.environ.get("WISETRIM_FULL_BATCH") != "1":
        eff_batch = 4096
    else:
        eff_batch = batch or None
    low_mem_xn = eff_batch is not None and dev.type in ("mps", "cuda") and len(Xneg) > 8192
    Xp = (X / s).to(dev)
    Xn = (Xneg / s).to(dev, dtype=torch.bfloat16 if low_mem_xn else torch.float32)
    Vd = V.to(dev)
    pw = (pos_w / pos_w.mean()).to(dev) if pos_w is not None else None
    gen = torch.Generator().manual_seed(seed)
    rand = lambda *shape, scale: (torch.randn(*shape, generator=gen) * scale).to(dev).requires_grad_()
    G, U = (rand(n, X.shape[1], scale=X.shape[1] ** -0.5) for _ in range(2))
    if bias_init and start is None and keep is None:
        wn = _length_dir(torch.cat([X, Xneg[:8192]]) / s if len(Xneg) else X / s).to(dev)
        with torch.no_grad():
            G.sub_(float(bias_init) * wn[None, :])
    Q, D_d, yd = None, None, None
    if subspace is not None and keep is None and start is None:
        D_d = subspace.float().to(dev)
        # Orthonormal basis Q [hidden, r] spanning the label vectors D (QR on CPU for MPS compatibility).
        Q_cpu, _ = torch.linalg.qr(subspace.float().cpu().T, mode="reduced")
        Q = Q_cpu.to(dev)
        C = rand(Q.shape[1], n, scale=vn / n ** 0.5 / 30)
        Dn_param = C
    else:
        Dn_param = rand(X.shape[1], n, scale=vn / n ** 0.5 / 30)
    if loss == "ce":
        assert subspace is not None and labels_y is not None, "loss='ce' requires subspace=D and labels_y"
        D_d = subspace.float().to(dev)
        yd = labels_y.long().to(dev)
        D_unit = F.normalize(D_d, dim=-1)
    old = lambda x: 0.0
    if start is not None:
        assert len(start[0]) == n and keep is None, "start: the earlier fit's own neurons, and not together with keep"
        G, U, Dn_param = ((k.float() * f).to(dev).clone().requires_grad_() for k, f in zip(start, (s, s, 1.0)))
    Hp, Hn = (h.float().to(dev) for h in have) if have is not None else (0.0, 0.0)
    if keep is not None:
        G0, U0, D0 = ((k.float() * f).to(dev) for k, f in zip(keep, (s, s, 1.0)))
        G, U, Dn_param = (k.clone().requires_grad_() for k in (G0, U0, D0))
        old = lambda x: net(x, G0, U0, D0)  # what these neurons wrote before: the target everywhere the graft is silent
    w = (torch.ones(len(Xn)) if w is None else w / w.mean()).to(dev)
    dgen = torch.Generator(device=dev).manual_seed(seed)
    if wd:
        opt = torch.optim.AdamW([{"params": [G, U], "weight_decay": float(wd)}, {"params": [Dn_param], "weight_decay": 0.0}], lr=3e-3)
    else:
        opt = torch.optim.Adam([G, U, Dn_param], lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    pos_batch = min(2048, eff_batch) if eff_batch and len(Xp) > 4096 else None
    best_score, best_state = None, None
    val_x, val_v, val_y, val_D = (None, None, None, None)
    if val is not None:
        val_x = (val[0] / s).to(dev)
        val_v = val[1].to(dev)
        if len(val) >= 4:
            val_y, val_D = val[2].long().to(dev), val[3].float().to(dev)
    hard_idx = None
    hn_frac = min(max(float(hard_neg), 0.0), 0.8) if len(Xn) > 256 else 0.0
    hn_warmup = max(200, steps // 5)
    for step in range(steps):
        if hn_frac > 0 and step >= hn_warmup and (step - hn_warmup) % 250 == 0:
            # Fast chunked outlier scan over Xneg to oversample false-fire tail (top 10%).
            with torch.inference_mode():
                Dn_s = (Q @ Dn_param) if Q is not None else Dn_param
                scores_n = torch.empty(len(Xn), device=dev, dtype=torch.float32)
                for off in range(0, len(Xn), 8192):
                    xc = Xn[off:off + 8192].float() if low_mem_xn else Xn[off:off + 8192]
                    hc = Hn[off:off + 8192] if torch.is_tensor(Hn) else Hn
                    scores_n[off:off + len(xc)] = w[off:off + len(xc)] * (net(xc, G, U, Dn_s) - old(xc) + hc).pow(2).sum(-1)
                k_hard = max(256, len(Xn) // 10)
                hard_idx = torch.topk(scores_n, min(k_hard, len(Xn))).indices
        opt.zero_grad(set_to_none=True)
        Dn_eff = (Q @ Dn_param) if Q is not None else Dn_param
        ip = torch.randint(len(Xp), (pos_batch,), generator=dgen, device=dev) if pos_batch else slice(None)
        Xpb = Xp[ip]
        Vdb = Vd[ip]
        Hpb = Hp[ip] if torch.is_tensor(Hp) else Hp
        Xin = Xpb + noise * torch.randn(Xpb.shape, generator=dgen, device=dev) if noise else Xpb  # drawn on the device: on the CPU it was most of a fit's time
        pred = net(Xin, G, U, Dn_eff) - old(Xin) + Hpb
        if loss == "ce":
            # Hybrid MSE + cross-entropy in label-vector space: keeps the exact D[gold] residual vector needed by
            # downstream blocks (including its shared component) while sharpening inter-class decision margins.
            err2 = (pred - Vdb).pow(2).sum(-1) / (vn ** 2)
            logits_k = (pred @ D_unit.T) / (vn * 0.25)
            ce_per = F.cross_entropy(logits_k, yd[ip], reduction="none")
            a_per = err2 + 0.25 * ce_per
            a = (pw[ip] * a_per).mean() if pw is not None else a_per.mean()
        else:
            err2 = (pred - Vdb).pow(2).sum(-1) / (vn ** 2)
            a = (pw[ip] * err2).mean() if pw is not None else err2.mean()
        b = torch.zeros((), device=dev)
        if len(Xn):
            if eff_batch and eff_batch < len(Xn):
                if hard_idx is not None and hn_frac > 0:
                    nh = int(round(eff_batch * hn_frac))
                    nu = eff_batch - nh
                    j_u = torch.randint(len(Xn), (nu,), generator=dgen, device=dev)
                    j_h = hard_idx[torch.randint(len(hard_idx), (nh,), generator=dgen, device=dev)]
                    j = torch.cat([j_u, j_h])
                else:
                    j = torch.randint(len(Xn), (eff_batch,), generator=dgen, device=dev)
            else:
                j = slice(None)
            Xb = Xn[j].float() if low_mem_xn else Xn[j]
            Hb = Hn[j] if torch.is_tensor(Hn) else Hn
            g_pre = Xb @ G.T
            An = F.silu(g_pre) * (Xb @ U.T)  # each unit's firing on the rows it must ignore
            sil_term = (An @ Dn_eff.T - old(Xb) + Hb).pow(2).sum(-1)
            if solo:
                sil_term = sil_term + solo * (An.pow(2) @ Dn_eff.pow(2).sum(0))
            b = (w[j] * sil_term).mean() / (vn ** 2)
            if gate_reg:
                b = b + float(gate_reg) * (w[j] * F.relu(g_pre).pow(2).mean(-1)).mean()
        (a + lam * b).backward()
        opt.step(); sched.step()
        if val_x is not None and (step % 250 == 249 or step == steps - 1):
            with torch.inference_mode():
                Dn_v = (Q @ Dn_param) if Q is not None else Dn_param
                vp = net(val_x, G, U, Dn_v) - old(val_x)
                if val_y is not None:
                    sc = float(((vp @ val_D.T).argmax(-1) == val_y).float().mean()) - 0.1 * float((vp - val_v).pow(2).sum(-1).mean() / (vn ** 2))
                else:
                    sc = -float((vp - val_v).pow(2).sum(-1).mean() / (vn ** 2))
                if best_score is None or sc > best_score:
                    best_score = sc
                    best_state = (G.detach().clone(), U.detach().clone(), Dn_v.detach().clone())
        if step % 500 == 499:
            log(f"graft fit, step {step + 1}/{steps}: task error {float(a.detach()):.4f}, elsewhere {float(b.detach()):.5f}")
    if best_state is not None:
        G_out, U_out, Dn_out = best_state
    else:
        G_out, U_out = G.detach(), U.detach()
        Dn_out = (Q @ Dn_param).detach() if Q is not None else Dn_param.detach()
    return G_out.cpu() / s, U_out.cpu() / s, Dn_out.cpu()


def _clone_tree(x):
    if isinstance(x, torch.Tensor):
        return x.clone()
    if isinstance(x, (tuple, list)):
        return type(x)(_clone_tree(v) for v in x)
    return {k: _clone_tree(v) for k, v in x.items()} if isinstance(x, dict) else x


def polish(model, rows, fmt, block, labels, G, U, Dn, Xneg, orig=None, w=None, lam=10.0, epochs=2, batch=8, lr=2e-3,
           wd=0.0, gate_reg=0.05, subspace=None, max_rows=512, seed=0, freeze_gates=True, anchor=1.0,
           label_smoothing=0.05, max_norm_ratio=1.35, val_frac=0.2, protect_rows=None, kl_weight=2.0,
           mode="subspace", log=print):
    """Anti-overfitting tail-logit calibration for a fitted graft (blocks `block..end`, prefix cached under inference_mode).
    Fixes all five causes of polish overfitting/regression:
      1. Proportional sampling (preserves real class priors instead of forcing uniform label counts).
      2. Frozen detector gates (`freeze_gates=True`) + optional `mode="scale"` (only K steering-vector scales) or
         `mode="subspace"` (K x n subspace coefficients C inside span(D)) with proximal L2 anchor to `Dn_init` and
         hard Frobenius norm cap (`max_norm_ratio`).
      3. Label smoothing (`label_smoothing=0.05`) to prevent logit norm blowup.
      4. Optional logit-space KL protection (`protect_rows`, `kl_weight`) anchoring untouched outputs on unrelated tasks.
      5. Conversation-disjoint validation split (`val_frac=0.2`) with automatic rollback if val NLL does not improve,
         plus gradient checkpointing on `tail_layers[1:]` to prevent MPS OOM."""
    from torch.utils.checkpoint import checkpoint as grad_ckpt

    if epochs <= 0 or not rows:
        return G, U, Dn
    dev = model.device
    rng = random.Random(seed)

    # 1. Proportional sampling (preserves real class priors) split conversation-disjointly into train / val.
    pool = rows[:]
    rng.shuffle(pool)
    pick_rows = pool[:max_rows]
    groups = sorted({r.get("group_id", r.get("id", i)) for i, r in enumerate(pick_rows)})
    rng.shuffle(groups)
    n_val_g = max(1, int(round(len(groups) * float(val_frac)))) if val_frac > 0 and len(groups) >= 5 else 0
    val_g = set(groups[:n_val_g])
    tr_idx = [i for i, r in enumerate(pick_rows) if r.get("group_id", r.get("id", i)) not in val_g]
    va_idx = [i for i, r in enumerate(pick_rows) if r.get("group_id", r.get("id", i)) in val_g]
    if not tr_idx:
        tr_idx, va_idx = list(range(len(pick_rows))), []

    # 2. Capture states entering `block` ONCE under inference_mode (Metal GDN kernel, zero autograd).
    bb_layers = model.backbone.layers
    tail_layers = list(bb_layers[block:])

    def _capture_states(row_list):
        captured = []

        def stop(m, args, kwargs):
            captured.append(write._to((args, kwargs), "cpu"))
            raise write._Stop

        hk = bb_layers[block].register_forward_pre_hook(stop, with_kwargs=True)
        try:
            for r in row_list:
                try:
                    with torch.inference_mode():
                        write._logits(model, r, fmt)
                except write._Stop:
                    pass
        finally:
            hk.remove()
        return captured

    states = _capture_states(pick_rows)
    if len(states) != len(pick_rows):
        return G, U, Dn

    # Check tail forward matches full forward on first row before modifying anything.
    with torch.inference_mode():
        n0 = len(pick_rows[0]["options"])
        t0_lg = write._tail_forward(model, tail_layers, states[0], n_opts=n0)
        f0_lg = write._logits(model, pick_rows[0], fmt)
        if not torch.allclose(t0_lg, f0_lg, atol=1e-2):
            log("graft polish: tail forward differs on this architecture; skipping polish")
            return G, U, Dn

    # Optional protected rows for logit-space KL anchoring to the untouched model.
    prot_states, prot_ref_lgs, prot_n_opts = [], [], []
    if protect_rows and kl_weight > 0:
        p_sub = list(protect_rows)[:min(96, len(protect_rows))]
        prot_states = _capture_states(p_sub)
        if len(prot_states) == len(p_sub):
            with torch.inference_mode():
                for r, st in zip(p_sub, prot_states):
                    no = len(r["options"])
                    prot_n_opts.append(no)
                    prot_ref_lgs.append(write._tail_forward(model, tail_layers, st, n_opts=no).detach().float().cpu())
        else:
            prot_states = []

    s = float(Xneg[:4096].pow(2).mean().sqrt()) if len(Xneg) else 1.0
    s = max(s, 1e-4)
    vn = float(subspace.float().norm(dim=-1).mean()) if subspace is not None else max(float(Dn.float().norm(dim=0).mean()), 1.0)
    Gp = (G.float() * s).to(dev).clone().requires_grad_(not freeze_gates)
    Up = (U.float() * s).to(dev).clone().requires_grad_(not freeze_gates)
    Dn_init_d = Dn.float().to(dev).detach()
    dn_init_norm = float(Dn_init_d.norm().clamp(min=1e-6))

    Q = None
    scale_vec = None
    C_init = None
    if mode == "scale" and subspace is not None:
        # Ultra-safe K-parameter calibration: scales only the K steering-vector coordinates inside span(D).
        D_d = subspace.float().to(dev)  # [K, d]
        # Solve Dn_init ≈ D_d^T @ A  (A: [K, n])
        A_cpu = torch.linalg.lstsq(D_d.cpu().T, Dn.float().cpu()).solution  # [K, n]
        A_d = A_cpu.to(dev).detach()
        scale_vec = torch.ones(D_d.shape[0], device=dev, requires_grad=True)
        Dn_param = scale_vec
        get_dn = lambda: (D_d.T * scale_vec[None, :]) @ A_d
    elif subspace is not None:
        Q_cpu, _ = torch.linalg.qr(subspace.float().cpu().T, mode="reduced")
        Q = Q_cpu.to(dev)
        C_init = (Q.T @ Dn_init_d).detach()
        Cp = C_init.clone().requires_grad_()
        Dn_param = Cp
        get_dn = lambda: Q @ Dn_param
    else:
        Dn_param = Dn_init_d.clone().requires_grad_()
        get_dn = lambda: Dn_param

    old_fn = None
    if orig is not None:
        G0, U0, D0 = (t.float().to(dev) for t in orig)
        old_fn = lambda x: net(x, G0, U0, D0)

    low_mem_xn = dev.type in ("mps", "cuda") and len(Xneg) > 8192
    Xn = (Xneg / s).to(dev, dtype=torch.bfloat16 if low_mem_xn else torch.float32) if len(Xneg) else None
    wn = (torch.ones(len(Xn)) if w is None else w / w.mean()).to(dev) if Xn is not None else None
    dgen = torch.Generator(device=dev).manual_seed(seed)

    train_params = [Dn_param] if freeze_gates else [Gp, Up, Dn_param]
    if wd and not freeze_gates:
        opt = torch.optim.AdamW([{"params": [Gp, Up], "weight_decay": float(wd)}, {"params": [Dn_param], "weight_decay": 0.0}], lr=lr)
    else:
        opt = torch.optim.Adam(train_params, lr=lr)
    total_steps = max(1, epochs * ((len(tr_idx) + batch - 1) // batch))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total_steps)

    def mlp_hook(mod, inp, out):
        x = inp[0].float()
        delta = net(x / s, Gp, Up, get_dn())
        if old_fn is not None:
            delta = delta - old_fn(x)
        return out + delta.to(out.dtype)

    mlp_hk = bb_layers[block].mlp.register_forward_hook(mlp_hook)
    golds = [r["options"].index(r["gold"]) for r in pick_rows]
    n_opts = [len(r["options"]) for r in pick_rows]
    norm_mod = getattr(model.backbone, "norm", None)

    def _run_tail_one(st, row_obj, n_opt, use_ckpt=False):
        model.rows = [row_obj]
        args, kw = _clone_tree(write._to(st, dev))
        h, rest = (args[0], args[1:]) if args else (kw.pop("hidden_states"), ())
        for li, lyr in enumerate(tail_layers):
            if use_ckpt and li >= 1 and h.requires_grad:
                def _call(x, _lyr=lyr, _rest=rest, _kw=kw):
                    o = _lyr(x, *_rest, **_kw)
                    return o[0] if isinstance(o, tuple) else o
                h = grad_ckpt(_call, h, use_reentrant=False)
            else:
                o = lyr(h, *rest, **kw)
                h = o[0] if isinstance(o, tuple) else o
        last = (norm_mod(h) if norm_mod is not None else h)[0, -1]
        return write._slot_logits(model, last, n_opt)

    def _eval_val():
        if not va_idx:
            return None, None
        nlls, hits = [], []
        with torch.inference_mode():
            for i in va_idx:
                lg = _run_tail_one(states[i], pick_rows[i], n_opts[i], use_ckpt=False).float()
                nlls.append(float(F.cross_entropy(lg.unsqueeze(0), torch.tensor([golds[i]], device=dev))))
                hits.append(float(int(lg.argmax()) == golds[i]))
        return sum(nlls) / max(len(nlls), 1), sum(hits) / max(len(hits), 1)

    best_val_nll = None
    best_state = (Gp.detach().clone(), Up.detach().clone(), get_dn().detach().clone())
    try:
        if va_idx:
            init_nll, init_acc = _eval_val()
            best_val_nll = init_nll
            log(f"graft polish init (val n={len(va_idx)}): val_nll={init_nll:.4f}, val_acc={init_acc:.3f}")
        step_i = 0
        prot_cursor = 0
        for ep in range(epochs):
            order = tr_idx[:]
            rng.shuffle(order)
            hit = 0
            for b0 in range(0, len(order), batch):
                opt.zero_grad(set_to_none=True)
                grp = order[b0:b0 + batch]
                for i in grp:
                    lg = _run_tail_one(states[i], pick_rows[i], n_opts[i], use_ckpt=True)
                    loss_i = F.cross_entropy(lg.unsqueeze(0), torch.tensor([golds[i]], device=dev),
                                             label_smoothing=float(label_smoothing)) / len(grp)
                    loss_i.backward()
                    hit += int(lg.argmax()) == golds[i]

                # Logit-space KL protection on unrelated prompts (prevents OOD/retention drift).
                if prot_states and kl_weight > 0:
                    n_p = min(4, len(prot_states))
                    for _ in range(n_p):
                        pi = prot_cursor % len(prot_states)
                        prot_cursor += 1
                        plg = _run_tail_one(prot_states[pi], protect_rows[pi], prot_n_opts[pi], use_ckpt=True)
                        ref_p = torch.softmax(prot_ref_lgs[pi].to(dev), dim=-1)
                        kl_i = F.kl_div(F.log_softmax(plg.float(), dim=-1), ref_p, reduction="sum")
                        (float(kl_weight) * kl_i / n_p).backward()

                # Activation silence + proximal anchor to initial Dn (prevents norm blowup).
                reg = torch.zeros((), device=dev)
                Dn_eff = get_dn()
                if anchor and anchor > 0:
                    reg = reg + float(anchor) * (Dn_eff - Dn_init_d).pow(2).sum() / (dn_init_norm ** 2)
                if Xn is not None and len(Xn):
                    nb = min(2048, len(Xn))
                    j = torch.randint(len(Xn), (nb,), generator=dgen, device=dev) if nb < len(Xn) else slice(None)
                    Xb = Xn[j].float() if low_mem_xn else Xn[j]
                    g_pre = Xb @ Gp.T
                    An = F.silu(g_pre) * (Xb @ Up.T)
                    sil = (wn[j] * (An @ Dn_eff.T).pow(2).sum(-1)).mean() / (vn ** 2)
                    if gate_reg and not freeze_gates:
                        sil = sil + float(gate_reg) * (wn[j] * F.relu(g_pre).pow(2).mean(-1)).mean()
                    reg = reg + lam * sil
                if reg.requires_grad:
                    reg.backward()

                torch.nn.utils.clip_grad_norm_(train_params, 1.0)
                opt.step(); sched.step()
                # Enforce Frobenius norm cap relative to initial graft output matrix.
                if max_norm_ratio and max_norm_ratio > 0:
                    with torch.no_grad():
                        cur_norm = float(get_dn().norm())
                        cap_n = float(max_norm_ratio) * dn_init_norm
                        if cur_norm > cap_n:
                            Dn_param.mul_(cap_n / max(cur_norm, 1e-8))
                step_i += 1
                if dev.type == "mps" and step_i % 16 == 0:
                    torch.mps.empty_cache()

            if va_idx:
                v_nll, v_acc = _eval_val()
                improved = v_nll < best_val_nll - 1e-4
                if improved:
                    best_val_nll = v_nll
                    best_state = (Gp.detach().clone(), Up.detach().clone(), get_dn().detach().clone())
                log(f"graft polish ep {ep + 1}/{epochs}: tr_acc={hit / len(order):.3f}, val_nll={v_nll:.4f}, val_acc={v_acc:.3f}{' [best]' if improved else ' [no-improve]'}")
            else:
                best_state = (Gp.detach().clone(), Up.detach().clone(), get_dn().detach().clone())
                log(f"graft polish ep {ep + 1}/{epochs}: tr_acc={hit / len(order):.3f} on {len(order)} rows")
    finally:
        mlp_hk.remove()
        if dev.type == "mps":
            torch.mps.empty_cache()

    G_best, U_best, Dn_best = best_state
    return G_best.cpu() / s, U_best.cpu() / s, Dn_best.cpu()


def unused(mlp, seen, n, exclude=None):
    """The n neurons that add least to the residual stream on the inputs `seen`, and their share of the MLP's output energy.
    Optional `exclude` (tensor/iterable of indices) reserves already-occupied slots (e.g. for widening or multi-skill grafts)."""
    dev = mlp.gate_proj.weight.device
    with torch.inference_mode():
        Wg = mlp.gate_proj.weight.detach().float()
        Wu = mlp.up_proj.weight.detach().float()
        Wd_norm2 = mlp.down_proj.weight.detach().float().pow(2).sum(0)
        acc_e = torch.zeros(Wg.shape[0], device=dev, dtype=torch.float32)
        total = 0
        for chunk in seen.split(4096):
            xc = chunk.to(dev, dtype=torch.float32)
            acc_e += (F.silu(xc @ Wg.T) * (xc @ Wu.T)).pow(2).sum(0)
            total += len(xc)
        energy = (acc_e / max(total, 1) * Wd_norm2).cpu()
    rank = energy.clone()
    if exclude is not None and len(exclude):
        ex_idx = torch.as_tensor(list(exclude), dtype=torch.long)
        rank[ex_idx] = float("inf")
    avail = int(torch.isfinite(rank).sum())
    assert n <= avail, f"requested {n} unused neurons, but only {avail} unreserved neurons remain"
    idx = rank.argsort()[:n]
    return idx, float(energy[idx].sum() / energy.sum().clamp(min=1e-12))


def occupied_neurons(paths, block):
    """Sorted list of neuron indices already claimed at `block` by existing graft/cascade files."""
    taken = set()
    for p in paths or ():
        d = torch.load(p, weights_only=True) if isinstance(p, str) else p
        entries = d["blocks"] if "blocks" in d else [d]
        for e in entries:
            if e.get("block") == block and "neurons" in e:
                taken.update(int(i) for i in e["neurons"].tolist())
    return sorted(taken)


def repair(mlp, seen, idx, ridge=1e-2):
    """[hidden, neurons] to add to the MLP's output matrix so that, on the inputs `seen`, the other neurons make up for
    what neurons `idx` used to write (closed-form least squares; zero in the columns of `idx`)."""
    dev = mlp.gate_proj.weight.device
    with torch.inference_mode():
        Wg = mlp.gate_proj.weight.detach().float()
        Wu = mlp.up_proj.weight.detach().float()
        Wd_cpu = mlp.down_proj.weight.detach().float().cpu()
        rest = torch.ones(Wd_cpu.shape[1], dtype=torch.bool)
        rest[idx] = False
        rest_d = rest.to(dev)
        idx_d = idx.to(dev)
        n_rest = int(rest.sum())
        M = torch.zeros(n_rest, n_rest, dtype=torch.float64)
        B = torch.zeros(n_rest, len(idx), dtype=torch.float64)
        for chunk in seen.split(4096):
            xc = chunk.to(dev, dtype=torch.float32)
            H = F.silu(xc @ Wg.T) * (xc @ Wu.T)
            Hr = H[:, rest_d]
            Hi = H[:, idx_d]
            M += (Hr.T @ Hr).cpu().double()
            B += (Hr.T @ Hi).cpu().double()
        coef = torch.linalg.solve(M + ridge * M.diagonal().mean() * torch.eye(len(M), dtype=torch.float64), B)
        delta = torch.zeros_like(Wd_cpu)
        delta[:, rest] = (Wd_cpu[:, idx].double() @ coef.T).float()
    return delta


def fresh_noise(S, k, folds=5):
    """RMS of the rows of S along the k quietest directions of the *other* rows: row cross-validation, the directions
    refitted on four fifths of the rows for each fold. Read on the rows the directions were chosen from, the figure is
    several times smaller (6x at 2,500 rows of a 0.8B model). Still optimistic for new text: tokens of one prompt fall
    on both sides of a fold. nan under 2 rows a fold."""
    if len(S) < 2 * folds:
        return float("nan")
    C, out = S.T @ S, []
    for f in range(folds):
        te = S[f::folds]
        out.append((te @ torch.linalg.eigh(C - te.T @ te)[1][:, :k]).pow(2).mean())
    return float(torch.stack(out).mean().sqrt())


def cascade(model, fmt, labels, X_b, y_b, Xneg_b, Xh_b, D_next, block, seen_next, probe_rows,
            extra_X=None, extra_y=None, theta=None, theta_q=0.05, theta_margin=0.8, alpha_g=3.5, C=0.02,
            rho=0.04, rho_g=0.20, tau=0.10, dose=1.10, n_dec=128, steps=3000, cancel_scratch=True, seed=0,
            E_override=None, reuse_neurons=None, exclude_neurons=None, orig_override=None, was_override=None,
            fold_intercept=True, version=1, log=print):
    """Co-designed 2-block residual cascade (`block -> block + 1`) as pure native SwiGLU weights:
    - Block `block` uses `2 * (K + 1)` closed-form SwiGLU neurons (`SiLU(g_+) - SiLU(g_-)`) to write gated zero-intercept
      convex probe logits + gate indicator onto `K + 1` bottom-SVD scratch directions `E` of block `block + 1`'s input.
    - Block `block + 1` uses `n_dec` subspace-constrained SwiGLU neurons (`span(E) -> span(D_next) [+ span(E)]`) trained
      as a universal sharp softmax decoder with dead-zone silence and optional scratch-channel cancellation.
    Returns a multi-block graft dict (`{"kind": "cascade", "blocks": [...], ...}`) loadable by `edits.graft`."""
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from . import edits

    K = len(labels)
    d_model = X_b.shape[1]
    n_ch = K + 1
    assert block + 1 < len(model.backbone.layers), f"cascade needs block + 1 < {len(model.backbone.layers)}"
    mlp_b = model.backbone.layers[block].mlp
    mlp_n = model.backbone.layers[block + 1].mlp

    # 1. Exact orthonormal bottom-(K+1) right singular subspace `E` of block `block+1` MLP inputs.
    # Using full eigendecomposition of `X^T X` guarantees the true lowest-variance / nullspace directions
    # even if `len(seen_next) < d_model` (where `svd(..., full_matrices=False)` would discard the nullspace).
    sn_f = seen_next.float()
    if E_override is not None:
        E = E_override.detach().float().cpu().contiguous()
    else:
        _, V_eigh = torch.linalg.eigh(sn_f.T @ sn_f)
        E = V_eigh[:, :n_ch].T.contiguous()  # [K+1, d_model], ascending singular value order
    s_next = float(sn_f.pow(2).mean().sqrt().clamp(min=1e-6))

    # 2. Measure exact (K+1)x(K+1) linear transfer matrix M from mlp_b output -> mlp_{b+1} input projected onto E.
    sub_rows = probe_rows[:min(32, len(probe_rows))]
    sub_tail = write.Tail(model, sub_rows, fmt, block)

    def _capture_next(inj=None):
        got, lens_cur = [], [None]
        hk_in = mlp_n.register_forward_pre_hook(lambda m, i: got.append(i[0].detach().float().cpu()))
        hk_inj = None
        if inj is not None:
            def _hi(m, i, o):
                o = o.clone()
                if lens_cur[0] is None:
                    o[:, -1, :] = o[:, -1, :] + inj.to(o.dtype).to(o.device)
                else:
                    for bi, L in enumerate(lens_cur[0]):
                        o[bi, L - 1] = o[bi, L - 1] + inj.to(o.dtype).to(o.device)
                return o
            hk_inj = mlp_b.register_forward_hook(_hi)
        try:
            with torch.inference_mode():
                if getattr(sub_tail, "_batches", None) is not None:
                    for grp, lens, h_cpu, pe_cpu in sub_tail._batches:
                        lens_cur[0] = lens
                        h = h_cpu.to(model.device)
                        pe = tuple(t.to(model.device) for t in pe_cpu) if pe_cpu is not None else None
                        for lyr in model.backbone.layers[block:block + 2]:
                            o = lyr(h, position_embeddings=pe) if pe is not None else lyr(h)
                            h = o[0] if isinstance(o, tuple) else o
                    return torch.stack([x[bi, lens[bi] - 1] for (grp, lens, _, _), x in zip(sub_tail._batches, got) for bi in range(len(grp))])
                for i in range(len(sub_rows)):
                    lens_cur[0] = None
                    args, kw = write._to(sub_tail._ensure_single(model, i), model.device)
                    h, rest = (args[0], args[1:]) if args else (kw.pop("hidden_states"), ())
                    for lyr in model.backbone.layers[block:block + 2]:
                        o = lyr(h, *rest, **kw)
                        h = o[0] if isinstance(o, tuple) else o
                return torch.stack([x[0, -1] for x in got])
        finally:
            hk_in.remove()
            if hk_inj is not None:
                hk_inj.remove()

    x_next0 = _capture_next(None)
    M = torch.zeros(n_ch, n_ch)
    probe_scale = 0.25 * s_next
    for j in range(n_ch):
        x_next_j = _capture_next(E[j] * probe_scale)
        M[:, j] = ((x_next_j - x_next0) @ E.T).mean(0) / probe_scale
    log(f"cascade b{block}->b{block + 1}: scratch transfer M diag={M.diag().mean():.3f}, off-diag={(M - torch.diag(M.diag())).abs().mean():.4f} (s_next={s_next:.2f})")

    # 3. Fit scale-normalized zero-intercept virtual bias `w_bias`, binary task gate `w_g`, and convex L2 class probe `W_cls`.
    Xb_f, Xneg_f, Xh_f = X_b.float(), Xneg_b.float(), Xh_b.float()
    s_b = float(Xb_f.pow(2).mean().sqrt().clamp(min=1e-6))
    X_cls = torch.cat([Xb_f, extra_X.float()]) if extra_X is not None and len(extra_X) else Xb_f
    y_cls = np.concatenate([y_b.numpy() if torch.is_tensor(y_b) else np.asarray(y_b),
                            extra_y.numpy() if torch.is_tensor(extra_y) else np.asarray(extra_y)]) if extra_X is not None and len(extra_X) else (y_b.numpy() if torch.is_tensor(y_b) else np.asarray(y_b))

    X_bias = torch.cat([X_cls[:min(5000, len(X_cls))], Xneg_f[:min(8000, len(Xneg_f))]]) / s_b
    w_bias = torch.linalg.lstsq(X_bias, torch.ones(len(X_bias), 1)).solution[:, 0] / s_b

    n_neg_g = min(len(Xneg_f), max(len(X_cls), 4000))
    xb = torch.cat([X_cls, Xneg_f[:n_neg_g]]) / s_b
    yb = np.concatenate([np.ones(len(X_cls), dtype=int), np.zeros(n_neg_g, dtype=int)])
    gclf = LogisticRegression(C=0.2, fit_intercept=False, max_iter=400).fit(xb.numpy(), yb)
    w_g = torch.tensor(gclf.coef_[0], dtype=torch.float32) / s_b

    if theta is None:
        t_held = Xh_f @ w_g if len(Xh_f) else Xb_f @ w_g
        t_neg = Xneg_f[:min(4000, len(Xneg_f))] @ w_g if len(Xneg_f) else torch.zeros(1)
        th_hi = float(torch.quantile(t_held, theta_q)) - float(theta_margin)
        th_lo = float(torch.quantile(t_neg, 0.99)) + 0.5
        theta = max(th_lo, min(th_hi, float(t_held.median()) - 1.0)) if th_hi > th_lo else 0.5 * (th_lo + th_hi)
    log(f"cascade gate threshold theta={theta:.2f} (alpha_g={alpha_g}, s_b={s_b:.2f})")

    if fold_intercept:
        # Fold a standardized, intercept-bearing linear probe into zero-intercept SwiGLU up_proj via `w_bias`
        # (w_bias . x ~ 1): W_eff = a / sd + (b - (a / sd) . mu) * w_bias, at zero extra neurons.
        mu_c = X_cls.mean(0)
        sd_c = X_cls.std(0).clamp(min=1e-6)
        clf = LogisticRegression(C=C, fit_intercept=True, max_iter=500).fit(((X_cls - mu_c) / sd_c).numpy(), y_cls)
        a_t = torch.tensor(clf.coef_, dtype=torch.float32) / sd_c[None, :]
        b_t = torch.tensor(clf.intercept_, dtype=torch.float32) - (a_t @ mu_c)
        if a_t.shape[0] == 1 and len(clf.classes_) == 2:
            a_t = torch.cat([-a_t, a_t], dim=0)
            b_t = torch.cat([-b_t, b_t], dim=0)
        coef_t = a_t + torch.outer(b_t, w_bias)
    else:
        clf = LogisticRegression(C=C, fit_intercept=False, max_iter=500).fit((X_cls / s_b).numpy(), y_cls)
        coef_t = torch.tensor(clf.coef_, dtype=torch.float32) / s_b
        if coef_t.shape[0] == 1 and len(clf.classes_) == 2:
            coef_t = torch.cat([-coef_t, coef_t], dim=0)
    W_cls = torch.zeros(K, d_model, dtype=torch.float32)
    for row_i, c_idx in enumerate(clf.classes_):
        W_cls[int(c_idx)] = coef_t[row_i]

    # 4. Exact closed-form 2*(K+1) SwiGLU neurons for Block `block`.
    n_b = 2 * n_ch
    g_plus = alpha_g * w_g - (alpha_g * theta) * w_bias
    g_minus = alpha_g * w_g - (alpha_g * theta + 1.0) * w_bias
    Gb = torch.zeros(n_b, d_model)
    Ub = torch.zeros(n_b, d_model)
    Dnb = torch.zeros(d_model, n_b)
    for k in range(K):
        Gb[k], Ub[k], Dnb[:, k] = g_plus, W_cls[k], +rho * E[k]
        Gb[K + k], Ub[K + k], Dnb[:, K + k] = g_minus, W_cls[k], -rho * E[k]
    Gb[2 * K], Ub[2 * K], Dnb[:, 2 * K] = g_plus, w_bias, +rho_g * E[K]
    Gb[2 * K + 1], Ub[2 * K + 1], Dnb[:, 2 * K + 1] = g_minus, w_bias, -rho_g * E[K]

    # 5. Train compact subspace-constrained Block `block+1` universal softmax decoder (`span(E) -> span(D_next) [+ span(E)]`).
    D_n = D_next.detach().float().cpu()
    out_basis = torch.cat([D_n, E], dim=0) if cancel_scratch else D_n
    Q_out, _ = torch.linalg.qr(out_basis.T, mode="reduced")
    d_out = Q_out.shape[1]

    phi_tr = (F.silu(X_cls @ g_plus) - F.silu(X_cls @ g_minus)).clamp(0.0, 1.15)
    lg_tr = X_cls @ W_cls.T
    wb_tr = (X_cls @ w_bias).unsqueeze(-1)
    s_tr = torch.cat([rho * phi_tr.unsqueeze(-1) * lg_tr, rho_g * phi_tr.unsqueeze(-1) * wb_tr], dim=-1)
    Z_tr = s_tr @ M.T

    rng = torch.Generator().manual_seed(seed + 42)
    n_syn = 30000
    lg_syn = torch.randn(n_syn, K, generator=rng) * max(float(lg_tr.std()), 0.5)
    phi_syn = torch.cat([
        torch.ones(n_syn // 2),
        1.0 + torch.rand(n_syn // 5, generator=rng) * 0.5,
        torch.rand(n_syn // 5, generator=rng) * 0.7 + 0.3,
        torch.rand(n_syn - n_syn // 2 - 2 * (n_syn // 5), generator=rng) * 0.25,
    ])
    s_syn = torch.cat([rho * phi_syn.unsqueeze(-1) * lg_syn, (rho_g * phi_syn).unsqueeze(-1)], dim=-1)
    Z_syn = s_syn @ M.T

    Z_pos = torch.cat([Z_tr, Z_syn]) * (0.8 + 0.4 * torch.rand(len(Z_tr) + len(Z_syn), 1, generator=rng))
    phi_all = torch.cat([phi_tr, phi_syn])
    eff_phi = ((phi_all - 0.20).clamp(min=0.0) / 0.80).clamp(max=1.0)
    lg_all = torch.cat([lg_tr, lg_syn])
    P_all = eff_phi.unsqueeze(-1) * float(dose) * torch.softmax(lg_all / float(tau), -1)
    s_all = torch.cat([s_tr, s_syn])
    V_target = (P_all @ D_n) - (s_all @ E) if cancel_scratch else (P_all @ D_n)
    Y_pos = V_target @ Q_out
    # Scale-aware negative noise: combine empirical ambient noise in E with signal-relative noise so Stage-2 never collapses on small M.
    z_sig = float(Z_tr.pow(2).mean().sqrt().clamp(min=1e-4))
    z_emp = float((sn_f @ E.T).pow(2).mean().sqrt().clamp(min=1e-4))
    # the band is set from z_emp, read on E's own rows. Set from the cross-validated figure it cost 11 dev points for 3
    # far-wording points (0.8B airline, 2 seeds, 2026-11-29), so that figure is reported and not trained on.
    z_cv = fresh_noise(sn_f, n_ch) if E_override is None else float("nan")  # a given E has no fit rows to hold out
    sig_lo = max(z_emp, min(0.03, 0.15 * z_sig))
    sig_hi = max(2.0 * z_emp, min(0.15, 0.50 * z_sig))
    Z_neg = torch.cat([torch.randn(8000, n_ch, generator=rng) * sig_lo, torch.randn(8000, n_ch, generator=rng) * sig_hi])
    log(f"cascade Z_tr rms={z_sig:.4f}, Z_emp rms={z_emp:.4f} on E's own rows, {z_cv:.4f} cross-validated over rows "
        f"(signal to noise {z_sig / z_emp:.1f} and {z_sig / z_cv if z_cv > 0 else float('nan'):.1f}), "
        f"Z_neg sig=({sig_lo:.4f}, {sig_hi:.4f})")

    dev = torch.device(model.device)
    Zp_d, Yp_d, Zn_d = (Z_pos / z_sig).to(dev), Y_pos.to(dev), (Z_neg / z_sig).to(dev)
    torch.manual_seed(seed)
    Gz = torch.nn.Parameter(torch.randn(n_dec, n_ch, device=dev) * 0.2)
    Uz = torch.nn.Parameter(torch.randn(n_dec, n_ch, device=dev) * 0.2)
    C_dec = torch.nn.Parameter(torch.randn(d_out, n_dec, device=dev) * 0.08)
    opt = torch.optim.AdamW([Gz, Uz, C_dec], lr=0.015, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    N = len(Zp_d)
    dgen = torch.Generator(device=dev).manual_seed(seed)
    for _ in range(steps):
        bi = torch.randint(0, N, (min(512, N),), generator=dgen, device=dev)
        ni = torch.randint(0, len(Zn_d), (min(256, len(Zn_d)),), generator=dgen, device=dev)
        pred = (F.silu(Zp_d[bi] @ Gz.T) * (Zp_d[bi] @ Uz.T)) @ C_dec.T
        pn = (F.silu(Zn_d[ni] @ Gz.T) * (Zn_d[ni] @ Uz.T)) @ C_dec.T
        loss = (pred - Yp_d[bi]).pow(2).mean() + 80.0 * pn.pow(2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()

    Gn = (Gz.detach().cpu() / z_sig) @ E
    Un = (Uz.detach().cpu() / z_sig) @ E
    Dnn = Q_out @ C_dec.detach().cpu()

    # 6. Select truly unused neurons in both blocks (or reuse/widen existing slots) and package into a reversible multi-block graft dict.
    ex_map = exclude_neurons or {}
    seen_b = torch.cat([Xb_f[:min(2000, len(Xb_f))], Xneg_f[:min(8000, len(Xneg_f))]])
    if reuse_neurons is not None and reuse_neurons[0] is not None:
        idx_b = reuse_neurons[0]
        assert len(idx_b) == n_b, f"cascade reuse_neurons[0] has {len(idx_b)} slots, expected {n_b}"
        sh_b = 0.0
    else:
        idx_b, sh_b = unused(mlp_b, seen_b, n_b, exclude=ex_map.get(block))
    if reuse_neurons is not None and reuse_neurons[1] is not None:
        idx_n = reuse_neurons[1]
        assert len(idx_n) == n_dec, f"cascade reuse_neurons[1] has {len(idx_n)} slots, expected {n_dec}"
        sh_n = 0.0
    else:
        idx_n, sh_n = unused(mlp_n, seen_next, n_dec, exclude=ex_map.get(block + 1))
    orig_b = orig_override[0] if (orig_override is not None and orig_override[0] is not None) else [
        mlp_b.gate_proj.weight[idx_b].detach().cpu().clone(),
        mlp_b.up_proj.weight[idx_b].detach().cpu().clone(),
        mlp_b.down_proj.weight[:, idx_b].detach().cpu().clone(),
    ]
    orig_n = orig_override[1] if (orig_override is not None and orig_override[1] is not None) else [
        mlp_n.gate_proj.weight[idx_n].detach().cpu().clone(),
        mlp_n.up_proj.weight[idx_n].detach().cpu().clone(),
        mlp_n.down_proj.weight[:, idx_n].detach().cpu().clone(),
    ]
    was_b = was_override[0] if (was_override is not None and was_override[0] is not None) else edits.rows_sha(mlp_b, idx_b)
    was_n = was_override[1] if (was_override is not None and was_override[1] is not None) else edits.rows_sha(mlp_n, idx_n)
    log(f"cascade unused shares: b{block}({n_b}n)={sh_b:.1e}, b{block + 1}({n_dec}n)={sh_n:.1e}")
    return {
        "kind": "cascade",
        "block": int(block),
        "next_block": int(block + 1),
        "version": int(version),
        "labels": list(labels),
        "vectors": D_n.cpu(),
        "meta": {"block": block, "theta": float(theta), "alpha_g": float(alpha_g), "C": float(C), "tau": float(tau),
                 "dose": float(dose), "n_dec": int(n_dec), "cancel_scratch": bool(cancel_scratch),
                 "z_sig": z_sig, "z_noise_fitted_rows": z_emp, "z_noise_cross_validated": z_cv},
        "blocks": [
            {"block": block, "neurons": idx_b, "gate": Gb, "up": Ub, "down": Dnb,
             "was": was_b, "old": orig_b, "scale_dose": False},
            {"block": block + 1, "neurons": idx_n, "gate": Gn, "up": Un, "down": Dnn,
             "was": was_n, "old": orig_n, "scale_dose": True},
        ],
    }


def spread(rows, fs):
    """Rows over the prompt formats `fs`. A row's format is drawn from its id, so it keeps its prompt when rows are
    added and the table finds it again."""
    return [reword(r, random.Random(str(r["id"])).choice(fs)) for r in rows]


def table_for(model, cfg, out, block):
    """The Table of one block of the config's model, in the run dir (one file per block, so a block sweep keeps them all)."""
    m = cfg["model"]
    files = sorted((f, os.path.getsize(os.path.join(m["path"], f))) for f in os.listdir(m["path"]) if f.endswith(".safetensors")) if os.path.isdir(m["path"]) else []
    return Table(model, model.backbone.layers[block].mlp, cfg["task"]["state_format"], os.path.join(out, f"graft_table_b{block}.pt"),
                 (m["path"], m.get("revision"), m.get("dtype"), m.get("chat_template"), files, block))


def label_vectors(tab, model, cfg, out, block, labels, small, held, fit_rows, fs):
    """{D, ceil, untouched, offsets}: the label vectors of `write` at this block, their by-hand ceiling on the held rows,
    and the untouched model with and without one offset per label. Stored in the block's table: fitted once."""
    wc, fmt, layer = cfg.get("write", {}), cfg["task"]["state_format"], model.backbone.layers[block]
    gold = lambda rows: torch.tensor([labels.index(r["gold"]) for r in rows])

    def read():
        D = write.vectors(model, small, fmt, layer, labels, wc.get("passes", 8), wc.get("cap", 0.6),
                          ortho=wc.get("ortho", 0.02), wd=wc.get("wd", 1e-3))
        Lh = write.label_logits(model, held, fmt, labels)
        b = write.offsets(write.label_logits(model, fit_rows, fmt, labels), gold(fit_rows))
        return {"D": D.cpu(), "ceil": write.ceiling(model, held, fmt, layer, labels, D), "untouched": float((Lh.argmax(-1) == gold(held)).float().mean()),
                "offsets": float(((Lh + b).argmax(-1) == gold(held)).float().mean())}
    stamp = os.path.join(out, "prepare.done")
    return tab.once("vectors", _sha([r["id"] for r in small + held + fit_rows], fs, wc.get("passes", 8), wc.get("cap", 0.6),
                                    wc.get("ortho", 0.02), wc.get("wd", 1e-3), labels,
                                    open(stamp).read() if os.path.exists(stamp) else ""), read)


def earlier(mlp, up):
    """What an update takes from the graft it replaces (`up`, a graft.pt): the same neurons, the weights they had
    before any graft, and the fingerprints the update may be pasted over. The model at hand may be the untouched one or
    one that already carries `up`: this MLP's input does not depend on this MLP's weights, so the rows read the same."""
    from . import edits
    idx, now = up["neurons"], edits.rows_sha(mlp, up["neurons"])
    was = [up["was"]] if isinstance(up["was"], str) else list(up["was"])
    pasted = now == edits.sha(up["gate"])
    assert pasted or now in was, "update: the model is neither the one this graft was built for nor one that carries it"
    assert "old" in up, "update: this graft file carries no `old` rows; make it again with this version first"
    return idx, up["old"], sorted({*was, edits.sha(up["gate"])})


def earlier_cascade(model, up):
    """Verify a 2-block cascade graft against `model` (untouched or carrying `up`).
    Returns `(entries_info, is_pasted)` where `entries_info` is `[(idx_b, orig_b, was_b), (idx_n, orig_n, was_n)]`
    and `is_pasted` is True when the live model currently carries `up` (callers must temporarily ungraft before
    capturing clean `block+1` activations or measuring the transfer matrix `M`)."""
    from . import edits
    assert "blocks" in up and len(up["blocks"]) == 2, "update: expected a 2-block cascade graft with `blocks`"
    info, pasted_flags = [], []
    for entry in up["blocks"]:
        mlp = model.backbone.layers[entry["block"]].mlp
        idx, orig, was = earlier(mlp, entry)
        pasted_flags.append(edits.rows_sha(mlp, idx) == edits.sha(entry["gate"]))
        info.append((idx, orig, was))
    assert pasted_flags[0] == pasted_flags[1], "update: only one block of the cascade is pasted in this model"
    return info, pasted_flags[0]


def widen_slots(mlp, seen, idx, orig, was, target_n, exclude=None):
    """Expand an existing graft's slot set `idx` to `target_n` neurons by allocating disjoint idle slots.
    Preserves the exact untouched `orig` weights for both old and newly added slots, and builds a valid `was` hash
    chain covering both the untouched baseline and the current model state so rollback stays bit-exact."""
    from . import edits
    if target_n is None or target_n <= len(idx):
        return idx, orig, was
    extra_n = int(target_n) - len(idx)
    reserved = set(int(i) for i in idx.tolist())
    if exclude is not None:
        reserved.update(int(i) for i in exclude)
    add_idx, _ = unused(mlp, seen, extra_n, exclude=sorted(reserved))
    add_orig = [
        mlp.gate_proj.weight[add_idx].detach().cpu().clone(),
        mlp.up_proj.weight[add_idx].detach().cpu().clone(),
        mlp.down_proj.weight[:, add_idx].detach().cpu().clone(),
    ]
    new_idx = torch.cat([idx.long(), add_idx.long()])
    new_orig = [
        torch.cat([orig[0].cpu(), add_orig[0]], dim=0),
        torch.cat([orig[1].cpu(), add_orig[1]], dim=0),
        torch.cat([orig[2].cpu(), add_orig[2]], dim=1),
    ]
    # Valid pre-paste gate hashes: (a) untouched model for all `new_idx`, and (b) current live model state for `new_idx`.
    untouched_sha = edits.sha(new_orig[0])
    now_sha = edits.rows_sha(mlp, new_idx)
    return new_idx, new_orig, sorted({untouched_sha, now_sha})


def main(cfg, out):
    from . import edits
    wc, gc, fmt, clock = cfg.get("write", {}), cfg.get("graft", {}), cfg["task"]["state_format"], [("", time.time())]
    lap = lambda name: clock.append((name, time.time()))
    model, labels, solve_rows, held, small, protect = write.setup(cfg, out)
    block = wc.get("block", len(model.backbone.layers) // 2)
    layer, mlp = model.backbone.layers[block], model.backbone.layers[block].mlp
    assert all(getattr(getattr(mlp, k, None), "bias", 0) is None for k in ("gate_proj", "up_proj", "down_proj")), \
        "graft needs an MLP of the form down_proj(act(gate_proj(x)) * up_proj(x)) without biases"
    fs = formats(gc)
    small, solve_rows = spread(small, fs), spread(solve_rows, fs)
    gold = lambda rows: torch.tensor([labels.index(r["gold"]) for r in rows])
    tab = table_for(model, cfg, out, block)
    lap("load")
    up = torch.load(gc["update"], weights_only=True) if gc.get("update") else None
    up_is_cascade = bool(up and ("blocks" in up or up.get("kind") == "cascade"))
    if up:  # the label vectors of the graft being updated: what the neurons write keeps its meaning, and no gradient pass is made
        up_block = up.get("block", up["meta"]["block"] if up_is_cascade and "meta" in up else None)
        assert up_block == block and up.get("labels") == labels, f"{gc['update']} cannot be updated: other block or labels"
        assert not gc.get("keep") and not gc.get("repair"), "[graft] update does not go with keep or repair"
        if not up_is_cascade:
            assert "vectors" in up, f"{gc['update']} cannot be updated: missing `vectors` (made before updates existed)"
            D = up["vectors"].float()
    else:
        v = label_vectors(tab, model, cfg, out, block, labels, small, held, solve_rows[:1500], fs)
        D, ceil = v["D"], v["ceil"]
        print(f"no weight changed, {len(held)} held train rows: untouched {v['untouched']:.3f}, one offset per label {v['offsets']:.3f}. "
              "Judge the graft by what it adds over the offsets, not over the untouched model (H101)", flush=True)
    lap("label vectors")
    X, Xo = tab.inputs(solve_rows)
    Xh, Xho = tab.inputs(held)
    Xp, Xpo = tab.inputs(protect) if protect else (X[:0], X[:0])
    Xt = tab.once("text", _sha(open(gc["text"]).read()), lambda: prose(model, gc["text"], mlp)) if gc.get("text") else X[:0]
    lap("inputs")
    if gc.get("balance_groups", False):
        # Optional: equalize negative mass across protected answers (Xp), non-answer tokens (Xo+Xpo), and prose (Xt).
        wp = weights(Xp, protect, gc.get("balance", "rows"))
        parts = []
        if len(wp):
            parts.append(wp / wp.mean() * (0.25 / len(wp)))
        n_other = len(Xo) + len(Xpo)
        if n_other:
            parts.append(torch.full((n_other,), (0.50 if len(Xt) else 0.75) / n_other))
        if len(Xt):
            parts.append(torch.full((len(Xt),), 0.25 / len(Xt)))
        w = torch.cat(parts) if parts else torch.ones(0)
        if len(w):
            w = w / w.mean()
    else:
        w = torch.cat([weights(Xp, protect, gc.get("balance", "rows")), torch.ones(len(Xo) + len(Xpo) + len(Xt))])
    seen = torch.cat([X, Xo, Xp, Xpo, Xt])
    exclude_paths = gc.get("exclude_grafts", [])
    ex_b = occupied_neurons(exclude_paths, block)
    y_solve = gold(solve_rows)
    Xneg = torch.cat([Xp, Xo, Xpo, Xt])
    # Optional extra wordings from [extra] rows — applied symmetrically to both single-block and cascade modes.
    extra_X, extra_y = None, None
    ex_cfg = cfg.get("extra", {})
    if ex_cfg.get("rows"):
        ex_rows = [r for p in ex_cfg["rows"] if os.path.exists(p) for r in data.load(p)]
        if ex_rows:
            Xw, _ = inputs(model, ex_rows, fmt, mlp)
            yw = gold(ex_rows)
            copies = int(gc.get("extra_copies", ex_cfg.get("copies", 4)))
            extra_X = Xw.repeat(copies, 1)
            extra_y = yw.repeat(copies)
    X_fit = torch.cat([X, extra_X]) if extra_X is not None else X
    y_fit = torch.cat([y_solve, extra_y]) if extra_y is not None else y_solve

    if gc.get("mode") == "cascade" or up_is_cascade:
        next_block = block + 1
        assert next_block < len(model.backbone.layers), f"cascade mode requires block + 1 < {len(model.backbone.layers)}"
        reuse_neurons, orig_override, was_override, was_pasted, ver = None, None, None, False, 1
        if up_is_cascade:
            (b_info, n_info), was_pasted = earlier_cascade(model, up)
            ver = int(up.get("version", 1)) + 1
            if was_pasted:
                edits.ungraft(model, up)
        try:
            tab_n = table_for(model, cfg, out, next_block)
            if up_is_cascade and "vectors" in up:
                D_next = up["vectors"].float()
            else:
                vn = label_vectors(tab_n, model, cfg, out, next_block, labels, small, held, solve_rows[:1500], fs)
                D_next = vn["D"]
            Xn_seen, Xno_seen = tab_n.inputs(held + protect[:min(400, len(protect))])
            seen_next = torch.cat([Xn_seen, Xno_seen])
            ex_n = occupied_neurons(exclude_paths, next_block)
            n_dec = int(gc.get("decoder_neurons", up["meta"]["n_dec"] if up_is_cascade and "meta" in up else 128))
            if up_is_cascade:
                idx_b, orig_b, was_b = b_info
                idx_n, orig_n, was_n = n_info
                if n_dec > len(idx_n):
                    idx_n, orig_n, was_n = widen_slots(model.backbone.layers[next_block].mlp, seen_next, idx_n, orig_n, was_n, n_dec, exclude=ex_n)
                else:
                    n_dec = len(idx_n)
                reuse_neurons = (idx_b, idx_n)
                orig_override = (orig_b, orig_n)
                was_override = (was_b, was_n)
            thetas = gc.get("thetas", [gc.get("theta", None)])
            doses = gc.get("doses", [gc.get("dose", up["meta"].get("dose", 1.10) if up_is_cascade and "meta" in up else 1.10)])
            saved = []
            for ti, th in enumerate(thetas):
                for di, ds in enumerate(doses):
                    obj = cascade(
                        model, fmt, labels, X, y_solve, Xneg, Xh, D_next, block, seen_next, held[:32],
                        extra_X=extra_X, extra_y=extra_y, theta=th, theta_q=gc.get("theta_q", 0.05),
                        theta_margin=gc.get("theta_margin", 0.8), alpha_g=gc.get("alpha_g", 3.5), C=gc.get("C", 0.02),
                        rho=gc.get("rho", 0.04), rho_g=gc.get("rho_g", 0.20), tau=gc.get("tau", 0.10),
                        dose=ds, n_dec=n_dec, steps=gc.get("steps", 3000),
                        cancel_scratch=gc.get("cancel_scratch", True), seed=gc.get("seed", 0),
                        reuse_neurons=reuse_neurons, exclude_neurons={block: ex_b, next_block: ex_n},
                        orig_override=orig_override, was_override=was_override, version=ver,
                    )
                    suffix = "" if (len(thetas) == 1 and len(doses) == 1) else f"_t{ti}_d{di}"
                    v_tag = "" if ver == 1 else f"_v{ver}"
                    cpath = os.path.join(out, f"graft_cascade{v_tag}{suffix}.pt")
                    torch.save(obj, cpath)
                    saved.append(cpath)
        finally:
            if was_pasted:
                edits.graft(model, up)
        lap("cascade")
        print(f"saved {len(saved)} cascade graft(s) (v{ver}) for blocks {block}->{next_block}: {saved}")
        print(f'''Screen them on dev (adjust ret_loss_max / far_drop_max to your acceptable regression budget):

[search]
edit = "wisetrim_lab.edits:apply"
grid = {{ path = {json.dumps(saved)}, dose = [1.0, 0.0] }}
ret_loss_max = 0.01
far_drop_max = 0.02''')
        return

    if up:
        idx, orig, was = earlier(mlp, up)
        target_n = gc.get("neurons")
        if target_n is not None and int(target_n) > len(idx):
            idx, orig, was = widen_slots(mlp, seen, idx, orig, was, int(target_n), exclude=ex_b)
            restart = True  # widening changes slot count, so always fit cleanly from scratch with QR + Distill-Graft
        else:
            # Default restart=True on update so QR subspace rails and soft-teacher Distill-Graft stay active.
            # Pass `restart = false` explicitly only when a fast warm-start MSE update is desired.
            restart = gc.get("restart", True)
        start = None if restart else (up["gate"], up["up"], up["down"])
    else:
        idx, share = unused(mlp, seen, gc.get("neurons", 64), exclude=ex_b)  # these give up their place, or with `keep` learn a change
        orig, start = [mlp.gate_proj.weight[idx].detach().cpu(), mlp.up_proj.weight[idx].detach().cpu(), mlp.down_proj.weight[:, idx].detach().cpu()], None
        was = edits.rows_sha(mlp, idx)
    old = tuple(k.float() for k in orig) if gc.get("keep") else None
    pos_w = None
    if gc.get("balance_classes"):
        cnt = torch.bincount(y_solve, minlength=len(labels)).float().clamp(min=1.0)
        pos_w = (1.0 / cnt)[y_solve]
    use_sub = gc.get("subspace", True) and start is None and old is None
    loss_mode = gc.get("loss", "ce" if use_sub else "mse")

    if gc.get("balance_classes") and extra_y is not None:
        cnt = torch.bincount(y_fit, minlength=len(labels)).float().clamp(min=1.0)
        pos_w = (1.0 / cnt)[y_fit]
    use_distill = gc.get("distill", use_sub)
    val_arg = (Xh, D[gold(held)], gold(held), D) if gc.get("early_stop", True) and len(Xh) else None
    G, U, Dn = fit(X_fit, D[y_fit], Xneg, len(idx), gc.get("lam", 10.0), gc.get("steps", 3000 if start is None else 1000),
                   device=model.device, w=w, solo=gc.get("solo", 0.0), noise=gc.get("noise", 0.0), keep=old, start=start, batch=gc.get("batch"),
                   wd=gc.get("wd", 0.01), gate_reg=gc.get("gate_reg", 0.05), bias_init=gc.get("bias_init", 1.0),
                   subspace=D if use_sub else None, loss=loss_mode,
                   labels_y=y_fit if (loss_mode == "ce" or use_distill) else None, val=val_arg, pos_w=pos_w,
                   hard_neg=gc.get("hard_neg", 0.0), distill=use_distill)
    lap("fit")
    p_epochs = gc.get("polish_epochs", 0)
    if p_epochs and not gc.get("keep"):
        G, U, Dn = polish(model, solve_rows, fmt, block, labels, G, U, Dn, Xneg, orig=orig, w=w,
                          lam=gc.get("lam", 10.0), epochs=p_epochs, batch=gc.get("polish_batch", 8),
                          lr=gc.get("polish_lr", 2e-3), wd=gc.get("wd", 0.0), gate_reg=gc.get("gate_reg", 0.05),
                          subspace=D if use_sub else None, max_rows=gc.get("polish_rows", 512),
                          freeze_gates=gc.get("polish_freeze_gates", True),
                          anchor=gc.get("polish_anchor", 1.0),
                          label_smoothing=gc.get("polish_smoothing", 0.05),
                          max_norm_ratio=gc.get("polish_norm_cap", 1.35),
                          protect_rows=protect[:96] if protect else None,
                          kl_weight=gc.get("polish_kl", 2.0),
                          mode=gc.get("polish_mode", "subspace"))
        lap("polish")
    new = lambda x: net(x, G, U, Dn) - (net(x, *old) if old else 0)  # what the model sees as new
    right = float(((new(Xh) @ D.T).argmax(-1) == gold(held)).float().mean())
    size = lambda x: float(new(x).norm(dim=-1).mean() / D.norm(dim=-1).mean())
    ver = up.get("version", 1) + 1 if up else 1
    path = os.path.join(out, "graft.pt" if ver == 1 else f"graft_v{ver}.pt")  # an update never overwrites the graft it started from
    # `vectors` and `labels` let a later update refit the detector without the untouched model; `old` is what `edits.ungraft` puts back
    torch.save({"block": block, "neurons": idx, "gate": G, "up": U, "down": Dn, "was": was, "vectors": D, "labels": labels, "old": orig, "version": ver,
                **({"repair": repair(mlp, seen, idx)} if gc.get("repair") else {})}, path)
    if not Xt.numel():
        print("no [graft] text: nothing ordinary is in the stay-silent rows. A graft fitted on chat prompts alone wrote a sixth of a fact vector on "
              "plain prose (H86); give a file of ordinary paragraphs, one per line.")
    if up:
        print(f"block {block}: update of {gc['update']}: the same {len(G)} neurons, {'fitted from scratch' if start is None else 'started from its weights'}, fitted on {len(X)} rows in {len(fs)} prompt "
              f"format(s) with {len(protect)} protected rows; the graft points at the right label on {right:.3f} of the held rows")
    else:
        print(f"block {block}: ceiling {ceil:.3f} on {len(held)} held train rows; {len(G)} neurons fitted on {len(X)} rows in {len(fs)} prompt format(s) "
              f"with {len(protect)} protected rows; the graft points at the right label on {right:.3f} of the held rows")
    print(f"size of what it writes, as a share of a label vector: {size(Xh):.2f} at held answers"
          + (f", {size(Xp):.3f} at other tasks' answers" if protect else "") + f", {size(Xho):.3f} at other positions"
          + ("" if up else f"; the replaced neurons carried {share:.1e} of this MLP's output energy"))
    if not up and ceil < 0.8:
        print("a ceiling under 0.8 means the label vectors do not steer the model at this block: try another [write] block or a larger cap")
    if len(fs) == 1:
        print("fitted on one prompt format: the skill will not survive a reworded question (H81: +36 points became +1 to +3). "
              "Add [graft] questions and descriptions for every format you will serve.")
    print("time: " + ", ".join(f"{b[0]} {b[1] - a[1]:.0f} s" for a, b in zip(clock, clock[1:]))
          + f"; {tab.new} prompts passed through the model, {len(X) + len(Xh) + len(Xp) - tab.new} read from {tab.path}")
    print(f'''saved {path}. Screen it on dev; the retention columns of the search show what it costs other tasks:

[search]
edit = "wisetrim_lab.edits:graft"
args = {{ path = "{path}" }}
grid = {{ dose = [1.0, 0.0] }}   # dose 0 is the control: the same neurons replaced, writing nothing''' + (f'''

[[candidate]]                # the graft this one updates, to compare
name = "graft-before"
edit = "wisetrim_lab.edits:graft"
args = {{ path = "{gc["update"]}" }}''' if up else ""))
