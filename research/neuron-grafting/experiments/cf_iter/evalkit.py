"""What every look in H113+ shares: the model's pick per row, calibration error, paired bootstrap, an unseen prompt format."""
import fcntl
import os
import random
import tomllib

import numpy as np
import torch

from wisetrim_lab import capture as C, data, edits, graft, write

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = "runs/multidogo-airline-ea0936679dd5"


def airline(smoke, n):
    """The airline graft as the harness sets it up, for block 12: (prompt format, model, labels, n fit rows spread over
    12 prompt formats, held rows, label-vector rows, protected rows, the format texts). Formats 5 and 6 stay unseen."""
    # the harness's one-model-job-at-a-time lock, which the harness copy these scripts were written against predates; held until exit
    airline.lock = open(os.path.expanduser("~/.cache/wisetrim_mps.lock"), "a")
    fcntl.flock(airline.lock, fcntl.LOCK_EX)
    os.environ["WISETRIM_NO_MPS_LOCK"] = "1"  # already held by this process; avoid self-deadlock with capture.py
    ns = {}
    exec(open(os.path.join(HERE, "variants_src.txt")).read().replace("DESCS = {\"human\": HUMAN,", "DESCS = {"), ns)
    cfg = tomllib.load(open("runs/graft_export.toml", "rb"))
    cfg["model"]["layers"] = [12]
    if os.environ.get("MODEL"):  # another checkpoint of the same architecture, as "repo or path@revision"
        path, _, rev = os.environ["MODEL"].partition("@")
        cfg["model"].update(path=path, revision=rev or None)
    model, labels, solve, held, small, protect = write.setup(cfg, RUN)
    if smoke:
        held, protect = held[:12], protect[:30]
    assert len(solve) >= n, len(solve)
    fs, rng = graft.formats({"questions": ns["MORE"][:3], "descriptions": [ns["DESCS"]["a"], ns["DESCS"]["b"]]}), random.Random(5)
    small, solve = ([graft.reword(r, rng.choice(fs)) for r in rs] for rs in (small, solve[:n]))
    return cfg["task"]["state_format"], model, labels, solve, held, small, protect, ns


def table(path, model, fmt, labels, solve, held, small, protect, smoke):
    """Block 12's label vectors and stored MLP inputs for these rows, in the layout of H113's table; built once per file."""
    if os.path.exists(path):
        T = torch.load(path, weights_only=True)
    else:
        layer = model.backbone.layers[12]
        D = write.vectors(model, small, fmt, layer, labels, 1 if smoke else 8, 0.6, log=lambda s: print(s, flush=True))
        T = {"D": D.float().cpu(), "ceiling": write.ceiling(model, held, fmt, layer, labels, D), "ids": [r["id"] for r in solve]}
        for k, rows in (("X", solve), ("Xh", held), ("Xp", protect)):
            T[k], T[k + "o"] = graft.inputs(model, rows, fmt, layer.mlp)
        torch.save(T, path)
    assert T["ids"] == [r["id"] for r in solve], "the stored table is for other rows"
    return T


def sets(model, fmt, ns, smoke, fit_rows):
    """The seven evaluation sets, none of which a fit row is in (`ns` None: the five without the two unseen formats)."""
    cut = lambda rows: rows[:8] if smoke else rows
    dev, pool = cut(data.load(f"{RUN}/dev.jsonl")[:400]), data.load("runs/skill/pool2_rows.jsonl")
    unseen = {} if ns is None else {
        "airline dev, format 5": [variant(model, r, fmt, "Decide what the speaker means in the closing line of this exchange.", ns["DESCS"]["c"]) for r in dev[:200]],
        "airline dev, format 6": [variant(model, r, fmt, "Name the intent behind the newest message.", None) for r in dev[:200]]}
    out = {"airline dev": dev, **unseen,
           "sibling domain 1": cut(data.load(f"{RUN}/retention_0_dev.jsonl")), "sibling domain 2": cut(data.load(f"{RUN}/retention_1_dev.jsonl")),
           "stay-silent rows": cut(pool[300:600]), "fresh families": cut(data.load("runs/skill/unseen_fresh2.jsonl")[:300])}
    assert not {r["id"] for r in fit_rows} & {r["id"] for rows in out.values() for r in rows}, "a fit row is in an evaluation set"
    return out


FAR = "far wordings (CLINC, six shared intents)"


def scored_sets(model, fmt, ns, cut):
    """The sets H119 scored, without its offset rows, in H119's row order (so its stored logits line up by row)."""
    dev = data.load(f"{RUN}/dev.jsonl")
    late = dev[800:1200]
    return {FAR: cut(data.load(f"{RUN}/novel_dev.jsonl"), 708), "airline dev": cut(dev, len(dev)),
            "airline dev 800 to 1200, format 5": [variant(model, r, fmt, "Decide what the speaker means in the closing line of this exchange.", ns["DESCS"]["c"]) for r in cut(late, 400)],
            "airline dev 800 to 1200, format 6": [variant(model, r, fmt, "Name the intent behind the newest message.", None) for r in cut(late, 400)],
            "families never in the stay-silent rows": cut(data.load("runs/skill/unseen_measure.jsonl"), 300),
            "sibling domain 1": cut(data.load(f"{RUN}/retention_0_dev.jsonl"), 200), "sibling domain 2": cut(data.load(f"{RUN}/retention_1_dev.jsonl"), 200)}


def read(rows, logits):
    """Pick (first option on a tie), hit and confidence per row from stored option logits."""
    pick = [r["options"][int(l.argmax())] for r, l in zip(rows, logits)]
    return {"pick": pick, "hit": np.array([p == r["gold"] for p, r in zip(pick, rows)], float), "conf": np.array([float(torch.softmax(l, -1).max()) for l in logits])}


def beside(rows, x, looks, refs):
    """One arm's look beside each reference arm in `refs`, paired by conversation."""
    from wisetrim_lab import stats
    groups = [r["group_id"] for r in rows]
    vs = lambda ref: {"points [95%, by conversation]": [round(100 * float(q), 1) for q in stats.boot_mean(x["hit"] - looks[ref]["hit"], groups)],
                      "answers changed": round(float(np.mean([p != q for p, q in zip(x["pick"], looks[ref]["pick"])])), 4),
                      "right to wrong": round(float(((looks[ref]["hit"] == 1) & (x["hit"] == 0)).mean()), 4)}
    return {"acc": round(float(x["hit"].mean()), 4), "right": int(x["hit"].sum()), "calibration error": round(ece(x["hit"], x["conf"]), 4), **{"against " + r: vs(r) for r in refs}}


def held_out_conversations(ids, train):
    """One flag per fit row: its conversation is in the fifth held out for choosing a recipe (seed 0)."""
    conv = [train[i]["group_id"] for i in ids]
    groups = sorted(set(conv))
    random.Random(0).shuffle(groups)
    away = set(groups[:len(groups) // 5])
    return torch.tensor([c in away for c in conv])


def paste(model, block, idx, g, path):
    """The graft (gate, up, down) over neurons `idx` of a block, from a file with what `edits.ungraft` needs to take it out."""
    mlp = model.backbone.layers[block].mlp
    torch.save({"block": block, "neurons": idx, "gate": g[0], "up": g[1], "down": g[2], "was": edits.rows_sha(mlp, idx),
                "old": [mlp.gate_proj.weight[idx].detach().cpu(), mlp.up_proj.weight[idx].detach().cpu(), mlp.down_proj.weight[:, idx].detach().cpu()]}, path)
    with torch.no_grad():
        edits.graft(model, path)
    return path


def take_out(model, path):
    with torch.no_grad():
        edits.ungraft(model, path)


def look(model, rows, fmt, tail=None, each=None):
    """The model's pick, hit and confidence per row. `tail`: a write.Tail of these rows, to score from its block on.
    `each`: called with the row before its pass (to set what a hook adds for it)."""
    pick, conf = [], []
    with torch.inference_mode():
        for i, r in enumerate(rows):
            each and each(r)
            p = torch.softmax((tail.logits(model, i) if tail else write._logits(model, r, fmt)).float().cpu(), -1)
            pick.append(r["options"][int(p.argmax())]); conf.append(float(p.max()))
    return {"pick": pick, "hit": np.array([p == r["gold"] for p, r in zip(pick, rows)], float), "conf": np.array(conf)}


def ece(hit, conf, bins=10):
    edge = np.minimum((conf * bins).astype(int), bins - 1)
    return float(sum(abs(hit[edge == b].mean() - conf[edge == b].mean()) * (edge == b).mean() for b in range(bins) if (edge == b).any()))


def paired(a, b):
    d, rng = a - b, np.random.default_rng(0)
    lo, hi = np.percentile([d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)], [2.5, 97.5])
    return [round(float(d.mean()) * 100, 1), round(float(lo) * 100, 1), round(float(hi) * 100, 1)]


def against(x, u):
    """One set's look `x` beside a reference look `u` of the same rows."""
    return {"acc": round(float(x["hit"].mean()), 4), "ece": round(ece(x["hit"], x["conf"]), 4), "vs": paired(x["hit"], u["hit"]),
            "changed": round(float(np.mean([p != q for p, q in zip(x["pick"], u["pick"])])), 4),
            "lost": round(float(((u["hit"] == 1) & (x["hit"] == 0)).mean()), 4), "won": round(float(((u["hit"] == 0) & (x["hit"] == 1)).mean()), 4)}


def variant(model, r, fmt, ask, desc):
    """The row in a prompt format no fit saw: another question, another set of option descriptions (None: bare labels)."""
    lines = None if desc is None else {o: desc.get(o, o) for o in r["options"]}
    text = model.tok.apply_chat_template([{"role": "system", "content": C.SYSTEM}, {"role": "user", "content": C.user_text(data.state(r, fmt), ask, r["options"], lines)}],
                                         chat_template=model.template, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return {**r, "ids": model.tok.encode(text, add_special_tokens=False)}


def bag_of_words(fit, held, max_iter=2000):
    """The reader that never sees the model: words and character pieces of the message, words of the history, logistic
    regression with its strength chosen on the fit conversations. Returns its label for each held row."""
    import scipy.sparse as sp
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    parts = [(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), "utterance"), (TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True), "utterance"),
             (TfidfVectorizer(sublinear_tf=True), "history")]
    text = lambda rows, k: [r[k] or "none" for r in rows]
    Xf, Xh = (sp.hstack(m).tocsr() for m in zip(*[(v.fit_transform(text(fit, k)), v.transform(text(held, k))) for v, k in parts]))
    y, groups = np.array([r["gold"] for r in fit]), np.array([r["group_id"] for r in fit])
    fitc = lambda C, X, t: LogisticRegression(C=C, max_iter=max_iter).fit(X, t)
    folds = list(GroupKFold(3).split(Xf, y, groups))
    score = {C: np.mean([fitc(C, Xf[a], y[a]).score(Xf[b], y[b]) for a, b in folds]) for C in (1.0, 10.0, 100.0)}
    return list(fitc(max(score, key=score.get), Xf, y).predict(Xh))
