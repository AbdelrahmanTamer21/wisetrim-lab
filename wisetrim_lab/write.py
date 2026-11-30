"""wisetrim-lab write <config>: write a labelling skill the model lacks into one MLP matrix, without fine-tuning.

    [write]
    block = 12                 # the block whose MLP output matrix is edited (default: the middle one)
    n = 3000                   # train rows the write is solved on (more is better: 10,000 beat 3,000)
    per_label = 30             # other train rows per label, used only to find the label vectors
    passes = 8
    cap = 0.6                  # size of a label vector as a share of the state it joins: the dial between gain and leak
    lam = 3.0                  # weight of "write nothing" at every other position
    columns = 512              # optional: write only into the columns most specific to the task's answers (default: all)
    protect = ["data/unrelated.jsonl"]   # rows of tasks that share nothing with this one
    max_tokens = 512

Three steps, none of which trains the model's weights:
  1. What to write. One vector per label, found by gradient descent on `per_label` rows per label: added at the answer
     position after the block, it makes the model pick that label wherever it sits among the options (rows carry
     different option orders, so a vector that encodes a letter cannot fit). Its ceiling is measured on held train rows.
  2. Where it applies. Key = the input of the block's MLP output matrix at the answer position of a plain train row.
  3. The write. One ridge solve: dW key = the row's label vector on the solve rows, dW key = 0 at the answer positions
     of the retention tasks' train rows and of the `protect` rows, and small at every other position seen.
Writes write.pt ({module, columns, delta}, the format of `wisetrim_lab.edits:add_columns`) to the run dir and prints
the [search] block that screens the dose. Needs one fixed label set for the task. Only train rows, retention rows
outside the conversations the retention sets measure on, and `protect` rows are read; sealed conversations are refused.
A row may carry "subject" (a name in its text): it is then written at that name's last token instead of the answer
position, which is how a fact about the name is written (see graft.py; a linear write was the weaker carrier there).
`columns`: on the 0.8B general model and 11 airline labels all 3,584 columns did better than 512 (right label 0.883
against 0.850, less written at other tasks' answers); try it when the edit must stay small, when several writes share
one matrix, or when the task's answer keys are few and sharp. `wisetrim-lab explore` measures both side by side.
Measured (H78, airline intents on a 0.8B model that scores 0.40): 0.77 with reordered options on rows that chose
nothing, +2 on two sibling domains, no measurable accuracy change on unrelated tasks. Without `protect` rows the
same write changed 31% of unrelated answers; with 1,500 it changed 4-7%. A larger `cap` buys more (0.85) and leaks more.
"""
import collections
import os
import random

import torch

from . import capture as cap_mod
from . import data


def _ids(model, r, fmt):
    if "ids" in r:  # a row may carry its prompt as the serving code tokenises it (H80b: a write is weaker through another builder)
        return r["ids"]
    return model.ids(data.state(r, fmt), r["instruction"], r["options"], r.get("descriptions"))


def _at(model, r, fmt):
    """Where a row is written: an index from the end of its prompt. Default -1, the answer position. A row with
    "subject" is written at the last token of that text's first appearance, so a fact goes where its subject is read
    (and stays there when the question is reworded); "at" gives the index directly."""
    if "at" in r or "subject" not in r:
        return r.get("at", -1)
    ids = _ids(model, r, fmt)
    t = next((t for t in range(1, len(ids) + 1) if r["subject"] in model.tok.decode(ids[:t])), None)
    assert t, f"row {r['id']}: subject {r['subject']!r} is not in its prompt"
    return t - 1 - len(ids)


def _slot_logits(model, last, n_opts):
    """Project hidden state(s) to option-letter logits only when model exposes slot_logits (26 cols vs 248K vocab)."""
    if hasattr(model, "slot_logits"):
        return model.slot_logits(last, n_opts)
    return model.head(last).float()[..., model.slot_ids[:n_opts]]


def _logits(model, r, fmt):
    model.rows = [r]
    kw = {"attention_mask": model._no_mask} if getattr(model, "_no_mask", None) is not None else {}
    last = model.backbone(input_ids=torch.tensor([_ids(model, r, fmt)], device=model.device), use_cache=False, **kw).last_hidden_state[0, -1]
    return _slot_logits(model, last, len(r["options"]))


def label_logits(model, rows, fmt, labels, batch_tokens=4096):
    """Option logits by label, [rows, labels], whatever order each row lists its options in."""
    out = torch.zeros(len(rows), len(labels))
    if not rows:
        return out
    no_mask = getattr(model, "_no_mask", None)
    if no_mask is not None and len(rows) > 1 and hasattr(model, "many"):
        seqs = [_ids(model, r, fmt) for r in rows]
        order = sorted(range(len(rows)), key=lambda i: len(seqs[i]))
        i = 0
        with torch.inference_mode():
            while i < len(order):
                j = i + 1
                while j < len(order) and (j - i + 1) * len(seqs[order[j]]) <= batch_tokens:
                    j += 1
                grp = order[i:j]
                model.rows = [rows[k] for k in grp]
                res = model.many([seqs[k] for k in grp], [len(rows[k]["options"]) for k in grp])
                for k, (_, lg) in zip(grp, res):
                    out[k, [labels.index(o) for o in rows[k]["options"]]] = lg
                i = j
        return out
    with torch.inference_mode():
        for i, r in enumerate(rows):
            out[i, [labels.index(o) for o in r["options"]]] = _logits(model, r, fmt).cpu()
    return out


def offsets(L, y, ridge=1e-3):
    """One offset per label on the option logits L, fitted to the gold labels y: the baseline that changes no weight.
    On airline intents it gave 24 of the graft's 37 points (H101), so an edit is judged against it."""
    b = torch.zeros(L.shape[1], requires_grad=True)
    opt = torch.optim.LBFGS([b], max_iter=200)

    def step():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(L + b, y) + ridge * b.pow(2).sum()
        loss.backward()
        return loss
    opt.step(step)
    return b.detach()


class _Stop(Exception):
    pass


def reach(model, r, fmt, mod):
    """The input of `mod` on one row, [positions, width]. The forward pass stops there: no later block is needed, so
    a read at block 12 of 24 takes about half the passes' time and one at block 4 a fifth."""
    grab = {}

    def stop(m, i):
        grab["x"] = i[0][0]
        raise _Stop
    hook = mod.register_forward_pre_hook(stop)
    try:
        with torch.inference_mode():
            _logits(model, r, fmt)
    except _Stop:
        pass
    finally:
        hook.remove()
    return grab["x"].float()


def reach_batch(model, rows, fmt, mod, batch_tokens=4096):
    """Batched `reach` for causal right-padded models: returns list of [L_i, width] float32 CPU tensors in `rows` order.
    Falls back cleanly to row-by-row `reach` on CPU or non-causal/synthetic models."""
    if not rows:
        return []
    no_mask = getattr(model, "_no_mask", None)
    if no_mask is None or len(rows) == 1 or getattr(model.device, "type", "cpu") == "cpu":
        return [reach(model, r, fmt, mod).cpu() for r in rows]
    seqs = [_ids(model, r, fmt) for r in rows]
    order = sorted(range(len(rows)), key=lambda i: len(seqs[i]))
    pad = getattr(getattr(model, "tok", None), "pad_token_id", 0) or 0
    out = [None] * len(rows)
    grab = {}

    def stop(m, i):
        grab["x"] = i[0]
        raise _Stop

    hook = mod.register_forward_pre_hook(stop)
    try:
        i = 0
        with torch.inference_mode():
            while i < len(order):
                j = i + 1
                while j < len(order) and (j - i + 1) * len(seqs[order[j]]) <= batch_tokens:
                    j += 1
                grp = order[i:j]
                Lmax = len(seqs[grp[-1]])
                x = torch.full((len(grp), Lmax), pad, dtype=torch.long, device=model.device)
                for bi, k in enumerate(grp):
                    s = seqs[k]
                    x[bi, :len(s)] = torch.tensor(s, dtype=torch.long, device=model.device)
                model.rows = [rows[k] for k in grp]
                try:
                    model.backbone(input_ids=x, use_cache=False, attention_mask=no_mask)
                except _Stop:
                    pass
                gx = grab.pop("x")
                for bi, k in enumerate(grp):
                    out[k] = gx[bi, :len(seqs[k])].float().cpu()
                i = j
    finally:
        hook.remove()
    return out


def _to(x, device):
    if isinstance(x, torch.Tensor):
        return x.to(device)
    if isinstance(x, (tuple, list)):
        return type(x)(_to(v, device) for v in x)
    return {k: _to(v, device) for k, v in x.items()} if isinstance(x, dict) else x


class Tail:
    """Rows scored from the state that enters block k. An edit that changes nothing before block k leaves that state as
    it was, so the earlier blocks run once, here, and every later score runs blocks k and up only: about half a pass
    at block 12 of 24. On architectures with right-padded causal batching (`_no_mask`), states are captured and replayed
    in length-sorted right-padded batches (`logits_all`) for a 5-10x speedup with exact parity."""
    def __init__(self, model, rows, fmt, k, batch_tokens=4096):
        self.rows, self.k, self.state, self._batches = rows, k, [], None
        no_mask = getattr(model, "_no_mask", None)
        can_batch = no_mask is not None and len(rows) > 1 and getattr(model.device, "type", "cpu") != "cpu"
        if can_batch:
            seqs = [_ids(model, r, fmt) for r in rows]
            order = sorted(range(len(rows)), key=lambda i: len(seqs[i]))
            pad = getattr(getattr(model, "tok", None), "pad_token_id", 0) or 0
            batches, grab = [], {}

            def stop_b(m, args, kwargs):
                h = args[0] if args else kwargs["hidden_states"]
                pe = kwargs.get("position_embeddings")
                grab["h"] = h.detach().cpu()
                grab["pe"] = tuple(t.detach().cpu() for t in pe) if pe is not None else None
                raise _Stop

            hook = model.backbone.layers[k].register_forward_pre_hook(stop_b, with_kwargs=True)
            try:
                i = 0
                with torch.inference_mode():
                    while i < len(order):
                        j = i + 1
                        while j < len(order) and (j - i + 1) * len(seqs[order[j]]) <= batch_tokens:
                            j += 1
                        grp = order[i:j]
                        lens = [len(seqs[idx]) for idx in grp]
                        x = torch.full((len(grp), lens[-1]), pad, dtype=torch.long, device=model.device)
                        for bi, idx in enumerate(grp):
                            s = seqs[idx]
                            x[bi, :len(s)] = torch.tensor(s, dtype=torch.long, device=model.device)
                        model.rows = [rows[idx] for idx in grp]
                        try:
                            model.backbone(input_ids=x, use_cache=False, attention_mask=no_mask)
                        except _Stop:
                            pass
                        batches.append((grp, lens, grab.pop("h"), grab.pop("pe")))
                        i = j
            finally:
                hook.remove()
            self._batches = batches
            # Also populate per-row state lazily only if single-row `logits(model, i)` is called; verify parity on first 3 rows.
            with torch.inference_mode():
                sample = self.logits_all(model)
                self.ok = all(torch.allclose(sample[i], _logits(model, r, fmt).cpu(), atol=1e-2) for i, r in enumerate(rows[:3]))
            if self.ok:
                return
            self._batches = None

        def stop(m, args, kwargs):
            self.state.append(_to((args, kwargs), "cpu"))
            raise _Stop
        hook = model.backbone.layers[k].register_forward_pre_hook(stop, with_kwargs=True)
        try:
            for r in rows:
                try:
                    with torch.inference_mode():
                        _logits(model, r, fmt)
                except _Stop:
                    pass
        finally:
            hook.remove()
        with torch.inference_mode():
            self.ok = all(torch.allclose(self.logits(model, i), _logits(model, r, fmt), atol=1e-3) for i, r in enumerate(rows[:3]))

    def _ensure_single(self, model, i):
        if not self.state and self._batches is not None:
            # Materialize row i from its cached right-padded batch on demand.
            for grp, lens, h_cpu, pe_cpu in self._batches:
                if i in grp:
                    bi = grp.index(i)
                    L = lens[bi]
                    h1 = h_cpu[bi:bi + 1, :L].contiguous()
                    kw = {}
                    if pe_cpu is not None:
                        kw["position_embeddings"] = tuple(t[:, :L].contiguous() for t in pe_cpu)
                    return (h1,), kw
        return self.state[i]

    def logits(self, model, i):
        """Option logits of row i from `model`, which may differ from the model the states were taken on at block k and up."""
        model.rows = [self.rows[i]]
        args, kw = _to(self._ensure_single(model, i), model.device)
        h, rest = (args[0], args[1:]) if args else (kw.pop("hidden_states"), ())
        for layer in model.backbone.layers[self.k:]:
            o = layer(h, *rest, **kw)
            h = o[0] if isinstance(o, tuple) else o
        norm = getattr(model.backbone, "norm", None)
        last = (norm(h) if norm is not None else h)[0, -1]
        return _slot_logits(model, last, len(self.rows[i]["options"]))

    def logits_all(self, model):
        """Option logits for all rows in order, batched when right-padded batches were captured."""
        if self._batches is None:
            with torch.inference_mode():
                return [self.logits(model, i).cpu() for i in range(len(self.rows))]
        out = [None] * len(self.rows)
        norm = getattr(model.backbone, "norm", None)
        with torch.inference_mode():
            for grp, lens, h_cpu, pe_cpu in self._batches:
                model.rows = [self.rows[idx] for idx in grp]
                h = h_cpu.to(model.device)
                pe = tuple(t.to(model.device) for t in pe_cpu) if pe_cpu is not None else None
                for layer in model.backbone.layers[self.k:]:
                    kw = {"position_embeddings": pe} if pe is not None else {}
                    o = layer(h, **kw)
                    h = o[0] if isinstance(o, tuple) else o
                last = torch.stack([h[bi, L - 1] for bi, L in enumerate(lens)])
                if norm is not None:
                    last = norm(last)
                max_opt = max(len(self.rows[idx]["options"]) for idx in grp)
                lg = _slot_logits(model, last, max_opt).float().cpu()
                for bi, idx in enumerate(grp):
                    out[idx] = lg[bi, :len(self.rows[idx]["options"])]
        return out


def keys(model, rows, fmt, mod, stats=None, every=False):
    """Inputs of `mod` at the written position of each row: [rows, neurons]. With `stats` ({"sum", "n"}), the row's
    other positions (`every`: all of them) join the protection covariance."""
    out = []
    part = torch.zeros(mod.in_features, mod.in_features, device=model.device) if stats is not None else None
    xs = reach_batch(model, rows, fmt, mod)
    for n, (r, k_cpu) in enumerate(zip(rows, xs)):
        at = len(k_cpu) + _at(model, r, fmt)
        out.append(k_cpu[at])
        if stats is not None:
            rest = (k_cpu if every else torch.cat([k_cpu[:at], k_cpu[at + 1:]])).to(model.device)
            part += rest.T @ rest
            stats["n"] += len(rest)
            if n % 100 == 99 or n == len(rows) - 1:  # float32 on the device, summed in float64 on the CPU
                stats["sum"] += part.cpu().double(); part.zero_()
    return torch.stack(out)


def _bump(layer, vec):
    """While registered, the block's output at one position is its own plus a vector; vec() gives (vector, position)
    or None for untouched."""
    def fn(mod, inp, o):
        if vec() is None:
            return None
        v, at = vec()
        h = o[0] if isinstance(o, tuple) else o
        add = torch.zeros_like(h)
        add[0, at] = v.to(h.dtype)
        return (h + add, *o[1:]) if isinstance(o, tuple) else h + add
    return layer.register_forward_hook(fn)


def _tail_forward(model, layers, state, bump=None, n_opts=None):
    """Run decoder layers[k:] + norm + head from a captured (args, kwargs) state; optionally add bump=(vec, at)."""
    args, kw = _to(state, model.device)
    h, rest = (args[0], args[1:]) if args else (kw.pop("hidden_states"), ())
    if bump is not None:
        v, at = bump
        add = torch.zeros_like(h)
        add[0, at] = v.to(h.dtype)
        h = h + add
    for lyr in layers:
        o = lyr(h, *rest, **kw)
        h = o[0] if isinstance(o, tuple) else o
    norm = getattr(model.backbone, "norm", None)
    last = (norm(h) if norm is not None else h)[0, -1]
    if n_opts is not None:
        return _slot_logits(model, last, n_opts)
    return model.head(last).float()


def _vec_reg(D, norm, ortho=0.0, wd=0.0):
    """Optional decorrelation + minimum-norm regularization on label vectors D."""
    reg = torch.zeros((), device=D.device, dtype=torch.float32)
    if ortho and len(D) > 1:
        Du = torch.nn.functional.normalize(D, dim=-1, eps=1e-6)
        gram = Du @ Du.T
        eye = torch.eye(len(D), device=D.device)
        reg = reg + float(ortho) * (gram - eye).pow(2).mean()
    if wd:
        reg = reg + float(wd) * (D.pow(2).sum(-1).mean() / max(norm * norm, 1e-6))
    return reg


def vectors(model, rows, fmt, layer, labels, passes=8, cap=0.6, batch=8, log=print, ortho=0.0, wd=0.0):
    """[labels, hidden]: for each label, the vector whose addition at the answer position after `layer` makes the model
    pick it. Gradient descent on these rows only; the model's weights get no gradient step.

    Fast path: captures the hidden state leaving `layer` once (inference mode / Metal GDN) and runs all `passes`
    epochs through only the tail blocks after `layer`, avoiding recomputing frozen earlier blocks and re-tokenizing."""
    ats = [_at(model, r, fmt) for r in rows]
    labs = [labels.index(r["gold"]) for r in rows]
    golds = [r["options"].index(r["gold"]) for r in rows]
    n_opts = [len(r["options"]) for r in rows]
    n_steps = max(1, passes * ((len(rows) + batch - 1) // batch))

    # Try prefix-cached tail path when `layer` is a decoder block with at least one layer after it.
    tail_layers, cached = None, None
    bb_layers = getattr(model.backbone, "layers", None)
    if bb_layers is not None:
        idx = next((i for i, m in enumerate(bb_layers) if m is layer), None)
        if idx is not None and idx + 1 < len(bb_layers):
            tail_layers = list(bb_layers[idx + 1:])
            states = []

            def stop(m, args, kwargs):
                states.append(_to((args, kwargs), "cpu"))
                raise _Stop
            hk = bb_layers[idx + 1].register_forward_pre_hook(stop, with_kwargs=True)
            try:
                for r in rows:
                    try:
                        with torch.inference_mode():
                            _logits(model, r, fmt)
                    except _Stop:
                        pass
            finally:
                hk.remove()
            if len(states) == len(rows):
                with torch.inference_mode():
                    ok = all(
                        torch.allclose(
                            _tail_forward(model, tail_layers, states[i], n_opts=n_opts[i]),
                            _logits(model, rows[i], fmt), atol=1e-3,
                        )
                        for i in range(min(2, len(rows)))
                    )
                if ok:
                    cached = states

    if cached is not None:
        norms = []
        for i in range(min(40, len(rows))):
            args, kw = cached[i]
            h0 = args[0] if args else kw["hidden_states"]
            norms.append(float(h0[0, ats[i]].float().norm()))
        norm = sum(norms) / len(norms)
        D = torch.zeros(len(labels), model.head.in_features, device=model.device, requires_grad=True)
        opt = torch.optim.Adam([D], lr=0.03 * norm / D.shape[1] ** 0.5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, n_steps, eta_min=0.005 * norm / D.shape[1] ** 0.5)
        rng, indices = random.Random(0), list(range(len(rows)))
        for ep in range(passes):
            order, hit = indices[:], 0
            rng.shuffle(order)
            for b in range(0, len(order), batch):
                opt.zero_grad(set_to_none=True)
                for i in order[b:b + batch]:
                    model.rows = [rows[i]]
                    lg = _tail_forward(model, tail_layers, cached[i], (D[labs[i]], ats[i]), n_opts=n_opts[i])
                    (-torch.log_softmax(lg, -1)[golds[i]] / batch).backward()
                    hit += int(lg.argmax()) == golds[i]
                if ortho or wd:
                    _vec_reg(D, norm, ortho, wd).backward()
                opt.step(); sched.step()
                with torch.no_grad():
                    D.mul_((cap * norm / D.norm(dim=-1, keepdim=True).clamp(min=1e-6)).clamp(max=1.0))
            if model.device.type == "mps":
                torch.mps.empty_cache()
            log(f"label vectors, pass {ep + 1}/{passes}: {hit / len(order):.3f} right while fitting")
        return D.detach()

    # Fallback: full-model hook path (synthetic test models or non-standard blocks)
    size = {}
    hook = layer.register_forward_hook(lambda m, i, o: size.__setitem__("h", (o[0] if isinstance(o, tuple) else o)[0]))
    norms = []
    for r, at in zip(rows[:40], ats[:40]):
        with torch.inference_mode():
            _logits(model, r, fmt)
        norms.append(float(size["h"][at].float().norm()))
    hook.remove()
    norm = sum(norms) / len(norms)  # the typical size of the state a vector joins
    D = torch.zeros(len(labels), model.head.in_features, device=model.device, requires_grad=True)
    opt = torch.optim.Adam([D], lr=0.03 * norm / D.shape[1] ** 0.5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, n_steps, eta_min=0.005 * norm / D.shape[1] ** 0.5)
    cur, rng, indices = {}, random.Random(0), list(range(len(rows)))
    hook = _bump(layer, lambda: cur.get("v"))
    try:
        for ep in range(passes):
            order, hit = indices[:], 0
            rng.shuffle(order)
            for b in range(0, len(order), batch):
                opt.zero_grad(set_to_none=True)
                for i in order[b:b + batch]:
                    cur["v"] = (D[labs[i]], ats[i])
                    lg = _logits(model, rows[i], fmt)
                    (-torch.log_softmax(lg, -1)[golds[i]] / batch).backward()
                    hit += int(lg.argmax()) == golds[i]
                if ortho or wd:
                    _vec_reg(D, norm, ortho, wd).backward()
                opt.step(); sched.step()
                with torch.no_grad():  # no vector larger than cap times the state it joins
                    D.mul_((cap * norm / D.norm(dim=-1, keepdim=True).clamp(min=1e-6)).clamp(max=1.0))
            if model.device.type == "mps":
                torch.mps.empty_cache()
            log(f"label vectors, pass {ep + 1}/{passes}: {hit / len(order):.3f} right while fitting")
    finally:
        hook.remove()
    return D.detach()


def ceiling(model, rows, fmt, layer, labels, D):
    """Accuracy when each row's true label vector is added by hand: what a perfect write could reach."""
    cur = {}
    hook = _bump(layer, lambda: cur.get("v"))
    try:
        hit = []
        for r in rows:
            cur["v"] = (D[labels.index(r["gold"])], _at(model, r, fmt))
            with torch.inference_mode():
                hit.append(int(_logits(model, r, fmt).argmax()) == r["options"].index(r["gold"]))
    finally:
        hook.remove()
    return sum(hit) / len(hit)


def columns(K, cov, n=None):
    """The columns a write may touch: all of them, or the `n` that fire most at the task's answers relative to
    everywhere else (mean k^2 over the protection covariance's diagonal; the rule of the engine_transfer notebook)."""
    if not n:
        return torch.arange(K.shape[1])
    return (K.pow(2).mean(0) / cov.diagonal().clamp(min=1e-12)).topk(n).indices.sort().values


def solve(K, V, K_protect, cov, lam):
    """dW [hidden, neurons] with dW k = v on the solve keys, 0 on the protected answer keys, small where `cov` is large."""
    M = K.T @ K + lam * len(K) * cov
    if len(K_protect):
        M = M + len(K) / len(K_protect) * K_protect.T @ K_protect
    M = M + 1e-6 * M.diagonal().mean() * torch.eye(len(M))  # a neuron that never fired has an empty row: write nothing there
    return torch.linalg.solve(M.double(), (K.T @ V).double()).T.float()


def model_of(cfg):
    """The config's model with its weights frozen."""
    m = cfg["model"]
    model = cap_mod.Model(m["path"], m.get("revision"), layers=m.get("layers", "auto"), device=m.get("device"),
                          dtype=m.get("dtype", "bfloat16"), chat_template=m.get("chat_template", "qwen3_5"))
    for p in list(model.backbone.parameters()) + list(model.head.parameters()):
        p.requires_grad_(False)
    return model


def setup(cfg, out):
    """The model and the rows a write may read: (model, labels, solve rows, held rows, vector rows, protected rows)."""
    from . import pipeline
    wc, fmt = cfg.get("write", {}), cfg["task"]["state_format"]
    assert os.path.exists(os.path.join(out, "train.jsonl")), "run `wisetrim-lab run <config> --stage prepare` first"
    train = data.load(os.path.join(out, "train.jsonl"))
    random.Random(0).shuffle(train)
    labels = sorted(train[0]["options"])
    assert all(sorted(r["options"]) == labels for r in train), "write needs one fixed label set for the task"
    model = model_of(cfg)
    short = lambda rows: [r for r in rows if len(_ids(model, r, fmt)) <= wc.get("max_tokens", 512)]
    n = wc.get("n", 3000)
    solve_rows, held, seen, small = short(train[:n]), short(train[n:n + 300]), collections.Counter(), []
    for r in short(train[n + 300:]):
        if seen[r["gold"]] < wc.get("per_label", 30):
            seen[r["gold"]] += 1; small.append(r)
    assert held and len(seen) == len(labels), "too few train rows: after `n` solve rows, 300 held rows and some rows of every label are needed"
    # other tasks: the retention files minus the conversations their dev and sealed sets measure on, and the protect files
    spent = {(r["task_id"], r["group_id"]) for i in range(len(cfg.get("retention", {}).get("rows", []))) for k in ("dev", "seal")
             for r in data.load(os.path.join(out, f"retention_{i}_{k}.jsonl"))}
    other = [r for p in cfg.get("retention", {}).get("rows", []) for r in data.load(p)
             if r["task_id"] != cfg["task"]["id"] and (r["task_id"], r["group_id"]) not in spent]
    random.Random(1).shuffle(other)
    extra = [r for p in wc.get("protect", []) for r in data.load(p)]
    pipeline.refuse_sealed(out, extra)
    protect = short(other[:300] + extra)
    if not protect:
        print("no [retention] and no [write] protect rows: nothing stops the write from firing on other tasks (it changed 31% of their answers in H78)")
    return model, labels, solve_rows, held, small, protect


def main(cfg, out):
    wc, fmt = cfg.get("write", {}), cfg["task"]["state_format"]
    model, labels, solve_rows, held, small, protect = setup(cfg, out)
    block = wc.get("block", len(model.backbone.layers) // 2)
    layer, mod = model.backbone.layers[block], model.backbone.layers[block].mlp.down_proj
    D = vectors(model, small, fmt, layer, labels, wc.get("passes", 8), wc.get("cap", 0.6))
    ceil = ceiling(model, held, fmt, layer, labels, D)
    stats = {"sum": torch.zeros(mod.in_features, mod.in_features, dtype=torch.float64), "n": 0}
    K = keys(model, solve_rows, fmt, mod, stats)
    Ko = keys(model, protect, fmt, mod, stats, every=True) if protect else torch.zeros(0, mod.in_features)
    V = torch.stack([D[labels.index(r["gold"])] for r in solve_rows]).cpu()
    cov = (stats["sum"] / stats["n"]).float()
    cols = columns(K, cov, wc.get("columns"))
    dW = solve(K[:, cols], V, Ko[:, cols], cov[cols][:, cols], wc.get("lam", 3.0))
    aim = (keys(model, held, fmt, mod)[:, cols] @ dW.T @ D.cpu().T).argmax(-1)
    right = sum(labels[int(a)] == r["gold"] for a, r in zip(aim, held)) / len(held)
    path = os.path.join(out, "write.pt")
    torch.save({"module": f"layers.{block}.mlp.down_proj", "columns": cols, "delta": dW}, path)
    print(f"block {block}: {len(small)} rows for {len(labels)} label vectors, ceiling {ceil:.3f} on {len(held)} held train rows; "
          f"solved on {len(solve_rows)} rows with {len(protect)} protected rows; the write points at the right label on {right:.3f} of the held rows")
    if ceil < 0.8:
        print("a ceiling under 0.8 means the label vectors do not steer the model at this block: try another [write] block or a larger cap")
    print(f'''saved {path}. Screen the dose on dev; the retention columns of the search show what it costs other tasks:

[search]
edit = "wisetrim_lab.edits:add_columns"
args = {{ path = "{path}" }}
grid = {{ dose = [0.5, 0.75, 1.0] }}''')
