"""Edit primitives. Each is an edit function for a [[candidate]] (`edit = "wisetrim_lab.edits:<name>"`): it receives the
loaded model (model.backbone, model.head, model.tok, model.dtype) on CPU and changes weights in place.

- task_arith       W += t * (D - B) for one donor D (B = the model itself by default, which is WiSE); lines ramps t by depth
- ablate_direction remove a unit direction r from everything that writes to the residual stream: W -= r (r^T W)
- scale_columns    multiply chosen input columns (neurons) of matching linear layers by a factor
- add_columns      add a solved write to columns of one linear layer (`wisetrim-lab write`)
- graft            replace a few neurons of one MLP by fitted, gated ones (`wisetrim-lab graft`)
- ungraft          put back the neurons a graft replaced
- apply            add_columns or graft, by what the file holds (`wisetrim-lab explore` writes both kinds)
- prune            zero the neurons a census ranks idlest in every block (`wisetrim-lab census`)

Checks every primitive applies: only floating-point tensors change; donor and model have the same tensor names and
shapes, the same tied-weight layout and the same vocabulary; a hub donor needs a pinned revision; arithmetic is
float32, chunk by chunk, rounded once. (Several donors and TIES are deferred: summing task vectors without rounding
between them, or electing signs across them, needs them all at once, which does not fit the laptop budget without
streaming tensors from disk.)
"""
import gc
import os
import hashlib
import re

import torch

from .capture import load_lm, pinned, rows, tensors


def _vocab_sha(tok):
    return hashlib.sha256(repr(sorted(tok.get_vocab().items())).encode()).hexdigest()


def sha(gate):
    """Identity of neurons by their gate rows, as bfloat16 so a float32 load of the same checkpoint matches."""
    return hashlib.sha256(gate.detach().to(torch.bfloat16).float().cpu().numpy().tobytes()).hexdigest()[:16]


def rows_sha(mlp, idx):
    """Identity of the neurons a graft replaces."""
    return sha(mlp.gate_proj.weight[idx])


def _ties(mods):
    """Groups of names sharing one storage (a tied head shows as one name in tensors(); this records which)."""
    by = {}
    for i, m in enumerate(mods):
        for k, v in m.state_dict(keep_vars=True).items():
            by.setdefault(v.data_ptr(), []).append(f"{i}.{k}")
    return sorted(sorted(v) for v in by.values() if len(v) > 1)


def load_donor(model, path, revision=None):
    """{name: tensor} of a donor checkpoint, checked against the model: names, shapes, ties and vocabulary."""
    allow_unpinned = os.environ.get("WISETRIM_ALLOW_UNPINNED") == "1"
    assert pinned(revision) or os.path.isdir(path) or allow_unpinned, \
        f"donor {path}: pin a 40-hex commit for a hub checkpoint (or set WISETRIM_ALLOW_UNPINNED=1)"
    db, dh, dt = load_lm(path, revision, model.dtype)
    assert _vocab_sha(dt) == _vocab_sha(model.tok), f"{path}: vocabulary differs from the model's; merge refused"
    assert _ties((db, dh)) == _ties((model.backbone, model.head)), f"{path}: tied-weight layout differs from the model's"
    mine, theirs = tensors((model.backbone, model.head)), tensors((db, dh))
    assert mine.keys() == theirs.keys(), f"{path}: tensor names differ, e.g. {sorted(mine.keys() ^ theirs.keys())[:3]}"
    for k, w in mine.items():
        assert theirs[k].shape == w.shape, f"{path}: shape differs at {k}"
    return theirs


def _floats(model, include=None):
    pat = re.compile(include) if include else None
    return {k: w for k, w in tensors((model.backbone, model.head)).items() if w.is_floating_point() and (pat is None or pat.search(k))}


def _depth(k, n):
    """Position 0..1 of a tensor by block; embeddings sit at 0, other unblocked tensors (final norm, head) at 1. A tied
    head is the embedding tensor, so it sits at 0 too."""
    m = re.search(r"layers\.(\d+)\.", k)
    return int(m.group(1)) / max(n - 1, 1) if m else 0.0 if "embed" in k else 1.0


def task_arith(model, donor, t, revision=None, base=None, base_revision=None, include=None, lines=None):
    """W += t * (D - B). Without a base, B is W itself: W moves toward the donor, and t = 0.5 is WiSE. With a base, the
    donor's task vector D - B is added (memory: the model, its CPU copy for edit size, the donor and the base).
    lines = f ramps t with depth (LiNeS, Wang et al. 2025): f * t at the embeddings and first block, t at the last block
    of the model (not of `include`); an untied head gets t, a tied one is the embedding and gets f * t."""
    D = load_donor(model, donor, revision)
    B = load_donor(model, base, base_revision) if base else None
    F = _floats(model, include)
    n = len(model.backbone.layers) if lines is not None else 0
    for k, w in F.items():
        tk = float(t) if lines is None else float(t) * (lines + (1 - lines) * _depth(k, n))
        for a, x, b in zip(rows(w), rows(D[k]), rows(B[k] if B else w)):
            a.copy_((a.float() + tk * (x.float() - b.float())).to(a.dtype))
    del D, B
    gc.collect()


def _writers(model, hidden):
    """Linear layers whose output is the residual stream (attention and MLP output projections)."""
    return [(n, m) for n, m in model.backbone.named_modules() if isinstance(m, torch.nn.Linear) and m.out_features == hidden
            and re.search(r"(o_proj|out_proj|down_proj|dense_4h_to_h|c_proj)$", n)]


def ablate_direction(model, direction, layers=None, embeddings=True):
    """Orthogonalise every residual writer against r (a .pt file holding a 1-D tensor, or a list): W -= r r^T W.
    layers limits it to blocks by index; embeddings also removes r from the input embedding rows."""
    r = (torch.load(direction, weights_only=True) if isinstance(direction, str) else torch.tensor(direction)).float().flatten()
    assert torch.isfinite(r).all() and r.norm() > 0, "direction must be finite and non-zero"
    r = r / r.norm()
    hit = 0
    for n, m in _writers(model, r.numel()):
        li = re.search(r"layers\.(\d+)\.", n)
        if layers is not None and (li is None or int(li.group(1)) not in layers):
            continue
        W = m.weight  # [hidden, in]: output rows live in the residual space
        W.copy_((W.float() - torch.outer(r, r @ W.float())).to(W.dtype))
        if m.bias is not None:
            m.bias.copy_((m.bias.float() - r * (r @ m.bias.float())).to(m.bias.dtype))
        hit += 1
    assert hit, "no residual writer matched (o_proj, out_proj, down_proj, ... with the direction's size); nothing was ablated"
    if embeddings:
        E = model.backbone.get_input_embeddings().weight  # [vocab, hidden]; a tied head is the same storage, so done once
        for a in rows(E):
            a.copy_((a.float() - torch.outer(a.float() @ r, r)).to(a.dtype))


def scale_columns(model, module, columns, factor):
    """Multiply input columns `columns` of every linear layer whose name matches the regex `module` by `factor`:
    for an MLP down projection this scales those neurons' contribution."""
    pat, n = re.compile(module), 0
    for name, m in model.backbone.named_modules():
        if isinstance(m, torch.nn.Linear) and pat.search(name):
            m.weight[:, columns] = (m.weight[:, columns].float() * factor).to(m.weight.dtype)
            n += 1
    assert n, f"no linear layer matches {module!r}"


def add_columns(model, path, dose=1.0):
    """W[:, columns] += dose * delta on one linear layer, from a file {module, columns, delta}: how a solved edit (a
    closed-form least-squares write into a few MLP columns, H67) enters as a candidate."""
    d = torch.load(path, weights_only=True)
    w = dict(model.backbone.named_modules())[d["module"]].weight
    assert d["delta"].shape == (w.shape[0], len(d["columns"])), "delta must be [outputs, columns]"
    cols = d["columns"].to(w.device)  # the model may already sit on its device (a script that edits and restores in place)
    w[:, cols] = (w[:, cols].float() + dose * d["delta"].float().to(w.device)).to(w.dtype)



@torch.no_grad()
def _graft_one(model, entry, dose=1.0, label=""):
    mlp = model.backbone.layers[entry["block"]].mlp
    was = entry.get("was")
    assert was is None or rows_sha(mlp, entry["neurons"]) in ([was] if isinstance(was, str) else was), \
        f"{label} was built for another checkpoint, or is already pasted: the neurons it replaces are not the ones it saw"
    if "repair" in entry:
        w = mlp.down_proj.weight
        w.copy_((w.float() + entry["repair"].to(w.device)).to(w.dtype))
    for lin, w in ((mlp.gate_proj, entry["gate"]), (mlp.up_proj, entry["up"])):
        lin.weight[entry["neurons"]] = w.to(lin.weight.dtype).to(lin.weight.device)
    scale = dose if entry.get("scale_dose", True) else (0.0 if dose == 0.0 else 1.0)
    mlp.down_proj.weight[:, entry["neurons"]] = (scale * entry["down"]).to(mlp.down_proj.weight.dtype).to(mlp.down_proj.weight.device)


def graft(model, path, dose=1.0):
    """N neurons of one MLP (or a co-designed multi-block cascade under `blocks`) get new input rows and output
    columns, from a file {block, neurons, gate, up, down} or {blocks: [...]} (`wisetrim-lab graft`)."""
    d = torch.load(path, weights_only=True) if isinstance(path, str) else path
    if "blocks" in d:
        for entry in d["blocks"]:
            _graft_one(model, entry, dose=dose, label=str(path))
    else:
        _graft_one(model, d, dose=dose, label=str(path))


@torch.no_grad()
def _ungraft_one(model, entry, label=""):
    mlp, idx = model.backbone.layers[entry["block"]].mlp, entry["neurons"]
    assert "old" in entry and "repair" not in entry, f"{label} cannot be undone: it carries no `old` rows, or was pasted with repair"
    g = mlp.gate_proj.weight
    assert torch.equal(g[idx].cpu(), entry["gate"].to(g.dtype)), f"{label} is not the graft in this model"
    for lin, w in ((mlp.gate_proj, entry["old"][0]), (mlp.up_proj, entry["old"][1])):
        lin.weight[idx] = w.to(lin.weight.dtype).to(lin.weight.device)
    mlp.down_proj.weight[:, idx] = entry["old"][2].to(mlp.down_proj.weight.dtype).to(mlp.down_proj.weight.device)


def ungraft(model, path):
    """Put back the neurons a single-block or multi-block graft replaced, from the `old` rows its file carries."""
    d = torch.load(path, weights_only=True) if isinstance(path, str) else path
    if "blocks" in d:
        for entry in reversed(d["blocks"]):
            _ungraft_one(model, entry, label=str(path))
    else:
        _ungraft_one(model, d, label=str(path))


def _linear(w):
    lin = torch.nn.Linear(w.shape[1], w.shape[0], bias=False, device=w.device, dtype=w.dtype)
    lin.weight.data = w
    lin.weight.requires_grad_(False)
    return lin


def widen(model, path, dose=1.0):
    """New neurons appended to one MLP, from a file {block, append, gate, up, down} (`wisetrim-lab lookup`): the three
    matrices grow by N rows or columns and no existing weight changes, so the untouched model is the control. For an
    edit with more units than the block has idle (H117l: 2,264 at block 4). The block's MLP is then wider than the
    model's config says: serve the checkpoint with this edit applied at load."""
    d = torch.load(path, weights_only=True)
    mlp = model.backbone.layers[d["block"]].mlp
    assert all(getattr(mlp, k).bias is None for k in ("gate_proj", "up_proj", "down_proj")), "widen needs an MLP without biases"
    assert d.get("width") in (None, mlp.gate_proj.out_features), f"{path} was built for an MLP {d.get('width')} wide, or is already added: this one is {mlp.gate_proj.out_features}"
    for k, extra, dim in (("gate_proj", d["gate"], 0), ("up_proj", d["up"], 0), ("down_proj", dose * d["down"], 1)):
        w = getattr(mlp, k).weight.data
        setattr(mlp, k, _linear(torch.cat([w, extra.to(w.dtype).to(w.device)], dim)))


def narrow(model, path):
    """Take out the neurons `widen` added: the model is the untouched one again, bit for bit."""
    d = torch.load(path, weights_only=True)
    mlp, n = model.backbone.layers[d["block"]].mlp, len(d["gate"])
    g = mlp.gate_proj.weight.data
    assert torch.equal(g[-n:].cpu(), d["gate"].to(g.dtype)), f"{path} is not the edit at the end of this MLP"
    for k, dim in (("gate_proj", 0), ("up_proj", 0), ("down_proj", 1)):
        w = getattr(mlp, k).weight.data
        setattr(mlp, k, _linear((w[:-n] if dim == 0 else w[:, :-n]).clone()))


def apply(model, path, dose=1.0):
    """A file from `write`, `graft`, `cascade`, `explore` or `lookup`, whichever kind it is: one search grid can then
    hold them all. A list of files is one candidate made of several edits (grafts at several blocks), applied in order."""
    for f in [path] if isinstance(path, str) else path:
        d = torch.load(f, weights_only=True)
        (widen if d.get("append") else graft if ("neurons" in d or "blocks" in d) else add_columns)(model, f, dose)


def patch(model, path, k, factor=0.2, guard=1.0, seed=None):
    """Scale by `factor` the k MLP neurons that `wisetrim-lab locate` ranked highest: harm to the wanted answers minus
    `guard` times how much retention rows lean on the neuron. With `seed`, the same number of random neurons in the
    same blocks instead: the control every patch needs beside it."""
    d = torch.load(path, weights_only=True)
    score = d["harm"] - guard * d["keep"]
    top = torch.topk(score.flatten(), k).indices
    blk, col = top // score.shape[1], top % score.shape[1]
    mods = dict(model.backbone.named_modules())
    for b in blk.unique().tolist():
        cols = col[blk == b]
        if seed is not None:
            cols = torch.randperm(score.shape[1], generator=torch.Generator().manual_seed(seed + b))[:len(cols)]
        w = mods[d["module"].format(b)].weight
        w[:, cols] = (w[:, cols].float() * factor).to(w.dtype)


def prune(model, path, share=None, by="energy", seed=None, under=None):
    """Zero the output column of the MLP neurons a census ranks lowest (`wisetrim-lab census`): by = "energy" is how
    much a neuron adds to the residual stream, "keep" how much the model's own answers move with it. `share`: that
    share of every block. `under`: instead, every neuron below that fraction of its block's mean score, so a block
    with no idle neurons loses none (H112: the same share everywhere costs answers at 5%; the idle neurons sit in
    the last blocks). With `seed`, as many random neurons per block instead: the control. A zeroed neuron writes
    nothing, so its rows and column can be dropped from the checkpoint; take the census on the model as it will ship,
    or a graft's own neurons count as idle."""
    S = torch.load(path, weights_only=True)[by]
    assert S.shape[0] == len(model.backbone.layers), f"{path} is a census of another model: {S.shape[0]} blocks"
    assert (share is None) != (under is None), "prune takes share or under, one of them"
    for b, layer in enumerate(model.backbone.layers):
        w = layer.mlp.down_proj.weight
        k = int(round(share * S.shape[1])) if under is None else int((S[b] < under * S[b].mean()).sum())
        idx = torch.randperm(S.shape[1], generator=torch.Generator().manual_seed(seed + b))[:k] if seed is not None else S[b].argsort()[:k]
        w[:, idx.to(w.device)] = 0
