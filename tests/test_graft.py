"""graft.fit + edits.graft: a few gated neurons give the label vector where the task is and stay silent elsewhere."""
import types

import pytest
import torch
import torch.nn.functional as F

from wisetrim_lab import edits, graft


class Mlp(torch.nn.Module):
    def __init__(self, d=12, w=24):
        super().__init__()
        self.gate_proj, self.up_proj, self.down_proj = (torch.nn.Linear(a, b, bias=False) for a, b in ((d, w), (d, w), (w, d)))

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def data(seed, n=300):
    """Task rows and another task's rows share a large "answer position" direction; only the task's rows carry a label direction."""
    g = torch.Generator().manual_seed(seed)
    lab = torch.randint(0, 3, (n,), generator=g)
    e = torch.eye(12)
    X = 3 * e[0] + 2 * e[1 + lab] + 0.1 * torch.randn(n, 12, generator=g)
    Xneg = 3 * e[0] + 2 * e[4 + lab] + 0.1 * torch.randn(n, 12, generator=g)
    return X, lab, Xneg


def test_the_graft_writes_the_label_vector_on_the_task_and_stays_silent_on_another_task(tmp_path):
    X, lab, Xneg = data(0)
    Xh, labh, Xnh = data(1)
    V = 2 * torch.eye(12)[9:12]  # three label vectors
    size = {}
    for name, lam in (("bare", 0.0), ("guarded", 10.0)):
        G, U, Dn = graft.fit(X, V[lab], Xneg, 8, lam, steps=1500, log=lambda s: None)
        assert ((graft.net(Xh, G, U, Dn) @ V.T).argmax(-1) == labh).float().mean() > 0.95  # held rows of the task: the right vector
        size[name] = float(graft.net(Xnh, G, U, Dn).norm(dim=-1).mean() / V.norm(dim=-1).mean())
    assert size["guarded"] < 0.05 and size["guarded"] < 0.2 * size["bare"]  # the regression: without the "elsewhere" term it fires on the other task
    # as weights: pasted over dead neurons, the MLP's output moves by exactly what the fitted network gives
    torch.manual_seed(0)
    mlp = Mlp()
    for p in mlp.parameters():
        p.requires_grad_(False)
    idx = torch.arange(8)
    mlp.down_proj.weight[:, idx] = 0
    old = mlp(Xh)
    torch.save({"block": 0, "neurons": idx, "gate": G, "up": U, "down": Dn}, tmp_path / "graft.pt")
    edits.graft(types.SimpleNamespace(backbone=types.SimpleNamespace(layers=[types.SimpleNamespace(mlp=mlp)])), str(tmp_path / "graft.pt"))
    assert torch.allclose(mlp(Xh) - old, graft.net(Xh, G, U, Dn), atol=1e-4)


def test_balance_makes_a_small_family_count_as_much_as_a_large_one():
    X = torch.cat([torch.zeros(20, 3), 5 + torch.zeros(2, 3)]) + 0.01 * torch.randn(22, 3, generator=torch.Generator().manual_seed(0))
    rows = [{"task_id": "big"}] * 20 + [{"task_id": "small"}] * 2
    assert graft.weights(X, rows, "rows").tolist() == [1.0] * 22
    for how in ("tasks", "clusters"):  # clusters finds the two groups without their names
        w = graft.weights(X, rows, how, k=2)
        assert abs(float(w[:20].sum() - w[20:].sum())) < 1e-4 and abs(float(w.mean()) - 1) < 1e-5, how


def test_repair_lets_the_other_neurons_stand_in_for_the_ones_given_up(tmp_path):
    torch.manual_seed(0)
    mlp = Mlp()
    for p in mlp.parameters():
        p.requires_grad_(False)
    idx = torch.arange(4)
    for lin in (mlp.gate_proj, mlp.up_proj):
        lin.weight[idx] = lin.weight[idx + 4]  # neurons 0-3 fire exactly as 4-7 do: the others can stand in for them
    X = torch.randn(400, 12)
    old, model = mlp(X), types.SimpleNamespace(backbone=types.SimpleNamespace(layers=[types.SimpleNamespace(mlp=mlp)]))
    file = {"block": 0, "neurons": idx, "gate": torch.zeros(4, 12), "up": torch.zeros(4, 12), "down": torch.zeros(12, 4)}
    W = {k: getattr(mlp, k).weight.clone() for k in ("gate_proj", "up_proj", "down_proj")}
    lost = {}
    for name, extra in (("bare", {}), ("repaired", {"repair": graft.repair(mlp, X, idx, ridge=1e-6)})):
        torch.save({**file, **extra}, tmp_path / "g.pt")
        edits.graft(model, str(tmp_path / "g.pt"))
        lost[name] = float((mlp(X) - old).norm() / old.norm())
        for k, w in W.items():
            getattr(mlp, k).weight.copy_(w)
    assert lost["bare"] > 0.1 and lost["repaired"] < 0.01  # the regression: without the repair the MLP's own output is lost with the neurons


def test_solo_makes_each_unit_silent_instead_of_two_units_cancelling_and_noise_makes_the_fit_hold_off_its_rows():
    X, lab, Xneg = data(0)
    V = 2 * torch.eye(12)[9:12]
    firing = lambda G, U, Dn, x: float(((F.silu(x @ G.T) * (x @ U.T)).pow(2) @ Dn.pow(2).sum(0)).mean())  # each unit by itself
    plain = graft.fit(X, V[lab], Xneg, 8, 10.0, steps=1500, log=lambda s: None)
    solo = graft.fit(X, V[lab], Xneg, 8, 10.0, steps=1500, log=lambda s: None, solo=1.0)
    assert firing(*solo, Xneg) < 0.5 * firing(*plain, Xneg)
    few = torch.arange(6)  # two rows per label: a fit that can hang on its exact rows
    shaken = X[:200] + 0.3 * torch.randn(200, 12, generator=torch.Generator().manual_seed(3))
    err = lambda fit: float((graft.net(shaken, *fit) - V[lab[:200]]).norm() / V[lab[:200]].norm())
    exact = graft.fit(X[few], V[lab[few]], Xneg, 8, 10.0, steps=1500, log=lambda s: None)
    jitter = graft.fit(X[few], V[lab[few]], Xneg, 8, 10.0, steps=1500, log=lambda s: None, noise=0.1)
    assert err(jitter) < 0.8 * err(exact)


def test_keep_leaves_the_neurons_old_work_in_place_where_the_graft_is_silent():
    X, lab, Xneg = data(0)
    V = 2 * torch.eye(12)[9:12]
    torch.manual_seed(0)
    mlp = Mlp()
    old = tuple(w.detach().clone() for w in (mlp.gate_proj.weight[:8], mlp.up_proj.weight[:8], mlp.down_proj.weight[:, :8]))  # live neurons
    was = graft.net(Xneg, *old)
    lost = {}
    for name, keep in (("overwrite", None), ("keep", old)):
        G, U, Dn = graft.fit(X, V[lab], Xneg, 8, 10.0, steps=1500, log=lambda s: None, keep=keep)
        assert (((graft.net(X, G, U, Dn) - (graft.net(X, *old) if keep else 0)) @ V.T).argmax(-1) == lab).float().mean() > 0.95  # the skill is written either way
        lost[name] = float((graft.net(Xneg, G, U, Dn) - was).norm() / was.norm())
    assert lost["overwrite"] > 0.9 and lost["keep"] < 0.3  # the regression: started from scratch, the fit throws the neurons' own output away


def test_a_graft_refuses_a_checkpoint_it_was_not_built_for_and_a_second_paste(tmp_path):
    torch.manual_seed(0)
    mine, other = Mlp(), Mlp()
    for p in list(mine.parameters()) + list(other.parameters()):
        p.requires_grad_(False)
    idx = torch.arange(4)
    model = lambda m: types.SimpleNamespace(backbone=types.SimpleNamespace(layers=[types.SimpleNamespace(mlp=m)]))
    torch.save({"block": 0, "neurons": idx, "gate": torch.ones(4, 12), "up": torch.ones(4, 12), "down": torch.ones(12, 4),
                "was": edits.rows_sha(mine, idx)}, tmp_path / "graft.pt")
    with pytest.raises(AssertionError, match="another checkpoint"):  # the regression: same shapes, other weights, pasted silently
        edits.graft(model(other), str(tmp_path / "graft.pt"))
    edits.graft(model(mine), str(tmp_path / "graft.pt"))
    with pytest.raises(AssertionError, match="already pasted"):
        edits.graft(model(mine), str(tmp_path / "graft.pt"))


def test_label_offsets_move_the_answer_toward_the_labels_the_model_under_picks():
    from wisetrim_lab import write
    torch.manual_seed(0)
    y = torch.tensor([0] * 60 + [1] * 30 + [2] * 10)
    L = torch.randn(100, 3) + torch.tensor([-2.0, 0.0, 1.0])  # the model leans away from the commonest label
    b = write.offsets(L, y)
    assert b.argmax() == 0 and ((L + b).argmax(-1) == y).float().mean() > (L.argmax(-1) == y).float().mean() + 0.2


def test_an_update_starts_from_the_earlier_fit_and_a_grown_graft_learns_only_what_is_missing():
    X, lab, Xneg = data(0)
    Xh, labh, Xnh = data(1)
    V = 2 * torch.eye(12)[9:12]
    right = lambda out: float(((out @ V.T).argmax(-1) == labh).float().mean())
    quiet = lambda s: None
    first = graft.fit(X[:60], V[lab[:60]], Xneg[:60], 8, 10.0, steps=1500, log=quiet)
    # start: one step from the earlier fit is still the earlier fit; one step from random is nowhere near it (the regression: an update that forgets)
    warm = graft.fit(X, V[lab], Xneg, 8, 10.0, steps=1, log=quiet, start=first)
    cold = graft.fit(X, V[lab], Xneg, 8, 10.0, steps=1, log=quiet)
    gap = lambda g: float((graft.net(Xh, *g) - graft.net(Xh, *first)).norm() / graft.net(Xh, *first).norm())
    assert gap(warm) < 0.05 < 0.5 < gap(cold)
    # have: the first four units know labels 0 and 1 only; four more are fitted on what is missing and the old ones are not touched
    two = lab < 2
    part = graft.fit(X[two], V[lab[two]], torch.cat([Xneg, X[~two]]), 4, 10.0, steps=1500, log=quiet)
    assert float(graft.net(Xh[labh == 2], *part).norm(dim=-1).mean()) < 0.3 * 2  # silent on the label it never saw
    more = graft.fit(X, V[lab], Xneg, 4, 10.0, steps=1500, log=quiet, have=(graft.net(X, *part), graft.net(Xneg, *part)))
    assert right(graft.net(Xh, *part) + graft.net(Xh, *more)) > 0.95
    assert float((graft.net(Xh, *part) + graft.net(Xh, *more) - V[labh]).norm(dim=-1).mean() / 2) < 0.35  # the regression: new units that repeat the old ones' work, so known labels are written twice
    assert float((graft.net(Xnh, *part) + graft.net(Xnh, *more)).norm(dim=-1).mean() / V.norm(dim=-1).mean()) < 0.1


def test_a_fit_that_draws_its_silent_rows_keeps_each_row_with_its_own_weight():
    X, lab, Xneg = data(0)
    Xh, labh, Xnh = data(1)
    V = 2 * torch.eye(12)[9:12]
    # the silent rows end with the task's own rows at weight 0; drawn 32 a step, a weight that goes to the wrong row silences the task
    g = graft.fit(X, V[lab], torch.cat([Xneg, X]), 8, 10.0, steps=1500, log=lambda s: None, w=torch.cat([torch.ones(300), torch.zeros(300)]), batch=32)
    assert float((graft.net(Xh, *g) - V[labh]).norm(dim=-1).mean() / 2) < 0.35
    assert float(graft.net(Xnh, *g).norm(dim=-1).mean() / V.norm(dim=-1).mean()) < 0.1


def test_ungraft_puts_the_replaced_neurons_back_bit_for_bit(tmp_path):
    torch.manual_seed(0)
    mlp = Mlp()
    for p in mlp.parameters():
        p.requires_grad_(False)
    model = types.SimpleNamespace(backbone=types.SimpleNamespace(layers=[types.SimpleNamespace(mlp=mlp)]))
    before, idx = {k: v.clone() for k, v in mlp.state_dict().items()}, torch.tensor([3, 7, 11])
    file = {"block": 0, "neurons": idx, "gate": torch.randn(3, 12), "up": torch.randn(3, 12), "down": torch.randn(12, 3), "was": edits.rows_sha(mlp, idx),
            "old": [mlp.gate_proj.weight[idx].clone(), mlp.up_proj.weight[idx].clone(), mlp.down_proj.weight[:, idx].clone()]}
    torch.save(file, tmp_path / "graft.pt")
    with pytest.raises(AssertionError, match="not the graft in this model"):
        edits.ungraft(model, str(tmp_path / "graft.pt"))  # nothing was pasted yet
    edits.graft(model, str(tmp_path / "graft.pt"))
    assert not torch.equal(mlp.down_proj.weight, before["down_proj.weight"])
    # an update built for these slots goes over the graft that is in them, or over the untouched neurons, and over nothing else
    torch.save({**file, "gate": torch.randn(3, 12), "was": [file["was"], edits.rows_sha(mlp, idx)]}, tmp_path / "update.pt")
    torch.save({**file, "gate": torch.randn(3, 12), "was": ["0" * 16]}, tmp_path / "stranger.pt")
    with pytest.raises(AssertionError, match="another checkpoint"):
        edits.graft(model, str(tmp_path / "stranger.pt"))
    edits.ungraft(model, str(tmp_path / "graft.pt"))
    assert all(torch.equal(v, before[k]) for k, v in mlp.state_dict().items())
    edits.graft(model, str(tmp_path / "update.pt"))


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp, self.calls = Mlp(), 0

    def forward(self, h):
        self.calls += 1
        return h + self.mlp(h)


class Backbone(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.emb, self.layers = torch.nn.Embedding(30, 12), torch.nn.ModuleList([Block() for _ in range(3)])

    def forward(self, input_ids, use_cache=False):
        h = self.emb(input_ids)
        for layer in self.layers:
            h = layer(h)
        return types.SimpleNamespace(last_hidden_state=h)


def toy():
    torch.manual_seed(0)
    bb = Backbone()
    for p in bb.parameters():
        p.requires_grad_(False)
    rows = [{"id": str(i), "ids": [i, i + 1, i + 2, 3, (7 * i) % 30, 5], "options": ["x", "y"], "gold": "x"} for i in range(8)]
    return types.SimpleNamespace(backbone=bb, head=torch.nn.Linear(12, 30, bias=False), slot_ids=[0, 1], device=torch.device("cpu"), rows=[]), rows


def test_a_read_stops_at_its_block_and_the_table_passes_each_prompt_once(tmp_path):
    model, rows = toy()
    bb, mlp = model.backbone, model.backbone.layers[1].mlp
    full = {}
    hook = mlp.register_forward_pre_hook(lambda m, i: full.__setitem__("x", i[0][0].clone()))
    bb(input_ids=torch.tensor([rows[2]["ids"]]))  # a whole pass, to compare with
    hook.remove()
    seen = [b.calls for b in bb.layers]
    X, Xo = graft.inputs(model, rows[2:3], None, mlp)
    assert torch.equal(X[0], full["x"][-1]) and Xo.shape == (4, 12)  # the regression: a stop that reads another tensor than the full pass
    assert [b.calls - s for b, s in zip(bb.layers, seen)] == [1, 1, 0]  # block 2 never ran
    passes = lambda: bb.layers[0].calls
    tab = graft.Table(model, mlp, None, str(tmp_path / "t.pt"), "model A")
    n0 = passes()
    A, Ao = tab.inputs(rows[:5])
    assert passes() - n0 == 5 and torch.equal(A, graft.inputs(model, rows[:5], None, mlp)[0])
    n0 = passes()
    tab = graft.Table(model, mlp, None, str(tmp_path / "t.pt"), "model A")  # another run: the table is read from its file
    B, Bo = tab.inputs(rows[:5])
    C, _ = tab.inputs(rows[3:] + rows[:1])
    assert passes() - n0 == 3 and tab.new == 3  # the regression: more rows mean every row is passed again
    assert torch.equal(A, B) and torch.equal(Ao, Bo) and torch.equal(C[:2], A[3:5]) and torch.equal(C[-1], A[0])
    made = []
    assert tab.once("vectors", "k1", lambda: made.append(1) or 7.0) == 7.0 and tab.once("vectors", "k1", lambda: made.append(1) or 8.0) == 7.0 and len(made) == 1
    assert tab.once("vectors", "k2", lambda: 9.0) == 9.0
    n0 = passes()
    graft.Table(model, mlp, None, str(tmp_path / "t.pt"), "model B").inputs(rows[:5])  # other weights: nothing stored is reused
    assert passes() - n0 == 5


def test_an_update_keeps_the_neurons_and_what_was_there_before_any_graft(tmp_path):
    torch.manual_seed(0)
    mlp = Mlp()
    for p in mlp.parameters():
        p.requires_grad_(False)
    model = types.SimpleNamespace(backbone=types.SimpleNamespace(layers=[types.SimpleNamespace(mlp=mlp)]))
    idx = torch.tensor([3, 7, 11])
    old = [mlp.gate_proj.weight[idx].clone(), mlp.up_proj.weight[idx].clone(), mlp.down_proj.weight[:, idx].clone()]
    v1 = {"block": 0, "neurons": idx, "gate": torch.randn(3, 12), "up": torch.randn(3, 12), "down": torch.randn(12, 3), "was": edits.rows_sha(mlp, idx), "old": old}
    torch.save(v1, tmp_path / "v1.pt")
    for pasted in (False, True):  # the model at hand: untouched, then the one already carrying version 1
        if pasted:
            edits.graft(model, str(tmp_path / "v1.pt"))
        ix, orig, was = graft.earlier(mlp, v1)
        assert torch.equal(ix, idx) and all(torch.equal(a, b) for a, b in zip(orig, old))  # the regression: an update that records the graft as "what was there"
        assert was == sorted({v1["was"], edits.sha(v1["gate"])})
    torch.save({**v1, "gate": torch.randn(3, 12), "was": was}, tmp_path / "v2.pt")
    edits.graft(model, str(tmp_path / "v2.pt"))   # version 2 goes over version 1 ...
    edits.ungraft(model, str(tmp_path / "v2.pt"))  # ... and taking it out gives the untouched neurons, not version 1
    assert torch.equal(mlp.gate_proj.weight[idx], old[0]) and torch.equal(mlp.down_proj.weight[:, idx], old[2])
    with pytest.raises(AssertionError, match="neither"):
        graft.earlier(Mlp(), v1)


def test_scoring_from_a_block_gives_a_whole_pass_s_answer_after_an_edit_at_that_block():
    from wisetrim_lab import search, write
    model, rows = toy()
    bb = model.backbone
    bb.norm = torch.nn.Identity()
    tail = write.Tail(model, rows, None, 1)
    assert tail.ok
    with torch.no_grad():
        bb.layers[1].mlp.down_proj.weight[:, :5] = 3 * torch.randn(12, 5)  # an edit at block 1, after the states were taken
    n0 = bb.layers[0].calls
    with torch.inference_mode():
        got = torch.stack([tail.logits(model, i) for i in range(len(rows))])
        assert bb.layers[0].calls == n0  # block 0 did not run again
        want = torch.stack([write._logits(model, r, None) for r in rows])
    assert torch.allclose(got, want, atol=1e-5)  # the regression: a tail that scores the model as it was before the edit
    got = search.score(model, rows, None, tail=tail)
    assert (got["hit"] == (want.argmax(-1) == 0).numpy()).all() and got["pick"] == [r["options"][int(i)] for r, i in zip(rows, want.argmax(-1))]
    with torch.inference_mode():  # the regression check's numbers against the model before any edit: here, the model that never answers
        base = {"hit": 1 - got["hit"], "pick": ["y" if p == "x" else "x" for p in got["pick"]], "logp": got["logp"]}
    r = search.regress(got, base, rows)
    assert r["changed"] == 1.0 and abs(r["won"] - got["hit"].mean()) < 1e-9 and abs(r["lost"] - (1 - got["hit"].mean())) < 1e-9 and 0 <= r["ece"] <= 1
    with torch.no_grad():
        bb.layers[0].mlp.down_proj.weight[:, :5] = 3 * torch.randn(12, 5)  # an edit before block 1: this tail must not be used for it ...
    assert search.first_block(["0.layers.0.mlp.down_proj.weight", "0.layers.2.mlp.up_proj.weight"]) == 0  # ... and first_block says so
    assert search.first_block(["0.layers.12.mlp.gate_proj.weight", "0.layers.16.mlp.down_proj.weight", "0.norm.weight", "1.weight"]) == 12
    assert search.first_block(["0.embed_tokens.weight", "0.layers.12.mlp.gate_proj.weight"]) == 0 and search.first_block([]) == 0


def test_cascade_noise_is_measured_on_rows_the_quiet_directions_were_not_chosen_from():
    """Regression: the Cascade read its ambient noise on the rows its scratch directions were fitted to, a figure several
    times below what the same directions carry on new rows of the same kind."""
    g = torch.Generator().manual_seed(0)
    draw = lambda n: torch.randn(n, 64, generator=g) * torch.linspace(0.2, 2.0, 64)
    S, new = draw(120), draw(4000)
    E = torch.linalg.eigh(S.T @ S)[1][:, :8]
    fitted, truth = float((S @ E).pow(2).mean().sqrt()), float((new @ E).pow(2).mean().sqrt())
    assert fitted < 0.6 * truth  # the old figure
    assert abs(graft.fresh_noise(S, 8) - truth) < 0.25 * truth
