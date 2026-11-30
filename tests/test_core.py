"""Model-free checks of the parts that decide whether a result can be trusted."""
import json

import numpy as np
import pytest
import torch

from wisetrim_lab import code_layer, data, ledger, stats, understand


def rows(n_groups=40, per=5, labels=("a", "b", "c")):
    out = []
    for g in range(n_groups):
        for t in range(per):
            out.append({"id": f"g{g}t{t}", "group_id": f"g{g}", "task_id": "t", "utterance": f"u{t}", "history": f"h{g}" if t else "",
                        "instruction": "?", "options": list(labels), "gold": labels[(g + t) % len(labels)]})
    return out


def test_split_keeps_groups_whole_and_is_stable():
    sp = data.split(rows(), {"train": 0.6, "dev": 0.2, "test": 0.2}, seed=0)
    groups = [{r["group_id"] for r in v} for v in sp.values()]
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
    assert sum(len(v) for v in sp.values()) == 200
    assert data.split(rows(), {"train": 0.6, "dev": 0.2, "test": 0.2}, seed=0) == sp


def test_reorder_is_seeded_and_keeps_label_set():
    a, b = data.reorder(rows(), "shuf", seed=3), data.reorder(rows(), "shuf", seed=3)
    assert a == b and all(sorted(r["options"]) == ["a", "b", "c"] for r in a)
    assert data.reorder(rows()[:1], "rev")[0]["options"] == ["c", "b", "a"]


def test_validate_rejects_gold_outside_options():
    r = rows()[0] | {"gold": "z"}
    with pytest.raises(ValueError):
        data.validate(r)


def _artifact(classes=("a", "b", "c"), alpha=0.5, d=4):
    P = {"C": 1.0, "classes": list(classes), "mean": np.zeros(d), "scale": np.ones(d),
         "coef": np.eye(len(classes), d), "intercept": np.zeros(len(classes))}
    return code_layer.artifact("t", P, alpha, 1.0, [0, "xf"])


def test_gate_passthrough_is_identical_for_other_task():
    A, lg, h = _artifact(), [1.5, -0.25, 3.0], torch.ones(2, 2)
    s, active = code_layer.apply(A, "other", ["a", "b", "c"], lg, h)
    assert not active and np.array_equal(s, np.asarray(lg, dtype=np.float64))


def test_gate_refuses_unknown_labels_for_own_task():
    with pytest.raises(code_layer.Refused):
        code_layer.apply(_artifact(), "t", ["a", "b", "zzz"], [0, 0, 0], torch.ones(2, 2))


def test_routing_by_label_name_ignores_option_order():
    A = _artifact(alpha=1.0)
    h = torch.tensor([[0.0, 9.0], [0.0, 0.0]])  # flattened [0, 9, 0, 0]; coef = eye(3, 4) -> class index 1 = "b"
    s1, _ = code_layer.apply(A, "t", ["a", "b", "c"], [0, 0, 0], h)
    s2, _ = code_layer.apply(A, "t", ["c", "a", "b"], [0, 0, 0], h)
    assert ["a", "b", "c"][int(np.argmax(s1))] == "b" == ["c", "a", "b"][int(np.argmax(s2))]


def test_alpha_matches_old_g_form_up_to_temperature():
    lm, lp, g = np.array([0.3, -1.0, 2.0]), np.array([-0.1, -3.0, -0.5]), 8.0
    old = code_layer.logsoftmax(code_layer.logsoftmax(lm) + g * code_layer.logsoftmax(lp))
    a = g / (1 + g)
    new = code_layer.logsoftmax(((1 - a) * code_layer.logsoftmax(lm) + a * code_layer.logsoftmax(lp)) / (1 / (1 + g)))
    assert np.allclose(old, new)


def test_boot_and_verdict():
    gold, grp = ["a"] * 100, [i // 2 for i in range(100)]
    good, bad = ["a"] * 100, ["a"] * 50 + ["b"] * 50
    assert stats.boot(gold, good, grp)[0] == 1.0
    d = stats.boot(gold, good, grp, base=bad)
    assert d[0] == 0.5 and stats.verdict(d[1], d[2], 0) == "PASS"
    assert stats.verdict(-0.1, 0.1, 0) == "INCONCLUSIVE" and stats.verdict(-0.3, -0.1, 0) == "FAIL"


def test_ledger_needs_a_prereg_and_counts_overlapping_conversations_as_a_look(tmp_path):
    L = str(tmp_path / "ledger.jsonl")
    rs = rows(10, 2)
    with pytest.raises(SystemExit):  # first look, but nothing pre-registered
        ledger.open_test(rs, "test", "art1", ledger=L)
    pre = ledger.rec(kind="prereg", binding={"x": 1}, ledger=L)["id"]
    assert ledger.find_prereg({"x": 1}, ledger=L) == pre and ledger.find_prereg({"x": 2}, ledger=L) is None
    assert ledger.open_test(rs, "test", "art1", prereg=pre, ledger=L) == "confirmatory"
    with pytest.raises(SystemExit):  # a re-split subset shares conversations: still the same sealed rows
        ledger.open_test(data.reorder(rs[::3], "rev"), "test2", "art2", prereg=pre, ledger=L)
    assert ledger.open_test(rs[::3], "test2", "art2", reason="bug fix in scoring", ledger=L) == "exploratory"
    fresh = [r | {"group_id": "new" + r["group_id"]} for r in rows(3, 2)]
    other_task = [r | {"task_id": "t2"} for r in rs]  # the same conversations asked as another task's question
    before = len(ledger.records(ledger=L))
    with pytest.raises(SystemExit):  # one set already opened: nothing is recorded, not even the fresh one
        ledger.open_tests([("fresh", fresh, None), ("again", rs, None)], "a", prereg=pre, ledger=L)
    assert len(ledger.records(ledger=L)) == before
    assert ledger.open_tests([("fresh", fresh, None), ("t2", other_task, None)], "a", prereg=pre, ledger=L) == \
        {"fresh": "confirmatory", "t2": "confirmatory"}


def test_keep_sets_are_scoped_by_the_reading_task_but_still_expose_their_source(tmp_path):
    L = str(tmp_path / "ledger.jsonl")
    pre = ledger.rec(kind="prereg", ledger=L)["id"]
    food = [r | {"task_id": "food"} for r in rows(6, 2)]
    assert ledger.open_tests([("ret", food, None, "air")], "a", prereg=pre, ledger=L) == {"ret": "confirmatory"}
    assert ledger.open_tests([("ret", food, None, "fin")], "a", prereg=pre, ledger=L) == {"ret": "confirmatory"}  # another task's keep set
    with pytest.raises(SystemExit):  # the same task reading it again, after a change of fit
        ledger.open_tests([("ret", food, None, "air")], "b", prereg=pre, ledger=L)
    with pytest.raises(SystemExit):  # food's own sealed set holding those conversations: they were exposed
        ledger.open_tests([("test", food[:4], None)], "b", prereg=pre, ledger=L)


def test_a_ledger_cut_off_mid_write_still_reports_its_earlier_looks(tmp_path):
    L = str(tmp_path / "ledger.jsonl")
    ledger.rec(kind="lesson", text="kept", ledger=L)
    open(L, "a").write('{"kind": "test_look", "set": "te')  # the process died while appending
    assert [e["text"] for e in ledger.records(ledger=L)] == ["kept"]
    # the next two records must survive it: the first was glued to the cut line and lost, the second made the file unreadable
    ledger.rec(kind="lesson", text="next", ledger=L)
    ledger.rec(kind="lesson", text="last", ledger=L)
    assert [e["text"] for e in ledger.records(ledger=L)] == ["kept", "next", "last"]


def test_a_look_that_crashed_before_its_result_reruns_only_unchanged(tmp_path):
    L = str(tmp_path / "ledger.jsonl")
    pre = ledger.rec(kind="prereg", ledger=L)["id"]
    rs = rows(6, 2)
    assert ledger.open_tests([("test", rs, None)], "a", prereg=pre, ledger=L) == {"test": "confirmatory"}
    assert ledger.open_tests([("test", rs, None)], "a", prereg=pre, ledger=L) == {"test": "confirmatory"}  # crashed: same binding
    with pytest.raises(SystemExit):  # another fit under the same pre-registration is a second look
        ledger.open_tests([("test", rs, None)], "b", prereg=pre, ledger=L)
    ledger.rec(kind="result", prereg=pre, ledger=L)
    with pytest.raises(SystemExit):  # once a result is recorded, the look is spent
        ledger.open_tests([("test", rs, None)], "a", prereg=pre, ledger=L)


def test_backfill_adds_conversations_to_old_file_hash_looks(tmp_path):
    L, f = str(tmp_path / "ledger.jsonl"), str(tmp_path / "test.jsonl")
    rs = rows(4, 2)
    data.save(f, rs)
    with open(L, "w") as fh:  # a line exactly as the pre-build ledger wrote it: no id, no set name, no groups
        fh.write(json.dumps({"time": "2026-11-07T13:39:35", "kind": "test_look", "set_sha": ledger.sha(f), "artifact_sha": "x",
                             "reason": None, "status": "confirmatory", "n_prior": 0}) + "\n")
    assert ledger.backfill([f], ledger=L) == 1 and ledger.backfill([f], ledger=L) == 0
    assert ledger.looks(data.reorder(rs[:3], "rev"), ledger=L)


def test_variants_and_unseen():
    rs = rows(6, 3)
    nohist, swap = understand.variants(rs)
    assert all(not r["history"] for r in nohist) and all(r["id"].endswith("<SWAP>") for r in swap)
    orig = {r["id"]: r["group_id"] for r in rs}
    for s in swap:
        donor_group = next(x["group_id"] for x in rs if x["history"] == s["history"])
        assert donor_group != orig[s["id"][:-6]]
    assert understand.unseen_mask(rs[:3], rs) == [False] * 3 + [False] * 15  # utterances u0..u2 repeat across groups
    assert understand.change_rate({"x": "a", "y": "b"}, {"x<NOHIST>": "a", "y<NOHIST>": "c"}) == (0.5, 2)


def test_novelty_scores_copies_high_and_new_wording_low():
    train = [{"utterance": "i want to book a flight to boston"}, {"utterance": "thank you so much"}]
    rows = [{"id": "a", "utterance": "I want to book a flight to Boston!"}, {"id": "b", "utterance": "cheers mate, appreciated"}]
    nov = understand.novelty(train, rows)
    assert nov["a"]["cos"] > 0.99 and nov["b"]["cos"] < understand.FAR


def test_control_logp_rows_follow_each_rows_option_order():
    from wisetrim_lab import controls
    tr = [{"utterance": u, "history": "", "gold": g} for u, g in [("yes please", "yes"), ("yes", "yes"), ("no thanks", "no"), ("no", "no")] * 5]
    c = controls.tfidf(tr, tr)
    rs = [{"utterance": "yes", "history": "", "options": ["no", "yes"]}, {"utterance": "yes", "history": "", "options": ["yes", "no"]}]
    a, b = controls.logp_rows(c, rs)
    assert np.isclose(np.exp(a).sum(), 1) and np.argmax(a) == 1 and np.argmax(b) == 0


def test_edit_stats_counts_a_tied_weight_once_and_measures_the_change():
    from wisetrim_lab import capture
    emb, head = torch.nn.Embedding(10, 4), torch.nn.Linear(4, 10, bias=False)
    head.weight = emb.weight  # tied, as in most small LMs
    before = {k: v.detach().clone() for k, v in capture.tensors((emb, head)).items()}
    assert len(before) == 1
    with torch.no_grad():
        emb.weight[0] += 1.0
    s = capture.edit_stats(before, (emb, head))
    assert (s["tensors_changed"], s["params_changed"], s["params"]) == (1, 4, 40) and s["rel_change"] > 0


def test_edit_function_loads_from_a_file_and_layers_auto_matches_the_24_layer_default(tmp_path):
    from wisetrim_lab import capture
    f = tmp_path / "e.py"
    f.write_text("def scale(model, k):\n    model.w.mul_(k)\n")
    m = type("M", (), {"w": torch.ones(3)})()
    capture.load_edit(f"{f}:scale")(m, k=2.0)
    assert torch.equal(m.w, torch.full((3,), 2.0))
    assert capture.auto_layers(24) == [8, 12, 16, 20]


def test_candidates_need_one_source_unique_free_names_and_a_pinned_hub_revision(tmp_path):
    from wisetrim_lab import pipeline
    f = tmp_path / "e.py"
    f.write_text("def f(model):\n    pass\n")
    ok = {"candidate": [{"name": "a", "edit": f"{f}:f"}, {"name": "b", "checkpoint": {"path": str(tmp_path)}}]}
    nested = {"candidate": [{"name": "n", "edit": f"{f}:f", "args": {"donors": [{"path": str(tmp_path / "e.py")}]}}]}
    n1 = pipeline.candidates(nested, "runs/x")[0][1]
    first = pipeline.candidates(ok, "runs/x")
    assert [c["name"] for c, _ in first] == ["a", "b"]
    f.write_text("def f(model):\n    model.x = 1\n")  # editing the function moves its captures to a new directory
    assert pipeline.candidates(ok, "runs/x")[0][1] != first[0][1]
    assert pipeline.candidates(nested, "runs/x")[0][1] != n1  # a file nested in args is part of the identity too
    v = tmp_path / "dir.pt"
    torch.save(torch.ones(2), v)
    hooked = {"candidate": [{"name": "h", "hook": f"{f}:f", "args": {"direction": str(v)}}]}
    d1 = pipeline.candidates(hooked, "runs/x")[0][1]
    torch.save(torch.zeros(2), v)  # a file named in args changed: new captures
    assert pipeline.candidates(hooked, "runs/x")[0][1] != d1
    for bad in ([{"name": "a", "edit": f"{f}:f", "checkpoint": {"path": "p"}}], [{"name": "layer", "edit": f"{f}:f"}],
                [{"name": "a", "edit": f"{f}:f"}, {"name": "a", "edit": f"{f}:f"}], [{"name": "c", "checkpoint": {"path": "org/model"}}]):
        with pytest.raises(AssertionError):
            pipeline.candidates({"candidate": bad}, "runs/x")


def test_endpoints_default_and_validation():
    from wisetrim_lab import pipeline
    assert pipeline.endpoints({"endpoint": {"margin": 0.01}}) == [{"method": "served", "vs": "control", "rows": "test", "margin": 0.01, "power_min": 0.5}]
    e = pipeline.endpoints({"endpoint": [{"method": "defer", "vs": "layer", "rows": "novel_seal_far"}]})
    assert e == [{"method": "defer", "vs": "layer", "rows": "novel_seal_far", "margin": 0.0, "power_min": 0.5}]
    assert stats.power(0.05, 0.01, 0.0) > 0.99 and stats.power(0.0, 0.01, 0.0) < 0.03 and abs(stats.power(0.0196, 0.01, 0.0) - 0.5) < 1e-3
    with pytest.raises(AssertionError):
        pipeline.check_config({"endpoint": [{"rows": "train"}]})
    with pytest.raises(AssertionError):
        pipeline.check_config({"ledger": "x.jsonl"})
    assert pipeline.fit_side("retention_0_dev") and not pipeline.fit_side("retention_0_seal") and not pipeline.fit_side("novel_seal")


def test_probe_handles_two_classes_and_labels_with_no_training_row():
    rng = np.random.RandomState(0)
    X = rng.randn(80, 3); y = ["a" if v > 0 else "b" for v in X[:, 0]]; g = [i // 2 for i in range(80)]
    P = code_layer.fit_probe(X, y, g, [1.0], classes=["a", "b", "c"])
    assert P["coef"].shape == (3, 3) and P["intercept"][2] == code_layer.UNSEEN
    lp = code_layer.probe_logp(P, X[:5])
    assert lp.shape == (5, 3) and (np.argmax(lp, 1) == [0 if v > 0 else 1 for v in X[:5, 0]]).all()


def test_retention_verdict_is_non_inferiority():
    assert stats.verdict(-0.005, 0.01, -0.01) == "PASS"        # loss bounded inside the margin
    assert stats.verdict(-0.03, -0.015, -0.01) == "FAIL"       # clearly damaged
    assert stats.verdict(-0.02, 0.0, -0.01) == "INCONCLUSIVE"


def test_defer_head_serves_the_model_or_the_layer_and_needs_the_utterance():
    A, opts, lg, h = _artifact(alpha=1.0), ["a", "b", "c"], [0.0, 0.0, 5.0], torch.tensor([[3.0, 0, 0, 0]])  # probe says a, model says c
    k = 5 + 2 * 3
    A.update({"defer_coef": torch.zeros(k), "defer_intercept": torch.tensor(10.0), "seen": ["hello there"], "served": "defer"})  # always defer
    with pytest.raises(ValueError):
        code_layer.apply(A, "t", opts, lg, h)
    s, active = code_layer.apply(A, "t", opts, lg, h, utterance="good morning")
    assert active and opts[int(np.argmax(s))] == "c"
    A["defer_intercept"] = torch.tensor(-10.0)  # never defer
    s, _ = code_layer.apply(A, "t", opts, lg, h, utterance="good morning")
    assert opts[int(np.argmax(s))] == "a"


def test_defer_features_and_out_of_fold_decisions():
    lay = [(["a", "b"], np.log([0.9, 0.1])), (["b", "a"], np.log([0.4, 0.6]))]
    X = code_layer.defer_feats(lay, [[2.0, 0.0], [2.0, 0.0]], [0.3, 0.8], ["a", "b"])  # layer: a, a; model: a, b
    assert X.shape == (2, 9) and np.allclose(X[:, 0], [0.9, 0.6]) and list(X[:, 3]) == [1, 0] and list(X[:, 4]) == [1, 0]
    assert X[:, 5:7].tolist() == [[1, 0], [1, 0]] and X[:, 7:9].tolist() == [[1, 0], [0, 1]]
    y = np.zeros(20, bool)  # nothing to gain from deferring: never defer
    assert not code_layer.defer_oof(np.random.RandomState(0).rand(20, 9), y, np.ones(20), [i // 2 for i in range(20)]).any()


class _Tok:
    def __init__(self, v):
        self.v = v

    def get_vocab(self):
        return self.v


def _lm(seed, vocab=None):
    torch.manual_seed(seed)
    emb, head = torch.nn.Embedding(6, 4), torch.nn.Linear(4, 6, bias=False)
    head.weight = emb.weight
    return emb, head, _Tok(vocab or {"a": 0, "b": 1})


def test_edits_are_identity_at_zero_refuse_other_vocabularies_and_merge_toward_the_donor(monkeypatch):
    from wisetrim_lab import capture, edits
    donors = {"d1": _lm(1), "d2": _lm(2), "bad": _lm(3, {"z": 0})}
    monkeypatch.setattr(edits, "load_lm", lambda p, r=None, dt=None: donors[p])
    emb, head, tok = _lm(0)
    m = type("M", (), {"backbone": emb, "head": head, "tok": tok, "dtype": "float32"})()
    before = {k: v.detach().clone() for k, v in capture.tensors((emb, head)).items()}
    R = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    with torch.no_grad():
        edits.task_arith(m, "d1", 0.0, revision=R)
        assert capture.edit_stats(before, (emb, head))["params_changed"] == 0
        edits.task_arith(m, "d1", 1.0, revision=R)
        assert torch.allclose(emb.weight, donors["d1"][0].weight)
        for bad in (dict(donor="bad", t=0.5, revision=R), dict(donor="d1", t=0.5), dict(donor="d1", t=0.5, revision="main")):
            with pytest.raises(AssertionError):  # other vocabulary; unpinned hub donor; a branch is not a pin
                edits.task_arith(m, **bad)
        emb.weight.copy_(before["0.weight"])
        edits.task_arith(m, "d2", 0.5, revision=R, base="d1", base_revision=R)  # adds half of the task vector d2 - d1
        tv = donors["d2"][0].weight - donors["d1"][0].weight
        assert torch.allclose(emb.weight, before["0.weight"] + 0.5 * tv, atol=1e-6)


def test_ablate_direction_and_scale_columns(tmp_path):
    from wisetrim_lab import edits
    torch.manual_seed(0)
    blk = torch.nn.Module(); blk.o_proj = torch.nn.Linear(3, 4)
    bb = torch.nn.Module(); bb.layers = torch.nn.ModuleList([blk]); bb.embed = torch.nn.Embedding(5, 4)
    bb.get_input_embeddings = lambda: bb.embed
    m = type("M", (), {"backbone": bb})()
    r = torch.tensor([1.0, 1.0, 0.0, 0.0])
    with torch.no_grad():
        edits.ablate_direction(m, r.tolist())
        assert torch.allclose(r @ blk.o_proj.weight, torch.zeros(3), atol=1e-5) and torch.allclose(bb.embed.weight @ r, torch.zeros(5), atol=1e-5)
        assert abs(float(r @ blk.o_proj.bias)) < 1e-5
        for bad in ([0.0] * 4, [1.0] * 3):  # zero direction; no writer of that size
            with pytest.raises(AssertionError):
                edits.ablate_direction(m, bad, embeddings=False)
        w = blk.o_proj.weight.clone()
        edits.scale_columns(m, r"o_proj$", [1], 0.0)
        assert (blk.o_proj.weight[:, 1] == 0).all() and torch.equal(blk.o_proj.weight[:, 0], w[:, 0])
        w = blk.o_proj.weight.clone()  # a solved edit: only the named columns move, by dose * delta
        torch.save({"module": "layers.0.o_proj", "columns": torch.tensor([0, 2]), "delta": torch.ones(4, 2)}, tmp_path / "delta.pt")
        edits.add_columns(m, tmp_path / "delta.pt", dose=0.5)
        assert torch.allclose(blk.o_proj.weight[:, [0, 2]], w[:, [0, 2]] + 0.5) and torch.equal(blk.o_proj.weight[:, 1], w[:, 1])


def test_gated_hook_leaves_other_tasks_bit_identical():
    import importlib.util
    sp = importlib.util.spec_from_file_location("steer", "examples/hooks/steer.py")
    steer = importlib.util.module_from_spec(sp); sp.loader.exec_module(steer)
    torch.manual_seed(0)
    lin = torch.nn.Linear(4, 4)
    m = type("M", (), {"backbone": type("B", (), {"layers": [lin]})(), "device": torch.device("cpu"), "hook_task": "t", "rows": []})()
    x = torch.randn(2, 3, 4)
    ref = lin(x)
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".pt") as f:
        torch.save(torch.ones(4), f.name)
        steer.apply(m, f.name, 0, scale=2.0)
    m.rows = [{"task_id": "other"}, {"task_id": "other"}]
    assert torch.equal(lin(x), ref)
    m.rows = [{"task_id": "t"}, {"task_id": "other"}]
    y = lin(x)
    assert torch.allclose(y[0], ref[0] + 1.0) and torch.equal(y[1], ref[1])


def test_contract_scoring():
    from wisetrim_lab import contracts
    assert contracts.token_f1("the cat sat", "cat sat down") == pytest.approx(2 * (2 / 3) * (2 / 3) / (4 / 3))
    rs = [{"id": "1", "answer": "Paris"}, {"id": "2", "answer": "4"}]
    assert contracts.hits({"kind": "short_answer"}, rs, {"1": "paris.", "2": "five"}) == [1.0, 0.0]
    assert contracts.hits({"kind": "short_answer"}, [{"id": "1", "answer": "4"}, {"id": "2", "answer": "5"}], {"1": "-4", "2": ".5"}) == [0.0, 0.0]
    assert contracts.hits({"kind": "short_answer"}, [{"id": "1", "answer": "Paris"}], {"1": '"Paris".'}) == [1.0]
    # a short answer is its first non-empty line; a rate still reads the whole output
    assert contracts.hits({"kind": "short_answer"}, rs, {"1": "\nVienna.\nParis", "2": "4.\n4."}) == [0.0, 1.0]
    assert contracts.hits({"kind": "rate", "pattern": "can't help"}, rs[:1], {"1": "Sure.\nI can't help"}) == [0.0]
    assert contracts.hits({"kind": "rate", "pattern": "can't help"}, rs, {"1": "I can't help", "2": "ok"}) == [0.0, 1.0]


def test_diagnose_buckets_and_labels():
    from wisetrim_lab import diagnose
    b = diagnose.buckets(["a", "a", "a", "a", "a"], ["a", "b", "a", "b", "c"], ["a", "a", "b", "b", "b"], [0, 0, 1, 0, 0], [0, 0, 0, 0, 1])
    assert b == [None, "readout", "readout conflict", "unresolved", "format"]
    assert diagnose.label(["unresolved"] * 7 + ["readout"] * 3)[0] == "unresolved"
    assert diagnose.label(["unresolved"] * 5 + ["readout"] * 5)[0] == "mixed" and diagnose.label(["unresolved"] * 3)[0] == "unknown"


def test_search_breaks_ties_by_kl_and_repeated_splits_expose_a_noisy_winner():
    from wisetrim_lab import search
    res = [{"args": {"t": t}, "acc_A": 0.4, "kl": k} for t, k in ((0.5, 0.45), (0.1, 0.004), (0.25, 0.05))]
    top = search.shortlist(res, keep=2)
    assert [e["args"]["t"] for e in top] == [0.1, 0.25]  # all tie on slice A: the gentler edits go on
    assert search.shortlist(res, keep=3, kl_max=0.1)[-1]["args"]["t"] == 0.25
    rng = np.random.RandomState(0)
    base = (rng.rand(200) < 0.5).astype(float)
    real = np.maximum(base, rng.rand(200) < 0.2)                  # a real gain: fixes some rows, breaks none
    noise = [(rng.rand(200) < 0.5).astype(float) for _ in range(6)]  # same accuracy as the base, shuffled rows
    idx = np.arange(200)
    splits = [(idx[m], idx[~m]) for m in (rng.rand(200) < 0.4 for _ in range(20))]
    P = search.procedure([{"hits": real, "kl": 0.01}], base, splits)
    assert P["splits"] == 20 and P["gain_mean"] > 0.05 and P["wins"] == {0: 20}
    Q = search.procedure([{"hits": h, "kl": 0.01} for h in noise], base, splits)
    assert abs(Q["gain_mean"]) < 0.05 and max(Q["wins"].values()) < 20  # the winner moves between splits
    groups = [i // 2 for i in range(200)]
    assert search.pick([{"hits": real, "kl": 0.01}], base, P, groups) == 0
    for seed in range(10):  # pure-noise grids: luck on dev as a whole must not become a pick
        r_ = np.random.RandomState(seed)
        nz = [{"hits": (r_.rand(200) < 0.5).astype(float), "kl": 0.01} for _ in range(6)]
        assert search.pick(nz, base, search.procedure(nz, base, splits), groups) is None
    assert search.procedure([{"hits": real, "kl": 0.5}], base, splits, kl_max=0.1)["splits"] == 0


def test_search_grid_respects_the_budget():
    from wisetrim_lab import search
    S, keys = search.settings({"args": {"donors": "d"}, "grid": {"t": [0.1, 0.5], "k": [1, 2]}, "max_settings": 4})
    assert len(S) == 4 and keys == ["k", "t"] and all(s["donors"] == "d" for s in S)
    assert len(search.settings({"grid": {"t": list(range(30))}})[0]) == 30
    with pytest.raises(AssertionError):
        search.settings({"grid": {"t": list(range(101))}})


def test_lines_ramps_the_merge_with_depth(monkeypatch):
    from wisetrim_lab import edits

    def lm(v):
        bb = torch.nn.ModuleDict({"embed": torch.nn.Embedding(2, 2), "layers": torch.nn.ModuleList([torch.nn.Linear(2, 2, bias=False) for _ in range(3)])})
        for p in bb.parameters():
            torch.nn.init.constant_(p, v)
        return bb, torch.nn.Linear(2, 2, bias=False), _Tok({"a": 0, "b": 1})
    D = lm(1.0)
    torch.nn.init.constant_(D[1].weight, 1.0)
    monkeypatch.setattr(edits, "load_lm", lambda p, r=None, dt=None: D)
    bb, head, tok = lm(0.0)
    torch.nn.init.constant_(head.weight, 0.0)
    m = type("M", (), {"backbone": bb, "head": head, "tok": tok, "dtype": "float32"})()
    with torch.no_grad():
        edits.task_arith(m, "d", 0.5, revision="a" * 40, lines=0.2)
    got = [float(w.weight[0, 0]) for w in (bb["embed"], *bb["layers"], head)]
    assert got == pytest.approx([0.1, 0.1, 0.3, 0.5, 0.5])  # floor 0.2 * t at the bottom, full t at the last block and head
    for p in list(bb.parameters()) + list(head.parameters()):
        torch.nn.init.constant_(p, 0.0)
    with torch.no_grad():
        edits.task_arith(m, "d", 0.5, revision="a" * 40, lines=0.2, include=r"layers\.[01]\.")
    got = [float(w.weight[0, 0]) for w in (bb["embed"], *bb["layers"], head)]
    assert got == pytest.approx([0.0, 0.1, 0.3, 0.0, 0.0])  # include limits what moves, not the depth scale


def test_router_proxy_false_fires_on_lookalike_wording_and_not_on_distinct_wording():
    from wisetrim_lab import controls
    row = lambda u, g: {"utterance": u, "history": "", "group_id": g}
    words = ["book a seat on a flight", "cancel my trip please", "is the plane on time", "change my seat"]
    pos = [row(f"{w} {i}", f"p{i}") for i in range(60) for w in words[i % 4:i % 4 + 1]]
    dev = [row(f"{w} please", f"d{i}") for i, w in enumerate(words)]
    far = [row(f"{w} {i}", f"f{i}") for i in range(40) for w in [("burger with fries", "large cola", "no onions", "menu")[i % 4]]]
    look = [row(f"{w} {i}", f"l{i}") for i in range(40) for w in words[i % 4:i % 4 + 1]]  # another task, same wording
    a = controls.router(pos, far, dev)
    assert a["false_fire"][0] == 0 and a["miss"][0] == 0 and a["n_near"] >= 8
    b = controls.router(pos, far + look, dev)
    assert b["false_fire_near"][0] > b["false_fire"][0] > 0  # the lookalikes fire, and they are the near misses


def test_prompt_skips_description_equal_to_label():
    from wisetrim_lab.capture import user_text
    t = user_text("s", "q", ["x", "y"], {"x": "x", "y": "why"})
    assert "A. x\n" in t and "B. y: why" in t


def test_search_resumes_finished_settings(tmp_path, monkeypatch):
    from wisetrim_lab import search
    monkeypatch.setenv("WISETRIM_LEDGER", str(tmp_path / "ledger.jsonl"))
    with open(tmp_path / "dev.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows(20, 3))
    loads = []

    class Stub:
        def __init__(self, cand=None):
            self.edit, self.t = (cand and {"t": cand["args"]["t"]}), (cand or {"args": {"t": 0}})["args"]["t"]

    monkeypatch.setattr(search, "load_model", lambda cfg, cand=None: loads.append(cand) or Stub(cand))
    monkeypatch.setattr(search, "score", lambda m, rs, fmt, bs=1, tail=None: {"hit": np.full(len(rs), 0.5 + m.t), "pick": [r["gold"] for r in rs],
                                                                            "logp": [np.log(np.full(len(r["options"]), 1 / len(r["options"]))) for r in rs]})
    monkeypatch.setattr(search, "base_topk", lambda m, texts: None)
    monkeypatch.setattr(search, "answered", lambda m, rs, fmt: 1.0)
    monkeypatch.setattr(search, "kl_topk", lambda m, texts, base: 0.0)
    cfg = {"task": {"id": "t", "state_format": "{utterance}"}, "model": {},
           "search": {"edit": "wisetrim_lab.edits:task_arith", "grid": {"t": [0.0, 0.1]}, "splits": 4}}
    search.main(cfg, str(tmp_path))
    first = len(loads)
    cfg["search"]["grid"]["t"].append(0.2)  # extend the grid: only the new setting is loaded
    search.main(cfg, str(tmp_path))
    assert first == 3 and len(loads) - first == 2  # base + 2 settings, then base + the new one
    assert json.load(open(tmp_path / "search.json"))["n_settings"] == 3


def test_clean_drops_invisible_and_lookalike_characters_and_leaves_plain_and_foreign_text():
    # regression: zero-width and Cyrillic look-alike letters changed the hidden state the layer reads (H48 / H50)
    assert data.clean("b​o​ok") == "book" and data.clean("bооk a flight") == "book a flight"
    assert data.clean("i need а flight") == "i need a flight" and data.clean("ich möсhte, привет") == "ich möchte, привет"
    assert data.clean("my seat " * 12 + "my seat") == "my seat"
    for same in ("no no thanks", "привет", "ich möchte einen flug buchen", "​", "привет, это iPhone", "море", "👨‍👩‍👧"):
        assert data.clean(same) == same



def test_graft_distill_handles_absent_rare_class():
    """Subspace probe-distilled grafting works cleanly even if one of K classes is absent from the subsample."""
    from wisetrim_lab import graft
    torch.manual_seed(0)
    d, K = 32, 5
    # Only classes 0, 1, 2, 4 appear (class 3 is absent).
    y = torch.tensor([0, 1, 2, 4] * 16, dtype=torch.long)
    X = torch.randn(len(y), d)
    X += torch.nn.functional.one_hot(y, d).float() * 2.0
    D = torch.randn(K, d)
    Xneg = torch.randn(40, d)
    G, U, Dn = graft.fit(
        X, D[y], Xneg, 8, lam=5.0, steps=40, device="cpu",
        wd=1e-2, gate_reg=0.05, bias_init=1.0, subspace=D, loss="ce", labels_y=y, distill=True, log=lambda _: None,
    )
    assert G.shape == (8, d) and U.shape == (8, d) and Dn.shape == (d, 8)
    assert torch.isfinite(G).all() and torch.isfinite(U).all() and torch.isfinite(Dn).all()


def test_the_ledger_is_the_labs_wherever_a_command_is_started(tmp_path, monkeypatch):
    """Regression: the ledger was found from the working directory, so a command started inside another git repository
    wrote its sealed-set looks to that repository and no longer saw the earlier ones."""
    import subprocess
    monkeypatch.delenv("WISETRIM_LEDGER", raising=False)
    here = ledger.path()
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    monkeypatch.chdir(tmp_path)
    assert ledger.path() == here
