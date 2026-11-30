"""The whole run without a model: synthetic captures stand in for the model's states and letter logits."""
import json
import os
import types

import numpy as np
import pytest
import torch

from wisetrim_lab import capture, cli, data, ledger, pipeline

LABELS = ["book", "cancel", "status"]
WORDS = {"book": "reserve a seat on a flight", "cancel": "drop my trip please", "status": "is the plane on time"}
NEW = {"book": "get me onto the 9am to Lisbon", "cancel": "scrap everything I arranged", "status": "running late or not?"}


def _rows(task, n, prefix, labels=LABELS, words=WORDS):
    rs = []
    for i in range(n):
        g = labels[i % len(labels)]
        rs.append({"id": f"{prefix}{i}", "group_id": f"{prefix}g{i // 2}", "task_id": task, "utterance": f"{words.get(g, g)} {prefix} {i}",
                   "history": "", "instruction": "intent?", "options": list(labels), "gold": g})
    return rs


def _fake_capture(model, rows, fmt, out_path):
    rng = np.random.RandomState(len(rows))
    H, Lg = [], []
    for r in rows:
        k = sorted(r["options"]).index(r["gold"])
        v = torch.zeros(2, 8)
        v[:, k] = 2.0
        H.append((v + torch.tensor(rng.randn(2, 8) * 0.5, dtype=torch.float32)).half())
        # the model is right on most rows, and its letter logits follow the shown option order
        right = rng.rand() < (0.9 if getattr(model, "cand", None) else 0.7)  # a candidate is a better model
        lg = [0.0] * len(r["options"])
        lg[r["options"].index(r["gold"]) if right else (r["options"].index(r["gold"]) + 1) % len(r["options"])] = 2.0
        Lg.append(lg)
    torch.save({"ids": [r["id"] for r in rows], "options": [r["options"] for r in rows], "gold": [r["gold"] for r in rows],
                "logits": Lg, "h": torch.stack(H) if H else torch.zeros(0), "layers": [0, "xf"], "code": capture.code_sha()}, out_path)


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("WISETRIM_LEDGER", str(tmp_path / "ledger.jsonl"))
    data.save("rows.jsonl", _rows("air", 600, "a"))
    data.save("novel.jsonl", _rows("air", 90, "n", words=NEW))
    data.save("other.jsonl", _rows("food", 200, "f", ["order", "menu"]))
    cfg = {"run_root": "runs", "task": {"id": "air", "state_format": "{utterance}"},
           "data": {"rows": "rows.jsonl", "split": {"train": 0.6, "dev": 0.2, "test": 0.2}, "seed": 0},
           "model": {"path": "fake", "revision": "0" * 40}, "fit": {"C": [0.1], "min_class_n": 5}, "controls": {"e5": False},
           "novel": {"rows": "novel.jsonl"}, "retention": {"rows": ["other.jsonl"], "n": 100},
           "endpoint": {"power_min": 0}}  # the synthetic task has no real effect; power is tested on its own
    monkeypatch.setattr(pipeline, "load_model", lambda cfg, c=None: types.SimpleNamespace(cand=c))
    monkeypatch.setattr(capture, "capture", _fake_capture)
    out = pipeline.run_dir(cfg)
    os.makedirs(out)
    return cfg, out


def test_full_run_needs_a_prereg_then_records_one_confirmatory_look(run):
    cfg, out = run
    for st in ("prepare", "capture", "fit"):
        cli.run(cfg, out, stage=st)
    F = json.load(open(os.path.join(out, "fit.json")))
    assert F["served"] in F["qualified"] + ["layer"] and set(F["gates"]) == set(F["served_pool"])
    assert os.path.exists(os.path.join(out, "retention_0_dev.jsonl")) and os.path.exists(os.path.join(out, "retention_0_seal.jsonl"))
    other_test = {r["group_id"] for r in data.split(data.load("other.jsonl"), cfg["data"]["split"], 0)["test"]}
    assert not other_test & {r["group_id"] for h in ("dev", "seal") for r in data.load(os.path.join(out, f"retention_0_{h}.jsonl"))}
    with pytest.raises(SystemExit):  # no pre-registration
        pipeline.test(cfg, out)
    assert [e["status"] for e in ledger.records("test_look")] == ["exposure"]  # only the retention dev half, read by fit
    pipeline.prereg(cfg, out, "synthetic")
    pipeline.test(cfg, out)
    looks = [e for e in ledger.records("test_look") if e["status"] != "exposure"]
    assert {e["set"]: e["status"] for e in looks} == {"test": "confirmatory", "novel_seal": "confirmatory"}  # no candidate: keep sets unread
    R = json.load(open(os.path.join(out, "report.json")))
    assert R["verdict"] in ("PASS", "FAIL", "INCONCLUSIVE") and R["gate"]["pass"] and R["prereg"]
    assert ledger.records("result")[-1]["verdict"] == R["verdict"]
    with pytest.raises(SystemExit):  # a second look needs a reason
        pipeline.test(cfg, out)
    pipeline.test(cfg, out, relook="report layout check")
    assert ledger.records("test_look")[-1]["status"] == "exploratory"


def test_fit_refuses_missing_captures_and_captures_from_other_code(run):
    cfg, out = run
    for st in ("prepare", "capture"):
        cli.run(cfg, out, stage=st)
    c = torch.load(os.path.join(out, "cap_dev.pt"), weights_only=True)
    os.remove(os.path.join(out, "cap_retention_0_dev.pt"))
    with pytest.raises(AssertionError):
        pipeline.fit(cfg, out)
    cli.run(cfg, out, stage="capture")
    torch.save({**c, "code": "older"}, os.path.join(out, "cap_dev.pt"))
    with pytest.raises(AssertionError):
        pipeline.fit(cfg, out)
    cli.run(cfg, out, stage="capture")  # regression: capture skipped a stale capture, so fit failed after a full capture run
    assert pipeline.has(out, "dev")
    torch.save({**c, "code": "older"}, os.path.join(out, "cap_test.pt"))  # regression: a stale sealed capture blocked fit
    pipeline.fit(cfg, out)
    assert not pipeline.has(out, "test")  # still stale: the test stage recaptures it


def test_retention_dev_half_is_recorded_as_exposure_of_its_source(run):
    cfg, out = run
    cli.run(cfg, out, stage="prepare")
    dev = data.load(os.path.join(out, "retention_0_dev.jsonl"))
    assert [e["status"] for e in ledger.records("test_look")] == ["exposure"]
    pre = ledger.rec(kind="prereg")["id"]
    with pytest.raises(SystemExit):  # the food task's own sealed set holding those rows was exposed by air's fit
        ledger.open_tests([("test", dev[:4], None)], "a", prereg=pre)


def test_cached_retention_halves_without_exposure_get_it_once(run):
    cfg, out = run
    cli.run(cfg, out, stage="prepare")
    open(ledger.path(), "w").close()  # halves made before exposure records existed
    pipeline.sets(cfg, out)
    pipeline.sets(cfg, out)
    assert [e["status"] for e in ledger.records("test_look")] == ["exposure"]


def test_a_stale_fit_cannot_be_preregistered(run):
    cfg, out = run
    for st in ("prepare", "capture", "fit"):
        cli.run(cfg, out, stage=st)
    cfg["keep"] = {"ece_rise_max": 0.5}  # a gate moved after the fit ran
    with pytest.raises(SystemExit):
        pipeline.prereg(cfg, out, "")


def test_changing_the_config_after_prereg_breaks_the_binding(run):
    cfg, out = run
    for st in ("prepare", "capture", "fit"):
        cli.run(cfg, out, stage=st)
    pipeline.prereg(cfg, out, "")
    cfg["endpoint"] = {"margin": 0.05, "power_min": 0}  # an endpoint moved after seeing dev
    with pytest.raises(SystemExit):
        pipeline.test(cfg, out)


def test_candidate_contract_and_endpoint_list_end_to_end(run, monkeypatch):
    from wisetrim_lab import contracts
    cfg, out = run
    open("e.py", "w").write("def f(model):\n    pass\n")
    data.save("qa.jsonl", [{"id": f"q{i}", "group_id": f"qg{i}", "prompt": "capital of France?", "answer": "Paris"} for i in range(40)])
    monkeypatch.setattr(contracts, "generate", lambda model, prompt, n=16, task_id=None: "Paris." if model.cand else "paris")
    cfg.update(candidate=[{"name": "e1", "edit": "e.py:f"}], contract=[{"name": "qa", "kind": "short_answer", "rows": "qa.jsonl"}],
               endpoint=[{"method": "cand:e1", "vs": "model", "rows": "novel_seal", "power_min": 0},
                         {"method": "served", "vs": "control", "rows": "test_far", "power_min": 0}])
    for st in ("prepare", "capture", "fit"):
        cli.run(cfg, out, stage=st)
    (c, d), = pipeline.candidates(cfg, out)
    assert pipeline.has(d, "dev") and not pipeline.has(d, "test")  # a candidate is captured on the dev side only
    assert pipeline.has(out, "dev") and not any(pipeline.has(out, k) for k in pipeline.SEALED + ("retention_0_seal",))  # sealed: at test
    F = json.load(open(os.path.join(out, "fit.json")))
    assert F["gates"]["cand:e1"]["contract qa"] and "retention retention_0_dev" in F["gates"]["cand:e1"]
    pipeline.prereg(cfg, out, "")
    pipeline.test(cfg, out)
    assert pipeline.has(d, "test") and pipeline.has(d, "novel_seal")  # captured at test, because an endpoint names it
    assert all(pipeline.has(out, k) for k in ("test", "test_rev", "test_swap", "novel_seal", "retention_0_seal"))
    R = json.load(open(os.path.join(out, "report.json")))
    e1, far = R["endpoints"]
    assert e1["resolved"] == "cand:e1" and e1["verdict"] in ("PASS", "FAIL", "INCONCLUSIVE") and far["verdict"] == "NO ROWS"
    assert R["contracts"]["e1"]["qa"]["verdict"] == "PASS" and R["acceptance"]["verdict"] == "REJECT"  # an endpoint had no rows
    assert {e["set"] for e in ledger.records("test_look")} >= {"test", "novel_seal", "retention_0_seal", "contract_qa_seal"}
    rc = R["retention"]["sets"]["retention_0_seal"]["cand:e1"]  # net change is gains minus losses, and both are changes
    assert rc["w2r"] - rc["r2w"] == pytest.approx(rc["delta"][0]) and rc["r2w"] + rc["w2r"] <= rc["changed"] + 1e-9
    assert "right to wrong" in open(os.path.join(out, "report.md")).read()


def test_prereg_refuses_an_underpowered_endpoint_and_records_power(run):
    cfg, out = run
    for st in ("prepare", "capture", "fit"):
        cli.run(cfg, out, stage=st)
    cfg["endpoint"] = {"margin": 0.05}  # the default power_min 0.5: no dev effect can clear a +5 point margin
    with pytest.raises(SystemExit, match="underpowered"):
        pipeline.prereg(cfg, out, "")
    assert not ledger.records("prereg")
    cfg["endpoint"] = {"margin": 0.05, "power_min": 0}  # accepted on the record
    e = pipeline.prereg(cfg, out, "")
    p, f = e["power"][0], json.load(open(os.path.join(out, "fit.json")))["power"][0]
    groups = len({r["group_id"] for r in data.load(os.path.join(out, "test.jsonl"))})
    assert p["power"] < 0.5 and p["sealed_groups"] == groups and p["se"] == pytest.approx(f["se_dev"] * (f["groups"] / groups) ** 0.5)
    cfg["endpoint"] = [{"margin": 0.05, "power_min": 0}, {"rows": "novel_seal", "power_min": 0}]  # endpoints moved after fit
    with pytest.raises(SystemExit, match="fit is stale"):  # a new comparison needs a new fit (and run --stage fit reruns it)
        pipeline.prereg(cfg, out, "")


def test_gated_hook_retention_is_also_scored_with_the_gate_forced_open(run, monkeypatch):
    cfg, out = run
    open("h.py", "w").write("def f(model):\n    pass\n")

    def cap(model, rows, fmt, p):  # the hook helps its own task and breaks food rows when it fires on them
        c = getattr(model, "cand", None)
        _fake_capture(types.SimpleNamespace(cand=None), rows, fmt, p)
        x = torch.load(p, weights_only=True)
        if c is not None:
            for i, r in enumerate(rows):
                if r["task_id"] == "air" and r["id"].startswith("f"):
                    x["logits"][i] = [2.0 if o != r["gold"] else 0.0 for o in r["options"]]
        torch.save(x, p)
    monkeypatch.setattr(capture, "capture", cap)
    cfg["candidate"] = [{"name": "h1", "hook": "h.py:f"}]
    for st in ("prepare", "capture", "fit"):
        cli.run(cfg, out, stage=st)
    r = json.load(open(os.path.join(out, "fit.json")))["retention_dev"]["sets"]["retention_0_dev"]["cand:h1"]
    assert r["delta"][0] == 0 and r["verdict"] == "PASS"  # the oracle gate keeps food rows untouched
    o = r["open"]
    assert o["delta"][0] < 0 and o["verdict"] == "FAIL" and 0 < o["router_ffr_max"] < 1 and o["r2w"] > 0
    F = json.load(open(os.path.join(out, "fit.json")))
    rt = F["router"]  # airline and food wordings share nothing: the proxy router separates them
    assert rt["false_fire"][2] <= 0.05 and rt["miss"][0] <= 0.05 and rt["n_other"] == len(data.load(os.path.join(out, "retention_0_dev.jsonl")))
    assert F["gates"]["cand:h1"]["router retention_0_dev"]  # open-gate damage is priced against the router's false fires


def test_power_unknown_refuses_and_far_endpoints_count_sealed_far_conversations(run):
    from wisetrim_lab import understand
    cfg, out = run
    cfg["endpoint"] = [{"rows": "novel_seal_far", "vs": "layer", "method": "model", "power_min": 0}]
    for st in ("prepare", "capture", "fit"):
        cli.run(cfg, out, stage=st)
    nov = json.load(open(os.path.join(out, "novelty.json")))
    far = {r["group_id"] for r in data.load(os.path.join(out, "novel_seal.jsonl")) if nov[r["id"]]["cos"] < understand.FAR}
    p = pipeline.endpoint_power(cfg, out, json.load(open(os.path.join(out, "fit.json"))))[0]
    assert p.get("sealed_groups", len(far)) == len(far) and (len(far) >= 2) == ("sealed_groups" in p)
    F = json.load(open(os.path.join(out, "fit.json")))
    F["power"] = [{**F["power"][0], "none": "no dev analogue"}]
    json.dump(F, open(os.path.join(out, "fit.json"), "w"))
    cfg["endpoint"][0]["power_min"] = 0.5  # power_min does not change the fit binding of method, vs, rows
    with pytest.raises(SystemExit, match="no dev analogue"):  # unknown power is not enough power
        pipeline.prereg(cfg, out, "")


def test_predict_serves_this_task_and_leaves_other_tasks_to_the_model_and_refuses_sealed_rows(run):
    cfg, out = run
    cli.run(cfg, out, stage="fit")  # a stage runs the stages before it
    F = json.load(open(os.path.join(out, "fit.json")))
    new = [{k: v for k, v in r.items() if k != "gold"} for r in _rows("air", 30, "x") + _rows("food", 10, "y", ["order", "menu"])]
    data.save("new.jsonl", new)
    pipeline.predict(cfg, out, "new.jsonl", "pred.jsonl")
    P = [json.loads(x) for x in open("pred.jsonl")]
    assert [p["id"] for p in P] == [r["id"] for r in new] and all(p["pred"] in r["options"] for p, r in zip(P, new))
    assert {p["by"] for p in P if p["id"].startswith("x")} == {F["served"]} and {p["by"] for p in P if p["id"].startswith("y")} == {"model"}
    # accuracy is checked on a real model: this fixture's fake states are built from the gold label, which predict never has
    with pytest.raises(AssertionError, match="sealed"):
        pipeline.predict(cfg, out, os.path.join(out, "test.jsonl"), "bad.jsonl")


def test_score_puts_the_control_next_to_the_layer_by_category_and_refuses_sealed_rows(run):
    # regressions: a stress set scored against the model only, with no equal-data control (H48), and sealed rows
    # scored outside the ledger
    cfg, out = run
    cli.run(cfg, out, stage="fit")
    # an empty message is a stress case too: scoring must answer it, not reject the file
    data.save("stress.jsonl", [{**r, "category": "odd" if i % 2 else "plain", "utterance": r["utterance"] if i else " "}
                               for i, r in enumerate(_rows("air", 40, "s"))])
    res = pipeline.score(cfg, out, "stress.jsonl")
    assert set(res["groups"]) == {"ALL", "odd", "plain"} and res["groups"]["ALL"]["n"] == 40
    assert {"model", "layer", "control"} <= set(res["groups"]["ALL"]) and "layer_minus_control" in res
    assert len(res["groups"]["odd"]["layer_minus_control"]) == 3  # an interval per group, not only over all rows
    assert {e["status"] for e in ledger.records("test_look")} == {"exposure"}  # scoring outside rows is not a look
    with pytest.raises(AssertionError, match="sealed"):
        pipeline.score(cfg, out, os.path.join(out, "test.jsonl"))


def test_task_clean_cleans_this_tasks_rows_where_they_enter_the_run(run):
    # regression: invisible characters reached the model and broke the layer (stress zero_width 0.22, H50)
    cfg, _ = run
    cfg["task"]["clean"] = True
    rows = data.load("rows.jsonl")
    rows[0]["utterance"] = "re​serve a seat"
    data.save("rows.jsonl", rows)
    out = pipeline.run_dir(cfg)
    os.makedirs(out, exist_ok=True)
    pipeline.prepare(cfg, out)
    seen = [r["utterance"] for k in ("train", "dev", "test") for r in data.load(os.path.join(out, k + ".jsonl"))]
    assert "reserve a seat" in seen and not any("​" in u for u in seen)


def test_a_stack_mixes_probe_control_and_model_and_its_corners_equal_the_single_arms(run):
    # regression: the model's own reading could not be kept in a served fusion (only layer + control), H54
    cfg, out = run
    cfg["fit"]["fuse"] = [0.5, [0, 0, 1], [0, 1, 0], [0.2, 0.6, 0.2]]
    cli.run(cfg, out, stage="fit")
    F = json.load(open(os.path.join(out, "fit.json")))
    ev = F["dev_eval"]
    assert {"stack 0/0/1", "stack 0/1/0", "stack 0.2/0.6/0.2", "fuse b=0.5"} <= set(F["served_pool"])
    assert ev["stack 0/0/1"]["dev_acc"] == ev["model"]["dev_acc"] and ev["stack 0/1/0"]["dev_acc"] == ev["control"]["dev_acc"]
    assert "dev_floor" in F["gates"]["stack 0.2/0.6/0.2"]
    A = torch.load(os.path.join(out, "layer.pt"), weights_only=True)
    assert set(A["fuse_T"]) == {"stack 0/0/1", "stack 0/1/0", "stack 0.2/0.6/0.2"}  # each stack carries its dev temperature


def test_far_tie_lets_dev_accuracy_decide_between_methods_a_row_apart_on_far_rows():
    # regression: 0.9206 against 0.9153 on 189 far rows chose a method 1.4 dev points lower (H54)
    ev = {"defer": {"novel_far": 0.9206, "dev_acc": 0.9144}, "stack": {"novel_far": 0.9153, "dev_acc": 0.9286},
          "layer": {"novel_far": 0.8571, "dev_acc": 0.9193}}
    assert pipeline.pick_served(ev, list(ev), "novel_far") == "defer"  # the default rule is unchanged
    assert pipeline.pick_served(ev, list(ev), "novel_far", tie=0.02) == "stack"
    assert pipeline.pick_served(ev, ["layer", "defer"], "novel_far", tie=0.02) == "defer" and pipeline.pick_served(ev, [], "novel_far") == "layer"


def test_sealed_acceptance_rejects_a_candidate_on_calibration_or_option_order_flips():
    """Regression (council 2026-11-12): calibration and option-order flips were recorded at test but an edit that
    worsened either was still accepted."""
    ret = lambda rise: {"sets": {"retention_0_seal": {"cand:e": {"verdict": "PASS", "ece_rise": rise}}}}
    R = lambda rise, flips: {"verdict": "PASS", "gate": {"pass": True}, "retention": ret(rise), "contracts": {},
                             "changes": {"test_rev": {"cand:e": (flips, 100), "model": (0.05, 100)}}}
    ok = lambda rise, flips: all(pipeline.acceptance(R(rise, flips), "cand:e", {}).values())
    assert ok(0.01, 0.05)
    assert not ok(0.05, 0.05)  # calibration error on a retention set rose past ece_rise_max (0.02)
    assert not ok(0.01, 0.10)  # option-order flips rose past the model's rate + flip_rise_max (0.01)
    assert all(pipeline.acceptance(R(0.05, 0.10), "layer", {}).values())  # no weight change served: nothing of the model moved


def test_inconclusive_retention_within_margin_is_not_auto_rejected():
    ret_inconc = lambda d0: {"margin": 0.02, "sets": {"retention_0_seal": {
        "cand:e": {"verdict": "INCONCLUSIVE", "delta": (d0, d0 - 0.02, d0 + 0.02), "ece_rise": 0.005}}}}
    mk = lambda d0: {"verdict": "PASS", "gate": {"pass": True}, "retention": ret_inconc(d0), "contracts": {}, "changes": {}}
    assert all(pipeline.acceptance(mk(-0.005), "cand:e", {}).values())  # point estimate inside -margin
    assert not all(pipeline.acceptance(mk(-0.03), "cand:e", {}).values())  # point estimate worse than -margin
    assert not all(pipeline.acceptance(mk(-0.005), "cand:e", {"strict_retention": True}).values())  # strict mode demands PASS


def test_prereg_force_and_allow_sealed_escape_hatches(run):
    cfg, out = run
    cli.run(cfg, out, stage="fit")
    cfg["endpoint"] = {"margin": 0.05}
    e = pipeline.prereg(cfg, out, "forced", force=True)
    assert e["forced"] is True
    sealed_rows = data.load(os.path.join(out, "test.jsonl"))
    assert not ledger.looks(sealed_rows)
    res = pipeline.score(cfg, out, os.path.join(out, "test.jsonl"), allow_sealed=True)
    assert res["rows"] > 0
    assert ledger.looks(sealed_rows)  # the escape hatch is a look: the ledger knows these conversations were scored
    pipeline.predict(cfg, out, os.path.join(out, "test.jsonl"), "pred_sealed.jsonl", allow_sealed=True)
    assert os.path.exists("pred_sealed.jsonl")



def test_extra_training_rows_from_a_sealed_conversation_are_refused(run):
    """Regression: [extra] rows were only checked for their label set, so a file holding sealed test conversations went
    straight into training."""
    cfg, out = run
    cli.run(cfg, out, stage="prepare")
    leak = data.load(os.path.join(out, "test.jsonl"))[:6]
    data.save("extra.jsonl", leak)
    with pytest.raises(AssertionError, match="sealed sets"):
        pipeline.sets({**cfg, "extra": {"rows": ["extra.jsonl"]}}, out)
    # a train_extra.jsonl made before the check existed is read on every run too
    data.save("extra.jsonl", data.load(os.path.join(out, "train.jsonl"))[:6])
    pipeline.sets({**cfg, "extra": {"rows": ["extra.jsonl"]}}, out)
    data.save(os.path.join(out, "train_extra.jsonl"), leak)
    with pytest.raises(AssertionError, match="sealed sets"):
        pipeline.sets({**cfg, "extra": {"rows": ["extra.jsonl"]}}, out)


def test_score_reads_a_served_candidate_through_its_own_weights(run):
    """Regression: with a weight-changing candidate served, score printed model, layer and control only: the served
    method had no column, because a candidate was captured on the run's own sets and nowhere else."""
    cfg, out = run
    open("e.py", "w").write("def f(model):\n    pass\n")
    cfg.update(candidate=[{"name": "e1", "edit": "e.py:f"}])
    cli.run(cfg, out, stage="fit")
    fj = os.path.join(out, "fit.json")  # the synthetic layer is perfect, so fit serves it: make this the run of a served candidate
    json.dump({**json.load(open(fj)), "served": "cand:e1"}, open(fj, "w"))
    data.save("stress.jsonl", _rows("air", 200, "s"))
    res = pipeline.score(cfg, out, "stress.jsonl")
    assert res["groups"]["ALL"]["cand:e1"] > res["groups"]["ALL"]["model"] + 0.1
    # a candidate as the control bar, and a fusion built on it as the served method: both need the candidate's reading
    json.dump({**json.load(open(fj)), "served": "fuse b=0.5", "best_control": "cand:e1"}, open(fj, "w"))
    res = pipeline.score(cfg, out, "stress.jsonl")
    assert res["groups"]["ALL"]["control"] == res["groups"]["ALL"]["cand:e1"] and "fuse b=0.5" in res["groups"]["ALL"]
