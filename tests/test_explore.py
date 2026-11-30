"""explore on a toy model: one capture, a linear write and a graft saved side by side, both applied by edits.apply."""
import json
import types

import torch

from tests.test_graft import Mlp
from tests.test_locate import Backbone
from wisetrim_lab import edits, explore, write, graft

TOKEN = {"a": 6, "b": 7, "c": 8, "p": 9, "q": 10, "r": 11, "s": 12}
GOLD = {"a": "x", "b": "y", "c": "z"}


def row(u, i=0):
    return {"id": f"{u}{i}", "group_id": f"{u}{i}", "task_id": u if u in "pqrs" else "t", "utterance": u, "instruction": "?",
            "options": ["x", "y", "z"], "gold": GOLD.get(u, "x")}


def test_explore_saves_both_kinds_of_edit_and_one_edit_function_applies_either(tmp_path, monkeypatch, capsys):
    torch.manual_seed(0)
    bb, head = Backbone(), torch.nn.Linear(8, 20, bias=False)
    for layer in bb.layers:
        layer.mlp = Mlp(8, 16)  # the gated form a graft needs
    with torch.no_grad():
        head.weight.mul_(0.01)
        head.weight[:3] = torch.eye(8)[:3]
    for p in list(bb.parameters()) + list(head.parameters()):
        p.requires_grad_(False)
    m = types.SimpleNamespace(backbone=bb, head=head, slot_ids=[0, 1, 2], device=torch.device("cpu"), rows=[])
    m.ids = lambda state, ins, opts, desc=None: [3, 4, 3, 4, 3, TOKEN[state]]
    task = [row(u, i) for i in range(8) for u in "abc"]
    monkeypatch.setattr(write, "setup", lambda cfg, out: (m, ["x", "y", "z"], task, task[:9], task, [row(u, i) for i in range(4) for u in "pqrs"]))
    cfg = {"task": {"state_format": "{utterance}"}, "model": {"path": "toy"}, "write": {"block": 1, "passes": 30, "cap": 3.0, "lam": 0.01},
           "explore": {"arms": [{"method": "write"}, {"method": "write", "columns": 8}, {"method": "graft", "neurons": 4, "steps": 800, "balance": "tasks"}]}}
    explore.main(cfg, str(tmp_path))
    with open(tmp_path / "explore.json") as fh:
        table = json.load(fh)
    assert [r["arm"] for r in table] == ["b1_write", "b1_write_8", "b1_graft_4_800_tasks"]
    assert all(r["unseen_size"] is not None for r in table) and "fewer than four" not in capsys.readouterr().out  # one of four families was left out and measured
    answers = lambda: [int(write._logits(m, row(u), "{utterance}").argmax()) for u in "abc"]
    assert answers() != [0, 1, 2]  # the skill is missing
    state = {k: v.clone() for k, v in bb.state_dict().items()}
    for r in table:
        with torch.no_grad():
            edits.apply(m, r["path"])  # the regression: a graft file sent to add_columns (or the reverse) does not apply
            assert answers() == [0, 1, 2], r["arm"]
        bb.load_state_dict(state)
    # a second round with one more block and a stack: block 1 is neither read nor fitted again, and the stack is one candidate
    fits, real = [], graft.fit
    monkeypatch.setattr(graft, "fit", lambda *a, **k: fits.append(1) or real(*a, **k))
    cfg["explore"].update(blocks=[1, 2], arms=[{"method": "graft", "neurons": 4, "steps": 800, "balance": "tasks", "blocks": [1]},
                                               {"method": "graft", "neurons": 2, "steps": 800, "blocks": [2]}],
                          stacks=[["b1_graft_4_800_tasks", "b2_graft_2_800"]])  # each block its own number of neurons
    explore.main(cfg, str(tmp_path))
    out = capsys.readouterr().out
    assert len(fits) == 2 and "fitted in an earlier round" in out  # the regression: every round pays for every arm again
    stack = json.loads(out.split("grid = { path = ")[1].split(" }")[0])[-1]
    assert isinstance(stack, list) and [len(torch.load(f, weights_only=True)["neurons"]) for f in stack] == [4, 2]
    with torch.no_grad():
        edits.apply(m, stack)
    changed = [not torch.equal(v, state[k]) for k, v in bb.state_dict().items() if "down_proj" in k]
    assert changed == [False, True, True]  # both blocks of the stack carry their graft
    assert {r["arm"] for r in json.load(open(tmp_path / "explore.json"))} >= {"b1_write", "b2_graft_2_800"}  # earlier rounds stay in the book
