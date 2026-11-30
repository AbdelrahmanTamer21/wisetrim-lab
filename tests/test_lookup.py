"""lookup on a toy model: facts as one key per subject, added as new neurons; other inputs are not written on."""
import types

import torch

from tests.test_graft import Mlp
from tests.test_locate import Backbone
from wisetrim_lab import capture, edits, lookup, write

TOKEN = {"a": 6, "b": 7, "c": 8, "p": 9, "q": 10, "r": 11, "s": 12}
GOLD = {"a": "x", "b": "y", "c": "z"}


def row(u, i=0):
    return {"id": f"{u}{i}", "group_id": f"{u}{i}", "task_id": u if u in "pqrs" else "t", "utterance": u, "instruction": "?",
            "options": ["x", "y", "z"], "gold": GOLD.get(u, "x"), "subject": u, "at": -1}


def test_a_lookup_writes_each_subject_s_fact_as_new_neurons_and_nothing_on_other_inputs(tmp_path, monkeypatch):
    torch.manual_seed(0)
    bb, head = Backbone(), torch.nn.Linear(8, 20, bias=False)
    for layer in bb.layers:
        layer.mlp = Mlp(8, 16)
    with torch.no_grad():
        head.weight.mul_(0.01)
        head.weight[:3] = torch.eye(8)[:3]
    for p in list(bb.parameters()) + list(head.parameters()):
        p.requires_grad_(False)
    m = types.SimpleNamespace(backbone=bb, head=head, slot_ids=[0, 1, 2], device=torch.device("cpu"), rows=[])
    m.ids = lambda state, ins, opts, desc=None: [3, 4, 3, 4, 3, TOKEN[state]]
    task = [row(u, i) for i in range(8) for u in "abc"]
    monkeypatch.setattr(write, "setup", lambda cfg, out: (m, ["x", "y", "z"], task, task[:9], task, [row(u, i) for i in range(4) for u in "pqrs"]))
    lookup.main({"task": {"state_format": "{utterance}"}, "model": {"path": "toy"}, "write": {"block": 1, "passes": 30, "cap": 3.0, "lam": 0.01}}, str(tmp_path))
    logits = lambda us: torch.stack([write._logits(m, row(u), "{utterance}") for u in us])
    assert logits("abc").argmax(-1).tolist() != [0, 1, 2]  # the facts are missing
    others, state = logits("pqrs"), {k: v.clone() for k, v in bb.state_dict().items()}
    before = {k: v.detach().clone() for k, v in capture.tensors((bb, head)).items()}
    with torch.no_grad():
        edits.apply(m, str(tmp_path / "lookup.pt"))  # the file says it is to be added, not pasted
    assert bb.layers[1].mlp.gate_proj.out_features == 16 + 6 and logits("abc").argmax(-1).tolist() == [0, 1, 2]
    assert (logits("pqrs") - others).abs().max() < 1e-3  # the regression: a threshold that lets other inputs through
    stats = capture.edit_stats(before, (bb, head))
    assert stats["tensors_changed"] == 3 and stats["params_changed"] == 6 * 8 * 3  # only the added weights count as changed
    try:
        edits.widen(m, str(tmp_path / "lookup.pt"))
        raise SystemExit("a second widen was accepted")
    except AssertionError:
        pass
    edits.narrow(m, str(tmp_path / "lookup.pt"))
    assert all(torch.equal(v, state[k]) for k, v in bb.state_dict().items())
