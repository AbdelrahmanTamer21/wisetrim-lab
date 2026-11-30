"""write on a toy model that cannot tell three kinds of message apart: label vectors, keys, the solve, edits.add_columns."""
import types

import torch

from tests.test_locate import Backbone
from wisetrim_lab import edits, write

TOKEN = {"a": 6, "b": 7, "c": 8, "other": 9}
GOLD = {"a": "x", "b": "y", "c": "z"}


def toy():
    torch.manual_seed(0)
    bb, head = Backbone(), torch.nn.Linear(8, 20, bias=False)
    with torch.no_grad():
        head.weight.mul_(0.01)
        head.weight[:3] = torch.eye(8)[:3]  # letters A, B and C read directions 0, 1 and 2
    for p in list(bb.parameters()) + list(head.parameters()):
        p.requires_grad_(False)
    m = types.SimpleNamespace(backbone=bb, head=head, slot_ids=[0, 1, 2], device=torch.device("cpu"), rows=[])
    m.ids = lambda state, ins, opts, desc=None: [3, 4, TOKEN[state]]  # the last token is the message
    return m


def row(u, i=0):
    return {"id": f"{u}{i}", "group_id": f"{u}{i}", "task_id": "t", "utterance": u, "instruction": "?", "options": ["x", "y", "z"], "gold": GOLD.get(u, "x")}


def logits(m, u):
    with torch.no_grad():
        return write._logits(m, row(u), "{utterance}")


def test_the_write_teaches_the_labels_and_protected_keys_keep_another_tasks_answer(tmp_path):
    m, rows, labels = toy(), [row(u, i) for i in range(8) for u in "abc"], ["x", "y", "z"]
    before = [int(logits(m, u).argmax()) for u in "abc"]
    assert before != [0, 1, 2]  # the skill is missing
    layer, mod = m.backbone.layers[1], m.backbone.layers[1].mlp.down_proj
    D = write.vectors(m, rows, "{utterance}", layer, labels, passes=30, cap=3.0, log=lambda s: None)
    assert write.ceiling(m, rows, "{utterance}", layer, labels, D) == 1.0
    assert [int(logits(m, u).argmax()) for u in "abc"] == before and not layer._forward_hooks  # finding the vectors changed nothing
    stats = {"sum": torch.zeros(16, 16, dtype=torch.float64), "n": 0}
    K = write.keys(m, rows, "{utterance}", mod, stats)
    Ko = write.keys(m, [row("other")], "{utterance}", mod)
    V, cov, old = torch.stack([D[labels.index(r["gold"])] for r in rows]), (stats["sum"] / stats["n"]).float(), logits(m, "other")
    moved = {}
    for name, protect in (("bare", Ko[:0]), ("protected", Ko)):
        dW, W = write.solve(K, V, protect, cov, 0.01), mod.weight.clone()
        torch.save({"module": "layers.1.mlp.down_proj", "columns": torch.arange(16), "delta": dW}, tmp_path / "write.pt")
        with torch.no_grad():
            edits.add_columns(m, str(tmp_path / "write.pt"))
            assert [int(logits(m, u).argmax()) for u in "abc"] == [0, 1, 2]  # one matrix edit, every label now right
            moved[name] = float((logits(m, "other") - old).abs().max())
            mod.weight.copy_(W)
    assert moved["protected"] < 0.2 * moved["bare"]  # the regression: without the protect term the write fires on the other task


def test_answered_counts_the_whole_vocabulary_not_only_the_option_letters():
    from wisetrim_lab import search
    m = toy()
    with torch.no_grad():
        ha, hb = (m.backbone(input_ids=torch.tensor([[3, 4, TOKEN[u]]])).last_hidden_state[0, -1] for u in "ab")
        ha, hb = ha / ha.norm(), hb / hb.norm()
        m.head.weight[0], m.head.weight[9] = 50 * (ha - hb), 50 * (hb - ha)  # a letter wins after "a", token 9 after "b"
    assert search.answered(m, [row("a")], "{utterance}") == 1.0
    # the regression: read from the option letters alone, row "b" still has a top letter and would count as answered
    assert search.answered(m, [row("a"), row("b")], "{utterance}") == 0.5


def test_a_row_with_a_subject_is_written_at_the_subjects_last_token_however_long_the_question():
    words = {3: "the ", 4: "desk for ", 5: "Zor", 6: "vex", 7: " is?", 8: " please tell me"}
    m = types.SimpleNamespace(tok=types.SimpleNamespace(decode=lambda ids: "".join(words[i] for i in ids)))
    m.ids = lambda state, ins, opts, desc=None: [3, 4, 5, 6] + ([7, 8, 8] if ins == "long" else [7])
    r = {"id": "f", "utterance": "u", "instruction": "short", "options": ["x"], "subject": "Zorvex"}
    assert write._at(m, r, "{utterance}") == -2 and write._at(m, {**r, "instruction": "long"}, "{utterance}") == -4  # token 6 both times
    # the regression: without "subject" the fact would be written at the answer position, which a reworded question moves
    assert write._at(m, {k: v for k, v in r.items() if k != "subject"}, "{utterance}") == -1


def test_columns_picks_the_ones_specific_to_the_answers_not_the_loudest():
    K, var = torch.ones(10, 6), torch.ones(6)
    K[:, 0], var[0] = 10.0, 400.0  # column 0 is loud at the answers and louder still everywhere else
    K[:, 3], K[:, 5] = 4.0, 3.0
    assert write.columns(K, torch.diag(var), 2).tolist() == [3, 5]  # the regression: ranked by size alone, column 0 comes first
    assert write.columns(K, torch.diag(var)).tolist() == list(range(6))
