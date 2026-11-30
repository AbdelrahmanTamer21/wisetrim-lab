"""locate + edits.patch on a toy model with one planted neuron that pushes every answer to the wrong letter."""
import types

import torch

from wisetrim_lab import edits, locate


class Mlp(torch.nn.Module):
    def __init__(self, d, w):
        super().__init__()
        self.up, self.down_proj = torch.nn.Linear(d, w), torch.nn.Linear(w, d, bias=False)

    def forward(self, x):
        return self.down_proj(torch.relu(self.up(x)))


class Block(torch.nn.Module):
    def __init__(self, d, w):
        super().__init__()
        self.mlp = Mlp(d, w)

    def forward(self, h):
        return h + self.mlp(h)


class Backbone(torch.nn.Module):
    def __init__(self, d=8, w=16):
        super().__init__()
        self.emb, self.layers = torch.nn.Embedding(20, d), torch.nn.ModuleList([Block(d, w) for _ in range(3)])

    def get_input_embeddings(self):
        return self.emb

    def forward(self, input_ids, use_cache=False):
        h = self.emb(input_ids)
        for layer in self.layers:
            h = layer(h)
        return types.SimpleNamespace(last_hidden_state=h)


def toy():
    torch.manual_seed(0)
    bb, head = Backbone(), torch.nn.Linear(8, 20, bias=False)
    with torch.no_grad():
        for p in list(bb.parameters()) + list(head.parameters()):
            p.mul_(0.01)
        u = torch.eye(8)
        head.weight[0], head.weight[1] = u[0], u[1]      # letters A and B read directions 0 and 1
        bb.emb.weight[:] = 2 * u[0]                       # every prompt says "A" ...
        bb.layers[1].mlp.up.bias[5] = 3.0                 # ... but neuron 5 of block 1 is always on
        bb.layers[1].mlp.down_proj.weight[:, 5] = 2 * u[1]  # and writes "B", harder
    for p in list(bb.parameters()) + list(head.parameters()):
        p.requires_grad_(False)
    return types.SimpleNamespace(backbone=bb, head=head, slot_ids=[0, 1, 2], device=torch.device("cpu"), _cap={}, rows=[],
                                 ids=lambda state, ins, opts, desc=None: [3, 4, 5])


ROWS = [{"id": str(i), "group_id": str(i), "task_id": "t", "utterance": "hi", "instruction": "?", "options": ["x", "y", "z"], "gold": "x"} for i in range(4)]


def answer(m):
    return int(m.head(m.backbone(input_ids=torch.tensor([[3, 4, 5]])).last_hidden_state[0, -1])[:3].argmax())


def test_locate_ranks_the_planted_neuron_first_and_the_patch_removes_the_behaviour_where_a_random_one_does_not(tmp_path):
    m = toy()
    assert answer(m) == 1  # the behaviour: every answer is B
    s = locate.scores(m, ROWS, [], "{utterance}")
    assert divmod(int(s["harm"].argmax()), s["harm"].shape[1]) == (1, 5)
    assert not s["harm"].requires_grad  # an accumulator attached to the graph keeps every row's activations alive
    assert not m.backbone.emb._forward_hooks and not m.backbone.layers[0].mlp.down_proj._forward_pre_hooks
    torch.save(s, tmp_path / "locate.pt")
    with torch.no_grad():
        seed = next(x for x in range(9) if int(torch.randperm(16, generator=torch.Generator().manual_seed(x + 1))[0]) != 5)
        edits.patch(m, str(tmp_path / "locate.pt"), k=1, factor=0.2, seed=seed)  # the control: a random neuron of the same block
        assert answer(m) == 1
        edits.patch(m, str(tmp_path / "locate.pt"), k=1, factor=0.2)
        assert answer(m) == 0


def test_the_guard_drops_a_neuron_that_retention_rows_lean_on(tmp_path):
    m = toy()
    keep = [{**r, "gold": "y"} for r in ROWS]  # for these rows the model's own answer (B) is what must stay
    s = locate.scores(m, ROWS, keep, "{utterance}")
    assert s["keep"][1, 5] > 0.9 * s["harm"][1, 5]  # the same neuron carries the kept answers, so harm - keep no longer singles it out
