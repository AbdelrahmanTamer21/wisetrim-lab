"""scout: one gradient pass says which blocks a push can steer from and which can read the label."""
import types

import torch
import torch.nn.functional as F

from wisetrim_lab import scout, write


class Mlp(torch.nn.Module):
    def __init__(self, d=8, w=16):
        super().__init__()
        self.gate_proj, self.up_proj, self.down_proj = (torch.nn.Linear(a, b, bias=False) for a, b in ((d, w), (d, w), (w, d)))

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(torch.nn.Module):
    def __init__(self, wipe=False):
        super().__init__()
        self.mlp, self.wipe = Mlp(), wipe

    def forward(self, h):
        h = h + self.mlp(h)
        return h * torch.tensor([0., 0., 0., 1., 1., 1., 1., 1.]) if self.wipe else h  # a block that erases the answer directions


class Backbone(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.emb, self.layers = torch.nn.Embedding(20, 8), torch.nn.ModuleList([Block(), Block(wipe=True), Block(), Block()])

    def get_input_embeddings(self):
        return self.emb

    def forward(self, input_ids, use_cache=False):
        h = self.emb(input_ids)
        for layer in self.layers:
            h = layer(h)
        return types.SimpleNamespace(last_hidden_state=h)


def test_the_scout_ranks_a_block_whose_pushes_are_erased_below_the_blocks_that_reach_the_answer():
    torch.manual_seed(0)
    bb, head = Backbone(), torch.nn.Linear(8, 20, bias=False)
    with torch.no_grad():
        bb.emb.weight.mul_(0.05)
        for layer in bb.layers:
            for p in layer.mlp.parameters():
                p.zero_()  # no MLP carries a push around the wipe
        head.weight.zero_()
        head.weight[:3] = torch.eye(8)[:3]  # letters A, B, C read directions 0, 1, 2
        bb.emb.weight[:, 3:6] = 0
        for t, k in ((10, 3), (11, 4), (12, 5)):
            bb.emb.weight[t, k] = 2.0  # the label is readable (directions 3 to 5) but nothing writes it to the answer
    for p in list(bb.parameters()) + list(head.parameters()):
        p.requires_grad_(False)
    m = types.SimpleNamespace(backbone=bb, head=head, slot_ids=[0, 1, 2], device=torch.device("cpu"), rows=[], _cap={})
    labels = ["x", "y", "z"]
    rows = [{"id": f"{i}", "ids": [3, 4, 5, 10 + i % 3], "options": labels, "gold": labels[i % 3]} for i in range(30)]
    G, size, X = scout.passes(m, rows, None, labels, log=lambda s: None)
    assert G.shape == (4, 3, 8) and X.shape == (4, 30, 8)
    assert float(G[0].abs().max()) == 0 < float(G[2, :, :3].abs().max())  # block 0's answer directions are wiped at block 1
    push = []
    for b in range(4):
        D = 3.0 * size[b] * G[b] / G[b].norm(dim=-1, keepdim=True).clamp(min=1e-12)
        push.append(write.ceiling(m, rows, None, bb.layers[b], labels, D))
    assert push[0] < 0.5 and min(push[1:]) == 1.0  # the regression: a scout that sends the search to a block that cannot steer
    assert scout.read(X[2], torch.tensor([i % 3 for i in range(30)]).numpy()) == 1.0
