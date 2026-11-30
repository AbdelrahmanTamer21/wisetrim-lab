"""neurons.energy + edits.prune: the census ranks what a block would miss least, and the prune zeroes exactly that."""
import types

import torch
import torch.nn.functional as F

from wisetrim_lab import edits, neurons, write


class Mlp(torch.nn.Module):
    def __init__(self, d=6, w=10):
        super().__init__()
        self.gate_proj, self.up_proj, self.down_proj = (torch.nn.Linear(a, b, bias=False) for a, b in ((d, w), (d, w), (w, d)))

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def test_the_census_ranks_a_silent_neuron_last_and_the_prune_zeroes_the_idlest_share(tmp_path, monkeypatch):
    torch.manual_seed(0)
    mlps = [Mlp(), Mlp()]
    for m in mlps:
        for p in m.parameters():
            p.requires_grad_(False)
    mlps[0].up_proj.weight[4] = 0          # never fires
    mlps[1].down_proj.weight[:, 2] *= 1e-3  # fires, writes next to nothing
    model = types.SimpleNamespace(backbone=types.SimpleNamespace(layers=[types.SimpleNamespace(mlp=m) for m in mlps]))
    monkeypatch.setattr(write, "_logits", lambda model, r, fmt: [m(r["x"][None]) for m in mlps])  # a "forward pass": every block reads the row
    rows = [{"x": torch.randn(5, 6)} for _ in range(20)]
    E = neurons.energy(model, rows, None, log=lambda s: None)
    assert E.shape == (2, 10) and int(E[0].argmin()) == 4 and int(E[1].argmin()) == 2 and float(E[0, 4]) == 0
    # energy is mean squared firing x squared output size: checked against the definition on block 0
    x = torch.cat([r["x"] for r in rows])
    want = (F.silu(x @ mlps[0].gate_proj.weight.T) * (x @ mlps[0].up_proj.weight.T)).pow(2).mean(0) * mlps[0].down_proj.weight.pow(2).sum(0)
    assert torch.allclose(E[0].float(), want, rtol=1e-4)
    assert abs(float(neurons.idle_share(E, 0.1)[1]) - float(E[1, 2] / E[1].sum())) < 1e-9
    torch.save({"energy": E}, tmp_path / "census.pt")
    before = [m.down_proj.weight.clone() for m in mlps]
    edits.prune(model, str(tmp_path / "census.pt"), 0.2)
    for b, m in enumerate(mlps):  # the regression: a prune that takes other neurons than the census's idlest
        gone = (m.down_proj.weight.abs().sum(0) == 0).nonzero().flatten().tolist()
        assert sorted(gone) == sorted(E[b].argsort()[:2].tolist())
        kept = [i for i in range(10) if i not in gone]
        assert torch.equal(m.down_proj.weight[:, kept], before[b][:, kept])
    for m, w in zip(mlps, before):
        m.down_proj.weight.copy_(w)
    edits.prune(model, str(tmp_path / "census.pt"), 0.2, seed=1)  # the control: as many neurons, drawn at random
    assert all(int((m.down_proj.weight.abs().sum(0) == 0).sum()) == 2 for m in mlps)
    for m, w in zip(mlps, before):
        m.down_proj.weight.copy_(w)
    edits.prune(model, str(tmp_path / "census.pt"), under=0.01)  # by threshold: only the neurons far under their block's mean, however few
    assert [(m.down_proj.weight.abs().sum(0) == 0).nonzero().flatten().tolist() for m in mlps] == [[4], [2]]
