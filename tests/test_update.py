"""A graft that is updated or widened: slot reservation, widening with bit-exact rollback, 2-block cascade lineage."""
import types

import pytest
import torch
import torch.nn.functional as F

from wisetrim_lab import edits, graft


class _Mlp(torch.nn.Module):
    def __init__(self, d=12, w=24):
        super().__init__()
        self.gate_proj = torch.nn.Linear(d, w, bias=False)
        self.up_proj = torch.nn.Linear(d, w, bias=False)
        self.down_proj = torch.nn.Linear(w, d, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def _model(n_blocks=2, d=12, w=24):
    torch.manual_seed(0)
    layers = [types.SimpleNamespace(mlp=_Mlp(d, w)) for _ in range(n_blocks)]
    for lyr in layers:
        for p in lyr.mlp.parameters():
            p.requires_grad_(False)
    return types.SimpleNamespace(backbone=types.SimpleNamespace(layers=layers))


def test_unused_exclude_and_occupied_neurons_guarantee_disjoint_multi_skill_slots(tmp_path):
    model = _model(1, d=12, w=24)
    mlp = model.backbone.layers[0].mlp
    seen = torch.randn(64, 12)
    idx_a, _ = graft.unused(mlp, seen, 6)
    ga = tmp_path / "skill_a.pt"
    torch.save({"block": 0, "neurons": idx_a}, ga)
    taken = graft.occupied_neurons([str(ga)], 0)
    assert set(taken) == set(idx_a.tolist())
    idx_b, _ = graft.unused(mlp, seen, 6, exclude=taken)
    assert len(set(idx_a.tolist()) & set(idx_b.tolist())) == 0
    with pytest.raises(AssertionError, match="unreserved"):
        graft.unused(mlp, seen, 20, exclude=taken)


def test_widen_slots_preserves_bit_exact_rollback_from_live_grafted_model(tmp_path):
    model = _model(1, d=12, w=24)
    mlp = model.backbone.layers[0].mlp
    before = {k: v.clone() for k, v in mlp.state_dict().items()}
    seen = torch.randn(64, 12)

    idx1 = torch.tensor([1, 4, 7])
    orig1 = [mlp.gate_proj.weight[idx1].clone(), mlp.up_proj.weight[idx1].clone(), mlp.down_proj.weight[:, idx1].clone()]
    v1 = {
        "block": 0, "neurons": idx1, "gate": torch.randn(3, 12), "up": torch.randn(3, 12), "down": torch.randn(12, 3),
        "was": edits.rows_sha(mlp, idx1), "old": orig1, "version": 1,
    }
    edits.graft(model, v1)  # live model currently carries v1

    # Widen live 3-slot graft to 6 slots while model carries v1.
    ix, orig, was = graft.earlier(mlp, v1)
    idx2, orig2, was2 = graft.widen_slots(mlp, seen, ix, orig, was, target_n=6)
    assert len(idx2) == 6 and len(set(idx2.tolist())) == 6
    assert torch.equal(idx2[:3], idx1)

    v2 = {
        "block": 0, "neurons": idx2, "gate": torch.randn(6, 12), "up": torch.randn(6, 12), "down": torch.randn(12, 6),
        "was": was2, "old": orig2, "version": 2,
    }
    edits.graft(model, v2)   # pastes cleanly directly over live v1
    edits.ungraft(model, v2)  # restores exact untouched model weights bit-for-bit!
    assert all(torch.equal(v, before[k]) for k, v in mlp.state_dict().items())


def test_earlier_cascade_handles_untouched_and_live_pasted_models_and_rollback():
    model = _model(2, d=12, w=24)
    mlp0, mlp1 = model.backbone.layers[0].mlp, model.backbone.layers[1].mlp
    before0 = {k: v.clone() for k, v in mlp0.state_dict().items()}
    before1 = {k: v.clone() for k, v in mlp1.state_dict().items()}
    i0, i1 = torch.tensor([0, 2, 4]), torch.tensor([1, 3, 5, 7])
    o0 = [mlp0.gate_proj.weight[i0].clone(), mlp0.up_proj.weight[i0].clone(), mlp0.down_proj.weight[:, i0].clone()]
    o1 = [mlp1.gate_proj.weight[i1].clone(), mlp1.up_proj.weight[i1].clone(), mlp1.down_proj.weight[:, i1].clone()]
    c1 = {
        "kind": "cascade", "block": 0, "next_block": 1, "version": 1, "labels": ["a", "b"],
        "blocks": [
            {"block": 0, "neurons": i0, "gate": torch.randn(3, 12), "up": torch.randn(3, 12), "down": torch.randn(12, 3),
             "was": edits.rows_sha(mlp0, i0), "old": o0, "scale_dose": False},
            {"block": 1, "neurons": i1, "gate": torch.randn(4, 12), "up": torch.randn(4, 12), "down": torch.randn(12, 4),
             "was": edits.rows_sha(mlp1, i1), "old": o1, "scale_dose": True},
        ],
    }
    info_u, pasted_u = graft.earlier_cascade(model, c1)
    assert not pasted_u
    edits.graft(model, c1)
    info_p, pasted_p = graft.earlier_cascade(model, c1)
    assert pasted_p
    # Build v2 from the verified lineage, paste over live v1, and ungraft back to untouched weights.
    c2 = {
        **c1, "version": 2,
        "blocks": [
            {**c1["blocks"][0], "gate": torch.randn(3, 12), "was": info_p[0][2], "old": info_p[0][1]},
            {**c1["blocks"][1], "gate": torch.randn(4, 12), "was": info_p[1][2], "old": info_p[1][1]},
        ],
    }
    edits.graft(model, c2)
    edits.ungraft(model, c2)
    assert all(torch.equal(v, before0[k]) for k, v in mlp0.state_dict().items())
    assert all(torch.equal(v, before1[k]) for k, v in mlp1.state_dict().items())
