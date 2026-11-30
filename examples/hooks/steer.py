"""Gated steering (rung 2): add a direction to the residual stream after one block, only for one task's rows.

    [[candidate]]
    name = "steer-l12"
    hook = "examples/hooks/steer.py:apply"
    args = { direction = "runs/<run>/direction.pt", layer = 12, scale = 4.0 }

The hook returns None (no change) for a forward whose rows all belong to another task, so other tasks see the
untouched model bit for bit; in a mixed batch only this task's rows are changed. direction.pt holds a 1-D tensor of
the hidden size, for example a mean difference of residual states between two classes.
"""
import torch


def apply(model, direction, layer, scale=1.0):
    r = torch.load(direction, weights_only=True).float().flatten()
    assert torch.isfinite(r).all() and r.norm() > 0, "direction must be finite and non-zero"
    r = (scale * r / r.norm()).to(model.device)

    def hook(mod, inp, out):
        on = [i for i, x in enumerate(model.rows) if x.get("task_id") == model.hook_task]
        if not on:
            return None  # off: the block's output object is returned untouched
        h = out[0] if isinstance(out, tuple) else out
        assert h.shape[-1] == r.numel(), f"direction has {r.numel()} values, the residual stream {h.shape[-1]}"
        h = h.clone()
        h[on] = h[on] + r.to(h.dtype)  # only this task's rows change; the others keep their exact values
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

    model.backbone.layers[layer].register_forward_hook(hook)
