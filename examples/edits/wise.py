"""WiSE merge, a gradient-free weight edit: W = (1 - t) * W_model + t * W_donor, for every parameter.

The donor must share the architecture (for example the base checkpoint a fine-tune came from). t = 0 is the model,
t = 1 the donor. This is `wisetrim_lab.edits.task_arith` with the model itself as base; it is kept so older configs
(`edit = "examples/edits/wise.py:apply"`, `donor_revision`) still run. New configs can call task_arith directly:
    [[candidate]]
    name = "wise-0.5"
    edit = "wisetrim_lab.edits:task_arith"
    args = { donor = "Qwen/Qwen3.5-0.8B", revision = "<commit>", t = 0.5 }
"""
from wisetrim_lab.edits import task_arith


def apply(model, donor, t, donor_revision=None):
    task_arith(model, donor, t, revision=donor_revision)  # W + t (D - W) = (1 - t) W + t D, with the donor checks
