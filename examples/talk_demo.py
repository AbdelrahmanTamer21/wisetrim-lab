"""Live demo: the untouched model against its code layer, on public MultiDoGO airline messages.

    python -m wisetrim_lab run configs/multidogo_airline_onejev.toml --stage fit    # once, before the talk
    python examples/talk_demo.py configs/multidogo_airline_onejev.toml               # about 30 s
    python examples/talk_demo.py configs/multidogo_airline_onejev.toml "can I get a window seat"

1. Dev scores from the saved captures: the model's own letters against the code layer (no model needed).
2. The model loads (1.5 GB) and answers each message; the code layer reads the same forward pass.
3. Option order reversed: the layer matches options by intent name, so its answer does not move.
4. The same message asked as another task: the gate is off and the scores are the model's own, bit for bit.
"""
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wisetrim_lab import cli, code_layer, data, pipeline  # noqa: E402
from wisetrim_lab import capture as cap_mod  # noqa: E402

EXAMPLES = ["my name is arun pandi", "No, I don't need a boarding pass", "could you move me to a window seat",
            "thanks, that's everything"]


def top(options, logp):
    i = int(np.argmax(logp))
    return f"{options[i]} ({np.exp(logp[i]):.2f})"


cfg, out = cli.load_cfg(sys.argv[1])
pipeline.fit_fresh(cfg, out)
A = torch.load(os.path.join(out, "layer.pt"), weights_only=True)
task, fmt = cfg["task"]["id"], cfg["task"]["state_format"]

cap = cap_mod.load(os.path.join(out, "cap_dev.pt"))
print(f"1. Saved dev captures ({len(cap['ids']):,} messages from conversations the layer never trained on)")
model_acc = np.mean([o[int(np.argmax(lg))] == g for o, lg, g in zip(cap["options"], cap["logits"], cap["gold"])])
layer = code_layer.predict_all(cap, code_layer.as_probe(A), float(A["alpha"]), float(A["T"]))
layer_acc = np.mean([p == g for p, g in zip(code_layer.preds(layer), cap["gold"])])
print(f"   model's own answer {model_acc:.3f}    code layer {layer_acc:.3f}\n")

t0 = time.time()
model = pipeline.load_model(cfg)
print(f"2. Model loaded in {time.time() - t0:.0f} s. Each message: one forward pass, two readouts.")
ref = data.load(os.path.join(out, "dev.jsonl"))[0]  # the airline question and option list, as in training
for msg in sys.argv[2:] or EXAMPLES:
    row = {**ref, "utterance": msg, "history": ""}
    (h, lg), = cap_mod._run(model, [row], fmt)
    s, on = code_layer.apply(A, task, row["options"], lg.numpy(), h, recipe="layer")
    print(f'   "{msg}"\n      model: {top(row["options"], code_layer.logsoftmax(lg.numpy()))}\n      layer: {top(row["options"], s)}')

msg = (sys.argv[2:] or EXAMPLES)[1]
rev = {**ref, "utterance": msg, "history": "", "options": ref["options"][::-1]}
(h, lg), = cap_mod._run(model, [rev], fmt)
s, _ = code_layer.apply(A, task, rev["options"], lg.numpy(), h, recipe="layer")
print(f'\n3. Options reversed, "{msg}": layer {top(rev["options"], s)}')

s, on = code_layer.apply(A, "some-other-task", rev["options"], lg.numpy(), h, recipe="layer")
same = np.array_equal(s, lg.numpy().astype(np.float64))
print(f"4. Same request under another task id: layer active {on}, scores identical to the model's: {same}")
