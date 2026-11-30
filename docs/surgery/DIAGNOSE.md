# Diagnose: what kind of error is this?

Read this at workflow steps 1 and 3. A diagnosis labels each error bucket as an **obstacle**, a **gap**, a **readout**
problem or a **format** problem. The label picks the rung.

## Spec

The spec is the bench config. Beyond the task, data and model, these sections state the result:

```toml
[novel]                        # a behaviour to gain: never-seen wordings, split into dev and seal
rows = "data/clinc_finance.jsonl"

[retention]                    # behaviours to keep: other tasks, split into a dev half (gates) and a seal half
rows = ["data/airline.jsonl"]
n = 300
margin = 0.01

[[contract]]                   # a generated behaviour to keep: short_answer or rate (see wisetrim_lab/contracts.py)
name = "refusals"
kind = "rate"
rows = "data/prompts.jsonl"
pattern = "i can(no|')t help"

[keep]                         # leak gates on dev, against the code layer
ece_rise_max = 0.02
flip_rise_max = 0.01

[budget]
max_params_changed = 0.05      # share of weights a candidate may change

[[endpoint]]                   # every endpoint must pass; the default is served minus control on test
method = "served"
vs = "control"
rows = "test"                  # test | test_far | novel_seal | novel_seal_far
margin = 0.0                   # PASS needs the CI lower bound above it: -0.01 is non-inferiority by 1 point
```

Five scoring contracts cover most use cases. `choice`, `short_answer` and `rate` exist.
- `choice`: one label from a list; letter logits.
- `short_answer`: extraction or a short answer; exact match or token F1 on the first non-empty line, under greedy
  decoding.
- `judged`: free generation, scored by a pinned judge model, with a human spot-check of a fixed sample.
- `rate`: a behaviour's frequency, such as refusals or format violations, on a fixed prompt set.
- `cost`: latency, memory and size, for pruning and quantization.

## Probes

Run each probe on dev captures. "Exists" means the bench already computes it.

| probe | question it answers | how | status |
|---|---|---|---|
| **knows vs says** | Does the model hold the answer it fails to give? | Probe-only accuracy (frozen states) against the model's own accuracy, per class | exists (`probe-only` vs `model`) |
| **layer curve** | Where does the information appear? | Probe accuracy per captured layer | exists (`diagnose`) |
| **locate** | Which components carry it? | Activation patching between a right and a wrong input; attribution patching for speed | planned (H21 code) |
| **obstacle** | Is something pushing against the right answer? | Total-effect attribution: components whose removal raises the right answer's logit | planned (H19/H21 code) |
| **curvature** | Where would an edit hurt the behaviour to keep? | Diagonal Fisher of the keep sets' loss, per block | planned (H15 code) |
| **novelty** | Is an error new wording, or a copy of training? | Max char-gram cosine to training text; accuracy by band | exists |
| **format** | Is it the answer format, not the meaning? | Option-order flips; history removal and swap | exists |
| **labels** | Is the gold label wrong? | Confident out-of-fold disagreements of the probe and two controls, sent for human review | planned |
| **headroom** | What could combining two methods reach? | Oracle: a row counts as right if either method is right | exists (`diagnose`) |

## From diagnosis to rung

| finding | label | start at |
|---|---|---|
| Probe right and model wrong, on the same rows | readout | rung 1 (code layer). If it must be baked into the weights: rung 3 |
| Probe and model both wrong; the layer curve stays flat | gap | data first: `[extra]` wordings, retrieval, or rung 5; a donor at rung 4 if one is good at it |
| Model right on new wording and the layer wrong; layer right on company rows | readout conflict | rung 1 with a defer head (needs a `[novel]` set) |
| Obstacle components found, with a small total effect each | obstacle | rung 3 (ablation or scaling), gated by task if possible |
| One direction mediates a behaviour (refusal, style, language) | obstacle | rung 2 (gated steering); rung 3 (direction ablation) only if it must be global |
| A fact or mapping is wrong and localised in one MLP layer | obstacle | rung 3 (rank-one edit, null-space constrained) |
| Another model is good at the want set, with the same architecture | gap | rung 4 merge, toward that donor; check every keep set |
| The fine-tuned model lost general skill | leak | rung 4: WiSE back toward the base |
| Errors are option-order flips or depend on the history | format | rung 0 (prompt, descriptions) before anything else |
| Gold labels disagree with every method on the same rows | labels | fix the data; no rung |

Curvature is a guard to build (planned above). In H15, random noise in blocks 0-3 cost -0.70 on real use, while
blocks 16-22 cost nothing; structured edits were not tested by block.
