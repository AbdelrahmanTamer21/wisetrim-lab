# WiseTrim Lab

A workbench for **weight surgery** (improving classification accuracy without regressions) and **inference optimization** (profiling bottlenecks and validating speedups against the stock logits, within a stated tolerance) on small decision & causal language models. Tested on the Qwen3.5 family at 0.8B, with checks on Llama-3.2-1B, Qwen2.5-1.5B and SmolLM2-360M.

Bring a Hugging Face causal LM whose decoder loads as `.model` with an `lm_head` (`Qwen3.5` / OneJev, `Llama`, `Qwen2.5` and `SmolLM2` are the ones tested) and any classification dataset. One CLI discovers the best accuracy method for your exact regression tolerance, profiles where inference time goes, and scores each result against equal-data baselines, retention tasks, and a sealed-set ledger.

## Paper

This repository holds the code, the result files and the dated predictions behind *Grafting Reversible Classification
Skills into Dormant Neurons of Compact Language Models* (Abdelrahman Tamer, 2026).

- Source and build: [research/neuron-grafting/paper](research/neuron-grafting/paper) (`tectonic paper.tex`, 14 pages).
- Which file each table comes from, what was scored when, and what is still open:
  [research/neuron-grafting/README.md](research/neuron-grafting/README.md).
- The paper's main checkpoint, Decision-0.8B, is a private fine-tune and its weights are not released. The public
  panels use `Qwen/Qwen3.5-0.8B`, `unsloth/Llama-3.2-1B-Instruct` (the copy the scripts load, revision `5a8abab4`) and
  `Qwen/Qwen2.5-1.5B-Instruct`.
- To cite it, use [CITATION.cff](CITATION.cff) (GitHub's "Cite this repository").

---

## Commands

`wisetrim-lab` with no arguments lists every command with one line each. `wisetrim-lab help <command>` (or
`<command> --help`) prints its flags, and `wisetrim-lab help --json` gives the whole list as data. All three are read
from the parser in `wisetrim_lab/cli.py`, so they cannot drift from the code.

Two entry points: `discover <config>` to find an accuracy edit within a regression budget, and `profile <config>` to
see where inference time goes. While tuning, stop at `run <config> --stage fit`: `--stage test` opens the sealed sets.

---

## Quick Start: Improve Accuracy on Your Model & Dataset

```bash
uv venv && uv pip install -e . && source .venv/bin/activate

# 1. Scaffold rows + config from CSV/TSV/JSONL (an HF causal LM with the interface above)
wisetrim-lab init tickets.csv --task support --group customer_id \
  --model Qwen/Qwen3.5-0.8B --revision 2fc06364715b967f1860aea9cf38778875588b17   # a hub model is pinned to a commit
wisetrim-lab doctor configs/support.toml

# 2. Prepare frozen train/dev/test/retain/novel splits
wisetrim-lab run configs/support.toml --stage prepare

# 3. Auto-discover the best block, method, and Pareto operating point
wisetrim-lab discover configs/support.toml --profile balanced
# Or set custom regression limits for your exact use case:
wisetrim-lab discover configs/support.toml --max-ret-loss 0.01 --max-far-drop 0.03 --max-shuf-gap 0.04

# 4. Paste the recommended [[candidate]] into configs/support.toml, fit gates, freeze, and verify once on sealed test
wisetrim-lab run configs/support.toml --stage fit
wisetrim-lab prereg configs/support.toml --note "cascade_balanced selected on dev"
wisetrim-lab run configs/support.toml --stage test
```

### User Regression Profiles (`discover`)

Different applications tolerate different accuracy-vs-regression trade-offs:

| Profile | `ret_loss_max` (right→wrong) | `ret_drop_max` | `far_drop_max` (`novel_dev`) | `shuf_gap_max` (`dev - dev_shuf`) | Best for |
|---|---:|---:|---:|---:|---|
| `strict` | `0.000` | `0.005` | `0.010` | `0.030` | Multi-task shared models requiring near-zero regression |
| `balanced` | `0.010` | `0.010` | `0.025` | `0.040` | Strong domain gains with small acceptable regression |
| `max-accuracy` | `0.025` | `0.025` | `0.060` | `0.060` | Peak domain accuracy while still rejecting option memorization |

Every `discover` run automatically creates a deterministic option-letter-shuffled split (`dev_shuf`) to catch letter-slot memorization, and never reads sealed `test` or `novel_seal`. Without `[retention]` rows the retention limits measure nothing, and `discover` says so.

---

## Quick Start: Profile & Optimize Inference Speed

```bash
wisetrim-lab profile configs/support.toml --target-rps 100 --max-p95-ms 80
```

`profile` runs on a Hugging Face causal LM with the interface above (MPS, CUDA, or CPU) and outputs `runs/<task>-<hash>/profile.json`:
1. **Op-by-op breakdown**: Measures exact ms & % time across `linear_gemm`, `mixer_recurrence_and_attn` (GDN/Attn), `norm`, `conv`, `embedding`, and `lm_head` (full vocab vs 26-option `slot_logits`).
2. **Verified optimization matrix**: Benchmarks `stock_full_head`, `slot_head`, `fused_mps` (`wisetrim_lab.mps_gdn.fuse_model`), `prefix_cache` (`PrefixState` + last-token final block), and micro-batching (`bs=1, 4, 8, 16, 32`) — measuring `max|logit_diff|` and `agree%` against the stock `bs=1` answers on the checked prompts (the Metal and prefix paths only where the model supports them).
3. **Ranked speed plan**: Recommends the fastest parity-verified serving configuration under `--max-p95-ms` plus hardware-specific next steps (e.g., Metal kernel fusion, prefix caching, `census` pruning, INT4/INT8 quantization / MLX / vLLM / CUDA graphs). A configuration counts as parity-verified when it picks the stock answer on at least 99% of the checked prompts (up to 8) with a logit difference of at most 0.15; if none meets the latency target, the fastest verified one is recommended.

### Built-In Runtime Speedups (`wisetrim_lab/mps_gdn.py`)

- On Apple Silicon MPS, `capture.load_lm` auto-installs autograd-safe Metal GDN + fused RMSNorm (`WISETRIM_MPS_KERNEL=0` disables it).
- `mps_gdn.fuse_model(backbone)` / `mps_gdn.unfuse_model(backbone)` enables 6 fused Metal shaders (4-token SRAM-batched `gdn_recurrent_bf16_fused`, sliding-window `causal_conv1d_silu_bt`, `rms_norm_bf16`, `rms_norm_gated_bf16`, `add_rms_norm_bf16`, `swiglu_fused_bf16`) and fused projections (`in_proj_all`, `qkv_proj`, `gate_up_proj`).
- `mps_gdn.PrefixState` + `mps_gdn.run_with_prefix()` caches the shared prompt prefix once (`B=1` broadcast) and executes only the final token in the last attention block.
- `Model.slot_logits(h, k)` projects only the 26 option-letter rows instead of the full vocabulary LM head.
- `write.Tail` supports batched right-padded evaluation from the first edited block onward (`logits_all`).

---

## Weight Edits & Config Highlights

```toml
[[candidate]]
name = "cascade_bal"
edit = "wisetrim_lab.edits:apply"         # supports single-block graft, write, or multi-block cascade
args = { path = "runs/.../cascade.pt", dose = 1.08 }

[[candidate]]
name = "wise-0.5"
edit = "wisetrim_lab.edits:task_arith"    # W + t (donor - W); lines = 0.3 ramps t with depth
args = { donor = "Qwen/Qwen3.5-0.8B", revision = "<40-hex-sha>", t = 0.5 }

[retention]                               # other tasks the edit must not damage
rows = ["data/other_task.jsonl"]
n = 300
margin = 0.01
```

- **Other model families**: set `layers = "auto"` (depth-proportional) and `chat_template = "own"` (checked on Llama / SmolLM2-360M-Instruct in `configs/smollm2_airline.toml`). Option letters must be single tokens.
- **Outside & synthetic testing**: `wisetrim-lab score <config> outside.jsonl --by category` evaluates untouched model, code layer, controls, and candidates on external splits without spending a ledger look.
- **Input cleaning**: `[task] clean = true` applies Unicode NFKC, strips invisible chars, normalizes Cyrillic/Greek homoglyphs, and collapses repeated phrases.
- **Stages & ledger**: Stages resume by settings hash in `runs/<task>-<hash>/`. Sealed sets are protected by `ledger.jsonl`. Use `WISETRIM_LEDGER=/tmp/smoke.jsonl` in smoke runs/tests so you never pollute the real ledger.

---

## Deeper Documentation

- [docs/QUICKSTART.md](docs/QUICKSTART.md) — step-by-step guide from a CSV to a verified edit
- [docs/surgery/WORKFLOW.md](docs/surgery/WORKFLOW.md) — decision ladder (rungs 0–5), search loop, and rules
- [docs/surgery/TOOLS.md](docs/surgery/TOOLS.md) — detailed tool reference and speed tactics
- [docs/surgery/METHODS.md](docs/surgery/METHODS.md) — method cards, knobs, and risks
- [docs/surgery/FINDINGS.md](docs/surgery/FINDINGS.md) — measured evidence ledger
- [AGENTS.md](AGENTS.md) — operating protocol for AI coding models
- [research/neuron-grafting/README.md](research/neuron-grafting/README.md) — the paper project: scripts, result files, table sources

## Row Schema & Data

One JSON object per line: `id`, `group_id` (conversation/customer ID; splits never straddle a group), `task_id`, `utterance`, `history` (optional), `lang` (optional), `instruction`, `options`, `descriptions` (optional), `gold`. Public examples use public data only: `examples/multidogo.py` and `examples/clinc.py` convert MultiDoGO and CLINC150 into rows under `data/` (they need `uv pip install -e '.[examples]'`), which is git-ignored apart from `data/airline_wordings.jsonl`, the 275 wordings the paper adds to its fit rows.

## Development and License

```bash
uv pip install -e '.[dev]'
.venv/bin/python -m pytest -q tests
uvx ruff check --select=E9,F63,F7,F82,F401,F811 --line-length=120 .
```

MIT, see [LICENSE](LICENSE).
