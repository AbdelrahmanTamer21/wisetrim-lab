# Agents — Operating Manual for WiseTrim Lab

Read this before running commands or editing code. For exact live CLI flags and schemas, run:

```bash
.venv/bin/wisetrim-lab                 # every command, one line each
.venv/bin/wisetrim-lab help <command>  # that command's flags
.venv/bin/wisetrim-lab help --json     # the same as data, read from the parser
```

---

## 1. Intent -> Command Decision Tree

Match the user's request directly to the right CLI flow:

| User asks to... | Run |
|---|---|
| **Improve accuracy** on any model & dataset | `init` -> `doctor` -> `run --stage prepare` -> **`discover <config> --profile balanced`** (or custom `--max-ret-loss` / `--max-far-drop` / `--max-shuf-gap`) -> paste `[[candidate]]` -> `run --stage fit` -> `prereg` -> `run --stage test` |
| **Diagnose why accuracy is low** | `run --stage fit` -> `diagnose <config>` (or `audit <config>` for knowledge gap vs skill gap) |
| **Compare custom edit arms / blocks** | `explore <config>` -> paste `[search]` -> `search <config>` |
| **Profile or speed up inference** | **`profile <config> [--target-rps N --max-p95-ms M --batches 1 4 8 16 32]`** -> follow ranked recommendations (slot head, Metal fusion, prefix cache, micro-batching, `census` pruning, quantization) |
| **Test generalization on unseen / synthetic / adversarial data** | `score <config> <outside.jsonl> --by category` (exploratory; writes no ledger entry) |
| **Serve predictions on unlabeled rows** | `predict <config> <in.jsonl> <out.jsonl>` |
| **Search newer research methods** | Frontier scan in [docs/surgery/RESEARCH.md](docs/surgery/RESEARCH.md#frontier-scan) |

---

## 2. Environment & Execution Rules

- **Always use `.venv/bin/python` and `.venv/bin/wisetrim-lab`** (all deps preinstalled: `torch`, `transformers`, `scipy`, `numpy`, `scikit-learn`, `pandas`, `jinja2`, `pytest`). Do not spawn slow `uv run --no-project` rebuilds.
- **Apple Silicon MPS memory:** Avoid forcing `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.4` on 24 GB+ Macs unless constrained (`0.7` or default avoids Metal allocator thrashing). Keep peak memory under 6 GB on laptops; measure on a small slice first.
- **Environment switches:**
  - `WISETRIM_LEDGER=/tmp/smoke.jsonl` — always set for smoke runs and tests so the real `ledger.jsonl` is untouched.
  - `WISETRIM_MPS_KERNEL=0` — disable auto-installed Metal GDN kernels if debugging numerics.
  - `WISETRIM_MPS_NORM=0` — disable fused Metal RMSNorm.
  - `WISETRIM_FULL_BATCH=1` — force full-batch `graft.fit()` instead of auto-minibatching (`Xneg > 8192`).
  - `WISETRIM_NO_MPS_LOCK=1` — bypass the cross-process MPS file lock (`~/.cache/wisetrim_mps.lock`).
- **Exploratory vs sealed runs:**
  - **NEVER** read or optimize on sealed `test.jsonl` or `novel_seal.jsonl` during discovery, tuning, or search.
  - While tuning, stop at `wisetrim-lab run <config> --stage fit`. `--stage test` (and `run` with no `--stage`) opens the sealed sets; a look without a pre-registration needs `--relook "reason"` and is recorded as exploratory. Use `prereg --force` to bypass the underpowered refusal on the record, and `--allow-sealed` on `score`/`predict` only when explicitly auditing.

---

## 3. Built-In Accuracy & Inference Capabilities

### Accuracy (`discover`, `graft`, `edits`, `search`)
- **`discover.py`**: Automatically probes depth-proportional blocks (`25%/50%/67%/75%` of `n_layers`), detects SwiGLU MLPs (falls back to `write` on non-SwiGLU models), compares `write`, `graft_ce`, `graft_distill` (convex soft-teacher probe distillation), and 3-point quantile-calibrated 2-block residual `cascade` (`b -> b+1`), evaluates an automatic option-letter-shuffled anti-overfitting split (`dev_shuf`), prints the Pareto frontier, and recommends winners for `strict`, `balanced`, and `max-accuracy` profiles (or custom `--max-ret-loss` / `--max-ret-drop` / `--max-far-drop` / `--max-shuf-gap`).
- **`edits.py`**: Reversible `graft()` / `ungraft()` / `apply()` supports both single-block and multi-block cascades (`"blocks": [...]`, keeping intermediate scratch blocks unscaled).
- **`search.py`**: Supports `pareto_frontier()`, `_reg_cost()`, automatic `novel_dev.jsonl` scoring, user regression budgets (`ret_loss_max`, `ret_drop_max`, `far_drop_max`, `ece_max`, `regression_weight`), and batched `write.Tail.logits_all()`.

### Inference (`infer.py`, `mps_gdn.py`, `capture.py`)
- **`wisetrim-lab profile <config>`** (`infer.py`): Profiles leaf-module op categories (`linear_gemm`, `mixer_recurrence_and_attn`, `norm`, `conv`, `lm_head_slot`), benchmarks `stock_full_head`, `slot_head`, `fused_mps`, `prefix_cache`, and micro-batching (`bs=1..32`) with exact logit parity checks (`max|diff|`, `agree%`), and saves `profile.json`.
- **`mps_gdn.py`**: Full autograd-safe Metal suite for Qwen3.5 / Qwen3-Next on Apple Silicon MPS:
  - 6 fused Metal shaders: 4-token SRAM-batched `gdn_recurrent_bf16_fused`, sliding-window `causal_conv1d_silu_bt`, `rms_norm_bf16`, `rms_norm_gated_bf16`, `add_rms_norm_bf16`, `swiglu_fused_bf16`.
  - `fuse_model(backbone)` / `unfuse_model(backbone)`: fuses GDN `in_proj_all`, Attn `qkv_proj`, MLP `gate_up_proj` (always call `unfuse_model` before mutating weights in place).
  - `PrefixState` + `run_with_prefix()`: zero-copy `B=1` static prefix broadcast + last-token-only final attention block.
- **Measured M5 reference bottlenecks (OneJev 0.8B bf16, `bs=16, T=115->75`):**
  - Linear GEMMs: `~57%` (dominant; beyond PyTorch MPS bf16 requires INT4/INT8 / MLX / Metal 4 NAX / TRT-LLM / vLLM or `census` pruning).
  - GDN Recurrence: `~23%` (our 4-token SRAM Metal kernel beats PyTorch chunked-WY GEMMs by 3.7–5.4× on MPS).
  - Norms/SwiGLU/Conv/Attn overhead: `~19%`; CPU tokenization `<1%`; 26-row slot head `~0.1%`.
  - Batching scales OneJev 0.8B from `~42 req/s` (`bs=1`) to `~95–100 req/s` (`bs=32`) on M5 MPS.

---

## 4. Fast Experimentation Loop (3 Tiers)

Do not run 1-hour full sweeps on untested ideas:
1. **Tier 1 — Offline (<10 s):** Test heads, probes, distillation, or graft math directly on saved `graft_table*.pt` / cached logits with zero model forward passes.
2. **Tier 2 — Fast screen (30–90 s):** 1 seed, `n=2000`, `steps=1500`, `dev[:400]` + `far[:200]` via `write.Tail.logits_all()`. Kill losers here.
3. **Tier 3 — Full confirmation:** Promote only Tier-2 winners to full dev/retain/novel/unseen splits and one sealed look.

---

## 5. Verification Gates Before Reporting

Run both before finishing any code change:

```bash
.venv/bin/python -m pytest -q tests
uvx ruff check --select=E9,F63,F7,F82,F401,F811 --line-length=120 .
```

- Public data and public checkpoints only. Never publish internal export weights.
- For detailed surgery methodology, follow [docs/surgery/WORKFLOW.md](docs/surgery/WORKFLOW.md) and [docs/surgery/TOOLS.md](docs/surgery/TOOLS.md).
