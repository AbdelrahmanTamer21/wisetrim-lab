# Tools: what the bench does, what is deferred, how to go fast

Read this at workflow step 5, or when building the bench. `wisetrim-lab help` (and `wisetrim-lab help --json`) is the live source of truth for every command and flag.

## Built

| command | does | reads / writes |
|---|---|---|
| `help [command] [--json]` | Every command, or one command's flags, read from the parser; `--json` gives either as data. | none |
| `discover <config>` | One-command model-agnostic discovery: scans depth-proportional blocks (`25%/50%/67%/75%`), compares `write`, `graft_ce`, `graft_distill`, and 3-point quantile-calibrated 2-block `cascade` (`b -> b+1`), checks option-shuffle overfitting (`dev_shuf`), prints the Pareto frontier, and outputs ready-to-paste `[[candidate]]` TOML for `strict`/`balanced`/`max-accuracy` or custom `--max-ret-loss` / `--max-far-drop` / `--max-shuf-gap`. | train, dev, retain, novel_dev / `discover.json` |
| `profile <config>` | One-command inference profiler & optimizer: measures leaf-module op breakdown (GEMMs, GDN/Attn, Norms, Conv, LM Head), benchmarks slot-head + Metal kernel fusion + shared prefix caching + micro-batching (`bs=1..32`) with exact logit parity, and prints ranked speed recommendations for `--target-rps` / `--max-p95-ms`. | model, sample dev rows / `profile.json` |
| `run <config>` | prepare -> sets -> capture -> fit -> test. Stages resume by settings hash. | config, data / `runs/<task>-<hash>/` |
| `prereg <config>` | Binds the config, the code and the fit (hashes) before the sealed look; `test` refuses a confirmatory look without a matching one. | fit.json, layer.pt / ledger |
| `diagnose <config>` | Error buckets per class on dev and novel_dev (readout, readout conflict, probe miss, gap, format), the layer curve and headroom, each with the rung to start at. Never reads a sealed set. | dev captures / `diagnosis.json` |
| `search <config>` | Screens a `[search]` grid of one edit function: every setting on all dev rows, with token-KL proxies (top 64 tokens plus a tail bucket) on retention dev prompts (the `kl_max` budget) and on the task's own prompts (`kl_task`, recorded for R10), and with the share of 200 dev rows whose likeliest next token over the whole vocabulary is still an option letter (`answered`: an edit can keep the option-restricted accuracy and still push a generating model off the letters). Then repeats select-on-A, score-on-B over `splits` conversation splits: the procedure's mean slice-B gain over the untouched model, its spread, and how often each setting won. The pick is the most frequent winner, only if the mean gain is above zero, it won at least half the splits (`min_win_share`), and its paired grouped-bootstrap gain on all of dev clears zero at 95% (splits remove selection bias inside dev, not luck on dev itself; the sealed look confirms, H43). All of dev is selection data. The number of settings tried goes into the ledger and the next pre-registration. | dev, retention dev / `search.json`, ledger |
| `init <file> --task NAME` | Rows and a config from a csv, tsv or jsonl of texts and labels; refuses to overwrite. | your file / `data/`, `configs/` |
| `doctor [config]` | Device, memory, GPU cap, rows, small labels, missing retention for an edit, what is already done. Exit code 1 on a problem. | config, data |
| `locate <config>` | Activation x gradient per MLP neuron: harm to the wanted answers on train rows (or `[locate] rows`), and how much retention dev answers lean on it. One row per pass in the config's dtype: 3.1 GB of GPU at 0.8B in bfloat16 (same picks as float32 at half the memory). Feeds `edits:patch` (k, factor, guard; `seed` = the random control). | train, retention dev / `locate.pt` |
| `write <config>` | A skill the model lacks, written into one MLP matrix with no fine-tuning: label vectors by gradient descent on 30 rows per label, answer keys from `[write] n` train rows, one ridge solve with other tasks' answer keys sent to zero (`[write] protect` files and the retention files outside their measured conversations). Prints the vectors' ceiling and the `[search]` block for `edits:add_columns` over dose. About 5 GB of GPU at 0.8B. | train, retention, protect files / `write.pt` |
| `graft <config>` | The same skill as N gated neurons (`[graft] neurons`, default 64) pasted over the least-used neurons of the `[write] block` MLP: label vectors as in `write`, then a small network fitted on stored activations to write the label vector at the task's answer position and nothing elsewhere. Fit rows are spread over `[graft] questions` x `descriptions`; give every prompt format you will serve. Every prompt's MLP input and the label vectors are kept in `graft_table.pt`, so a second run with other `[graft]` settings makes no forward pass. `[graft] update = "graft.pt"` refits an earlier graft's own neurons once more rows are in (saved as `graft_v2.pt`, which pastes over the untouched model or over the earlier graft); `edits.ungraft` takes a graft out bit for bit. Prints where the time went and the `[search]` block for `edits:graft`, with the control (dose 0: the same neurons, writing nothing). | train, retention, protect files / `graft.pt`, `graft_table.pt` |
| `explore <config>` | `write` and `graft` variants side by side from one capture per block (`[explore] blocks`, `arms`; default arms: write on all columns and on 512, graft with 16 and 64 neurons, protection shared by task and by cluster). A quarter of the protected task families is left out of each arm's first fit and measured; each arm is then refitted with all of them and saved. Prints one `[search]` block for `edits:apply` over the saved files. | train, retention, protect files / `explore/*.pt`, `explore.json` |
| `census <config>` | How much each MLP neuron of every block adds to the residual stream (`energy`, forward passes) and how much the model's own answers move with it (`keep`, gradient). Prints, per block, the output its idlest neurons carry, and the `[search]` block for `edits:prune` (`share`: the same share of every block; `under`: every neuron below a fraction of its block's mean) with a random control. | train, retention dev, protect files / `census.pt` |
| `audit <config>` | Where the model's knowledge is weak and which edit an area needs: every `[audit] rows` row (a labelled row that also carries `note`, the fact as one sentence; optional `area`, `wording`) is asked closed book and with the note in the prompt. Per area: both accuracies, the gap with a bootstrap over subjects, the weakest wording, and a reading (known, known in some wordings, knowledge gap, skill missing, mixed). 2,496 prompts in 177 s. The note in the prompt is a measurement, not the fix. | audit.json |
| `lookup <config>` | Many facts of one kind as a lookup, with no gradient step: per subject (`subject` on every train row, two or more sentences each) one key and two units that write the fact's label vector above a similarity threshold (`[lookup] reach`, `width`, `block`). The units are added as new neurons (`edits:widen`, undone by `edits:narrow`), so no existing weight changes; the block's MLP is then wider than the config says. 2,222 facts build in 5 s. Use `graft` for a few dozen facts. One fact per subject per task. | lookup.pt |
| `scout <config>` | A rough map of where an edit can work, before any fit: one forward and backward pass per row (`[scout] held`, default 150 rows to try on), then for every block a one-step label vector (the mean gradient per label, scaled to the `[write] cap`) tried by hand, and a 5-fold linear probe of the label on the block's MLP input. About 12 minutes and 4.6 GB for 24 blocks. Read it for where a push stops working and where the label becomes readable. It does not rank blocks the way fitted vectors do (block 12: 0.587 one-step, 0.957 fitted; H116), so `explore` and `search` still decide. | scout.json |
| `score <config> <rows> [--by field]` | Labelled outside rows: model, layer, controls and every serving candidate per group, grouped bootstrap of layer minus control. Exploratory; refuses sealed conversations. | rows, layer.pt / `score/` |
| `registry add lesson` / `registry list` | Lessons, pre-registrations, sealed looks, results and searches, in one append-only ledger. | ledger |

What `run` covers:
- **Data:** split by conversation; option-order and history variants; `[novel]` never-seen wordings (dev / seal);
  `[extra]` wordings; `[retention]` rows from other tasks' train splits (dev / seal halves); wording-novelty bands.
- **Capture:** any Hugging Face causal LM with blocks at `.layers`. `layers = "auto"`, `chat_template = "own"`,
  `batch_size` (left-padded, checked against one-row scoring first, else one row at a time). One model in memory.
- **Candidates:** `checkpoint` (pinned revision), `edit` (a function; `wisetrim_lab.edits` has `task_arith`
  with an optional LiNeS depth ramp `lines`, `ablate_direction`, `scale_columns`, `add_columns`), or `hook` (a gated forward hook; `examples/hooks/steer.py`). `role =
  "control"` makes a candidate (for example an equal-data LoRA checkpoint) a bar instead of a method. Candidates are
  captured on the dev side only; their sealed sets are captured at test, only for what the endpoints need. The base
  model's sealed sets (test, its variants, novel_seal, retention seals) are also captured at test, before the look
  is recorded: about half of all capture rows, so `capture` and `fit` run about twice as fast (H42).
- **Capture speed:** cost per row grows with prompt tokens; batching on MPS buys 1.3x at most and changes answers, so
  `batch_ok` usually refuses it. Keep descriptions informative: one equal to its label is dropped from the prompt.
- **Rung 1:** code layer (group-CV probe, alpha/T on dev) and defer head (out-of-fold on dev + novel_dev).
- **Controls:** TF-IDF and e5 + LR on equal data; a shuffled-label sham asserted below the probe.
- **Input cleaning:** `[task] clean = true` (NFKC, invisible characters, look-alike letters, repeats) for this task's rows, in the run and in `predict`.
- **Combiners:** `[fit] fuse` takes a number (layer + control) or `[probe, control, model]` weights with a dev temperature; `far_tie` lets dev accuracy decide between methods a row apart on far rows.
- **Leak gates on dev, before the served pick:** accuracy floor, calibration (ECE), option-order flips; for weight
  changes also retention non-inferiority and ECE rise on the dev half, `[[contract]]`s, and edit size.
- **Test:** `[[endpoint]]`s (all must pass), retention on the seal half with KL and right-to-wrong / wrong-to-right shares, contracts, isolation of the gated
  layer, calibration, per class, seen/unseen, flips and history edits. Acceptance needs the endpoints and, for a
  served weight change, every sealed safety check; missing evidence fails it.
- **Discipline:** one ledger per working tree. A sealed set is identified by its conversations (task id and group
  id), so a re-split or a subset still counts as a look; `registry backfill` adds conversations to looks recorded
  before that. Every sealed set a test reads (test, novel_seal, retention and contract seal halves) is checked first
  and recorded together. Retention and contract rows are keep sets, keyed by the task reading them; their source
  conversations are kept too, and the retention dev half read by fit is recorded as exposure, so the source task's
  later sealed sets see it. A confirmatory look needs a pre-registration that binds the config, the code, the fit and
  its inputs, and no earlier look. Fit refuses missing captures and captures made by other capture code.

## Deferred, and why

| tool | why not now |
|---|---|
| `registry suggest`, H1-H35 import | Ranking rungs from 35 lines of one model family would encode our airline result as a prior. Read RESEARCH.md instead. |
| `ties`, `dare`, `rank_one`, `skip_layers`, ReFT | No diagnosis has pointed at them yet. TIES also needs every donor in memory at once. `task_arith` covers merges, `ablate_direction` and `scale_columns` cover local edits. |
| `judged` contract | Needs a pinned judge model and a human sample; add it with the first task that has free-form output. |
| `lora` trainer | Training is rung 5 and remote. A LoRA checkpoint enters today as a `role = "control"` candidate. |
| curvature, obstacle, labels probes | Research code exists (H15, H19); port each when a diagnosis needs it. `locate` is built. |
| Streaming edit size from safetensors | The CPU copy fits below about 3B parameters on this laptop (`capture.Model`, marked as a shortcut). |

## Speed

- **Capture once.** Rung 1 methods, the defer head and `diagnose` run on saved states in seconds. Try them all before
  any rung 3-5 run.
- **MPS Metal kernels, fusion, prefix caching & micro-batching (2026-11-27, 0.8B on M5 MPS).** `wisetrim_lab.mps_gdn` auto-installs autograd-safe Metal GDN + fused RMSNorm (`WISETRIM_MPS_KERNEL=0` disables it) and provides `fuse_model()` (6 fused Metal shaders including 4-token SRAM-batched GDN + fused `in_proj_all`/`qkv_proj`/`gate_up_proj`) and `PrefixState` + `run_with_prefix()` (zero-copy `B=1` broadcast + last-token final block). Right-padded micro-batching (`bs=16..32`) with `run_with_prefix` keeps exact parity and scales OneJev 0.8B from ~42 req/s (`bs=1`) to ~95–100 req/s (`bs=32`) on M5! Run `wisetrim-lab profile <config>` to measure your exact hardware's op breakdown and verified batching curve. For `search` and `discover`, `write.Tail.logits_all()` runs batched evaluation from the first edited block onward, and `graft.fit(batch=4096)` auto-minibatches large `Xneg`.
- **Screen before scoring.** `search` repeats its selection over many dev splits, so a winner that only won once by
  chance shows as a moving winner and a gain near zero. Its pick has still seen dev; the seal is what tests it. KL caps
  damage; it does not rank benefit (H38: it tracks right-to-wrong flips, not net accuracy), so it is a budget and a
  tie-break only.
- **Power before the seal.** `prereg` estimates each endpoint's chance of a PASS from its dev analogue, scaled to the
  sealed set's conversations, and refuses below `power_min` (default 0.5; `power_min = 0` accepts on the record). Unknown
  power (no dev analogue) also refuses, and endpoints changed after fit need a new fit. It
  is optimistic: the served method was picked on dev, and normal-approximation intervals run narrow below a few hundred
  conversations (Bowyer et al. 2025). It saves a seal from a look that can only end INCONCLUSIVE.
- **A gate here is an oracle.** Hooks gate on the row's task id. A deployed router false-fires, so retention for a
  hook is also scored with the gate forced open, and the report gives the router false-fire rate the edit can afford.
  `fit` prices that with a cheap router (TF-IDF on utterance and history against the retention dev rows, false fires
  out of fold, near misses = the fifth most similar to this task); a hook whose open gate does damage must have the
  router's upper false-fire bound under its limit. The router is a proxy: deploy the real one and measure it the same way.
- **Memory in your own gradient code.** Accumulate detached values only: a sum of tensors still attached to the
  graph keeps every row's activations alive (H72 ran out of memory in three batches that way; with `.detach()` the
  live GPU memory returns to the weights after every row). Capture hooks hold graph slices too; clear them per row.
- **Where a pass and a fit spend their time (2026-11-26, 0.8B on MPS).** A prompt of about 125 tokens takes 0.09 to 0.1 s and the time is linear in tokens (61 ms at 100, 510 ms at 800); the 18 linear-attention mixers are about 70% of it and tokenising is 0.6 ms. Rewriting the mixer's convolution or its solve gave 0.94x, and the solve rewrite changed answers. What does pay: keep label vectors and MLP inputs on disk and refit offline (`explore` does); score from the edited block on (`write.Tail`); tune on offline numbers and score only the pick; `graft.fit(batch=4096)` draws the stay-silent rows per step (a 64-neuron fit on 3,000 rows: 147 s -> 45 s, right label 0.883 -> 0.870, one seed); a first look on 120 rows a set.
- **One heavy job, many light ones.** Model jobs run serially under the 6 GB cap. Diagnosis, fitting and registry
  queries run beside them.
- **Remote tier for rung 5 and large models.** One Colab job at a time, with a live finisher. Never kill it mid-run.
- **Separate roles.** One agent proposes and searches. A fresh reviewer runs the seal. Lessons in the registry carry
  between runs.
