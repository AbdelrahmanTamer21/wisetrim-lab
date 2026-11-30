# Neuron-grafting paper project

Everything behind the paper "Grafting Reversible Classification Skills into
Dormant Neurons of Compact Language Models".

| Folder | What it holds |
|---|---|
| `paper/` | Current LaTeX source, tables, figures, `references.bib`, `references_check.md`. Build: `tectonic --keep-logs paper.tex` (14 pages; `paper.pdf` is build output and git-ignored). |
| `experiments/cf_iter/` | The development experiments the paper scripts still read (`h113`, `h119`, `h122`, `h125`): script, JSON results, logs, caches. `prereg.md` is the evaluation protocol for all of them, including the removed ones (H122: test half A scored with the grafts). The scripts expect one flat folder; `python flat.py` rebuilds that view as symlinks in `_flat/`. |
| `experiments/paper_fixes/` | `run_*.py` scripts and `paper_fixes_*.json` results that the paper's tables come from. `paper_fixes_r5.json` is the newest; later files supersede earlier ones for the same experiment. |

Not in this repository: earlier paper drafts, review notes, slide decks, and the experiment folders no paper script
reads (`h081`, `h105` to `h112`, `h114` to `h118`, `h120`, `h121`, `h123`, `h124`, `h126` to `h129`, `speed`, `audit`).
`prereg.md` still records what those experiments predicted and found. `h120/h120_confirm.py` is kept because it
writes `h122_rows.json` and `h122_logits.pt`, which `run_paper_fixes_onejev.py` opens.

## Running the scripts

`experiments/paper_fixes/run_*.py` resolve the lab, `cf_iter` and their own
folder relative to the file. The Decision-0.8B checkpoint (`ONEJEV` / `MODEL_PATH` in the scripts) is read from the
`DECISION_08B` environment variable, by default a sibling checkout at `../wisetrim-decision-0.8b/model`. Its weights
are private and not part of this repository, so the Decision-0.8B scripts cannot be rerun without them; their result
files are here. `cf_iter` scripts read and
write next to themselves but open `runs/...` and `data/...` relative to the working directory, so build the flat view
(`python flat.py`) and run them from the lab root as `python research/neuron-grafting/experiments/cf_iter/_flat/<script>.py`.
`runs/` and `data/` are git-ignored, apart from `data/airline_wordings.jsonl` (the 275 +W wordings). The airline run
folder the scripts open, `runs/multidogo-airline-ea0936679dd5`, is the one `configs/multidogo_airline_onejev.toml`
resolves to: build `data/airline.jsonl`, `data/fastfood.jsonl`, `data/finance.jsonl` with `examples/multidogo.py` and
`data/clinc_airline.jsonl` with `examples/clinc.py` from the public datasets, then
`wisetrim-lab run configs/multidogo_airline_onejev.toml --stage prepare`. A rebuilt folder was not compared row by
row with the one the results were scored on. The `cf_iter` scripts that import `evalkit.py` also open
`runs/graft_export.toml`, a harness config for the private checkpoint that is not tracked.

What runs from a clone with no model, no `runs/` and no `data/`:
`python research/neuron-grafting/experiments/paper_fixes/half_b_tables.py` recomputes, from the stored per-row hits
(`half_b_confirm.json`) and the conversation and wording-match flag of each row (`half_b_rows.json`): the Test A,
Test B and OOD figures of the graft, refit Ret.-LoRA and bag-of-words rows of Table 1, every bracketed interval, and the
wording arm's differences without the rows that share a wording's text. It does not cover the side-head, merged LoRA
and two-block LoRA rows (aggregates only, in `paper_fixes_onejev*.json`). Tables 2 to 4 and 7 to 9 can be read from the
result files but not recomputed: their per-row hits were not kept, and the public-checkpoint scripts read caches under
`runs/` that are not tracked (table below).

## Which table comes from which file

| Paper table | Source |
|---|---|
| Table 1 / 6 (main results) | `paper_fixes_onejev*.json`, `paper_fixes_r2.json` (controls), `paper_fixes_r2_qwen25_b13.json` (`onejev_b13_3seed`: block-13 MSE and Distill); the Test B column, the +W rows, the refit Ret.-LoRA row and every bracketed interval: `half_b_confirm.json`, printed by `python half_b_tables.py` (no model, run folder or data needed) |
| Table 2 (ablations) | `paper_fixes_r5.json` (`part2_3seed_table2_ablations`, `part1_unconfounded_random_E`), `paper_fixes_onejev.json` |
| Table 3 / 7 (public checkpoints, Finance) | `paper_fixes_public_and_finance.json`, `paper_fixes_r2*.json`, `paper_fixes_r3.json`, `paper_fixes_r4.json`, `paper_fixes_r5.json` (`part5_qwen35_folded_intercept_cascade`, `part4_llama32_lora_ppl_diag`) |
| Table 4 (three skills) | `paper_fixes_r3.json` (`part2_3skill_compose_3seed`) |
| Table 8 (Cascade ablations), Table 9 (Cascade diagnostics) | `paper_fixes_r5.json`; the cross-validated noise figures: `dev_teacher_and_band.json` |

The tables in `paper/` were typed by hand from these files, not generated.

## Caches (`*.pt`, not in the repository)

The scripts read these; none is tracked, so a rerun starts by rebuilding them where a writer exists.

| File | Size | Purpose | Written by |
|---|---|---|---|
| `cf_iter/h113/h113_table.pt`, `cf_iter/h125/h125_table.pt` | 269 MB each | Cached block activations for the 10k airline rows; 13 tracked scripts read the first and a paper script reads the second. About 16 min to rebuild the first; the second needs the 2 h H125 run. | `h113_update.py`; no H125 script is tracked |
| `cf_iter/*_grafts.pt` (h113, h119, h125) | 0.8-16 MB each | Fitted graft weights per experiment | the script of the same number (no H125 script is tracked) |
| `cf_iter/*_logits.pt` (h119, h122, h125) | 3-8 MB each | Saved per-row logits for the scored splits | `h119_clean.py`; `h120/h120_confirm.py` with `TAG=h122`; the H125 files have no tracked writer |
| `paper_fixes/onejev_D13.pt` | under 0.1 MB | Class steering vectors (block 13); seven paper scripts read it | no tracked script writes it |
| `paper_fixes/onejev_b13_equal10k.pt` | 252 MB | Block-13 activations for the 10k rows | `run_r2_all_fixes.py` |
| `paper_fixes/qwen35_10k_bundle.pt` | 255 MB | Public Qwen3.5-0.8B 10k activations behind the folded-intercept Cascade result. No script names it and none writes `part5_qwen35_folded_intercept_cascade`, so that result has no tracked generator. | (unknown) |
| `paper_fixes/finance_D_X_cache.pt` | 72 MB | Finance steering vectors and activations | `run_paper_fixes_public_and_finance.py` |
| `paper_fixes/onejev_cascade_{best,final}.pt` | 1.9 MB each | Fitted Residual Cascade weights | no tracked script names them |
| `paper_fixes/half_b_grafts.pt`, `half_b_lora*.pt` | under 50 MB | The weights scored on half B; their hashes are in `half_b_confirm.json` | `run_half_b_confirm.py` |
| `paper_fixes/onejev_full_tails_b12.pt` | 3.5 GB | Activation cache | the run scripts rebuild it when missing |
| `paper_fixes/onejev_eval_cache.pt` | 900 MB | Evaluation cache that `run_distill_3seed.py`, `run_lora_and_distill_3seed.py`, `run_paper_fixes_onejev.py` and `run_r2_all_fixes.py` open | no tracked script writes it, so those four cannot be rerun from this repository |

## Open items on the paper

- Half B of the test conversations (2,098 rows, 257 conversations) was scored once on 2026-11-30 and must not be
  scored again: `paper_fixes/run_half_b_confirm.py` (phases `fit`, `lora`, `lora w4x`, `extra`, `look`),
  predictions and result under H130 in `experiments/cf_iter/prereg.md`. All seven predictions held. The look is
  recorded as exploratory, not sealed: the ledger (`ledger_snapshot_2026-11-30.jsonl` in `experiments/cf_iter/`, a
  byte-for-byte copy that includes the look as entry `cfe1f9b4bdab`; the 2026-11-29 file is its first 30 lines) has
  the full 4,278-row test file scored by earlier methods on 2026-11-07 and 2026-11-09, and
  `paper_fixes/unseen_audit.json` holds graft and Cascade accuracy on 500 rows of `test.jsonl` whose selection no
  script records. The paper says so in Appendix A. The fitted weights (`half_b_grafts.pt`, `half_b_lora*.pt`) are
  git-ignored; their hashes are in `half_b_confirm.json`.
- No far-wording set is unopened. The 708 and 192 CLINC messages were scored in every development round, so the
  +W gain (2.2 and 2.8 points; 1.6 and 2.1 on the 672 messages whose text is not a wording) is a dev-split figure.
  A new far-wording set, opened once, is what would confirm it.
- The 275 wordings (`data/airline_wordings.jsonl`, tracked) were written by the author together with a language
  model, as the paper says. Which wordings came from which, and which examples informed them, was not recorded.
- The Cascade refits for the half-B look are not bit-exact with the paper's rows (dev within 0.5 points,
  Cascade-Bal far wording 78.9 against 80.5); the cause was not found. The paper's Cascade rows are the original
  runs and its Test B cells are marked as refits.
- The Cascade diagnostics table measures ambient noise along the scratch directions on the rows those directions were
  fitted to (`run_r5_final_accept.py`, `z_emp`), so the SNR column is optimistic. Five-fold over rows, with the
  directions refitted on the other four fifths, the noise is 0.221 against 0.037 fitted on the public Qwen3.5-0.8B
  bundle (2,500 rows) and 0.336 against 0.040 on Decision-0.8B block 12 (SNR 3.8 against 32). `graft.cascade` logs and
  stores both (`z_noise_fitted_rows`, `z_noise_cross_validated`). The silence band still uses the fitted figure: set
  from the cross-validated one, Cascade-Safe on Decision-0.8B fell from 86.5% to 74.5% on dev and rose from 87.2% to
  90.1% on far wording (untouched 89.8%), means of 3 seeds, dev splits only, 2026-11-29
  (`paper_fixes/run_dev_teacher_and_band.py`, `dev_teacher_and_band.json`).
- The distillation probe is scored on the rows it is fitted to: 96.9% there against 90.2% out of fold by conversation
  on the 10k airline rows, so 88.5% of targets put over 0.99 on one class and 313 rows take the probe's label
  (`paper_fixes/probe_fit_vs_out_of_fold.py`, output in the `.txt` beside it). The paper says so. Two public figures, from two caches: 94.6% against 84.8% with 539 rows relabelled on
  `qwen35_10k_bundle.pt` (no conversation ids, folds by label); 94.7% against 84.8% with 530 on `h125_table.pt`, the
  cache the public Distill script reads (the outside audit's run, not repeated here). An out-of-fold probe is not
  better. Decision-0.8B block 12, dev / far wording, means of 3 seeds, dev splits only, 2026-11-29: the paper's probe
  89.0 / 86.1; out-of-fold probe 88.4 / 87.3; out-of-fold targets with the dataset's labels 88.6 / 87.2; no probe
  88.2 / 87.3. The probe buys about a point on dev and costs about a point on far wording. Same script and file.
- The `graft` command is not the paper recipe by default: it stops early on held train rows and fits on 3,000 rows.
  The paper scripts call `graft.fit` with no held rows on 10,000. `[write] n = 10000` and `[graft] early_stop = false`
  are the closest settings (the row count, and no checkpoint picked on held rows); they do not recreate the scripts'
  rows, label vectors, stay-silent set or neuron slots.
- `paper_fixes_onejev_part2.json` (written by `run_lora_and_distill_3seed.py`) is neither tracked nor on disk.
- Decision-0.8B is not public, so the main table cannot be reproduced outside.
- FastFood cells in Finance-containing states include 45 rows that were among
  Finance's stay-silent negatives (`run_r3_accept_push.py`, the
  `fast_tr_neg` line); disclosed in the paper, not re-run.
- Related-work positioning against the two closest prior grafting papers is one
  sentence.
