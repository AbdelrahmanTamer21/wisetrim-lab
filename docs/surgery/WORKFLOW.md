# Weight surgery: the workflow

Use this to move a model toward a stated result: a new task, a fixed error class, a removed behaviour. The bench
(`wisetrim-lab`) measures. These docs decide what to try, in what order, and when to stop. Scope today: Hugging Face
causal LMs with decoder blocks at `.layers` and single-token option letters, tested on the Qwen3.5 family at 0.8B.

Reference, reached from the steps below:
- [DIAGNOSE.md](DIAGNOSE.md): the spec schema, the diagnosis probes, and the table from diagnosis to rung.
- [METHODS.md](METHODS.md): one card per method (rungs 0-5), with knobs, risks and our evidence.
- [TOOLS.md](TOOLS.md): what the bench does today, what is deferred and why, and the speed tactics.
- [RESEARCH.md](RESEARCH.md): what H1-H35 showed, the literature behind each rung, and open questions.

## The ladder

Make the least invasive change that meets the spec. Climb a rung only when the rung below has been measured and
fell short.

| rung | lever | what changes | leak risk |
|---|---|---|---|
| 0 | prompt: instruction, label descriptions, in-context examples | nothing | none to other prompts |
| 1 | readout: code layer (probe), defer head, kNN prior | nothing inside the model; gated by task id and label set | none, if the caller's task id is trusted |
| 2 | activation: steering vector, gated by task | the forward pass, only while the gate is on | none off the gate, if the task id is trusted |
| 3 | local weight edit: rank-one key-value edit, direction ablation, column scaling | a few tensors, for every input | medium |
| 4 | global weight edit: merge (WiSE, task arithmetic, TIES), pruning | many or all weights | high |
| 5 | training: LoRA or full fine-tune with a KL or Fisher penalty, then WiSE back toward the base | adapter or all weights | high unless regularised |

Rung 5 at equal data is also a **control**. When the spec allows training, every lower rung must beat it or match it
for less cost. A rung that only beats the untouched model has shown nothing.

Every error a diagnosis finds is one of two kinds:
- **Obstacle:** the model holds the right information, but something suppresses or misroutes it. Rungs 1-4 can remove
  an obstacle.
- **Gap:** the model does not hold the information at all. Only new evidence closes a gap: data, training, retrieval
  or a donor model.

Editing a gap is the most common waste of time. In H19-H20 the remaining errors were gaps, so no gradient-free edit
had anything to act on.

## Steps

1. **Spec.** Write the bench config ([DIAGNOSE.md#spec](DIAGNOSE.md#spec)): `[novel]`, `[retention]`, `[[contract]]`,
   `[keep]`, `[budget]`, `[[endpoint]]`.
   - Done when every wanted behaviour has a dev set and a sealed set.
   - Every behaviour to keep has a retention set.
   - The success rule (endpoint, the control to beat, margin) is written as `[[endpoint]]`s before any score;
     `prereg` binds it after fit, before the sealed look.
2. **Bar.** Run the untouched model and every control the spec allows on dev.
   - Done when dev numbers exist for the model and each control, and the strongest control is named. It is the bar
     from here on.
3. **Diagnose** ([DIAGNOSE.md](DIAGNOSE.md)). `wisetrim-lab diagnose <config>` runs the probes on dev captures.
   - Done when every error bucket that holds at least 5% of dev errors is labelled obstacle, gap, readout or format,
     with the measurement that labels it.
4. **Choose and pre-register.** For each labelled bucket, pick the lowest rung that fits ([METHODS.md](METHODS.md)).
   Write it into the config as `[[candidate]]`s or a `[search]`.
   - **Frontier scan** ([RESEARCH.md#frontier-scan](RESEARCH.md#frontier-scan)) first, when the cards that fit the
     bucket all have lessons already, or the newest survey date in RESEARCH.md is over three months old. What the scan
     finds enters as a card and a `[[candidate]]`, through every gate below.
   - Done when the config names the method, its search space, the keep rule and the seal endpoints. The dev pick rule
     is the bench's: the best novel_dev far (else dev) accuracy among methods that pass every leak gate.
5. **Search, cheap to dear** ([TOOLS.md#speed](TOOLS.md#speed)).
   - Work on saved captures first: seconds per try.
   - Then edited models: `wisetrim-lab search <config>` screens a grid on repeated dev splits (select on one slice,
     score on the other) and picks only a setting that wins most splits and clears zero on all of dev.
   - Done when the dev pick rule selects one candidate, or the budget runs out. If the budget runs out, return to
     step 3 with what the search showed.
6. **Leak check.** The fit stage gates every method on dev: accuracy floor, calibration, option-order flips and, for
   weight changes, retention (dev half), contracts and edit size.
   - Done when the served method passes every gate; a candidate that fails one is not served.
7. **Seal.** `wisetrim-lab prereg <config>` binds the config, the code and the dev choices; then
   `wisetrim-lab run <config> --stage test` opens the sealed sets once, through the ledger. A reviewer with fresh
   context, not the one who chose the candidate, runs the command and reads the report.
   - Done when the seal result and its verdict are in the registry entry.
8. **Lesson.** `wisetrim-lab registry add lesson --task ... --rung ... --method ... --outcome ... --text ...`: gain
   over the bar and leak, in the text.
   - Done when the line exists, failures included. The next run's step 4 starts from these lines.

## The search loop: let the model and the task decide

Nothing about a weight edit is fixed by the bench: not the block, not the number of neurons, not one block or several,
not how many rows. The defaults are where one model happened to do well. Start with `wisetrim-lab discover <config>`
(which automates the block scan, compares `write` / `graft_ce` / `graft_distill` / 2-block `cascade`, checks
option-letter-shuffle overfitting on `dev_shuf`, and prints the Accuracy-vs-Regression Pareto frontier for `strict`,
`balanced`, and `max-accuracy` tolerances), or run custom manual rounds below:

One round:
1. **Propose.** Add arms to `[explore]`: other `blocks`, other `neurons`, `lam`, `steps`, `noise`, `rows` (fewer task
   rows), `balance`, a `write` arm beside the `graft` ones, and `stacks` of arms at different blocks, each block with
   its own number of neurons (an arm with `blocks = [...]` is fitted at those blocks only). Write down in the
   scratch pre-registration what each new arm is expected to do and why, before it is scored.
2. **Fit.** `wisetrim-lab explore <config>`. A block is read once (its table is kept); arms fitted in an earlier round
   are not fitted again. Its table says how often each arm points at the right label and how much it writes at task
   families it never saw. Drop nothing on this table alone: it does not rank methods (H80, H81).
3. **Score.** Paste the printed `[search]` block into the config and run `wisetrim-lab search <config>`. Settings
   scored in an earlier round are read back; new ones are scored from the first block they change. Every setting
   gets accuracy on dev and, beside it, the regression check: answers changed, right-to-wrong, calibration error, on
   the task and on the retention rows. `changed_max` and `kl_max` are budgets a pick must stay inside.
4. **Read and decide the next round.** Look at where the best arms sit and move there: a neighbour block, half or
   double the neurons, a stack of the two best blocks. Stop when a round's best is within the spread between two fits
   of the same setting (2 to 3 points on 200 rows on this model, H113), or when `max_settings` is spent.
5. **Then steps 6 to 8 above**: the leak gates, one sealed look, a lesson.

What the loop may not do: pick on rows it will be judged on (the sealed sets stay shut until step 7), drop the control
(`dose = 0.0` for a graft, `seed` for a prune or patch), or report a gain without the regression numbers beside it.
The number of settings tried is recorded and goes into the pre-registration, because a winner among many is partly luck.

Starting points measured on the 0.8B decision model, to test rather than trust on another model (FINDINGS.md):
block 12 beat blocks 8 and 16 by hand (H106); 16 neurons did as well as 256 (H81); more rows helped, 0.81 at 1,000 to
0.88 at 10,000 (H113); the model has no idle neurons before its last block (H111); zeroing the last block's idle
neurons costs no measurable accuracy (H112c). An earlier graft is updated with `[graft] update`, not refitted.

## Rules

- **The seal is opened once.** Every later look is marked exploratory and can only inform a new hypothesis.
- **Pre-declared endpoints.** By default one: the served method against the strongest equal-data control. A config
  may list several `[[endpoint]]`s; every one must pass. Everything else is a secondary estimate.
- **Regression-check everything.** No gain is reported without its retention, flip and calibration numbers next to
  it.
- **Newest is not best.** A new method earns a slot with a prediction on this task that dev can prove wrong, and it
  has to beat the bar, not the untouched model. Older methods with lessons on this model come first.
- **Measure memory first.** One heavy model job at a time. Measure peak memory on a small sample first, and keep a
  laptop run under 6 GB.
- **Name the closed rungs.** Gated changes (rungs 1-2) leave other tasks bit-identical when the task id is right. Ungated changes (rungs 3-5)
  must earn every retention verdict. When a gated rung meets the spec, the ungated rungs above it stay closed.
