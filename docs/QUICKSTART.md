# Quick start: from a file of texts and labels to a first weight edit

About 15 minutes of your time, plus capture time (roughly 0.1 s per row for a 0.8B model on a laptop GPU). Each step
says what you should see. No model is scored on the sealed test set until the last step (`prepare` does compare its texts with the training
texts, to count near-duplicates).

## 1. Install and check the machine

```bash
uv venv && uv pip install -e . && source .venv/bin/activate
wisetrim-lab doctor
```

`doctor` prints the device, free memory and the laptop GPU cap, and lists anything that would stop a run. The package
caps the laptop GPU by itself (40% of recommended memory); set `PYTORCH_MPS_HIGH_WATERMARK_RATIO` yourself to change it.

## 2. Turn your file into rows and a config

Any csv, tsv or jsonl with a text column and a label column (2 to 26 labels):

```bash
wisetrim-lab init tickets.csv --task support-intent --group customer_id --instruction "What does the customer want?"
wisetrim-lab doctor configs/support-intent.toml
```

- `--group` names the column that ties rows together (a conversation, a customer). Rows that share it never sit on
  both sides of a split. Leave it out only when every row is independent.
- `init` writes `data/<task>.jsonl` and `configs/<task>.toml`, never over an existing file, and prints the time the
  first pass will take.
- `doctor <config>` checks the rows, warns about labels too small to score, and says what is already done.

## 3. The bar: the untouched model, cheap baselines and a code layer

```bash
wisetrim-lab run configs/support-intent.toml --stage fit
wisetrim-lab diagnose configs/support-intent.toml
```

Read the dev figures in `runs/<task>-<hash>/fit.json` (`report.md` is written later, by the sealed-test stage). The number to beat is the best **control** (TF-IDF with logistic regression, or e5, on the same
rows), not the untouched model. `diagnose` says where the errors are and which kind of change fits each bucket.

## 4. A weight edit, found and screened (auto-discovery)

Give the edit something to protect first. In the config:

```toml
[retention]            # rows from other tasks; the edit must leave the model's answers there alone
rows = ["data/other_task.jsonl"]
n = 300
margin = 0.01
```

Then let `discover` find the best block, method (`write`, `graft_ce`, `graft_distill`, or 2-block `cascade`), and regression trade-off automatically:

```bash
wisetrim-lab run configs/support-intent.toml --stage prepare       # writes frozen dev/test/retain splits
wisetrim-lab discover configs/support-intent.toml --profile balanced
# Or set custom limits: --max-ret-loss 0.01 --max-far-drop 0.03 --max-shuf-gap 0.04
```

`discover` scans depth-proportional blocks on any model architecture, checks an automatic option-letter-shuffled anti-overfitting split (`dev_shuf`), prints the Accuracy-vs-Regression Pareto frontier, and prints ready-to-paste `[[candidate]]` TOML for `strict`, `balanced`, and `max-accuracy` profiles. Paste your chosen `[[candidate]]` into `configs/support-intent.toml`, then verify dev leak gates:

```bash
wisetrim-lab run configs/support-intent.toml --stage fit
```

Need to **profile and speed up inference** too? Run:

```bash
wisetrim-lab profile configs/support-intent.toml --target-rps 100 --max-p95-ms 80
```

`profile` measures the exact op-category time breakdown (GEMMs, GDN/Attn, Norms, LM Head), benchmarks slot-head, Metal fusion, prefix caching, and micro-batching with exact logit parity, and prints a ranked speed plan.

For manual per-method control (`locate`, `write`, `graft`, `explore`, `search`, `census`), run `wisetrim-lab help <command>` or see the manual sections below:

```bash
wisetrim-lab locate configs/support-intent.toml                # prints a [search] block; paste it into the config
wisetrim-lab search configs/support-intent.toml                # prints the [[candidate]] it picked, or says none won
wisetrim-lab run configs/support-intent.toml --stage fit       # the candidate against the bar, with every leak gate
```

- `locate` scores every MLP neuron by how much it works against the right answers on your train rows, minus how much
  the retention rows lean on it. It needs gradients: about 5 GB of memory for a 0.8B model in bfloat16.
- `search` only picks a setting that wins on most dev splits. "No pick" is a result: the edit found nothing.
- A patch that does not beat `patch-random` found nothing either.
- Other edits enter the same way: a merge (`edits:task_arith`), a removed direction (`edits:ablate_direction`), a
  solved change from a file (`edits:add_columns`), or any function of your own (README, "Weight edits").

If the model lacks the skill altogether (it scores near chance and no neuron is in the way), write it in instead:

```toml
[write]
protect = ["data/unrelated.jsonl"]   # rows of tasks that share nothing with yours; without them other tasks' answers move
```

```bash
wisetrim-lab write configs/support-intent.toml                 # prints the ceiling and a [search] block over dose
wisetrim-lab search configs/support-intent.toml
```

- `write` changes one MLP matrix (0.5% of a 0.8B model) and trains nothing. It needs one fixed label set.
- A ceiling under 0.8 means the block is wrong for this task: try another `[write] block`.
- Judge it on rows with the options reordered, and on tasks that are in neither `protect` nor `[retention]`.

If other tasks' answers move too much, graft the skill instead (same `[write]` settings, 64 neurons in place of a matrix):

```toml
[graft]
questions = ["Which intent fits the customer's last message?", "Label the last message."]   # every wording you will serve
descriptions = [{ refund = "the customer wants their money back" }]                          # every set of option descriptions
```

```bash
wisetrim-lab graft configs/support-intent.toml                 # prints a [search] block for edits:graft
wisetrim-lab search configs/support-intent.toml
```

- A graft fitted on one prompt format works on that format only. Give it the formats you will serve, and score one
  format you kept out of the fit before trusting it.
- On our general model it gained more than the write (0.85 against 0.63 as served) and changed 4 answers in 2,500
  on other tasks.

Not sure which of the two, which block or which setting? Let the harness compare them from one capture:

```toml
[explore]
blocks = [8, 12, 16]       # optional; default is the [write] block
```

```bash
wisetrim-lab explore configs/support-intent.toml               # a table of variants and one [search] block over all of them
wisetrim-lab search configs/support-intent.toml
```

- The table ranks settings of one method. Between `write` and `graft` only the search decides.
- What came second on our model can come first on yours; `docs/surgery/METHODS.md` lists when each variant is worth trying.

### Writing facts instead of a skill

A fact ("product Zorvex belongs to the billing desk") is written where the name is read, not at the answer. Give each
train row a `"subject"` field holding the name as it appears in the row's text, use an early block, and put many
look-alike names the model must not react to in a `protect` file:

```toml
[write]
block = 4                                  # early: about a sixth of the way up
protect = ["data/other_names.jsonl", "data/unrelated.jsonl"]

[graft]
questions = ["Which desk owns this product?", "Who handles it?"]
text = "data/prose.txt"                    # ordinary paragraphs, one per line: the graft must stay silent on them
noise = 0.1                                # so the detector follows the name into sentences you did not list
```

- Ours (H82): 48 made-up facts, 0.21 -> 0.995 in four wordings no fit saw. With no look-alike names in `protect`,
  18% of the answers about names it never met changed; with 400, 3%.
- Give each name in as many different sentences as you can (35 did far better than 11) before adding neurons.
- Without `text`, a graft fitted on chat prompts alone drifted 20 times more on plain prose.
- That is recall through a multiple-choice question. Recall in a free-text answer works in a research script and is
  not a harness command yet (H84: ten made-up facts on the public 0.8B base, 8 of 10 in wordings no fit saw).

## 5. The one look at the sealed set

```bash
wisetrim-lab prereg configs/support-intent.toml --note "what I expect and why"
wisetrim-lab run configs/support-intent.toml
```

`prereg` refuses a comparison too weak to end in PASS or FAIL. The sealed look happens once; later looks are marked
exploratory. Then record what you learned, failures included: `wisetrim-lab registry add lesson --task ... --rung ... --method ... --outcome ... --text ...`.

## What usually goes wrong

| symptom | cause | do |
|---|---|---|
| The layer scores far above the control | near-copies on both sides of the split | pass `--group`; check the far-wording band in the report |
| A patch gains on dev and loses at the seal | picked on one lucky split | trust `search`'s pick rule, not the best row of its table |
| Memory climbs from batch to batch in your own script | a sum of tensors still attached to the gradient graph | `.detach()` before accumulating; `locate` does |
| A job crawls on a laptop GPU | the low GPU mark sits just above what the job uses | leave the package defaults, or keep low at 0.75 x high |
| An edit helps the task and changes other tasks | no `[retention]` rows | `doctor` reports it; add them before the edit |

Where to go next: [surgery/WORKFLOW.md](surgery/WORKFLOW.md) for choosing the change, [surgery/METHODS.md](surgery/METHODS.md)
for each method's knobs and our evidence.
