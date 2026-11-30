# Methods: one card per lever

Research scripts and logs cited here that are no longer under `research/neuron-grafting/experiments/cf_iter/` were removed on 2026-11-29 and are not part of this repository; the author keeps the earlier history.

Read this at workflow step 4, after the diagnosis has labelled the errors. Cards are grouped by rung. Each card gives:
- **Use:** the diagnosis it fits.
- **Knobs:** what to search.
- **Risk:** what it can break.
- **Ours:** our measured evidence, if any.
- **Source:** the paper.

In the bench, a rung 1 method is built in. Every rung 2-5 method enters as a `[[candidate]]`: a `hook`, an `edit`
function or a `checkpoint`.

### Adding a method that has no card

- **Edit (rungs 3-4):** `def apply(model, **args)` changes `model.backbone` / `model.head` weights in place and returns
  nothing; the bench diffs the weights itself (`edit.json`, the edit-size gate). Files named in `args` are hashed into
  the candidate. Start from `wisetrim_lab/edits.py` (`load_donor` checks a donor's architecture and vocabulary).
- **Hook (rung 2):** `def apply(model, **args)` registers a forward hook that changes only rows whose
  `task_id == model.hook_task` and returns None for the rest (`examples/hooks/steer.py`). The fit stage also scores
  it with the gate forced open, so a gated method shows what a misrouted call would cost.
- **Checkpoint (rung 5, or any trained method):** train outside the bench, merge adapters, and point `path` and a
  pinned `revision` (or a local directory) at the weights. Train an equal-data control the same way.
- **Readout, data or a new gate:** these change the bench, not a candidate. Add the code with a test, and say which
  earlier results it makes stale (any change to capture code invalidates every capture).
- Then add a card here (Use, Knobs, Risk, Source) and screen it with `wisetrim-lab search` before any sealed look.

## Rung 0: prompt

**Label descriptions and instruction.**
- Use: format errors, or label names the model misreads (`contentonly`, `outofdomain`).
- Knobs: description text per label; instruction wording; up to k in-context examples.
- Risk: none to other tasks; longer prompts cost latency.
- Ours: the qev-labels-v2 prompt is fixed by the scoring contract; descriptions are untested as a lever.

## Rung 1: readout (gated; other tasks bit-identical)

**Code layer.** A logistic probe on frozen residual states, mixed with the model's option scores.
- Use: knows vs says. The probe is right where the model is wrong.
- Knobs: layers, C (group-CV), alpha, T (dev).
- Risk: it learns the company's conventions and overrides the model's general reading on new wording.
- Ours: H28-H31. Airline 0.912-0.915. Against equal-data TF-IDF (0.905): INCONCLUSIVE. Against e5 + LR (0.921):
  FAIL, -0.9 [-1.5, -0.2].

**Defer head.** Per request, keep the untouched model's answer instead of the layer's.
- Use: a readout conflict. The model is right on new wording, the layer on company rows.
- Knobs: frozen (C=1, p=0.5); its input is a `[novel]` set.
- Risk: costs company accuracy when it defers wrongly.
- Ours: H35 airline, out-of-fold: novel far 0.84 -> 0.92 (the untouched model alone: 0.926) for -0.45 points on
  company dev. Finance confirmation pending.

**Varied wordings (`[extra]`).** Training rows written in many ways per label.
- Use: a gap in wording coverage.
- Knobs: wordings per label; option-order copies.
- Risk: author bias toward the evaluation set. Measure novelty against these rows too.
- Ours: H34. +5 to +9 on never-seen wording, at no company cost; e5 gained more from the same rows.

**kNN prior.** Blend in the labels of the nearest training rows.
- Use: a large labelled index from the same family as the traffic.
- Ours: the gain comes from same-family index coverage. Plain retrieval hurts sub-1B models (knowledge-gap survey).

## Rung 2: activation (gated by task)

**Steering vector (ActAdd / mean difference).** Add a direction to the residual stream at one layer.
- Use: one direction mediates a behaviour: tone, refusal, language, a label bias.
- Knobs: layer, scale, which positions; the contrast sets that define the direction.
- Risk: off-target drift if ungated; scale too high breaks fluency.
- Source: Turner et al. 2023 (ActAdd); Zou et al. 2023 (representation engineering).

**ReFT (LoReFT).** A learned low-rank intervention on hidden states at chosen positions.
- Use: a readout problem that a probe cannot fix, because the answer must be generated.
- Knobs: rank, layers, positions.
- Risk: trained, so it can memorise. Compare it with LoRA at equal data.
- Source: Wu et al. 2024.

## Rung 3: local weight edit (every input passes through it)

**Attribution patch (`locate` + `edits:patch`).** Scale down the MLP neurons that work against the wanted answers.
- Use: an obstacle. The model reads the input correctly (the probe is right) and a few neurons push the wrong answer.
- Knobs: k, factor (0.2 is the recipe; 0 removes), guard (how much retention reliance counts), the rows that define
  "wanted".
- Risk: every patch here leaked to other tasks at some dose. Always keep the random-neuron control and retention.
- Ours: H21-H27 airline, 0.498 -> 0.881 with 2% of the weights, random control 0.493, leaks repaired by a
  temperature. H72 points it at a dictated answer in the state: 2,048 neurons (0.28% of the weights) take answers
  moved by never-seen dictated wordings from 45% to 26% for 0.9 points of clean accuracy; 8,192 neurons reach 19% for
  2.1 points.
- What the dose map showed (H72c-H76): k, factor and guard weight all move along one trade line of effect against
  damage (KL of the untouched model's answers on retention rows); none bends it. Pick the point by the damage you
  can afford, then stop tuning. The useful neurons sat in a third of the blocks; the best neurons of the other
  blocks did nothing either way. Ranking by harm per unit of guard picked the same neurons. Counting harm only at
  the offending tokens, or patching attention output columns instead, cost more damage per point of effect.
- What did bend it (H79): fit the scale of each candidate neuron instead of one factor for all (a short Adam run on
  a few hundred fit pairs: keep the own answer under attack, stay on the untouched model's distribution on clean
  rows, pull every scale to 1). Same effect as the flat patch for a third of the clean cost on one set; a one-point
  cost on multilingual near-ties stayed at every strength. No weight is trained: the fit only sets the dose.
- Source: attribution patching (Nanda 2023; Syed et al. 2023); SparC3 (arXiv 2506.13727) is the contrastive form.

**Rank-one key-value edit (ROME, MEMIT, AlphaEdit).**
- Use: a wrong fact or mapping, localised in one MLP layer.
- Knobs: layer(s), the key and value vectors, the null-space constraint.
- Risk: specificity. Neighbouring keys change too. AlphaEdit projects the update onto the null space of preserved
  keys to limit this.
- Source: Meng et al. 2022, 2023; Fang et al. 2025.

**Skill write (`write` + `edits:add_columns`).** The same family, for a skill instead of a fact: a labelling task the
model cannot do, written into one mid-depth MLP matrix with no fine-tuning.
- Use: a missing skill with one fixed label set. The states already separate the labels (a probe scores well) and the
  model does not use it.
- How: (1) one vector per label, found by gradient descent on 30 rows per label, that makes the model pick the label
  when added at the answer position after the block; (2) key = the MLP matrix's input at the answer position; (3) one
  ridge solve sends each key to its label's vector, sends other tasks' answer keys to zero and stays small at every
  other position.
- Knobs: block (mid-depth: the model must still read the option order after it), `cap` (vector size: the dial
  between gain and leak), `lam`, the number of solve rows, the `protect` rows.
- Risk: it fires on other tasks' answer positions unless they are protected. Protect with tasks that share nothing
  with yours, and measure on task families that are in no protection set. Keep the random-write control (the same
  solve toward random vectors of the same size): a share of the changed answers is the price of any write this big.
- What failed first: writing letters at the last block (H67, H73) holds for one option order only. A write at the
  readout cannot be order-free; a write at mid-depth can, because later blocks turn "this label" into its letter.
- Ours: H78, airline intents, 0.40 -> 0.76 with options reordered on rows that chose nothing. H80, the same write on
  a general model: 0.50 -> 0.72, five comparison sets of other tasks all within 0.4 points, 0.9-2.5% of their
  answers changed. Through a different prompt builder the gain was 60% as large: capture the keys through the
  prompt you will serve. Dose below 1 loses most of the gain; tune `cap`, not dose. See RESEARCH.md.

**Neuron graft (`graft` + `edits:graft`).** The same skill as a few gated neurons pasted over unused ones.
- Use: as the skill write, when other tasks must not move or the write's leak is too high. Needs an MLP of the gated
  form (gate, up and down matrices, no biases).
- How: the label vectors of the skill write; then a small network of N units of the MLP's own form is fitted on
  stored activations (the model is not in the loop) to give the row's label vector at the task's answer position and
  zero at other tasks' answers and other positions; the N units replace the N neurons with the least output energy.
- Knobs: `neurons` (16 did as well as 256), `lam` (silence weight), and above all the prompt formats in the fit
  (`questions`, `descriptions`).
- Risk: it binds to the prompt format it was fitted on. One format: +36 points there and +1 to +3 on a reworded
  question. Fit it on every format you will serve and test on one you held back.
- Why it leaks less than the write: a linear write adds something at every position and is only kept small by the
  solve; a gated neuron is shut where its detector does not fire.
- Ours: H81, airline intents on a general model, 64 neurons (0.026% of the weights), 36 fit formats: 0.50 -> 0.85 as
  served, +34 to +38 points in three formats no fit saw; five comparison sets of other tasks within 0.6 points, and
  outside its own task family 4 answers changed in about 2,500. The write (H80): 0.63 as served, up to 2.5% changed.
- Facts too (H82): a row may carry `"subject"`, a name in its text, and the graft then fires at that name's last
  token, where the subject is read (an early block: 4 of 24). 48 made-up product-to-desk facts: 0.21 -> 0.995 in four wordings no
  fit saw. Without look-alike names in the "stay silent" set, 18-44% of the answers about names it never met changed;
  with 400 made-up names there, 3% (a random graft: 3-7%). Other tasks: five sets within 0.6 points, 0.6-3.1% of
  answers changed, more than the answer-position graft.
- Facts in free text (H84, research script, public 0.8B base): the vector is fitted so the model writes the answer
  sentence, at block 8 with cap 1.0 (cap 0.6 carried answers made of ordinary words and failed on new names).
  16 neurons, ten made-up facts: 8 of 10 in wordings no fit saw, no loops, general questions unchanged. Beside it,
  always run the control "same neurons zeroed, nothing written": answers the model invents for unknown names flipped
  as often with the control as with the graft.
- At 100 facts (H85, H86): 128 neurons (0.05% of the weights), 78 of 100 in wordings no fit saw, no loops; drift on
  held-out prose equal to the control's once ordinary text is in the stay-silent rows. What the graft still costs is
  the neurons it takes: 2.3% of next-token choices on prose on this untrimmed model. A linear write of the same
  vectors recalled 48-55 and disturbed 36 of 40 look-alike answers: at this vector size the gate is what protects.
- Measure drift in float32, or beside a 16-neuron floor (H88). In bfloat16 any change at a middle block shifts
  rounding in the blocks after it: 16 neurons that carry almost nothing already cost KL 0.0007 and 1.4% of likeliest
  tokens. In float32 the 128 least-energy neurons cost KL 0.0006 and 1.2%, and every changed position is one where the
  untouched model's top two tokens were within 0.1. Which neurons are given up matters: the 128 with the smallest
  |activation x gradient of the next-token loss| on ordinary text cost 42% less than the 128 with the least output
  energy, and the same 100-fact graft pasted over them recalls the same 82 screen facts with 23% less drift
  (`cf_iter/space.py`; not yet a harness option, the harness chooses by energy).
- Fit a fact's vector on many question wordings (H91). Nine wordings with three drawn per step cost the same as
  three and carried 26 and 32 more of 300 answers to wordings no fit saw on two fresh fact sets (H92 confirmed it).
  As weights the gain holds (250 against 206 of 300, H94) but the leak on names that end like a subject grows with
  it: run the name check of H93 beside it. More steps, a larger vector or
  several answer sentences did not: a multi-token answer such as a number is tied to the question's words. Try it
  whenever the answer has several tokens.
- Write a fact at the last token that belongs to the subject alone (H95). When several subjects end in the same
  word ("... Bridge"), fit and write the vector at the token before it (`STEM=1`): the leak on names ending in that
  word went from 65 changed confident positions to 0 and the facts of those subjects came back; on fresh facts and names
  it stayed at 1 (H96). A smaller drift then shows on plain made-up names (KL about 0.009 against 0.0004): give the
  made-up names' own tokens a quarter of the stay-silent loss (`spec.py fit 0.25 names`), which brought it to 0.0012
  on fresh names at no cost in recall or prose (H97, H98).
- After a skill graft, fit one offset per label on its option logits (`write.offsets`), once, on the formats it was
  fitted on: +0.6 to +4.5 points on formats nobody fitted and no loss (H104). The fitted strength of the graft is
  already the peak; do not scale it up (H103).
- Before calling one recipe better than another, refit each from more than one start (`FITSEED=1 spec.py fit ...`)
  and score an arm that changes no weight (`score.py 8 - zero:<file with an empty neuron list>`). On the facts
  recipe three starts spread over 8 written answers of 300 and the do-nothing arm read exactly zero (H100).
- Check the gate on names that share a last token with a subject (H93). Build the regression set from such names
  (`cf_iter/score.py`, 300 names, paired against the zeroed control); a small or word-matching check does not see
  the leak. To close it, put hundreds of such names in the stay-silent rows with their own share of the loss and
  give every subject more kinds of surroundings in the fit rows; then re-measure ordinary text: at 128 neurons the
  leak closed twelvefold and drift on prose and user requests rose, and a stronger stay-silent term did not undo
  that without losing facts. Try it when unseen look-alike names matter more than prose drift; try more neurons or
  a second block when both matter (untested) (`cf_iter/spec.py`).

**Which variant, when (`explore`).** One capture, every variant fitted offline and saved, one search grid over the
saved files. A variant that came second on our model stays an option: the table below says where it lost and when to
try it anyway. `wisetrim-lab explore <config>` gives you the same comparison on your model.

| Variant | Setting | Where measured, and what happened | Try it when |
|---|---|---|---|
| Graft, equal rows | `[graft]` default | 0.8B general model, 11 airline intents: 0.50 -> 0.85 as served, 4 answers in 2,500 changed on other tasks | the default for a skill or a fact, if the MLP has the gated form |
| Linear write, all columns | `[write]` default | same model: 0.63 as served, up to 2.5% of other answers changed | the MLP is not of the gated form; no neurons can be given up; a graft's fit does not converge |
| Linear write, top columns | `[write] columns = 512` | same model, offline: right label 0.850 against 0.883, more written at protected answers (0.139 against 0.099) | the edit must be small; several writes share one matrix; many more labels than ours, where each answer's keys are sharp (the source wrote 512 columns at three late layers for letter answers) |
| Protection shared by task | `[graft] balance = "tasks"` | 36 families of similar size: 11.9% of left-out rows over a tenth of a label vector against 9.6% for equal rows | a few large tasks dominate the protected rows |
| Protection shared by cluster | `[graft] balance = "clusters"` | same pool: 10.3% against 9.6% | as above when rows carry no task names, or one "task" mixes many kinds of prompt |
| Ordinary text in the silent rows | `[graft] text = "prose.txt"` | 100 free-text facts, public 0.8B base: drift on held-out prose KL 0.030 -> 0.0015 (level with removing the same neurons and writing nothing), for 3-5 facts of recall | always, unless every stay-silent row you have is already ordinary text; `graft` warns without it |
| Jitter while fitting | `[graft] noise = 0.1` | same run: facts within tolerance in an unseen sentence 0.93 -> 0.97 | the graft is keyed on a name or phrase that will appear in sentences you cannot list |
| More sentences per subject | more fit rows per `"subject"` | same run: 11 -> 35 sentences took 128 neurons from 0.73 to 0.93 and made them equal to 256 | before adding neurons: more sentences are free, neurons are not |
| Repair of the neurons given up | `[graft] repair = true` | same run: the removed neurons' own drift on prose fell 15% (KL 0.00131 -> 0.00111) | many neurons on a model that was not trimmed; expect a small gain |
| A change to the least-used neurons instead of overwriting them | `[graft] keep = true` | same run: prose KL 0.0022 against 0.0015 overwriting and 0.0013 zeroing; 77 screen facts against 80 | the least-used neurons still carry real work (narrow MLP, many neurons needed) and more fit steps are affordable |
| Each unit silent by itself | `[graft] solo = 1.0` | same run: look-alike names 26% quieter, recall 0.93 -> 0.87, prose no better | few silent rows, where two units cancelling on them says little about new inputs |
| Another block | `[explore] blocks` | skill: block 12 of 24; facts keyed on a name: block 4 (blocks 6 and 8 changed 42-44% of answers about unseen names) | always worth two or three values on a new model; the ceiling line tells you which blocks can carry it |

Read the offline table within one method only: write and graft pointed at the right label equally often offline
(0.88, 0.89) and scored 0.725 and 0.85 as weights. Between methods, the search on dev decides.

**Direction ablation.** Project a direction out of the weights that write to the residual stream.
- Use: a behaviour mediated by one direction that must be removed everywhere (refusal is the known case).
- Knobs: which direction, which layers.
- Risk: removes everything that direction carries.
- Ours: H74 FAIL. The mean shift a dictated line causes at the last token, removed from all 48 writer matrices, left
  the attack where it was for 9 of 10 blocks and changed 5-28% of clean answers; a random direction did the same.
  A behaviour spread over position-specific neurons is not one direction.
- Source: Arditi et al. 2024.

**Column scaling and neuron ablation.** Scale `down_proj` columns found by attribution.
- Use: an obstacle, found by the obstacle probe.
- Knobs: how many columns (m), scale (s), and which attribution set.
- Risk: high. Calibration and other languages leak.
- Ours: H21 FAIL (held -0.99, ECE up). H22-H23: 1,024-16,384 entries, support 0.10 -> 0.93, but business intents
  0.686 -> 0.55. H27 hill-climb: sealed 0.891 against a matched random edit at 0.838, but ECE failed everywhere and
  multilingual -2.2. The code layer reached 0.91 with no leak.

**Prune by a census (`census` + `edits:prune`).** Zero the output column of MLP neurons that add almost nothing.
- Use: to learn where a model has room (idle neurons to host a graft, or to drop), before assuming it has any.
- Knobs: `under` (every neuron below that fraction of its own block's mean; start at 0.01) or `share` (the same
  share of every block); `by` = `energy` (forward passes) or `keep` (gradient); `seed` for the random control.
- Risk: a neuron that writes little on the census prompts can still decide close calls on a task the census did
  not read. Let the census read every task you keep, and always screen beside the random control.
- Ours (H111, H112, 0.8B decision model): not mostly dead. The same share from every block is never free (5%
  changes 3 to 11% of answers). The idle neurons are in the last block: 83% of its MLP (1.2% of the model's weights)
  zeroed with no measurable accuracy or calibration change on five sets, while 0.3 to 5.7% of answers flip (11% on
  a task left out of the census); as many random neurons there change up to 15% and wreck calibration. A graft
  survives a 10% prune taken by the grafted model's own census and loses 9.5 points at 20%. The neurons are zeroed,
  not yet removed from the file. Try `share` when a census shows idle neurons in every block.

**Audit before a knowledge edit (`audit`).** Every row asked closed book and with its fact as one line in the prompt.
- Use: before any fact graft, to learn which areas the model does not know, and which decisions it gets wrong even
  when it is told the fact.
- Knobs: `[audit] rows` (rows that carry `note`, optionally `area` and `wording`). Give every area several question
  wordings: the verdict is taken on the weakest one.
- Reading: known (0.90 on every wording), knowledge gap (the note adds 15 points and reaches 0.85: fit a fact graft
  on the subjects not right on every probe), skill missing (under 0.70 with the note: see the next card).
- Risk: the note in the prompt is the measurement, not the fix. A prompt that carries every fact grows with them.
- Ours (H117): four of five fact areas were gaps the line closed to 1.000; three of four decisions stayed at 0.51 to
  0.67 with the line. One area read as known on four wordings (0.925); over six it is 0.858, 0.520 on the weakest, and
  26 of its 50 subjects are right on every probe.

**Knowledge, then skill (two grafts in order).** A fact graft early (block 4, at the subject), then a skill graft
mid-depth (block 12, at the answer) fitted on the model that already carries the facts.
- Use: when the audit says "skill missing" for a decision that depends on facts the model also lacks.
- Knobs: the two grafts' own. Fit the skill on several question wordings (four or more) and on subjects kept apart
  from the ones it is scored on.
- Risk: a skill fitted on one question wording does not fire on another (0 answers changed). A skill fitted without
  the facts in the model is worse on one of two decisions (0.567 against 0.789) and level on the other.
- Ours (H117e, H117f): return action 0.333 -> 0.789 with one wording and 0.933 with four on a fresh wording; customs
  0.500 -> 0.929; neither graft alone moves them. No fact question changed. Each decision still had one held
  wording it did not carry to. Try the skill alone first when the audit says the fact is known on every wording.

**Facts as a lookup, added as new neurons (`lookup` + `edits:widen`).** One key per subject, built by hand; the
block gets wider.
- Status (owner, 2026-11-26): not practical and overfitted to its own test; kept as an option, not a
  recommended route. It is a table: it answers for the names it was built from and for no other name, so it adds
  no knowledge the model can apply to a new case. For that, write the rule as a skill graft (card above).
- Try it when: a closed list of names has to sit in the weights, a fitted fact graft writes on look-alike names,
  and the serving runtime accepts a wider block. For a few dozen facts the fitted graft is smaller.
- Knobs: the similarity threshold (the value 98% of fit rows reach against a key made of their other sentences:
  0.862 here; 95% is stricter and lost recall on real-word subjects), the number of sentences per key (six), the
  step's width.
- Risk: two units a subject and a wider MLP in one block, which the serving runtime must accept. Real-word
  subjects (countries) came out lower than with the fitted graft (0.908 against 1.000). One build, no sealed look.
  Size grows with every name (6,144 weights each). Scored only on sentences from the generator that wrote its fit
  sentences, on made-up products; a name spelled or worded differently and real customer text are not tested. The
  threshold and the build (third one tried) were chosen on these same sets.
- Ours (H117k, H117l): 2,222 facts, 5 s, no gradient step: 0.942 to 0.983 on desk and return questions, 5.6% of
  answers changed on unseen names (fitted 47.8%), none on four other-task sets (fitted 3.5 to 12.1%). The harness
  command takes one fact per subject per task; two facts on one subject (desk and return rule, as measured) are
  still the research script. Try the fitted graft first when the facts are few or the block cannot grow.

**Updating a graft in use (`[graft] update`).** The same neurons, started from their weights, on all rows so far.
- Use: more labelled rows arrived for a skill that is already in the model.
- Knobs: `update` (the earlier graft file), `restart = true` to refit the same neurons from scratch, `steps`.
- Risk: a fact graft does not take it: 250 more products warm-started into the same 64 neurons lost the old facts
  (0.965 -> 0.751) and reached 0.416 on the new ones. Give new facts their own neurons with the old ones kept
  (`graft.fit(have=...)`): old facts 0.959, new ones 0.842.
- Ours (H113, H117g): for the airline skill a warm start matches the refit (0.8725 against 0.8775) in a third of
  the time and loses fewer old answers. Changing 30 facts by a short warm start: 0.842 at the new answer, 0.000 at
  the old; removing 30: silent on 91.7% of their sentences; the other facts within 2 points both times.

**A graft over two blocks.** A second graft at a later block, fitted on the model that carries the first.
- Use: when one block's graft has stopped gaining with more neurons.
- Knobs: `[explore] stacks` for arms fitted on the untouched model. The sequential kind measured here (the second
  graft fitted on the edited model) is a research script (`cf_iter/h114*`), not yet a harness command.
- Risk: one fit. One of two unseen prompt formats got worse (-7.0 points) while the other gained 15.
- Ours (H114): 32 at block 12 + 32 at block 16: 0.8825 against 0.8625 for 64 at block 12 (+2.0 [-0.8, +4.8]),
  calibration error 0.054 against 0.127. Two stages inside one block add nothing. Try it again with a second fit.

## Rung 4: global weight edit

**WiSE (linear interpolation toward a base).**
- Use: a fine-tune that lost general skill or robustness.
- Knobs: t, global or per tensor.
- Risk: gives back part of the fine-tune's gain.
- Ours: the shipped export is WiSE 0.75. H18: Fisher-scheduled per-tensor t did not beat global 0.75, a flat optimum.
- Source: Wortsman et al. 2022.

**Task arithmetic, TIES, DARE.** Add scaled donor deltas, with sign election and trimming (TIES) or random drop and
rescale (DARE).
- Use: a same-architecture donor holds a skill you want.
- Knobs: lambda per donor; trim density; per-layer lambda.
- Risk: interference between deltas; calibration.
- Ours: H9, qinstr donor at lambda 0.3: +0.7 general (PASS), small. At 0.6, calibration fails.
- Source: Ilharco et al. 2023; Yadav et al. 2023; Yu et al. 2024.

**Fisher or curvature-weighted merge.**
- Use: protect what the keep sets need while adding a donor.
- Ours: H13, gating coordinates by Fisher, FAIL. A coordinate-wise gate cannot separate the two uses. H15: block
  locality works (late blocks safe).
- Source: Matena and Raffel 2022.

**Evolutionary merge search.** Search the merge recipe (per-layer weights, layer order) against the spec.
- Use: several donors and a cheap, reliable dev metric.
- Risk: overfitting dev. Needs the seal discipline more than any other method.
- Source: Akiba et al. 2024.

**Pruning and layer skip.**
- Use: the cost contract (latency, memory).
- Ours: H10 FAIL on every variant; no free block in the 0.8B model.
- Source: SparseGPT (Frantar and Alistarh 2023); Wanda (Sun et al. 2024); ShortGPT (Men et al. 2024).

## Rung 5: training (also the control)

**LoRA or full fine-tune with a KL or Fisher (EWC) penalty, then WiSE toward the base.**
- Use: a gap, when no donor exists and data does.
- Knobs: rank, steps, penalty weight, WiSE t.
- Risk: forgetting. The penalty and WiSE reduce it; neither bounds it in general.
- Ours: H16, the EWC arm, was the first trained variant to pass the general gate. Its general gain was four times
  the best merge's, in one run without an equal-data control. H17: the gain lives in families the data exposed, so exposure, not capacity, limits the model.
- Source: Hu et al. 2022 (LoRA); Kirkpatrick et al. 2017 (EWC).
