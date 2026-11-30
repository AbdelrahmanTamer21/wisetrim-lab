# Predictions written before scoring

Research scripts and logs cited here that are no longer under `research/neuron-grafting/experiments/cf_iter/` were removed on 2026-11-29 and are not part of this repository; the author keeps the earlier history.

The earlier file (H1 to H104) was lost when the scratch folder was emptied before 2026-11-25. Its results are in
`docs/surgery/RESEARCH.md`. This file continues from H105.

## H105 (2026-11-25): fold the label preference into the graft's own output columns, the writer-model way

Why: the originals (weight-space programming post, dspy-wsp) let a model work on the weights directly with forward
passes and no gradient. Ours always used one recipe. H101/H104 showed one offset per label on the answer scores adds
+1 on fitted formats and +4 to +8 on unseen ones, but the offsets are answer-time numbers, not weights.

Edit: the stored graft (`runs/graft/graft_0.6_64_10.0mix2.pt`, export weights) plus `alpha * outer(u, w)` on the same
64 output columns of block 12. `u` (1,024) = the graft's own written vectors per label, mixed by
log(gold share / picked share) of each label on 1,500 train rows. `w` (64) = ridge readout of the 64 neurons'
firing: 1 on airline answers, 0 on 300 other-task answers. Closed form; no gradient step; alpha from
{0.1, 0.2, 0.35} by accuracy on 400 other train rows in two fitted formats.
Control: the same with a random direction of the same length in place of `u`.
Look: 800 dev rows (the H101 rows) in the harness prompt (variant 0) and the two unseen formats 5 and 6.
Reference from H101/H104 on these rows: graft 0.866 / 0.783 / 0.854; with offsets 0.877 / 0.827 to 0.859 / 0.882.

Predictions:
1. Unseen formats: fold beats graft by at least 2.0 points on variant 5 or 6, and is not more than 1.0 below on any variant.
2. Harness prompt: fold within 1.0 point of graft either way.
3. On variant 5 the fold closes at least half of what answer-time offsets (fitted on variant 0) add to the graft.
4. Other tasks (two sibling-domain dev sets, 300 stay-silent rows, 300 fresh-family rows): at most 1.0% of answers
   change against the graft on each set, accuracy within 1.0 point, calibration error within 0.005.
5. Control: within 1.0 point of the graft on every variant.
Verdict rule: a lead only if 1, 2, 4 and 5 hold. Not a confirmed gain either way: dev rows are practice rows, the
five internal comparison sets are not available since the folder loss, and reorder flips are not measured here.

## H105 result (2026-11-25, read from h105.log)

1 FAILED: fold against graft +0.2 [-0.5, +1.1] harness prompt, -5.4 [-7.2, -3.6] variant 5, -1.1 [-2.3, 0.0] variant 6.
2 held. 3 FAILED (offsets add +4.0 on variant 5, the fold loses 5.4). 4 FAILED on one set: sibling domain 1 (124 rows)
1.6% of answers changed and calibration error +0.007; the other three sets pass. 5 held at the edge (control +1.0 on
variant 5). Verdict by the rule: not a lead.

## H81c (2026-11-25, written before the run): the control the skill graft never had on record

The judge of the talk found no recorded result for "the same 64 neurons switched off, nothing written" beside the
airline skill graft (it exists for the facts grafts only). Run it: export weights, harness prompt, three arms on the
same rows: untouched, the graft's 64 output columns of block 12 set to zero, the graft pasted. Rows: 800 airline dev
rows, both sibling-domain dev sets, 300 stay-silent rows, 300 fresh-family rows (the H105 sets).

Predictions:
1. Zeroed, airline dev: within 1.0 point of the untouched model (the graft's gain is the write, not the removal).
2. Zeroed, each other set: at most 1.0% of answers change against untouched, accuracy within 1.0 point.
3. Graft, each other set that is not a sibling domain: at most 1.0% of answers change against untouched.
Whatever comes out goes on the result slide as the control row. Practice rows, one look.

## H81c result (2026-11-25, read from h81c.log)

Airline dev, 800 rows: untouched 0.5012, zeroed 0.4988 (-0.2 [-0.6, 0.0], 0.4% of answers changed), graft 0.8675
(+36.6 [+33.4, +40.1]). Other sets, zeroed: accuracy change 0.0 on all four; answers changed 1.6% (2 of 124) on sibling
domain 1 and 0 elsewhere. Graft: +0.8 / +1.3 / +0.3 / -0.7 [-1.7, 0.0] with 2.4% / 1.3% / 0.3% / 0.7% changed
(sibling 1, sibling 2, stay-silent, fresh families). Prediction 1 held. 2 FAILED on sibling domain 1 only (1.6% > 1.0%,
two rows). 3 held.

## H106 (2026-11-25, written before the run): why block 12? A block sweep of step 1

Asked by the user: "Did you test why block 12". Not tested so far for the skill; block 12 was the default (the middle).
Run: export weights, the harness's own `write.setup` rows (330 fit rows, 300 held rows, options reordered per row),
`write.vectors` (8 passes, cap 0.6 of that block's state size) then `write.ceiling`, once per block, same seed.
This is the by-hand ceiling only: what a perfect detector could reach at that block. It does not fit or paste neurons.

Predictions:
1. Block 12 reproduces the recorded 0.957 within 2 points (capture_0.6.log).
2. The middle is flat: blocks 8 to 16 lie within 3 points of block 12 (the probes are flat there: 0.914 / 0.911 / 0.906, H53).
3. The last block is at least 10 points below block 12: it holds the letter, not the label, and options move (A5).
4. An early block (2 or 4) is at least 5 points below block 12.
Whatever comes out is what the slide says; if another block beats 12 by more than 2 points that is a lead for a full
graft there, not a result.

H106 result (2026-11-25, `h106.json`; stopped after three blocks to free the machine): untouched 0.487 on the 300 held
rows. Block 12: 0.957 by hand (last fit pass 0.927). Block 8: 0.820 (last fit pass 1.0, so it overfits its 330 fit rows).
Block 16: 0.797 (last fit pass 0.855). Prediction 1 held (0.957). Prediction 2 FAILED: blocks 8 and 16 are 13.7 and
16.0 points under block 12, not within 3. Predictions 3 and 4 (last block, early block) not tested: blocks 23, 4 and 20
were not run. Block 12 is a measured choice against its two neighbours on a 4-block grid, nothing finer.

## H107 (2026-11-25, written before the run): one nudge split over two blocks

Asked by the user: "what about multi block edits". Not tested for the graft (FINDINGS, Limits). Smallest test, by hand
only, same rows and settings as H106: label vectors fitted jointly at two blocks, each capped at a share of that
block's own state size, added by hand on 300 held rows. Blocks: 12 and the better of 8 / 16 in H106 (8 if they tie).
Arms: block 12 at cap 0.6 (must match H106 within 2 points: the check that my loop equals the harness's), block 12 at
0.3, two blocks at 0.3 each, two blocks at 0.15 each.

Predictions:
1. Two blocks at 0.3 each reach within 2 points of one block at 0.6: the push can be split.
2. One block at 0.3 is at least 5 points below one block at 0.6: the size matters, so the split is not free.
3. Two blocks at 0.15 each beat one block at 0.3 by at least 2 points: two small pushes beat one of the same total.
A lead only if 1 and 3 hold; then the next step is a real graft of 32 + 32 neurons, same weight count, scored with
the control and the other-task sets. A by-hand result says nothing yet about leak or about fitting the neurons.

H107 widened before any run (user: "why only 2 blocks"): two was only the smallest test, not a principled limit.
Arms now: block 12 at 0.6 (the check against H106), then a total push of 0.3 split evenly over 1, 2, 3 and 5 blocks:
[12] at 0.3, [8, 16] at 0.15, [8, 12, 16] at 0.1, [4, 8, 12, 16, 20] at 0.06. A block that H106 shows more than 10
points under block 12 is dropped from its sets. The two-block arm at 0.3 each is dropped to keep the run near two hours.
Predictions, replacing 1 to 3 above:
1. One block at 0.3 is at least 5 points below one block at 0.6 (so the low total leaves room to see a difference).
2. Accuracy rises with the number of blocks at the same total: 2 blocks beat 1 by at least 2 points, and 5 beat 2.
A lead only if 2 holds; the next step is then a real graft with the same weight count spread over those blocks.

## H108 (2026-11-25, written before any pass): the post's own protocol, with the assistant model as the programmer

Asked by the user: "We need to move closer to the original paper to show the power of the smart model editing directly."
The post's experiment 8 (read today): the programmer model gets a Python kernel over the weights, practice problems and
10, 25 or 50 forward passes; one pass is one batch (the model answers up to 512 problems or reads up to 1,024 texts);
no gradient descent and no training; the test sets are never seen. Our graft uses gradient descent twice (the nudges,
the 64 neurons), so it is not that protocol.

Protocol here:
- Programmer: Claude in this session, in turns, writing Python that reads and edits the export weights.
- Budget: 50 forward passes at most, each one batch of up to 512 practice rows answered or up to 1,024 texts read
  (activations at blocks I name). Every pass is numbered in `cf_iter/h108_notebook.md` with why it was spent.
- Allowed: reading the weights; statistics of what the passes return (means, differences, counts, sorting, thresholds,
  projections); writing weights by hand from those.
- Forbidden: backward passes, any optimiser loop, least-squares or other fits of weights to data in the main arm (if a
  closed-form fit is tried it is a separate arm and named as such); dev and test rows until the one look.
- Practice pool: train rows of the airline run and train rows of other tasks. A change is kept only if it wins on
  practice rows inside the budget.
- One look, after the budget is spent: 800 airline dev rows in the harness prompt and unseen formats 5 and 6, the four
  other-task sets of H81c, beside the same neurons zeroed. References on those rows: untouched 0.501, eleven label
  bonuses 0.744, the gradient graft 0.868 (h81c.log, h101_prefctl.log).

Predictions:
1. The direct edit beats the untouched model by at least 10 points on dev in the harness prompt.
2. It stays at least 5 points under the gradient graft.
3. It does not beat the eleven label bonuses (0.744), which change no weight.
4. Other tasks: at most 1.0% of answers changed on each of the four sets.
Reported whichever way it falls; a failed direct edit goes on the slide as honestly as a working one.

H108 amended at pass 2 of turn 1, before any edit existed (user: "Can we make it faster with a max of 20-30 mins"):
the budget drops from 50 passes to 10, the post's smallest tier, with test passes of 256 rows. The look reuses the
untouched and zeroed numbers already measured on the same rows (h81c.log, mix2_score.log) and scores only the edit.
Predictions unchanged except 1: with 10 passes I expect a smaller gain, at least 5 points over untouched.

H108, rule for the last pass, written at 13:35 before passes 8 to 10 returned: pass 8 is the untouched model on the
exact 256 rows of passes 5 to 7; pass 9 repeats the own-pick direction at 2.5 times the size; pass 10 pastes the
hand-written 64 neurons (built around the better of the two sizes) on those rows. The edit is kept, and the look is
spent on it, only if pass 10 beats pass 8 by at least 3 points on those rows. Otherwise no edit is kept, prediction 1
fails without a look, and the dev rows stay unspent for a longer session.

## H109 (2026-11-25, written at 13:40 before any of its passes): the write direction, asked by forward passes

Why: in H108 the detector half of the hand-written neurons works (right label on 0.717 of rows) and the write half does
not: the best hand direction, added by hand with the true label known, reaches 0.539 against 0.473 untouched, where the
gradient nudge reaches 0.957. A gradient only answers "which direction moves the answer". That can be asked without a
backward pass: push the state in random directions and average the pushes by how far each moved the answer.

Protocol: the H108 session continues, passes 11 onward, inside the post's 25-pass tier. Still no backward pass, no
optimiser loop: one round of random pushes at the untouched state, one estimate (a weighted mean of the pushes).
- Passes 11 to 13: 256 fresh practice rows each, every row twice with a push and its opposite (size 0.3 of the state,
  inside the top 64 directions real block-12 answer states vary in; `h109_es.py push`).
- Estimate per label (`h109_es.py est`): the mean of the pushes weighted by the change in that label's score.
- Pass 14: on the 256 rows of pass 8, the estimate added by hand for the true label at 0.6 and at 1.5 of the state size
  (the two sizes the hand direction was tested at: 0.496 and 0.539; untouched 0.4727).
- If it wins there: the same hand-written detectors around it (`h108_build.py graft`), one paste pass, kept by the same
  +3 rule, then a second look on the rows of the H108 look (dev rows, not sealed; said as a second look).
Named limit: the weighted mean is a statistic of forward passes, but it estimates a gradient. On the slide it is
"forward passes only", never "no gradient information".

Predictions:
1. Added by hand at 0.6, the estimate scores at least 0.60 on the 256 rows (hand direction 0.496).
2. It stays under 0.80 there: one estimate at the untouched state is not eight passes of correction.
3. Pasted with the hand detectors it beats pass 10 (0.5273) by at least 5 points on those rows.
4. The two halves of the pushes agree: cosine above 0.5 for at least 8 of 11 labels.

H108 result (2026-11-25, `h108.log`, `h108/ledger.jsonl`): 10 forward passes, no backward pass. The edit: 22 neurons
written by hand from means and thresholds (two per label), pasted into block 12 over the gradient graft's 64 neurons.
- Practice, 256 rows: 0.5273 against 0.4727 untouched (+5.5).
- Look, 800 airline dev rows, bench prompt: 0.530 against 0.501 untouched (+2.9). Unseen format 5 (300 rows): 0.613
  against 0.437, +17.7 [13.0, 22.3]. Unseen format 6 (300 rows): 0.513 against 0.503, +1.0 [-0.7, 3.0].
- Other tasks, answers changed: sibling domain 1 10.5%, sibling domain 2 12.7%, stay-silent rows 1.0%, fresh
  families 3.0% (accuracy +0.8, +2.0, +0.3, -1.7 [-3.3, 0.0]).
Prediction 1 (at least +5 on dev) FAILED: +2.9. Prediction 2 (5 or more under the gradient graft, 0.868) held.
Prediction 3 (does not beat the eleven bonuses, 0.744) held. Prediction 4 (at most 1.0% of answers changed on each
other set) FAILED on three of four sets.
Deviations: formats 5 and 6 on the first 300 dev rows, not 800 (time limit); a 12-row smoke test touched the first 12
rows of each set before the look. What it says: the detector half can be written by hand (right label on 0.717 of
rows), the write direction and the stay-quiet gate cannot, from means alone. The gate leaks on sibling tasks.

H109 result (2026-11-25, `h108/ledger.jsonl` passes 11 to 14, `python h109_es.py est`): 768 pairs of pushes on 768
fresh practice rows. The two halves of the pushes agree at cosine 0.05 to 0.51 per label (one label above 0.5).
Added by hand for the true label on the 256 rows of pass 8 (untouched 0.4727): 0.504 at 0.6 of the state size (hand
direction 0.496) and 0.559 at 1.5 (hand direction 0.539); contentonly picked on 6 and 12 of its 83 rows.
Prediction 1 (at least 0.60 at 0.6) FAILED. Prediction 2 (under 0.80) held. Prediction 4 (halves agree above 0.5 on
8 of 11 labels) FAILED. Prediction 3 not tested: the estimate did not beat the hand direction by more than the noise
of 256 rows, so by the protocol there was no paste and no second look. 14 of the 25 passes used; stopped here.
Not a lead at this budget. What stays open: more pushes (the estimate is still noisy), pushes taken at the nudged
state and repeated, which is a search loop and would need its own name, or a detector-first design where the write is
a label's own answer token direction.

## H110 (2026-11-25, written before the run): the same graft pasted over the busiest neurons instead of the idlest

Asked by the user: "shouldnt we affect the neurons that affect the answer the most". The stored airline graft
(`runs/graft/graft_0.6_64_10.0mix2.pt`) is pasted unchanged over the 64 neurons of block 12 with the MOST output
energy (`graft.unused` ranking on the block-12 inputs stored by the H108 passes), where the method uses the 64 with
the least. Beside it: those 64 busiest neurons erased with nothing written. Rows: 800 airline dev rows (bench prompt)
and the four other-task sets of H81c. Reference on the same rows, idlest neurons (h81c.log): airline 0.868, erased
0.499, answers changed on other tasks 2.4% / 1.3% / 0.3% / 0.7% with the graft and 1.6% / 0 / 0 / 0 erased.
"Busiest" is the largest output, not a gradient score of effect on the answer; the gradient-scored version is the
first attempt (H26/H27).
Predictions:
1. Erasing the 64 busiest neurons alone changes at least 5% of answers on at least three of the four other sets.
2. The graft over them still lifts the airline task by at least 20 points (the write is the same).
3. It changes at least 5% of answers on at least three of the four other sets, against at most 2.4% for the idlest.

H110 result (2026-11-25, `h110.log`): the 64 busiest neurons carry 21.3% of block 12's output on the stored inputs, the
graft's own 64 carry 0.32%. Erased alone: answers changed 5.6% / 2.0% / 0.3% / 2.7% on the four other sets, airline
1.6%, no accuracy drop (all intervals include 0). The graft pasted over them: airline 0.875 against 0.501 untouched,
+37.4 [33.9, 41.0] (over the idlest: 0.868); other sets changed 5.6% / 2.0% / 0.3% / 2.7%, the same answers as erasing
alone, against 2.4% / 1.3% / 0.3% / 0.7% over the idlest; accuracy +1.6 / +1.3 / +0.3 / -0.3, none significant.
Prediction 1 (erasing changes 5% or more on three of four sets) FAILED: one set. Prediction 2 (airline still gains 20
or more) held. Prediction 3 (5% or more changed on three sets) FAILED: one set.
I expected the busiest neurons to be load-bearing; on these sets they are not. The choice of slot does not make the
gain: the task scores the same either way. The idlest slots are a safety margin: two to four times fewer answers
change on three of the four other sets. Small sets (124 to 300 rows), one look, "busiest" by output size and not by a
gradient score.

## H111 (2026-11-26): how much of each block does the model use? (written before the run)
Question from the owner: "most of a model is always dead", so idle neurons could host edits or be pruned.
Measure: `neurons.energy` on 500 prompts no evaluation set contains (200 airline train rows, 300 rows of 36 other
task families), every position, all 24 blocks; and |firing x gradient| of the model's own answer (`locate` keep).
Predictions (from H110: the 64 idlest of block 12 carry 0.32% of its output, the 64 busiest 21%):
1. The model is not mostly dead: in at least 20 of 24 blocks the idlest 25% of neurons carry more than 1% of the
   block's output, and fewer than 5% of neurons are under a hundredth of the block's mean neuron energy.
2. The top is concentrated: in at least 20 of 24 blocks, 10% of the neurons carry half of the output.

## H112 (2026-11-26): pruning by the census (written before the run)
Edit: `edits.prune`, the same share of neurons zeroed in every block. Arms: energy at 5/10/20/35/50%; random at
10/20%; keep (gradient) at 10/20/35%; then on the grafted model (census retaken on it) energy at 10/20%.
Sets: airline dev (first 400 rows), sibling domains 1 and 2, stay-silent rows, fresh families (the H110 sets).
Read per arm and set: accuracy against the untouched model (paired bootstrap), share of answers changed, calibration error.
Predictions:
1. Energy 10%: under 3% of answers changed on every other-task set and no set down by more than 1 point; random 10%
   changes at least twice as many answers on at least three of the four other sets.
2. Energy 35%: more than 10% of answers changed on at least one other-task set (the model is not mostly dead).
3. Keep beats energy at the same share: fewer answers changed on at least three of the four other sets at 20%.
4. Grafted model, energy 10% by its own census: airline dev within 2 points of the graft alone.
Prunable share = the largest share at which no set loses more than 1 point and at most 2% of answers change on every
set. Practice sets, looked at many times before: exploratory, one run. No repair arm in this run.

## H113 (2026-11-26): updating a graft that is already in the model (written before the run)
Question from the owner: a path for improving an already edited model once it has been used and more data is in.
Setup: the harness graft at block 12 (64 neurons, lam 10, cap 0.6, 12 prompt formats: the row as it stands and 3 more
questions x 2 more description sets; formats 5 and 6 stay unseen). The 11 label vectors are fitted once and kept: an
update reuses them, so it needs no untouched model. Data arrives in three stages of the same 10,000 train rows:
1,000 (version 1), 3,000, 10,000. The stay-silent rows are the same 5,606 protected rows at every stage.
Ways to update, each from the same way's previous version:
- refit: from scratch on all rows so far, 3,000 steps (the reference: no update path).
- warm: start from the previous neurons, all rows so far, 1,000 steps.
- warm, new rows only: the same, without the earlier task rows.
- grow: previous neurons frozen, 32 new neurons fitted on what is missing, 1,500 steps (96, then 128 neurons).
At 3,000 rows only:
- steps only (control): version 1 for 1,000 more steps on its own 1,000 rows.
- own answers: the 2,000 new rows carry no labels; version 1 in the model labels them, rows with confidence 0.9 or
  more are kept, then warm.
Read, per version: airline dev (first 400 rows), unseen formats 5 and 6 (200 rows each), sibling domains 1 and 2,
stay-silent rows, fresh families: accuracy against untouched (paired), share of answers changed, calibration error;
against the previous version: airline dev rows lost (right before, wrong now) and won; fit time.
Predictions:
1. More rows help: refit at 10,000 beats version 1 on airline dev by at least 3 points.
2. Warm matches refit at a third of the steps: within 1 point on airline dev at both stages, and loses at least a
   third fewer airline dev rows against the previous version than refit does.
3. The earlier rows are not needed: warm on new rows only is within 1.5 points of warm at both stages.
4. Grow does not beat warm: at most 1 point above it on airline dev at both stages, for 32 to 64 more neurons.
5. Unlabelled use teaches little: own answers is under 1.5 points above the steps-only control on airline dev.
6. No update costs the other tasks more: on each other set the share of answers changed against untouched stays
   within 1.5 points of version 1's.
Decision: the harness gets the cheapest way that is within 1 point of refit on airline dev and on both unseen formats
and changes no more answers on the other sets; a tie goes to fewer lost rows. Practice sets, exploratory, one run.

## H114 (2026-11-26): a graft over two blocks (written before the run)
Question from the owner: try and evaluate multi-block editing. H107 (the by-hand split of one push over several
blocks) is registered and was never run; H106 found blocks 8 and 16 far under block 12 by hand (0.820 / 0.797 against
0.957), so an even split of one push looked weak before any run. This is the other way to use two blocks, with real
neurons: a second graft at a later block, fitted on the model that already carries the first, so that it reads what
the first one wrote and only has to fix what is still wrong.
Setup: H113's rows and table (3,000 airline rows in 12 formats, 5,606 protected rows), 3,000 fit steps, lam 10.
Arms, all scored in one run on H113's seven sets:
- A32: 32 neurons at block 12.
- A64: 64 neurons at block 12 (the single-block graft with the same number of neurons as the two-block one).
- A32 + 32 more at block 12, fitted on what A32 still misses (two stages, one block: separates "two stages" from
  "two blocks").
- A32 + B32: with A32 in the model, new label vectors and 32 neurons at block 16 (the two-block graft).
- A32 + the block-16 neurons erased (the control for giving up 32 neurons at block 16).
Predictions:
1. With A32 in the model, pushing by hand at block 16 still helps: by-hand accuracy on the 300 held rows is at least
   3 points above A32's own accuracy there.
2. The two-block graft beats A32 on airline dev by at least 1 point.
3. It does not beat A64 by more than 1 point: the same neurons in one block do as well.
4. It costs more elsewhere: more answers changed than A64 on at least three of the four other-task sets.
A lead for multi-block grafts only if 2 holds and 3 fails. Practice sets, exploratory, one run.
H114 result (h114.json, h114.log; airline dev 400 rows, unseen formats 200 rows each; untouched 0.5175):
A32 0.8425, A64 0.8625, A32 + 32 more at block 12 0.8475, A32 + B32 at block 16 0.8825, A32 + block-16 neurons
erased 0.8450.
1. PASSED: with A32 in, pushing by hand at block 16 gives 0.903 on the 300 held rows against 0.820 (+8.3 points).
2. PASSED: the two-block graft is +4.0 points [+1.8, +6.5] over A32 on dev.
3. FAILED: it is +2.0 points [-0.8, +4.8] over A64 on dev (more than the 1 point allowed; the interval holds zero).
   The unseen formats disagree: format 6 +15.0 [+9.5, +20.5] over A64, format 5 -7.0 [-13.0, -1.5].
4. FAILED: against A64 it changes more answers on one of the four other-task sets, not three (sibling 1: 4.0% against
   3.2%; sibling 2 1.3% both; stay-silent rows and fresh families 0 both).
Not predicted: calibration error on dev 0.054, against 0.109 (A32) and 0.127 (A64). A second stage in the same block
adds nothing (0.8475, level with the erased control 0.8450): the gain is from the second block, not from a second fit.
By the rule: a lead for multi-block grafts, fitted one after the other. One run; two fits of the same data differ by
2 to 3 points on the unseen formats (H113), so the format-5 loss and the size of the format-6 gain need a second fit
before either is believed. Time: block-16 label vectors and by-hand look 834 s, its inputs 658 s, fit 102 s. Peak 2.8 GB.

## H112b (2026-11-26, written after the census and the energy and first random arms of H112, before any pass of its own)
Seen so far (h112.json): the same share pruned in every block costs answers already at 5% (3 to 11% changed), and the
census (h112_census_base.pt) puts the idle neurons in the last blocks only: 2,982 of block 23's 3,584 neurons are
under a hundredth of that block's mean and carry 0.19% of its output; no block before 14 has one under a tenth.
Edit: `edits.prune(under=...)`, every neuron below that fraction of its own block's mean energy. Arms: under 0.01
(2,983 neurons: 2,982 in block 23, 1 in block 22), under 0.03 (3,270), under 0.1 (4,834, from block 14 on), and the
control for 0.01: as many random neurons in the same blocks. Same five sets as H112, scored from block 14.
Predictions:
1. Under 0.01: at most 1% of answers changed on every set and no set down by more than 1 point.
2. Its random control changes at least 5% of answers on at least three of the five sets.
3. Under 0.1: at most 3% of answers changed on every set.
What it would free if 1 holds: 2,983 neurons x 3,072 weights = 9.2M weights, 1.2% of the model, all in the last
block's MLP (zeroed, not yet removed from the file). Practice sets, exploratory, one run.

H111 result (2026-11-26, `h112.json` census, 500 prompts): prediction 1 held: in 23 of 24 blocks the idlest quarter of
neurons carries more than 1% of the block's output (8 to 13% in blocks 0 to 13, 3 to 7.5% in 14 to 21) and under 5% of
neurons are below a hundredth of the block mean. The exception is block 23: 83.2% of its neurons are below a hundredth
of its mean. Prediction 2 FAILED: the busiest tenth carries half the output in 8 blocks only (31 to 42% in blocks 0 to
13; 48 to 100% from block 14 on). Rank agreement of energy with the gradient score: 0.61 (Spearman, mean over blocks).

H112 result (2026-11-26, `h112.json`, `h112.log`; five sets of 124 to 400 rows, one run):
Answers changed against the untouched model, in the order airline dev / sibling 1 / sibling 2 / stay-silent / fresh:
energy 5%: 3.5 / 11.3 / 8.0 / 3.3 / 9.7%; 10%: 6.0 / 11.3 / 11.3 / 6.0 / 13.3%; 20%: 7.5 / 23.4 / 19.3 / 10.7 / 18.3%;
35%: 13.2 / 29.8 / 26.7 / 15.7 / 27.7%; 50%: 20.0 / 42.7 / 38.0 / 23.7 / 37.0%. Random 10%: 11.8 / 26.6 / 25.3 / 7.3 /
18.3%; 20%: 18.0 / 32.3 / 39.3 / 14.3 / 27.0%. Keep 10%: 3.5 / 19.4 / 13.3 / 4.3 / 11.0%; 20%: 5.5 / 22.6 / 15.3 / 7.7 /
16.7%; 35%: 9.5 / 34.7 / 26.0 / 12.0 / 26.3%. Accuracy: energy 10% loses 4.0 points [-7.3, -0.3] on fresh families;
at 20% three of the four other sets lose 4 to 7 points.
Prediction 1 FAILED on both halves: energy 10% changes 6 to 13% of other-task answers, not under 3%, and random 10%
changes twice as many on two of the four other sets, not three. Prediction 2 held (35%: 16 to 30% changed).
Prediction 3 held at 20% (keep changes fewer answers on four of four other sets, by 1 to 4 points; at 10% it is two
of four, so the ranking by gradient is not clearly better). Prediction 4 held: the grafted model pruned 10% by its
own census scores 0.887 on airline dev against 0.885 for the graft alone; at 20% it loses 9.5 points [-12.8, -6.0].
Prunable share by the rule set before the run: none of the shares tested. The same share in every block is the
wrong shape for this model: the census puts the idle neurons in the last block. H112b tests that.
The graft in this run: airline dev 0.885 against 0.5175 (+36.8 [32.0, 41.8]); other sets changed 2.4 / 1.3 / 0.3 / 0.7%.

H112b result (2026-11-26, `h112b.json`): answers changed, in the order airline dev / sibling 1 / sibling 2 / stay-silent /
fresh. Under 0.01 (2,983 neurons, 9.2M weights): 0.5 / 11.3 / 3.3 / 0.3 / 1.0%; sibling 1 loses 4.0 points [-8.9, 0.0],
the others move by 0.3 or less; calibration error on sibling 2 rises from 0.153 to 0.211. Under 0.03 (3,270): 2.5 /
12.9 / 4.0 / 0.3 / 2.7%. Under 0.1 (4,834): 4.5 / 12.1 / 5.3 / 3.3 / 4.7%. Random control for 0.01: 3.8 / 8.9 / 5.3 /
6.7 / 15.3%, calibration error 0.23 to 0.43 on every set (untouched: 0.03 to 0.15).
Prediction 1 FAILED: three sets stay within 1% changed, but the two sibling domains change 11.3% and 3.3%.
Prediction 2 held (the random control changes 5% or more on four of five sets, and wrecks calibration).
Prediction 3 FAILED (under 0.1 changes 3.3 to 12.1%).
Reading: neurons that write almost nothing on the census prompts still decide close calls on tasks the census never
saw (it read airline rows and 36 unrelated families, no sibling-domain row). Scoring from block 14 gave the same picks
as whole passes on the 124 sibling-1 rows, at 0.069 s a row against 0.174.

## H112c (2026-11-26, written before its passes): the census must see the tasks you want to keep
Same edit and sets as H112b, with one change: the census also reads 300 train-side rows of the two sibling domains
(rows the harness sets aside for this; none is in an evaluation set). Arms: under 0.01, under 0.03, and the random
control for 0.01.
Predictions:
1. Under 0.01 now changes at most 3% of answers on both sibling sets (11.3% and 3.3% before) and stays at 1% or
   less on the other three.
2. It still zeroes at least 2,000 neurons (the last block stays mostly idle with the sibling rows counted).
If 1 fails, output size is the wrong measure in the last block and the next thing to try is the gradient ranking
there. Practice sets, exploratory, one run.

H112c result (2026-11-26, `h112c.json`): with 300 sibling-domain train rows in the census, 2,990 of block 23's neurons
are under a hundredth of its mean (2,960 of them the same as before). Under 0.01 (2,991 neurons): answers changed 1.5 /
5.7 / 3.3 / 0.3 / 1.0% (airline dev / sibling 1 / sibling 2 / stay-silent / fresh); accuracy -0.2 / -1.6 [-4.8, 1.6] /
+0.7 / +0.3 / +0.3, no interval excludes zero; calibration error 0.138 / 0.085 / 0.143 / 0.034 / 0.072 against 0.127 /
0.087 / 0.153 / 0.035 / 0.069 untouched. Under 0.03 (3,295): 2.2 / 9.7 / 2.7 / 0.0 / 2.3%. Random control: 3.8 / 9.7 /
6.0 / 8.0 / 15.0%, calibration error 0.23 to 0.44.
Prediction 1 FAILED: sibling 1 changes 5.7% (half of the 11.3% before) and sibling 2 3.3%, not 3% or less; airline
dev 1.5%, not 1% or less. Prediction 2 held (2,991 zeroed).
Where pruning stands: 83% of the last block's MLP neurons (9.2M weights, 1.2% of the model) can be zeroed with no
measurable accuracy or calibration change on five sets, but 0.3 to 5.7% of answers still flip, so it is not free.
Nothing earlier in the model is idle. One run, practice sets of 124 to 400 rows.

H113 result (2026-11-26, `h113.json`, `h113.log`; airline dev 400 rows, unseen formats 200 rows each, one fit seed):
Deviation: the run read 2,803 protected rows, not 5,606 (the earlier graft read each of the same rows in two prompt
formats, `runs/graft/mix2.log`). Two of the four other-task sets (stay-silent rows, fresh families) are among those
protected rows, so only the two sibling domains are held-out checks of what an update costs elsewhere.
Airline dev / format 5 / format 6 (untouched 0.5175 / 0.45 / 0.51), fit seconds:
version 1 (1,000 rows) 0.8125 / 0.805 / 0.795, 85 s.
At 3,000 rows: refit 0.8625 / 0.735 / 0.675, 124 s; warm 0.865 / 0.780 / 0.780, 42 s; warm on new rows only 0.8375 /
0.765 / 0.705, 34 s; grow to 96 neurons 0.8275 / 0.805 / 0.795, 51 s; steps only 0.745 / 0.735 / 0.755; own answers
0.7475 / 0.755 / 0.700 (34.6% of the 2,000 unlabelled rows kept at confidence 0.9, 90.5% of those labels right).
At 10,000 rows: refit 0.8775 / 0.810 / 0.800, 319 s; warm 0.8725 / 0.790 / 0.775, 113 s; warm on new rows only 0.865 /
0.825 / 0.790, 89 s; grow to 128 neurons 0.8375 / 0.815 / 0.815, 141 s.
Airline dev rows lost against the previous version: refit 2.5% then 2.8%; warm 1.8% then 2.2%; new rows only 4.2% then
3.5%; grow 0.8% then 1.2%; steps only and own answers 8.2%.
Sibling domains, answers changed against untouched: version 1 2.4% / 0.0%; refit 10,000 5.7% / 1.3%; warm 10,000 3.2% /
2.0%; no accuracy loss on either (changes of 0 to +2.4 points).
1. Held: refit at 10,000 is 6.5 points above version 1 on airline dev (the two intervals against untouched overlap:
   [31.0, 41.0] and [24.8, 34.2]).
2. Half held: warm is within 1 point of refit at both stages (+0.25, -0.5). It loses fewer rows than refit, but a
   fifth to a quarter fewer, not a third (7 rows against 10 of 400).
3. FAILED at 3,000 rows: warm on new rows only is 2.75 points under warm; at 10,000 it is 0.75 under.
4. Held: grow is 3.5 to 3.75 points under warm. It loses the fewest rows and holds the unseen formats best.
5. Held: own answers is 0.25 points above the steps-only control. Both are 6.5 points under version 1: 1,000 more
   steps on the same 1,000 rows made the graft worse in the model while its offline measure rose (0.837 to 0.867).
   Cause not established.
6. FAILED: refit at 10,000 changes 5.7% of sibling-1 answers against 2.4% for version 1 (7 rows against 3 of 124);
   warm at 10,000 changes 2.0% of sibling-2 answers against 0.0% (3 rows of 150).
Decision by the rule set before the run: at 3,000 rows warm qualifies (level with refit on dev, above it on both
unseen formats, fewer sibling answers changed). At 10,000 rows no way is within 1 point of refit on all three:
warm is 0.5 under on dev and 2.0 / 2.5 under on the unseen formats (4 and 5 rows of 200). The harness update starts
warm by default and takes `restart = true` for a fit from scratch on the same neurons. Differences of 2 to 3 points
between fits of the same data showed up on the unseen formats (refit 3,000 against version 1), so one seed cannot
rank these two.
Time (h113.log): label vectors 890 s; 10,000 rows read in 950 s with the pass stopped at block 12 (0.095 s a row;
a whole pass 0.126); 1,674 rows scored from block 12 in 132 s (0.079 s a row). Peak 2.7 GB.

## H115 (2026-11-26, written before any pass): first round of the search loop, run through the harness
Asked by the owner: the bench must not be rigid; it has to find the block, the size and one block or several for this
model and task. Tool: `explore` then `search` (config `runs/graft_auto.toml`), as WORKFLOW.md "The search loop".
Round 1: blocks 10, 12, 14; at each a graft of 16 and of 64 neurons, 3,000 airline rows in 12 prompt formats, 2,803
protected rows; two stacks (64 at block 10 with 64 at block 12; 64 at block 12 with 64 at block 14), each arm fitted on
the untouched model. Scored by `search` on all 2,242 dev rows with the regression numbers on the two sibling domains.
Predictions:
1. By hand, block 12 has the highest ceiling of the three; blocks 10 and 14 are 1 to 10 points under it.
2. As weights, the best single arm is at block 12, and its 64-neuron arm beats the 64-neuron arms at blocks 10 and
   14 by at least 2 points on dev.
3. 16 neurons are within 2 points of 64 at block 12.
4. No stack beats the best single arm by more than 1 point, and both stacks change more sibling-domain answers than
   the 64-neuron arm at block 12.
What round 2 does: if a neighbour block wins or ties, move the sweep that way; if a stack wins, try it with fewer
neurons per block; if nothing beats block 12 at 64, vary rows and steps there. Dev was looked at many times before;
every number here is exploratory and the count of settings tried goes into the record.
H115 widened before any pass (owner: "each block can have different neuron counts"): two more stacks, 16 neurons at
block 10 with 64 at block 12, and 64 at block 12 with 16 at block 14. Prediction 4 covers all four stacks. Ten
settings in the round.

## H116 (2026-11-26, written before any pass): a map of every block from one gradient pass (`wisetrim-lab scout`)
Asked by the owner: find the best changes without doing all of them. Today a block costs about half an hour before
anything is known about it (label vectors 890 s, h113.log, then every row read there). The scout makes one forward and
one backward pass per row on the 330 label-vector rows and gets, at all 24 blocks at once, the direction that raises
the right answer. Per block: (push) the mean of that direction over a label's rows, scaled to the cap of 0.6, added by
hand on 150 held train rows; (read) a 5-fold linear probe for the label on what the block's MLP sees at the answer.
Config `runs/graft_auto.toml`; only train rows are read, no dev row.
What it is checked against: the fitted by-hand accuracies of H106 (block 12 0.957, block 8 0.820, block 16 0.797,
untouched 0.487; other held rows, so ranks are compared, not values) and the ones H115 will fit at blocks 10, 12, 14.
Predictions:
1. The one-step push at block 12 is above the one at block 8 and the one at block 16.
2. It is a floor: at blocks 8, 12, 16 the one-step push is under the fitted value of H106, and at block 12 it is at
   least 10 points above untouched.
3. The block with the highest one-step push of all 24 lies in 10 to 14.
4. The probe does not separate blocks 8 to 16 (within 5 points of each other, as in H53); the push does.
5. Blocks 20 to 23 push worse than block 12 (the letter of a label differs from row to row, so a label vector has to
   arrive early enough for the model to turn it into a letter).
6. The whole map takes under 15 minutes after the model is loaded, peak under 6 GB.
Decision rule: the scout chooses the blocks of a round if 1 holds and, once H115 has fitted them, the block it ranks
first of 10, 12, 14 is the one with the highest fitted value. If 1 fails, the one-step push does not track the fitted
one on this model: the command stays, with that written on it, and the next variant to try is a short fit (2 passes
on 150 rows per block). Not covered by any of this: which stack of blocks works, and how many neurons a block needs.
H116, second cheap signal (written before any pass of H115): `explore` already prints, for every arm, numbers that
cost no model pass (the arm run on the stored table): right label on held rows, and the size of what it writes on task
families it never saw. If these rank arms the way `search` does, most arms need no scoring.
7. Over the six single arms of H115, the offline "right label" ranks them as dev accuracy does: Spearman at least 0.7,
   and the arm that is first offline is within 1 point of the best on dev.
8. The offline size on unseen families ranks the arms as the share of sibling-domain answers changed does (Spearman
   at least 0.5). Six points, so both are weak evidence either way; H80/H81 already showed the offline number does not
   rank across methods (write against graft), so this is asked within grafts only.
If 7 holds, `explore` gets `keep = N` (only the N best arms offline go to `search`); if not, every arm is scored.

## H117 (2026-11-26, written before any pass): find what the model does not know, then put it in, on a business case
Asked by the owner: find areas where the model's knowledge is weak, see whether the knowledge can be injected, on a
case a business would pay for, and say what works and what does not.
The case: a small model routes and decides a web shop's support tickets. It needs facts per product (which desk owns
it, its return rule) and facts about the world (is the delivery country in the EU, on which continent, does the
item hold a lithium battery). The catalogue changes weekly. The alternatives a shop has: every fact in the prompt
(H99: 1.000 at 48 lines, 0.958 at 96, 1,503 tokens a request), a lookup that puts the one right line in the prompt,
or weights. Data: `cf_iter/kb.py`, 90 made-up products (two facts each), 54 countries (EU), 48 countries (continent),
50 product types (battery); every area balanced, so one constant answer is chance.
Why this is not H82 again: H82 wrote one made-up fact per name and asked for it. New here: (a) an audit that says
which facts are missing before anything is written, (b) real facts the model half knows, (c) two facts on one subject,
(d) decisions that need the fact and a rule, with option texts no fit saw, (e) the prompt alternatives beside it.

H117a, the audit (`h117_gaps.py`, WiseTrim export, forward passes only, 2 wordings x 2 option orders per subject).
Each area is asked closed book and with the fact as one line in the prompt, as a fact question and as a decision.
Reading rule, fixed now: an area is a knowledge gap worth injecting when the line in the prompt adds 15 points or
more and reaches 0.85; it is known when closed book is 0.90 or more; when the line does not reach 0.70 the model
cannot use the fact even when told, and no injection of that fact can fix it (a skill is missing, not knowledge).
Predictions:
1. desk and return (made-up): closed book within 10 points of chance (0.167, 0.333); with the line at least 0.95.
2. continent: closed book at least 0.85 (known).
3. eu: closed book between 0.60 and 0.90, weakest on small non-members; with the line at least 0.90.
4. battery: closed book at least 0.80.
5. Decisions with the line in the prompt: at least 0.80 for return and eu (the model can apply a one-step rule it is
   told the fact for); closed book they sit where the fact question sits.
6. On the made-up products the closed-book model is confident about what it cannot know: mean top probability at
   least 0.40 on desk (chance 0.167).
What follows, by the rule above: the areas that read as gaps get a fact graft (H117b, written before it runs, after
this audit); known areas become regression sets for it; an area the model cannot use even when told goes to the
knowledge-then-skill test instead.
H117a result (h117_gaps.log, h117_gaps.json; 4,928 prompts in 484 s, 0.098 s a prompt, peak 2.3 GB).
Fact question, closed book -> with the one line: desk 0.175 -> 1.000; return 0.331 -> 1.000; eu 0.731 -> 1.000;
continent 0.854 -> 1.000; battery 0.925 -> 1.000.
Decision, closed book -> with the one line: desk routing 0.147 -> 1.000; return action 0.342 -> 0.667; customs
declaration (eu) 0.500 -> 0.514; dangerous-goods label (battery) 0.530 -> 0.520.
1. PASSED (0.175 and 0.331 closed; 1.000 with the line). 2. PASSED (0.854). 4. PASSED (0.925).
3. Half: closed 0.731 and 1.000 with the line as predicted; "weakest on small non-members" FAILED, the 35 countries
   not right on every probe are 18 members and 17 non-members, most of them right on 2 of 4 probes (the answer
   follows the option order).
5. FAILED: with the fact in the prompt the return decision is 0.667 and the customs decision 0.514 (predicted 0.80).
   Closed book the customs decision is 0.500 with confidence 0.86: the model answers "a declaration is needed" for
   every country (all 27 members wrong on 4 of 4).
6. FAILED: closed-book confidence on desk is 0.23, not 0.40 or more: the model is unsure where it cannot know.
By the reading rule: knowledge gaps are desk (fact and decision), return (fact) and eu (fact). Battery is known.
Continent sits between the two lines as an area (gap 14.6, closed 0.854), but its errors are seven countries wrong on
4 of 4 probes and right with the line (Mexico, Cuba, Guatemala, Panama, Jamaica, Honduras, Costa Rica): a gap per
fact. Not knowledge problems, since the line does not reach 0.70: the return action, the customs declaration and the
dangerous-goods label. Those need a skill, with or without the fact: the knowledge-then-skill test (H117c).

## H117b (2026-11-26, written after the audit, before any pass of its own): the missing facts as one graft
`h117b_inject.py`, block 4 (H82's block for a fact keyed on a name), cap 0.6. Written: desk and return for all 90
products (two facts on one subject, the two vectors added), eu for the 35 countries the audit found shaky, continent
for the 7 it found wrong. Continent is included per fact although the area rule leaves it between the lines: stated
here as a choice made after seeing the audit. One vector per answer by gradient descent on the fit wordings; one graft
keyed on the subject's last token, fitted on each subject in about 20 sentences, silent on 400 made-up names, on the
subjects left alone, on 500 rows of other tasks and on other positions. Scored on wordings and decisions no fit saw.
Arms: all facts in 128 neurons; in 64; desk alone and return alone in 64; the 128 neurons erased with nothing written.
References in the same run: the one right line in the prompt, the vectors added by hand, all 222 lines in every prompt.
Predictions:
1. Recall on held wordings, all facts in 128 neurons: desk at least 0.90, return at least 0.85, the 35 countries at
   least 0.85, the 7 countries at least 0.85. By hand at least 0.95 on all four.
2. Two facts on one subject: the all-facts graft is within 5 points of the desk-alone and return-alone grafts.
3. Decisions: desk routing (city names as options) at least 0.80. The return action stays at or under 0.70 and the
   customs decision within 5 points of 0.50: the graft gives the fact, and the audit showed the fact is not enough.
4. What must not move: the countries and product types left alone lose at most 3 points and under 5% of their answers
   change; made-up names nothing is written about change at most 8 points more often than under the erased control;
   the five task sets stay within 1 point with at most 3% of answers changed.
5. Against the prompt: the graft is 5 to 15 points under the one right line (1.000) on fact questions. All 222 lines in
   every prompt score under 0.95 and take at least 10 times as long a request as the graft.
6. On the written fact questions calibration error is at most 0.10.
7. 64 neurons lose at least 5 points against 128 (132 subjects, 222 facts).
What counts as the idea working: 1 and 4 hold. What would say "use the prompt instead": 1 fails by more than 10
points, or 4 fails on the five task sets.
H117b result (h117b.json, h117b.log; 4,210 s in all, peak 1.7 GB). Held wordings, untouched -> all facts in 128 neurons:
desk 0.150 -> 0.964, desk routing decision 0.147 -> 0.931, return rule 0.322 -> 0.997, 35 countries (EU) 0.593 ->
1.000, 7 countries (continent) 0.000 -> 0.929; return action 0.342 -> 0.664; customs decision 0.486 -> 0.493.
1. PASSED (by hand 0.975 / 1.000 / 1.000 / 1.000).
2. PASSED: two facts on one product cost 3.6 points on desk (1.000 alone) and 0.3 on return. Not predicted: a graft
   with one of the two facts changes 35 to 52% of the answers to the other question about the same products, at
   unchanged accuracy (both were guesses).
3. PASSED: routing 0.931; return action 0.664 (the line in the prompt: 0.667); customs 0.493.
4. FAILED. Subjects left alone: EU -1.3 points [-6.6, +3.9] with 6.6% of answers changed, continent -4.3 [-8.5, -0.6]
   with 6.7% changed (limit 3 points, 5%); battery 0 changed. Made-up names nothing is written about: 32.2% of desk
   answers and 17.8% of return answers changed, against 7.2% and 3.9% under the erased control (limit: 8 points
   more). Five task sets: accuracy within 0.3 points on three, +2.4 and +1.3 on the siblings (intervals hold zero);
   answers changed 2.2 / 5.7 / 4.7 / 2.3 / 7.0% against 1.3 / 1.6 / 4.0 / 0.3 / 1.3% under the control (limit 3%).
5. Half: the graft is 0 to 3.6 points under the one right line, not 5 to 15 (FAILED, in the graft's favour). All 222
   lines in every prompt: 0.794 on 218 rows, 2,471 tokens, 1.574 s a request against 0.112 s (14 times; PASSED).
   With H99: 1.000 at 48 lines, 0.958 at 96, 0.794 at 222.
6. PASSED: calibration error 0.099 / 0.035 / 0.017 / 0.046 on the four written fact questions.
7. FAILED: 64 neurons recall as much as 128 (0.964, 0.997, 1.000; the 7 countries 0.857 against 0.929, 2 rows).
By the rule: recall holds (1), specificity does not (4). The facts are in and usable, at no prompt cost, but the
graft reacts to names it was told nothing about and moves about 5% of unrelated answers beyond the control. Next:
specificity (more and more varied silent names, the weight of silence, fewer neurons since 64 suffice), then the
skill on top for the two decisions the fact alone does not fix.

## H117c (2026-11-26, written before any pass): the fact graft made specific, and found faster
H117b's graft recalls the facts but reacts to names it was told nothing about (32% of desk answers changed on unseen
made-up names, control 7%) and moves 5 to 7% of answers on three task sets. `h117c_spec.py`: same vectors, same
block, same slots. Variants differ in how many made-up names the graft must ignore (400 or 3,200), the weight of
silence (10 or 30), neurons (64 or 32), and whether each unit must be silent by itself. Speed is part of the test:
no vector fit (reused), each fit reads a fresh 4,096 of the silent rows per step (`graft.fit(batch=)`), every variant
is first read offline on 90 names and on sentences no fit saw, and only the offline pick is scored, on 120 rows a set.
Predictions:
1. The sampled fit loses nothing: "64 neurons, 400 names (refit)" reads within 2 points of H117b's full fit on
   "fact within 0.3 of its vector" and no worse than 1.5 times its size on unseen names, in under a third of 164 s.
2. 3,200 names at least halve the size written on unseen names, offline, against 400.
3. The offline number ranks the scored arms: the pick changes fewer answers about unseen names than H117b's graft.
4. The pick: desk answers changed on unseen names under 15% (H117b 32%, control 7%); recall on held wordings at
   least 0.93 desk, 0.97 return, 0.97 EU.
5. Fresh families: answers changed at most 3 points above the erased control (H117b: 7.0% against 1.3%).
6. The whole run takes under 25 minutes (H117b: 70).
H117c result (h117c.json, h117c.log, h117c_why.log; 2,377 s).
1. Half: the sampled fit reads as the full one (0.995 against 0.990 within tolerance; 0.237 against 0.239 on unseen
   names) but took 176 s, not under 55: the jitter was drawn on the CPU every step (fixed in `graft.fit` after this run).
2. PASSED: 3,200 names instead of 400 take the size on unseen names from 0.237 to 0.036 of a vector (over a tenth of
   a vector: 85.7% -> 6.8% of them); silence x3 0.023; each unit silent 0.020 (the offline pick).
3. PASSED: the pick changes 12.2% of desk and 8.3% of return answers on unseen names; H117b's graft 33.9% and 20.6%;
   the erased control 7.8% and 5.6%.
4. FAILED on the EU question: desk 0.975, return 1.000, but EU 0.400 (H117b's graft 1.000), and the countries left
   alone fell to 0.540 (control 0.908).
5. FAILED: fresh families 4.7% of answers changed against 0.3% under the control (H117b's graft 9.3%).
6. FAILED: 40 minutes, not 25 (six fits at about 190 s, 18,304 prompts read in 405 s).
Cause of 4, found afterwards (h117c_why.log, 80 real prompts per area): both grafts also write on the question's
own words. In EU prompts H117b's graft writes 0.44 of a vector at "Union" or "a", the pick 0.85 at "Union" /
"European"; in continent prompts 0.43 and 1.18 at "Europe"; in desk prompts 0.57 and 0.30 at "Oslo". Over a tenth of a
vector somewhere beside the subject in 80 of 80 prompts, for both. Float32 and the model's precision agree (0.000).
The silent rows of both runs came from prompts with a dummy question and dummy options, so no fit ever saw the real
question and option words, and the offline check had the same hole.
Fit speed, airline graft, one seed each against two full fits (speed_fit*.log): all silent rows 147 / 162 s, right
label 0.883 / 0.880; 4,096 a step 44.6 s, 0.870; 1,024 a step 27.3 s, 0.863; all rows but 1,000 steps 40.3 s, 0.897.

## H117d (2026-11-26, written before any pass): the silent rows get the real questions and options
`h117d_real.py`. Same vectors, block and slots. New in the fit: 16 positions beside the subject from each of 1,328
real prompts (every area's fit wordings, both option orders), so the question and option words are rows to stay
silent on. New in the offline check: the largest write beside the subject in real prompts with held wordings.
3,200 made-up names, two sentences each (H117c: four). Variants: silence 10, silence 30, each unit silent. The
offline pick must write the fact (0.95 within tolerance) and is the one with the fewest held prompts written on beside
the subject plus unseen names written on. Scored: the pick and the erased control, 120 rows a set. Inputs go to disk.
Predictions:
1. Offline, held real prompts with over a tenth of a vector beside the subject: under 20% (both earlier grafts 100%).
2. Recall on held wordings: desk at least 0.93, return 0.97, EU 0.97; the countries left alone within 3 points of
   the control on both questions.
3. Answers changed: unseen names at most 15% (desk); fresh families and both siblings at most 3 points above control.
4. Each fit under 60 s; the whole run under 25 minutes.
H117d result (h117d.json, h117d.log; 1,165 s). Offline pick: "each unit silent", 64 neurons.
1. FAILED: 34% of held real prompts still get over a tenth of a vector beside the subject (predicted under 20%; both
   earlier grafts 100%). By area: return 6%, battery 22%, desk 51%, EU 51%, continent 50%.
2. Half: desk 0.983, return 1.000, the 7 countries 1.000 (PASSED); EU 0.967, a hair under the 0.97 line (116 of 120).
   Countries left alone against the control: continent -0.6 points [-3.7, +2.4] (PASSED), EU -5.3 [-13.2, +1.3]
   (FAILED the 3-point line; 4 rows of 76, the interval holds zero).
3. PASSED: answers changed on unseen names 10.0% desk and 3.9% return (control 7.8% and 5.6%); fresh families 2.7%
   (control 0.3%); the siblings 4.0% and 3.3%, the same as the control.
4. PASSED: fits 43 to 46 s (H117c: 176 to 202 s); the whole run 19.4 minutes (H117b 70, H117c 40).
Beside H117b's 128-neuron graft: recall the same or higher on three of four questions with half the neurons, routing
decision 0.950 (0.931), unseen names 10.0% changed (32.2%), fresh families 2.7% (7.0%). Still open: the EU question's
own words (half of its prompts are written on beside the subject) and the 5 points on the countries left alone.

## H117e (2026-11-26, written before any pass): knowledge first, then the skill
The audit found three decisions the model gets wrong even with the fact in its prompt (return action 0.667, customs
declaration 0.514, dangerous-goods label 0.520), and H117b/d showed the fact graft leaves them there (0.650, 0.493).
`h117e_skill.py`: K is H117d's fact graft (block 4). S is a 64-neuron skill graft at block 12, at the answer, for the
three decisions (seven option vectors by gradient descent, 4 passes). Each decision's subjects are split in half:
S is fitted on one half, in seven sentences with the decision's first question; it is scored on the other half with
the second question and sentence, which no fit saw. Arms: untouched; K; S fitted on and pasted into the untouched
model; K with S fitted on the model that carries K (knowledge, then skill); K with the S that was fitted without it;
K with the skill neurons erased. The three decisions differ in what is missing: the battery fact is known (0.925),
EU membership half known (0.731), the return rule not at all (0.331).
Predictions:
1. Offline, a linear reader of the fact at the decision's answer position, on subjects it was not fitted on: return
   at most 0.45 without K and at least 0.90 with K; customs at most 0.80 without and at least 0.90 with; the battery
   decision at least 0.85 either way.
2. Knowledge then skill, held subjects: return at least 0.85, customs at least 0.85, dangerous goods at least 0.80.
3. Skill alone: return at most 0.50 on held subjects (it cannot know the rule of a product it never met); dangerous
   goods within 5 points of knowledge-then-skill (nothing was missing but the skill).
4. Fitting order matters: K with the skill fitted without it is at least 10 points under knowledge-then-skill on
   the return decision.
5. Nothing else moves: the four fact questions and the desk routing stay within 3 points of K alone; siblings, fresh
   families and airline dev change at most 3 points more answers than under the erased control.
6. The run takes under 30 minutes.
H117e result (h117e.json, h117e.log; 1,430 s). Subjects no fit saw, second wording; untouched / K / S alone /
K then S / K with S fitted without it / K with the skill neurons erased:
return action (90 rows)        0.333 / 0.644 / 0.356 / 0.789 / 0.567 / 0.656
customs declaration (56 rows)  0.500 / 0.500 / 0.589 / 0.929 / 0.946 / 0.500
dangerous-goods label (52)     0.500 in every arm, no answer changed
1. PASSED but one part: the fact read at the decision's answer on unseen subjects, without K -> with K: return
   0.383 -> 0.997, customs 0.848 -> 0.967 (predicted at most 0.80 without K: FAILED by 5 points), battery 0.944 ->
   0.935. Option vectors by hand on the model with K: 1.000 on all three.
2. FAILED on two of three: return 0.789 (predicted 0.85), customs 0.929 (PASSED), dangerous goods 0.500 (0.80).
3. PASSED: skill alone on the return action 0.356. Dangerous goods "within 5 points" holds only because neither moved.
4. PASSED: on the return action the skill fitted without K scores 0.567 beside K, 22 points under knowledge-then-skill
   and under K alone (0.644). Not on customs (0.946 against 0.929), where the fact was half readable without K.
5. PASSED: the four fact questions and the routing give the same answers as under K alone (0 changed); airline dev,
   siblings and fresh families change at most 0.8 points more answers than the erased control.
6. PASSED: 23.8 minutes.
Knowledge then skill against K alone: return +14.4 points [+7.8, +21.1], customs +42.9 [+30.4, +55.4]; against the
skill alone +43.3 [+32.2, +53.3] and +33.9 [+21.4, +48.2]. Calibration error on the return action 0.084 (K 0.246).
The dangerous-goods skill did not fire on the second question wording at all (0 of 100 answers changed, also on
fitted subjects), although its vectors by hand reach 1.000 and the fact is readable: the detector was fitted on one
question wording, the limit H81 found (a graft fitted on one prompt format is bound to it). Return and customs
carried to their second wording only in part (fitted subjects 0.889 and 0.712). Next: several question wordings in
the skill's fit, as the harness does for a skill with `[graft] questions`.
H116 result (h116_scout.log, runs/multidogo-airline-2ea22c386581/scout.json; about 12 minutes with the model load,
peak 4.6 GB; untouched 0.547 on the 150 held rows).
One-step push: 0.553 to 0.560 at blocks 0 to 8, 0.573 / 0.587 / 0.587 at 10 / 11 / 12, 0.653 / 0.707 / 0.653 at
13 / 14 / 15, 0.627 at 16 and 17, 0.560 at 18, then under untouched (0.473 to 0.120 at blocks 19 to 23).
Label read by a linear probe: 0.42 to 0.44 at blocks 0 to 3, rising to 0.770 at 10, 0.773 at 12, 0.800 at 13,
0.788 at 14, 0.72 to 0.73 at 15 to 17, 0.59 to 0.63 at 19 to 23.
1. FAILED: block 12 (0.587) is above block 8 (0.560) but under block 16 (0.627); the fitted vectors of H106 put 12
   far above both (0.957 against 0.820 and 0.797).
2. Half: a floor at all three blocks (PASSED); at block 12 only 4 points above untouched, not 10 (FAILED).
3. PASSED: the best block is 14.
4. FAILED: the probe does separate blocks 8 to 16 (0.670 to 0.800), more clearly than the push.
5. PASSED: blocks 19 to 23 push worse than block 12, and worse than doing nothing.
6. PASSED.
By the rule: the one-step push does not track the fitted one on this model (a single mean gradient at the cap is too
weak a vector: +4 points where the fitted one gives +41), so the scout does not choose the blocks of a round. It
stays as a rough map with that written on it: it shows where a push stops working (after block 18) and where the
label becomes readable (from block 10). Whether 13 to 15 beat 12 with fitted vectors is not known; H115 fits 14.
Second cheap signal, measured since (H117c, H117d): an offline number is only as good as the rows it reads. The
offline pick of H117c had the best offline numbers and broke a question, because no offline row held the question's
own words. With those rows in (H117d) the offline pick held up as weights.

## H117f (2026-11-26, written before any pass): the skill fitted on several question wordings
H117e's skill graft did not carry to a second question wording (dangerous goods: no answer changed). Same K, same
option vectors (reused), same subject split, same slots rule. New: each decision gets four fit questions with their
own sentences, each also after two of the area's other sentences (kb.py, use wordings 0, 2, 3, 4), and a fresh held
wording (5) that nothing has looked at. Wording 1 was looked at in H117e; it is reported as a second look.
Arms: K; K then S; K with the skill neurons erased.
Predictions, on subjects no fit saw, fresh wording:
1. Dangerous-goods label at least 0.80 (H117e: 0.500).
2. Return action at least 0.85; customs declaration at least 0.90.
3. The fact questions and the routing change at most 1% of answers against K; airline dev, siblings and fresh
   families at most 3 points more than the erased control.
4. Under 15 minutes.

## H117g (2026-11-26, written before any pass): the fact graft as the facts grow, and changing one that is in use
`h117g_grow.py`. Block 4, H117d's rows and silent rows from disk. New facts: up to 1,000 more made-up products, each
with a desk and a return rule (2 facts), six fit sentences and four held ones. Offline first (no model answers), then
one scoring pass.
Grid, each fitted from scratch, 1,500 steps, "each unit silent": 222 / 722 / 1,222 / 2,222 facts at 64 and 128 neurons,
and 2,222 facts at 256.
Then, starting from the 722-fact graft of 64 neurons, the next 250 products arrive:
  grow: 64 more neurons learn only what is missing, the first 64 stay as they are (`have`);
  update: the same 64 neurons, started from their weights, 1,000 steps on all rows (`start`);
  beside: 128 neurons from scratch on all 1,222 facts (the grid cell).
Change: 30 of the 722 facts' products move to another desk; update from the graft, 500 steps. Remove: 30 products'
facts are taken out (their rows become rows to stay silent on); update, 500 steps.
Predictions (recall = share of held sentences where the write is within 0.3 of the fact's vector):
1. 64 neurons: recall at least 0.95 at 222 facts, under 0.85 at 1,222, under 0.65 at 2,222.
2. 128 neurons hold 1,222 facts at 0.90 or more; 256 neurons hold 2,222 at 0.90 or more.
3. At a fixed neuron count, the share of unseen names written on at least doubles from 222 to 2,222 facts.
4. Grow: the new facts at 0.90 or more, the old facts within 2 points of before; not worse than the 128-neuron
   from-scratch graft by more than 3 points on either.
5. Update on the same 64 neurons: worse than grow on the new facts by at least 5 points (it is out of room).
6. Change: the 30 moved facts at 0.90 or more for the new desk, the other facts within 2 points. Remove: the write
   on 90% of the removed products' held sentences falls under a tenth of a vector, the other facts within 2 points.
7. As weights, the largest graft with offline recall of 0.90 or more: desk question on the new products at least 0.90
   and on the first 90 at least 0.93; names nothing is written about at most 15% of answers changed; fresh families
   and siblings at most 3 points more than the erased control. The grown graft (64 + 64) within 3 points of the
   128-neuron one on both desk sets.
8. Under 25 minutes.
H117f result (h117f.json, h117f.log; 636 s, fit 31 s). K / K then S / K with the skill neurons erased, subjects no
fit saw:
return action: fresh wording 0.656 / 0.933 / 0.656; H117e's wording 0.644 / 0.833 / 0.656 (H117e's skill: 0.789).
customs declaration: fresh wording 0.500 / 0.661 / 0.500; H117e's wording 0.500 / 0.911 / 0.500 (H117e: 0.929).
dangerous-goods label: fresh wording 0.500 / 0.923 / 0.500; H117e's wording 0.500 / 0.538 / 0.500 (H117e: 0.500).
1. PASSED: dangerous goods 0.923 on the fresh wording, +42.3 points [+26.9, +57.7] over K.
2. Half: return action 0.933 (PASSED), customs 0.661 (FAILED; 84% of answers change and a third land wrong, on fitted
   countries as well: 0.635, so it is the wording and not the country).
3. PASSED: no answer changed on the four fact questions or the routing decision; airline dev 0.5% and fresh families
   0.5% of answers changed against K, siblings 0.8% and 0%, none against the erased control beyond 0.8%.
4. PASSED: 10.6 minutes.
Not predicted: calibration error on the return action 0.056 (K 0.276). Each decision still has one held wording it
does not carry to (customs: the fresh one; dangerous goods: H117e's, 0.538, where it was not a fit wording). Four
wordings fix the one-wording binding on four of six (decision, held wording) pairs, not on all. Next: how the held
wording's score grows with the number of fit wordings, measured offline (leave one wording out), before another
scoring pass.

## H117h (2026-11-26, written before any pass): how many question wordings a skill graft needs, measured offline
H117e's by-hand look gave 1.000 on the held wording for all three decisions, so the option vectors carry to a new
wording and the part that does not is the detector (the graft's neurons). `h117h_wordings.py`, K in the model, block
12, same vectors, 64 neurons, 1,000 steps. No scoring pass: the offline number is "the graft writes the right option's
vector at half strength or more at the answer", on subjects no fit saw.
a. The offline number for H117f's graft on its six (decision, held wording) pairs, beside what H117f scored.
b. Leave one wording out: for each of the six wordings as the held one, fits on 1, 2, 3 and 5 of the others.
c. With 5 fit wordings: jitter 0.1 on the fit rows.
d. By hand on wording 5 (the fresh one), as H117e did on wording 1.
Predictions:
1. (a) The offline number is within 10 points of the scored accuracy on at least 5 of the 6 pairs: it can stand in
   for a scoring pass.
2. (b) Mean over the 18 (decision, held wording) cells: at most 0.65 with 1 fit wording, at least 0.85 with 5.
3. (b) With 5 fit wordings the worst cell is still under 0.70 (some wording is not carried to).
4. (c) Jitter raises the worst cell by at least 10 points.
5. (d) By hand at least 0.95 on all three decisions.
6. Under 12 minutes.
If 1 fails, the offline number cannot replace scoring for skills, and (b) is read as a ranking only.

H117g result (h117g.json, h117g.log; 1,527 s, peak resident 4.4 GB). Offline, held sentences: first 222 facts / new
facts / unseen names written on.
64 neurons: 222 facts 0.974 / - / 0.176; 722: 0.965 / 0.895 / 0.596; 1,222: 0.951 / 0.830 / 0.815; 2,222: 0.928 /
0.670 / 0.962. 128 neurons: 0.987 / - / 0.075; 0.981 / 0.958 / 0.632; 0.978 / 0.919 / 0.871; 0.966 / 0.839 / 0.938.
256 neurons, 2,222 facts: 0.982 / 0.936 / 0.969. Fits 22 to 78 s.
1. Two of three: 0.974 at 222 (PASSED), new facts 0.830 at 1,222 (PASSED), 0.670 at 2,222 (FAILED, predicted under 0.65).
2. PASSED: 128 neurons hold 1,222 facts (0.919 new, 0.978 first); 256 hold 2,222 (0.936, 0.982).
3. PASSED, and far beyond a doubling: unseen names written on go from 0.176 to 0.962 at 64 neurons, 0.075 to 0.938 at
   128. Held real prompts written on beside the subject reach 1.000 from 1,222 facts on.
4. FAILED: grown graft (64 + 64) new facts 0.842 (predicted 0.90; 128 from scratch 0.919); the first 222 facts kept
   (0.965 -> 0.959, PASSED).
5. PASSED: the update on the same 64 neurons gives 0.416 on the new facts and loses the old ones (0.751); it is worse
   than 64 neurons from scratch on the same facts (0.951 / 0.830).
6. Half: 30 facts moved to another desk: 0.842 at the new desk (FAILED, predicted 0.90), 0.000 at the old one, the
   other facts 0.907 (before 0.895), first 222 0.967. 30 facts removed: 91.7% of their held sentences fall under a
   tenth of a vector (before: none), the others 0.901 and 0.963 (PASSED).
7. FAILED on what it costs. 2,222 facts in 256 neurons as weights (120 rows a set): desk on the first 90 products
   0.975, on new products 0.875 and 0.875 (predicted 0.90), return rule on new products 0.967, EU 1.000 (untouched
   0.108 / 0.167 / 0.200 / 0.317 / 0.575). Answers changed: names nothing is written about 47.8% (erased control
   8.3%; predicted at most 15%), fresh families 10.0% (3.0%), sibling 1 12.1% (4.8%), sibling 2 5.3% (4.0%), airline
   dev 3.5% (1.0%); no accuracy interval on those four sets excludes zero. Grown against 128 from scratch: first 90
   products 0.917 against 0.967, new products 0.850 against 0.892 (FAILED the 3-point line).
8. FAILED by half a minute (25.5 minutes; scoring five arms was 15 of them).
Reading: room is not the limit (about 9 facts a neuron at 0.94), specificity is. As facts of one kind grow, the graft
stops telling a written name from a look-alike and writes on nearly all of them, and other tasks' answers change three
times as often as under the control. Not separated yet: the grid used 1,500 steps and 2,200 silent names where H117d
used 3,000 and 3,200 (222 facts, 64 neurons: 0.176 here, 0.038 there), and the two 500-step updates lowered the leak
(0.596 -> 0.478 and 0.431), so part of it is fit budget. Next, offline only: 2,222 facts with 3,000 steps, and with the
look-alike names as their own share of the silent loss.
H117h result (h117h.json, h117h.log; 480 s, 30 fits in 264 s).
1. FAILED: offline beside scored, H117f's graft: return 0.989 / 0.933 and 0.689 / 0.833; customs 0.500 / 0.661 and
   0.643 / 0.911; dangerous goods 0.731 / 0.923 and 0.788 / 0.538. Within 10 points on 1 of 6 pairs, and the order is
   not the same either. "Writes the right vector at half strength" does not stand in for a scoring pass on a skill.
2. Half: mean over the 18 cells 0.411 with 1 fit wording (PASSED), 0.642 with 2, 0.722 with 3, 0.817 with 5 (FAILED,
   predicted 0.85).
3. PASSED: with 5 fit wordings the worst cell is 0.500 (dangerous goods, wording 1).
4. FAILED: jitter leaves the worst cell at 0.500. It raises the mean to 0.877 and the return action to 0.867 or more
   on all six held wordings.
5. PASSED: by hand 1.000 on all three decisions on wording 5.
6. PASSED: 8 minutes.
By the rule, (b) is a ranking only: more fit wordings and jitter both point up and the curve has not flattened at 5,
but the offline number cannot say what a graft will score. Dangerous goods on wording 1 stays at chance in every fit.
Unchecked guess at why: the battery fact itself is only known in some wordings (fact question 0.925 on the four audit
wordings, h117_gaps.json; 0.550 on the two held ones, h117d.json), and K writes no battery facts.
Checked since with `wisetrim-lab audit` (audit_run.log, six wordings, 600 rows): battery closed book 0.858, with the
note 1.000, weakest wording 0.520, 26 of 50 product types right on every probe. The first audit's "known" was
wrong: four wordings were too few. Whether writing the battery facts fixes the decision is still untested.

## H117i (2026-11-26, written before any fit): is the look-alike leak at 2,222 facts a matter of fit budget?
`SPEC=1 h117g_grow.py`, offline only, inputs from disk. 2,222 facts in 256 neurons: (a) 1,500 steps as in the grid
(0.969 of unseen names written on); (b) 3,000 steps; (c) 3,000 steps with the 2,200 look-alike names as a quarter of
the silent loss; (d) 3,000 steps, the names half of the silent loss, silence 30. Reference: 222 facts in 64 neurons at
3,000 steps with these silent rows (H117d, 3,200 names: 0.038). New in the offline numbers: the share of unseen names
written on at half a vector or more (a tenth is a strict line that says nothing once it is at 0.97).
Predictions:
1. The reference comes out at 0.08 or less: at 222 facts the grid's 0.176 was fit budget.
2. (b) still writes on 0.80 or more of the unseen names: at 2,222 facts steps are not the cause.
3. (c) under 0.50 with new facts at 0.85 or more.
4. (d) under 0.30, with new facts under 0.85 (silence is bought with recall).
If 3 and 4 both fail, a fact graft at one block cannot tell 1,000 written names from their look-alikes, however it is
weighted: the routes left are a second block, a key deeper in the name, or fewer facts of one kind per graft.
H117i result (h117i.json, h117i.log; 510 s; the look-alike names are 7.3% of the 60,172 silent rows as they stand).
First 222 facts / new facts / unseen names written on at a tenth / at a half:
222 facts, 64 neurons, 3,000 steps: 0.982 / - / 0.104 / 0.000.
2,222 facts, 256 neurons: 1,500 steps 0.982 / 0.936 / 0.969 / 0.168; 3,000 steps 0.982 / 0.955 / 0.939 / 0.125;
names a quarter of the silent loss 0.047 / 0.000 / 0.489 / 0.090; names half, silence 30: 0.638 / 0.120 / 0.561 / 0.100.
1. FAILED by 2 points: 0.104 (predicted 0.08 or less; the grid's 1,500 steps gave 0.176, H117d's 3,200 names 0.038).
2. PASSED: 3,000 steps leave 0.939 of unseen names written on. Steps are not the cause at this size.
3. FAILED: with the names a quarter of the silent loss the graft stops writing the facts at all (0.000).
4. FAILED: 0.561, and the facts are gone (0.120).
By the rule: weighting does not buy silence on look-alikes at 2,222 facts; it only trades the facts away.
Checked without the model (h117i_dist.py, block-4 inputs, distances as a share of the input's length): a written
name in another sentence is 0.32 away (0.26 to 0.41), its nearest look-alike 0.70 (0.56 to 0.88), and for none of the
1,000 products is a look-alike closer than the name's own other sentences. So the names can be told apart at this
position; 256 fitted units do not do it.

## H117i-b (2026-11-26, written before the fit): does it take more units?
`SPEC=2 h117g_grow.py`: 2,222 facts in 1,024 neurons, 3,000 steps, offline. Prediction: unseen names written on at a
tenth under 0.60 (256 neurons: 0.939), new facts at 0.95 or more. If it stays over 0.85, the count of units is not the
lever either and the next variant is one unit per fact built as a nearest-key lookup, not a fitted detector.
H117i-b result (h117ib.json, h117ib.log; fit 419 s): 2,222 facts in 1,024 neurons: first 222 facts 0.975, new facts
0.968, unseen names written on 0.914 at a tenth and 0.182 at a half. FAILED (predicted under 0.60): four times the
units do not buy silence on look-alikes. By the rule the next variant is a lookup, not a fitted detector.

## H117k (2026-11-26, written before any number): one name, one key, built by hand
`SPEC=3 h117g_grow.py`, offline, no fit. Per written subject a key: the mean direction of its MLP input over its fit
sentences. Two units per subject of the MLP's own form: both gate on (key . x) minus a threshold carried by the
inputs' shared mean direction, one shifted, so that their difference is a step that writes the subject's fact vector
once and nothing below the threshold. The threshold is the similarity that 95% (and 98%) of fit rows reach against a
key made of their other sentences. 1,132 subjects, 2,264 units. Same offline numbers as every fact graft here.
Predictions, at the 95% threshold:
1. New facts within 0.3 of their vector on held sentences: 0.85 or more; first 222 facts 0.85 or more.
2. Unseen names written on at a tenth: 0.10 or less (fitted, 256 neurons: 0.939).
3. Held real prompts written on beside the subject: 0.30 or less (fitted: 0.836).
If 1 to 3 hold, a fact graft for many facts should be built as a lookup; what it costs in neurons (two per subject,
where block 4 has none idle) is then the open question, not whether it can be specific.
H117k result (h117k.json; 2 s, no fit). At the 95% threshold (0.918): first 222 facts 0.521, new facts 0.630, unseen
names written on 0.175 at a tenth, held real prompts written on beside the subject 0.042. At 98% (0.862): 0.580 /
0.700 / 0.315 / 0.072.
1. FAILED (0.630 and 0.521, predicted 0.85). 2. FAILED (0.175, predicted 0.10; the fitted graft 0.939).
3. PASSED (0.042; the fitted graft 0.836).
Why recall is low, from the same run: the stand-in for a bias, a * (mean direction . x), runs from 0.678 to 1.252 over
the inputs (5% to 95%), a swing six times the gap it has to cut (own key 0.918 at the 5% mark, silent rows' best key
0.882 at the 99.9% mark). The keys themselves separate: the threshold does not.

## H117k-b (2026-11-26, written before any number): whitened keys, so the threshold has room
Same build, one change: a subject's gate direction is its key divided by the second moment of all inputs and scaled to
read 1 on its own key (the linear-associative-memory key of ROME and MEMIT). Other inputs then read near 0 and the
threshold sits at 0.5, where a 30% swing in the bias stand-in still leaves room. Ridge 0.01 of the mean eigenvalue.
Predictions: as H117k's 1 to 3 (new facts and first 222 facts 0.85 or more; unseen names 0.10 or less; real prompts
0.30 or less).
H117k-b result (h117k.json): FAILED on all three. Ridge 0.01: first 222 facts 0.460, new facts 0.478, unseen names
0.976, real prompts 1.000 (ridge 0.1 the same picture). On the fit rows the whitened keys read as hoped (own key 0.918
at the 5% mark, silent rows' best key 0.221 at 95% and 0.618 at 99.9%); the build around them does not hold. Two
suspects, not separated: a key whitened from six sentences in 1,024 dimensions may not read 1 on a new sentence, and
with a gate this soft every one of the 2,264 units leaks a little on every input, all toward the same few vectors.

## H117k-c (2026-11-26, written before any number): the plain keys of H117k with a bias that follows the input's length
The first build's keys separated and its threshold did not. One change to it: the threshold is carried by a direction
fitted in closed form (ridge regression on all inputs) to read each input's own length, so the gate is
length x (similarity - threshold) on every input. Printed first: how well that direction reads the length, and the
ceiling of any such lookup (held sentences' similarity to their own key against the threshold; unseen names' best key).
Predictions as H117k's 1 to 3, at the 95% threshold. If the ceiling itself is under 0.85 recall, a mean-direction key
from six sentences is not enough and the lookup needs more sentences per name or a key deeper in the model.
H117k-c result (h117k.json; 5 s, no fit; 2,264 units for 1,132 subjects). The fitted direction reads an input's length
to within 2% (0.982 to 1.017). Ceiling: held sentences sit at 0.935 or more of their own key (5% mark), unseen names'
best key is 0.851 at the 95% mark.
At the 95% threshold (0.918): first 222 facts 0.837, new facts 0.962, unseen names written on 0.000, real prompts
written on beside the subject 0.000. 1: half (new facts PASSED, the first 222 FAILED by 1.3 points). 2 and 3: PASSED.
At the 98% threshold (0.862): 0.943 / 0.966 / 0.024 / 0.000. The fitted graft of 256 neurons: 0.982 / 0.955 / 0.939 /
0.836. Offline only so far, and at two units a subject it cannot be pasted over block 4's neurons.

## H117l (2026-11-26, written before any pass): the lookup as real weights, added as new neurons
`LOOKUP=h117k_lookup_len_0.02.pt h117g_grow.py`: block 4's MLP is made 2,264 neurons wider (gate, up and down
matrices get new rows and columns: +7.0M weights, 0.9% of the model); no existing weight changes, so the control is
the untouched model itself. H117g's sets and rows. The model runs in bfloat16 and the build was checked in float32.
Predictions:
1. Desk question: first 90 products 0.90 or more, new products 0.90 or more on both sets; return rule on new products
   0.90 or more; EU 0.95 or more.
2. Names nothing is written about: at most 5% of answers changed (fitted graft: 47.8%, its erased control 8.3%).
3. Airline dev, both siblings, fresh families: at most 1% of answers changed each (fitted: 3.5 to 12.1%).
If 1 fails while offline held, the suspect is bfloat16 in a gate that subtracts two large numbers.
H117l result (h117l.json, h117l.log; 268 s; untouched / lookup as 2,264 new neurons / H117g's fitted graft of 256):
desk, first 90 products 0.108 / 0.983 / 0.975; new products 1 to 500: 0.167 / 0.942 / 0.875; 500 to 1,000: 0.200 /
0.958 / 0.875; return rule, new products 0.317 / 0.975 / 0.967; EU 0.575 / 0.908 / 1.000.
Answers changed against untouched, lookup / fitted: names nothing is written about 5.6% / 47.8%; airline dev, both
siblings and fresh families 0 of 674 rows / 3.5 to 12.1%.
1. Four of five: desk and return PASSED; EU 0.908 FAILED (predicted 0.95; the fitted graft has 1.000).
2. FAILED by 0.6 points: 5.6% (10 of 180 rows; accuracy on that placeholder gold -2.2 points [-4.4, -0.6]).
3. PASSED: no answer changed on any of the four other-task sets.
No bfloat16 problem showed. Reading: for many facts of one kind, a lookup built by hand (one key per name, no gradient
step, 5 s) beats the fitted graft on recall of new facts and leaves other tasks' answers exactly where they were; the
fitted graft is still better on the 35 countries. Open: one fit of nothing, so no seed, but one threshold chosen on
fit rows; the cost is 2 units a subject and a wider block; removal and change are a row deleted or replaced (not
run); free-text answers and the decision model's sealed sets not run; not yet a harness command.

H117m (2026-11-26, a check, no prediction beyond "the same as H117l"): the lookup rebuilt by the harness function
(`wisetrim_lab.lookup.build`, each subject's step and write scaled to its own length) and applied by the harness edit
(`edits.widen`, taken out by `edits.narrow`). Offline (h117m_offline.json): first 222 facts 0.943, new facts 0.966,
unseen names 0.024, real prompts 0.000, as H117k-c. As weights: h117m.json, numbers in the line below.
Harness build / H117l's build: desk first 90 products 0.983 / 0.983; new products 1 to 500: 0.933 / 0.942 (one row of
120); 500 to 1,000: 0.958 / 0.958; return rule 0.975 / 0.975; EU 0.908 / 0.908; names nothing is written about 5.6% /
5.6% of answers changed; airline dev, both siblings, fresh families: none changed in either. The model came back bit
for bit after `edits.narrow`. 320 s.

## H118 (2026-11-26, written before any pass): where is there an ability to unlock? Probe against answer on three domains
Asked by the owner: grafting should also unlock what a decision model already holds and raise accuracy, not only add.
A1 says an edit moves what the model holds: on airline the right intent is readable (0.89) and picked 0.52. Whether the
two sibling domains (fast food, 14 intents; finance, 19 intents) have the same gap was never measured. Script
`cf_iter/h118_gap.py`, WiseTrim export, no weight changed: per domain 120 conversations to fit and 80 other conversations
held (airline: held from dev conversations outside the first 800 rows; siblings: outside the retention dev and sealed
sets), options reordered per row. Measured on the held rows: the model's own answer, one offset per label fitted on the
fit rows, a linear probe on what block 12's MLP sees at the answer position (strength chosen by grouped 3-fold on the
fit rows), a table of words seen in the fit rows, always the commonest label. Intervals over conversations.
Predictions:
1. Airline repeats A1: the model answers 0.45 to 0.58, the probe reads at least 0.85.
2. Both siblings have a gap: the probe is at least 20 points above the model's answer on each, interval clear of zero.
3. Offsets close 40% to 80% of the gap on each domain (airline: about two thirds, H101).
4. On held rows whose words were not in the fit rows the probe is still at least 15 points above the answer on each.
Decision rule: a domain with a gap of 15 points or more gets its own graft by the airline recipe; then all three
grafts go into one model ("several grafts in one model" is listed as not established). A domain where 2 fails is
recorded as "nothing to unlock here by this probe" and gets no graft. This is a first look on rows no earlier
experiment scored; nothing here is sealed.
Also found today by a red-team read of the code (not a prediction): `evalkit.paired` resamples rows, not
conversations, and the "stay-silent rows" and "fresh families" check sets of H81c/H113/H114 are inside the graft's
own stay-silent set. Every interval from H118 on is over conversations (`stats.boot_mean`), and the next regression
look uses `runs/skill/unseen_measure.jsonl` (6 families, none in the stay-silent set).
**H118 result (h118_gap.json, 1,623 s; held rows 665 / 704 / 737, 80 conversations each):**
airline answers 0.501, offsets 0.764, probe 0.901, probe - answer +40.0 [36.7, 43.4]; fast food 0.598, 0.705, 0.766,
+16.8 [12.9, 20.7]; finance 0.483, 0.756, 0.896, +41.2 [37.8, 44.5]. Offsets close 0.658 / 0.636 / 0.661 of the gap.
Rows with words not in the fit: answer 0.244 / 0.465 / 0.298, probe 0.884 / 0.670 / 0.867.
1 HOLDS (0.501, 0.901). 2 FAILS on fast food by size (16.8, under 20), holds on finance. 3 HOLDS on all three.
4 HOLDS (gaps on unseen words 64, 20, 57 points; no interval was computed for this subset, the three differences are
plain subtractions of the two stored means). Decision rule: all three domains pass 15 points. Read with H118b below
before calling any of this "held by the model".

## H118b (2026-11-26, written before any pass; H118's airline and fast-food numbers were already seen): is "readable at block 12" more than "learnable from these labels"?
Raised by two judges of the paper draft: a sentence encoder and a table of train utterances also score well on airline,
so a probe at 0.90 does not by itself show the model holds the intent. Script `cf_iter/h118b_controls.py`, the same
conversations as H118, three readers fitted on the same fit rows: the probe at block 12, the same probe on what block
0's MLP sees (the words before the model has worked on them), and a bag of words and character pieces that never sees
the model (strength chosen the same way). Reported on all held rows and on held rows whose words are not in the fit rows.
Predictions:
1. On each domain the block-12 probe is at least 10 points above the block-0 probe, on all held rows and on rows with
   unseen words, intervals over conversations clear of zero.
2. On rows with unseen words the block-12 probe is at least 5 points above the bag of words on each domain.
3. On all held rows of airline the bag of words is within 5 points of the block-12 probe (the task is easy for any
   reader of the words: 51% of held rows repeat fit-row words).
If 1 and 2 hold: the hidden state at mid-depth carries the intent beyond what the words give a linear reader, and
"the model holds what it does not say" may be written with that meaning. If 2 fails on airline, the paper says
"readable by a trained reader" only and drops "holds".
H118 so far (h118_gap.log): airline answers 0.501, offsets 0.764, probe 0.901 (+40.0 [36.7, 43.4]); fast food 0.598,
0.705, 0.766 (+16.8 [12.9, 20.7]): prediction 2 of H118 FAILS on fast food by size (under 20), the decision rule's
15 is met. Finance not in yet.
**H118b result (h118b.json; airline / fast food / finance, held rows 665 / 704 / 737):**
all held rows: probe at block 0 0.695 / 0.534 / 0.638, bag of words 0.881 / 0.818 / 0.893, probe at block 12 0.901 /
0.766 / 0.896. Block 12 - block 0: +20.6 [17.0, 23.9], +23.2 [19.8, 26.5], +25.8 [22.4, 29.0]. Block 12 - bag of
words: +2.0 [0.2, 3.8], -5.3 [-8.2, -2.4], +0.3 [-1.7, 2.3]. Rows with words not in the fit (328 / 400 / 450): block 12
- block 0 +22.9 [17.8, 27.5], +22.8 [18.2, 27.2], +20.7 [16.7, 24.5]; block 12 - bag of words +2.4 [-0.8, 6.2],
-7.8 [-12.2, -3.1], +0.9 [-2.2, 4.0].
1 HOLDS on all three. 2 FAILS on all three (fast food: the bag of words is ahead). 3 HOLDS (2.0 points).
By the rule above the paper drops "the model holds it": the intent is readable by a trained reader, and a reader of
the words alone does as well. What stays as evidence of ability inside the model is the offsets of H118 (one number
per label, blind to the input, closes about two thirds of the gap).

## H119 (2026-11-26, written before any pass): the airline graft measured again where the audits found the account weak
Script `cf_iter/h119_clean.py`. The 12-format graft of H113 (64 neurons, block 12, 10,000 rows, same slots), refitted
from three seeds on H113's stored table (no fit row passes through the model). Scored from block 12 on: all 2,242 dev
rows (every row's answer kept), 400 dev rows outside the first 800 in the two unseen formats, 300 rows of 6 task
families that were never among the stay-silent rows (`runs/skill/unseen_measure.jsonl`; the script refuses to run if
a row, a conversation or a family of it is in the stay-silent set), both sibling-domain dev sets, each beside the
untouched model and the same neurons erased. Offsets fitted on 1,500 train rows no fit used, for the untouched model
and for the seed-0 graft. Intervals over conversations.
Predictions:
1. All dev rows: the three seeds score 0.83 to 0.87, within 2 points of each other; gain over untouched at least +30
   points with the interval clear of zero.
2. The first 800 dev rows score 1 to 4 points above the rest, for the graft.
3. Offsets alone 0.72 to 0.78 on all dev rows; the graft is at least 6 points above them (interval clear of zero);
   graft plus offsets is above the graft by 0 to 3 points.
4. Families never in the stay-silent rows: each seed changes at most 5% of answers, at most 3 points more than the
   erased control, and its accuracy change has an interval that includes zero.
5. The graft recalls "outofdomain" on under 30% of its rows; mean recall over labels is 3 to 9 points under accuracy.
6. On dev rows whose words are not in train the graft is at least 0.78 and the table of train utterances at most 0.65.
7. Unseen formats on rows 800 to 1,200: each seed gains at least 25 points on each; seeds differ by up to 8 points.
If 4 fails (more than 5% changed, or a loss with an interval below zero) the paper says the graft is not shown to be
silent on unseen task families and the stay-silent rows need more families. Dev has been looked at many times; rows
800 on were used least. Nothing here is sealed.
H119 addition (before any pass): a judge's bag-of-words reader (words and character pieces, logistic regression) scores
0.913 on all dev rows when fitted on all train rows, above the graft, and 0.390 on the 708 far-wording rows written by
other people (CLINC, six shared intents; `novel_dev.jsonl`). H119 therefore also scores those 708 rows (untouched,
erased, three seeds) and a bag of words fitted on the graft's own 10,000 fit rows, on dev and on the far wordings.
8. Far wordings: the untouched model is at least 0.80; each graft seed is within 5 points of it either way; the bag of
   words is under 0.50. On dev the bag of words is above the graft (0.88 to 0.93).
If 8 holds, the graft's case is: the model's own answer is fixed where the task's labels were unusual to it, and its
reading of wordings nobody fitted is kept, where a separate reader of words fails.
**H119 result (h119.json, h119_rows.json, h119_logits.pt; 3,796 s, peak 1.2 GB; dev 2,242 rows, 260 conversations):**
untouched 0.498, same neurons erased 0.498, seeds 0.859 / 0.860 / 0.856 (spread 0.4), seed 0 gain +36.1 [34.3, 37.8].
Offsets alone 0.749; graft over offsets +11.0 [9.4, 12.7]; graft plus offsets over graft +2.5 [1.5, 3.5]. Table of
train utterances 0.800, commonest label 0.320, bag of words on the fit rows 0.906. First 800 rows / the rest, seed 0:
0.863 / 0.857. Words seen in train (61%) / not: graft 0.884 / 0.820, table 0.922 / 0.606, bag of words 0.923 / 0.879,
untouched 0.654 / 0.251. Recall of "outofdomain" 0.245 (untouched 0.000), of "contentonly" 0.912 (untouched 0.033);
mean recall over labels 0.815. Calibration error 0.127 untouched, 0.117 seed 0.
Unseen formats, dev 800 to 1,200: format 5 gains +32.2 [27.7, 36.7] / +33.0 / +29.8; format 6 +26.8 [22.2, 31.2] /
+29.5 / +19.5 [15.5, 23.3]. Families never in the stay-silent rows (300 rows, 6 families): answers changed 0.0% /
0.0% / 0.3%, erased 0.3%, accuracy change 0.0 / 0.0 / -0.3 [-1.2, 0.0]. Sibling domains (124 and 150 rows): changed
5.6% and 1.3% for seed 0, accuracy +2.4 [-0.9, 5.6] and +1.3 [0.0, 3.4]. Far wordings (708): untouched 0.901, erased
0.901, seeds 0.876 / 0.867 / 0.879 = -2.5 [-4.2, -1.0] / -3.4 [-5.4, -1.6] / -2.3 [-4.2, -0.4], bag of words 0.465.
1 HOLDS. 2 FAILS (0.5 points, predicted 1 to 4: the first 800 rows are not easier for this graft). 3 HOLDS. 4 HOLDS.
5 HOLDS (4.4 points under). 6 HOLDS. 7 FAILS: one seed gains 19.5 on format 6 and seeds differ by 10.0 points there.
8 HOLDS by its wording, but every seed loses 2 to 3 points on the far wordings with an interval below zero.
Two readings of the same dev rows differ by up to 0.1 point (0.4991 against 0.498 untouched): 13 rows have two
option logits exactly equal in bfloat16 and the tie breaks by option order in one and by label order in the other.
Not predicted, computed afterwards from the stored logits (paper/make_tables.py): the offsets fitted on train rows,
applied to the far wordings, score 0.713, which is -18.8 [-22.0, -15.7] against the untouched model; the graft is
+16.2 [13.3, 19.4] above them there. Offsets on top of the graft give 0.790 on the far wordings.

## H119b (2026-11-27, written before these numbers were computed; the far-wording offsets number of H119 was already seen): what explains the far-wording result?
A reviewer of the paper draft: the far set differs from the practice rows in three ways at once (who wrote the
messages, which labels occur: six of eleven, and no history), so "offsets and the bag of words break on other people's
wording" may be label mix or the empty history, not wording. Script `cf_iter/h119b_far.py`, no model pass: stored
logits of H119 (`h119_logits.pt`), kept answers (`h119_rows.json`), the graft's fit rows by id (`h113_table.pt`).
Predictions:
1. A bag of words on the message only (no history feature) scores under 0.60 on the far wordings and within 2 points
   of the with-history one on the practice rows: the empty history is not the main cause.
2. Practice rows whose label is one of the six far labels (home wording, far label mix): offsets are at least 5 points
   below the untouched model there (label mix does explain much of the offsets' far loss), the graft is at least 10
   points above the untouched model.
3. On the far wordings most wrong answers of the offsets arm are labels outside the six (over 60% of its errors).
4. Unseen formats 5 and 6: offsets fitted on the standard format gain 15 to 30 points; the weakest graft seed on
   format 6 is not above offsets by an interval clear of zero.
If 2 holds the paper says the offsets' far loss is a change of label mix, and calls the far set "another source",
not "rewordings". Also reported, no prediction: exact binomial upper bounds for the share of changed answers.
**H119b result (h119b.json, no model pass):**
1 HOLDS: bag of words on the message only 0.388 on the far wordings (0.465 with the history feature), 0.908 against
0.906 on the practice rows. The empty history is not the cause.
2 FAILS: on the 1,102 practice rows that carry one of the six far labels the untouched model scores 0.808 and offsets
0.790, -1.7 [-3.3, -0.2], predicted at least 5 below. The graft is +9.7 [7.6, 11.7] / +9.0 / +9.2, predicted at least
10. Label mix alone does not explain the offsets' far loss of 18.8 points.
3 HOLDS: 85.2% of the offsets arm's wrong answers on the far wordings are labels outside the six (untouched 25.7%,
graft seeds 44.3% / 53.2% / 52.3%). If only the six labels may be picked: untouched 0.912, offsets 0.900, graft 0.903.
So the offsets' loss there is: far messages get pushed to the labels the offsets raise, which do not occur in that set.
4 HOLDS: offsets gain +22.8 [17.4, 28.2] on format 5 and +19.5 [14.4, 24.6] on format 6. Graft over offsets: format 5
+9.0 [5.2, 12.5] / +10.0 / +7.2 [3.6, 10.7]; format 6 +7.5 [3.8, 11.0] / +10.2 / 0.0 [-4.9, 4.7].
Changed answers on the never-protected families: 0, 0 and 1 of 300 (exact 97.5% upper bounds 1.2%, 1.2%, 1.8%),
erased control 1 of 300. Fast food 7 / 4 / 4 of 124, finance 2 / 2 / 2 of 150, far wordings 41 / 56 / 53 of 708.
Reading: the far set is "another source", not "rewordings". Caveat: a far message with the gold label of one of six
intents may reasonably look like "content only" or "out of domain" to a model shown all eleven options.
H119b was run a second time on 2026-11-27 with one tie rule for every practice-row number (an exact tie between two
option logits goes to the option shown first, as in the served decision) and with counts kept, after a second
reviewer found four percentages rounded twice. Under that rule: untouched 1,119 of 2,242 (49.9%), seeds 85.9 / 86.0 /
85.7 (spread 0.3), seed 0 gain +36.0 [34.1, 37.6], offsets 74.9, graft over offsets +11.0 [9.4, 12.6]. "Content only"
is 32% of rows and its recall goes 3.5% to 91.2%: 28.1 of the 36 points. Offsets lower mean recall over labels from
64.1% to 60.8%; the graft reaches 81.4%; "get seat info" recall falls 93.9% to 75.8%. Six-label practice rows:
offsets -1.8 [-3.4, -0.3]. Same 400 rows by format: standard 83.8 to 85.0, format 5 78.0 to 81.2, format 6 67.5 to
77.5. Verdicts on predictions 1 to 4 above are unchanged.

## H119c (2026-11-27, written before computing; asked by a reviewer): is the right intent high in the untouched model's ranking?
The paper says the gain from offsets "was in the model's ranking all along". Offsets lower mean recall, so that may be
a prior shift and nothing more. From H119's stored logits, added to `h119b_far.py`: where the gold option ranks among
the eleven for the untouched model on the 2,242 practice rows. Prediction: gold is in the top 2 on at least 75% of rows
and in the top 3 on at least 85% (top 1 is 49.9%). If top 2 is under 65% the sentence is cut. Also reported, no
prediction: answers given, precision and recall per label for the untouched model, offsets, the graft and the bag of words.
**H119c result (h119b.json):** the gold option is the untouched model's top 1 on 1,120 of 2,242 practice rows (ties
counted for the model), top 2 on 1,422 (63.4%), top 3 on 1,600 (71.4%); mean reciprocal rank 0.647. FAILS (75% and 85%
predicted), and top 2 is under 65%: the sentence "that part was in the model's ranking all along" is cut. Offsets are a
shift towards a label that is 32% of rows, not evidence of unused ability. Per label: the untouched model answers
"get seat info" 401 times (31 right, 33 rows carry it), the graft 92 times (25 right); "out of domain" (98 rows):
untouched 0 right, graft 24, bag of words 60. The one answer seed 2 changes on the never-protected families is the same
row the erased control changes (unrel:57:9776:q, D to F): it comes from removing the old neurons.
H119b addition (2026-11-27, asked by the second reviewer, no prediction written): the six-label practice rows weighted
to the far set's label frequencies. Offsets against untouched: -6.5 [-9.2, -3.8] (unweighted -1.8, far set -18.8); the
graft +11.7 [8.6, 15.0]. Label frequencies explain part of the offsets' far loss; about 12 points remain, in which
source, wording, missing context and annotation are not separated.

## H120 (2026-11-27, written before any fit or pass of this entry): the graft memorises its fit rows; a regularised fit should carry further
Seen first (h120_diag.py, offline, stored table and the three H119 grafts): on its own 10,000 fit rows the graft's write
is nearest the right label vector on 97.9 to 98.0% of rows; on practice conversations the grafted model scores 85.7 to
86.0% (h119b.json). A bag of words on the same rows scores 90.6% there. So the fit has about 12 points of gap between
rows it saw and conversations it did not. Nothing in the fit holds it back: no noise, no early stop, full 3,000 steps.
Sweep (h120_sweep.py, offline, no model pass): split the 10,000 fit rows by conversation, 80% to fit, 20% held out;
the other-position inputs follow their rows; the last 400 other-task rows and their positions are held out for silence.
Score = share of held-out-conversation rows whose write is nearest the right label vector. Arms: the H119 recipe; the
same with the stay-silent rows read 8,192 at a step; input noise 0.1, 0.2, 0.4; 1,000 steps; 32 and 128 neurons; noise
0.2 with 128 neurons. One seed each. Choice rule, fixed now: highest held-out score; within 0.5 points the arm closest
to the H119 recipe wins; an arm whose write on held-out silent inputs is more than twice the H119 recipe's is out.
Predictions:
1. The H119 recipe on 80% of conversations: held-out score at least 8 points under its fit-row score, and within 3
   points of the real practice-row accuracy (85.9%), so the offline score is a usable stand-in.
2. At least one arm beats the H119 recipe's held-out score by 2 points or more.
3. The chosen arm, refitted on all 10,000 rows with three seeds and scored through the model exactly as H119 (same
   rows, same neurons, option-order ties): mean practice accuracy at least 2.0 points above 85.9%; first seed's paired
   gain over the H119 first seed has a 95% interval (by conversation) above zero; far set no more than 1.0 point under
   the H119 graft's (87.4% mean); never-protected families at most 1 changed answer of 300 per seed; seed spread at
   most 1.0 point on practice rows.
4. If 3 holds: one look at the sealed sets (test.jsonl 4,278 rows, novel_seal 192, the two sibling seals), both recipes,
   three seeds each. The new recipe's mean is above the H119 recipe's on the sealed airline test, interval above zero
   for the first seed, and not more than 1.0 point under it on the sealed far set.
If 2 fails the graft stays as it is and the paper says the gap is not closed by these regularisers.
**H120 sweep result (h120_sweep.json, 8,044 fit rows, 1,956 rows of 331 held-out conversations; write nearest the right
label vector on fit rows / held-out conversations; write on held-out silent inputs as a share of a label vector):**
H119 recipe 98.6 / 90.1 / 0.0056; silent rows 8,192 a step 98.5 / 89.8 / 0.0057; noise 0.1 96.9 / 91.0; noise 0.2
95.9 / 91.4 / 0.0070; noise 0.4 93.7 / 92.1 / 0.0104; 1,000 steps 94.7 / 91.0; 32 neurons 96.2 / 90.4; 128 neurons
98.4 / 89.2; noise 0.2 with 128 neurons 96.8 / 91.8 / 0.0080.
Prediction 1: first half HOLDS (8.5 points between fit rows and held-out conversations), second half FAILS: the
held-out write score is 90.1, 4.2 points above the grafted model's real 85.9 (3 predicted). So there are two gaps, not
one: fit rows to new conversations (98.6 to 90.1, and 90.1 is where the probe and the bag of words also sit), and a
right write to a right answer (90.1 to 85.9). Prediction 2 HOLDS at its edge (noise 0.4: +2.0). By the rule the
chosen arm is noise 0.4 (the two-change arm is within 0.5; its silent write is 1.9 times the recipe's, under the cap).
**H120 step 2, written before any model pass of this entry (same script with SCORE set):** the 1,956 held-out-conversation
rows scored through the model, grafts fitted on the other 80%. Arms: H119 recipe, noise 0.4, noise 0.8 (the grid's edge
won, so one arm beyond it; it is out if its silent write passes twice the recipe's), each with its write multiplied by
1, 1.5 and 2 (the second gap: a right write that is too weak to change the answer). Predictions:
5. Noise 0.4 at strength 1 is at least 1.5 points above the H119 recipe at strength 1, paired interval by conversation
   above zero.
6. With the H119 recipe, the model is right on 93 to 97% of rows whose write is nearest the right label vector, and
   strength 1.5 raises accuracy by at least 1.5 points.
Choice rule for the confirmation run: the (noise, strength) pair with the highest accuracy here; within 0.5 points the
smaller strength, then the smaller noise. The confirmation (prediction 3) scores the chosen pair and, if its strength
is above 1, the same noise at strength 1 as a second arm; the far-set bound of prediction 3 applies to the chosen pair.
**H120 step 2 result (h120_select.json, 1,956 rows of 331 held-out conversations through the model, first option on a
tie):** untouched 947 right (48.4%); H119 recipe at strength 1 / 1.5 / 2: 1,664 (85.1%) / 1,615 / 1,129; noise 0.4:
1,661 (84.9%) / 1,651 / 1,149; noise 0.8: 1,581 / 1,650 / 1,169. Prediction 5 FAILS: noise 0.4 against the recipe
-0.2 [-1.3, 1.0]. Prediction 6 FAILS twice: the model is right on 1,603 of the 1,763 rows whose write is nearest the
right label vector (90.9%, 93 to 97 predicted), and strength 1.5 loses 2.5 [0.9, 4.1] points; strength 2 breaks the
task (57.7%). By the rule the H119 recipe at strength 1 stays: no confirmation run, prediction 3 and 4 not tested.
What this says: the fit's noise moves the write closer to the label vector on new conversations (90.1 to 92.1) and the
answer does not follow, and a louder write is worse. The loss is between a right write and a right answer, so the
target (the label vectors, 30 rows a label) is the next thing to test, not the fit. Held-out conversations of the fit
rows score 85.1% with the recipe, 0.8 under the practice rows' 85.9%: they are a fair stand-in for choosing.

## H121 (2026-11-27, written before any pass of this entry): are the label vectors the weak link?
From H120: a right write gives a right answer on 90.9% of held-out rows, noise in the fit does not help and a louder
write hurts. On the practice rows the graft's largest errors are "change seat assignment" answered as "get seat info"
(54 rows) and "out of domain" (24 of 98 right), two labels where the untouched model has a strong habit. The label
vectors come from 30 rows a label and all eleven sit at the size cap. Script h121_vectors.py, same 80/20 split of
conversations as H120 (evalkit.held_out_conversations), everything scored on the 1,956 held-out rows through the model:
(a) the true label vector added by hand, per label, with the stored vectors; (b) the H119 recipe's graft with, per
label, how often the write is nearest the right vector and how often the answer is right when it is; (c) new label
vectors from up to 150 rows a label taken from the fit conversations (same passes, same cap), their by-hand score, and
the same graft recipe fitted to them. One seed.
Predictions:
1. By hand, the stored vectors score 94 to 98% overall and under 90% on "change seat assignment" or "out of domain".
2. By hand, the 150-row vectors score at least 1.5 points above the stored ones.
3. The graft fitted to the 150-row vectors scores at least 1.5 points above the H119 recipe (85.1% here), paired
   interval by conversation above zero. If it does, it goes to the confirmation run under H120's predictions 3 and 4.
If 1 fails because every label is at 97% or more by hand, the vectors are fine and the loss is in how exactly the
neurons hit them on new conversations; then the fit's loss is the next test, not the vectors.
H121 amendment, before the run: the smoke pass timed the vector fit at 0.36 s a row a pass, so 150 rows a label for 8
passes would take 72 minutes. Run instead with up to 100 rows a label and 3 passes (about 410 steps of 8 rows; the
stored vectors had 330 steps). Predictions unchanged, read as "100-row vectors".
**H121 result (h121.json, 1,956 held-out-conversation rows, one seed):** by hand the stored vectors score 1,892
(96.7%) and no label is under 95% ("change seat assignment" 95%, "out of domain" 100%); the 100-row vectors 1,887
(96.5%). The H119 recipe's graft 1,656 (84.7%; the same recipe scored 1,664 in H120's run, so two fits of one seed
differ by 0.4 points on this machine); the graft fitted to the 100-row vectors 1,684 (86.1%), +1.4 [0.3, 2.7].
Prediction 1 FAILS in its second half (the vectors are not weak on those two labels). Prediction 2 FAILS (-0.3).
Prediction 3 FAILS at its bar (+1.4 against 1.5 asked; the interval is above zero): by the rule it does not go to the
confirmation run, and it stays a lead. Where the loss is: with the right vector added exactly the model is right on
96.7%; with the graft the write is nearest the right vector on 90.1% of rows (the level a probe and a bag of words
reach from these labels) and the answer is right on 90.9% of those. "Content only": the write is nearest right on 637
of 657 rows and the answer right on 552 of them, against 95% by hand, so a write that points the right way but falls
short of the full vector does not move a label the model almost never picks. Three attacks (noise, strength, more
rows for the vectors), no recipe better than H119's by the bars set beforehand.

## H122 (2026-11-27, written before any pass of this entry): one look at held-out test conversations, H119 recipe as it stands
The paper's first limit is that every number is on practice rows. The run's test split (4,278 rows, 514 conversations)
and sealed far set (novel_seal, 192 CLINC150 messages, none of whose messages are in the far practice set) were never
scored with a graft and no graft choice used them. The harness ledger shows both were opened once before, on
2026-11-09, for other methods (a reader beside the model), so this look is recorded there as a re-look ("exploratory"
in the ledger's terms) and the paper must say so. Half of the test conversations (seed 0 shuffle of sorted
conversation ids, first 257) are scored; the other half stays unopened for a later recipe. Arms: untouched, the three
stored H119 grafts (h119_grafts.pt, no refit), same neurons erased; offline on the same rows: offsets fitted on the
H119 offset rows, the bag of words fitted on the graft's fit rows, the lookup table, the commonest label. Ties: first
option. Script h120_confirm.py with SEAL=1 GRAFTS=h119_grafts.pt, then h122b_seal.py. Predictions:
1. Test half: untouched 45 to 55%; mean of the three grafts 83 to 88%; each seed's gain over untouched has a 95%
   interval (by conversation) above +30 points; seed spread at most 1.0 point; erased within 0.5 points of untouched.
2. Test half: the bag of words is 2 to 7 points above the graft's first seed; offsets score 70 to 80%.
3. Sealed far set: untouched at least 85%; the three grafts' mean is between 6 points under and 1 point over
   untouched; offsets at least 10 points under untouched; the bag of words under 60%.
If 1 holds the paper's headline stands on held-out conversations and "no sealed test" is replaced by what this look is.
If it fails, the paper reports the held-out numbers as the headline and the practice numbers as optimistic.
**H122 result (h122.json, h122b.json; ledger status of the look: "exploratory", a re-look, as expected):**
Test, half A (2,180 rows, 257 conversations): untouched 1,121 (51.4%); grafts 1,875 / 1,867 / 1,867 (86.0, 85.6,
85.6; mean 85.8, spread 0.4); gains +34.6 [32.7, 36.4], +34.2 [32.4, 36.1], +34.2 [32.5, 36.1]; erased 1,122 (0.0
[-0.1, 0.2]); offsets 1,635 (75.0%); bag of words 1,961 (90.0%), +3.9 [2.6, 5.3] over the first seed; lookup table
80.4%; commonest label 31.3%. Sealed far set (192 messages): untouched 171 (89.1%); grafts 163 / 162 / 164 (mean
84.9%; -4.2 [-7.8, -1.0], -4.7 [-8.3, -1.6], -3.6 [-6.8, -1.0]); erased 171; offsets 139 (72.4%, -16.7 [-22.4,
-11.5]); bag of words 90 (46.9%). Predictions 1, 2 and 3 all HOLD. The practice-row picture repeats on conversations
no graft choice used: +34 points at home, a bag of words 4 points ahead there, 4 points lost away where offsets lose
17 and the bag of words 42. The other 257 test conversations stay unopened.
H120 note (2026-11-27, from the fourth review): prediction 2's gain is 39 of 1,956 rows, 1.994 points, against "2
points or more". It holds at one decimal and fails unrounded; the paper's tally says so (twelve failed, thirteen
by the stricter reading). H121's own run gives 1,766 rows with the write nearest right and 1,601 right answers among
them (90.3% and 90.7%); the 90.1% and 90.9% in the H121 result text are H120's fit of the same recipe.
H121 correction (2026-11-27, from the fifth review, Gemini 4 Neon): "two fits of one seed differ by 0.4 points" above
is wrong. H120's fit left 400 other-task rows and their 1,600 other-position inputs out of the stay-silent set
(`h120_sweep.py`, `Xp[:cut]`, `Xpo[:4 * cut]`); H121's fit used all of them (`h121_vectors.py`). 1,664 against 1,656
is two different stay-silent sets, not refit noise, and refit noise was not measured here. The +1.4 [0.3, 2.7] stands:
both of H121's grafts were fitted with the same stay-silent set. Every changed arm of H120's sweep also drew 8,192
stay-silent inputs a step; that alone moved the held-out write score from 90.1% to 89.8% (`h120_sweep.json`).

## H123 (2026-11-27, written before any fit or pass of this entry): keep the write inside the label vectors' span

Why: the fifth reviewer's idea. H120/H121 left two losses: the write points at the right label on about 90% of
held-out rows, and where it does the model follows on 90.9% against 96.7% with the exact vector by hand. A squared
loss in 1,024 dimensions lets error go into the 1,013 directions outside the 11 label vectors, and a louder write
(H120) made things worse. If that outside part is what the model trips on, a write held inside the span should
convert better and should bear being louder.

Arms (`h120_sweep.py`, the same split: fit on 8,044 rows of four fifths of the training conversations, scored on the
1,956 rows of the other 331; the same stay-silent set as H120's sweep; seed 0; strengths 1 and 1.5):
- H119 recipe, refitted in this run (the base).
- "projected": that same fit with its 64 output columns projected onto the span of the 11 label vectors. No refit.
- "span": 64 neurons whose output columns are sums of the label vectors (an 11 x 64 table of weights), the same
  squared loss, 8,192 stay-silent inputs a step.
- "span + cross-entropy 0.3" and "span + cross-entropy 1": the same plus a cross-entropy on the 11 label weights
  (times 5) of each task row, which leans on the rows the write gets wrong.
Control: the base arm in the same run, and the write on held-out stay-silent inputs for every arm.

Predictions:
1. Projected, strength 1: within 1 point of the base (the outside part is small at strength 1).
2. Projected, strength 1.5: loses under 1.5 points against the base at strength 1 (the base lost 2.5 at 1.5 in H120).
3. Span, squared loss only: held-out write score within 1 point of the base's; answers within 1 point of the base.
4. Bar for a gain: any span arm at any strength 1.5 points or more over the base at strength 1, interval clear of 0.
   My guess is that none clears it and the best is under 1 point up: the write is right on only about 90% of rows and
   that does not change.
5. The share of right-pointing writes the model follows (base 90.9% in H120) rises to 93% or more for the best span
   arm at strength 1.
If an arm clears the bar: second fit, then the dev rows with the full regression check, before any word in the paper.
If none does: a fourth failed attempt, one sentence in the paper, and the tally goes up.
H123 note (2026-11-27): the first run was cut off by a server restart after three scoring passes and restarted with
nothing changed. Seen before the restart: the five offline write scores, and base 85.07% / 82.57% (strength 1 / 1.5),
projected 85.02% at strength 1. No arm, bar or prediction was changed after seeing them.
**H123 result (h123.json, h123.log; 1,956 held-out-conversation rows, 331 conversations, one fit each).** Right answers,
against the base (H119 recipe refitted in this run, 1,664, 85.1%) [95%, by conversation]:
projected: 1,663 (-0.1 [-0.2, 0.0]) at strength 1; 1,613 (-2.6) at 1.5 (the base at 1.5: 1,615, -2.5).
span, squared loss: 1,629 (-1.8 [-3.0, -0.7]); 1,642 (-1.1 [-2.9, 0.6]) at 1.5. Held-out write score 91.2% (base 90.1%).
span + cross-entropy 0.3: 1,669 (+0.3 [-0.9, 1.4]); 1,564 at 1.5. span + cross-entropy 1: 1,670 (+0.3 [-0.9, 1.5]); 1,470 at 1.5.
Write on held-out stay-silent inputs, share of a label vector: base 0.006, span arms 0.011 to 0.013.
Share of right-pointing writes the model follows: base 1,603 of 1,763 (90.9%); span 1,585 of 1,784 (88.8%);
span + cross-entropy 0.3 1,612 of 1,765 (91.3%); span + cross-entropy 1 1,615 of 1,755 (92.0%).
1 HOLDS (-0.1). 2 FAILS (the projected write at 1.5 loses 2.6, as the unprojected one does). 3 FAILS (write score
1.1 points over the base, answers 1.8 under). 4: no arm clears the bar; the guess holds (best +0.3). 5 FAILS (92.0%).
Reading: what the write puts outside the label vectors' span is not what costs points (projecting it away changes one
answer in 1,956), and a louder write hurts inside the span too. A fourth attempt that did not clear its bar.

## H124 (2026-11-27, written before any fit or pass of this entry): a second graft at block 16 on top of the H119 graft
Asked by the owner: a bag of words beats the graft at home (90.6% against 85.9% on the practice rows); push the method.
Four attempts inside block 12 did not clear their bars (H120 noise and strength, H121 vectors, H123 span). What is left
from the record is H114's lead: with a 32-neuron graft in block 12, a second 32-neuron graft at block 16, fitted on the
model that carries the first, scored 88.25% against 86.25% for 64 neurons in one block (400 rows, interval held zero),
with half the calibration error. That run was small (3,000 fit rows, 32 + 32 neurons, 400 dev rows) and was never
repeated. H121 says where the single graft loses: a right write that falls short of the full vector does not move the
answer (right on 90.9% of rows where the write points right, 96.7% by hand). A later block that reads the first write
can finish it.
Recipe, fixed now, no choice left to make: the stored H119 graft of seed 0 stays in block 12 (64 neurons, all 10,000
fit rows). With it in the model: new label vectors at block 16 (same 30 rows a label, 8 passes, cap 0.6), block-16 MLP
inputs for the same 10,000 fit rows and the same stay-silent rows, 64 neurons over block 16's least-used, lam 10, 3,000
steps, three fit seeds for the second graft. Script h124_two.py. Scored exactly as H119 (same rows, first option on a
tie; the untouched model and the single graft are read from H119's stored logits, checked by rescoring the single graft
on the far set). Controls: the single graft with block 16's 64 neurons erased; 128 neurons in block 12 (the same number
of neurons in one block). The bag of words is the one of H119, trained on the same 10,000 rows.
Predictions:
1. With the H119 graft in, the right block-16 vector added by hand scores at least 3 points above the grafted model on
   the 300 held rows.
2. On all 2,242 practice rows the two-block graft (seed 0) is at least 1.5 points above the single graft, paired 95%
   interval by conversation above zero, and all three second-graft seeds are above the single graft.
3. The mean of the three seeds is within 3.0 points of the bag of words (the single graft is 4.7 under). I do not
   predict that it passes the bag of words.
4. Far set (708 CLINC messages): the two-block graft (seed 0) is no more than 1.0 point under the single graft.
5. Families never among the stay-silent rows: at most 2 of 300 answers changed against the untouched model.
6. 128 neurons in block 12 score within 1.0 point of the single 64-neuron graft: the gain is the second block.
7. Calibration error on the practice rows is below the single graft's.
Rule: if 2, 4 and 5 hold, the two-block graft is scored once on the unopened half of the test split (257 conversations),
with its own predictions written first. If 2 fails, the single graft stays and the paper says so.

## H125 (2026-11-27, written before any pass of this entry): the H119 recipe, unchanged, on a public checkpoint
Asked by the owner after the paper review: every result is on one internal model, so nobody can rerun it. The same
script (h119_clean.py with MODEL and STEM set, table built by evalkit.table) on the public base model of the same
architecture, Qwen/Qwen3.5-0.8B at revision 2fc06364715b967f1860aea9cf38778875588b17: same 10,000 fit rows in 12 prompt
formats, same 30 rows a label for the vectors, same stay-silent rows, block 12, 64 neurons, lam 10, 3,000 steps, three
fit seeds, the same scored sets. Nothing is tuned for this model: block, cap, neuron count and steps are the internal
model's. The base model was not built to answer with one option letter, so its untouched score is unknown to me.
Predictions:
1. Untouched, the public model is under 60% on the 2,242 practice rows.
2. The graft (seed 0) gains at least 20 points on the practice rows, interval by conversation above zero; the three
   seeds are within 2 points of each other.
3. The same neurons erased stay within 1 point of the untouched model on every set.
4. Far set: the graft is no more than 5 points under the untouched model.
5. Families never among the stay-silent rows: at most 3 of 300 answers changed, per seed.
6. On the practice rows the graft is at least 5 points above label offsets fitted on 1,500 train rows.
The bag of words never sees the model, so its numbers are H119's (90.6% and 46.5%). If 2 fails the paper says the
recipe did not carry to the public checkpoint as it stands, with the numbers.

**H125 result (h125.json, h125b.json, h125.log; 6,960 s, peak 3.0 GB; run on the harness as it was committed on 2026-11-27):**
By hand the label vectors score 99.7% on 300 held rows. Practice rows (2,242): untouched 494 (22.0%), same neurons
erased 490 (21.9%), graft 1,691 / 1,685 / 1,665 (75.4 / 75.2 / 74.3%), seed 0 +53.4 [50.9, 56.0]; label offsets 627
(28.0%), graft over offsets +47.5 [44.8, 50.0]; table of train messages 1,793 (80.0%), above the graft; bag of words
2,031 (90.6%). Mean recall over labels 22.9% untouched, 58.1% graft. Unseen formats (400 rows): 15.3% to 63.0 / 57.5 /
61.0% and 18.3% to 66.5 / 66.0 / 66.0%. Far set (708): untouched 240 (33.9%), graft 235 / 219 / 261 (33.2 / 30.9 /
36.9%; -0.7 [-4.8, 3.4], -3.0, +3.0), with 468 / 457 / 450 answers changed (66%, erased 27) and calibration error 0.12
to 0.56; offsets 155 (21.9%); bag of words 329 (46.5%), 12.6 points [7.6, 17.7] above the untouched model and above the
graft. Families never among the stay-silent rows: 8 / 7 / 8 of 300 answers changed, erased 4. Sibling domains: 19 to 20
of 124 and 17 to 24 of 150 answers changed (erased 2 and 2).
1. HOLDS (22.0%). 2. HOLDS (+53.4, seeds within 1.1 points). 3. HOLDS (erased within 0.8 points on every set).
4. HOLDS by its letter (-3.0 at worst), but two thirds of far answers change and the graft is confidently wrong there:
no gain away from home. 5. FAILS (7 to 8 of 300, erased 4). 6. HOLDS (+47.5).
What it says: on a model that cannot do the task the recipe still writes the skill at home, 53 points from 196,608
weights with nothing tuned, but it is the weaker result: a lookup table of the training messages beats it at home, the
bag of words beats it at home and away, and off-task answers move more than on the internal model. The internal
model's far-set result (small loss where the bag of words breaks) rests on that model already being right there.

## H126 (2026-11-27, written before any pass of this entry): a LoRA of the graft's size in the graft's place
The owner allowed one training run, for comparison only (the method stays training-free). The paper's first open
question from every reviewer: what does a LoRA do with the same rows? Setup, fixed now, one run, no tuning: low-rank
updates of rank 14 on the three matrices of block 12's MLP (193,536 trained weights against the graft's 196,608), on
the internal model, trained with Adam (learning rate 1e-3, cosine to zero, B started at zero) on the option-letter
cross-entropy of the graft's own 10,000 fit rows in their 12 prompt formats, one pass in steps of 8 rows. No stay-silent
rows: a plain LoRA has no such term, and that is the comparison. Scored exactly as H119 and H124 on the same rows
(script h126_lora.py; the untouched model and the graft come from H119's stored logits).
Predictions:
1. Practice rows: the LoRA is above the graft (85.9%), by at least 2 points, and within 2 points of the bag of words
   (90.6%) or above it. Gradient descent through the model on the answer is the stronger fit at home.
2. Far set: the LoRA loses more than the graft's 2.5 points against the untouched model.
3. Families never among the stay-silent rows: the LoRA changes more answers than the graft (0 of 300); I expect 3 or
   more. Sibling domains: more answers changed than the graft's 5.6% and 1.3%.
4. Unseen prompt formats (rows 800 to 1,200): the LoRA is not below the graft on either.
If 1 fails with the LoRA under the graft, the run is under-trained for a baseline and the paper says so instead of
claiming a win.

## H127 diagnostic (2026-11-27, offline, no prediction written first; h127_ceiling.py, h127_ceiling.json)
Seen while H124 ran. On H120's split (8,044 fit rows, 1,956 rows of 331 held-out conversations), from block 12's stored
MLP inputs at the answer position: a linear probe reads the label on 90.8% of held-out rows (1,777 of 1,956; C 0.1; 90.3% and 89.4% at
C 1 and 10), a 256-unit MLP probe on 90.4%, and the bag of words on the same rows scores 91.5%. The graft's write is
nearest the right label vector on 90.1% of these rows (H120). So no reader of block 12's state at the answer position
beats the bag of words here, and the graft's detector is at that level already. What the graft still loses at home is
the step from a right write to a right answer (90.9% of such rows, H120), not the reading.
**H124 result (h124.json, h124.log, h124_rows.json; 6,689 s, peak 3.7 GB; the single graft rescored on the far set gave
0 of 708 answers different from H119's stored ones, so the stored logits stand in for it):**
Practice rows (2,242): untouched 49.9%, single graft 1,925 (85.9%), two blocks 1,973 / 1,981 / 1,979 (88.0 / 88.4 /
88.3%, mean 88.2%), seed 0 against the single graft +2.1 [1.2, 3.2]; block-16 neurons erased 1,926; 128 neurons at
block 12 1,913 (-0.5 [-1.4, 0.4]); bag of words 2,031 (90.6%), ahead of the two-block graft by 2.6 [1.3, 3.9] (single:
4.7 [3.4, 6.1]). Calibration error 0.117 single, 0.054 two blocks. Far set (708): untouched 90.1%, single 87.6%, two
blocks 82.8 / 84.9 / 83.1%, against the single graft -4.8 [-6.6, -3.1], -2.7, -4.5; erased 87.4%; 128 neurons 87.1%.
Unseen formats (400 rows each, seed 0): format 5 75.3% against 80.5% single (-5.2 [-8.9, -1.7]); format 6 85.3%
against 74.8% (+10.5 [6.3, 14.8]). Families never among the stay-silent rows: 1 of 300 answers changed (the same count
with block 16's neurons erased); sibling domains 5.6% and 2.0% changed, accuracy as the single graft.
1. HOLDS: by hand at block 16 92.0% against 86.0% grafted on the 300 held rows (+6.0).
2. HOLDS: +2.1 [1.2, 3.2], all three seeds above the single graft.
3. HOLDS: mean 88.2%, 2.4 under the bag of words.
4. FAILS: the far set loses 4.8 points against the single graft (2.7 to 4.8 over seeds; at most 1.0 predicted).
5. HOLDS: 1 of 300.
6. HOLDS: 128 neurons in block 12 are 0.5 under the single graft.
7. HOLDS: 0.054 against 0.117.
By the rule (2, 4 and 5 must hold) the two-block graft is NOT scored on the unopened half of the test split, which
stays unopened. What it is: a dial. A second graft in a later block finishes writes that fell short (content only
recall 91.2 to 95.5%, out of domain 24.5 to 37.8%) and pushes harder towards the labels that do not occur on the far
set; get seat info falls from 75.8 to 48.5%. Format 5 loses and format 6 gains, as in H114, now with intervals off zero.

## H128 (2026-11-27, written before computing; offline, stored files only): what the laya learner's rules do for a graft
Asked by the owner: look at the laya learner (github.com/NandhaKishorM/laya, `laya.Learner`, which is vega's learner
from the vegaml-learn package, read at origin/main 309f865 and vegaml docs/learn.md) and how it could improve grafting.
What it is, from its docs: a small classifier head per question over the frozen reader's features, refitted every 50
confirmed answers; the head takes over only when it beats the engine's own answer on cross-validated accuracy AND on
balanced accuracy (mean recall per answer) on the same rows; a batch that sharply disagrees with what was learned is
held; versions can be undone; an Escalator sends answers under a measured confidence line to a teacher, the line being
the lowest confidence above which answers agreed with the teacher 95% of the time over at least 30 checked answers.
In our terms the head is a reader beside the model (the route the paper scores as a probe or a bag of words), not a
weight edit. Three things can be measured from files we already have (script h128_learner.py, no model pass):
(a) how fast such a head learns on our task: a linear head on block 12's stored inputs fitted on the first 40, 120,
300, 1,000, 3,000 and all 8,044 fit rows of H120's split, scored on its 1,956 held-out rows, beside a bag of words;
(b) the take-over rule (accuracy and mean recall both up) applied to our stored arms on the 2,242 practice rows;
(c) the confidence line on the grafted model: line set on half of the practice conversations for 95% right (at least
30 rows above it), then auto-answered share and accuracy on the other half and, with the same line, on the far set.
Seen already: the two-block graft's per-label recall (H124), from which its mean recall is about 0.5 under the single
graft's; so (b) for the two-block graft is not a prediction. Predictions:
1. The head reads at least 75% of held-out rows from 120 fit rows and at least 85% from 1,000.
2. The single graft passes the take-over rule against the untouched model; label offsets fail it.
3. On the second half of the practice conversations the untouched model auto-answers under 35% of rows, the single
   graft at least 50%, the two-block graft at least 10 points more than the single graft; accuracy among auto-answered
   rows is at least 93% for all three.
4. On the far set, with the practice line, the single graft's auto-answered rows are right at least 95% of the time.
**H128 result (h128.json):** (a) the head on block 12's state, on 1,956 held-out rows: 68.4% from 40 fit rows, 81.3%
from 120, 84.6% from 300, 88.3% from 1,000, 90.0% from 3,000, 90.8% from 8,044 (mean recall 42.2 / 62.1 / 66.3 / 75.0 /
81.6 / 83.1%); bag of words 87.1 / 89.1 / 90.2 / 91.5% from 300 / 1,000 / 3,000 / 8,044. (b) take-over rule on the
2,242 practice rows (accuracy, mean recall): untouched 49.9, 64.1; offsets 74.9, 60.8 (fails); single graft 85.9, 81.4
(passes against untouched); two-block 88.0, 80.9 (fails against the single graft); 128 neurons 85.3, 81.2 (fails); bag
of words 90.6, 83.4 (passes against the single graft). (c) line for 95% right set on half of the practice
conversations, measured on the other 1,131 rows: untouched has no such line (0% auto-answered); single graft line
0.991, 11.4% auto-answered, 97.7% of them right; two-block line 0.987, 59.2% auto-answered, 96.0% right. Far set with
the same lines: single graft 27.1% auto-answered, 98.4% right (the rest 83.5%); two-block 44.2%, 93.9% (rest 73.9%).
1. HOLDS (81.3 and 88.3). 2. HOLDS. 3. FAILS in its middle: the single graft auto-answers 11.4%, not 50% or more; the
other parts hold (untouched 0%, two-block 47.8 points more, 97.7 and 96.0% right). 4. HOLDS (98.4%).
What it says: a head beside the model learns faster than a graft from few rows (88.3% from 1,000 against 81.3% for a
1,000-row graft in H113, other rows); the take-over rule would have refused both offsets and the two-block graft; and
the two-block graft's better calibration is worth five times the auto-answered share under a 95% line.

## H129 (2026-11-27, written before any fit or pass of this entry): the graft learning our use case over time
Asked by the owner: improved learning of our use case over time. H113 updated a graft at 1,000, 3,000 and 10,000 rows
on 400 dev rows. This is the stream as the learner would see it, with the learner's rules around the graft. Rows:
H120's split; the fit conversations' rows arrive in table order (shuffled train order) on top of the 330 rows the
label vectors were found on. Stages: 120, 300, 1,000, 3,000 and 8,044 confirmed rows. At each stage: (i) the graft
refitted from scratch on the rows so far (H119 recipe, the stay-silent set holds the other positions of those rows
only); (ii) from 300 on, the graft updated from the previous stage's graft (`start`, 1,000 steps); (iii) the head
beside the model on the same rows (H128). Scored through the model on the 1,956 held-out-conversation rows and, for
the refits, on the 708 far messages. Around each update, the learner's rules: take-over (accuracy and mean recall
both above the previous stage), rows lost against the previous stage, and the auto-answered share at a 95% line set on
half of the held-out conversations and measured on the other half. Script h129_stream.py. Known already: the head's
curve (H128), the refit at 8,044 rows (85.1%, H120).
Predictions:
1. The refit rises at every stage: at least 70% at 120 rows, 80% at 1,000, 84% at 8,044.
2. The head beside the model is above the graft at every stage on these rows.
3. Updating from the previous graft loses fewer previously right rows than a refit at 3,000 and at 8,044 rows, and
   ends within 1 point of the refit at 8,044.
4. Far set: the refit is above 80% from 300 rows on and never more than 6 points under the untouched model.
5. The auto-answered share at the 95% line grows from stage to stage and stays under 20% at 8,044 rows.
6. Every refit stage passes the take-over rule against the stage before it.

## H130 (2026-11-29, written before any fit or pass of this entry): one look at test half B with the paper's recipes
Asked by the owner on 2026-11-29: score the frozen recipes once on the other half of the test conversations and put the
result in the public preprint; and name the method the paper should lead with.

Rows: the conversations of `test.jsonl` that are not in H122's half A: 2,098 rows. They are not untouched. The ledger
(`ledger_snapshot_2026-11-29.jsonl`) has the full test file scored on 2026-11-07 and 2026-11-09 by earlier methods, and
`paper_fixes/unseen_audit.json` holds graft and Cascade accuracy on 500 test rows whose selection no script records.
So the ledger will mark this look exploratory, and the paper says so. No far-wording set is left unopened: half B
confirms in-domain accuracy only.

The method the paper leads with, chosen here on dev figures already in the result files (dev accuracy on 2,242 rows /
far-wording dev on 708 / unrelated answers changed of 300): plain graft block 12: 85.8 / 87.3 / 0.3%; plain graft block
13: 88.8 / 83.8 / 0.4%; Distill-Graft block 12: 89.0 / 86.1 / 0.3%; Distill-Graft block 13: 90.0 / 85.7 / 1.0%;
Cascade-Safe: 86.6 / 87.7 / 0.8%; Cascade-Bal: 89.3 / 80.5 / 0.8%. Distill-Graft has the highest dev accuracy at each
block with 64 neurons. No Cascade setting is ahead of it on both columns; the Cascade takes 152 neurons, moves prose
NLL by 0.355 nat, failed on one public checkpoint, and its signal-to-noise figure falls from 32 to 3.8 when
cross-validated (`paper_fixes/dev_teacher_and_band.json`). Decision: the paper leads with Distill-Graft, block 12 first
(the ablations and the three-skill result are at block 12) and block 13 beside it; the Cascade moves to the appendix.
Half B does not change this.

Recipes, refitted with the paper scripts' own calls and seeds 0 to 2, weights saved and hashed before the look
(`paper_fixes/run_half_b_confirm.py`): untouched; plain graft block 12 (the stored H119 grafts) and block 13;
Distill-Graft block 12 and 13; Cascade-Safe and Cascade-Bal; bag of words on the 10,000 fit rows; KL Retention-LoRA
block 12, rank 14, one seed. Not rescored: the side-head, label offsets, merged LoRA and the two-block LoRA.
Before the look each refit is scored on dev and on half A, both open, beside the paper's own figure. A refit more than
1 point from the paper's dev figure is a broken recipe and is fixed before the look.

Predictions for half B (means of 3 seeds for grafts):
1. Untouched: 49 to 54%.
2. Distill-Graft: block 12 within 2 points of its half-A 88.0, block 13 within 2 points of its half-A 89.1.
3. Distill-Graft is above the plain graft at both blocks: by at least 1 point at block 12, at least 0.3 at block 13.
4. KL Retention-LoRA is 1 to 4 points above Distill-Graft block 12.
5. Bag of words is above every graft.
6. Cascade-Safe is below Distill-Graft block 12; Cascade-Bal is within 1.5 points of it.
The half-B column goes into the paper beside half A whatever it shows. No recipe changes after the look.

H130 addendum (2026-11-29, still before any fit or pass): the owner asked that the paper show the best results and
method we have, not any result. The result files hold one arm the paper dropped: Distill-Graft block 12 fitted on the
10,000 rows plus the 275 hand-written wordings (`data/airline_wordings.jsonl`, 25 per intent) four times over: dev 88.5,
half A 88.1, far-wording dev 89.0 against 86.1 without them, sealed far set 87.0 against 84.0, unrelated answers
changed 0.4% (`paper_fixes_onejev_distill.json`, 3 seeds). Two things stand in the way of leading with it. 36 of the 708
far-wording dev messages and 10 of the 192 sealed ones have the same text as a hand-written wording ("thank you",
"yes"), so part of the gain may be those rows. And the LoRA baseline never saw the wordings.
So the fit phase also refits that arm, fits it at block 13 for the first time, and scores the 708 far-wording dev
messages (open) for every arm, row by row, so the gain can be read on the 672 messages whose text is not a wording.
Rule, set now: the wording arm is shown in the main table if its far-wording gain over the same block's Distill-Graft
is at least 1.5 points on those 672 messages (3-seed mean) and its dev accuracy is within 1 point; then KL
Retention-LoRA and bag of words are also trained with the wordings so the row has fair neighbours. Otherwise it stays
out. Its activations for the wordings are recomputed (the cache that held them is gone); the refit must land within 1
point of 88.5 dev and 89.0 far dev or the recipe is not the one that was measured.
Prediction 7: on half B the wording arm is within 1 point of Distill-Graft at the same block.

**H130 result (2026-11-30, `paper_fixes/half_b_confirm.json`, numbers printed by `paper_fixes/half_b_tables.py`; ledger
look `cfe1f9b4bdab` under prereg entry `8d916a7b56c3`, recorded exploratory for the reasons above; 2,098 rows, 257 conversations).**
Refit check on the open sets first: every single-block graft and bag of words gave the paper's dev, half-A and
far-wording dev figures to the last digit, seed by seed; KL Retention-LoRA 90.77 / 90.14 / 86.72 against 90.81 / 90.18 /
86.72; the Cascade within 0.5 dev points (Cascade-Bal's far-wording dev 78.9 against 80.5 in the paper).
Half A / half B / both (means of 3 seeds for grafts): untouched 51.5 / 50.9 / 51.2; plain graft block 12 85.8 / 87.0 /
86.4, block 13 88.0 / 89.2 / 88.5; Distill-Graft block 12 88.0 / 89.6 / 88.8, block 13 89.1 / 90.2 / 89.7; with the
wordings block 12 88.1 / 89.4 / 88.8, block 13 89.1 / 90.3 / 89.7; Cascade-Safe 86.5 / 87.6 / 87.1; Cascade-Bal 88.4 /
89.9 / 89.1; bag of words 90.0 / 91.7 / 90.8, with the wordings 90.5 / 91.8 / 91.1; KL Retention-LoRA 90.1 / 90.9 /
90.5, with the wordings 89.9 / 91.0 / 90.5.
1. HOLDS (50.9). 2. HOLDS (block 12 +1.6 above its half A, block 13 +1.1). 3. HOLDS (+2.6 [1.8, 3.5] at block 12,
+1.0 [0.4, 1.6] at block 13; 95% intervals over conversations). 4. HOLDS (+1.3 [0.3, 2.2]). 5. HOLDS (91.7 against
90.3 at most). 6. HOLDS (Cascade-Safe 87.6 under 89.6; Cascade-Bal 89.9, 0.3 above). 7. HOLDS (-0.2 and +0.1).
The wording arm on the open sets: far-wording dev 88.3 at block 12 and 88.5 at block 13 against 86.1 and 85.7 without
(untouched 89.8); on the 672 messages whose text is not a wording 87.8 and 88.0 against 86.2 and 85.8; unrelated
answers changed 0.2% and 0.3%; sealed far set 87.0 and 85.2 against 84.0 and 84.2. KL Retention-LoRA with the same
wordings: far-wording dev 90.4, sealed 89.6, unrelated answers changed 5.0% (2.0% from right to wrong) against 1.3%
(0.0%) without them.
What it says: half B is an easier half for every trained method (0.8 to 1.7 points) and the order of methods is the
same on both. Distill-Graft is ahead of the plain graft at both blocks with both recipes frozen before the look (not on untouched
rows: `unseen_audit.json` scored grafts on 500 test rows of unrecorded selection, as the entry above says). LoRA with
retention is ahead of the best graft by 0.8 points on the whole test set with or without the wordings, and by 1.9
far-wording points once it gets the wordings, at fifteen times the unrelated-answer drift.

**Correction to the H130 result (2026-11-30, after two outside reviews; the text above is left as written).**
(a) "To the last digit" holds for the single-block grafts without the wordings and for bag of words, not for the
wording arm: its block-12 refit gave 88.3 far-wording dev against 89.0 in its earlier run (seeds 88.28 / 87.29 / 89.41
against 89.41 / 88.84 / 88.70), inside the 1-point band set above. Block-12 plain graft reused its stored weights and
bag of words is fitted when it is scored, so "refit" does not apply to those two. "The Cascade within 0.5 dev points"
is true of the means; one Cascade-Bal seed moved 0.53.
(b) Plain graft block 13 on half A is 87.95, printed above as 88.0; Distill-Graft block 13 is 1.2 above it there.
(c) "The order of methods is the same on both" halves is wrong. The seven predictions were point predictions and all
hold, but ranks change: KL Retention-LoRA is ahead of bag of words on half A (90.1 against 90.0) and behind on half B
(90.9 against 91.7), and the wording rows for block 12 and for LoRA trade places with the same method without the
wordings (gaps of 0.1 to 0.2). The grafts without the wordings keep their order.
(d) 74 of the 2,242 dev rows share their text with one of the 275 wordings (73 with the same label). Without them the
wording arm's dev difference is -0.63 at block 12 and -0.29 at block 13, still inside the 1-point rule; on the sealed
far set without its 10 matching rows the difference is +2.01 and -0.73 (`half_b_tables.py` prints all three).
(e) The plain graft with the wordings was run once before, at block 12 only (`paper_fixes_r2.json`,
`one_block_w4x`: 88.0 far-wording dev, 85.6 half A). No block-13 plain graft with the wordings exists, so nothing here
shows that the far-wording level needs Distill-Graft.
