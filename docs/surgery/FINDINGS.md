# Findings: what weight editing can and cannot do to a small model

Research scripts and logs cited here that are no longer under `research/neuron-grafting/experiments/cf_iter/` were removed on 2026-11-29 and are not part of this repository; the author keeps the earlier history.

State of knowledge on 2026-11-26, after 115 numbered experiments (H1 to H117; H107 and H115 are written and not run) on the Qwen3.5 0.8B family. This page
states each finding once, with its evidence and how far it can be trusted. `RESEARCH.md` holds one row per
experiment; `METHODS.md` says how to use each method; the pre-registrations and raw numbers are in the experiment
logs (`cf_iter/prereg.md`, `wt_iter/prereg.md`).

## Headline

A skill or a set of facts a model does not have can be written into its weights without fine-tuning, in a few
dozen to a few hundred neurons, with the rest of the model measurably where it was. The method that does this
(the neuron graft) changes 0.007% to 0.05% of the weights. Larger edits made earlier in this work (1% to 97% of
the weights) either moved the target and broke something else, or moved nothing. Two routes that change no
weight do much of the same job and are scored first: facts stated in the prompt tie the facts graft at 48 names,
and one offset per label gives two thirds of the skill graft's gain. The best measured result on the company task
is the graft with label offsets on top. The prompt route is a reference and not the fix: a prompt that carries
every fact grows with them (222 lines: 2,471 tokens, 0.794 right, D12). Section H says what each finding is worth
for a decision model.

## How to read the evidence

| Level | Meaning |
|---|---|
| **Held-out** | Prediction written first, settings chosen on other rows, then one look at rows or wordings no fit and no choice had seen. |
| **Dev** | Measured on practice rows that also informed choices. Shows direction and size, not a confirmed number. |
| **Offline** | Measured on stored activations without running the edited model. Ranks settings of one method; does not rank methods. |
| **Exploratory** | Post hoc, or on a set already looked at. A lead. |

Rules applied throughout: predictions before scoring; a random or "nothing written" control beside every edit;
intervals resampled over whole conversations; options reordered on every row; one look per sealed or held-out set.

**Validity rule for an edit that adds something** (written before H78): the target gains at least 20 points with
options reordered; answers that flip with option order stay under 0.15; wordings no fit saw hold; on other tasks
no test set loses more than 1 point with an interval below zero, and the share of changed answers is reported
beside a control.

**Models.** Public: `Qwen/Qwen3.5-0.8B` and OneJev1.6-0.8B (24 blocks, hidden size 1,024, 3,584 MLP neurons per
block, 752 million weights). Internal: the WiseTrim export, a fine-tune of OneJev ("the general model"). Each
finding names its model. Nothing above 0.8B was tested.

## A. What decides whether an edit can work

**A1. An edit moves what the model already holds; a probe says whether there is anything to move.** (Dev)
General model: a probe on the hidden state scores 0.787, the model's own answer 0.788, and 25 whole-model edits
only traded accuracy between tasks. Airline intents: the right intent ranks first 0.89 of the time and is picked
0.52 of the time, and rescaling neurons reached 0.88 (H19-H27).

**A2. An edit with no gate is in every answer.** (Held-out for the target, dev for the cost)
Rescaling 2% of the weights took airline intents from 0.498 to 0.881 on conversations no edit saw. Every such
patch failed another gate: other languages -2.2 points, calibration error 0.061 to 0.119, or order flips doubled
(H21-H27). One answer-time temperature repairs the other tasks and breaks the edited one (H46).

**A3. Whole-model edits trade; one was free.** (Dev and held-out, per row in RESEARCH.md)
Merging the fine-tune a quarter of the way back to its base gave +1.5 [+0.7, +2.4] on real-use questions and
shipped. Donor directions, curvature masks, block skipping and a transplanted adapter moved accuracy around or
lost it (H9-H18). Scaling a merge down in early blocks kept 27 points that an even merge lost (H37, H40).

**A4. Distance from the base model budgets damage and says nothing about benefit.** (Exploratory, then
pre-registered) KL to the untouched model tracks right-to-wrong answers at 0.94 across 12 merge settings and
tracks net gain at 0.07 to 0.33 (H38, H40). It does not carry across edit families.

**A5. The last block knows the answer but not its letter.** (Dev)
A linear head on the last block reads the intent at 0.82 and the letter it sits on at 0.39. A closed-form write
there scores 0.87 when every option keeps its letter and 0.25 when options are reordered, and changes 53% of
another task's answers (H45, H67, H73). Writes must go to the middle of the model, as "this label", so later
blocks turn it into the letter.

## B. Removing a behaviour

**B1. A guarded neuron patch removes a behaviour that is on every request, at a price.** (Held-out wordings)
The general model follows a dictated answer inside the text on 45% / 40% of rows (two sets). Scaling 2,048 MLP
output columns (0.28% of the weights) chosen by harm minus a clean-answer guard: 26% / 28%, for 0.9 / 1.0 points
of clean accuracy. Random neurons: no change. Without the guard, 32 neurons already change 17% of clean answers
(H72).

**B2. Dose, neuron count and guard weight sit on one trade line.** (Dev) Four ways to bend it failed: harm per
unit of guard, one direction removed from every writer matrix, harm counted only at the injected tokens, attention
columns (H72c-H76). A closed-form "undo" at one block memorised its pairs (H77).

**B3. A fitted scale per neuron bends the line.** (Held-out wordings) One scale in [0, 1] per candidate neuron,
fitted on 493 pairs: the same removal (25% / 28%) for 0.3 points on real-use questions instead of 0.9. One point
on multilingual near-ties stays at every strength, so it fails the five-set rule and ships as an option (H79).

## C. Writing a skill the model lacks

**C1. A label vector at mid-depth carries a skill, order-free.** (Held-out, twice, public OneJev)
One vector per label, found by gradient descent on 30 rows per label with the model frozen, added at the answer
position after block 12. Written into one MLP matrix by a single ridge solve (0.49% of the weights), with other
tasks' answer positions sent to zero: airline intents with options reordered 0.403 to 0.766 and 0.426 to 0.790
on fresh rows; unrelated tasks -0.6 [-2.9, +2.0] and +0.0 [-1.8, +1.8]. Footprint: 8-10% of answers change on
task families in no protection set, against 4-6% for a random write of the same size. Without unrelated
protection rows: 31% (H78).

**C2. The same write holds on the general model, and is weaker through another prompt builder.** (Dev plus five
comparison sets) Airline dev 0.499 to 0.725; as served 0.497 to 0.630; five sets of other tasks within 0.4
points, 0.9-2.5% of answers changed. Dose 0.75 keeps a fifth of the gain: vector size is the dial, not dose (H80).

**C3. The neuron graft is the better carrier.** (Dev plus five comparison sets; sealed look not made)
The same label vectors, written by 64 units of the MLP's own gated form, fitted offline on stored activations to
give the vector at the task's answer position and zero elsewhere, pasted over the 64 least-used neurons of block
12: 196,608 weights, 0.026%. General model, airline intents as served: 0.497 to 0.854 (+35.6 [+32.1, +39.0]);
three prompt formats no fit saw: +37.6, +34.2, +37.2. Five sets: none down, at most 0.9% of answers changed, and
11 of the 15 changed answers are rows of the task's own family (10 of them wrong to right). On ordinary text the
graft keeps the same likeliest next token on 97.2% of positions (linear write: 91.6%) (H81, H83). Calibration error
on the other sets stays within 0.002 of the shipped model's (0.052 / 0.036 / 0.049 / 0.047 against 0.054 / 0.034 /
0.048 / 0.049) and falls on the airline task from 0.147 to 0.105; the week-one patches doubled it (A2).
Why: a linear write adds something at every position and is kept small only by the solve; a gated neuron is shut
where its detector does not fire.
Why block 12 (H106): the vectors added by hand score 0.957 there against 0.820 at block 8 and 0.797 at block 16 on
300 held rows; the first and last blocks were not run. Control (dev, H81c): the same 64 neurons switched off with nothing written score 0.499 against 0.501 untouched on the
800 airline rows and change no accuracy on four other sets (2 of 124 answers on one sibling set): the gain is the write.
Most of that gain is a preference fix (dev, H101): the untouched model picks the commonest label on 1% of rows
where it is gold on 31%. One offset per label on the option logits, fitted on 1,500 train rows with no weight
changed, takes the same 800 dev rows from 0.499 to 0.744; the graft reaches 0.866 and graft plus offsets 0.877. In
a format no fit saw: offsets 0.744, graft 0.783, both 0.859. What the graft adds over the offsets is 12 points on
fitted formats and 4 on the unseen one, and that the fix sits in the weights with no task tag.
Offsets fitted once carry (dev, H104): fitted on the graft's logits in the four formats it saw and applied in
three formats nobody fitted, they add +0.6, +4.5 and +2.9 points (mean 0.834 to 0.860) and lose nowhere; 200
labelled rows in the serving format reach 0.869. The graft under-picks the commonest label because its label
vectors were fitted on 30 rows per label. A stronger graft does not help: the fitted strength is the peak (H103).

**C4. A graft is bound to the prompt formats it was fitted on.** (Dev) One format: +36 points there, +1 to +3 on
a reworded question, +7.9 as served. Four formats: +13 on an unseen one. Thirty-six formats: +34 to +38 on unseen
ones. Variety in the fit is what makes it generalise (H81).

**C5. A graft in use is updated from its own weights, not refitted.** (Dev, one fit seed)
More labelled airline rows arriving in three stages (1,000, 3,000, 10,000), the label vectors kept from the first
fit. A warm start from the earlier neurons reaches the refit's score in a third of the time (0.8725 against 0.8775
at 10,000 rows; 113 s against 319 s) and loses fewer answers the earlier version had right (1.8% then 2.2% against
2.5% then 2.8%). Growing by 32 neurons with the old ones frozen keeps the most old answers (0.8% then 1.2% lost)
and gains the least (0.8375). More steps on the old rows and the model's own confident answers as labels both lose
(0.745, 0.7475). In the harness: `[graft] update`. This holds for a skill. A fact graft updated the same way did
not survive it (D14) (H113).

**C6. A second graft at a later block, fitted on the model that carries the first, is a lead.** (Dev, one fit)
32 neurons at block 12 and 32 at block 16 score 0.8825 on airline dev against 0.8625 for 64 neurons at block 12:
+2.0 points [-0.8, +4.8], with calibration error 0.054 against 0.127. The same 32 + 32 in two stages inside block
12 gives 0.8475, level with its erased control, so the gain is from the second block and not from a second fit. The
two unseen prompt formats disagree (+15.0 [+9.5, +20.5] and -7.0 [-13.0, -1.5]), and two fits of the same data
differ by 2 to 3 points on them, so it needs a second fit before it is believed (H114).

## D. Writing knowledge the model cannot have

**D1. Facts read through a multiple-choice question.** (Held-out wordings, general model)
48 made-up product names, each owned by one of six desks. A vector per desk at the name's last token, grafted
into 64 neurons at block 4: 0.208 to 0.995 in four wordings no fit saw. Five sets within 0.6 points, 0.6-3.1% of
answers changed: a graft that fires mid-text touches other tasks more than one at the answer position (H82).
The same facts stated in the prompt of the untouched model do as well (dev, H99): the one right line 1.000, all 48
lines 1.000 at 818 tokens against 142, 96 lines 0.958 at 1,503 tokens. At this size the graft buys no accuracy; it
saves the tokens and the lookup step.

**D2. What a graft must ignore has to be in its fit, in variety.** (Dev) Without look-alike names in the
"stay silent" rows, 18-44% of answers about names it never met changed; with 400 made-up names, 3.1% (a random
graft: 3-7%) (H82).

**D3. Facts said in free text, against a public benchmark.** (Held-out, public Qwen3.5-0.8B)
Ten made-up facts and held-out questions of the `qwen0.8B-wsp` repository. The vector is fitted so the model
writes the answer sentence. 16 neurons at block 8 (49,152 weights, 0.007%): 8 of 10 held-out questions exact, no
looping answers; the untouched model 0; the repository's published result 5 of 10 with 2 looping and a real
capital overwritten. Six general questions keep their first sentence. A fact answered with a new name needs a
larger vector (as large as the state it joins) and a deeper block than a label (H84).

**D4. One hundred facts in one edit.** (Held-out wordings, public Qwen3.5-0.8B)
128 neurons at block 8 (393,216 weights, 0.05%): 78 of 100 held-out wordings, no loops, untouched 0, vectors
added by hand 90. Six of six general questions still correct. The 22 misses cluster by relation and wording
(8 bridge years, 5 protocol phrases, 4 moons), which points at the fact vectors (three fit questions each), not
at the graft (H85, H86).

**D5. The detector's reach into unseen sentences is the limit, and more sentences fix it.** (Offline, then
generated) Fitted on 11 sentences per subject the graft is exact on its rows and within tolerance in a new
sentence for 73% / 86% of facts (128 / 256 neurons); recall by generation was 66 / 75. With 35 sentences: 93% /
92%, and 128 neurons equal 256. Jitter of the fit rows adds 4 points (H85, H86).

**D6. Ordinary text must be in the stay-silent rows.** (Generated, held-out prose)
Fitted on chat prompts alone, the 100-fact graft wrote a sixth of a fact vector on plain prose: KL to the
untouched model 0.030, same likeliest token 91.9%. With 150 paragraphs of ordinary text in the fit: KL 0.0015,
97.5%, for 3 to 5 facts of recall. That equals the control (the same 128 neurons zeroed, nothing written:
0.0013, 97.7%) (H86).

**D7. The remaining cost is mostly the space, and half of what was first measured was rounding.** (Generated;
float32 part exploratory) In bfloat16 the edit and its control both show KL 0.0013 and 2.3% of likeliest tokens
changed. Zeroing 16 neurons that carry almost nothing already shows KL 0.0007 and 1.4%: any change at a middle block
shifts bfloat16 rounding in the blocks after it. In float32 the control costs KL 0.0004 and the edit 0.0005 (1.3% of
likeliest tokens), so the space is about three quarters of the cost and the written content a quarter. Every
position that changes when the neurons are removed is one where the untouched model's top two tokens were within 0.1;
confident positions change 0.00 to 0.03%. On 40 made-up names, counting answers whose first sentence changed, the
graft and its control looked alike (26 of 40 both); a larger and finer check later separated them (D10) (H84, H86,
H88).

**D8. Which neurons are given up matters.** (Held-out prose for the choice, dev for the graft) The 128 neurons with
the smallest |activation x gradient of the next-token loss| on ordinary text cost 19% less drift than the 128 with
the least output energy in bfloat16 (predicted 30%: failed) and 42% less in float32. The same 100-fact graft pasted
over them recalls the same 82 screen facts with 23% less drift (predicted 25%: failed by 2 points). A smaller gain
than predicted, at no cost in recall (H88).

**D9. A fact is tied to the questions it was fitted on, and more question wordings loosen it.** (Two fresh fact
sets, vectors by hand) A vector fitted on three questions answers them and can fail a fourth: for boiling points the number,
spelled digit by digit, came out wrong on a new wording even when the answer was started in the very sentence the
vector was fitted to write. More steps, a larger vector and four answer sentences did not help. Nine question
wordings per fact at the same cost (three drawn per step) did: on 100 fresh facts, by hand, 277 of 300 against
251 (held-out wording 100 against 93; two wordings never run before 81 against 74 and 96 against 84), paired over
the ten relations +8.7 points [+3.0, +16.0]. That run went ahead after its development gate had failed by one
fact, so it was repeated unchanged on a third set of 100 facts with its predictions written first: 278 of 300
against 246, no wording and no relation worse, +10.7 points [+5.7, +17.0]. As weights on that third set (128 neurons, float32, 300 questions in wordings no fit saw): 250 written answers
against 206, +14.7 points [+7.7, +23.0], no relation worse. The price: the leak of D10 grows with it (67 against 53
confident positions changed on 300 made-up names) and user-request KL is 0.0056 against 0.0043, so it is not the
default until the leak is treated (H89b, H90, H91, H92, H94).

**D10. The gate leaks on names that end like a subject, and closing the leak moves the price.** (Development
names) Ten subjects each end in "Bridge", "protocol", "Dynamics" or "finch". On 300 made-up names in no fit the
100-fact graft changes 31 of 5,568 answer positions where the untouched model was confident; the zeroed control
changes 0; 30 of the 31 are on the 42 names with such an ending, where the graft writes about a third of one stored
vector. On 300 ordinary user requests graft and control are not separable. Weighting the 135 fitted rows of such
names silenced those rows and left unseen names as they were. 600 more such names in the stay-silent rows cut the
leak eightfold offline but halved how strongly the true subjects fire in a new sentence; adding each subject in 12
more surroundings restored that. As weights: KL on made-up names over the control 0.0188 -> 0.0016 and 31 -> 4
changed positions, recall 79 of 100 against 82, and drift on user requests and prose up (KL over control 0.0011 ->
0.0039 and 0.00013 -> 0.00054). Raising the stay-silent strength (12.5, 30) did not bring prose back without
losing the facts (offline: prose rms 0.0233 and 0.0175 against 0.0157 before; facts within tolerance 0.90 and
0.83). In 128 neurons, silence on such names, firing on the subject in a new sentence and silence on ordinary text
trade against each other. More neurons or a second block is untested. The leak repeated on a second fact set and
was larger there: KL 0.35 to 0.41 on the 42 such names, 0.0009 on the other 258 (H93, H94).

**D11. The leak came from where the fact is written: at a last word many subjects share.** (Confirmed on fresh
facts and names, with a new, smaller cost)
For "Toszil Bridge" the write sat on the token "Bridge", which ten subjects and every look-alike "... Bridge"
share. Writing at the name's own last token ("Toszil") instead, with nothing else changed: on the 42 names that end
like a subject KL 0.41 -> 0.0013 and 65 -> 0 changed confident positions; bridges' years and protocols' data 40 ->
56 of 60 written; held-out NLL 0.055 -> 0.010; user-request KL 0.0056 -> 0.0033; 251 of 300 written against 250.
It is not free: subjects that are one made-up word lose answers (moons 22 -> 16, dishes 24 -> 20), plain made-up
names now drift a little (KL 0.0008 -> 0.0037, 5 confident positions), and prose KL is 0.00048 against 0.00041
(control 0.00027). One look on 100 facts, 300 names and 300 user requests nothing had seen: 246 of 300 written
(by hand 261), the true answer ranked first on 296, held-out NLL 0.011; names that end like a subject KL 0.0023
with 1 changed confident position on 46 names; prose KL 0.00041; requests KL 0.0045 (control 0.0021). Two of its
six limits failed, both on the same thing: plain made-up names now carry the drift (KL 0.0093 on 254 names against
0.0004 for the control, 12 changed confident positions; the limits were 0.006 over the control and 12 for all
names, which had 13). Giving made-up names their own quarter of the stay-silent loss (the tool that cost recall in
D10) then removes most of that on development data at no cost in recall or prose: other names KL 0.0037 -> 0.0008,
5 -> 1 changed confident positions, 248 of 300 written against 251, prose KL 0.00048 -> 0.00039; user-request KL
rises 0.0033 -> 0.0039, over its limit. The confirming look for that recipe passed all four of its predictions on
100 facts, 300 names and 300 user requests nothing had seen: 247 of 300 written (by hand 269), ranked first 297;
all 300 names 1 changed confident position of 5,521 (control 0), KL over the control +0.0008 [+0.0005, +0.0012];
prose KL 0.00041. What is left against the control is user requests (KL 0.0041 against 0.0021, 11 changed confident
positions against 2 of 5,831) and prose (0.00041 against 0.00027) (H95, H96, H97, H98).

**D12. An audit says which edit an area needs, and the two edits go in order: knowledge, then skill.** (Subjects
and wordings no fit saw; made-up web-shop facts and public world facts; 120 rows a set)
Five fact areas, each asked closed book and with the fact as one line in the prompt, as a fact question and as a
decision that needs the fact. The line lifts every fact question to 1.000 (which desk owns a product 0.175, its
return rule 0.331, EU membership 0.731, lithium battery 0.925 closed book). It fixes one decision (routing 0.147 ->
1.000) and not three (return action 0.667, customs declaration 0.514, dangerous-goods label 0.520 with the line):
there the fact is not what is missing. 222 facts as one graft of 64 neurons at block 4, keyed on the subject's
last token: desk 0.983, return rule 1.000, EU 0.967, routing decision 0.950; the return action and the customs
decision stay where they were (0.664, 0.493). A skill graft of 64 neurons at block 12, fitted on the model that already carries the
facts, on products and countries it never met: return action 0.333 -> 0.789 (facts alone 0.644, skill alone 0.356),
customs 0.500 -> 0.929 (0.500, 0.589). A linear reader of the fact at the decision's answer position goes from
0.383 to 0.997 for the return rule once the facts are in: the fact graft makes the fact readable where the skill
reads. All 222 lines in the prompt instead score 0.794 at 2,471 tokens and 1.574 s a request (graft 0.112 s). In the
harness: `wisetrim-lab audit` (H117, H117b, H117d, H117e).

**D13. A fact graft's stay-silent rows and its offline check must hold the real questions and options.** (Dev)
The first 128-neuron graft changed 32.2% of answers on names nothing was written about (erased control 7.2%). A
refit picked on offline numbers broke a question it never touched (EU 1.000 -> 0.400): both grafts wrote on the
question's own words ("Union", "European"), because every stay-silent row was a subject in a bare sentence with a
dummy question. With 16 positions from each of 1,328 real prompts among the stay-silent rows, 3,200 look-alike
names, and an offline check that reads the largest write beside the subject in held real prompts, the offline
pick held up as weights: unseen names 10.0% and 3.9% changed (control 7.8% and 5.6%), fresh task families 2.7%
(0.3%). Still open: 34% of held real prompts are written on beside the subject, and the countries left alone lose
5.3 points [-13.2, +1.3] on the EU question (H117b, H117c, H117d).

**D14. Many facts of one kind: a fitted graft loses its silence, a lookup built by hand keeps it.** (Offline on
held sentences, then as weights on 120 to 200 rows a set; one build, no seed)
Up to 1,000 more made-up products (2 facts each) beside the 222 facts of D12. A fitted graft keeps recalling them
if it gets neurons (new facts 0.670 in 64 neurons at 2,222 facts, 0.839 in 128, 0.936 in 256) and stops telling a
written name from a look-alike: unseen names written on rise from 18% at 222 facts to 82% at 1,222 and 97% at
2,222. As weights, 2,222 facts in 256 neurons change 47.8% of answers on names nothing was written about (erased
control 8.3%) and 3.5 to 12.1% on four other-task sets (control 1.0 to 4.8%). It is not fit budget: twice the steps
leave 93.9%, 1,024 neurons 91.4%, and giving the look-alikes a quarter or half of the stay-silent loss removes the
facts instead (0.000, 0.120). The names are separable where the graft reads them: a written name in another
sentence is 0.32 away, its nearest look-alike 0.70, for all 1,000 products.
A lookup does separate them. Per subject one key (the mean direction of its MLP input over six sentences) and two
units of the MLP's own form whose difference is a step: nothing below a similarity threshold, the fact's vector
above it. The MLP has no bias, so the threshold rides on a direction fitted in closed form to read each input's
length (within 2%). No gradient step, 5 seconds. Two earlier builds failed: a threshold on the inputs' mean
direction (it swings 0.68 to 1.25; recall 0.63) and whitened keys (written on everything). Offline: new facts
0.966, first 222 facts 0.943, unseen names written on 2.4%, real prompts written on beside the subject 0%. As
weights, added as 2,264 new neurons of block 4 (+7.0M weights, 0.9% of the model; no existing weight changes):
desk question 0.983 on the first 90 products and 0.942 / 0.958 on new ones (fitted 0.975, 0.875 / 0.875), return
rule 0.975, EU 0.908 (fitted 1.000); 5.6% of answers changed on names nothing is written about and none of 674 on
the four other-task sets.
What this does not show: the lookup is a table of the names it was built from, at 6,144 weights a name. Its test
sentences come from the generator that wrote its fit sentences, the products are made up, and the threshold and
the build (the third tried) were chosen on these sets. The owner's reading (2026-11-26) is that it is not practical
and overfitted; it stays as an option (METHODS), not a recommended route.
Adding to a fitted fact graft later: 64 more neurons with the first 64 untouched keep the old facts (0.965 ->
0.959) and reach 0.842 on the new (128 from scratch: 0.919); a warm start of the same 64 neurons loses both (0.751,
0.416). Thirty facts changed by a short warm start read 0.842 at the new answer and 0.000 at the old; thirty removed
go silent on 91.7% of their sentences (H117g, H117i, H117k, H117l).

**D15. A skill graft needs several question wordings, and an offline number does not say how many.** (Unseen
subjects, one fit each)
Fitted on one question wording, the skill of D12 changed no answer on a second wording of the dangerous-goods
decision (0.500 in every arm). Fitted on four, it reaches 0.923 there and 0.933 on the return action on a wording
nothing had looked at, with no answer changed on the fact questions and at most 0.8% on other tasks; customs
reaches 0.661 on its fresh wording, and dangerous goods stays at 0.538 on the wording H117e was scored on. The
option vectors are not the weak part: added by hand they give 1.000 on both held wordings. Leave one wording out,
offline: the graft writes the right vector on 0.411 of held rows with one fit wording, 0.642 with two, 0.722 with
three, 0.817 with five, 0.877 with jitter; the worst cell stays at chance. That offline number is not a stand-in
for scoring: for the scored graft it was within 10 points of the answers on 1 of 6 pairs (G2 again). One area the
first audit read as known (battery, 0.925 on four wordings) is 0.858 over six wordings and 0.520 on the weakest,
with 26 of 50 product types right on every probe (`audit`, 2026-11-26). Its decision is the one that does not
carry, and no battery fact was written; whether writing them fixes it is not tested (H117e, H117f, H117h).

## E. Variants that did not help where we measured them

None of these is rejected in general. Each is an option in the harness with the condition under which to try it
(`METHODS.md`, "Which variant, when").

| Variant | Where measured | What happened |
|---|---|---|
| Linear write of large fact vectors | 100 facts, public base | 48-55 recalled, 36 of 40 look-alike answers disturbed (H85) |
| Linear write restricted to 512 columns | airline skill, general model, offline | right label 0.850 against 0.883, more written at protected answers (H83) |
| Protection shared by task or by cluster | same | 11.9% / 10.3% of left-out rows disturbed against 9.6% (H83) |
| Repair of the neurons given up | 100 facts | the removed neurons' own drift fell 15%, not the predicted half (H86) |
| Each unit silent by itself | 100 facts | recall 0.93 to 0.87, no quieter on prose (H86) |
| A change to existing neurons instead of overwriting | 100 facts | 77 facts against 80, prose KL 0.0022 against 0.0015 (H87) |
| More neurons instead of more sentences | 100 facts | 256 neurons changed 3 of 6 general answers even with nothing written (H85) |
| Dose below 1 | airline skill | 0.75 keeps a fifth of the gain (H80) |
| Dose above 1 | airline skill graft | 0.868 at 1, then 0.848 / 0.688 / 0.593 at 1.25 / 1.5 / 2; other tasks do not move at any dose (H103). The fitted strength is the peak |
| Two fits averaged in twice the neurons | 100 facts | 249 written against 248 / 249 / 241 for single fits; the 256 neurons alone cost twice the drift (H102). Try it when drift over the control matters more than space: it halved |
| Label preference folded into the graft's output columns | airline skill graft | +0.2 on the fitted prompt, -5.4 [-7.2, -3.6] and -1.1 on two formats no fit saw, where answer-time offsets add +4.0 and +2.4 (H105). Try it when the direction is searched on the answer scores over several formats, not derived from the label shares |
| Neurons written by hand from means, forward passes only | airline skill | +2.9 on dev (0.530 against 0.501) from 10 passes, 10 to 13% of answers changed on two sibling tasks; the best hand direction added with the true label known reaches 0.539 where the gradient vectors reach 0.957 (H108). Try it when the fix is one direction to remove, or with far more forward pushes than H109 used: 768 pairs gave a direction no better than the hand one (0.559 against 0.539 by hand at 1.5 of the state) |
| Pasting the graft over the busiest neurons instead of the idlest | airline skill graft | same task score (0.875 against 0.868), two to four times more answers changed on three of four other sets (5.6% against 2.4% at worst), no accuracy drop (H110). Try it only if the idle neurons are needed for something else; the slot is a safety margin, not the source of the gain |

## F. The control arm: reading instead of rewriting

**F1.** A logistic regression on the frozen model's hidden state, gated by task id, scores 0.912-0.917 on airline
intents and leaves every other request bit-identical (H28-H31). It is a trained classifier and needs a task tag.

**F2.** With the same labels a small sentence encoder scores 0.923 on the company's own messages; 64% of test
messages repeat a training message word for word and label disagreement caps any method at 0.96 (H52, H53, H66).

**F3.** Off the company's own rows the general model earns its place: varied wordings and a three-way combiner
reach 0.904 against the encoder's 0.852 on a self-made stress set (H49-H54, exploratory).

On airline intents the graft's 0.85 is below both readers. Its case is a skill or fact that has to live in the
model itself: no extra component, no task tag, free-text output.

## G. Method

**G1.** Trying 12 edits that do nothing and reporting the best "wins" 100% of the time on practice rows, 3% with
one honest test look, 0 of 900 with the bench's pick-then-sealed-look (H43).

**G2.** Offline scores do not rank methods: the linear write and the graft pointed at the right label equally
often offline (0.88, 0.89) and scored 0.725 and 0.85 as weights (H80, H81).

**G3.** Teacher-forced fits and the vector added by hand are ceilings; only generation from the edited weights
counts. At 100 facts: 90 by hand, 78 as weights on held-out wordings; with the recipe of D11, 269 by hand and 247
as weights of 300 (H98).

**G4.** "Other areas" are measured by KL and same-next-token on held-out prose, by other tasks' test sets, and
always beside the control with the same neurons removed.

**G5.** A regression check has to be built from the edit's own look-alikes, be large, and be continuous. Six
general questions and "first sentence unchanged" on 40 names showed nothing; 300 names with the untouched model's
answer teacher-forced, paired against the control, showed a leak with an interval clear of zero (D10). The true
answer's rank among its relation's ten answers is a floor, not a stand-in for generated recall: by hand it says 298
and 300 of 300 where generation says 251 and 277; as weights 290 and 292 where 206 and 250 are written (H93, H94).

**G6. One fit is one draw; a do-nothing arm shows the check's floor.** (Dev) The confirmed facts recipe refitted from
three starts gives 248 / 249 / 241 written answers of 300, 1 / 1 / 1 confident words changed on made-up names and
requests KL 0.00388 / 0.00399 / 0.00376. The totals hide the answers: 224 are right on all three fits, 265 on at
least one, and any two fits disagree on 21 to 31. An arm that changes no weight reads exactly zero on every measure.
Rule: two recipes within 8 written answers of each other are not told apart by one fit each (H100).

**G7. An edit is judged against the best route that changes no weight, not against the untouched model.** (Dev)
Against the untouched model the skill graft gains 37 points and the facts graft 79; against label offsets it gains
12, and against the facts in the prompt none (H99, H101). Both baselines cost minutes and were run last.

## H. What this is worth for a decision model

A decision model here is the 0.8B model answering one multiple-choice question about a text in a single pass, on
every request. The evidence on that model (the internal export, "the general model") is A, B, C2, C3, D1, D2 and
F; C1 is its public base in the same format. D3 to D11 are free-text answers on the public base: they carry over
as method, not as numbers.

| What is wanted | Best measured result | Level | Measured cost | Verdict |
|---|---|---|---|---|
| Higher accuracy in general | 25 whole-model edits traded accuracy between tasks; one merge gave +1.5 [+0.7, +2.4] and shipped (A1, A3) | Dev, held-out | none for the merge | **No.** An edit moves what the model already holds. Probe first: if the probe is no better than the model's answer, stop (A1) |
| A company task the model half knows (airline intents: right intent ranked first 0.89, picked 0.52) | graft of 64 neurons: 0.497 to 0.854 as served, +34 to +38 on prompt formats no fit saw (C3, C4) | Dev plus five comparison sets; sealed look not made | no set down, at most 0.9% of answers changed, calibration within 0.002, airline calibration error 0.147 to 0.105 | **Only when the skill has to live in the weights.** Eleven label offsets at answer time, no weight changed, give 0.744 of the 0.866 (H101); with a task tag, reading the frozen model scores 0.912-0.917 and changes nothing else (F1) |
| Company knowledge the model cannot have (which of six desks owns a product name) | 48 names in 64 neurons: 0.208 to 0.995 in four wordings no fit saw (D1) | Held-out wordings | five sets within 0.6 points, 0.6-3.1% of answers changed | **Only when the prompt cannot carry the facts.** The same 48 lines in the prompt score 1.000 and change nothing else (H99); the graft saves 5.8 times the tokens and a lookup step. Not measured: enough names to outgrow the prompt |
| Removing a behaviour that is on every request (following an answer dictated inside the text) | 45% / 40% to 26% / 28% (B1); the same for 0.3 points with a fitted scale per neuron (B3) | Held-out wordings | 0.3-0.9 points of clean accuracy; one point on multilingual near-ties, so it fails the five-set rule | **Partly.** A mitigation that ships as an option, not a fix |
| Calibration, confidence and option-order stability kept | every ungated patch broke one of them (A2); the graft kept all of them (C3) | Held-out, dev | - | **The gate is what protects them.** The bench now rejects a sealed candidate on calibration rise or option-order flips (`pipeline.acceptance`) |

**What carries over from the free-text facts (D3-D11).**
- Variety in the fit is what generalises: prompt formats (C4), sentences around a subject (D5), question wordings
  (D9). A decision model served through another prompt builder already showed the gap (C2: 0.725 on dev, 0.630 as
  served).
- What the edit must ignore has to be in the fit with its own share of the loss: look-alike names (D2, D11) and
  ordinary text (D6).
- Write at the token that belongs to the subject alone (D11). D1 wrote at the product name's last token; product
  names that share a last word would meet the same leak. Not measured in the multiple-choice format.
- Check regressions on the edit's own look-alikes, at size, beside the control (G5). For a decision model that
  means other tasks' test sets, the share of changed answers, calibration error and option-order flips.
- The space taken has a price of its own (D7, D8), paid on every request.

**Not established for a decision model.**
- The sealed look for the skill graft (C3).
- Facts beyond 48 names in the multiple-choice format, and whether the recipe of D9 and D11 helps there.
- Several grafts in one model (a skill and facts, or two companies).
- A head-to-head with a LoRA. Against the fact in the prompt the graft only ties at 48 names (H99); the size at
  which a prompt sheet fails and the graft still holds is not measured.
- Anything above 0.8B.

**Bottom line.** For a decision model the graft works, and in both cases measured a simpler route does as well or
nearly: facts stated in the prompt tie it at 48 names (H99), and label offsets at answer time give two thirds of
the skill gain (H101). Weight editing is worth using only when the skill or the facts must ship inside the weights
with no task tag, no extra component and no room in the prompt. It is a partial mitigation for one always-on
behaviour. It is not a way to raise general accuracy, and where the caller can tag the task, reading the frozen
model does better.

## The method as it stands

0. **Baselines first.** Before any edit, score the three routes that change no weight: a probe on the hidden state
   (A1), the knowledge stated in the prompt (H99), and one offset per label on the option logits (H101). The edit
   is then judged by what it adds over the best of them. For knowledge, `audit` asks every area closed book and
   with its fact in the prompt: a gap the line closes is a fact graft's job, a decision the line does not fix needs
   a skill graft on top of the facts (D12). The line in the prompt is the measurement, not the fix.
1. **Probe.** Is the skill missing or unused? Find one vector per label or fact by gradient descent with the
   model frozen; add it by hand. If that ceiling is low, change block or vector size before anything else. Fit
   each fact's vector on many question wordings (nine, three drawn per step: D9).
2. **Place.** Skill: the answer position, mid-depth (block 12 of 24). Fact: the last token that belongs to the
   subject alone, not a last word other subjects share (D11); early (block 4) for a multiple-choice read, deeper
   (block 8) and larger for free text.
3. **Fit a graft offline** on stored activations: the vector where the task or subject is, zero on other tasks'
   answers, other positions, look-alike subjects and ordinary text. Spread the fit rows over every prompt format
   and as many sentences per subject as you can; add jitter; give made-up names their own quarter of the
   stay-silent loss (D11).
4. **Paste** over neurons of that one MLP that the model misses least (chosen by their effect on the next-token
   loss on ordinary text: D8), with repair.
5. **Screen** on practice rows beside the control, with the regression check of G5, then **one look** at wordings,
   names and requests no fit saw. Refit from more than one start before calling one recipe better (G6).
6. **Skill only: add label offsets on top**, fitted once on the graft's own logits in the formats it was fitted
   on, or on about 200 labelled rows in the serving format (H104). They are answer-time numbers, not weights.

Harness: `wisetrim-lab graft` (prints the step-0 baseline and binds its file to the checkpoint), `explore`, `search`
(`QUICKSTART.md`), `audit`, `lookup`, `scout`. Steps marked D9 and D11 are in the research
scripts (`cf_iter/genfacts.py`, `spec.py`, `score.py`), not yet in the harness command.

## Limits

- One model family at 0.8B. Greedy decoding. One seed per fit everywhere except the facts recipe on its dev set,
  refitted from three starts (G6); the vectors themselves were fitted once.
- The label-offset results (H101, H104) are on one company task whose commonest label is 31% of rows; on a task
  with even labels the offsets have less to fix. The offsets are not in the weights.
- C3 (the skill graft on the general model) rests on practice rows and five comparison sets; its sealed look has
  not been made. The prompt formats were added after seeing the one-format failure.
- Facts are made-up, one per subject. Not tested: two facts about one subject, a subject mentioned mid-conversation,
  a fact that contradicts something the model believes, edits stacked over time.
- At 100 facts the arm for the held-out look was chosen on screen questions after two documented deviations from
  the first plan (arms added). The look itself was taken once.
- The space cost (D7, D8) is smaller than first reported and still not zero. A graft spread over several blocks is
  untested. Drift numbers before H88 were measured in bfloat16 and include its rounding floor.
- The recipe of D11 had one confirming look (H98) and passed. Its parts were each compared on one fact set (D9 as
  weights on seed 13 only). From by hand to weights 22 of 300 answers are still lost. Against the control, user
  requests still drift (11 against 2 changed confident positions). Ten relations, so intervals over relations rest
  on ten clusters.
- D3 to D11 are free-text answers on the public base; none of it has been run in the decision model's
  multiple-choice format (section H).
- D12 to D15 are one day's work on made-up web-shop facts: one fit or build each, 120 rows a set, no sealed look.
  The lookup of D14 is `wisetrim-lab lookup` (one fact per subject; the two-facts-per-product build that was
  scored is the research script `cf_iter/h117g_grow.py`); it widens one block, the command has run on a toy model
  only, and removal and change of a fact (a key deleted or replaced) are not run. The offline number for a skill graft does
  not predict its score (D15).
- No head-to-head with a LoRA. Against the facts stated in the prompt the graft only ties, at 48 names in the
  multiple-choice format (H99); the free-text facts have no such comparison. Free-text facts are a research script
  (`cf_iter/genfacts.py`), not yet a harness command.

## Outside work this was checked against

| Source | What it does | What we found |
|---|---|---|
| "Weight-space programming" (blog) | removes one direction from 64 columns | the starting idea: edits remove obstacles |
| Beaker, "Adventures in weight-space programming" (blog, 2026-11-08) | a language model reads the weights of the same public model and rescales or rewrites single neurons; one neuron doubled takes MATH-500 from 8% to 37%, equal to banning one token | its neuron claim reproduces on our copy (layer 22 neuron 573, cosines with " Wait" +0.57 / -0.45 / +0.48). Its conclusion, that always-on edits strengthen what the model already does, matches A-C; the next step it names, edits that switch on only when relevant through a neuron's gate and up rows, is the graft (C3, D) |
| `dspy-wsp`, "Weight-Space Programming with DSPy" (Cmpnd blog, 2026-11-13) | a frontier model edits the decision head or last block of five decision models by closed-form ridge fits on the benchmark's practice cases: +1.9 to +16.1 points on 400 held-out cases of the same benchmark | read, not run here. Two of its five edits turn low-contribution neurons into gated corrections, the carrier of C3, placed at the head. Its last-block edit on a language-model-style decision model is the case of A5. Its own notes call the head edits "close to fitting a linear probe on features the model already computes" (our F1, stored in the head). It reports 25 to 47 of 300 validation cases made worse and no check on another task, on reordered options or on calibration. Options to add: its control that only shifts each question's option preference, and Typed Decisions as a public yardstick |
| "Weight-Space Reading" (alphaXiv, 2026-11-13) and its `wsr` toolkit | language models predict what a weight edit will do to five behaviours from the weights alone, with no forward pass; 27B and 9B readers and targets | read from the abstract page and the README, not run here. Weights helped only the strongest reader on its own weights (balanced accuracy 0.578 to 0.730 on subtle edits) and readers called a change on 53 to 88% of edits that did nothing. It supports the rule here that an edit's effect is measured beside a control, never argued from the weights. Its caution that one run per cell gives optimistic intervals applies to our one seed per fit (Limits) |
| DAWE, `bandr-ai/dawe` (GitHub, 2026-11) | an agent skill plus patch tools: one ridge solve shifts one output token's score at mapped hidden states and by zero at preservation states (2,557 and 5,064 weights of a Qwen3.5-4B fine-tune); a function-calling format broken by a new harness goes 73.5 to 85.8 and 20.1 to 88.2 on 204 held-out items, the old format unchanged | read, not run here (its checkpoint is not published). Its edit is a readout-row write: in our multiple-choice format that is the case of A5, which fails once options are reordered. Taken from it: a strength sweep on development rows, which found our graft already at its peak (H103), and a graft file now refuses a checkpoint it was not built for (`edits.rows_sha`). It names a constant-bias control and has not run it; ours is H101. It has one run per cell and no baseline that changes no weight |
| embedding.in closed-form edit (blog) | least-squares write at the last block | reproduces with fixed option letters only (A5) |
| `engine_transfer` (Kaggle notebook) | closed-form writes into 512 answer-specific columns at three late layers | its column rule and forgetting check are harness options; did not help on our task (E) |
| `qwen0.8B-wsp` (GitHub) | facts for free generation, spread over five layers | its benchmark: 5 of 10 published, 8 of 10 with the graft (D3) |
| faiss `e_means` | fast k-means at scale | cluster-balanced protection; no gain at our pool size (E) |
| `owl-persona-neurons` (GitHub) | trains additions to one existing neuron for a persona | same carrier, trained through the model; our offline-fit counterpart of "change, do not overwrite" lost to overwriting (H87). A behaviour written at template tokens without training is untested |
