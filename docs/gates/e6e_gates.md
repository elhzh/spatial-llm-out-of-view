# E6e pass rules: help only the step the student is stuck on (written 2026-11-29, before any code)

Design and prior research: plan section E6e (E6e.1-E6e.10), reviewed by you on 2026-11-29. Novelty dossier
`pilot/e6e/NOVELTY_DOSSIER_E6e.md`.

## Why this test

**Plain version.** In E6d, showing the 7B helper the 3B student's answer made the 7B agree with it. E6e passes on a
different signal: *which small step the student cannot do*. When the 3B is unsure, the 7B splits the question into
2-4 small questions (no answers). The 3B answers each and we record how sure it is. Only the small question it is
least sure of goes to the 7B, in a fresh session with just the picture and that small question, so the 7B never sees
a guess. Code puts the 7B's short answer into a fixed template, and the 3B answers the whole question. The test asks
three things: does this beat our best note so far; does the student's own uncertainty pick a better step than a
random one; and is the step it is least sure of really the step where help changes the answer?

**Technical version.** Student-located, helper-blind sub-question routing. Prior support (details in the plan,
E6e.2-E6e.3, E6e.9): confidence-gated visual decomposition (Khan et al. 2310.17050; Zhang et al. 2409.19339);
repairing the lowest-confidence step (SSR 2511.10621; SMART 2504.09923; SplitReason 2504.16379); answering
sub-questions blind to the first answer (Chain-of-Verification; Socratic-MCTS 2506.08927); confidence-filtered visual
sub-answers (ReCoVERR 2402.15610); Monte Carlo value of an intermediate step (VinePPO 2410.01679). Our own motivation:
E6d anchoring (wrong draft kept 51% vs 16% on d4).

## Data and models (fixed)

- Items: the E6a items, all 400 per domain (d1 video Perception Test, d2 VSR, d3 ChartQA, d4 Visual CoT GQA);
  calibration 100 + scoring 300 as in E6a; groups (video or image) as in E6a.
- Student Qwen2.5-VL-3B, helper Qwen2.5-VL-7B, bf16, the same frames / image sizes as E6a. One model on the GPU at a
  time.
- First pass: the E6a `S` answer and confidence (no rerun).

## Pipeline

1. **Split (7B).** Prompt: image + question + 2-3 fixed examples per domain (written before the run, from the
   calibration items' question types only, never their answers); "Write 2 to 4 short questions, one per line, that
   must be answered to answer this question. Do not answer them." Greedy, prefill `1.`, at most 80 new tokens. Parse:
   numbered lines ending in "?", 2-4 kept (more than 4: first 4). Parse failure: the item uses the E6d focused note
   (counted as a failure in S0).
2. **Locate (3B).** For each sub-question q_i: the 3B answers with image + q_i only (at most 12 tokens, greedy);
   confidence c_i = mean probability of the answer tokens. Calibration items only: 3 extra samples at temperature
   0.7, agreement-based confidence (SSR-style), reported, not used.
3. **Help (7B, blind).** For step k: a new context built from the image and the string q_k only (asserted in code: no
   student output, no main-question answer); "Answer in at most 15 words."; greedy, prefill `Answer:`, at most 24 new
   tokens. Run for **every** step (needed for controls and the diagnostic); the method uses k* = argmin_i c_i.
4. **Answer (3B).** Main question + note, scored by `e6a.correct`. Note forms, filled by code (A_k = 7B's answer to
   q_k; a_i = the 3B's answers):
   - N1: `Fact: A_k`
   - N1b: `You were unsure about: q_k. A larger model answered: A_k.`
   - N2: N1b + `Your answers to the other steps: q_i: a_i; ... Use the larger model's answer for that step; your other
     answers may need updating if they depend on it.`
   - N3: N2 with each step's confidence (`(NN% sure)`) after a_i.
5. **Trigger.** The pipeline is run on all items. The triggered method answers with `S` when S's confidence >= tau and
   with the note otherwise. tau is chosen by **5-fold cross-fitting** (folds by domain + group, seed 7, as E4-lite):
   on 4 folds, tau maximising the method's accuracy over the grid {0.3, 0.4, ..., 0.9, 1.0 (= always split)}, applied
   to the 5th. So every item is scored with a tau not chosen on it.

## Arms (per domain, 400 items)

| arm | note | role |
|---|---|---|
| S | none (E6a) | baseline |
| 7B alone | (E6a) | baseline |
| S + focused note | E6d focused note, all items | best note so far (control for G6e) |
| **weakest step, N2, triggered** | **the method** | G6e |
| weakest step, N1 / N1b / N3, triggered | other forms | reported (which form) |
| weakest step, N2, always split | tau = 1.0 | reported (effect of the trigger) |
| random step, N1b | one step chosen with seed 7 | G6e-loc control |
| weakest step, N1b | | G6e-loc method side |
| highest-confidence step, N1b / N2 | | reported |
| random step, N2 | | reported |
| all steps, N1b-style / N2-style | every A_k listed | reported (more tokens, no choice) |
| wrong note, N1b / N2 | A_k replaced by the 7B's answer to the same-index step of another item in the domain (seed 7) | reported (right->wrong) |
| irrelevant note, N1b / N2 | another item's q and A | reported |
| diagnostic: each step, N1b | one pass per step | G6e-diag |

The random-step and highest-step N1b arms are taken from the diagnostic passes (no extra runs).

The primary form (N2) and the primary comparison were fixed here before any run, following the reviewer's advice
(test the code-filled template first). Other forms are reported, not gated.

## Pass rules (per domain, paired bootstrap over groups, 10,000 resamples, 95% intervals, all 400 items)

- **G6e (main).** Weakest step, N2, triggered − S + focused note (E6d): lower bound > 0 in **>= 2 of 4 domains**.
- **G6e-loc (the student's uncertainty picks the step).** Weakest step N1b − random step N1b, both always split:
  lower bound > 0 in **>= 2 of 4 domains**.
- **G6e-diag (the claim carrier).** Among items with >= 2 sub-questions where some step helps
  (max_k Delta_k > 0, Delta_k = P(right answer | N1b note on step k) − P(right answer | no note), from the student's
  probability of the correct option / answer string), the share where argmin-confidence = argmax Delta: bootstrap
  lower bound above the chance rate (mean of 1/K over those items) in **>= 2 of 4 domains**.
- **G6e-7B (reported with a gate, secondary).** Weakest step, N2, triggered − 7B alone: lower bound > 0 in >= 2 of 4
  domains. (On still pictures the 7B alone has won every test so far; this records whether E6e changes that.)

**Reported, not gated:** each arm vs S and vs 7B alone; right->wrong and wrong->right vs S; mean time per question
counting every 7B call and every image reading (from the run logs, as E6a/E6d); helper tokens written; tokens and
accuracy by number of sub-questions (2, 3, 4); the accuracy-vs-time frontier with the 7B alone; calibration of c_i
(reliability bins) and AUC of c_i for "Delta_i > 0"; the oracle ceiling (always choosing argmax Delta); the chosen tau
per fold; SSR-style confidence vs token-probability confidence (calibration items).

**Reading the outcome.**
- G6e-diag and G6e-loc pass: the student can locate the step it is stuck on, and helping only that step is useful;
  E6f (training the splitter and the student) is justified.
- G6e-diag passes but G6e misses: the location is right but the note form or one step is not enough; next is the
  trained student (E6f b).
- G6e-diag misses: the 3B's confidence does not find its bottleneck; a learned locator (E6f) or a different signal
  is needed, and the sub-question idea as run here is not supported.
- G6e passes but G6e-loc misses: the gain comes from splitting and blind short answers, not from the student's
  uncertainty.

## Stop rules

- **S0 (split format).** On the 100 calibration items per domain, >= 90% of splits parse into 2-4 sub-questions. One
  prompt fix allowed (applied to all domains alike); otherwise that domain is dropped and reported.
- **S0b (split audit, before the full run).** 50 calibration items per domain, read by me from the text: each
  sub-question (a) is not a copy of the main question, (b) does not state an answer, (c) is relevant to the main
  question; also (d) the 7B's step answers are in the 15-word format. Reported; if < 70% of splits meet (a)-(c), stop
  and ask before the full run. Whether a sub-question is answerable from the picture is not judged here (I do not view
  every image); the diagnostic measures usefulness instead.
- **S1 (memory).** One model at a time on the 24 GB GPU (7B about 16 GB).
- **S2 (time).** Estimate 3-3.5 h in total; if the projection after the first domain (video) is over 5 h, stop and ask.
- **S3 (blindness).** Code asserts that the step-3 prompt contains only the image, the instruction and q_k; any
  violation stops the run.

## Change before any real run (2026-11-29, after the smoke test)

The smoke test showed the 7B's last sub-question often restates the main question ("Seen from the camera, is the
plant to the right of the umbrella?"), so the 7B's answer to that step is its answer to the main question, which the
note must not carry (plan E6e.3). My own examples had such a final step. Fixed before the S0/S0b checks: the examples
no longer contain a restating step, the prompt says "Do not repeat the question itself", and any sub-question that
contains the main question or shares >= 75% of its content words is **dropped** from the split (counted per domain;
if fewer than 2 steps remain, the item uses the E6d focused note, as for a parse failure). This also replaces the
first S3 code check, which stopped the first check run on a chart split that copied the main question (no student
output was involved). Second change, same time: with only 2-step examples the 7B wrote exactly 2 steps for all 200
video and photo items, so one 3-step example was added per domain (2-4 steps stays the rule). The S0/S0b checks were
rerun from scratch after both changes. The gates are unchanged.

**S0 result before the prompt fix and the one allowed fix (2026-11-29, your choice).** Splits kept with 2-4 steps:
video 100%, photos 96%, charts 85% (fail), small details 65% (fail). The 75% word-overlap rule dropped real chart
steps ("value for Democrats" / "value for Republicans" in a sum question), and on small details the second step was
usually the question itself. The one prompt fix, applied to all domains: the prompt now says the questions "are
needed before the final answer. The last question must not ask for the final answer itself, and no question may
repeat or reword the question"; dropping is narrowed to near-copies (contains the question, or >= 90% of its content
words); a new reported measure, **leak rate**, counts how often a step answer contains the 7B-alone answer to the main
question (yes/no first word for photos; the chosen option's text for video; the answer string for open questions).
The checks were rerun from scratch; a domain still under 90% is dropped, as the rules say.

**S0/S0b after the fix, and your decision (2026-11-29).** S0: video 100%, photos 100%, charts 96%, small details 89%
(under 90%). S0b, my reading of 50 splits per domain: video about 84%, charts about 88%, photos about 66% (the 3rd
step usually rewords the statement), small details about 62% (under 70%). You chose to **keep all four domains**
(89%, 66% and 62% are close to the thresholds, which were our own choices, not values from prior work) and to add a
**leak rule**: a step whose 7B answer carries the 7B-alone answer to the main question (photos: the answer starts
with yes/no; video: it contains the chosen option's text; charts / small details: it contains the answer string) is
never used for the note. Weakest, surest, random and all-steps arms are taken over the non-leaking steps; if no step
is left, the item uses the E6d focused note (counted). The diagnostic G6e-diag is computed over the non-leaking steps
(chance = 1 / number of non-leaking steps). Gates unchanged: >= 2 of 4 domains. On the calibration splits, the method
is used on 99 / 100 / 90 / 85% of items (video / photos / charts / small details); the rest fall back to the focused
note, which pulls the method's result toward the control. Reported: share of items used, share where every step
leaks, leaking steps per item.

## Result (full run, 2026-11-29, 15:22-18:07)

**G6e: MISS (1 of 4: d2 +5.2 [1.7, 9.0]). G6e-loc: MISS (1 of 4: d1 +3.8 [0.5, 7.0]). G6e-diag: MISS (0 of 4).
G6e-7B: MISS (0 of 4).** Table `pilot/e6e/E6E_table.md`; extras `pilot/e6e/e6e_extras.json`; write-up
`pilot/e6e/E6E_RESULTS.md`.
- % right, N2 weak triggered (video / photo / chart / detail): 42.0 / 88.2 / 77.0 / 40.5; focused 49.8 / 83.0 /
  76.0 / 37.5; S 43.0 / 86.5 / 74.2 / 41.0; 7B alone 42.5 / 89.8 / 79.8 / 41.8.
- Diagnostic: least-sure step = most helpful step 35.0 / 45.5 / 39.5 / 48.4% vs chance 37.0 / 47.8 / 38.9 / 41.1%;
  AUC 0.50-0.51. Help rate by step confidence is flat. SSR-style agreement does no better (calibration items).
- Reported: triggered method vs S +1.8 [0.0, 3.7] photos, +2.8 [0.5, 5.2] charts; call rate 4-32%; an irrelevant
  note scores about the same as the real note; oracle best step 56.3 / 90.9 / 80.1 / 45.3% (optimistic, max over
  about 3 draws).
- S0/S0b as logged above; S1 15.9 GB; S2 video 62 min, projection under 4.1 h, total 2 h 45 min; S3 no violation.

## Deviations allowed without asking

None for the gates. A smoke test (n = 3) and the S0/S0b checks on calibration items (< 30 min) run before the full
run; the full run needs your go.

## Files

Code `src/e6e.py` (reads `<workspace>/e6a/` and `<workspace>/e6d/`, writes `<workspace>/e6e/<domain>/`), run scripts
`pilot/run_e6e_smoke.sh`, `pilot/run_e6e_full.sh`; outputs `E6E_table.md`, `e6e_summary.json`,
`e6e_diag.json`, write-up `pilot/e6e/E6E_RESULTS.md`.
