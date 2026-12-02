# E4-lite pass rules: a router for today's student, from the E6a run records (written 2026-11-28, before any code)

## Why this test, and what it is not

**Plain version.** For every question, a receptionist (the router) decides one of four things: let the small model
(3B) answer alone, have the bigger model (7B) write it a note first, hand the question to the 7B, or (photos only)
give it the tools' note. E6a already tried every option on the same 1,600 questions (400 per domain: video, photos,
charts, small details) and recorded whether each was right and how long it took. So the router can learn from that
record in minutes, without running any model again. We check whether it beats the simplest sensible rule,
"in each domain, always do whatever is best in that domain", in accuracy, and whether it can match that rule's
accuracy for less time.

This is **exploratory and about today's student** (untrained, follows notes too easily). The full E4 is still run
after E2 and E3, on training-split records, with the E3 student. The E6a items used here must not be used to tune the
final E4.

**Technical version.** Offline contextual-bandit style evaluation with full counterfactual labels (every action was
executed on every item), as in the label construction of ToolVision (2608.08907) and ToolGate (2606.03054); a
learned deferral policy in the spirit of Co-LLM (2403.03870) and FrugalGPT-style cascades. Prior support: E6a showed
that the best action differs by domain (note on video, hand-off on still pictures) and that per-item "note never
hurts" ceilings are 7–13 points above the best fixed action, so per-item routing has room.

## Data (fixed)

- Records: `<workspace>/e6a/d{1,2,3,4}/student.json`, `notes_h7b.json`, `items_d*.json`; all 400 items per domain
  (calibration 100 + scoring 300), 1,600 in total.
- Groups (for folds and bootstrap): `domain + group` (the video or image), so no video or image is split.
- 5-fold cross-validation, folds assigned by group with a fixed seed (7); every reported number is on held-out folds.

## Actions and their measured time (per item, from the records)

| action | right? | time per question |
|---|---|---|
| ANSWER: 3B alone | `S` | `S.ms` |
| NOTE: 7B writes a note, 3B answers with it | `S+h7b` | `note_ms + S+h7b.ms` |
| HANDOFF: 7B answers alone | `alone` | `alone_ms` |
| TOOLS (d2 only): detector + depth note, 3B answers | `S+tools` | 260 ms (E1 domain 2: 1,990 s / 7,680 images) + `S+tools.ms` |

Scoring as in E6a (`e6a.correct`: exact option, ChartQA 5% rule, normalised open answers). Tokens: the helper's
written tokens (`note_tokens`) are reported next to time; time is the gated cost.

## Policies compared

1. **Fixed:** always ANSWER, always NOTE, always HANDOFF, always TOOLS (d2).
2. **B\*, domain rule (the baseline):** in each domain, the single action with the best training-fold accuracy (ties:
   cheaper). This is the best router that looks only at which domain the question is from.
3. **Confidence threshold (E6a style):** ANSWER if the 3B's confidence ≥ τ, else the domain's best non-ANSWER action;
   τ chosen on training folds for best accuracy.
4. **Question-only router (QO):** per action, a logistic regression predicts "right?" from the question alone:
   domain, question kind, number of words, hashed words (2^10 features). Picks argmax over actions of
   p(right) − λ · mean time of the action in that domain (training folds).
5. **Student-aware router (SA), the method:** QO's inputs plus the 3B's first-pass answer confidence. It must run
   the 3B first, so every non-ANSWER action also pays `S.ms`.
6. **Oracle:** the cheapest action that is right (ANSWER if none is right): the ceiling.

λ grid: 0 and 30 log-spaced values from 0.01 to 3 per second. A policy's "max-accuracy point" is λ = 0; its
"matched point" is the largest λ whose *training-fold* accuracy is within 1 point of B\*'s training-fold accuracy.

## Pass rules (pooled over 1,600 items; differences with 95% paired bootstrap over groups, 10,000 resamples)

- **G4L-acc.** SA at its max-accuracy point beats B\*: lower bound > 0.
- **G4L-cost.** SA at its matched point: accuracy ≥ B\* − 1 point (point estimate) **and** mean time ≤ 0.75 × B\*'s
  mean time.
- **G4L-sa.** SA beats QO at their max-accuracy points: lower bound > 0 (the student's confidence adds information
  that the question does not).
- **E4a check (from the plan).** Per domain, the AUC of the 3B's confidence for "NOTE or HANDOFF is right while
  ANSWER is wrong": ≥ 0.65 means a student-aware signal exists. Reported per domain; if < 0.65 everywhere, G4L-sa is
  expected to miss and that is reported, not a stop.

**Reading the outcome.**
- G4L-acc pass: per-question routing adds accuracy beyond a per-domain rule, for today's student.
- G4L-cost pass: the router buys the same accuracy for at least a quarter less time.
- Both miss: for today's student, "pick by domain" is all a router needs; the full E4 must show that a trained
  student (E3) changes this.

## Reported (not gated)

Per domain and pooled: accuracy, mean time, written tokens and action shares for every policy; the accuracy-vs-time
frontier (all λ) for QO and SA; the oracle; the confidence-threshold policy.

## Stop rules

- None for compute: CPU only, seconds. If the records are missing a field for any item, stop and report the count.

## Files

Code `src/e4lite.py` (reads `<workspace>/e6a/`, writes `<workspace>/e4lite/`): `E4LITE_table.md`,
`e4lite_summary.json`, `frontier.json`.

## Result (2026-11-28)

**G4L-acc MISS, G4L-cost MISS, G4L-sa MISS.** Table `pilot/e4lite/E4LITE_table.md`; write-up
`pilot/e4lite/E4LITE_RESULTS.md`.
- Pooled (1,600): B* 64.1% / 0.55 s; SA (max accuracy) 63.9 / 0.65, -0.2 [-1.3, 1.0]; QO 63.9 / 0.54; always 7B
  63.4 / 0.25; oracle 74.5 / 0.24.
- G4L-cost: the matched point (picked on in-sample training accuracy) chose lambda ~0.76: 61.6 / 0.20 s,
  -2.5 [-4.4, -0.6]. The frontier has 64.0 / 0.29 s (QO) and 64.1 / 0.38 s (SA) at lambda 0.048, but that point is
  not counted (choosing it would look at test folds). Lesson for E4: pick lambda by inner cross-validation.
- G4L-sa: -0.1 [-0.7, 0.6]. E4a AUC: d1 0.61, d2 0.84, d3 0.72, d4 0.64.
