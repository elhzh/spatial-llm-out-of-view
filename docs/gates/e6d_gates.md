# E6d pass rules: a note written for the student's doubt (written 2026-11-28, before any code)

## Why this test

**Plain version.** So far the 7B helper has written its note without knowing anything about the 3B student: it sees
the picture and the question and describes what it thinks matters. The note can be true and still useless to the
student. E6d lets the student go first: the 3B gives its draft answer (and, for multiple choice, the two options it
is torn between), and the helper is asked for *only the fact that settles that doubt*. If notes are useful when they
carry what the student lacks, this short, targeted note should beat the general note. A second control asks the
helper for "the fact that decides the question" without telling it anything about the student, so we can see whether
the student's doubt is what makes the difference, or just the instruction to be brief and focused.

**Technical version.** Student-conditioned feedback: the helper is conditioned on the student's first-pass state
(top-2 options and confidence for closed questions; the draft answer and confidence for open ones), as in critique
of a specific draft (CRITIC, 2305.11738) and asking for the missing sub-fact rather than a full description
(Self-Ask, 2210.03350); a small model handing specific decisions to a large one (Co-LLM, 2403.03870). Motivation in
our own data: E6a's 7B note's Answer line is about as accurate as the 7B alone, yet the note breaks many right
student answers (d4: 41 broken, 22 fixed), so the helper knows enough but does not target the student's error; the
oracle of {3B, 7B} per question is 7-11 points above either model on still pictures (E4-lite). E6b selected among
samples of one general prompt and gained nothing, so the content, not the selection, must change.

## Data and models (fixed)

- Items: the E6a items, all 400 per domain (d1 video Perception Test, d2 VSR, d3 ChartQA, d4 Visual CoT GQA); groups
  as in E6a (video or image).
- Student Qwen2.5-VL-3B, helper Qwen2.5-VL-7B, bf16, greedy, the same frames / image sizes as E6a.
- Student first pass ("draft"): the E6a `S` answer and confidence. For d1 (three options) the full option
  probabilities are recomputed with the same prompt (checked: same top option as E6a on >= 99% of items).

## Arms

| arm | helper sees | note |
|---|---|---|
| S | - | none (E6a) |
| 7B alone | - | the 7B answers (E6a) |
| S + general note | picture, question | E6a note, "Facts <= 30 words / Answer" (E6a) |
| S + general facts | picture, question | E6a note with its Answer line removed |
| **S + directed note** (the method) | picture, question, **student's draft** | "Fact:" <= 25 words: the fact that settles the student's doubt |
| S + focused note (control) | picture, question | "Fact:" <= 25 words: the fact that decides the question |

Helper prompts (prefill "Fact:", at most 48 new tokens):
- **directed, multiple choice:** "A smaller model is answering this question about the video. It is unsure between
  (X) ... and (Y) ... . In at most 25 words of plain statements, state only the fact in the video that decides
  between these two options."
- **directed, yes/no:** "... It thinks the statement is true/false (NN% sure). In at most 25 words of plain
  statements, state only the fact in the photo that shows whether the statement is true."
- **directed, open:** "... It answered 'DRAFT' (NN% sure). In at most 25 words of plain statements, state only the
  fact in the chart/photo that shows whether this answer is right, and if it is not, what the right answer is."
- **focused (all):** "... In at most 25 words of plain statements, state only the fact in the <media> that decides
  the answer to this question."

Time per question: directed = student draft (`S.ms`) + note + student answer; focused and general = note + student
answer; 7B alone = its answer. Tokens: helper-written tokens.

## Pass rules (per domain, 400 items, paired bootstrap over videos/images, 10,000 resamples, 95% intervals)

- **G6d (main).** S + directed − S + general note: lower bound > 0, with the directed note's median length <= the
  general note's, in **>= 2 of 4 domains**.
- **G6d-s (the student's doubt matters).** S + directed − S + focused: lower bound > 0 in **>= 2 of 4 domains**.
- **Reported, not gated:** each arm vs S and vs 7B alone; answers fixed / broken vs S; time and tokens per arm; the
  per-domain frontier (accuracy vs time) including the 7B alone.

**Reading the outcome.**
- G6d and G6d-s pass: notes help when they carry what this student lacks; the helper must be coupled to the student.
- G6d pass, G6d-s miss: brevity and focus on the question help, not the student's state.
- G6d miss: targeting the note at the student's doubt does not make it more useful than a general note; on still
  pictures, handing off to the 7B remains the better use of the helper.

## Stop rules

- **S0 (format).** On the 100 calibration items per domain, >= 95% of directed and focused notes start with "Fact:",
  are non-empty after it, and have <= 40 words. One prompt fix is allowed, applied to both notes alike; otherwise that
  domain is dropped and reported.
- **S1 (memory).** One model at a time on the 24 GB GPU (7B about 16 GB, as in E6a).
- **S2 (time).** Estimate about 1-1.5 h in total; if the projection after the first domain is over 1.5x, stop and ask.

## Files

Code `src/e6d.py` (reads `<workspace>/e6a/`, writes `<workspace>/e6d/<domain>/`), run script `pilot/run_e6d_full.sh`;
outputs `E6D_table.md`, `e6d_summary.json`.

## Result (full run, 2026-11-28, 12:32-13:29)

**G6d: MISS (1 of 4: d4 only, +5.2 [0.8, 9.8]). G6d-s: MISS (0 of 4).** Table `pilot/e6d/E6D_table.md`; write-up
`pilot/e6d/E6D_RESULTS.md`.
- Directed - general: d1 -0.8, d2 -0.5, d3 +1.5, d4 +5.2. Directed - focused: -2.5, +0.8, +1.5, +1.0 (all CIs span 0).
- Diagnostic (after the run): the directed note makes the student keep a wrong draft more often (d4 51% vs 16% for
  the general note; d2 70% vs 52%) and break fewer right answers (d4 17% vs 35%): the helper anchors on the draft.
- Not gated: the focused note on d1 gives 49.8% (+6.8 [0.8, 12.5] vs S) at 18 tokens and 1.19 s.
- S0 100% everywhere; S1 15.8 GB; S2 57 min. Draft check: 93.2% (not 99%) top-option match on d1, all differences
  exact bf16 ties; the named pair is unchanged.
