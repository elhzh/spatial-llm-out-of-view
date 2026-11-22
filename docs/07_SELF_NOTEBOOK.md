# 7. Self-notebook: teaching the model to keep the notebook itself

*Added 2026-11-22. Code written and checked on CPU; not yet run on a GPU.*

## The question

The professor's critique: the notebook (fixes A–C) is a harness. Take it away and the model is as bad as before (5%).
His suggestion: use the harness to **teach** the model, then compare the model with and without that teaching, with no notebook at test time.

A teammate already tried one version: training on the harness's steps with all 8 frames shown at once. It reached 8.1% twin accuracy, with positions off by 0.79 m. A probe found the model reads a ball's position in **one** frame almost as well as our measuring part (0.095 m vs 0.10 m).

**Hypothesis.** The model fails at combining 8 frames in one pass, not at reasoning about motion. If it updates its own written note **one frame at a time**, distilling the harness works.

## The three arms

All three use the same training videos (train8 + train9, 1800 videos), the same LoRA, and the same harness targets. At test time none of them gets the tracker, the measuring part or the calculator.

| Arm | Training input → target | What it tests |
|---|---|---|
| `answer_only` | 8 frames + question → answer word | Does supervision on answers alone teach motion? (the missing matched control) |
| `trace_all` | 8 frames + question → 8 notes + forecast + answer | Distilling the harness in **one pass** (close to the teammate's SFT) |
| `notebook` | frame *t* + its previous note → updated note, for *t* = 0..7; then last frame + t=7 note + question → forecast + answer | Distilling the harness **frame by frame** (new) |

The note, in the camera's axes at that frame (x = metres right, z = forward):

```
t=7. green: not seen; est (-2.24, +2.23) moving (+0.07, -0.29). yellow: seen (-1.24, +6.61); est (-1.24, +6.61) moving (-0.08, +0.69).
```

- **seen**: what this frame shows. This is perception.
- **est**: where the ball is now, extrapolated while hidden. This is carrying motion forward, the subject of hypothesis 1.
- **Where the targets come from:** the change-aware rule (`state_rules.CAState`) run causally on positions. `--teacher agent` (the default) uses the notebook agent's estimated positions, so its notes contain the agent's errors; it needs `train8/train9_est_tracks.json` from `python run.py estimator`. `--teacher exact` uses exact positions and answers 100% of 96 twin questions on 40 fresh pairs: this is the ceiling run. See [08_BASELINES_AND_PROBES.md](08_BASELINES_AND_PROBES.md).
- **Training on imperfect notes:** half the training notes carry ±0.10 m of noise, so the model learns to update notes that aren't exact, like its own at test time.

## How to run it

You need a CUDA GPU with 24 GB or more (A100 recommended) and the data. From the repository root:

```bash
python run.py data
```

That generates every split, about 1.5 CPU hours. You only need train8, train9 and the sealed test set eval14 (generate eval14 once and share it; see [08_BASELINES_AND_PROBES.md](08_BASELINES_AND_PROBES.md)). To generate just those:

```bash
mkdir -p workspace && cd workspace && SPATIAL_LLM_WORK=$PWD PYTHONPATH=../src python ../src/scenes_modes.py train9 300 && SPATIAL_LLM_WORK=$PWD PYTHONPATH=../src python ../src/scenes_modes.py eval14 300 && SPATIAL_LLM_WORK=$PWD PYTHONPATH=../src python ../src/sts.py gen --split train8 --n 600
```

Then run from `workspace/`, with `SPATIAL_LLM_WORK=$PWD PYTHONPATH=../src` set:

```bash
python ../src/self_notebook.py --arm notebook --teacher exact --quick
```

The quick run is a smoke test: 24 training videos, 6 test pairs, a few minutes. **Run this first.** The training and generation code was only checked on CPU, so this is where processor or `generate()` problems would show up.

Then the real runs, in order of priority for a progress check:

```bash
python ../src/self_notebook.py --arm notebook
```

```bash
python ../src/self_notebook.py --arm trace_all
```

```bash
python ../src/self_notebook.py --arm answer_only
```

```bash
python ../src/self_notebook.py --arm answer_only --epochs 0
```

```bash
python ../src/self_notebook.py --summary
```

`--epochs 0` is the untrained model. `--summary` prints one table of every finished run.

Useful options: `--n_eval_pairs 100` for a faster test (wider ranges), `--epochs 2`, `--seed 1` for a second seed, `--eval_only path/lora.pt` to re-test a saved LoRA, and `--eval_split eval11` for another fresh set.

If `state_rules_results.json` exists in the workspace (from `python run.py rules`, which needs the full pipeline), its tuned parameters are used for the targets. Otherwise defaults are used, and the run records which.

**Time, roughly.** These are estimates, not measured. Notebook training is about 18,000 short examples (one image each), probably 20–40 min on an A100. Testing it means 8 note generations per video for 600 videos plus the final answers, probably 15–30 min. `trace_all` trains on fewer but longer examples, with similar totals.

## What it reports

Each run writes `workspace/notebook_runs/<arm>_s<seed>/`:
- `eval_eval14.json`: the summary and example outputs (read these to see what the model writes);
- `rows_eval14_<variant>.json`: per-question rows, which `python ../src/m_pairacc.py <file>` can also score;
- `lora.pt` and `train_log.json`.

| Number | Meaning |
|---|---|
| `twin_acc` [95% range] | Both twins right. Random guessing 25%, last frame only 0% |
| `same_answer_both_twins` | % of pairs where the model gave both twins the same answer (teammate's SFT: 81%) |
| `seen_median_m` | Median error of the positions the model writes for visible balls. Compare with 0.095 m (probe, one frame) and 0.79 m (teammate, 8 frames) |
| `est7_median_m` | Error of its t=7 estimate, including hidden balls: is motion carried forward? |
| `twin_acc_stop/reloc/turn` | By kind of change |
| `unparsed` | % of outputs with no readable answer (counted as wrong) |

The notebook arm reports two variants:
- **`chain`** uses its own notes all the way. This is the headline number.
- **`oracle_note`** gets the harness's exact t=7 note. If `oracle_note` is high but `chain` is low, the notes are the bottleneck. If both are low, the final reasoning step is.

## How to read the outcome

| Result | Reading |
|---|---|
| notebook ≫ trace_all ≈ answer_only | Supports the hypothesis: the bottleneck is combining frames in one pass, and frame-by-frame distillation works |
| notebook ≈ trace_all, both low, `seen` error small | Reading is fine, but updating the note or forecasting fails. Look at `est7` and `oracle_note` |
| `seen` error large even frame by frame | The model can't write positions as text, even from one frame. Revisit the probe result |
| `oracle_note` low | The forecast arithmetic is the bottleneck, not tracking |

Any of these is a result you can present. A next step after a positive result: GRPO on twin rewards starting from the notebook LoRA, using `src/passk_probe.py` first to check there is signal.

## Known limits

- **One seed and one epoch by default.** Report the 95% ranges; add `--seed 1` if time allows.
- **The arms don't use the same compute.** They see the same videos and the same harness information, but the notebook arm runs more forward passes per video, since it is called 8 times.
- **The camera's speed and turn rate are in every prompt** (as in the teammate's SFT and the harness). The model doesn't have to estimate its own motion.
- **Simulated videos only**, like the rest of the repository.

## Update 2026-11-22: scored with no notebook at test time

The professor's critique is that a notebook the model is handed is a harness, not a smarter model. So every trained run is now also scored with **no notes at test time** (variant `direct`: 8 frames + the plain question, nothing else), the same input the plain 3B gets (3.7% on eval14).

- **`--mix_direct 0.5`** (notebook and trace_all arms): half the questions also get a direct-answer training example, so the model learns to answer without writing notes. Run directory gets `_mix0.5`.
- **The main comparison:** `trace_all --teacher exact --mix_direct 0.5` vs `answer_only`, both scored `direct`. Same videos, same questions, same steps; the only difference is whether the harness's traces were in the training targets.
- **The mechanistic check:** probe both checkpoints (`probe_hidden.py extract --lora .../lora.pt`, then `fit` and `perm`). The plain models already carry weak motion information they don't use (70%, p < 0.01). If the traces help, the hidden ball should become more readable after trace training than after answers-only training.
- `--direct_only` skips the note-writing evaluations (faster).
