# 8. Baselines, scale check and inside-the-model probes

*Added 2026-11-22. Code written and checked on CPU; the model runs have not been done yet.*

Two pieces of work:
1. **Baselines and evaluation:** one sealed test set, one comparison table, the 7B model, and a ceiling run.
2. **Inside-the-model analysis:** can the hidden ball's motion be read out of the model's internal states?

## The sealed test set: eval14

- **What it is:** 300 new motion-mode twin pairs (seed base 310,000,000, never used before), built with the same strict rules as eval10–13.
- **Rule:** nobody tunes anything on eval14. Rule parameters come from train8 + train9, and probes use train9.
- **Generate it once and share the files.** Don't regenerate it on each machine. The renderer is not bit-identical across platforms (the repository's own fingerprint test fails on a Mac), so two machines would otherwise test on slightly different videos.

Generate it (CPU, about 10 minutes) from `workspace/` with `SPATIAL_LLM_WORK=$PWD PYTHONPATH=../src` set:

```bash
python ../src/scenes_modes.py eval14 300
```

Then copy `workspace/sts_data/eval14/` to whoever runs the GPU jobs.

## The comparison table

Every row is scored on eval14 with the same twin accuracy (both twins right; random 25%, last frame only 0%). Every script writes into `workspace/notebook_runs/`, so one command prints the whole table:

```bash
python ../src/self_notebook.py --summary
```

| Row | Command | Needs |
|---|---|---|
| Plain 3B | `python ../src/baselines.py model --model 3b` | GPU, about 16 GB (a free Colab T4 should work for this inference-only run) |
| Plain 7B (scale check) | `python ../src/baselines.py model --model 7b`; on a free 16 GB T4 add `--quant 4bit`, on Kaggle's free 2x T4 add `--multi_gpu` | L4 / A100, or a free T4 in 4-bit |
| 3B in 4-bit (check for the 4-bit 7B) | `python ../src/baselines.py model --model 3b --quant 4bit` | free T4 |
| Model W (repo's 5.3% row) | `python ../src/baselines.py model --model 3b --lora w1k_s0.pt --name model_w` | GPU, plus `w1k_s0.pt` from the pipeline |
| Answers-only training | `python ../src/self_notebook.py --arm answer_only` | A100 |
| Agent with notebook: calculator alone | `python ../src/baselines.py calc --src est` | CPU, plus `eval14_est_tracks.json` (see below) |
| Agent with notebook: model reads the notebook | see "Agent rows" below | GPU, plus the pipeline's record LoRA |
| Trained on agent traces, one pass, no notebook | `python ../src/self_notebook.py --arm trace_all --teacher agent` | A100, plus agent traces |
| Trained on agent traces, frame by frame, no notebook | `python ../src/self_notebook.py --arm notebook --teacher agent` | A100, plus agent traces |
| **Ceiling:** trained on exact traces | `python ../src/self_notebook.py --arm notebook --teacher exact` (and `trace_all`) | A100 |
| Calculator on exact positions | `python ../src/baselines.py calc --src exact` | CPU only |

- **The plain-model rows also run a "last frame only" control:** the last frame repeated 8 times, which gives both twins identical inputs. Turn it off with `--no_lastframe`.
- **Agent vs. exact traces:** `--teacher agent` trains on the notebook agent's own traces: the change-aware rule run on the measuring part's *estimated* positions, about 67% correct, so its notes and answers have errors. `--teacher exact` runs the same rule on exact positions, about 100%. The gap between the two rows is what the teacher's errors cost.
- **Scoring is the same for both teachers:** every run's note errors are measured against exact notes.

### Agent rows and agent traces need the existing pipeline (GPU)

From `workspace/` on the GPU machine, run the repository stages first:

```bash
python ../run.py data && python ../run.py cache && python ../run.py model_w && python ../run.py estimator && python ../run.py record_lora && python ../run.py rules
```

This gives `train8_est_tracks.json` and `train9_est_tracks.json` (the agent traces) and the tuned rule parameters. Then add eval14:

```bash
python ../src/precache.py eval14:600 && python ../src/est_infer.py eval14:600
```

The agent (record LoRA reading the notebook's sentence) on eval14, then importing it into the table:

```bash
python ../src/sts.py run --arm lora --seed 1 --n_eval 600 --eval_split eval14 --n_train 0 --init_lora r1_lsq_s1.pt --text_state --hist last1 --est_tracks eval14 --state_rule ca --dist_text append --out res_agent_eval14.jsonl
```

```bash
python ../src/baselines.py from_sts --file res_agent_eval14.jsonl --name agent_notebook
```

If the pipeline can't be run in time, the `--teacher exact` rows and every plain baseline still work without it.

**On a free T4 (no A100):** section F of the Colab notebook runs only the parts needed for the agent teacher tracks and the eval14 agent score: image features for train3/train8/train9/eval14, the estimator (`state_estimator.py --report ''`), `est_infer.py`, and `state_rules.py --rules ca --report ''`, then `baselines.py calc --src est`. It needs `train3_data.zip` (3,000 ordinary videos + their exact tracks) in Drive. On GPUs without native bfloat16 (T4, V100) the model now loads in float16 (`SPATIAL_LLM_DTYPE` overrides). This path is untested on a T4.

## Inside-the-model analysis

The question: does the model internally know where the hidden ball went? The twins share an identical last frame, so anything a probe reads about the hidden ball must come from earlier frames.

[src/probe_hidden.py](../src/probe_hidden.py) fits linear probes on hidden states (every 4th layer). It uses three summaries per layer: the last prompt token, the mean of the last frame's image tokens, and the mean of all image tokens. Probes use ridge regression with 5-fold cross-validation, with each twin pair kept in one fold.

| Measure | Chance / reference | Meaning |
|---|---|---|
| `changed_pairwise` | 50% | Given both twins, can the probe tell which one changed motion? |
| `hidden_p7_err_m` | vs. the error of just using the last-seen position | Where is the hidden ball now? If the probe is no better than "last seen", the model anchors (hypothesis 1) |
| `twin_diff_corr` | 0 | Does the predicted position *differ* between twins the right way? |
| `hidden_v_r2` | 0 | The hidden ball's final velocity |
| `visible_p7_err_m` | small | Positive control: the ball that is still visible |

Commands. Extraction is forward passes only; fitting is CPU and takes seconds, so feature files can be made on a GPU and fitted on the Mac:

```bash
python ../src/probe_hidden.py extract --name base3b
```

```bash
python ../src/probe_hidden.py extract --name base3b_lastframe --input lastframe
```

```bash
python ../src/probe_hidden.py extract --name model_w --lora w1k_s0.pt
```

```bash
python ../src/probe_hidden.py extract --name base7b --model 7b
```

```bash
python ../src/probe_hidden.py fit --name base3b
```

```bash
python ../src/probe_hidden.py table
```

- **Run `fit` once per extracted name.**
- **Run the permutation test before quoting the best layer.** The best of 30 layer/pool settings is optimistic. `python ../src/probe_hidden.py perm --name base3b --n_perm 200` (CPU, about 7 minutes) repeats the same best-of-30 search 200 times with the twins randomly swapped within each pair. It reports the chance level for "the best of 30" (`null_95`) and a p-value. Quote the best number with its p-value.
- **7B without a big GPU:** `extract --model 7b --quant 4bit` on a free T4, or `--multi_gpu` on Kaggle's 2x T4. If you use 4-bit, also run the 3B in 4-bit and check it matches the unquantized 3B.
- **The `lastframe` control must come out at chance** (pairwise 50%, correlation 0). If it doesn't, something leaks.
- **Any 3B checkpoint works with `--lora`:** model W, the record LoRA `r1_lsq_s1.pt`, `notebook_runs/*/lora.pt`, or a teammate's LoRA if it is saved in the same format (a list of A/B tensors, r=16, attention only).
- **Probing the notebook-trained checkpoints is the most interesting comparison.** If frame-by-frame training works, does the hidden ball's motion become readable inside the model?

## Who runs what

This Mac has 8 GB of memory, and the 3B model alone needs about 7.5 GB, so **no model runs here**.

| Machine | Jobs |
|---|---|
| **Mac (CPU)** | Generate eval14 (and train8/train9 if wanted) and share them; `baselines.py calc`; `probe_hidden.py fit` / `table`; `self_notebook.py --summary` on copied results |
| **Free Colab T4 (16 GB), inference only** | Plain 3B baseline, model W baseline, 3B probe extraction (`--dtype float16`) |
| **L4 / A100 (teammate, friend, Colab Pro, or a university GPU cluster)** | 7B baseline and probe; all training runs; the pipeline stages for the agent rows |

**On Colab:** [notebooks/07_colab_progress_check.ipynb](../notebooks/07_colab_progress_check.ipynb) runs sections A (3B baseline + probes, free T4), B (7B, L4/A100) and C (training, A100). It reads `eval14_sealed.zip`, `train_data.zip` and `code_for_colab.zip` from `MyDrive/spatial_llm/`, checks the eval14 checksums, and saves every result to Drive after each run.

**Most urgent if GPU time is scarce:**
1. Plain 3B and 7B baselines.
2. `notebook --teacher exact`, the ceiling run, which needs no pipeline.
3. Base-3B probe and its last-frame control.
4. The agent-trace rows once the pipeline has run.

## Known limits

- **Untested on GPU.** Model loading, generation and hidden-state extraction were only checked on CPU with stand-ins. The first GPU run of each script is the real test; use `--n_pairs 10` (baselines and probes) or `--quick` (training) first.
- **The plain baselines use the processor's image path,** not the repository's cached features. They should match (the cache was validated equal), but small numerical differences are possible.
- **One seed by default.** Report the 95% ranges.
