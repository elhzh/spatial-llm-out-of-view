# Running the remaining GPU jobs on a cluster (one A100)

`run_jobs.sh` runs, in order: a smoke test, the five training runs of Colab section C, a second seed of the two key
runs, the 7B baseline and probe at full precision, the 32B and 72B baselines, and probes of every trained checkpoint. Each job is skipped if its
result already exists, so after a time limit or crash, submit again.

## 1. Files (one work folder, e.g. on scratch)

Unzip these into the work folder:
- `code_for_colab.zip` gives `src/`, `tools/cluster/` and `requirements.txt` (the code lives in the work folder).
- `eval14_sealed.zip`: the sealed test set. Never regenerate it; the script checks its checksums.
- `train_data.zip`: train8 + train9 videos.

Copy these from Drive `results/agent_tracks/` into the work folder: `train8_est_tracks.json`, `train9_est_tracks.json`,
`state_rules_results.json`.

If any runs already finished on Colab, copy Drive `results/notebook_runs/` and `results/probe_runs/` into the work
folder too, so they are skipped.

## 2. Environment (login node, once)

```bash
python -m venv ~/spatial-llm-venv && source ~/spatial-llm-venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu124   # pick the CUDA build that matches the cluster
pip install -r requirements.txt
```

Download the model weights (about 7.5 GB + 16 GB), from the work folder:

```bash
HF_HOME=$PWD/hf_cache python -c "from huggingface_hub import snapshot_download as d; [d(m) for m in ('Qwen/Qwen2.5-VL-3B-Instruct', 'Qwen/Qwen2.5-VL-7B-Instruct')]"
```

For the `big` group (the professor's question: do bigger models have the same problem?) also download the 32B
(~66 GB) and 72B (~146 GB; it is loaded in 4-bit but downloaded in full). Check scratch space first:

```bash
HF_HOME=$PWD/hf_cache python -c "from huggingface_hub import snapshot_download as d; [d(m) for m in ('Qwen/Qwen2.5-VL-32B-Instruct', 'Qwen/Qwen2.5-VL-72B-Instruct')]"
```

The 4-bit loading needs `pip install bitsandbytes`. An 80 GB A100 runs the 32B unquantized and the 72B in 4-bit; a
40 GB A100 runs the 32B in 4-bit and skips the 72B (unless the job has two GPUs: `#SBATCH --gres=gpu:2`).

## 3. Run

Check what will run:

```bash
DRY_RUN=1 bash tools/cluster/run_jobs.sh
```

Edit the `--partition` line in `job.sbatch`, then from the work folder:

```bash
sbatch tools/cluster/job.sbatch
```

Or only some groups: `sbatch tools/cluster/job.sbatch smoke train` (groups: smoke, train, seed1, 7b, big, probes). For the bigger models alone: `sbatch tools/cluster/job.sbatch big`.
Watch it with `tail -f spatial-llm-<jobid>.log`.

If the smoke test fails, everything stops: send the log.

## 4. Send back

The folders `notebook_runs/` and `probe_runs/` (small, except the `lora.pt` checkpoints at ~30 MB each) and the
`.log` files.
