#!/bin/bash
# Submit from the work folder:  sbatch tools/cluster/job.sbatch [groups...]
# Edit the partition (and account, if your cluster needs one) for your cluster. Resubmit after a time-out: finished jobs are skipped.
#SBATCH --job-name=spatial-llm
#SBATCH --partition=CHANGE_ME          # an A100 partition, e.g. gpu / gpu_requeue / kempner
##SBATCH --account=CHANGE_ME           # uncomment if required
#SBATCH --gres=gpu:1                   # some clusters want gpu:a100:1 or --constraint=a100
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=spatial-llm-%j.log

# Activate the environment from setup (edit if you used conda/mamba instead of venv).
source "${VENV:-$HOME/spatial-llm-venv}/bin/activate"
export HF_HOME=${HF_HOME:-$PWD/hf_cache}          # model weights downloaded on the login node (see README)
export HF_HUB_OFFLINE=1                           # compute nodes often have no internet
nvidia-smi --query-gpu=name,memory.total --format=csv
cd "$SLURM_SUBMIT_DIR"
REPO=${REPO:-$SLURM_SUBMIT_DIR} bash "$SLURM_SUBMIT_DIR/tools/cluster/run_jobs.sh" "$@"
