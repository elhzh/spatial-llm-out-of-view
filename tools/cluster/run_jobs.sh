#!/usr/bin/env bash
# Runs the remaining GPU jobs on one A100, in priority order. Every job is skipped if its result already exists, so
# after a time limit or crash just submit again. Run from the work folder (the one holding sts_data/).
#   bash run_jobs.sh                 # everything: smoke train seed1 7b big probes
#   bash run_jobs.sh train           # only some groups
#   DRY_RUN=1 bash run_jobs.sh       # print what would run
set -uo pipefail
REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
WORK=${SPATIAL_LLM_WORK:-$PWD}
export SPATIAL_LLM_WORK=$WORK PYTHONPATH=$REPO/src
cd "$WORK"
FAILED=()

py() { if [ -n "${DRY_RUN:-}" ]; then echo "    python src/$*"; else python "$REPO/src/$@"; fi; }
# job <label> <file that exists when done> <script> [args...]
job() {
  local label=$1 marker=$2; shift 2
  if [ -e "$WORK/$marker" ]; then echo "skip  $label (done: $marker)"; return 0; fi
  echo "=== $label   $(date '+%F %T')"
  if ! py "$@"; then echo "FAILED $label"; FAILED+=("$label"); return 1; fi
}
nb() { echo "notebook_runs/$1/eval_eval14.json"; }

check_inputs() {
  local ok=1
  [ -f eval14_SHA256SUMS.txt ] || { echo "missing eval14_SHA256SUMS.txt: unzip eval14_sealed.zip here"; ok=0; }
  [ -d sts_data/train8 ] && [ -d sts_data/train9 ] || { echo "missing sts_data/train8 or train9: unzip train_data.zip here"; ok=0; }
  for f in train8_est_tracks.json train9_est_tracks.json state_rules_results.json; do
    [ -f "$f" ] || { echo "missing $f (from Drive results/agent_tracks/)"; ok=0; }
  done
  [ $ok = 1 ] || exit 1
  # the sealed test set must be byte-identical to the shared copy
  python - <<'PY' || exit 1
import hashlib
bad = sum(hashlib.sha256(open(f'sts_data/{r}', 'rb').read()).hexdigest() != h for h, r in (l.split() for l in open('eval14_SHA256SUMS.txt')))
print('eval14 checksum mismatches:', bad); raise SystemExit(bad > 0)
PY
}

smoke() {   # a few minutes; if this fails nothing else is worth running
  job "smoke test" "$(nb trace_all_agent_mix0.5_s0_quick)" self_notebook.py --arm trace_all --teacher agent --mix_direct 0.5 --quick \
    || { echo "Smoke test failed: stopping. Send the output above."; exit 1; }
}
train() {   # section C, in order of importance
  job "answers only"                "$(nb answer_only_s0)"                self_notebook.py --arm answer_only
  job "trace_all agent + direct"    "$(nb trace_all_agent_mix0.5_s0)"     self_notebook.py --arm trace_all --teacher agent --mix_direct 0.5
  job "trace_all exact + direct"    "$(nb trace_all_exact_mix0.5_s0)"     self_notebook.py --arm trace_all --teacher exact --mix_direct 0.5
  job "notebook agent"              "$(nb notebook_agent_s0)"             self_notebook.py --arm notebook --teacher agent
  job "notebook exact"              "$(nb notebook_exact_s0)"             self_notebook.py --arm notebook --teacher exact
}
seed1() {   # second seed of the key comparison
  job "answers only, seed 1"             "$(nb answer_only_s1)"            self_notebook.py --arm answer_only --seed 1
  job "trace_all agent + direct, seed 1" "$(nb trace_all_agent_mix0.5_s1)" self_notebook.py --arm trace_all --teacher agent --mix_direct 0.5 --seed 1
}
b7() {      # 7B at full precision (only 4-bit so far)
  job "7B baseline"        "$(nb baseline_7b)"           baselines.py model --model 7b
  job "7B probe features"  probe_runs/base7b/feats.npz   probe_hidden.py extract --name base7b --model 7b
  job "7B probe fit"       probe_runs/base7b/fit.json probe_hidden.py fit --name base7b
  job "7B permutation"     probe_runs/base7b/perm.json   probe_hidden.py perm --name base7b --n_perm 200
}
big() {    # do bigger models have the same problem? (baseline + last-frame control; the 7B is in b7)
  local mem ngpu q32=() q72=()
  mem=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1); mem=${mem:-0}
  ngpu=$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')
  [ -n "${DRY_RUN:-}" ] && { mem=81920; ngpu=1; }
  [ "$mem" -ge 75000 ] || q32=(--quant 4bit)                      # 32B: bf16 on 80 GB, 4-bit on 40 GB
  if [ "$mem" -ge 75000 ]; then q72=(--quant 4bit)                 # 72B: 4-bit on one 80 GB card
  elif [ "$ngpu" -ge 2 ]; then q72=(--quant 4bit --multi_gpu)      # or 4-bit split over two 40 GB cards
  else q72=(); fi
  job "32B baseline" "$(nb baseline_32b${q32[0]+_4bit})" baselines.py model --model 32b ${q32[@]+"${q32[@]}"}
  if [ ${#q72[@]} -gt 0 ]; then
    job "72B baseline" "$(nb baseline_72b_4bit)" baselines.py model --model 72b "${q72[@]}"
  else echo "skip  72B baseline (needs an 80 GB A100 or two GPUs; this one has ${mem} MiB)"; fi
}
probes() {  # does training on traces change what the model represents?
  for pair in answer_only_s0:ft_answer_only trace_all_agent_mix0.5_s0:ft_trace_agent_mix trace_all_exact_mix0.5_s0:ft_trace_exact_mix \
              notebook_agent_s0:ft_notebook_agent notebook_exact_s0:ft_notebook_exact; do
    local run=${pair%%:*} nm=${pair##*:}
    if [ ! -f "notebook_runs/$run/lora.pt" ] && [ -z "${DRY_RUN:-}" ]; then echo "skip  probe $nm (no checkpoint yet)"; continue; fi
    job "probe $nm features" "probe_runs/$nm/feats.npz"    probe_hidden.py extract --name "$nm" --lora "notebook_runs/$run/lora.pt"
    job "probe $nm fit"      "probe_runs/$nm/fit.json" probe_hidden.py fit --name "$nm"
    job "probe $nm perm"     "probe_runs/$nm/perm.json"    probe_hidden.py perm --name "$nm" --n_perm 200
  done
}

[ -n "${DRY_RUN:-}" ] || check_inputs
groups=("$@"); [ ${#groups[@]} -gt 0 ] || groups=(smoke train seed1 b7 big probes)
for g in "${groups[@]}"; do
  case $g in smoke|train|seed1|big|probes) $g ;; 7b|b7) b7 ;; *) echo "unknown group $g (smoke train seed1 7b big probes)"; exit 2 ;; esac
done
[ -n "${DRY_RUN:-}" ] || { py self_notebook.py --summary; py probe_hidden.py table; }
if [ ${#FAILED[@]} -gt 0 ]; then echo "FAILED: ${FAILED[*]}"; exit 1; fi
echo "all requested jobs done. Send back notebook_runs/ and probe_runs/."
