#!/bin/bash
# Run one of the remaining jobs (see HANDOFF.md). Every job is resumable: results already in
# results/cache are skipped, so re-running the same command continues where it stopped.
#
# Results are saved automatically (scripts/save_results.sh): every 30 minutes while the job runs,
# and once more when it ends, fails or is interrupted. They go to the branch results/<job>-<your-name>.
#
# Usage: bash scripts/run_job.sh replays | agentpex | agentpex-students | noise
# Optional: SHUTDOWN_WHEN_DONE=1  stop the instance after the final save (you still terminate it later)
#           SKIP_PUSH_CHECK=1     run even if pushing to GitHub does not work (results then go to a .tar.gz)
set -euo pipefail
cd "$(dirname "$0")/.."
JOB=${1:-}
case "$JOB" in replays|agentpex|agentpex-students|noise) ;; *) echo "usage: $0 replays | agentpex | agentpex-students | noise"; exit 1 ;; esac

# ---- pre-flight: fail now, not after hours of GPU time ----
if [ -z "$(git config user.name)" ] || [ -z "$(git config user.email)" ]; then
  echo "Set your git identity first:"
  echo '  git config --global user.name "Your Name"; git config --global user.email "you@example.com"'
  exit 1
fi
WHO=$(git config user.name | tr -cs 'A-Za-z0-9' '-' | sed 's/-*$//' | tr 'A-Z' 'a-z')
BRANCH="results/${JOB}-${WHO}"
git checkout -q -B "$BRANCH"
if ! GIT_TERMINAL_PROMPT=0 git push -q --dry-run origin "HEAD:refs/heads/$BRANCH" 2>/dev/null; then
  echo "Cannot push to GitHub from this machine (see 'Push access' in HANDOFF.md)."
  [ "${SKIP_PUSH_CHECK:-0}" = 1 ] || exit 1
  echo "SKIP_PUSH_CHECK=1: continuing; results will be saved as a .tar.gz in \$HOME instead."
fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# ---- logging and automatic saving ----
mkdir -p results/ec2_logs
LOG="results/ec2_logs/${JOB}_$(date -u +%Y%m%d-%H%M%S)_$(hostname).log"
exec > >(tee -a "$LOG") 2>&1
echo "job $JOB on branch $BRANCH, log $LOG"
( while sleep 1800; do bash scripts/save_results.sh "$JOB"; done ) &
AUTOSAVE_PID=$!
finish() {
  status=$?
  pkill -P $AUTOSAVE_PID 2>/dev/null || true   # its pending `sleep`, which would otherwise linger
  kill $AUTOSAVE_PID 2>/dev/null || true
  echo "job $JOB finished with exit status $status; saving results"
  bash scripts/save_results.sh "$JOB"
  [ "${SHUTDOWN_WHEN_DONE:-0}" = 1 ] && { echo "stopping the instance"; sudo shutdown -h +1; }
}
trap finish EXIT

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
PY=.venv/bin/python
case "$JOB" in
  replays)            # Job 1: the guarded stream replays still missing (4 runs; finished ones are skipped)
    for task in spam triage; do for setup in labels labels_reasoning filtered; do for tau in 0.9 0.95 0.99; do
      $PY -m eval.run_students --task $task --setups $setup --part B --tau $tau --min-holdout 20
    done; done; done ;;
  agentpex)           # Job 2: AgentPex trace filter with a local model (vLLM on 127.0.0.1)
    bash filter/agentpex_full.sh ;;
  agentpex-students)  # Job 3: needs Job 2's files (merged into main) in data/
    for f in data/spam_agentpex.jsonl data/triage_agentpex.jsonl; do
      [ -f $f ] || { echo "missing $f: merge Job 2's results first (git pull origin main)"; exit 1; }
    done
    for task in spam triage; do
      $PY -m eval.run_students --task $task --setups filtered_agentpex --part A
      for tau in 0.9 0.95 0.99; do
        $PY -m eval.run_students --task $task --setups filtered_agentpex --part B --tau $tau --min-holdout 20
      done
    done ;;
  noise)              # Noise experiment (HANDOFF.md): students on injected-noise traces, AgentPex on them, then
                      # the AgentPex-filtered student. Students first, so their results are saved even if AgentPex fails.
    for task in ${NOISE_TASKS:-spam triage}; do
      [ -f data/${task}_noisy_traces.jsonl ] || $PY -m filter.inject --task $task
      $PY -m eval.noise_experiment --task $task
    done
    VARIANT=noisy TASKS="${NOISE_TASKS:-spam triage}" bash filter/agentpex_full.sh   # vLLM exits with it, freeing the GPU
    for task in ${NOISE_TASKS:-spam triage}; do
      $PY -m eval.noise_experiment --task $task   # adds noisy_agentpex; finished setups are cached
    done ;;
esac
echo "job $JOB done"
