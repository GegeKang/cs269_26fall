#!/bin/bash
# Run one of the remaining jobs. Every job is resumable: results already in results/cache are skipped.
# Usage: bash scripts/run_job.sh replays | agentpex | agentpex-students
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
PY=.venv/bin/python
case "${1:-}" in
  replays)            # Job 1: the guarded stream replays still missing (1 GPU, ~1-2 h on an A10G)
    for task in spam triage; do for setup in labels labels_reasoning filtered; do for tau in 0.9 0.95 0.99; do
      $PY -m eval.run_students --task $task --setups $setup --part B --tau $tau --min-holdout 20
    done; done; done ;;
  agentpex)           # Job 2: AgentPex trace filter (1 x 48 GB GPU, e.g. g6e.xlarge, ~2-3 h)
    bash filter/agentpex_full.sh ;;
  agentpex-students)  # Job 3: needs Job 2's data/*_agentpex*.json(l) (1 GPU, ~1-2 h)
    for f in data/spam_agentpex.jsonl data/triage_agentpex.jsonl; do [ -f $f ] || { echo "missing $f (run Job 2 first)"; exit 1; }; done
    for task in spam triage; do
      $PY -m eval.run_students --task $task --setups filtered_agentpex --part A
      for tau in 0.9 0.95 0.99; do
        $PY -m eval.run_students --task $task --setups filtered_agentpex --part B --tau $tau --min-holdout 20
      done
    done ;;
  *) echo "usage: $0 replays | agentpex | agentpex-students"; exit 1 ;;
esac
echo "job $1 done; new results:"; ls -t results/cache | head -12
