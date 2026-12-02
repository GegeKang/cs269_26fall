#!/bin/bash
# Phase 3b: run Microsoft AgentPex on the first 1,500 teacher traces of each task, with a local
# open model served by vLLM (no external API is called). Writes, for each task:
#   data/{task}_agentpex.jsonl       per-trace AgentPex scores and reasoning
#   data/{task}_agentpex_meta.json   model, GPU and wall-clock GPU hours (used to price the filter)
#
# Usage (from the repo root, on a GPU machine set up by scripts/ec2_setup.sh):
#   bash filter/agentpex_full.sh                 # both tasks
#   TASKS="triage" bash filter/agentpex_full.sh  # one task
#   VARIANT=noisy TASKS=spam bash filter/agentpex_full.sh   # injected-noise traces (filter/inject.py)
#                                                # -> data/spam_noisy_agentpex.jsonl, data/spam_noisy_agentpex_meta.json
# Optional env: AGENTPEX_MODEL (default Qwen/Qwen2.5-32B-Instruct-AWQ, fits one 48 GB GPU),
#               N_GPUS (tensor parallel size, default 1), WORK (scratch dir, default ./agentpex_run)
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
MODEL=${AGENTPEX_MODEL:-Qwen/Qwen2.5-32B-Instruct-AWQ}
N_GPUS=${N_GPUS:-1}
TASKS=${TASKS:-"triage spam"}
VARIANT=${VARIANT:-}
WORK=${WORK:-$REPO/agentpex_run}
SHARDS=${SHARDS:-24}
PAR=${PAR:-24}
AGENTPEX_COMMIT=2ccae0a   # the version we reviewed (MIT license)
mkdir -p "$WORK"

# 1. AgentPex source (pinned) and its own venv
if [ ! -d "$WORK/agentpex" ]; then
  git clone -q https://github.com/microsoft/agentpex "$WORK/agentpex"
  git -C "$WORK/agentpex" checkout -q "$AGENTPEX_COMMIT"
fi
# AgentPex names each eval file by a millisecond timestamp, so parallel workers that finish in the same
# millisecond overwrite or garble each other's file (we lost ~400 triage evals this way). Name it by
# trace id instead: one worker per trace, so names are unique. Idempotent; fails loudly if the code moved.
python3 - "$WORK/agentpex/src/test_gen.py" <<'EOF'
import sys
from pathlib import Path
p = Path(sys.argv[1]); src = p.read_text()
old = ('        eval_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]\n'
       '        individual_file = artifact_path / f"test_eval_{eval_id}.json"\n')
new = ('        eval_id = str(trace_data.get("trace_id", trace_index))  # patched: unique per trace\n'
       '        individual_file = artifact_path / f"test_eval_{eval_id}.json"\n')
if new not in src:
    if src.count(old) != 1:
        sys.exit("AgentPex patch failed: eval file naming code not found (different AgentPex commit?)")
    p.write_text(src.replace(old, new))
    print("patched AgentPex: eval files named by trace id")
EOF
[ -x "$WORK/agentpex-venv/bin/python" ] || { uv venv -q --python 3.12 "$WORK/agentpex-venv"; uv pip install -q --python "$WORK/agentpex-venv/bin/python" -r "$WORK/agentpex/requirements.txt"; }
PY=$WORK/agentpex-venv/bin/python

# 2. Local OpenAI-compatible server (localhost only)
VLLM=$REPO/.venv-vllm/bin/vllm
"$VLLM" serve "$MODEL" --host 127.0.0.1 --port 8000 --served-model-name agentpex-llm \
  --tensor-parallel-size "$N_GPUS" --max-model-len 16384 --gpu-memory-utilization 0.90 > "$WORK/vllm.log" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true' EXIT
until grep -q "Application startup complete" "$WORK/vllm.log"; do
  if ! kill -0 $VLLM_PID 2>/dev/null; then echo "vLLM failed:"; tail -20 "$WORK/vllm.log"; exit 1; fi
  sleep 10
done
echo "vLLM ready ($MODEL on $N_GPUS GPU)"

export DEFAULT_LLM=ollama:agentpex-llm OLLAMA_URL=http://127.0.0.1:8000/v1
export AGENTPEX_SRC=$WORK/agentpex/src PYTHONPATH=$WORK/agentpex/src
# Only the evaluators that apply to single-step classification traces: transition/forbidden-edge specs
# need multi-step tool sequences, and fini_state often returns incomplete output that zeroes the gated min.
export EVAL_TECHNIQUES_FILTER=output_spec_eval,arg_groundedness_eval,arg_spec_eval,plan_eval,aggregation_eval
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)

for TASK in $TASKS; do
  START=$(date +%s)
  NAME=${TASK}${VARIANT:+_$VARIANT}   # spam, or spam_noisy
  IN=$REPO/data/agentpex/${NAME}_traces.json
  [ -f "$IN" ] || (cd "$REPO" && .venv/bin/python -m filter.agentpex_convert --task "$TASK" --limit 1500 ${VARIANT:+--variant $VARIANT})
  W=$WORK/$NAME; mkdir -p "$W"
  [ -f "$W/artifact_dir.txt" ] || $PY "$REPO/filter/agentpex_run.py" analysis --input "$IN" --work "$W"
  PIDS=()
  for k in $(seq 0 $((SHARDS-1))); do   # resumable: finished traces are skipped
    $PY "$REPO/filter/agentpex_run.py" augment --input "$IN" --work "$W" --shards "$SHARDS" --shard "$k" > "$W/augment_$k.log" 2>&1 &
    PIDS+=($!)
  done
  wait "${PIDS[@]}"
  echo "$NAME augmented: $(ls "$(cat "$W/artifact_dir.txt")" | grep -c test_run_ours)"
  (cd "$WORK/agentpex/src" && $PY cli.py --skip-sample --gen-eval --input-test-result "$(cat "$W/artifact_dir.txt")" \
      --num-parallel-evals "$PAR" > "$W/eval.log" 2>&1)
  EVAL_DIR=$(sed "s/\x1b\[[0-9;]*[a-zA-Z]//g" "$W/eval.log" | grep "saved successfully in" | tail -1 | sed "s/.*saved successfully in //" | tr -d "[:space:]")
  $PY "$REPO/filter/agentpex_run.py" collect --input "$IN" --work "$W" --eval-dir "$EVAL_DIR" --out "$REPO/data/${NAME}_agentpex.jsonl"
  END=$(date +%s)
  printf '{"model": "%s", "gpu_name": "%s", "n_gpus": %s, "wall_seconds": %s, "gpu_hours": %s}\n' \
    "$MODEL" "$GPU_NAME" "$N_GPUS" $((END-START)) "$(python3 -c "print(round(($END-$START)*$N_GPUS/3600, 4))")" > "$REPO/data/${NAME}_agentpex_meta.json"
  echo "$NAME done: $(wc -l < "$REPO/data/${NAME}_agentpex.jsonl") traces scored"
done
