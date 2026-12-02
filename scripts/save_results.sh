#!/bin/bash
# Save everything a job produced: commit results to the job's branch and push it to GitHub.
# If the push fails, pack the same files into a .tar.gz in $HOME so nothing is lost.
# Called automatically by run_job.sh (every 30 min and at the end); can also be run by hand:
#   bash scripts/save_results.sh <job>
set -uo pipefail
cd "$(dirname "$0")/.."
JOB=${1:?usage: save_results.sh <job>}
WHO=$(git config user.name | tr -cs 'A-Za-z0-9' '-' | sed 's/-*$//' | tr 'A-Z' 'a-z')
BRANCH="results/${JOB}-${WHO:-unknown}"
PATHS="results/cache data results/ec2_logs $(ls results/noise_*.json 2>/dev/null | tr '\n' ' ')"  # only existing files: one missing path makes git add add nothing
STAMP=$(date -u +%Y%m%d-%H%M%S)

git add -A $PATHS 2>/dev/null
if git diff --cached --quiet; then
  echo "[save] nothing new to save"
else
  git commit -q -m "${JOB}: results as of ${STAMP} UTC ($(hostname))" && echo "[save] committed to $BRANCH"
fi

# Never prompt for credentials (the job runs unattended): without them, fail fast and fall back to the tarball
if GIT_TERMINAL_PROMPT=0 git push -q -u origin "HEAD:refs/heads/$BRANCH" 2>/tmp/save_push.err; then
  echo "[save] pushed to origin/$BRANCH"
else
  TAR="$HOME/cs269_${JOB}_${WHO:-unknown}_${STAMP}.tar.gz"
  tar -czf "$TAR" $PATHS 2>/dev/null
  echo "[save] PUSH FAILED ($(head -1 /tmp/save_push.err)). Saved a copy instead: $TAR"
  echo "[save] copy it to your laptop with:  scp -i <key.pem> ubuntu@<instance-ip>:$TAR ."
fi
