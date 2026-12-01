# Handoff: remaining GPU jobs (run on AWS EC2)

Most of the project is done and cached in this repo, so the remaining jobs only add files.
Each job below is independent (except Job 3, which needs Job 2's output), resumable (finished
results in `results/cache/` are skipped), and makes **no Bedrock calls** (the Bedrock budget is
spent: $18.60 of the $20 cap, see `data/spend.json`). Please do not change hyperparameters in
`common/config.py` or `compile/t5_student.py`, so new results stay comparable with the cached ones.

## Already done (in the repo)

| What | Where |
| --- | --- |
| Both 3,000-call streams, every teacher call (label, reasoning, tokens, cost, latency), votes, labels-only cost probe | `data/` |
| Haiku checker verdicts on the first 1,500 traces per task | `data/{task}_verifier.jsonl` |
| Sample-efficiency runs (3 setups x N = 10/100/1000 x 2 tasks), zero-shot Decider, stream replays | `results/cache/` |
| AgentPex inputs (our traces in AgentPex's format) | `data/agentpex/` |

## Remaining jobs

| Job | Command | Instance | Time | Approx. cost | Adds |
| --- | --- | --- | --- | --- | --- |
| 1. Missing stream replays (4 runs) | `bash scripts/run_job.sh replays` | `g5.xlarge` (1x A10G 24 GB) | 1-2 h | ~$2 | `results/cache/B_*_guard20.pkl` |
| 2. AgentPex trace filter | `bash scripts/run_job.sh agentpex` | `g6e.xlarge` (1x L40S 48 GB) | 2-3 h | ~$5 | `data/{spam,triage}_agentpex.jsonl`, `data/*_agentpex_meta.json` |
| 3. Students trained on AgentPex-filtered traces | `bash scripts/run_job.sh agentpex-students` | `g5.xlarge` | 1-2 h | ~$2 | `results/cache/A_*_filtered_agentpex_*.pkl`, `results/cache/B_*_filtered_agentpex_*` |

Job 3 starts after Job 2's files are merged (pull `main` first). Jobs 1 and 2 can run at the same time.

AgentPex note: Job 2 uses Microsoft AgentPex (`github.com/microsoft/agentpex`, MIT, pinned to commit
`2ccae0a`) with a local `Qwen/Qwen2.5-32B-Instruct-AWQ` served by vLLM on `127.0.0.1` only; no
external API is called. To use a bigger model on a bigger instance, set e.g.
`AGENTPEX_MODEL=Qwen/Qwen2.5-72B-Instruct N_GPUS=2` (needs 2 x 80 GB).

## Steps

1. **AWS prerequisites (once).** Your account needs EC2 permissions and a GPU quota: in Service Quotas,
   "Running On-Demand G and VT instances" must be at least 4 vCPUs (new accounts often start at 0;
   request an increase, approval can take hours to days). EC2 usage is covered by the course credits.
2. **Launch.** AMI: *Deep Learning OSS Nvidia Driver AMI GPU PyTorch (Ubuntu 22.04)*. Instance type from
   the table. Storage: 100 GB gp3 (150 GB for Job 2). Security group: SSH from your IP only.
3. **Set up and run** (inside `tmux` so a dropped SSH session does not stop the job):
   ```bash
   git clone https://github.com/GegeKang/cs269_26fall && cd cs269_26fall
   bash scripts/ec2_setup.sh            # Job 2: bash scripts/ec2_setup.sh --vllm
   tmux new -s job
   bash scripts/run_job.sh replays      # or agentpex / agentpex-students
   ```
   If the instance is interrupted, run the same command again; it continues where it stopped.
4. **Return the results** on a branch and open a pull request:
   ```bash
   git checkout -b results/<job>-<your-name>
   git add results/cache data
   git commit -m "Add <job> results"
   git push -u origin HEAD
   ```
5. **Terminate the instance** in the EC2 console when the job is done (a stopped GPU instance still bills
   for its disk, and a running one bills by the hour).

## After all jobs are merged

```bash
python -m eval.report        # tables (results/tables.md), summary.json and figures
```
then re-run `JIT_Compilation_Pipeline.ipynb` and update `report.md` with the final numbers.
