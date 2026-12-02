# Handoff: remaining GPU jobs (run on AWS EC2)

> [!IMPORTANT]
> **NEW (Dec 2), Angelia: one more job, the noise experiment.** `git pull` first: it also fixes the
> parallel-eval bug that lost ~400 triage evals (AgentPex eval files are now named by trace id).
> On your g6e (or a new one, set up with `bash scripts/ec2_setup.sh --vllm`):
> ```bash
> git pull origin main
> SHUTDOWN_WHEN_DONE=1 bash scripts/run_job.sh noise     # ~4-5 h, ~$8-9; NOISE_TASKS=spam for half
> ```
> **No pull request needed:** the job pushes its results to a new branch, `results/noise-<your-name>`,
> automatically; just tell Gege when it is done. Details: [Noise experiment](#noise-experiment-does-agentpex-filtering-help-when-the-log-has-bad-traces) below.

Most of the project is done and cached in this repo, so the remaining jobs only add files.
Each job is resumable (finished results in `results/cache/` are skipped) and makes **no Bedrock
calls** (the Bedrock budget is spent: $18.60 of the $20 cap, see `data/spend.json`). Please do not
change hyperparameters in `common/config.py` or `compile/t5_student.py`, so new results stay
comparable with the cached ones.

## Instance

**Everyone uses the same setup: `g6e.xlarge`** (1 x NVIDIA L40S 48 GB, 4 vCPU, ~$1.86/h on demand),
the AMI *Deep Learning OSS Nvidia Driver AMI GPU PyTorch (Ubuntu 22.04)*, and a 150 GB gp3 disk.

**If launching fails with `InsufficientInstanceCapacity`** (AWS has no free g6e in that zone; this
happened to us in all of us-east-2 on Dec 1): try each availability zone (pick a different subnet in
the launch form), and if none works, use **`g5.xlarge`** (1 x A10G 24 GB, ~$1.01/h) instead. Jobs 1 and 3
run unchanged on it; for Job 2 the default 32B model does not fit in 24 GB, so start it with a smaller one:
```bash
AGENTPEX_MODEL=Qwen/Qwen2.5-14B-Instruct-AWQ bash scripts/run_job.sh agentpex
```
The model and GPU used are recorded in `data/*_agentpex_meta.json`, and the report prices each run at
the AWS rate of the GPU it actually used, so mixing instance types is fine.

Your AWS account may only allow some regions (ours, in a course organization, only allows us-east-2):
if launching fails with `UnauthorizedOperation`, try another region.

## Who does what

| | Angelia | Gege | Wendy |
| --- | --- | --- | --- |
| Work | **Job 2** (AgentPex), then **Job 3** on the same instance (done); **NEW: noise experiment** (`run_job.sh noise`) | **Job 1** (missing replays, done) | Draft the Results section of the report (no AWS needed) |
| Instance time / cost | ~3-5 h / ~$8, plus ~4-5 h / ~$8-9 for the noise experiment | ~1 h / ~$2 | none |
| Can start | now | now | now (the AgentPex rows are filled in after Angelia's results are merged) |

Angelia runs Job 3 right after Job 2 **on the same instance**: Job 2's output files are already there, so
there is no need to wait for a merge or launch a second machine:
```bash
SHUTDOWN_WHEN_DONE=0 bash scripts/run_job.sh agentpex           # Job 2 (keep the instance running)
SHUTDOWN_WHEN_DONE=1 bash scripts/run_job.sh agentpex-students  # Job 3, then stop the instance
```
Job 3 is saved to its own branch, which also contains Job 2's commits, so one pull request from the
Job 3 branch covers both (or open one per branch; either works).

Wendy works on her own laptop (no GPU or AWS needed):
```bash
git clone https://github.com/GegeKang/cs269_26fall && cd cs269_26fall   # or: git pull, once results are merged
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m eval.report     # writes results/tables.md, results/summary.json, results/figures/
```
then drafts the Results section from `results/tables.md` and `results/figures/` (the roadmap's Phase 6
lists what the report should cover). The report can already be started from the results in `main` today;
only the AgentPex rows change once Angelia's results are merged.

**Note for the report (triage AgentPex data):** about 400 triage eval files were lost because parallel
AgentPex workers wrote to the same `test_eval_*` filenames. `collect` read only the latest eval folder
(`small-branch`, 939 usable rows), so Angelia rebuilt the triage rows by hand: she merged `small-branch`,
`tall-crystal` and `calm-star` (newest first) and parsed corrupted files leniently. The 939-row version is
backed up on the instance. Mention this under Limitations (see `roadmap.md`, Phase 6).

## The jobs

| Job | Command | Time | Cost | Produces |
| --- | --- | --- | --- | --- |
| 1. Missing stream replays (4 runs) | `bash scripts/run_job.sh replays` | ~1 h | ~$2 | `results/cache/B_*_guard20.pkl` |
| 2. AgentPex trace filter | `bash scripts/run_job.sh agentpex` | ~2-3 h | ~$5 | `data/{spam,triage}_agentpex.jsonl`, `data/*_agentpex_meta.json` |
| 3. Students on AgentPex-filtered traces | `bash scripts/run_job.sh agentpex-students` | ~1-2 h | ~$3 | `results/cache/*filtered_agentpex*` |

Job 2 runs Microsoft AgentPex (`github.com/microsoft/agentpex`, MIT, pinned to commit `2ccae0a`) with a
local `Qwen/Qwen2.5-32B-Instruct-AWQ` served by vLLM on `127.0.0.1` only; no external API is called.

## One-time setup

1. **Repo access.** Gege adds you as a collaborator on `GegeKang/cs269_26fall` (GitHub, Settings ->
   Collaborators). Accept the invitation.
2. **GitHub token for pushing from EC2.** GitHub -> Settings -> Developer settings -> Fine-grained tokens ->
   Generate: repository access *Only select repositories* -> `GegeKang/cs269_26fall`, permission
   *Contents: Read and write*. Keep the token; you paste it once on the instance (step 5 below).
3. **AWS GPU quota.** EC2 console -> Service Quotas -> Amazon EC2 -> "Running On-Demand G and VT
   instances" must be **at least 4** (vCPUs) in your region. New accounts often have 0: request 4 or 8
   now, approval can take hours to days. EC2 usage is covered by the course credits.

## Running a job

4. **Launch** a `g6e.xlarge` with the AMI above, 150 GB gp3, and a security group that allows SSH from
   your IP only. SSH in: `ssh -i <key.pem> ubuntu@<instance-ip>`.
5. **Set up** (about 10 minutes):
   ```bash
   git clone https://github.com/GegeKang/cs269_26fall && cd cs269_26fall
   git config --global user.name "Your Name"
   git config --global user.email "you@example.com"
   git config --global credential.helper store
   git push --dry-run origin HEAD:refs/heads/test-access   # username = your GitHub name, password = the token
   bash scripts/ec2_setup.sh            # for Job 2:  bash scripts/ec2_setup.sh --vllm
   ```
6. **Run inside tmux**, so closing your laptop does not stop the job:
   ```bash
   tmux new -s job
   SHUTDOWN_WHEN_DONE=1 bash scripts/run_job.sh replays      # or: agentpex / agentpex-students
   ```
   Detach with `Ctrl-b d`, reattach later with `tmux attach -t job`. If the job is interrupted, run the
   same command again: it continues where it stopped.

## Saving results: automatic

You do not need to copy anything by hand. `run_job.sh` calls `scripts/save_results.sh`:

- **every 30 minutes** while the job runs, and **once more when it ends** (also on errors or Ctrl-C);
- it commits `results/cache/`, `data/` and the job log (`results/ec2_logs/`) to the branch
  **`results/<job>-<your-name>`** and pushes it to GitHub;
- if pushing fails, it writes the same files to `~/cs269_<job>_<name>_<time>.tar.gz` on the instance
  and prints the `scp` command to copy it to your laptop. Send that file to Gege.

You can also save at any moment by hand: `bash scripts/save_results.sh <job>`.

## When the job is done

7. On GitHub, open a **pull request** from your `results/<job>-<your-name>` branch into `main` and tell Gege.
8. **Terminate the instance** in the EC2 console (Instances -> select -> Instance state -> Terminate).
   `SHUTDOWN_WHEN_DONE=1` only *stops* it, which ends the hourly GPU charge but still bills the disk
   until you terminate.

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `VcpuLimitExceeded` when launching | GPU quota is 0: step 3 |
| `InsufficientInstanceCapacity` | no free GPUs of that type: see "Instance" above (other zone, or g5.xlarge) |
| `Cannot push to GitHub from this machine` | redo the `git push --dry-run` line in step 5 with your token; or run with `SKIP_PUSH_CHECK=1` and send the `.tar.gz` instead |
| `CUDA not available` in setup | wrong AMI: use the *Deep Learning OSS Nvidia Driver* AMI |
| Job 2: `vLLM failed` | check `agentpex_run/vllm.log`; send it to Gege |

## Noise experiment: does AgentPex filtering help when the log has bad traces?

Our teacher is ~98% accurate, so the real log has too few bad traces to tell filters apart. `filter/inject.py`
corrupts 30% of the first 1,000 traces (100 each of `flip_label`, `swap_trace`, `spec_violation`; seed 0;
already in `data/{spam,triage}_noisy_traces.jsonl`). We then train the same student on clean, noisy,
noisy minus what AgentPex fails, and noisy minus exactly the injected traces (oracle), plus a
labels-only student on clean and on noisy traces (is labels-only still the best choice when traces are bad?).

**Run it all on one EC2 `g6e.xlarge` (~4-5 h, ~$8-9 for both tasks):** set up with `--vllm` as for Job 2, then
```bash
bash scripts/ec2_setup.sh --vllm
SHUTDOWN_WHEN_DONE=1 bash scripts/run_job.sh noise     # NOISE_TASKS=spam for spam only (~half the time)
```
Order per run: the `noisy` and `noisy_oracle` students (both tasks), then AgentPex on the noisy traces, then the
`noisy_agentpex` students. Resumable like the other jobs. Results go to the branch `results/noise-<name>`:
`results/noise_{spam,triage}.json` (accuracy per setup and what AgentPex catches per corruption kind),
`results/cache/N_*.pkl` and `data/*_noisy_agentpex*`. No pull request: Gege merges the branch.
On a `g5.xlarge`, add `AGENTPEX_MODEL=Qwen/Qwen2.5-14B-Instruct-AWQ` (as for Job 2).

## After all jobs are merged (Gege)

```bash
python -m eval.report        # results/tables.md, results/summary.json, results/figures/
```
