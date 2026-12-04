# Distilling Agent Reasoning into Compiled AI Functions

CS 269 project (Yiwen Cao, Ruiyang Wang, Gezheng Kang). Track: **Distill the reasoning**.

This README is the full description of the project: the problem, our method, how we evaluate it, the
results, the problems we ran into and how we handled them, and the limitations. The final report is in
[`report/`](report/). `roadmap.md` is the
original plan (Nov 11); **[`HANDOFF.md`](HANDOFF.md)** is how teammates run the remaining GPU jobs on EC2.

## 1. The problem

An **AI Function** (Strands `@ai_function`) is a Python function whose body is a prompt: every call sends
the input to an LLM. That is flexible but expensive and slow: every call pays full LLM cost (here
~$0.0016 and a median ~3.5-4.5 s with Claude Haiku 4.5), even when the function answers the same kind of
question thousands of times. `ai_compile` can replace the LLM with code, but only when the task can be
written as code.

**Our question:** can we compile an AI Function *just in time* into a small trained model, using the LLM's
own logged answers as training data, and does training on the LLM's **reasoning** (not just its labels)
make that pay off sooner? Concretely:

- How many calls N* until compiling is cheaper overall, counting data collection and GPU training time?
- How much accuracy is kept, against ground truth and against the teacher?
- Does the student know when it does not know (calibration), so the hard calls can still go to the LLM?
- Does filtering out bad teacher traces before training help?

## 2. Our approach

```
                         build time (recompiled as labels accumulate)
  teacher LLM  ──►  trace log  ──►  trace filter  ──►  compile student
  label + reasoning  (cost, latency)  (optional)        Flan-T5 + LoRA, temperature fit
                         ▲                                    │
                         │ fallback answers become new labels │
                         │                                    ▼
  new call  ───────────────────────────────────────►  student: confidence ≥ τ ?
                                                       yes → use its answer (cheap, fast)
                                                       no  → call the teacher (full cost)
```

1. **Teacher** (`teacher/`): two AI Functions on AWS Bedrock (Claude Haiku 4.5) with a closed output type
   (`SpamVerdict`, `TriageVerdict`: a `reasoning` field and a `label`). Every call is logged with tokens,
   dollar cost and latency.
2. **Tasks and streams** (`stream/`): a time-ordered stream of 3,000 calls per task, each with ground truth.
   - **Spam** (simple): Enron-spam emails with human labels.
   - **Email triage** (multi-step rules): LLM-written synthetic emails; ground truth comes from six ordered
     rules in code (`stream/triage_rules.py`), so we know the exact right answer for every email.
3. **Trace filters** (`filter/`): mark teacher traces that break the function's spec, so they can be left
   out of training.
   - **Haiku checker**: a second AI Function that checks each trace against the docstring rules.
   - **Microsoft AgentPex** (pinned commit `2ccae0a`, MIT): extracts specs from the system prompt and tool
     schema and scores each trace, run with a local `Qwen2.5-32B-Instruct-AWQ` on vLLM (no external API).
     A trace passes if its aggregate score is ≥ 70 (fixed before looking at results).
4. **Student** (`compile/t5_student.py`): Flan-T5-base + LoRA (rank 16), trained as in Distilling
   Step-by-Step. Training setups:

   | Setup | Trains on |
   | --- | --- |
   | `labels` | email → label |
   | `labels_reasoning` | email → label, plus λ × (email → teacher reasoning), λ = 1 |
   | `filtered` | as `labels_reasoning`, only traces the Haiku checker passes |
   | `filtered_agentpex` | as `labels_reasoning`, only traces AgentPex passes |

   At inference only the label is scored, in one forward pass. After every compile a temperature is fitted
   on held-out logged calls, so the confidence threshold τ means what it says.
5. **Confidence gate and recompiles** (`eval/simulate.py`): compile at calls 10, 100 and 1,000, then every
   500 calls from all labels logged so far. Between compiles the student answers when its confidence ≥ τ;
   otherwise the call goes to the teacher, whose answer becomes a new training label. Training labels only
   ever come from the teacher, never from the student itself.
6. **Label once, replay offline**: the teacher labelled each stream once; every strategy is then replayed
   from that log, paying the logged teacher cost only where it would have called the LLM. All strategies
   see the same teacher answers, and rerunning the evaluation costs nothing.

## 3. Evaluation

**Baselines** (the five in the course spec): always call the LLM; exact-match cache; semantic cache
(nearest neighbour on embeddings); logistic regression on embeddings; zero-shot Strands Decider
(`StrandsAgents/strands-decider-2B-qwen3.5-v1-2610`, no training on our data).

**Metrics** (`eval/metrics.py`, `eval/report.py`):

| Metric | What it tells us |
| --- | --- |
| Cumulative cost over the stream, and N* | when compiling pays off, counting GPU training time |
| Accuracy vs. ground truth, agreement with the teacher | how much accuracy is kept; whether teacher errors were copied |
| Escalation rate and latency | how often the LLM is still needed, and how much faster calls get |
| ECE (calibration error) | when the student says 90% sure, is it right ~90% of the time? |
| Risk-coverage curve (AURC) | error rate on the calls it answers, as τ lets it answer more |
| Filter precision / recall | do the filters actually remove teacher errors? |

N* is measured on the replay and also computed from the break-even formula
N* = (C_collect + C_train) / (c_LLM · (1 − f) − c_student), where f is the fallback rate.

**Two experiments:**

- **Part A, sample efficiency**: train each setup on the first 10, 100 and 1,000 traces and score the last
  1,000 calls (calls 2000-2999).
- **Part B, stream replay**: the full gated replay at τ ∈ {0.9, 0.95, 0.99}, with and without a calibration
  guard (below).

**Costing**: Bedrock calls at the logged token cost; all GPU time (student training and inference, AgentPex)
priced at the AWS on-demand rate of the GPU it actually ran on (`common/config.py`), even for runs on our
lab server.

## 4. Results

All runs are finished. Full tables: `results/tables.md`; figures: `results/figures/`; every number below is
regenerated by `python -m eval.report`. Stream replay at τ = 0.9 with the calibration guard:

| Strategy | Spam: cost / savings / acc. | Triage: cost / savings / acc. |
| --- | --- | --- |
| Always LLM | $3.70 / 0% / 97.9% | $3.99 / 0% / 89.0% |
| Logistic regression | $1.68 / 54% / 98.0% | $3.17 / 20% / 88.7% |
| T5 labels only | **$1.44 / 61% / 96.6%** | **$3.09 / 22% / 88.0%** |
| T5 labels + reasoning | $1.70 / 54% / 97.6% | $3.93 / 1% / 87.9% |
| T5 + reasoning, Haiku-filtered | $2.44 / 34% / 97.7% | $6.02 / −51% / 89.0% |
| T5 + reasoning, AgentPex-filtered | $5.53 / −50% / 98.0% | not recorded / – / 88.9% |

GPU time is priced at the rate of the GPU each run used: the AgentPex filter and its students ran on an L40S,
the other students on H100s. The triage AgentPex cost is not reported because its GPU time was not fully
recorded (section 7).

What we see:

- **Compiling pays off**: the labels-only student saves 61% on spam (N* ≈ 200 calls) and 22% on triage,
  within about 1 point of the LLM's accuracy.
- **Reasoning helps a little with few examples but does not pay for itself.** In Part A it adds ~3 points
  on spam at N = 10 (p = 0.004, exact McNemar) and ~2 points on triage at N = 1,000 (p = 0.01), and it
  *costs* 2-3 points at N = 100 on both tasks (p ≤ 0.003), but asking the teacher for reasoning costs ~25%
  more per call and doubles training time, and the replay keeps recompiling on more labels, which erases
  the head start.
- **The tasks are easy for the teacher, which limits what reasoning and filtering can add.** On spam,
  logistic regression (98.0%) matches the teacher (97.9%), and only 2.3% of spam traces are wrong, so a
  filter has little to remove. Triage is harder (teacher 89.0%), and the Haiku checker cuts the trace
  error rate from 10.6% to 5.6%, but it rejects 26.5% of traces and costs more than it saves.
- **The calibration guard matters** (next section): without it, accuracy drops by 2-6 points.
- **AgentPex rejects many correct traces.** On the real log it rejects 16.9% of spam traces (precision 7.9%)
  and 21.7% of triage traces (precision 18.5%); its score separates teacher errors from correct traces only
  weakly (AUC 0.74 on spam, 0.60 on triage). Checking 1,500 spam traces took 2.4 L40S-hours ($4.50), more
  than sending all 3,000 spam calls to the teacher ($3.70). A student trained on AgentPex-filtered traces is
  5.7 points *worse* on triage at N = 1,000 than the unfiltered one (p < 0.001).

**Noise experiment.** 30% of the first 1,000 traces were corrupted on purpose (100 each of `flip_label`,
`swap_trace`, `spec_violation`); the student is trained on the first 1,000 calls and scored on the last 1,000.

| Training set (labels + reasoning unless noted) | Spam acc. (traces) | Triage acc. (traces) |
| --- | --- | --- |
| Clean traces | 97.8% (1,000) | 86.6% (1,000) |
| Noisy traces | 96.0% (1,000) | 84.2% (1,000) |
| Noisy minus AgentPex rejects | 94.9% (305) | 75.4% (292) |
| Noisy minus injected traces (oracle filter) | 95.6% (700) | **87.9%** (700) |
| Labels only, clean / noisy traces | 96.9% / 94.3% | 84.6% / 85.4% |

- Noise hurts: −1.8 points on spam (p = 0.004) and −2.4 on triage (p = 0.05).
- **A perfect filter helps on triage** (+3.7 points over noisy, p < 0.001; 1.3 points above clean, which one
  seed cannot separate from noise), but not on spam (−0.4, p = 0.68), where losing 300 traces
  costs about as much as the noise.
- **AgentPex catches the injected traces** (88-95% of them, 99% of `swap_trace`) **but also drops 58-63% of the
  clean ones**, leaving ~300 traces. The student then does worse than with no filter at all: −1.1 points on
  spam (p = 0.20) and −8.8 on triage (p < 0.001). The filter's false drops, not its misses, are the problem.
- Reasoning makes the student more robust to noise on spam (96.0% vs 94.3% labels-only on noisy traces,
  p = 0.016) but not on triage (84.2% vs 85.4%, p = 0.17).

## 5. Challenges and how we handled them

| Challenge | What we did |
| --- | --- |
| The Strands Decider outputs label probabilities, not text, so it cannot be trained on the teacher's reasoning (setups 2-3) | Student is Flan-T5-base + LoRA (as in Distilling Step-by-Step); the Decider is kept as a zero-shot baseline |
| **Cold-start overconfidence trap**: a student calibrated on 2 held-out labels can report ~100% confidence, answer everything, and stop new labels arriving | **Calibration guard**: a model whose temperature was fit on fewer than 20 held-out labels is not trusted; all its calls go to the LLM. Without it accuracy fell to 82-83% on triage and 92-94% on spam (`results/tables.md`) |
| First training run (v1) used 60 steps, which collapsed to the majority class at N = 100 | At least 200 steps per compile (`min_steps`); v1 logs kept in `results/server_logs/v1/` |
| $20 Bedrock budget for ~6,000 teacher calls plus checks | Hard spend cap in code (`data/spend.json`, $18.60 used); label each stream once and replay every strategy offline; labels-only cost measured on a subset |
| AgentPex was not available early, and is built for multi-step agent traces | Haiku checker as the first filter; later ran AgentPex locally with vLLM, converting each call into a single-step agent trace (`filter/agentpex_convert.py`) and running only the evaluators that apply to single-step traces |
| AgentPex is slow (one trace at a time; 2.4 GPU-hours for 1,500 spam traces) | Augment traces in parallel shards against one shared spec analysis (`filter/agentpex_run.py`) |
| **Parallel AgentPex workers overwrote each other's eval files**: AgentPex names each file by a millisecond timestamp, and ~400 triage evals were lost or garbled | Triage rows rebuilt by merging three eval runs (now 1,498 / 1,500 scored). Root cause fixed: our script patches AgentPex to name files by trace id, and `collect` merges several runs and reports missing traces |
| No `g6e` GPU capacity in us-east-2 on Dec 1 | Documented a `g5.xlarge` fallback (smaller AgentPex model); every run records its GPU and is priced at that GPU's rate |
| Long unattended GPU jobs | `scripts/run_job.sh`: resumable jobs that push results to GitHub every 30 minutes (tarball if push fails) |
| Teacher too accurate to show whether filtering helps | **Noise experiment** (next section) |

## 6. Experiments added after the first results

- **AgentPex filter and its students** (Jobs 2-3, Angelia): merged; `eval/report.py` adds the
  `filtered_agentpex` rows.
- **Noise experiment** (`bash scripts/run_job.sh noise`, Angelia, on EC2): `filter/inject.py` corrupts 30% of
  the first 1,000 traces with known errors: `flip_label` (wrong label, reasoning contradicts it),
  `swap_trace` (label and reasoning from another email: consistent but wrong) and `spec_violation`
  (reasoning that cites nothing). `eval/noise_experiment.py` then trains the student on clean, noisy,
  AgentPex-filtered and oracle-filtered traces, plus labels-only on clean and noisy traces, and measures
  which corruptions AgentPex catches. It answers: when the log has bad traces, does filtering help, and is
  labels-only still the best choice? AgentPex here ran with `Qwen2.5-14B-Instruct-AWQ` on an A10G (the run on the
  real log used the 32B model on an L40S).
- **Report**: `report/` (IEEE conference format; Ruiyang).

## 7. Limitations

- Two tasks only, one of them synthetic (triage emails written by an LLM, labels from our own rules).
- One teacher (Haiku 4.5) and one student (Flan-T5-base); a harder task or a weaker student might favour reasoning more.
- A simulated stream replayed from one teacher log, not a live deployment.
- Each setup trained once with one seed; differences of about 1 point may be noise.
- Triage AgentPex scores were rebuilt from three partly corrupted eval runs (see section 5): `collect` first read
  only the latest folder (`small-branch`, 939 usable rows), so the rows were merged from `small-branch`,
  `tall-crystal` and `calm-star` (newest first) with lenient JSON parsing. A merged row could in principle mix
  output from different runs; rescoring triage with the fixed script would remove this doubt.
- The triage AgentPex GPU time was not fully recorded (`data/triage_agentpex_meta.json` covers only the last
  12-second restart), so its filter cost and the cost, savings and N* of its student are reported as not recorded.
- Costs mix GPU types (H100 rates for most students, L40S for AgentPex and its students, A10G for the noise
  AgentPex run); the cost comparison depends on these prices.
- The noise experiment uses synthetic corruptions, which may be easier or harder to catch than real teacher
  errors, one corruption seed, and a smaller AgentPex model (14B) than the main run (32B).

## 8. Layout

| Folder | What it does |
| --- | --- |
| `teacher/` | Teacher AI Functions (Bedrock Claude Haiku 4.5) returning label + reasoning; traced runner (tokens, cost, latency); stream labeller |
| `stream/` | Spam stream (Enron-spam) and synthetic triage stream with rule-based ground truth (`triage_rules.py`) |
| `filter/` | Haiku checker (`verifier.py`); AgentPex (`agentpex_convert.py`, `agentpex_run.py`, `agentpex_full.sh`); noise injection (`inject.py`) |
| `compile/` | Flan-T5 + LoRA student, the training setups, class-scoring confidence, temperature scaling |
| `baselines/` | Embeddings, logistic regression, zero-shot Strands Decider (the caches are in `eval/simulate.py`) |
| `eval/` | Stream replay with gate, recompiles and calibration guard (`simulate.py`); training runs (`run_students.py`); metrics; report and figures; noise experiment |
| `common/` | Paths, prices, compile schedule, Bedrock spend tracker |
| `data/` | Streams and every logged LLM call (`*_traces`, `*_votes`, `*_label_only`, `*_verifier`, `*_agentpex`, `*_noisy_*`), spend ledger |
| `results/` | `tables.md`, `summary.json`, `figures/`, cached student outputs (`cache/`), run logs |
| `scripts/` | EC2 setup, resumable job runner, automatic result saving |

## 9. Reproduce

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt   # plus boto3 strands-ai-functions for the Bedrock steps

# Teacher, streams and Haiku checker (Bedrock; AWS profile/region in common/config.py; hard cap SPEND_CAP_USD)
python -m stream.build_spam
python -m stream.build_triage
python -m teacher.label_stream --task spam            # and --task triage
python -m teacher.label_stream --task spam --mode votes
python -m teacher.label_stream --task spam --mode label_only
python -m filter.verifier --task spam --limit 1500    # and --task triage

# Students and the Decider baseline (GPU)
python -m eval.run_students --task spam --setups labels          # also labels_reasoning, filtered
python -m baselines.decider --task spam                          # needs strands-decider

# AgentPex, its students, and the noise experiment (EC2; see HANDOFF.md)
bash scripts/run_job.sh agentpex
bash scripts/run_job.sh agentpex-students
bash scripts/run_job.sh noise

# Tables and figures (no GPU, no cost)
python -m eval.report
```

Only `stream/build_triage.py`, `teacher/` and `filter/verifier.py` call Bedrock; everything else replays the logs.
