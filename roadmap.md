# Roadmap: Distilling Agent Reasoning into Compiled AI Functions

Nov 11, 2026 · Yiwen Cao, Ruiyang Wang, Gezheng Kang

> This is the original plan (Nov 11). For what we actually built, results so far, challenges and current
> status, see [`README.md`](README.md); for the remaining GPU jobs, see [`HANDOFF.md`](HANDOFF.md).

The main deliverable is a **cost–accuracy curve over a time-ordered stream of a few thousand calls**: when compiling pays off, how much accuracy is kept against the LLM and ground truth, and how well the compiled function's confidence predicts its errors. Our track is "Distill the reasoning": compile at 10, 100 and 1,000 examples with labels only vs. labels plus teacher rationales, and compare against the five baselines in the spec. The deadline is early December (planned here for Dec 1), with Thanksgiving (Nov 26) in the compiling week.

## How the system fits together

```mermaid
flowchart LR
    subgraph Build["Build time (offline, recompiled periodically)"]
        T["Teacher LLM<br/>label + reasoning"] --> L["Trace log<br/>input, label, cost"]
        L --> F["AgentPex filter<br/>keep passing traces"]
        F --> C["Compile LoRA<br/>at 10, 100, 1,000"]
    end
    subgraph Run["Run time (every call)"]
        N["New call<br/>next in the stream"] --> S["Decider + LoRA<br/>one forward pass"]
        S --> G{"Conf. ≥ τ?"}
        G -- yes --> A["Use answer<br/>cheap and fast"]
        G -- no --> E["Call teacher LLM<br/>fallback, full cost"]
        E -- teacher label --> A
    end
    C -- "adapter + refit temperature" --> S
    E -- "fallback answer becomes a new label" --> L
```

Most calls take the cheap path through the compiled function; low-confidence calls escalate to the teacher LLM, and those answers are logged as new labels for the next recompile. Phases 1 to 4 build the top row, Phase 5 simulates the bottom row over the stream.

## Phase 0: Setup and questions to settle first (by Nov 13)

Goal: everyone can run one AI Function on AWS Bedrock, and the team knows which tools it can reuse.

**Ask the professor or TA:**

- [ ] Is Strands Decider the expected base model, can its LoRA recipe also learn to predict reasoning text, and what GPU does it need?
- [ ] How do we get AgentPex, and does it run offline on our own traces?
- [ ] Each teammate has $120 in AWS credits ($100 Free Tier + $20 budget task; $360 total). Make one small Bedrock call and check the next day that it was charged to credits, since Claude is sold through AWS Marketplace and some credits exclude it.
- [ ] What must be handed in at the early-December deadline (report, code, demo)?

**Set up:**

- [ ] Shared GitHub repo with folders `teacher/`, `stream/`, `filter/`, `compile/`, `baselines/`, `eval/`; clone the starter repos `strands-labs/ai-functions`, `strands-labs/strands-decider` and `awslabs/hybrid-model-factory`
- [ ] AWS account access, Bedrock model access enabled, and a budget alert (for example $25)
- [ ] Python 3.12+ environment with `strands-ai-functions`, `pydantic`, `pandas`, `transformers`, `peft` (LoRA), `torch`, `scikit-learn` and an embedding library such as `sentence-transformers` (for the baselines)
- [ ] Each teammate runs the docs' meeting-summary example once

The starter repos cover much of the plumbing: ai-functions has `@routed` and memory backends (useful for logging and the confidence gate), and strands-decider has the model and its LoRA training recipe. Read them before writing your own versions.

## Phase 1: Teacher AI Functions and trace logging (by Nov 16)

Goal: two working teacher functions with a **closed output type** (a fixed set of labels) that return a label plus reasoning, with every call saved to a log file.

1. **Define the output schema** so the teacher always returns reasoning as a separate field:

```python
from typing import Literal
from pydantic import BaseModel
from ai_functions import ai_function

class SpamVerdict(BaseModel):
    reasoning: str                       # teacher's explanation (training-only)
    label: Literal["spam", "not_spam"]

def check_reasoning(v: SpamVerdict):
    assert len(v.reasoning.split()) >= 10, "Explain which clues in the email led to the label"

@ai_function(post_conditions=[check_reasoning], max_attempts=3)
def classify_spam(email: str) -> SpamVerdict:
    """
    Decide whether the email below is spam. First explain the clues, then give the label.
    <email>
    {email}
    </email>
    """
```

2. **Write the triage function** the same way, with its rules spelled out in the docstring (these rules are also what AgentPex will check in Phase 3).
3. **Wrap each call in a logger** that appends one JSON line per call to `traces.jsonl`: input, label, reasoning, model id, attempts, **confidence or votes**, input and output tokens, dollar cost, latency in seconds. For votes, sample the teacher 3 times on a small subset and record how often the samples agree; this costs 3×, so don't do it for every call.
4. **Find where token counts come from.** Check whether AI Functions or the underlying Strands agent exposes usage metrics; if not, estimate cost from token counts and the Bedrock price list.
5. **Run 20 test calls** and inspect the log by hand before scaling up.
6. **Read how `@routed` and the memory backends work** in the ai-functions repo; the confidence gate in Phase 5 may plug straight into `@routed`.

Done when: `traces.jsonl` has clean rows for both tasks and the cost per call is known.

## Phase 2: Tasks and the call stream (by Nov 18)

Goal: for each task, a **time-ordered stream of about 3,000 calls**, every call with a ground-truth label and a logged teacher answer.

Spam and email triage are placeholders: any classification task with a fixed set of labels and ground truth works, as long as one task is simple and one needs multi-step rules.

| | Spam (simple) | Email triage (multi-step) |
| --- | --- | --- |
| Source | A public labeled spam dataset (pick one with human labels) | Synthetic emails generated by an LLM from templates |
| Ground truth | The dataset's human labels | A short Python rule function (e.g. client + deadline = urgent) |
| Stream | ~3,000 emails in a fixed random order | ~3,000 emails in a fixed random order |

- **Label every call with the teacher once, then simulate.** Run the teacher over the whole stream a single time and save its answer, reasoning, cost and latency per call. Every strategy (baselines, compiled functions, gates) is then replayed offline from this log, charging the logged teacher cost only when that strategy would have called the LLM. This saves a lot of money and makes all comparisons use the same teacher answers.
- **Why ground truth matters:** it measures real accuracy and how often the teacher itself is wrong; the spec asks for accuracy against ground truth *and* agreement with the teacher.
- **Triage rules in code are a big advantage:** you know the exact right answer for every email, so you can check both the teacher and the AgentPex filter.
- **Compile points:** the 10th, 100th and 1,000th logged call in the stream are where compiling is triggered (a fixed-N trigger), keeping the same examples across all training setups so the comparison is fair.
- **Budget check:** about 6,000 teacher calls for two tasks; multiply by the cost per call from Phase 1 before running, and start with spam.

## Phase 3: AgentPex verifier filtering (by Nov 20)

Goal: a pass/fail mark on every teacher trace, so the third training setup uses only traces that pass.

1. **Extract rules** from each function's docstring and post-conditions with AgentPex (for triage: "a client email with a deadline must be urgent").
2. **Run AgentPex on every trace** in `traces.jsonl` and add a `verifier_pass` column.
3. **Measure the filter against ground truth:** of the traces it rejects, how many had a wrong label? Of the ones it keeps, how many are still wrong? This shows whether the filter actually removes teacher errors.
4. **Inspect 20 rejected traces by hand** and note why they failed (wrong label, reasoning that contradicts the label, a rule ignored).
5. **Optional baseline:** a Fine-tune-CoT style filter that keeps a trace only if its final label matches the rules, ignoring the reasoning. Comparing it with AgentPex shows whether checking the reasoning adds anything.

If AgentPex is not available in time, a fallback is a second AI Function used as a checker against the same docstring rules; note this clearly in the report.

**No self-labelling (spec pitfall):** training labels may come only from the LLM teacher (including fallback answers) or from a verifier, never from the compiled function's own answers.

## Phase 4: Compiling the function and building baselines (by Nov 25)

Goal: compiled functions for 3 setups × 3 compile points × 2 tasks, plus the five baselines the spec requires, all scored on the same stream.

**Compile target:** a per-function **LoRA adapter on Strands Decider**, using the LoRA recipe in the strands-decider repo. If LoRA training is not feasible in time, the spec allows a lighter head or an in-context classifier on the Decider instead.

**The three setups (our track):**

1. Labels only: the adapter learns input → label.
2. Labels plus reasoning: it also learns input → teacher's reasoning as a side task (total loss = label loss + λ × reasoning loss, both cross-entropy, start with λ = 1).
3. Labels plus reasoning, filtered: same as 2, using only traces with `verifier_pass = true`.

At inference only the label is produced, in one forward pass.

**Check early:** whether the Decider can be trained to generate reasoning text, or only to classify. If it only classifies, setups 2 and 3 need either a small generative model with LoRA (such as Flan-T5, as in Distilling Step-by-Step) or a decision model that has a text output. Ask the professor which he prefers.

**Baselines (all required by the spec):**

| Baseline | How it answers |
| --- | --- |
| Always use the LLM | Teacher on every call; the cost and accuracy ceiling |
| Exact-match cache | Dictionary lookup on the exact input; LLM otherwise |
| Semantic cache | k-nearest neighbours on embeddings of past inputs |
| Logistic regression | A simple classifier on input embeddings |
| Zero-shot Strands Decider | The Decider with no training on our data |

**After every compile:**

- **Refit a temperature** on held-out logged calls (temperature scaling), or the confidence threshold τ stops meaning anything. This is a pitfall the spec names.
- **Record GPU time** and price it at an AWS GPU rate, even if training runs on free Colab, so N* counts all costs.

Start with one compile end to end (labels only, 100 examples, spam) before running the rest.

## Phase 5: Stream simulation, confidence gate and evaluation (by Nov 28)

Goal: replay the stream for every setup and baseline and produce the spec's main deliverable, a cost–accuracy curve over the stream.

**Simulate the stream in order:**

1. Calls arrive one at a time; before the first compile, every call goes to the LLM and is logged.
2. At each compile point (10, 100, 1,000 calls), compile the function from the labels logged so far.
3. **Gate:** if the compiled function's confidence is at or above a threshold τ, use its answer; otherwise escalate to the LLM and keep the LLM's answer as a new label.
4. **Recompile periodically** as new labels accumulate (for example every 500 calls after the 1,000th).
5. Repeat for several values of τ (for example 0.6 to 0.99).

**Report (as the spec lists):**

| Metric | What it tells you |
| --- | --- |
| Cumulative cost vs. number of calls, and N* | When compiling pays off, counting GPU training time |
| Accuracy vs. ground truth, and agreement with the teacher | How much accuracy is kept, and whether the teacher's errors were copied |
| Latency per call and escalation rate | How much faster it is, and how often the LLM is still needed |
| Calibration error (ECE) | When it says 90% sure, is it right about 90% of the time? |
| Risk–coverage curve | Error rate on the calls it answers, as τ lets it answer more of them |

**Break-even formula:**

$$
N^* = \frac{C_{\text{collect}} + C_{\text{train}}}{c_{\text{LLM}}\,(1 - f) - c_{\text{student}}}
$$

Here f is the fallback rate, c_LLM the teacher's cost per call and c_student the student's cost per call.

**Key charts:** cumulative cost vs. calls for every setup and baseline (the main deliverable), accuracy at 10, 100 and 1,000 examples for the three setups (our track's sample-efficiency question), and risk–coverage curves. The headline result is whether training on reasoning lowers N* once its higher cost per teacher call is counted.

## Phase 6: Write-up, team split and open questions (by Dec 1)

**The report should cover:**

- The problem: AI Functions call an expensive LLM every time; `ai_compile` only helps when a task can be written as code.
- The method: the pipeline diagram above, the three training setups, the confidence gate and the recompile loop.
- Results: the cost–accuracy curve over the stream, N* for each setup and baseline, accuracy vs. ground truth and teacher, escalation rate, ECE and risk–coverage curves.
- Course ties: rationales carry more information about the hidden mechanism θ per example (Lecture 4); filtering removes "bad bits" from teacher errors (Lecture 4); distillation as compression with cross-entropy (Lecture 3); turning per-call LLM work into one trained model, transductive to inductive (Lecture 8); fallback as economic-aware execution (Lectures 2 and 8).
- Limitations: synthetic triage data, one base model, only two tasks, a simulated rather than live stream.
  Also: the triage AgentPex rows were rebuilt by hand. Parallel AgentPex eval workers wrote to the same
  `test_eval_*` filenames, overwriting or corrupting each other, and `collect` read only the latest eval folder
  (`small-branch`, 939 usable rows). The rows were rebuilt by merging the `small-branch`, `tall-crystal` and
  `calm-star` folders (newest wins), parsing corrupted files leniently. The 939-row version is backed up on the instance.

**Suggested split for 3 people (share the last row):**

| Area | Phases | Notes |
| --- | --- | --- |
| Teacher + logging + AWS | 0, 1 | Most coding up front |
| Data + rules + AgentPex | 2, 3 | Careful design work; good fit for a lighter coding background |
| Compiling + baselines | 4 | LoRA on Strands Decider; baselines are quick scikit-learn work |
| Evaluation + cost + report | 5, 6 | Cost accounting, charts, lecture ties |

**Open questions:**

- Final choice of the two tasks (email is a placeholder).
- Whether Strands Decider can learn to predict reasoning text, or only labels (decides how setups 2 and 3 are built).
- Whether AgentPex can be run on our traces, and how.

## Sources

- [Strands AI Functions docs](https://strandsagents.com/docs/labs/ai-functions/index.md)
- [strands-ai-functions on PyPI](https://pypi.org/project/strands-ai-functions/)
- Course spec: Just-in-time AI compilation (handout from the professor)
- Starter repos (Apache-2.0): `strands-labs/ai-functions`, `strands-labs/strands-decider`, [Hybrid Model Factory](https://github.com/awslabs/hybrid-model-factory)
- Hsieh et al., 2023, Distilling Step-by-Step (from the team proposal)
- Ho et al., 2023, Fine-tune-CoT (from the team proposal)
- Sharma et al., 2026, AgentPex (from the team proposal)
