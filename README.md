# Distilling Agent Reasoning into Compiled AI Functions

CS 269 project (Yiwen Cao, Ruiyang Wang, Gezheng Kang). Track: **Distill the reasoning**.

An AI Function calls an expensive LLM on every call. We compile it just in time into a
small student (Flan-T5-base + LoRA) trained on the teacher's logged answers, with and
without the teacher's rationales, gate the student by its calibrated confidence, and
fall back to the teacher when unsure. The main deliverable is a cost-accuracy curve over
a time-ordered stream of 3,000 calls per task, compared against the five baselines in
the spec. See `roadmap.md` for the plan.

**Teammates: the remaining GPU jobs and how to run them on EC2 are in [`HANDOFF.md`](HANDOFF.md).**

## Layout

| Folder | What it does | Roadmap phase |
| --- | --- | --- |
| `teacher/` | Teacher AI Functions (`@ai_function`, Bedrock Claude Haiku 4.5) that return label + reasoning; traced runner that measures tokens, cost and latency; stream labeller | 1 |
| `stream/` | Spam stream (Enron-spam, human labels) and synthetic triage stream (LLM-written emails, ground truth from `triage_rules.py`) | 2 |
| `filter/` | Verifier (AgentPex fallback: a second AI Function that checks each trace against the docstring rules) | 3 |
| `compile/` | Flan-T5 + LoRA student, 3 setups (labels / + reasoning / + reasoning, filtered), class-scoring confidence, temperature scaling | 4 |
| `baselines/` | Embeddings, logistic regression, zero-shot Strands Decider (exact-match and semantic caches live in `eval/simulate.py`) | 4 |
| `eval/` | Stream replay with confidence gate and recompiles, metrics (ECE, risk-coverage, N*), report and figures | 5 |
| `data/` | Streams and every logged LLM call (`*_traces.jsonl`, `*_votes.jsonl`, `*_label_only.jsonl`, `*_verifier.jsonl`), Bedrock spend ledger | |
| `results/` | `tables.md`, `summary.json`, `figures/`, cached student outputs (`cache/`) | 5 |
| `JIT_Compilation_Pipeline.ipynb` | Walks through every phase and shows the results | 6 |

`Real_JIT_Compilation_AIFunctions.ipynb` is the earlier mocked prototype, kept for reference.

## Reproduce

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python boto3 strands-ai-functions pydantic pandas numpy scikit-learn \
    matplotlib datasets sentence-transformers torch transformers peft accelerate

# Phases 1-3 (Bedrock; AWS profile/region in common/config.py; hard spend cap SPEND_CAP_USD)
python -m stream.build_spam
python -m stream.build_triage
python -m teacher.label_stream --task spam            # and --task triage
python -m teacher.label_stream --task spam --mode votes
python -m teacher.label_stream --task spam --mode label_only
python -m filter.verifier --task spam --limit 1500    # and --task triage

# Phase 4-5 students (GPU; we used one H100 per job)
python -m eval.run_students --task spam --setups labels
python -m eval.run_students --task spam --setups labels_reasoning
python -m eval.run_students --task spam --setups filtered
python -m baselines.decider --task spam               # needs strands-decider

# Phase 5 report: metrics, tables, figures
python -m eval.report
```

All strategies are replayed offline from the single teacher log, so re-running the
report costs nothing; only `teacher/`, `stream/build_triage.py` and `filter/` call Bedrock.
