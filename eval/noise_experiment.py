"""Noise-injection experiment: does filtering traces help the student when the log has known-bad traces?

Inputs: data/{task}_noisy_traces.jsonl (filter/inject.py) and, if present, data/{task}_noisy_agentpex.jsonl
(AgentPex on the noisy traces: VARIANT=noisy bash filter/agentpex_full.sh, on a 48 GB GPU).

Every setup trains the same student (Flan-T5 + LoRA) on the first N calls and is scored on the Part A
evaluation window (the last 1,000 calls) against ground truth. With reasoning:

  clean           the original traces (reuses Part A's labels_reasoning cache when it exists)
  noisy           the noisy traces, unfiltered
  noisy_agentpex  the noisy traces minus those AgentPex fails (skipped until its scores exist)
  noisy_oracle    the noisy traces minus exactly the injected ones: the best any filter could do

Labels only (our cheapest setup on the real log; is it still the best when traces are bad?):

  clean_labels    the original traces (reuses Part A's labels cache)
  noisy_labels    the noisy traces, unfiltered

It also prints how many injected traces of each kind AgentPex catches (recall) and how many clean
traces it wrongly drops. Runs on any CUDA GPU; no LLM or Bedrock calls (run via: bash scripts/run_job.sh noise).

Usage: python -m eval.noise_experiment --task spam
"""
import argparse
import json
import pickle
from collections import Counter

import numpy as np

from common.config import DATA_DIR, RESULTS_DIR
from common.io import read_jsonl
from compile.t5_student import CompileConfig, compile_student, release
from eval.run_students import CACHE, EVAL_WINDOW
from eval.simulate import AGENTPEX_PASS, load_task
from filter.inject import KINDS


def agentpex_pass(task: str) -> dict | None:
    """id -> passes AgentPex, or None if AgentPex has not been run on the noisy traces yet."""
    path = DATA_DIR / f"{task}_noisy_agentpex.jsonl"
    if not path.exists():
        return None
    return {r["id"]: r["agentpex_scores"].get("aggregation_eval", 100) >= AGENTPEX_PASS for r in read_jsonl(path)}


def filter_report(noisy: list[dict], passed: dict) -> dict:
    """Recall per injected kind (share that the filter drops) and false-drop rate on clean traces."""
    missing = sum(t["id"] not in passed for t in noisy)
    dropped = lambda ts: float(np.mean([not passed.get(t["id"], True) for t in ts])) if ts else float("nan")
    rep = {f"recall_{k}": dropped([t for t in noisy if t["injected"] == k]) for k in KINDS}
    rep["recall_all"] = dropped([t for t in noisy if t["injected"]])
    rep["false_drop_clean"] = dropped([t for t in noisy if not t["injected"]])
    rep["unscored"] = missing  # counted as passing, as in the main pipeline
    return rep


def train_and_score(task: str, log, traces: list[dict], out, setup: str = "labels_reasoning") -> dict:
    """Train a student (labels_reasoning or labels) on the given, already filtered traces; score the window."""
    if out.exists():
        return pickle.load(open(out, "rb"))
    eval_idx = list(range(len(log.gt)))[EVAL_WINDOW]
    student, stats = compile_student(task, traces, CompileConfig(setup=setup))
    probs = student.predict_proba([log.emails[i] for i in eval_idx])
    release(student)
    res = {"stats": stats, "probs": probs, "eval_idx": eval_idx}
    pickle.dump(res, open(out, "wb"))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["spam", "triage"])
    args = ap.parse_args()
    task = args.task
    log = load_task(task)
    noisy = read_jsonl(DATA_DIR / f"{task}_noisy_traces.jsonl")
    meta = json.loads((DATA_DIR / f"{task}_noisy_meta.json").read_text())
    n, tag = meta["n"], f"r{meta['rate']}_s{meta['seed']}"
    # Stream ids are stream positions (0..2999), so a trace's id indexes the TaskLog arrays
    assert sorted(t["id"] for t in noisy) == list(range(n)), "noisy traces must be the first N stream calls"
    as_train = lambda ts: [{"email": log.emails[t["id"]], "label": t["label"], "reasoning": t["reasoning"]} for t in ts]

    passed = agentpex_pass(task)
    # name -> (traces, student setup)
    setups = {
        "noisy": (noisy, "labels_reasoning"),
        "noisy_oracle": ([t for t in noisy if not t["injected"]], "labels_reasoning"),
        **({"noisy_agentpex": ([t for t in noisy if passed.get(t["id"], True)], "labels_reasoning")} if passed is not None else {}),
        "noisy_labels": (noisy, "labels"),
    }
    results = {}
    # Clean references: identical configs on the original traces, cached by Part A
    results["clean"] = train_and_score(task, log, log.traces(range(n)), CACHE / f"A_{task}_labels_reasoning_{n}.pkl")
    results["clean_labels"] = train_and_score(task, log, log.traces(range(n)), CACHE / f"A_{task}_labels_{n}.pkl", "labels")
    for name, (ts, setup) in setups.items():
        results[name] = train_and_score(task, log, as_train(ts), CACHE / f"N_{task}_{name}_{n}_{tag}.pkl", setup)
        print(f"[N] {task} {name:15s} trained on {len(ts)}", flush=True)

    gt = log.gt[list(range(len(log.gt)))[EVAL_WINDOW]]
    rows = {name: {"n_train_pool": len(setups[name][0]) if name in setups else n,
                   "accuracy": float((r["probs"].argmax(1) == gt).mean())} for name, r in results.items()}
    summary = {"task": task, "injection": meta, "setups": rows,
               "agentpex_filter": filter_report(noisy, passed) if passed is not None else None}
    out = RESULTS_DIR / f"noise_{task}.json"
    out.write_text(json.dumps(summary, indent=1))

    print(f"\n{task}: {Counter(t['injected'] for t in noisy if t['injected'])} injected into the first {n} traces")
    print("| Setup | Traces used | Accuracy (last 1,000 calls) |\n| --- | --- | --- |")
    for name, r in rows.items():
        print(f"| {name} | {r['n_train_pool']} | {r['accuracy']:.1%} |")
    if summary["agentpex_filter"]:
        print("\nAgentPex on the noisy traces:", {k: round(v, 3) if isinstance(v, float) else v
                                                 for k, v in summary["agentpex_filter"].items()})
    else:
        print("\n(no data/%s_noisy_agentpex.jsonl yet: run AgentPex on the noisy traces to add noisy_agentpex)" % task)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
