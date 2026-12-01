"""Train and score the compiled students. Results are cached in results/cache so reruns are cheap.

Part A (sample efficiency, tau-independent): for each setup and N in {10, 100, 1000}, compile on the
first N logged teacher traces and score a fixed evaluation window (the last 1,000 calls of the stream).

Part B (stream replay): the gated replay of eval/simulate.py at the default tau, compiling at calls
10, 100, 1000 and every 500 after, from the teacher/fallback labels logged so far.

Usage: python -m eval.run_students --task spam [--part A|B|both]
"""
import argparse
import json
import pickle
import time

import numpy as np

from common.config import COMPILE_POINTS, DEFAULT_TAU, RESULTS_DIR
from compile.t5_student import CompileConfig, compile_student, release
from eval.simulate import load_task, replay_compiled

SETUPS = ("labels", "labels_reasoning", "filtered", "filtered_agentpex")
CACHE = RESULTS_DIR / "cache"
EVAL_WINDOW = slice(2000, 3000)


def measure_single_call_seconds(student, emails, n=30) -> float:
    """Calls arrive one at a time, so latency/cost is measured at batch size 1."""
    student.predict_proba(emails[:2])  # warm-up
    start = time.perf_counter()
    for e in emails[:n]:
        student.predict_proba([e])
    return (time.perf_counter() - start) / n


def part_a(task: str, setups=SETUPS):
    log = load_task(task)
    eval_idx = list(range(len(log.gt)))[EVAL_WINDOW]
    for setup in setups:
        for n in COMPILE_POINTS:
            out = CACHE / f"A_{task}_{setup}_{n}.pkl"
            if out.exists():
                continue
            t0 = time.perf_counter()
            student, stats = compile_student(task, log.traces(range(n)), CompileConfig(setup=setup))
            probs = student.predict_proba([log.emails[i] for i in eval_idx])
            stats["single_call_seconds"] = measure_single_call_seconds(student, [log.emails[i] for i in eval_idx])
            release(student)
            pickle.dump({"stats": stats, "probs": probs, "eval_idx": eval_idx}, open(out, "wb"))
            acc = (probs.argmax(1) == log.gt[eval_idx]).mean()
            print(f"[A] {task} {setup:17s} N={n:5d} acc={acc:.3f} train={stats['train_seconds']:.0f}s "
                  f"T={stats['temperature']:.2f} total={time.perf_counter() - t0:.0f}s", flush=True)


def part_b(task: str, tau: float = DEFAULT_TAU, setups=SETUPS, min_holdout: int = 0):
    log = load_task(task)
    for setup in setups:
        out = CACHE / (f"B_{task}_{setup}_tau{tau}.pkl" if not min_holdout else f"B_{task}_{setup}_tau{tau}_guard{min_holdout}.pkl")
        if out.exists():
            continue
        # Student per-call latency, measured at batch size 1 in Part A (same setup, N=100)
        student_s = pickle.load(open(CACHE / f"A_{task}_{setup}_100.pkl", "rb"))["stats"]["single_call_seconds"]

        def compile_fn(pool, setup=setup):
            student, stats = compile_student(task, log.traces(pool), CompileConfig(setup=setup))

            def predict(idx):
                probs = student.predict_proba([log.emails[i] for i in idx])
                release(student)  # each compiled model scores its window once, then is dropped
                return probs
            print(f"[B] {task} {setup} compiled on {len(pool)} labels in {stats['train_seconds']:.0f}s", flush=True)
            return predict, stats["train_seconds"], {"temperature": stats["temperature"], "n_train": stats["n_train"],
                                                     "n_holdout": stats["n_holdout"], "gpu_name": stats["gpu_name"]}

        # Setup 1 asks the teacher for labels only (cheaper); setups 2/3 need rationales; setup 3 also pays the verifier
        llm_cost = log.llm_cost * (log.label_only_ratio if setup == "labels" else 1.0)
        label_cost = {"filtered": log.verifier_cost, "filtered_agentpex": log.agentpex_cost}.get(setup)
        r = replay_compiled(log, f"t5_{setup}", compile_fn, tau, llm_cost, student_s, label_cost=label_cost,
                            min_holdout=min_holdout)
        pickle.dump(r, open(out, "wb"))
        acc = (r.pred == log.gt).mean()
        print(f"[B] {task} {setup}: acc={acc:.3f} escalation={r.used_llm[10:].mean():.2f} cost=${r.cum_cost[-1]:.2f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["spam", "triage"])
    ap.add_argument("--part", default="both", choices=["A", "B", "both"])
    ap.add_argument("--setups", default=",".join(SETUPS))
    ap.add_argument("--tau", type=float, default=DEFAULT_TAU)
    ap.add_argument("--min-holdout", type=int, default=0, help="calibration guard (0 = off)")
    args = ap.parse_args()
    setups = tuple(args.setups.split(","))
    CACHE.mkdir(parents=True, exist_ok=True)
    if args.part in ("A", "both"):
        part_a(args.task, setups)
    if args.part in ("B", "both"):
        part_b(args.task, tau=args.tau, setups=setups, min_holdout=args.min_holdout)
