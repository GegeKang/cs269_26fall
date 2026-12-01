"""Label a whole stream with the teacher once, logging one JSON line per call.

Every strategy is later replayed offline from this log, charging the logged
teacher cost only when that strategy would have called the LLM.

Usage:
    python -m teacher.label_stream --task spam [--limit 20]        # main trace log
    python -m teacher.label_stream --task spam --mode votes        # 3 samples at T=1 on first 100 calls
    python -m teacher.label_stream --task spam --mode label_only   # labels-only cost probe on first 100 calls
Resumable: ids already in the output file are skipped.
"""
import argparse
import asyncio
from collections import Counter

from common.config import DATA_DIR, TEACHER_MODEL_ID
from common.io import append_jsonl, read_jsonl
from teacher.bedrock import run_many
from teacher.functions import make_label_only_functions, make_teacher_functions

VOTE_SUBSET, VOTE_SAMPLES, LABEL_ONLY_SUBSET = 100, 3, 100


def trace_row(call_id: int, out) -> dict:
    row = {
        "id": call_id,
        "label": out.value.label,
        "model_id": TEACHER_MODEL_ID,
        "attempts": out.model_calls,
        "input_tokens": out.input_tokens,
        "output_tokens": out.output_tokens,
        "cost_usd": out.cost_usd,
        "latency_s": round(out.latency_s, 3),
    }
    if hasattr(out.value, "reasoning"):
        row["reasoning"] = out.value.reasoning
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["spam", "triage"])
    ap.add_argument("--mode", default="main", choices=["main", "votes", "label_only"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--concurrency", type=int, default=8)
    args = ap.parse_args()

    stream = read_jsonl(DATA_DIR / f"{args.task}_stream.jsonl")
    if args.mode == "main":
        fn, out_path, ids = make_teacher_functions()[args.task], DATA_DIR / f"{args.task}_traces.jsonl", [r["id"] for r in stream]
        repeats = 1
    elif args.mode == "votes":
        fn, out_path, ids = make_teacher_functions(temperature=1.0)[args.task], DATA_DIR / f"{args.task}_votes.jsonl", [r["id"] for r in stream[:VOTE_SUBSET]]
        repeats = VOTE_SAMPLES
    else:
        fn, out_path, ids = make_label_only_functions()[args.task], DATA_DIR / f"{args.task}_label_only.jsonl", [r["id"] for r in stream[:LABEL_ONLY_SUBSET]]
        repeats = 1
    if args.limit:
        ids = ids[: args.limit]

    # Resume: count how many samples each id already has
    have = Counter(r["id"] for r in read_jsonl(out_path))
    jobs = [i for i in ids for _ in range(repeats - have[i])]
    emails = {r["id"]: r["email"] for r in stream}
    print(f"{args.task}/{args.mode}: {len(jobs)} calls to run")

    errors = []

    def on_done(k, out):
        if isinstance(out, Exception):
            errors.append((jobs[k], repr(out)[:200]))
        else:
            append_jsonl(out_path, trace_row(jobs[k], out))
        if (k + 1) % 200 == 0:
            print(f"  {k + 1}/{len(jobs)} done", flush=True)

    asyncio.run(run_many(fn, f"teacher_{args.mode}_{args.task}", [{"email": emails[i]} for i in jobs],
                         concurrency=args.concurrency, on_done=on_done))
    print(f"finished with {len(errors)} errors", errors[:5])


if __name__ == "__main__":
    main()
