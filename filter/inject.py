"""Inject known-bad teacher traces, to test whether a trace filter actually helps the student.

Our teacher is ~98% accurate on spam, so the real log has too few bad traces to tell filters apart.
Here we corrupt a known fraction of the first N logged traces, using three kinds of corruption
(no LLM calls, so this costs nothing and is reproducible from the seed):

  flip_label      label changed to a wrong one; reasoning kept, so it contradicts the label
  swap_trace      label and reasoning copied from another email with a different label: internally
                  consistent, but wrong for this email (the hardest kind to catch)
  spec_violation  label kept, reasoning replaced by a short generic sentence that cites no clue or rule
                  (breaks the "at least 10 words, cite the clues / the rule" spec in the docstring)

Writes data/{task}_noisy_traces.jsonl: the first N traces (same fields as {task}_traces.jsonl), with
`injected` = kind or null and `orig_label`. The filters never see these two fields.

Usage: python -m filter.inject --task spam [--rate 0.3 --n 1000 --seed 0]
"""
import argparse
import json
import random
from collections import Counter

from common.config import DATA_DIR, LABELS
from common.io import read_jsonl

KINDS = ("flip_label", "swap_trace", "spec_violation")


def corrupt(trace: dict, kind: str, pool: list[dict], labels: tuple, rng: random.Random) -> dict:
    """Return a corrupted copy of one trace."""
    out = dict(trace, injected=kind, orig_label=trace["label"])
    if kind == "flip_label":
        out["label"] = rng.choice([l for l in labels if l != trace["label"]])
    elif kind == "swap_trace":
        donor = rng.choice([t for t in pool if t["label"] != trace["label"]])
        out["label"], out["reasoning"] = donor["label"], donor["reasoning"]
    elif kind == "spec_violation":
        out["reasoning"] = f"It is {trace['label'].replace('_', ' ')}."
    return out


def inject(traces: list[dict], labels: tuple, rate: float, seed: int) -> list[dict]:
    """Corrupt round(rate * len) traces, split evenly over KINDS; the rest are kept as they are."""
    rng = random.Random(seed)
    chosen = rng.sample(range(len(traces)), round(rate * len(traces)))
    kind_of = {i: KINDS[j % len(KINDS)] for j, i in enumerate(chosen)}
    return [corrupt(t, kind_of[i], traces, labels, rng) if i in kind_of else dict(t, injected=None, orig_label=t["label"])
            for i, t in enumerate(traces)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=list(LABELS))
    ap.add_argument("--rate", type=float, default=0.3)
    ap.add_argument("--n", type=int, default=1000, help="first N traces (the Part A training pool)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    traces = sorted(read_jsonl(DATA_DIR / f"{args.task}_traces.jsonl"), key=lambda t: t["id"])[: args.n]
    noisy = inject(traces, LABELS[args.task], args.rate, args.seed)
    path = DATA_DIR / f"{args.task}_noisy_traces.jsonl"
    with open(path, "w") as f:
        for t in noisy:
            f.write(json.dumps(t) + "\n")
    meta = {"rate": args.rate, "n": args.n, "seed": args.seed, "kinds": Counter(t["injected"] for t in noisy if t["injected"])}
    (DATA_DIR / f"{args.task}_noisy_meta.json").write_text(json.dumps(meta))
    print(f"wrote {len(noisy)} traces to {path}: {dict(meta['kinds'])}")


if __name__ == "__main__":
    main()
