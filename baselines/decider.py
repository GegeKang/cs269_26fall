"""Zero-shot Strands Decider baseline: the pretrained decision model, no training on our data.

Each email is the `state`; one choice question lists the task's labels. The Decider
returns a probability per label and a confidence; at replay time it answers when its
confidence >= tau and escalates to the teacher otherwise (it never learns from them).

Usage (GPU machine): python -m baselines.decider --task spam
Writes results/cache/decider_{task}.pkl with per-call probabilities and measured latency.
"""
import argparse
import pickle
import time

import numpy as np

from common.config import DATA_DIR, LABELS, RESULTS_DIR
from common.io import read_jsonl
from stream.triage_rules import TRIAGE_RULES

CHECKPOINT = "StrandsAgents/strands-decider-2B-qwen3.5-v1-2610"

QUESTIONS = {
    "spam": ("Is this email spam?", {
        "spam": "unsolicited bulk or scam email",
        "not_spam": "a normal personal or business email",
    }),
    "triage": ("Triage this email for the recipient using these rules.\n" + TRIAGE_RULES, {
        "urgent": "production outage or security incident; or a client deadline within two days; or a manager deadline today",
        "action_needed": "asks the recipient to do a work task or has a deadline, and is not urgent",
        "fyi": "a person shares information and asks for nothing",
        "ignore": "newsletter, marketing or automated notification that asks for nothing",
    }),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["spam", "triage"])
    args = ap.parse_args()
    from strands_decider.infer import load_engine
    from strands_decider.schema import ChoiceQuestion

    engine = load_engine(CHECKPOINT, device="cuda")
    instructions, criteria = QUESTIONS[args.task]
    question = {"label": ChoiceQuestion(instructions=instructions, criteria=criteria)}
    labels = LABELS[args.task]
    emails = [r["email"] for r in read_jsonl(DATA_DIR / f"{args.task}_stream.jsonl")]

    engine.ask(emails[0], question)  # warm-up
    probs, seconds = np.zeros((len(emails), len(labels))), []
    for i, email in enumerate(emails):  # one call at a time, as calls arrive
        start = time.perf_counter()
        ans = engine.ask(email, question).answers["label"]
        seconds.append(time.perf_counter() - start)
        probs[i] = [ans.probabilities.get(l, 0.0) for l in labels]
        if (i + 1) % 500 == 0:
            print(f"{args.task}: {i + 1}/{len(emails)}", flush=True)
    out = RESULTS_DIR / "cache" / f"decider_{args.task}.pkl"
    pickle.dump({"probs": probs, "seconds_per_call": float(np.median(seconds)), "checkpoint": CHECKPOINT}, open(out, "wb"))
    gt = np.array([labels.index(r["gt"]) for r in read_jsonl(DATA_DIR / f"{args.task}_stream.jsonl")])
    print(f"{args.task}: zero-shot accuracy {(probs.argmax(1) == gt).mean():.3f}, median {np.median(seconds):.3f}s/call")


if __name__ == "__main__":
    main()
