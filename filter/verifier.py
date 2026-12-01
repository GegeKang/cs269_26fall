"""Phase 3: verifier filtering (AgentPex fallback).

AgentPex was not available to us (not on PyPI, no offline release), so, as the
roadmap allows, the verifier is a second AI Function that checks each teacher
trace against the same docstring rules / post-conditions the teacher was given.
It sees the email, the teacher's reasoning and label, and must say whether the
trace passes. It never sees ground truth.

Usage: python -m filter.verifier --task spam
Adds rows {id, verifier_pass, issue, cost_usd, ...} to data/{task}_verifier.jsonl (resumable).
"""
import argparse
import asyncio
from typing import Literal

from pydantic import BaseModel, Field

from ai_functions import ai_function
from common.config import DATA_DIR
from common.io import append_jsonl, read_jsonl
from stream.triage_rules import TRIAGE_RULES
from teacher.bedrock import make_model, run_many


class Check(BaseModel):
    issue: str = Field(description="One sentence: the problem found, or 'none'.")
    verdict: Literal["pass", "fail"]


def make_verifiers():
    model = make_model(temperature=0.0, max_tokens=600)
    common = dict(max_attempts=3, coordinator_tools_enabled=False,
                  system_prompt="Respond only by calling the output tool, immediately. Never write any text before or after the tool call.")

    @ai_function(model=model, **common)
    def verify_spam_trace(email: str, reasoning: str, label: str) -> Check:
        """
        You audit another model's answer. Its task: decide whether an email is spam (unsolicited bulk or scam email)
        or not_spam (a normal personal or business email), explaining the clues first.
        Fail the answer if any of these hold: the reasoning cites clues that are not in the email; the reasoning
        contradicts the label; the label is wrong for this email. Otherwise pass it.
        Answer directly with the structured output.
        <email>
        {email}
        </email>
        <reasoning>{reasoning}</reasoning>
        <label>{label}</label>
        """

    @ai_function(model=model, **common)
    def verify_triage_trace(email: str, reasoning: str, label: str) -> Check:
        """
        You audit another model's answer. Its task: triage an email with these rules.
        {TRIAGE_RULES}

        Check the answer against the rules (briefly, without writing out your analysis): is the sender role read correctly,
        is a request or deadline present, is any incident present, is the first matching rule the one cited, and does
        the label follow from it?
        Fail the answer if the reasoning misreads the email, cites the wrong rule, skips an earlier rule that matches,
        or contradicts the label. Otherwise pass it. Answer directly with the structured output.
        <email>
        {email}
        </email>
        <reasoning>{reasoning}</reasoning>
        <label>{label}</label>
        """

    return {"spam": verify_spam_trace, "triage": verify_triage_trace}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["spam", "triage"])
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--limit", type=int, default=None, help="verify only the first N calls of the stream")
    args = ap.parse_args()

    emails = {r["id"]: r["email"] for r in read_jsonl(DATA_DIR / f"{args.task}_stream.jsonl")}
    traces = sorted(read_jsonl(DATA_DIR / f"{args.task}_traces.jsonl"), key=lambda t: t["id"])
    if args.limit:
        traces = traces[: args.limit]
    out_path = DATA_DIR / f"{args.task}_verifier.jsonl"
    done = {r["id"] for r in read_jsonl(out_path)}
    todo = [t for t in traces if t["id"] not in done]
    print(f"{args.task}: {len(todo)} traces to verify")
    fn = make_verifiers()[args.task]

    def on_done(k, out):
        if isinstance(out, Exception):
            print("error", todo[k]["id"], repr(out)[:150])
            return
        append_jsonl(out_path, {"id": todo[k]["id"], "verifier_pass": out.value.verdict == "pass", "issue": out.value.issue,
                                "input_tokens": out.input_tokens, "output_tokens": out.output_tokens,
                                "cost_usd": out.cost_usd, "latency_s": round(out.latency_s, 3)})
        if (k + 1) % 500 == 0:
            print(f"  {k + 1}/{len(todo)}", flush=True)

    kwargs = [{"email": emails[t["id"]], "reasoning": t["reasoning"], "label": t["label"]} for t in todo]
    asyncio.run(run_many(fn, f"verifier_{args.task}", kwargs, concurrency=args.concurrency, on_done=on_done))


if __name__ == "__main__":
    main()
