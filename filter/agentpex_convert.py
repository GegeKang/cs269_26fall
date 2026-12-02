"""Convert teacher traces into AgentPex's standard trace format.

Each teacher call becomes one single-step agent trace:
  system prompt = the teacher AI Function's instructions (its docstring, incl. the triage rules)
  tool          = the structured-output tool the teacher must call (SpamVerdict / TriageVerdict)
  messages      = user: the email -> assistant: tool call with {reasoning, label} -> tool: validated

AgentPex then extracts specifications from the system prompt and tool schema and checks
each trace against them. It never sees ground truth.

Usage: python -m filter.agentpex_convert --task spam --limit 1500   -> data/agentpex/{task}_traces.json
       python -m filter.agentpex_convert --task spam --variant noisy  -> reads data/spam_noisy_traces.jsonl
                                                                     (filter/inject.py), writes data/agentpex/spam_noisy_traces.json
"""
import argparse
import json

from common.config import DATA_DIR
from common.io import read_jsonl
from stream.triage_rules import TRIAGE_RULES
from teacher.functions import SpamVerdict, TriageVerdict

SYSTEM_PROMPTS = {
    "spam": (
        "Decide whether the email in the user message is spam (unsolicited bulk or scam email) or not_spam "
        "(a normal personal or business email). Answer only by calling the SpamVerdict tool: give the clues in "
        "the email that decide the label in the reasoning field (1-2 sentences, at least 10 words, citing only "
        "clues that are actually in the email), then the label."
    ),
    "triage": (
        "You triage a busy employee's inbox. Assign exactly one label to the email in the user message using "
        "these rules.\n" + TRIAGE_RULES + "\n\nDeadlines count from the day the email was sent. Answer only by "
        "calling the TriageVerdict tool: name the numbered rule that applies and why in the reasoning field "
        "(1-2 sentences, at least 10 words), then the label."
    ),
}
SCHEMAS = {"spam": SpamVerdict, "triage": TriageVerdict}


def tool_definition(task: str) -> dict:
    model = SCHEMAS[task]
    schema = model.model_json_schema()
    schema.pop("title", None)
    return {"type": "function", "function": {
        "name": model.__name__,
        "description": f"Submit the final {task} verdict (structured output).",
        "parameters": schema,
    }}


def convert(task: str, limit: int | None, variant: str = "") -> dict:
    stream = {r["id"]: r["email"] for r in read_jsonl(DATA_DIR / f"{task}_stream.jsonl")}
    name = f"{task}_{variant}" if variant else task
    traces = sorted(read_jsonl(DATA_DIR / f"{name}_traces.jsonl"), key=lambda t: t["id"])
    if limit:
        traces = traces[:limit]
    name = SCHEMAS[task].__name__
    out = []
    for t in traces:
        call_id = f"call_{t['id']}"
        out.append({
            "model": t["model_id"],
            "trace_id": str(t["id"]),
            "messages": [
                {"role": "user", "content": stream[t["id"]]},
                {"role": "assistant", "content": None, "tool_calls": [{
                    "id": call_id, "type": "function",
                    "function": {"name": name, "arguments": json.dumps({"reasoning": t["reasoning"], "label": t["label"]})},
                }]},
                {"role": "tool", "tool_call_id": call_id, "content": f"Successfully validated {name} structured output"},
            ],
        })
    return {"system_prompt": SYSTEM_PROMPTS[task], "tools": [tool_definition(task)], "traces": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["spam", "triage"])
    ap.add_argument("--limit", type=int, default=1500)
    ap.add_argument("--variant", default="", help="e.g. noisy: read data/{task}_{variant}_traces.jsonl")
    args = ap.parse_args()
    out_dir = DATA_DIR / "agentpex"
    out_dir.mkdir(exist_ok=True)
    data = convert(args.task, args.limit, args.variant)
    name = f"{args.task}_{args.variant}" if args.variant else args.task
    path = out_dir / f"{name}_traces.json"
    path.write_text(json.dumps(data, indent=1))
    print(f"wrote {len(data['traces'])} traces to {path}")


if __name__ == "__main__":
    main()
