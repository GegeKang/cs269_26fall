"""Build the triage stream: sample 3,000 specs, have the LLM write each email, keep code ground truth.

The LLM only writes subject + body for a given spec; the sender header is fixed
by code, and a post-condition checks that each required deadline phrase appears
verbatim, so the text matches the spec that the ground-truth rule reads.
"""
import asyncio
import json
import random
from collections import Counter

from pydantic import BaseModel

from ai_functions import ai_function
from common.config import DATA_DIR, SEED, STREAM_LENGTH
from common.io import read_jsonl, write_jsonl
from stream.triage_rules import render_email, sample_spec
from teacher.bedrock import make_model, run_many

BATCH = 10
SPECS_PATH = DATA_DIR / "triage_specs.jsonl"
WRITTEN_PATH = DATA_DIR / "triage_written.jsonl"


class WrittenEmail(BaseModel):
    id: int
    subject: str
    body: str


class EmailBatch(BaseModel):
    emails: list[WrittenEmail]


def spec_brief(s: dict) -> dict:
    """What the writer sees: the spec without the label."""
    return {
        "id": s["id"],
        "sender": s["sender"],
        "topic": s["topic"],
        "reports_incident": s["incident"],  # None, "outage" or "security"
        "asks_recipient_to_do_a_task": s["has_request"],
        "deadline_phrase_to_include_verbatim": s["deadline_phrase"],
        "use_urgent_sounding_words_without_real_urgency": s["false_urgency"],
    }


def make_writer():
    def check_batch(batch: EmailBatch, specs_json: str) -> None:
        specs = {s["id"]: s for s in json.loads(specs_json)}
        got = {e.id: e for e in batch.emails}
        assert set(got) == set(specs), f"Write exactly one email for each id: {sorted(specs)}"
        for i, s in specs.items():
            phrase = s["deadline_phrase_to_include_verbatim"]
            if phrase:
                assert phrase in got[i].body, f"Email {i} must contain the exact phrase '{phrase}'"

    @ai_function(model=make_model(temperature=0.9, max_tokens=4096), post_conditions=[check_batch],
                 max_attempts=3, coordinator_tools_enabled=False)
    def write_emails(specs_json: str) -> EmailBatch:
        """
        Write one realistic workplace email for each spec below. Every email is written BY the given sender TO Alex,
        an employee at our company, and is signed with the sender's own name (or the sender's brand/system name).
        Write only the subject and body (no From line); the body is 40-120 words. Vary tone and length.
        Follow each spec exactly:
        - reports_incident: if "outage", the email reports a production system that is down for users; if "security",
          it reports a security incident (breach, compromised account or leaked credentials); if null, mention no incident.
        - asks_recipient_to_do_a_task: if true, the email clearly asks the recipient personally to do one work task
          (reply, review, approve, send, fix or attend). If false, it must not ask the recipient to do anything
          (marketing emails may still say things like "shop now").
        - deadline_phrase_to_include_verbatim: if given, put this exact phrase in the body as the task's deadline;
          if null, mention no deadline or due date at all.
        - use_urgent_sounding_words_without_real_urgency: if true, use words like "URGENT", "important" or "last chance"
          (e.g. in the subject) even though nothing about the email changes.
        Specs (JSON):
        {specs_json}
        """

    return write_emails


def main():
    rng = random.Random(SEED)
    specs = [sample_spec(rng, i) for i in range(STREAM_LENGTH)]
    write_jsonl(SPECS_PATH, specs)
    print("label distribution:", Counter(s["label"] for s in specs))

    done = {r["id"] for r in read_jsonl(WRITTEN_PATH)}
    todo = [s for s in specs if s["id"] not in done]
    batches = [todo[i:i + BATCH] for i in range(0, len(todo), BATCH)]
    print(f"{len(done)} already written, {len(batches)} batches to go")

    writer = make_writer()

    def on_done(i, out):
        if isinstance(out, Exception):
            print(f"batch {i} failed: {out!r}"[:200])
            return
        for e in out.value.emails:
            with open(WRITTEN_PATH, "a") as f:
                f.write(json.dumps({"id": e.id, "subject": e.subject, "body": e.body}) + "\n")

    kwargs = [{"specs_json": json.dumps([spec_brief(s) for s in b], indent=1)} for b in batches]
    asyncio.run(run_many(writer, "triage_generation", kwargs, concurrency=6, on_done=on_done))

    # Assemble the stream in spec order (specs are already a random sample, so id order is the fixed random order)
    written = {r["id"]: r for r in read_jsonl(WRITTEN_PATH)}
    stream = [
        {"id": s["id"], "email": render_email(s, written[s["id"]]["subject"], written[s["id"]]["body"]), "gt": s["label"]}
        for s in specs if s["id"] in written
    ]
    write_jsonl(DATA_DIR / "triage_stream.jsonl", stream)
    print(f"triage stream: {len(stream)} calls (missing {len(specs) - len(stream)})")


if __name__ == "__main__":
    main()
