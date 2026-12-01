"""Build the spam stream: 3,000 Enron-spam emails (human labels) in a fixed random order."""
import random

from datasets import load_dataset

from common.config import DATA_DIR, SEED, STREAM_LENGTH
from common.io import write_jsonl

MAX_CHARS = 1500  # truncate long emails to bound teacher cost


def main():
    ds = load_dataset("SetFit/enron_spam", split="train")
    rng = random.Random(SEED)
    # Drop empty and duplicate texts so exact-match caching is not trivially inflated by dataset dupes
    seen, rows = set(), []
    for r in ds:
        text = f"Subject: {r['subject'].strip()}\n\n{r['message'].strip()}"[:MAX_CHARS]
        if len(r["message"].strip()) < 20 or text in seen:
            continue
        seen.add(text)
        rows.append({"email": text, "gt": "spam" if r["label"] == 1 else "not_spam"})
    rng.shuffle(rows)
    stream = [{"id": i, **r} for i, r in enumerate(rows[:STREAM_LENGTH])]
    write_jsonl(DATA_DIR / "spam_stream.jsonl", stream)
    n_spam = sum(r["gt"] == "spam" for r in stream)
    print(f"spam stream: {len(stream)} calls, {n_spam} spam / {len(stream) - n_spam} not_spam")


if __name__ == "__main__":
    main()
