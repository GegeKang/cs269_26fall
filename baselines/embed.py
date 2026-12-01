"""Sentence embeddings for the semantic cache and logistic-regression baselines (cached on disk)."""
import time

import numpy as np

from common.config import DATA_DIR, RESULTS_DIR
from common.io import read_jsonl

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CACHE = RESULTS_DIR / "cache"


def stream_embeddings(task: str) -> tuple[np.ndarray, float]:
    """L2-normalized embeddings for every call in the stream, plus measured seconds per call."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path, meta = CACHE / f"{task}_emb.npy", CACHE / f"{task}_emb_seconds.txt"
    if path.exists():
        return np.load(path), float(meta.read_text())
    from sentence_transformers import SentenceTransformer
    import torch
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    model = SentenceTransformer(EMBED_MODEL, device=device)
    emails = [r["email"] for r in read_jsonl(DATA_DIR / f"{task}_stream.jsonl")]
    # Per-call latency measured one at a time (calls arrive one by one), on a small sample
    start = time.perf_counter()
    for e in emails[:50]:
        model.encode([e], normalize_embeddings=True)
    sec_per_call = (time.perf_counter() - start) / 50
    emb = model.encode(emails, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    np.save(path, emb)
    meta.write_text(str(sec_per_call))
    return emb, sec_per_call
