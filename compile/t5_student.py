"""Compile target: Flan-T5 + LoRA, trained as in Distilling Step-by-Step.

Three setups (our track):
  labels             input -> label
  labels_reasoning   input -> label  +  lambda * (input -> teacher reasoning)
  filtered           same as labels_reasoning, only traces with verifier_pass = True (Haiku checker)
  filtered_agentpex  same as labels_reasoning, only traces AgentPex passes (aggregate score >= 70)

Two task prefixes share one model: "[label]" and "[explain]". At inference only the
label is scored, in one forward pass: the encoder runs once, and the decoder scores
every candidate label string; a softmax over those scores (divided by a fitted
temperature) gives the prediction and its confidence.
"""
import gc
import json
import math
import random
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, get_peft_model, PeftModel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from common.config import LABELS, SEED

BASE_MODEL = "google/flan-t5-base"
MAX_INPUT_TOKENS = 256
MAX_RATIONALE_TOKENS = 64
INSTRUCTIONS = {
    "spam": "Classify the email as spam or not_spam.",
    "triage": "Triage the email as urgent, action_needed, fyi or ignore.",
}
DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")


@dataclass
class CompileConfig:
    setup: str                  # labels | labels_reasoning | filtered
    lora_rank: int = 16
    lr: float = 5e-4
    batch_size: int = 8
    epochs: float = 8.0
    min_steps: int = 200        # small N still gets enough updates (v1 used 60, which collapsed to the majority class at N=100)
    max_steps: int = 1000
    rationale_weight: float = 1.0   # lambda
    holdout_frac: float = 0.2       # for temperature scaling


def gpu_name() -> str | None:
    """Recorded with every compile so its GPU time is priced at the right AWS rate."""
    return torch.cuda.get_device_name(0) if DEVICE == "cuda" else None


def _source(task: str, mode: str, email: str) -> str:
    return f"[{mode}] {INSTRUCTIONS[task]}\n{email}"


class Student:
    """A compiled function: base model + LoRA adapter + temperature."""

    def __init__(self, task: str, model, tokenizer, temperature: float = 1.0):
        self.task, self.model, self.tok, self.temperature = task, model, tokenizer, temperature
        self.labels = list(LABELS[task])
        # Tokenized candidate labels, padded, for class scoring
        enc = tokenizer(self.labels, padding=True, return_tensors="pt")
        self.label_ids = enc.input_ids.to(DEVICE)
        self.label_mask = enc.attention_mask.to(DEVICE)

    @torch.no_grad()
    def logits(self, emails: list[str], batch_size: int = 32) -> np.ndarray:
        """Per-class log-likelihood scores (n_emails x n_labels), before temperature."""
        self.model.eval()
        n_cls = len(self.labels)
        out = []
        for i in range(0, len(emails), batch_size):
            batch = [_source(self.task, "label", e) for e in emails[i:i + batch_size]]
            enc = self.tok(batch, max_length=MAX_INPUT_TOKENS, truncation=True, padding=True, return_tensors="pt").to(DEVICE)
            enc_out = self.model.get_encoder()(**enc)
            b = enc.input_ids.shape[0]
            # Repeat each encoding once per candidate label
            hidden = enc_out.last_hidden_state.repeat_interleave(n_cls, dim=0)
            attn = enc.attention_mask.repeat_interleave(n_cls, dim=0)
            tgt = self.label_ids.repeat(b, 1)
            tgt_mask = self.label_mask.repeat(b, 1)
            dec = self.model(encoder_outputs=(hidden,), attention_mask=attn, labels=tgt.masked_fill(tgt_mask == 0, -100))
            logp = torch.log_softmax(dec.logits.float(), dim=-1)
            tok_logp = logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1) * tgt_mask
            out.append(tok_logp.sum(-1).view(b, n_cls).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, n_cls))

    def predict_proba(self, emails: list[str]) -> np.ndarray:
        return softmax(self.logits(emails) / self.temperature)

    def save(self, path: Path, meta: dict):
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)
        (path / "meta.json").write_text(json.dumps({**meta, "temperature": self.temperature}, indent=2))


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Temperature scaling: pick T minimizing held-out NLL (grid search in log space)."""
    if len(y) == 0:
        return 1.0
    best_t, best_nll = 1.0, float("inf")
    for t in np.exp(np.linspace(np.log(0.05), np.log(50), 200)):
        p = softmax(logits / t)
        nll = -np.mean(np.log(p[np.arange(len(y)), y] + 1e-12))
        if nll < best_nll:
            best_t, best_nll = float(t), nll
    return best_t


def _load_base():
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(BASE_MODEL)
    return tok, model


def compile_student(task: str, traces: list[dict], cfg: CompileConfig, seed: int = SEED) -> tuple[Student, dict]:
    """Train a LoRA adapter on logged teacher traces (each: email, label, reasoning[, verifier_pass]).

    Returns the student and a stats dict (train time in seconds, n used, temperature, ...).
    """
    rng = random.Random(seed)
    torch.manual_seed(seed)
    if cfg.setup == "filtered":
        traces = [t for t in traces if t.get("verifier_pass", True)]
    elif cfg.setup == "filtered_agentpex":
        traces = [t for t in traces if t.get("agentpex_pass", True)]
    traces = list(traces)
    rng.shuffle(traces)
    n_hold = max(2, int(round(cfg.holdout_frac * len(traces)))) if len(traces) >= 5 else 0
    hold, train = traces[:n_hold], traces[n_hold:]

    tok, base = _load_base()
    lora = LoraConfig(r=cfg.lora_rank, lora_alpha=2 * cfg.lora_rank, lora_dropout=0.05,
                      target_modules=["q", "k", "v", "o", "wi_0", "wi_1", "wo"], task_type="SEQ_2_SEQ_LM")
    model = get_peft_model(base, lora).to(DEVICE)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.lr)
    use_rationale = cfg.setup in ("labels_reasoning", "filtered", "filtered_agentpex")

    steps = int(min(cfg.max_steps, max(cfg.min_steps, math.ceil(cfg.epochs * len(train) / cfg.batch_size))))
    start = time.perf_counter()
    model.train()
    order: list[int] = []
    for step in range(steps):
        # Cycle through shuffled epochs
        if len(order) < cfg.batch_size:
            order += rng.sample(range(len(train)), len(train))
        batch = [train[order.pop()] for _ in range(min(cfg.batch_size, len(train)))]
        loss = _seq2seq_loss(model, tok, [_source(task, "label", b["email"]) for b in batch], [b["label"] for b in batch], 8)
        if use_rationale:
            loss = loss + cfg.rationale_weight * _seq2seq_loss(
                model, tok, [_source(task, "explain", b["email"]) for b in batch],
                [b["reasoning"] for b in batch], MAX_RATIONALE_TOKENS)
        loss.backward()
        opt.step()
        opt.zero_grad()
    if DEVICE == "mps":
        torch.mps.synchronize()
    elif DEVICE == "cuda":
        torch.cuda.synchronize()
    train_s = time.perf_counter() - start

    student = Student(task, model, tok)
    if hold:
        label_index = {l: i for i, l in enumerate(student.labels)}
        student.temperature = fit_temperature(student.logits([h["email"] for h in hold]),
                                              np.array([label_index[h["label"]] for h in hold]))
    stats = {"task": task, **asdict(cfg), "n_logged": len(traces) + 0, "n_train": len(train), "n_holdout": len(hold),
             "steps": steps, "train_seconds": train_s, "temperature": student.temperature, "device": DEVICE,
             "gpu_name": gpu_name()}
    return student, stats


def _seq2seq_loss(model, tok, sources, targets, max_target_tokens):
    enc = tok(sources, max_length=MAX_INPUT_TOKENS, truncation=True, padding=True, return_tensors="pt").to(DEVICE)
    lab = tok(targets, max_length=max_target_tokens, truncation=True, padding=True, return_tensors="pt").input_ids.to(DEVICE)
    lab[lab == tok.pad_token_id] = -100
    return model(**enc, labels=lab).loss


def load_student(task: str, path: Path) -> Student:
    meta = json.loads((Path(path) / "meta.json").read_text())
    tok, base = _load_base()
    model = PeftModel.from_pretrained(base, path).to(DEVICE)
    return Student(task, model, tok, meta["temperature"])


def release(student: "Student") -> None:
    """Free GPU memory between compiles (many compiles run in one process)."""
    del student.model
    gc.collect()
    if DEVICE == "mps":
        torch.mps.empty_cache()
    elif DEVICE == "cuda":
        torch.cuda.empty_cache()
