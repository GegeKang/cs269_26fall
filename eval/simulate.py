"""Phase 5: replay the time-ordered stream for every strategy.

Every strategy is replayed offline from the single teacher log: when a strategy
would call the LLM, it gets the logged teacher answer and is charged the logged
teacher cost and latency. Only teacher (or fallback) answers enter the training
pool -- never the compiled function's own answers (no self-labelling).

Schedule (fixed-N trigger): compile at calls 10, 100, 1000, then recompile every
500 calls from all labels logged so far. Between compiles the compiled function
answers when its confidence >= tau, else the call escalates to the teacher.
"""
from dataclasses import dataclass, field

import numpy as np

from common.config import (COMPILE_POINTS, DATA_DIR, GPU_PRICE_PER_HOUR, LABELS, RECOMPILE_EVERY, STREAM_LENGTH,
                           gpu_price_per_second)
from common.io import read_jsonl

GPU_PER_SECOND = GPU_PRICE_PER_HOUR / 3600
AGENTPEX_PASS = 70  # aggregate score threshold, fixed before looking at results


def compile_schedule(n_calls: int = STREAM_LENGTH) -> list[int]:
    later = list(range(COMPILE_POINTS[-1] + RECOMPILE_EVERY, n_calls, RECOMPILE_EVERY))
    return [c for c in (*COMPILE_POINTS, *later) if c < n_calls]


@dataclass
class TaskLog:
    """Everything the replay needs about one task, aligned by stream position."""
    task: str
    emails: list[str]
    gt: np.ndarray            # class index
    teacher: np.ndarray       # teacher class index
    reasoning: list[str]
    llm_cost: np.ndarray      # USD per teacher call (with reasoning)
    llm_latency: np.ndarray   # seconds
    label_only_ratio: float   # cost of a labels-only teacher call / cost of a call with reasoning
    verifier_pass: np.ndarray
    verifier_cost: np.ndarray
    agentpex_score: np.ndarray = None   # AgentPex aggregate score 0-100 (nan if not evaluated)
    agentpex_pass: np.ndarray = None
    agentpex_cost: np.ndarray = None    # GPU time of the local AgentPex model, priced per trace
    labels: tuple = ()
    agentpex_meta: dict = None          # model and GPU of the AgentPex run (data/{task}_agentpex_meta.json)
    agentpex_cost_recorded: bool = True # False when the saved GPU time cannot cover the scored traces

    def traces(self, idx) -> list[dict]:
        return [{"email": self.emails[i], "label": self.labels[self.teacher[i]], "reasoning": self.reasoning[i],
                 "verifier_pass": bool(self.verifier_pass[i]), "agentpex_pass": bool(self.agentpex_pass[i])} for i in idx]


def load_task(task: str) -> TaskLog:
    labels = LABELS[task]
    li = {l: i for i, l in enumerate(labels)}
    stream = read_jsonl(DATA_DIR / f"{task}_stream.jsonl")
    tr = {r["id"]: r for r in read_jsonl(DATA_DIR / f"{task}_traces.jsonl")}
    ver = {r["id"]: r for r in read_jsonl(DATA_DIR / f"{task}_verifier.jsonl")}
    lo = read_jsonl(DATA_DIR / f"{task}_label_only.jsonl")
    apx = {r["id"]: r for r in read_jsonl(DATA_DIR / f"{task}_agentpex.jsonl")}
    apx_meta = DATA_DIR / f"{task}_agentpex_meta.json"
    # AgentPex runs on our own GPUs: price its wall-clock GPU time (n_gpus x hours) per evaluated trace
    apx_cost_each, m, recorded = 0.0, None, True
    if apx_meta.exists() and apx:
        import json as _json
        m = _json.loads(apx_meta.read_text())
        apx_cost_each = m["gpu_hours"] * 3600 * gpu_price_per_second(m.get("gpu_name")) / max(1, len(apx))
        # An LLM judge needs well over 0.5 s per trace. Less than that means the saved time covers only part of
        # the run (triage: the meta file kept only the last 12 s restart), so the cost is unknown, not ~0.
        recorded = m["gpu_hours"] * 3600 >= 0.5 * len(apx)
    stream = [r for r in stream if r["id"] in tr]  # (all ids, once labelling is complete)
    # Labels-only teacher cost, measured on a subset: ratio vs. the same calls with reasoning
    lo_ids = [r["id"] for r in lo if r["id"] in tr]
    ratio = (sum(r["cost_usd"] for r in lo) / sum(tr[i]["cost_usd"] for i in lo_ids)) if lo_ids else 1.0
    return TaskLog(
        task=task,
        emails=[r["email"] for r in stream],
        gt=np.array([li[r["gt"]] for r in stream]),
        teacher=np.array([li[tr[r["id"]]["label"]] for r in stream]),
        reasoning=[tr[r["id"]].get("reasoning", "") for r in stream],
        llm_cost=np.array([tr[r["id"]]["cost_usd"] for r in stream]),
        llm_latency=np.array([tr[r["id"]]["latency_s"] for r in stream]),
        label_only_ratio=ratio,
        # Traces without a verifier result count as passing (reported if any)
        verifier_pass=np.array([ver.get(r["id"], {}).get("verifier_pass", True) for r in stream]),
        verifier_cost=np.array([ver.get(r["id"], {}).get("cost_usd", 0.0) for r in stream]),
        agentpex_score=np.array([apx[r["id"]]["agentpex_scores"].get("aggregation_eval", np.nan) if r["id"] in apx else np.nan for r in stream]),
        agentpex_pass=np.array([apx[r["id"]]["agentpex_scores"].get("aggregation_eval", 100) >= AGENTPEX_PASS if r["id"] in apx else True for r in stream]),
        agentpex_cost=np.array([apx_cost_each if r["id"] in apx else 0.0 for r in stream]),
        labels=labels,
        agentpex_meta=m,
        agentpex_cost_recorded=recorded,
    )


@dataclass
class Replay:
    name: str
    pred: np.ndarray
    used_llm: np.ndarray
    conf: np.ndarray           # compiled function's confidence (nan where none ran)
    cost: np.ndarray           # per-call serving cost
    latency: np.ndarray
    extra_cost: np.ndarray     # one-off costs charged at a call (training, verification)
    compiles: list = field(default_factory=list)

    @property
    def cum_cost(self) -> np.ndarray:
        return np.cumsum(self.cost + self.extra_cost)


def replay_compiled(log: TaskLog, name: str, compile_fn, tau: float, llm_cost: np.ndarray,
                    student_seconds_per_call: float, schedule=None, label_cost: np.ndarray | None = None,
                    min_holdout: int = 0) -> Replay:
    """Generic gated replay.

    compile_fn(pool_indices) -> (predict_fn, train_seconds, info); predict_fn(indices) -> probs (len x n_classes).
    label_cost[i] is charged when call i's teacher answer joins the pool (e.g. verifying it).
    min_holdout (calibration guard): a compiled model whose temperature was fit on fewer held-out labels
    (info["n_holdout"]) is not trusted -- the gate stays closed, every call in its window goes to the LLM,
    and labels keep accumulating. Without it, a model calibrated on 2 examples can report ~100% confidence,
    answer everything, and starve the pool of new labels (the "cold-start overconfidence trap").
    """
    n = len(log.gt)
    schedule = schedule or compile_schedule(n)
    pred, used = log.teacher.copy(), np.ones(n, bool)
    conf = np.full(n, np.nan)
    cost, latency, extra = llm_cost.copy(), log.llm_latency.copy(), np.zeros(n)
    label_cost = np.zeros(n) if label_cost is None else label_cost
    pool: list[int] = []
    compiles = []
    bounds = schedule + [n]
    # Before the first compile every call goes to the LLM
    for i in range(schedule[0]):
        pool.append(i)
        extra[i] += label_cost[i]
    for k, start in enumerate(schedule):
        end = bounds[k + 1]
        predict, train_s, info = compile_fn(list(pool))
        extra[start] += train_s * GPU_PER_SECOND
        trusted = info.get("n_holdout", min_holdout) >= min_holdout
        compiles.append({"at": start, "n_pool": len(pool), "train_seconds": train_s, "trusted": trusted, **info})
        if not trusted:  # gate closed: the LLM answers every call in this window and each answer is logged
            for i in range(start, end):
                pool.append(i)
                extra[i] += label_cost[i]
            continue
        probs = predict(list(range(start, end)))
        for j, i in enumerate(range(start, end)):
            conf[i] = probs[j].max()
            student_cost = student_seconds_per_call * GPU_PER_SECOND
            if conf[i] >= tau:
                pred[i], used[i] = probs[j].argmax(), False
                cost[i], latency[i] = student_cost, student_seconds_per_call
            else:  # escalate: pay for the student call and the teacher call, log the teacher label
                cost[i] = student_cost + llm_cost[i]
                latency[i] = student_seconds_per_call + log.llm_latency[i]
                pool.append(i)
                extra[i] += label_cost[i]
    return Replay(name, pred, used, conf, cost, latency, extra, compiles)


def labels_only_cost(log: TaskLog) -> np.ndarray:
    """Per-call cost of a teacher asked for the label only (no rationale), from the measured ratio."""
    return log.llm_cost * log.label_only_ratio


def replay_always_llm(log: TaskLog, llm_cost: np.ndarray | None = None) -> Replay:
    n = len(log.gt)
    llm_cost = labels_only_cost(log) if llm_cost is None else llm_cost
    return Replay("always_llm", log.teacher.copy(), np.ones(n, bool), np.full(n, np.nan),
                  llm_cost.copy(), log.llm_latency.copy(), np.zeros(n))


def replay_exact_cache(log: TaskLog) -> Replay:
    r = replay_always_llm(log)
    r.name = "exact_cache"
    seen: dict[str, int] = {}
    for i, e in enumerate(log.emails):
        if e in seen:
            r.pred[i], r.used_llm[i], r.cost[i], r.latency[i] = seen[e], False, 0.0, 0.0
        else:
            seen[e] = log.teacher[i]
    return r


def replay_semantic_cache(log: TaskLog, emb: np.ndarray, threshold: float, embed_seconds: float) -> Replay:
    """Nearest neighbour among past LLM-answered calls; reuse its label when cosine similarity >= threshold."""
    n = len(log.gt)
    r = replay_always_llm(log)
    r.name = f"semantic_cache@{threshold}"
    emb_cost = embed_seconds * GPU_PER_SECOND
    cached: list[int] = []
    for i in range(n):
        if cached:
            sims = emb[cached] @ emb[i]
            j = int(sims.argmax())
            r.conf[i] = sims[j]
            if sims[j] >= threshold:
                r.pred[i], r.used_llm[i] = log.teacher[cached[j]], False
                r.cost[i], r.latency[i] = emb_cost, embed_seconds
                continue
        r.cost[i] += emb_cost
        r.latency[i] += embed_seconds
        cached.append(i)
    return r


def replay_zero_shot(log: TaskLog, name: str, probs: np.ndarray, tau: float, seconds_per_call: float) -> Replay:
    """A model with no training on our data (zero-shot Decider): answer when confident, else escalate."""
    r = replay_always_llm(log)
    r.name = name
    serve = seconds_per_call * GPU_PER_SECOND
    r.conf = probs.max(1)
    answer = r.conf >= tau
    r.pred = np.where(answer, probs.argmax(1), log.teacher)
    r.used_llm = ~answer
    r.cost = serve + np.where(answer, 0.0, r.cost)
    r.latency = seconds_per_call + np.where(answer, 0.0, log.llm_latency)
    return r


def recost_compiled(r: Replay, log: TaskLog, llm_cost: np.ndarray, student_seconds: float,
                    label_cost: np.ndarray | None = None, student_gpu: str | None = None) -> Replay:
    """Recompute a compiled replay's costs from its routing decisions (which do not depend on prices).

    Lets cached replays be re-priced (GPU rate, labels-only teacher cost) without retraining.
    Pool members are exactly the calls that used the LLM.
    """
    scored = ~np.isnan(r.conf)
    serve = student_seconds * gpu_price_per_second(student_gpu)
    r.cost = np.where(scored, serve, 0.0) + np.where(r.used_llm, llm_cost, 0.0)
    r.latency = np.where(scored, student_seconds, 0.0) + np.where(r.used_llm, log.llm_latency, 0.0)
    r.extra_cost = np.zeros(len(r.cost))
    for c in r.compiles:
        r.extra_cost[c["at"]] += c["train_seconds"] * gpu_price_per_second(c.get("gpu_name"))
    if label_cost is not None:
        r.extra_cost += np.where(r.used_llm, label_cost, 0.0)
    return r
