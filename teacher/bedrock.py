"""Bedrock model factory and a traced runner that measures tokens, cost and latency.

AI Functions do not return usage directly, but every model call inside a cycle
emits a TokenUsageEvent on the coordinator. `run_traced` runs the function via
`AIFunction.trace` and sums those events, so cost comes from measured tokens.
"""
import asyncio
import time
from dataclasses import dataclass
from typing import Any

import boto3
from botocore.config import Config
from strands.models import BedrockModel

from ai_functions.types.events import EventKind
from common.config import AWS_PROFILE, AWS_REGION, TEACHER_MODEL_ID, teacher_cost
from common.io import check_budget, record_spend


def make_model(temperature: float = 0.0, max_tokens: int = 1024) -> BedrockModel:
    session = boto3.Session(profile_name=AWS_PROFILE, region_name=AWS_REGION)
    return BedrockModel(
        boto_session=session,
        boto_client_config=Config(retries={"max_attempts": 10, "mode": "adaptive"}, read_timeout=120),
        model_id=TEACHER_MODEL_ID,
        temperature=temperature,
        max_tokens=max_tokens,
    )


@dataclass
class TracedCall:
    value: Any
    input_tokens: int
    output_tokens: int
    model_calls: int     # each retry/structured-output round is one model call
    cost_usd: float
    latency_s: float


async def run_traced(fn, purpose: str, **kwargs) -> TracedCall:
    """Run one AI Function call, returning its value plus measured usage and cost."""
    check_budget()
    start = time.perf_counter()
    result = await fn.trace(**kwargs)
    latency = time.perf_counter() - start
    events = await result.coordinator.get_events(result.thread_id, kinds=[EventKind.TOKEN_USAGE])
    in_tok = sum(e.token_usage.input_tokens + e.token_usage.cache_read_tokens + e.token_usage.cache_write_tokens for e in events)
    out_tok = sum(e.token_usage.output_tokens for e in events)
    cost = teacher_cost(in_tok, out_tok)
    record_spend(cost, purpose)
    return TracedCall(result.value, in_tok, out_tok, len(events), cost, latency)


async def run_many(fn, purpose: str, kwargs_list: list[dict], concurrency: int = 8, on_done=None):
    """Run many traced calls concurrently; `on_done(index, TracedCall | Exception)` is called as each finishes."""
    sem = asyncio.Semaphore(concurrency)

    async def one(i, kw):
        async with sem:
            for attempt in range(4):
                try:
                    out = await run_traced(fn, purpose, **kw)
                    break
                except Exception as e:  # throttling / transient failures: back off and retry
                    if type(e).__name__ == "SpendCapExceeded" or attempt == 3:
                        out = e
                        break
                    await asyncio.sleep(2 ** attempt * 3)
            if on_done:
                on_done(i, out)
            return out

    return await asyncio.gather(*(one(i, kw) for i, kw in enumerate(kwargs_list)))
