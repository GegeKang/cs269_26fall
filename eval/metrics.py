"""Metrics from the spec: ECE, risk-coverage, break-even N*."""
import numpy as np


def ece(conf: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> float:
    """Expected calibration error with equal-width confidence bins."""
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    if len(conf) == 0:
        return float("nan")
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def risk_coverage(conf: np.ndarray, correct: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Answer the most confident calls first: error rate among answered calls vs. fraction answered."""
    # Stable sort: many calls share a confidence of ~1.0, and an unstable sort made AURC differ between machines
    order = np.argsort(-np.asarray(conf), kind="stable")
    c = np.asarray(correct, float)[order]
    answered = np.arange(1, len(c) + 1)
    coverage = answered / len(c)
    risk = 1 - np.cumsum(c) / answered
    return coverage, risk


def aurc(conf, correct) -> float:
    """Area under the risk-coverage curve (lower is better)."""
    cov, risk = risk_coverage(conf, correct)
    return float(np.trapezoid(risk, cov)) if len(cov) > 1 else float("nan")


def empirical_break_even(cum_cost: np.ndarray, cum_cost_llm: np.ndarray) -> int | None:
    """First call count after which the strategy stays cheaper than always calling the LLM (None if never)."""
    cheaper = cum_cost < cum_cost_llm
    if not cheaper[-1]:
        return None
    last_not = np.where(~cheaper)[0]
    return int(last_not[-1] + 2) if len(last_not) else 1


def formula_break_even(c_collect: float, c_train: float, c_llm: float, fallback_rate: float, c_student: float) -> float | None:
    """N* = (C_collect + C_train) / (c_LLM (1 - f) - c_student); None when the denominator is not positive."""
    saving = c_llm * (1 - fallback_rate) - c_student
    return (c_collect + c_train) / saving if saving > 0 else None


def mcnemar_exact(correct_a: np.ndarray, correct_b: np.ndarray) -> dict:
    """Paired comparison of two classifiers on the same calls: exact two-sided McNemar (binomial) test.

    b = calls only A gets right, c = calls only B gets right; p = P(as uneven a split | each discordant call is a coin flip).
    """
    from math import comb
    a, bb = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    b, c = int((a & ~bb).sum()), int((~a & bb).sum())
    n, k = b + c, min(b, c)
    p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
    return {"only_a_right": b, "only_b_right": c, "diff_points": float(100 * (a.mean() - bb.mean())), "p_value": float(p)}
