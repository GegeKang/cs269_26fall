"""Phase 5 report: compute every metric in the spec and draw the charts.

Reads the logs in data/ and the student caches in results/cache/, replays the
baselines (cheap), and writes results/summary.json, results/tables.md and
results/figures/*.png.

Usage: python -m eval.report
"""
import json
import pickle
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from baselines.embed import stream_embeddings
from baselines.logreg import make_logreg_compiler
from common.config import (COMPILE_POINTS, DATA_DIR, DEFAULT_TAU, FIGURES_DIR, RESULTS_DIR, TASKS, TAU_GRID,
                           gpu_price_per_second)
from common.io import read_jsonl, total_spend
from eval.metrics import aurc, ece, empirical_break_even, formula_break_even, mcnemar_exact, risk_coverage
from eval.simulate import (GPU_PER_SECOND, labels_only_cost, load_task, recost_compiled, replay_always_llm, replay_compiled,
                           replay_exact_cache, replay_semantic_cache, replay_zero_shot)

CACHE = RESULTS_DIR / "cache"
SETUPS = ("labels", "labels_reasoning", "filtered", "filtered_agentpex")
GUARD = 20  # calibration guard used for the main stream results (min held-out labels)
SEM_THRESHOLDS = (0.80, 0.85, 0.90, 0.95)
# Setups whose teacher calls ask only for the label (the cheaper call); all others pay for the reasoning too
LABELS_ONLY_KEYS = ("t5_labels", "logreg")
NOISE_ORDER = ("clean_labels", "clean", "noisy_labels", "noisy", "noisy_agentpex", "noisy_oracle")
NOISE_NICE = {"clean_labels": "Labels only, clean traces", "clean": "Labels + reasoning, clean traces",
              "noisy_labels": "Labels only, noisy traces", "noisy": "Labels + reasoning, noisy traces",
              "noisy_agentpex": "Labels + reasoning, noisy minus AgentPex rejects",
              "noisy_oracle": "Labels + reasoning, noisy minus injected (oracle)"}
DEFAULT_SEM = 0.90

# Fixed color per entity (reference categorical palette, light mode); always-LLM is the neutral reference
COLORS = {
    "t5_labels": "#257de0", "t5_labels_reasoning": "#f47230", "t5_filtered": "#00b894", "t5_filtered_agentpex": "#ec4647",
    "logreg": "#6a4ce2", "semantic_cache": "#ee7fac", "exact_cache": "#f2a600", "decider": "#008a17",
    "always_llm": "#666666",
}
NICE = {
    "t5_labels": "T5 labels only", "t5_labels_reasoning": "T5 labels + reasoning", "t5_filtered": "T5 + reasoning, filtered (Haiku checker)",
    "t5_filtered_agentpex": "T5 + reasoning, filtered (AgentPex)", "filtered_agentpex": "Reasoning, filtered (AgentPex)",
    "logreg": "Logistic regression", "semantic_cache": "Semantic cache", "exact_cache": "Exact-match cache",
    "always_llm": "Always LLM", "decider": "Zero-shot Decider", "labels": "Labels only", "labels_reasoning": "Labels + reasoning", "filtered": "Reasoning, filtered (Haiku checker)",
}
SETUP_COLOR = {"labels": COLORS["t5_labels"], "labels_reasoning": COLORS["t5_labels_reasoning"], "filtered": COLORS["t5_filtered"],
               "filtered_agentpex": COLORS["t5_filtered_agentpex"]}

plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999999",
    "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666", "axes.grid": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
    "figure.dpi": 150, "savefig.bbox": "tight",
})


def base_key(name: str) -> str:
    return name.split("@")[0]


# ---------------------------------------------------------------- teacher & verifier

def teacher_stats(task: str, log) -> dict:
    votes = read_jsonl(DATA_DIR / f"{task}_votes.jsonl")
    by_id: dict[int, list] = {}
    for v in votes:
        by_id.setdefault(v["id"], []).append(v["label"])
    agree = [Counter(ls).most_common(1)[0][1] / len(ls) for ls in by_id.values() if len(ls) >= 3]
    stream_ids = [r["id"] for r in read_jsonl(DATA_DIR / f"{task}_stream.jsonl")]
    # Vote agreement as a confidence signal: is the T=0 teacher label wrong more often when samples disagree?
    pos = {i: k for k, i in enumerate(stream_ids)}
    unanimous_err, split_err = [], []
    for i, ls in by_id.items():
        if len(ls) >= 3 and i in pos:
            wrong = log.teacher[pos[i]] != log.gt[pos[i]]
            (unanimous_err if len(set(ls)) == 1 else split_err).append(wrong)
    return {
        "accuracy_vs_gt": float((log.teacher == log.gt).mean()),
        "cost_per_call_usd": float(log.llm_cost.mean()),
        "labels_only_cost_ratio": float(log.label_only_ratio),
        "median_latency_s": float(np.median(log.llm_latency)),
        "mean_latency_s": float(log.llm_latency.mean()),
        "vote_subset": len(agree),
        "vote_mean_agreement": float(np.mean(agree)) if agree else None,
        "vote_unanimous_share": float(np.mean([a == 1 for a in agree])) if agree else None,
        "error_rate_when_votes_unanimous": float(np.mean(unanimous_err)) if unanimous_err else None,
        "error_rate_when_votes_split": float(np.mean(split_err)) if split_err else None,
        "confusion": {f"{log.labels[g]}->{log.labels[t]}": int(c) for (g, t), c in Counter(zip(log.gt, log.teacher)).items() if g != t},
    }


def filter_stats(task: str, log) -> dict:
    """Both trace filters against ground truth, on the calls each one checked."""
    from sklearn.metrics import roc_auc_score
    wrong = log.teacher != log.gt
    out = {}
    ver_ids = {r["id"] for r in read_jsonl(DATA_DIR / f"{task}_verifier.jsonl")}
    stream_ids = [r["id"] for r in read_jsonl(DATA_DIR / f"{task}_stream.jsonl")]
    for name, checked, passed, score, cost in [
        ("haiku_checker", np.array([i in ver_ids for i in stream_ids]), log.verifier_pass, None, log.verifier_cost),
        ("agentpex", ~np.isnan(log.agentpex_score), log.agentpex_pass, log.agentpex_score, log.agentpex_cost),
    ]:
        if not checked.any():
            continue
        w, rej = wrong[checked], ~passed[checked]
        d = {"n_checked": int(checked.sum()), "teacher_errors": int(w.sum()), "rejected": int(rej.sum()),
             "rejected_that_were_wrong": int((rej & w).sum()),
             "precision_of_rejections": float((rej & w).sum() / max(1, rej.sum())),
             "recall_of_teacher_errors": float((rej & w).sum() / max(1, w.sum())),
             "error_rate_before": float(w.mean()), "error_rate_after": float(w[~rej].mean()) if (~rej).any() else None,
             "share_discarded": float(rej.mean()), "cost_usd": float(cost[checked].sum())}
        if name == "agentpex":
            m = log.agentpex_meta or {}
            d["model"], d["gpu_name"] = m.get("model"), m.get("gpu_name")
            if not log.agentpex_cost_recorded:
                d["cost_usd"] = None
        if score is not None and 0 < w.sum() < len(w):
            d["auc_score_detects_error"] = float(roc_auc_score(w, -score[checked]))  # low score = likely wrong
        out[name] = d
    return out


# ---------------------------------------------------------------- part A: sample efficiency

def part_a(task: str, log, emb) -> dict:
    out = {}
    for setup in SETUPS:
        for n in COMPILE_POINTS:
            p = CACHE / f"A_{task}_{setup}_{n}.pkl"
            if not p.exists():
                continue
            a = pickle.load(open(p, "rb"))
            idx, probs = np.array(a["eval_idx"]), a["probs"]
            pred, conf = probs.argmax(1), probs.max(1)
            correct = pred == log.gt[idx]
            out[f"{setup}@{n}"] = {
                "setup": setup, "n": n, "n_train": a["stats"]["n_train"],
                "accuracy_vs_gt": float(correct.mean()),
                "agreement_with_teacher": float((pred == log.teacher[idx]).mean()),
                "ece": ece(conf, correct), "aurc": aurc(conf, correct),
                "temperature": a["stats"]["temperature"], "train_seconds": a["stats"]["train_seconds"],
                "train_cost_usd": a["stats"]["train_seconds"] * gpu_price_per_second(a["stats"].get("gpu_name")),
                "gpu_name": a["stats"].get("gpu_name"),
                "single_call_seconds": a["stats"].get("single_call_seconds"),
                # Gate on the eval window for every tau: how much would be answered, and how well
                "tau_sweep": {str(t): {"coverage": float((conf >= t).mean()),
                                       "accuracy_answered": float(correct[conf >= t].mean()) if (conf >= t).any() else None,
                                       "accuracy_with_fallback": float(np.where(conf >= t, correct, log.teacher[idx] == log.gt[idx]).mean())}
                              for t in TAU_GRID},
                "_conf": conf, "_correct": correct,
            }
    # Logistic regression on the same first-N examples and window, for comparison
    idx = np.arange(len(log.gt))[2000:3000]
    for n in COMPILE_POINTS:
        predict, _, _ = make_logreg_compiler(log, emb)(list(range(n)))
        probs = predict(idx)
        pred, conf = probs.argmax(1), probs.max(1)
        correct = pred == log.gt[idx]
        out[f"logreg@{n}"] = {"setup": "logreg", "n": n, "accuracy_vs_gt": float(correct.mean()),
                              "agreement_with_teacher": float((pred == log.teacher[idx]).mean()),
                              "ece": ece(conf, correct), "aurc": aurc(conf, correct), "_conf": conf, "_correct": correct}
    return out


# ---------------------------------------------------------------- part B: stream replays

def summarize_replay(r, log, always) -> dict:
    n = len(log.gt)
    scored = ~np.isnan(r.conf)
    answered = scored & ~r.used_llm
    first = int(np.argmax(scored)) if scored.any() else n
    train_cost = float(sum(c.get("train_seconds", 0) * gpu_price_per_second(c.get("gpu_name")) for c in r.compiles))
    s = {
        "name": r.name,
        "total_cost_usd": float(r.cum_cost[-1]),
        "always_llm_cost_usd": float(always.cum_cost[-1]),
        "savings_pct": float(100 * (1 - r.cum_cost[-1] / always.cum_cost[-1])),
        "accuracy_vs_gt": float((r.pred == log.gt).mean()),
        "agreement_with_teacher": float((r.pred == log.teacher).mean()),
        "escalation_rate_after_first_compile": float(r.used_llm[first:].mean()) if first < n else 1.0,
        "escalation_rate_last_1000": float(r.used_llm[-1000:].mean()),
        "accuracy_vs_gt_last_1000": float((r.pred[-1000:] == log.gt[-1000:]).mean()),
        "mean_latency_s": float(r.latency.mean()),
        "mean_latency_last_1000_s": float(r.latency[-1000:].mean()),
        "median_latency_last_1000_s": float(np.median(r.latency[-1000:])),
        "student_answered": int(answered.sum()),
        "student_accuracy_when_answering": float((r.pred[answered] == log.gt[answered]).mean()) if answered.any() else None,
        "train_cost_usd": train_cost,
        "n_compiles": len(r.compiles),
        "empirical_break_even_calls": empirical_break_even(r.cum_cost, always.cum_cost),
        "cost_known": not (base_key(r.name) == "t5_filtered_agentpex" and not log.agentpex_cost_recorded),
    }
    # Formula N*: C_collect = teacher cost before the first compile (+ verification), c_LLM mean teacher cost,
    # f = fallback rate after the first compile, c_student = mean student serving cost
    if r.compiles:
        c_collect = float((r.cost[:first] + r.extra_cost[:first]).sum())
        c_llm = float(labels_only_cost(log).mean() if base_key(r.name) in LABELS_ONLY_KEYS else log.llm_cost.mean())
        stud = r.cost[first:][~r.used_llm[first:]]
        c_student = float(stud.mean()) if len(stud) else 0.0
        s["formula_break_even_calls"] = formula_break_even(c_collect, train_cost, c_llm, s["escalation_rate_after_first_compile"], c_student)
        s["c_student_usd"] = c_student
    if not s["cost_known"]:
        # The AgentPex GPU time was not recorded for this task: every cost-derived number would be wrong
        for k in ("total_cost_usd", "savings_pct", "empirical_break_even_calls", "formula_break_even_calls"):
            s[k] = None
    return s


def stream_replays(task: str, log, emb, emb_seconds, student_seconds, student_gpu):
    always = replay_always_llm(log)
    replays = [always, replay_exact_cache(log)]
    sweeps = []
    for th in SEM_THRESHOLDS:
        r = replay_semantic_cache(log, emb, th, emb_seconds)
        (replays if th == DEFAULT_SEM else sweeps).append(r)
        if th == DEFAULT_SEM:
            sweeps.append(r)
    logreg_compile = make_logreg_compiler(log, emb)
    for tau in TAU_GRID:
        r = replay_compiled(log, f"logreg@{tau}", logreg_compile, tau, labels_only_cost(log), emb_seconds)
        sweeps.append(r)
        if tau == DEFAULT_TAU:
            replays.append(r)
    dp = CACHE / f"decider_{task}.pkl"
    if dp.exists():
        d = pickle.load(open(dp, "rb"))
        for tau in TAU_GRID:
            r = replay_zero_shot(log, f"decider@{tau}", d["probs"], tau, d["seconds_per_call"])
            sweeps.append(r)
            if tau == DEFAULT_TAU:
                replays.append(r)
    unguarded = []
    for setup in SETUPS:
        # Re-price from the routing decisions: labels-only teacher for setup 1, full teacher (+ filter) otherwise
        llm_cost = labels_only_cost(log) if setup == "labels" else log.llm_cost
        label_cost = {"filtered": log.verifier_cost, "filtered_agentpex": log.agentpex_cost}.get(setup)
        for tau in TAU_GRID:
            for guarded in (True, False):
                p = CACHE / (f"B_{task}_{setup}_tau{tau}_guard{GUARD}.pkl" if guarded else f"B_{task}_{setup}_tau{tau}.pkl")
                if not p.exists() or setup not in student_seconds:
                    continue
                r = recost_compiled(pickle.load(open(p, "rb")), log, llm_cost, student_seconds[setup], label_cost,
                                    student_gpu.get(setup))
                r.name = f"t5_{setup}@{tau}"
                if guarded:
                    sweeps.append(r)
                    if tau == DEFAULT_TAU:
                        replays.append(r)
                else:
                    unguarded.append(r)
    return replays, sweeps, always, unguarded


# ---------------------------------------------------------------- figures

def fig_cumulative_cost(task, replays, always, cost_known=True):
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    x = np.arange(1, len(always.cost) + 1)
    ends = []
    for r in replays:
        k = base_key(r.name)
        if k == "t5_filtered_agentpex" and not cost_known:
            continue
        lw, ls = (1.5, (0, (4, 3))) if k == "always_llm" else (2, "-")
        ax.plot(x, r.cum_cost, color=COLORS[k], lw=lw, ls=ls, label=NICE[k])
        ends.append((r.cum_cost[-1], NICE[k], COLORS[k]))
    # Direct labels at line ends, nudged apart to avoid collisions
    ends.sort()
    ymax = max(e[0] for e in ends)
    min_gap, last = ymax * 0.045, -1e9
    for y, name, c in ends:
        y_lab = max(y, last + min_gap)
        ax.annotate(f"{name}  ${y:.2f}", (x[-1], y), xytext=(x[-1] * 1.015, y_lab), fontsize=8, color="#191919",
                    va="center", annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color=c, lw=0.8) if abs(y_lab - y) > 1e-9 else None)
        last = y_lab
    for c in COMPILE_POINTS:
        ax.axvline(c, color="#cccccc", lw=0.8, ls=":", zorder=0)
    ax.set_xlabel("Calls in the stream")
    ax.set_ylabel("Cumulative cost (USD)")
    ax.set_title(f"{task.capitalize()}: cumulative cost over the stream (tau = {DEFAULT_TAU})", loc="left", fontsize=11)
    ax.set_xlim(0, len(x))
    ax.set_ylim(0, ymax * 1.05)
    ax.legend(loc="upper left", fontsize=8)
    fig.savefig(FIGURES_DIR / f"cumulative_cost_{task}.png")
    plt.close(fig)


def fig_cost_accuracy(task, summaries, sweep_summaries, teacher_acc):
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    groups: dict[str, list] = {}
    for s in sweep_summaries:
        if s["total_cost_usd"] is None:
            continue
        groups.setdefault(base_key(s["name"]), []).append(s)
    for k, ss in groups.items():
        ss = sorted(ss, key=lambda s: s["total_cost_usd"])
        ax.plot([s["total_cost_usd"] for s in ss], [s["accuracy_vs_gt"] for s in ss], color=COLORS[k], lw=1.5,
                marker="o", ms=5, mec="white", mew=1.5, label=f"{NICE[k]} (sweep)")
    for s in summaries:
        k = base_key(s["name"])
        if k in groups or s["total_cost_usd"] is None:
            continue
        ax.plot(s["total_cost_usd"], s["accuracy_vs_gt"], "o", ms=9, color=COLORS[k], mec="white", mew=2, label=NICE[k])
    ax.axhline(teacher_acc, color="#999999", lw=0.8, ls=":")
    ax.annotate("teacher accuracy", (ax.get_xlim()[0], teacher_acc), xytext=(4, 3), textcoords="offset points", fontsize=8, color="#666666")
    ax.set_xlabel("Total cost over the stream (USD)")
    ax.set_ylabel("Accuracy vs. ground truth")
    ax.set_title(f"{task.capitalize()}: cost vs. accuracy (tau / similarity sweeps)", loc="left", fontsize=11)
    ax.legend(fontsize=8, loc="lower right")
    fig.savefig(FIGURES_DIR / f"cost_accuracy_{task}.png")
    plt.close(fig)


def fig_sample_efficiency(task, a, teacher_acc):
    fig, ax = plt.subplots(figsize=(5.8, 4.0))
    for setup in (*SETUPS, "logreg"):
        pts = sorted((v["n"], v["accuracy_vs_gt"]) for v in a.values() if v["setup"] == setup)
        if not pts:
            continue
        c = SETUP_COLOR.get(setup, COLORS["logreg"])
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=c, lw=2, marker="o", ms=6, mec="white", mew=1.5,
                label=NICE["logreg"] if setup == "logreg" else NICE[setup])
    ax.axhline(teacher_acc, color="#999999", lw=0.8, ls=":")
    ax.annotate("teacher", (10, teacher_acc), xytext=(2, 3), textcoords="offset points", fontsize=8, color="#666666")
    ax.set_xscale("log")
    ax.set_xticks(COMPILE_POINTS, [str(c) for c in COMPILE_POINTS])
    ax.set_xlabel("Training examples (teacher traces)")
    ax.set_ylabel("Accuracy vs. ground truth (calls 2000-2999)")
    ax.set_title(f"{task.capitalize()}: sample efficiency", loc="left", fontsize=11)
    ax.legend(fontsize=8, loc="lower right")
    fig.savefig(FIGURES_DIR / f"sample_efficiency_{task}.png")
    plt.close(fig)


def fig_risk_coverage(task, a):
    fig, ax = plt.subplots(figsize=(5.8, 4.0))
    n = COMPILE_POINTS[-1]
    for setup in (*SETUPS, "logreg"):
        v = a.get(f"{setup}@{n}")
        if not v:
            continue
        cov, risk = risk_coverage(v["_conf"], v["_correct"])
        c = SETUP_COLOR.get(setup, COLORS["logreg"])
        ax.plot(cov, risk, color=c, lw=2, label=f"{NICE[setup]} (AURC {v['aurc']:.3f})")
    ax.set_xlabel("Coverage (share of calls answered without the LLM)")
    ax.set_ylabel("Error rate on answered calls")
    ax.set_title(f"{task.capitalize()}: risk-coverage at N = {n}", loc="left", fontsize=11)
    ax.set_xlim(0, 1)
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8, loc="upper left")
    fig.savefig(FIGURES_DIR / f"risk_coverage_{task}.png")
    plt.close(fig)


# ---------------------------------------------------------------- paired tests and the noise experiment

def _correct(path, log):
    a = pickle.load(open(path, "rb"))
    return a["probs"].argmax(1) == log.gt[np.array(a["eval_idx"])]


def paired_tests(task, log) -> list[dict]:
    """Exact McNemar tests on the Part A window (same 1,000 calls, one seed): is a setup's gain more than noise?"""
    pairs = [("labels_reasoning", "labels"), ("filtered", "labels_reasoning"), ("filtered_agentpex", "labels_reasoning")]
    out = []
    for n in COMPILE_POINTS:
        for a, b in pairs:
            pa, pb = CACHE / f"A_{task}_{a}_{n}.pkl", CACHE / f"A_{task}_{b}_{n}.pkl"
            if pa.exists() and pb.exists():
                out.append(dict(mcnemar_exact(_correct(pa, log), _correct(pb, log)), a=a, b=b, n=n))
    return out


def noise_experiment(task, log) -> dict | None:
    """results/noise_{task}.json (eval/noise_experiment.py) plus paired tests from the cached predictions."""
    p = RESULTS_DIR / f"noise_{task}.json"
    if not p.exists():
        return None
    res = json.loads(p.read_text())
    inj = res["injection"]
    n, tag = inj["n"], f"r{inj['rate']}_s{inj['seed']}"
    paths = {"clean": CACHE / f"A_{task}_labels_reasoning_{n}.pkl", "clean_labels": CACHE / f"A_{task}_labels_{n}.pkl",
             **{k: CACHE / f"N_{task}_{k}_{n}_{tag}.pkl" for k in ("noisy", "noisy_oracle", "noisy_agentpex", "noisy_labels")}}
    corr = {k: _correct(v, log) for k, v in paths.items() if v.exists()}
    tests = []
    for a, b in [("noisy", "clean"), ("noisy_oracle", "noisy"), ("noisy_agentpex", "noisy"), ("noisy_agentpex", "noisy_oracle"),
                 ("noisy_labels", "clean_labels"), ("noisy_labels", "noisy")]:
        if a in corr and b in corr:
            tests.append(dict(mcnemar_exact(corr[a], corr[b]), a=a, b=b))
    meta_p = DATA_DIR / f"{task}_noisy_agentpex_meta.json"
    res["agentpex_meta"] = json.loads(meta_p.read_text()) if meta_p.exists() else None
    res["paired_tests"] = tests
    return res


def fig_noise(noise: dict):
    tasks = [t for t in TASKS if noise.get(t)]
    if not tasks:
        return
    color = {"clean_labels": COLORS["t5_labels"], "noisy_labels": COLORS["t5_labels"],
             "clean": COLORS["t5_labels_reasoning"], "noisy": COLORS["t5_labels_reasoning"],
             "noisy_agentpex": COLORS["t5_filtered_agentpex"], "noisy_oracle": COLORS["t5_filtered"]}
    fig, axes = plt.subplots(1, len(tasks), figsize=(4.2 * len(tasks) + 2.2, 3.4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, task in zip(axes, tasks):
        rows = noise[task]["setups"]
        keys = [k for k in NOISE_ORDER if k in rows]
        y = np.arange(len(keys))[::-1]
        for yi, k in zip(y, keys):
            acc = rows[k]["accuracy"]
            hollow = k.startswith("clean")
            ax.plot(acc, yi, "o", ms=8, color=color[k], mfc="white" if hollow else color[k], mew=2)
            ax.annotate(f"{100 * acc:.1f}%  (n={rows[k]['n_train_pool']})", (acc, yi), xytext=(7, 0), textcoords="offset points",
                        va="center", fontsize=8, color="#191919")
        ax.set_yticks(y, [NOISE_NICE[k] for k in keys])
        lo = min(r["accuracy"] for r in rows.values())
        ax.set_xlim(lo - 0.02, 1.0)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.set_title(f"{task.capitalize()}", loc="left", fontsize=11)
        ax.set_xlabel("Accuracy vs. ground truth (last 1,000 calls)")
    fig.suptitle("Noise experiment: 30% of the first 1,000 traces corrupted (hollow = clean traces)", x=0.01, ha="left", fontsize=11, y=1.03)
    fig.savefig(FIGURES_DIR / "noise_experiment.png")
    plt.close(fig)


# ---------------------------------------------------------------- tables

def md_table(rows, cols) -> str:
    head = "| " + " | ".join(c[0] for c in cols) + " |\n|" + "|".join(" --- " for _ in cols) + "|\n"
    return head + "".join("| " + " | ".join(c[1](r) for c in cols) + " |\n" for r in rows)


def pct(x):
    return "-" if x is None else f"{100 * x:.1f}%"


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    summary, md, noise = {"total_bedrock_spend_usd": total_spend()}, [], {}
    for task in TASKS:
        log = load_task(task)
        emb, emb_s = stream_embeddings(task)
        t = teacher_stats(task, log)
        a = part_a(task, log, emb)
        # Per-setup student latency (batch size 1), measured in Part A at N=100
        student_s = {setup: a[f"{setup}@100"]["single_call_seconds"] for setup in SETUPS if f"{setup}@100" in a}
        student_gpu = {setup: a[f"{setup}@100"].get("gpu_name") for setup in SETUPS if f"{setup}@100" in a}
        replays, sweeps, always, unguarded = stream_replays(task, log, emb, emb_s, student_s, student_gpu)
        unguarded_sums = [dict(summarize_replay(r, log, always), tau=float(r.name.split('@')[1])) for r in unguarded]
        filt = filter_stats(task, log)
        sums = [summarize_replay(r, log, always) for r in replays]
        sweep_sums = [summarize_replay(r, log, always) for r in sweeps]
        # ECE of each compiled function over every call it scored
        for r, s in zip(replays, sums):
            # ECE on the calls the compiled function answered (the semantic cache's similarity is not a probability)
            m = ~np.isnan(r.conf) & ~r.used_llm
            if m.any() and base_key(r.name) != "semantic_cache":
                s["ece_on_answered"] = ece(r.conf[m], r.pred[m] == log.gt[m])
        fig_cumulative_cost(task, replays, always, log.agentpex_cost_recorded)
        fig_cost_accuracy(task, sums, sweep_sums, t["accuracy_vs_gt"])
        if a:
            fig_sample_efficiency(task, a, t["accuracy_vs_gt"])
            fig_risk_coverage(task, a)
        summary[task] = {"teacher": t, "embedding_seconds_per_call": emb_s,
                         "student_seconds_per_call": student_s,
                         "sample_efficiency": {k: {kk: vv for kk, vv in x.items() if not kk.startswith("_")} for k, x in a.items()},
                         "stream": sums, "sweeps": sweep_sums, "stream_unguarded": unguarded_sums, "filters": filt,
                         "compiles": {r.name: r.compiles for r in replays if r.compiles}}
        tests = paired_tests(task, log)
        noise[task] = noise_experiment(task, log)
        summary[task]["paired_tests_part_a"] = tests
        summary[task]["noise_experiment"] = noise[task]

        md.append(f"## {task}\n")
        md.append(f"Teacher: {pct(t['accuracy_vs_gt'])} vs ground truth, ${t['cost_per_call_usd']:.5f}/call "
                  f"(labels-only call: {t['labels_only_cost_ratio']:.2f}x), median latency {t['median_latency_s']:.2f}s.\n")
        if filt:
            md.append("\n### Trace filters vs. ground truth\n\n")
            md.append(md_table([dict(v, name=k) for k, v in filt.items()], [
                ("Filter", lambda x: "Haiku checker (AI Function)" if x["name"] == "haiku_checker" else
                 f"AgentPex ({(x.get('model') or 'local model').split('/')[-1]}, {(x.get('gpu_name') or '').replace('NVIDIA ', '')})"),
                ("Traces checked", lambda x: str(x["n_checked"])), ("Teacher errors", lambda x: str(x["teacher_errors"])),
                ("Rejected", lambda x: f"{x['rejected']} ({pct(x['share_discarded'])})"),
                ("Precision", lambda x: pct(x["precision_of_rejections"])), ("Recall", lambda x: pct(x["recall_of_teacher_errors"])),
                ("Error rate before -> after", lambda x: f"{pct(x['error_rate_before'])} -> {pct(x['error_rate_after'])}"),
                ("AUC (score)", lambda x: f"{x['auc_score_detects_error']:.3f}" if "auc_score_detects_error" in x else "-"),
                ("Cost", lambda x: "not recorded" if x["cost_usd"] is None else f"${x['cost_usd']:.2f}"),
            ]))
        md.append("\n### Stream replay (tau = %.2f, semantic threshold = %.2f, calibration guard = %d)\n\n" % (DEFAULT_TAU, DEFAULT_SEM, GUARD))
        md.append(md_table(sums, [
            ("Strategy", lambda s: NICE[base_key(s["name"])]),
            ("Total cost", lambda s: "not recorded" if s["total_cost_usd"] is None else f"${s['total_cost_usd']:.2f}"),
            ("Savings", lambda s: "-" if s["savings_pct"] is None else f"{s['savings_pct']:.0f}%"),
            ("Acc. vs GT", lambda s: pct(s["accuracy_vs_gt"])),
            ("Agree w/ teacher", lambda s: pct(s["agreement_with_teacher"])),
            ("Escalation (last 1k)", lambda s: pct(s["escalation_rate_last_1000"])),
            ("Latency mean / median (last 1k)", lambda s: f"{s['mean_latency_last_1000_s']:.2f}s / {s['median_latency_last_1000_s']:.2f}s"),
            ("ECE", lambda s: "-" if s.get("ece_on_answered") is None else f"{s['ece_on_answered']:.3f}"),
            ("N* empirical", lambda s: "-" if s["name"] == "always_llm" or not s["cost_known"] else ("never" if s["empirical_break_even_calls"] is None else str(s["empirical_break_even_calls"]))),
            ("N* formula", lambda s: "-" if s.get("formula_break_even_calls") is None else f"{s['formula_break_even_calls']:.0f}"),
        ]))
        if unguarded_sums:
            md.append("\n### Without the calibration guard (cold-start overconfidence trap)\n\n")
            md.append(md_table(sorted(unguarded_sums, key=lambda x: (x["name"], x["tau"])), [
                ("Strategy", lambda x: NICE[base_key(x["name"])]), ("tau", lambda x: f"{x['tau']:.2f}"),
                ("Total cost", lambda x: f"${x['total_cost_usd']:.2f}"), ("Acc. vs GT", lambda x: pct(x["accuracy_vs_gt"])),
                ("Escalation (last 1k)", lambda x: pct(x["escalation_rate_last_1000"])),
            ]))
        if a:
            md.append("\n### Sample efficiency (first N traces, evaluated on calls 2000-2999)\n\n")
            md.append(md_table(sorted(a.values(), key=lambda x: (x["setup"], x["n"])), [
                ("Setup", lambda x: NICE[x["setup"]]), ("N", lambda x: str(x["n"])),
                ("Acc. vs GT", lambda x: pct(x["accuracy_vs_gt"])), ("Agree w/ teacher", lambda x: pct(x["agreement_with_teacher"])),
                ("ECE", lambda x: f"{x['ece']:.3f}"), ("AURC", lambda x: f"{x['aurc']:.3f}"),
                ("Train", lambda x: "-" if "train_seconds" not in x else f"{x['train_seconds']:.0f}s (${x['train_cost_usd']:.3f})"),
            ]))
        if tests:
            md.append("\n### Paired tests on the Part A window (exact McNemar, one seed)\n\n")
            md.append(md_table(tests, [
                ("N", lambda x: str(x["n"])), ("A", lambda x: NICE[x["a"]]), ("B", lambda x: NICE[x["b"]]),
                ("A - B (points)", lambda x: f"{x['diff_points']:+.1f}"),
                ("Only A right / only B right", lambda x: f"{x['only_a_right']} / {x['only_b_right']}"),
                ("p", lambda x: f"{x['p_value']:.3f}"),
            ]))
        nz = noise[task]
        if nz:
            inj, m = nz["injection"], nz.get("agentpex_meta") or {}
            md.append(f"\n### Noise experiment ({inj['rate']:.0%} of the first {inj['n']} traces corrupted, seed {inj['seed']}; "
                      f"student trained on the first {inj['n']} calls, scored on the last 1,000)\n\n")
            md.append(md_table([dict(nz["setups"][k], key=k) for k in NOISE_ORDER if k in nz["setups"]], [
                ("Training set", lambda x: NOISE_NICE[x["key"]]), ("Traces used", lambda x: str(x["n_train_pool"])),
                ("Acc. vs GT", lambda x: pct(x["accuracy"])),
            ]))
            f = nz.get("agentpex_filter")
            if f:
                md.append(f"\nAgentPex on the noisy traces ({(m.get('model') or '?').split('/')[-1]} on {(m.get('gpu_name') or '?').replace('NVIDIA ', '')}, "
                          f"{m.get('gpu_hours', float('nan')):.2f} GPU-hours): drops {pct(f['recall_flip_label'])} of flip_label, "
                          f"{pct(f['recall_swap_trace'])} of swap_trace, {pct(f['recall_spec_violation'])} of spec_violation "
                          f"({pct(f['recall_all'])} of all injected), and {pct(f['false_drop_clean'])} of the clean traces.\n")
            md.append("\n" + md_table(nz["paired_tests"], [
                ("A", lambda x: NOISE_NICE[x["a"]]), ("B", lambda x: NOISE_NICE[x["b"]]),
                ("A - B (points)", lambda x: f"{x['diff_points']:+.1f}"),
                ("Only A right / only B right", lambda x: f"{x['only_a_right']} / {x['only_b_right']}"),
                ("p", lambda x: f"{x['p_value']:.3f}"),
            ]))
        md.append("\n")

    fig_noise(noise)
    (RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    (RESULTS_DIR / "tables.md").write_text("# Results tables (generated by eval/report.py)\n\n" + "".join(md))
    print("".join(md))


if __name__ == "__main__":
    main()
