"""Run Microsoft AgentPex on our teacher traces, in parallel shards (runs on the GPU server).

AgentPex's own importer extracts specifications from the system prompt once, then
augments every trace (plan, init/fini state) one at a time. To finish thousands of
traces we keep its classes unchanged but split the work:

  analysis      run spec extraction once; save shared_state.json in the artifact dir
  augment K k   augment every K-th trace (offset k) against that same shared state
  (then)        AgentPex's own CLI evaluates the artifact dir with parallel workers
  collect       map AgentPex scores back to our call ids -> {task}_agentpex.jsonl

LLM: an OpenAI-compatible vLLM server on localhost (AgentPex's "ollama:" provider type),
configured through DEFAULT_LLM / OLLAMA_URL in the environment. No external API is called.

Normally run through filter/agentpex_full.sh, which starts vLLM, runs these steps for each task
and writes data/{task}_agentpex.jsonl. Direct use (AgentPex venv, AGENTPEX_SRC=<agentpex>/src):
  python filter/agentpex_run.py analysis --input data/agentpex/spam_traces.json --work agentpex_run/spam
  python filter/agentpex_run.py augment  --input ... --work ... --shards 24 --shard 3
  python filter/agentpex_run.py collect  --input ... --work ... --eval-dir <eval dir> [<older eval dir> ...] --out data/spam_agentpex.jsonl
"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.environ["AGENTPEX_SRC"])
from test_generation.base_technique import SharedState  # noqa: E402
from traces.standard_importer import StandardImporter  # noqa: E402


def make_importer(input_file: str, artifact_dir: Path | None) -> StandardImporter:
    imp = StandardImporter(input_file)
    imp.input_data = imp._load_input_data()
    imp.technique_manager = imp._initialize_technique_manager()
    if artifact_dir is not None:
        imp.artifact_dir = artifact_dir
    return imp


def artifact_dir_of(work: Path) -> Path:
    return Path((work / "artifact_dir.txt").read_text().strip())


def cmd_analysis(args):
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    os.chdir(work)  # AgentPex writes ./artifacts/<name>-<hash>-<ts>
    imp = make_importer(args.input, None)
    sp, tools = imp._extract_system_prompt_and_tools()
    imp.artifact_dir = imp._create_artifact_directory({"system_prompt": sp, "tools": tools})
    shared = imp.generate_analysis()
    imp.create_shared_state_file(shared)
    (work / "artifact_dir.txt").write_text(str(imp.artifact_dir.resolve()))
    print("analysis done:", imp.artifact_dir.resolve())


def load_shared_state(artifact_dir: Path) -> SharedState:
    data = json.loads((artifact_dir / "shared_state.json").read_text())
    shared = SharedState()
    for k, v in data.items():
        shared.set(k, v)
    return shared


def cmd_augment(args):
    work = Path(args.work)
    adir = artifact_dir_of(work)
    os.chdir(work)
    imp = make_importer(args.input, adir)
    shared = load_shared_state(adir)
    traces = imp._get_traces()
    for i in range(args.shard, len(traces), args.shards):
        if list(adir.glob(f"test_run_ours_{i}.json")):
            continue  # resumable
        run = imp._process_trace(traces[i], i, shared)
        run["trace_id"] = f"ours_{i}"  # stable id: index into the input list
        (adir / f"test_run_ours_{i}.json").write_text(json.dumps(run, ensure_ascii=False))
        print(f"shard {args.shard}: trace {i} done", flush=True)


def cmd_collect(args):
    """Read AgentPex eval outputs and write one row per trace with every score it produced.

    Several eval dirs may be given (newest first): a trace's first readable result wins, so the
    results of an interrupted or partly corrupted run can be completed from earlier runs.
    """
    traces = json.loads(Path(args.input).read_text())["traces"]
    rows, unreadable = {}, 0
    for eval_dir in args.eval_dir:
        for f in sorted(glob.glob(str(Path(eval_dir) / "test_eval_*.json"))):
            try:
                ev = json.loads(Path(f).read_text())
            except (json.JSONDecodeError, UnicodeDecodeError):
                unreadable += 1
                print(f"skipping unreadable eval file: {f}", flush=True)
                continue
            tid = str(ev.get("trace_id", ""))
            if not tid.startswith("ours_"):
                continue
            idx = int(tid.split("_")[1])
            if idx in rows:
                continue  # already have it from a newer dir
            scores = {k[: -len("_score")]: v for k, v in ev.items() if k.endswith("_score") and isinstance(v, (int, float))}
            reasons = {k[: -len("_reasoning")]: str(v)[:400] for k, v in ev.items() if k.endswith("_reasoning")}
            rows[idx] = {"id": int(traces[idx]["trace_id"]), "agentpex_scores": scores, "agentpex_reasoning": reasons}
    with open(args.out, "w") as f:
        for idx in sorted(rows):
            f.write(json.dumps(rows[idx]) + "\n")
    # Unscored traces count as passing downstream (eval/simulate.py), so make the gap loud
    print(f"collected {len(rows)} / {len(traces)} evaluated traces -> {args.out} "
          f"({len(traces) - len(rows)} missing, {unreadable} unreadable files)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["analysis", "augment", "collect"])
    ap.add_argument("--input", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--out")
    ap.add_argument("--eval-dir", nargs="+", help="AgentPex eval output dir(s), newest first (collect)")
    a = ap.parse_args()
    a.input = str(Path(a.input).resolve())
    {"analysis": cmd_analysis, "augment": cmd_augment, "collect": cmd_collect}[a.cmd](a)
