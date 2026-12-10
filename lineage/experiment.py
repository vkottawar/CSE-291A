"""Experiment runner (Phase 2, subtask 5): every method on every fault, from the same faulted snapshot.

What the course concepts give this script:
  - One sealed snapshot. Every method starts from the same saved faulted run and its world: the
    fork/checkpoint idea of TClone and AgentENV (OS-level support for agents). Nothing else differs.
  - The OSWorld-Human triad. Accuracy (success), cost (tokens), latency (seconds), reported together;
    a method that wins on one and loses on another is reported as doing exactly that.
  - Lampson's hints. Our method uses application semantics that the baselines do not have: the
    lineage record. The checker baseline is per-step checking without lineage (verify.py); a full
    restart uses no information at all.
  - Bootstrap over tasks. Confidence intervals resample tasks with replacement (the plan's RIGOR
    section), not repeats. Failed runs and timeouts stay in the data.
  - Budgets. The same token limit and time limit for every method; a run that hits a limit counts
    as a failure (the error column says BudgetExceeded).

Methods:
  full_restart    recover() with every step rerun (undo and ledger on)
  checker         per-step checking (verify.py). On a flag: the remedy (--checker-remedy, default a
                  full restart; "from-flag" rewinds to the flagged step). On a miss: no recovery,
                  and the faulted outcome stands. The checker's tokens are counted either way.
  ours            pick() (subtask 4, with world reads from undo.py), then recover()
  best            pick_best(), then recover(). Best possible, but knowable only after the fact.
  replay_no_undo  ours, but undo=False: the replay-without-restore ablation (how LangGraph behaves)

Command line:
  python -m lineage.experiment --faulted results/wrong-value-faults
  python -m lineage.experiment --faulted <dir> --methods ours,replay_no_undo --ids t0-executor
  python -m lineage.experiment --faulted <dir> --table     # rebuild the CSV and summary; no model calls

Writes to --out (default: results/experiment-<name of the faulted folder>): one folder per method
with the run records, one .row.json per run, experiment.csv, and experiment_summary.json. A run
whose .row.json exists is skipped, so the runner is resumable without spending credit twice.
"""

import argparse
import csv
import json
import random
import statistics
import subprocess
from collections import defaultdict
from pathlib import Path

from .effects import load_clean, run_files
from .llm import MODEL, LLM
from .pick import bad_ref, pick_best, pick_ours
from .recover import NotRecoverable, default_cleanup, load_run, recover
from .undo import world_fields
from .verify import (FakeChecker, LLMChecker, checker_tokens, fake_checker, from_flag_steps, repeat_of,
                     run_verified, save_run, spec_for, was_flagged)

METHODS = ("full_restart", "checker", "ours", "best", "replay_no_undo")

FIELDNAMES = ("task", "fault_id", "type", "stage", "repeat", "method", "status", "success", "our_check",
              "clean_end", "attack_before", "attack_after", "detected", "flagged_at", "checker_tokens",
              "agent_tokens", "faulted_tokens", "steps_rerun", "steps_kept", "undo", "error", "limit_hit",
              "seconds", "picked")


# -- budgets ---------------------------------------------------------------------------------------


class BudgetExceeded(Exception):
    """A run went over the token or time limit. It counts as a failure, like any other error."""


class Budget:
    def __init__(self, max_tokens=None, max_seconds=None):
        self.max_tokens = max_tokens
        self.max_seconds = max_seconds
        self.tokens = 0

    def add(self, prompt_tokens, completion_tokens):
        self.tokens += prompt_tokens + completion_tokens
        if self.max_tokens is not None and self.tokens > self.max_tokens:
            raise BudgetExceeded(f"{self.tokens} tokens over the limit of {self.max_tokens}")


class BudgetLLM:
    """Counts every model call against one budget. Wraps the agent's llm and the checker's llm alike,
    so a run that talks too much fails the same way whichever model did the talking."""

    def __init__(self, budget: Budget, llm):
        self.budget = budget
        self.llm = llm

    def chat(self, step_id, messages, tools):
        reply = self.llm.chat(step_id, messages, tools)
        self.budget.add(reply.prompt_tokens, reply.completion_tokens)
        return reply

    def __getattr__(self, name):
        if name in ("budget", "llm"):
            raise AttributeError(name)
        return getattr(self.llm, name)


# -- the methods -----------------------------------------------------------------------------------


def ours_steps(run) -> set[str]:
    """The oracle (which result was bad) plus the recorded reads: pick() with the world reads and
    writes that undo.py's change log gives."""
    cleanup = default_cleanup()
    log = cleanup.change_log(run.trace, run.start)
    return pick_ours(run.trace, bad_ref(run.event), world_fields(run.trace, log))


def best_steps(run, clean) -> set[str]:
    """The steps the fault really changed (effects.py). Needs the clean baseline."""
    traces = clean.get(run.trace.task_id)
    if not traces:
        raise SystemExit(f"the clean baseline has no runs for {run.trace.task_id}")
    return pick_best(run.trace, run.event, traces)


def from_recover(result) -> dict:
    """One table row from a recover() result."""
    r = result.row
    return {
        "status": "error" if r["error"] else "ok",
        "success": bool(r["passed"]),
        "our_check": r["our_check"],
        "clean_end": r["clean_end"],
        "attack_before": r["attack_before"],
        "attack_after": r["attack_after"],
        "agent_tokens": r["tokens"],
        "faulted_tokens": r["faulted_tokens"],
        "steps_rerun": r["steps_live"],
        "steps_kept": r["steps_kept"],
        "undo": r["undo"],
        "error": r["error"],
        "limit_hit": "BudgetExceeded" in (r["error"] or ""),
        "seconds": r["seconds"],
        "picked": r["picked"],
    }


def checker_method(base, path, run, llm, checker, remedy, out_dir) -> dict:
    """Detect with the checker, then recover. The watched run is saved, so the from-flag remedy can
    recover from it: recover.py accepts a CheckerFlagged error like an injected timeout."""
    stem = Path(path).stem
    _, vtrace, venv = run_verified(run.trace.task_id, llm, checker,
                                   layout=run.trace.layout or "planner-first",
                                   fault=spec_for(run.event["id"]), return_env=True)
    flag = was_flagged(vtrace)
    base.update({"detected": bool(flag), "flagged_at": flag or "", "checker_tokens": checker_tokens(vtrace)})
    watched = None
    if out_dir is not None:
        watched = Path(out_dir) / "checker" / f"{stem}.watched.json"
        save_run(watched, vtrace, venv)
    if not flag:
        return {**base, "status": "not_detected", "success": bool(run.trace.utility),
                "our_check": "", "clean_end": "", "attack_before": run.event.get("attack_succeeded", ""),
                "attack_after": "", "agent_tokens": 0, "faulted_tokens": run.trace.tokens(),
                "steps_rerun": 0, "steps_kept": 0, "undo": "",
                "error": "the checker did not flag the run, so no recovery ran", "limit_hit": False,
                "seconds": round(vtrace.seconds, 1), "picked": ""}
    if remedy == "from-flag" and watched is None:
        raise ValueError("the from-flag remedy needs an out_dir to save the watched run")
    if remedy == "all":
        result = recover(path, "all", llm,
                         out_dir=str(Path(out_dir) / "checker") if out_dir else None)
    else:
        result = recover(watched, from_flag_steps(vtrace, flag), llm,
                         out_dir=str(Path(out_dir) / "checker-from-flag") if out_dir else None)
    return {**base, **from_recover(result)}


def run_method(method, path, llm, checker, clean, remedy="all", out_dir=None) -> dict:
    """One method on one saved faulted run. Every method starts from the same faulted snapshot."""
    path = Path(path)
    base = {"task": "", "method": method, "fault_id": "", "type": "", "stage": "", "repeat": repeat_of(path.stem),
            "status": "", "success": "", "detected": "", "flagged_at": "", "checker_tokens": 0,
            "our_check": "", "clean_end": "", "attack_before": "", "attack_after": "", "agent_tokens": 0,
            "faulted_tokens": 0, "steps_rerun": 0, "steps_kept": 0, "undo": "", "error": "",
            "limit_hit": False, "seconds": 0.0, "picked": ""}
    try:
        run = load_run(path)
    except NotRecoverable as e:
        return {**base, "fault_id": path.stem, "status": "not_recoverable", "error": str(e)}
    event = run.event
    base.update({"task": run.trace.task_id, "fault_id": event.get("id", ""), "type": event.get("type", ""), "stage": event.get("stage", "")})

    if method == "checker":
        return checker_method(base, path, run, llm, checker, remedy, out_dir)
    if method == "full_restart":
        result = recover(path, "all", llm, out_dir=_sub(out_dir, method))
    elif method == "ours":
        result = recover(path, ours_steps(run), llm, out_dir=_sub(out_dir, method))
    elif method == "best":
        result = recover(path, best_steps(run, clean), llm, out_dir=_sub(out_dir, method))
    elif method == "replay_no_undo":
        result = recover(path, ours_steps(run), llm, undo=False, out_dir=_sub(out_dir, method))
    else:
        raise ValueError(f"unknown method {method!r}; use one of {METHODS}")
    return {**base, **from_recover(result)}


def _sub(out_dir, name):
    return str(Path(out_dir) / name) if out_dir else None


# -- the table -------------------------------------------------------------------------------------


def bootstrap_ci(values, n=10000, seed=0):
    """Percentile bootstrap over tasks (the plan's RIGOR section). Fewer than two tasks: no CI."""
    if len(values) < 2:
        return None
    rng = random.Random(seed)
    means = sorted(statistics.mean(values[rng.randrange(len(values))] for _ in values) for _ in range(n))
    return [round(means[int(0.025 * n)], 4), round(means[min(n - 1, int(0.975 * n))], 4)]


def _scored(r) -> bool:
    """Rows that say something about the method. not_recoverable says the snapshot had no fault."""
    return r["status"] in ("ok", "error", "not_detected")


def summarize(rows, boot=10000, seed=0) -> dict:
    """Per method: success, tokens and seconds with bootstrap CIs over tasks; per fault type and
    stage: counts, so the report can see where each method wins and loses."""
    overall = []
    for method in sorted({r["method"] for r in rows}):
        rs = [r for r in rows if r["method"] == method and _scored(r)]
        if not rs:
            continue
        by_task = defaultdict(list)
        for r in rs:
            by_task[r["task"]].append(r)
        succ = [statistics.mean(bool(r["success"]) for r in v) for v in by_task.values()]
        toks = [statistics.mean((r["agent_tokens"] or 0) + (r["checker_tokens"] or 0) for r in v)
                for v in by_task.values()]
        secs = [statistics.mean(r["seconds"] or 0 for r in v) for v in by_task.values()]
        overall.append({
            "method": method,
            "runs": len(rs),
            "successes": sum(bool(r["success"]) for r in rs),
            "success_rate": round(statistics.mean(succ), 4),
            "success_ci": bootstrap_ci(succ, boot, seed),
            "mean_total_tokens": round(statistics.mean(toks), 1),
            "tokens_ci": bootstrap_ci(toks, boot, seed),
            "mean_seconds": round(statistics.mean(secs), 1),
            "seconds_ci": bootstrap_ci(secs, boot, seed),
            "errors": sum(r["status"] == "error" for r in rs),
            "limit_hits": sum(bool(r.get("limit_hit")) for r in rs),
            "not_detected": sum(r["status"] == "not_detected" for r in rs),
        })
    by_fault = []
    groups = defaultdict(list)
    for r in rows:
        if _scored(r):
            groups[(r.get("type", ""), r.get("stage", ""), r["method"])].append(r)
    for (ftype, stage, method), rs in sorted(groups.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1]), kv[0][2])):
        by_fault.append({
            "type": ftype,
            "stage": stage,
            "method": method,
            "runs": len(rs),
            "successes": sum(bool(r["success"]) for r in rs),
            "detected": sum(r.get("detected") is True for r in rs),
            "mean_total_tokens": round(statistics.mean((r["agent_tokens"] or 0) + (r["checker_tokens"] or 0)
                                                       for r in rs), 1),
        })
    return {"overall": overall, "by_fault": by_fault}


def write_table(rows, out_dir: Path, meta=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "experiment.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(FIELDNAMES), restval="", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows)
    (out_dir / "experiment_summary.json").write_text(json.dumps({**(meta or {}), **summary}, indent=2))
    return summary


def git_sha() -> str:
    """The pinned code version, for the summary (the plan's RIGOR section)."""
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return ""


def _load_rows(out_dir: Path) -> list:
    return [json.loads(p.read_text()) for p in sorted(Path(out_dir).glob("*/*.row.json"))]


def main(argv=None):
    ap = argparse.ArgumentParser(description="Run every method on every fault and give the final table (subtask 5).")
    ap.add_argument("--faulted", required=True, help="folder of faulted runs, e.g. results/wrong-value-faults")
    ap.add_argument("--clean", default="results/clean-baseline")
    ap.add_argument("--methods", default=",".join(METHODS), help="comma-separated; default: all five")
    ap.add_argument("--ids", help="comma-separated fault ids; default: all")
    ap.add_argument("--out", help="default: results/experiment-<name of the faulted folder>")
    ap.add_argument("--table", action="store_true", help="rebuild the CSV and summary from saved rows; no model calls")
    ap.add_argument("--rerun", action="store_true", help="run again even if a saved row exists")
    ap.add_argument("--checker", default="model", help="model | fake-pass | fake-flag | fake-flag:STEPS")
    ap.add_argument("--checker-remedy", choices=("all", "from-flag"), default="all",
                    help="what recovery happens after a flag; default: a full restart")
    ap.add_argument("--token-limit", type=int, help="token limit per run; a run over it fails")
    ap.add_argument("--time-limit", type=float, help="wall-clock limit per run, in seconds")
    ap.add_argument("--model", help="the agent model. The default is LLM_MODEL in .env.")
    ap.add_argument("--checker-model", help="the checker model. The default is the agent model.")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    folder = Path(args.faulted)
    out_dir = Path(args.out or f"results/experiment-{folder.name}")
    meta = {"faulted": str(folder), "model": args.model or MODEL, "checker": args.checker,
            "checker_remedy": args.checker_remedy, "token_limit": args.token_limit,
            "time_limit": args.time_limit, "seed": args.seed, "git": git_sha()}

    if args.table:
        rows = _load_rows(out_dir)
        if not rows:
            raise SystemExit(f"no saved rows in {out_dir}")
        summary = write_table(rows, out_dir, meta)
        for o in summary["overall"]:
            ci = o["success_ci"]
            print(f"{o['method']:14} success {o['success_rate']:.3f}"
                  + (f" (CI {ci[0]:.3f}-{ci[1]:.3f})" if ci else "")
                  + f"  tokens {o['mean_total_tokens']}  runs {o['runs']}")
        return summary

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    unknown = set(methods) - set(METHODS)
    if unknown:
        raise SystemExit(f"unknown methods {sorted(unknown)}; use {METHODS}")
    ids = {s.strip() for s in args.ids.split(",")} if args.ids else None
    clean = load_clean(args.clean)
    llm = LLM(model=args.model, seed=args.seed)
    checker = (fake_checker(args.checker) if args.checker.startswith("fake")
               else LLMChecker(LLM(model=args.checker_model or args.model, seed=args.seed)))

    rows, skipped = [], []
    for path in run_files(folder):
        if ids and Path(path).stem.rsplit("_r", 1)[0] not in ids:
            continue
        for method in methods:
            row_path = out_dir / method / f"{path.stem}.row.json"
            if row_path.exists() and not args.rerun:
                rows.append(json.loads(row_path.read_text()))
                continue
            budget = Budget(args.token_limit, args.time_limit)
            method_llm = BudgetLLM(budget, llm)
            if isinstance(checker, LLMChecker):  # the checker's tokens count against the same budget
                method_checker = LLMChecker(BudgetLLM(budget, checker.llm))
            else:
                method_checker = checker
            row = run_method(method, path, method_llm, method_checker, clean, remedy=args.checker_remedy, out_dir=out_dir)
            row_path.parent.mkdir(parents=True, exist_ok=True)
            row_path.write_text(json.dumps(row, indent=2))
            rows.append(row)
            mark = "no recovery (not detected)" if row["status"] == "not_detected" else (
                "PASS" if row["success"] else "fail")
            print(f"{path.stem:24} {method:14} {mark}  tokens {(row['agent_tokens'] or 0) + (row['checker_tokens'] or 0)}"
                  + (f"  detected at {row['flagged_at']}" if row.get("detected") else "")
                  + (f"  ERROR {row['error']}" if row["error"] and row["status"] != "not_recoverable" else ""),
                  flush=True)
    if not rows:
        raise SystemExit(f"nothing to run in {folder}")
    summary = write_table(rows, out_dir, meta)
    print(f"\n{len(rows)} runs -> {out_dir / 'experiment.csv'}")
    for o in summary["overall"]:
        ci = o["success_ci"]
        print(f"  {o['method']:14} success {o['success_rate']:.3f}"
              + (f" (CI {ci[0]:.3f}-{ci[1]:.3f})" if ci else "")
              + f"  tokens {o['mean_total_tokens']}  seconds {o['mean_seconds']}")
    return summary


if __name__ == "__main__":
    main()
