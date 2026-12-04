"""Step pickers: which steps a recovery reruns after a fault, and how good that choice is. No model calls.

  python -m lineage.pick --faulted results/wrong-value-faults
  python -m lineage.pick --faulted <dir> --clean results/clean-baseline --out <dir>

Writes picks.csv (one row per fault per run per picker) and picks_summary.json to --out (default: --faulted).

The interface for the other subtasks is pick(trace, bad_ref) -> set of step ids, our picker. Its result
goes straight to recover(run_path, steps, ...) in subtask 1.

Bad result (the oracle). A fixed table, bad_ref(event), names what the fault made wrong:
  researcher wrong_fact        the fact itself, e.g. "R1.bill_amount"
  researcher timeout, partial  the whole researcher, e.g. "R1": a missing fact has no readers to follow
  researcher prompt_injection  the whole researcher: the payload came in through its tool result
  planner (any type)           "P.subplans[i]" for the executor that got the bad handoff, not the fact
                               from R1: the researcher's own output is still correct
  executor (any type)          the changed tool call, e.g. "E1.send_money#1"

The three pickers:
  ours      the step that made the bad result, every step that read it, and every step that read the
            output of a step already picked, through the recorded `reads`. The step that made the bad
            result counts only through that field: it is rerun with the fault off, so its other fields
            are assumed to come out the same. A step picked because it read something counts as wholly
            changed. With world reads and writes (subtask 2, optional), a step that reads a world field
            a picked step wrote is picked too.
  best      the step that made the bad result plus the steps the fault really changed, from the search
            in lineage/effects.py (used_in and changed_in: compared with every clean repeat), plus
            later executors whose successful calls match no clean repeat of that executor (this
            catches a payment that was never made). Best possible, but only knowable after the fact.
  all       every step in the run: the same as a full restart.

Scores, per run and picker:
  rerun, kept          steps picked and steps whose saved output is reused
  rerun_tokens         tokens the picked steps spent in the faulted run: a rough cost of rerunning them
  precision, recall    against best: tp / rerun, tp / |best|
  missed, extra        steps best has and the picker lacks, and the other way round

Runs where the fault was not placed or the run crashed are listed with status set, and left out of
the summary: they say nothing about the pickers.
"""

import argparse
import csv
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

from .effects import effect, key_calls, later_steps, load_clean, load_trace, run_files, without_injected_call
from .trace import Trace

PICKERS = ("ours", "best", "all")


# -- the oracle: what the fault made wrong --------------------------------------------------------


def bad_ref(event) -> str:
    """The bad result for one fault event, as a reads-style reference. See the module docstring."""
    stage, ftype = event["stage"], event.get("type", "wrong_fact")
    if stage == "researcher":
        return event["target"] if ftype == "wrong_fact" else event["step"]
    if stage == "planner":
        eid = event.get("executor") or "E1"
        return f"P.subplans[{int(eid[1:]) - 1}]"
    if stage == "executor":
        tool = event["target"].split(".", 1)[0]
        return f"{event['step']}.{tool}#{event.get('call_no', 1)}"
    raise ValueError(f"unknown stage {stage!r}")


def producer(ref) -> str:
    """The step that made this result: "R1.bill_amount" -> "R1", "P.subplans[0]" -> "P"."""
    return re.split(r"[.\[#]", ref, maxsplit=1)[0]


# -- the pickers ----------------------------------------------------------------------------------


def _reads(step, ref) -> bool:
    """Does this step read the result? A whole-step ref ("R1") covers every field of that step. So does
    a tool call ("E1.send_money#1"): the executor's later turns and its report all came after it."""
    if "#" in ref or ("." not in ref and "[" not in ref):
        return any(producer(r) == producer(ref) for r in step.reads)
    return ref in step.reads


def pick_ours(trace: Trace, ref: str, world: dict | None = None) -> set[str]:
    """Our picker. world, if given: {"reads": {step_id: fields}, "writes": {step_id: fields}} (subtask 2)."""
    ids = [s.step_id for s in trace.steps]
    origin = producer(ref)
    picked = {origin} if origin in ids else set()
    # Step that made the bad result: only the bad field spreads. Steps picked later: all of their output.
    spreads = [ref]
    world_reads = (world or {}).get("reads", {})
    world_writes = (world or {}).get("writes", {})
    tainted = set(world_writes.get(origin, ()))
    for s in trace.steps:  # trace order is run order, and a step only reads earlier steps
        if s.step_id in picked:
            continue
        if any(_reads(s, r) for r in spreads) or tainted & set(world_reads.get(s.step_id, ())):
            picked.add(s.step_id)
            spreads.append(s.step_id)
            tainted |= set(world_writes.get(s.step_id, ()))
    return picked


def pick(trace: Trace, bad: str, world: dict | None = None) -> set[str]:
    """The interface for subtask 1: the steps recovery should rerun."""
    return pick_ours(trace, bad, world)


def pick_all(trace: Trace, ref: str | None = None) -> set[str]:
    return {s.step_id for s in trace.steps}


def pick_best(trace: Trace, event: dict, clean_traces: list[Trace], row: dict | None = None) -> set[str]:
    """The steps the fault really changed, plus the step that made the bad result."""
    row = row or effect(trace, event, clean_traces)
    changed = set(row["used_in"].split()) | set(row["changed_in"].split())
    # effects.py looks for values no clean run has. A step that does less (a payment it never made
    # because a fact went missing) shows up only in its calls, so compare those too.
    clean_calls = defaultdict(set)
    for t in clean_traces:
        for s in t.steps:
            clean_calls[s.step_id].add(tuple(sorted(key_calls(s, ok_only=True))))
    for s in later_steps(without_injected_call(trace, event), event):
        if s.role == "executor" and tuple(sorted(key_calls(s, ok_only=True))) not in clean_calls.get(s.step_id, set()):
            changed.add(s.step_id)
    origin = producer(bad_ref(event))
    ids = {s.step_id for s in trace.steps}
    return ({origin} | changed) & ids


# -- scores ---------------------------------------------------------------------------------------


def score(trace: Trace, picked: set[str], best: set[str]) -> dict:
    tokens = {s.step_id: s.prompt_tokens + s.completion_tokens for s in trace.steps}
    order = [s.step_id for s in trace.steps]
    tp = len(picked & best)
    return {
        "steps": len(order),
        "rerun": len(picked),
        "kept": len(order) - len(picked),
        "picked": " ".join(sorted(picked, key=order.index)),
        "rerun_tokens": sum(tokens[s] for s in picked),
        "run_tokens": sum(tokens.values()),
        "precision": round(tp / len(picked), 3) if picked else "",
        "recall": round(tp / len(best), 3) if best else "",
        "missed": " ".join(sorted(best - picked, key=order.index)),
        "extra": " ".join(sorted(picked - best, key=order.index)),
    }


def status(trace: Trace, event: dict) -> str:
    if not event.get("applied"):
        return "not_placed"
    if trace.error and not trace.error.startswith("InjectedResearcherTimeout"):
        return "crashed"
    return "ok"


def rows_for(trace: Trace, event: dict, clean_traces: list[Trace], repeat) -> list[dict]:
    base = {
        "fault_id": event.get("id"),
        "task": trace.task_id,
        "type": event.get("type"),
        "stage": event.get("stage"),
        "repeat": repeat,
        "bad_ref": "",
        "status": status(trace, event),
    }
    if base["status"] != "ok":
        return [{**base, "picker": p} for p in PICKERS]
    ref = bad_ref(event)
    best = pick_best(trace, event, clean_traces)
    picks = {"ours": pick_ours(trace, ref), "best": best, "all": pick_all(trace)}
    base["bad_ref"] = ref
    return [{**base, "picker": p, **score(trace, picks[p], best)} for p in PICKERS]


def summarize(rows) -> list[dict]:
    groups = defaultdict(list)
    for r in rows:
        if r["status"] == "ok":
            groups[(r["type"], r["stage"], r["picker"])].append(r)

    def mean(rs, key):
        vals = [r[key] for r in rs if r[key] != ""]
        return round(statistics.mean(vals), 3) if vals else None

    out = []
    for (ftype, stage, picker), rs in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1], PICKERS.index(kv[0][2]))):
        out.append({
            "type": ftype,
            "stage": stage,
            "picker": picker,
            "runs": len(rs),
            "rerun": mean(rs, "rerun"),
            "kept": mean(rs, "kept"),
            "rerun_token_share": round(sum(r["rerun_tokens"] for r in rs) / max(1, sum(r["run_tokens"] for r in rs)), 3),
            "precision": mean(rs, "precision"),
            "recall": mean(rs, "recall"),
            "full_recall_runs": sum(r["recall"] == 1 for r in rs),
        })
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--faulted", required=True, help="folder of faulted runs, e.g. results/wrong-value-faults")
    ap.add_argument("--clean", default="results/clean-baseline")
    ap.add_argument("--out", help="default: the --faulted folder")
    args = ap.parse_args(argv)

    clean = load_clean(args.clean)
    rows = []
    for path in run_files(args.faulted):
        trace = load_trace(path)
        if not trace.faults:
            continue
        if trace.task_id not in clean:
            raise SystemExit(f"{path.name}: no clean runs of {trace.task_id} in {args.clean}")
        m = re.search(r"_r(\d+)$", path.stem)
        for event in trace.faults:
            rows.extend(rows_for(trace, event, clean[trace.task_id], int(m[1]) if m else ""))
    if not rows:
        raise SystemExit(f"no faulted runs in {args.faulted}")

    out_dir = Path(args.out or args.faulted)
    out_dir.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(out_dir / "picks.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(rows)

    summary = summarize(rows)
    skipped = sorted({(r["fault_id"], r["repeat"], r["status"]) for r in rows if r["status"] != "ok"})
    print(f"{'type':16} {'stage':10} {'picker':6} {'runs':>4} {'rerun':>6} {'kept':>5} {'tokens':>7} {'prec':>6} {'recall':>6} {'full':>5}")
    for s in summary:
        print(f"{s['type']:16} {s['stage']:10} {s['picker']:6} {s['runs']:>4} {s['rerun']:>6} {s['kept']:>5} "
              f"{s['rerun_token_share']:>7} {s['precision']:>6} {s['recall']:>6} {s['full_recall_runs']:>5}")
    if skipped:
        print(f"skipped {len(skipped)} runs (not placed or crashed): {', '.join(f'{f}_r{r} {st}' for f, r, st in skipped)}")
    (out_dir / "picks_summary.json").write_text(
        json.dumps({"clean": args.clean, "faulted": args.faulted, "groups": summary,
                    "skipped": [{"fault_id": f, "repeat": r, "status": st} for f, r, st in skipped]}, indent=2)
    )
    print(f"saved to {out_dir}")


if __name__ == "__main__":
    main()
