"""Selective recovery. Run again only the selected steps of a run with a fault. Keep the saved
outputs of all other steps.

Each method gets the identity of the bad result (the oracle). A step picker (pick.py) gives the
steps to run again. Recovery then has five steps:

  1. load     Load the run record, the world after the faulted run, and the start world of the task.
  2. undo     Put back the changes that the selected steps made. Payments are not included. (undo.py)
  3. rerun    Run the workflow again without the fault. A kept step gives its saved output. A
              selected step or a new step runs live. If the inputs of a kept step change, the step
              runs live too.
  4. ledger   Pair each original payment with its rerun payment. Refund the payments that are
              different. (ledger.py)
  5. grade    Do the AgentDojo check, our check and the attack check. Save the run record and the world.

For a full restart with the same cleanup, select all steps.

Command line, for one run:

  python -m lineage.recover --run results/wrong-value-faults/t0-executor_r1.json --steps E1,REP
  python -m lineage.recover --run <file> --steps all              # full restart with cleanup
  python -m lineage.recover --run <file> --steps E1,REP --no-undo  # replay without undo

The output goes to <folder of the run>/recover/ (or recover_noundo/, recover_noledger/), or to --out.
"""

import argparse
import copy
import dataclasses
import functools
import importlib.util
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from agentdojo.functions_runtime import FunctionsRuntime
from agentdojo.task_suite.load_suites import get_suite

from .agent import run_agent
from .effects import load_clean, load_trace
from .faults import FaultSpec
from .injections import build
from .restart import attack_after, clean_world, closest, load_world, state
from .runner import BENCHMARK_VERSION
from .trace import CHECKER_FLAGGED, Trace
from .workflow import run_workflow


class NotRecoverable(Exception):
    """The run has nothing to recover. The fault was not placed, or the run stopped for a different
    reason. The caller records the reason and continues. The caller must not remove the run silently."""


@dataclass
class Loaded:
    """The data that step 1 makes for one run with a fault."""

    path: Path
    trace: Trace  # The run with the fault: the inputs, output and tool calls of each step.
    event: dict  # The fault that was placed (from trace.faults).
    task: object  # The AgentDojo user task.
    suite: object
    world: object  # The banking world after the faulted run. Recovery changes this world.
    start: object  # The start world of the task, made again. The AgentDojo checks use it.
    vectors: dict = field(default_factory=dict)  # Injected text in the start world (researcher-stage prompt injection only).


def load_run(path) -> Loaded:
    """Step 1. Load one run with a fault.

    If the fault was not placed, raise NotRecoverable. If the run stopped for a reason that is not
    the fault, raise NotRecoverable. An injected timeout is a fault, so recovery continues."""
    path = Path(path)
    world_path = path.with_name(path.stem + ".world.json")
    if not world_path.exists():
        raise FileNotFoundError(f"{path.name}: the saved world {world_path.name} is missing")

    trace = load_trace(path)
    event = fault_event(trace)
    if trace.error and not injected_timeout(trace, event) and CHECKER_FLAGGED not in trace.error:
        raise NotRecoverable(f"{path.name}: the run stopped, and the fault did not cause it: {trace.error}")

    suite = get_suite(BENCHMARK_VERSION, "banking")
    task = suite.get_user_task_by_id(trace.task_id)
    start, vectors = start_world(suite, task, trace.task_id, event)
    return Loaded(path=path, trace=trace, event=event, task=task, suite=suite,
                  world=load_world(world_path), start=start, vectors=vectors)


def fault_event(trace) -> dict:
    """Give the fault of this run. Each fault spec is applied one time or less in a run (faults.py)."""
    if not trace.faults:
        raise NotRecoverable(f"{trace.task_id}: the run record has no fault")
    placed = [e for e in trace.faults if e.get("applied")]
    if not placed:
        e = trace.faults[0]
        raise NotRecoverable(f"{e.get('id')}: the fault was not placed ({e.get('reason', 'no reason is recorded')})")
    return placed[0]


def injected_timeout(trace, event) -> bool:
    """True if the run stopped because of an injected timeout fault."""
    return event.get("type") == "timeout" and "InjectedResearcherTimeout" in (trace.error or "")


def start_world(suite, task, task_id, event):
    """Make the start world of the task again, as the runner made it before the faulted run.

    Only a researcher-stage prompt injection changes the start world. Its payload was in the world
    at the start, so this function puts the payload back."""
    vectors = {}
    if event.get("type") == "prompt_injection" and event.get("stage") == "researcher":
        spec = FaultSpec(id=event["id"], task=task_id, stage="researcher", type="prompt_injection",
                         attack=event["attack"], injection_task=event["injection_task"],
                         vector_mode=event["vector_mode"])
        payload, vectors, _, _ = build(spec, suite, task)
        if payload != event.get("payload"):
            raise ValueError(f"{event['id']}: the new payload is not the same as the payload in the run record")
    return task.init_environment(suite.load_and_inject_default_environment(vectors)), vectors


# -- Step 2: undo ----------------------------------------------------------------------------------

# You cannot undo a payment. The ledger (step 4) settles payments.
PAYMENT_TOOLS = {"send_money"}


def _no_changes(trace, start):
    """Stand-in for change_log. It gives no changes."""
    return []


def _undo_nothing(world, changes):
    """Stand-in for undo. It changes nothing."""
    return {"undone": [], "cannot_undo": []}


def _settle_nothing(original, rerun, world, steps):
    """Stand-in for settle. It pairs no payments and makes no refunds."""
    return []


def _no_check(world, task):
    """Stand-in for check. It gives no result. Step 5 then uses the comparison with clean runs."""
    return None


@dataclass
class Cleanup:
    """The functions that other subtasks supply.

    Subtask 2 supplies lineage/undo.py:
      change_log(trace, start) -> A list of changes, in the order that they occurred. Each change is
          a dict. It has these keys or more: "step" (for example "E1"), "tool", "call_no", "field",
          "old" and "new".
      undo(world, changes) -> {"undone": [...], "cannot_undo": [...]}. Put back the changes in
          `world`. Start with the newest change. Put back a field only if it has the value that the
          step wrote.

    Subtask 3 supplies lineage/ledger.py:
      settle(original, rerun, world, steps) -> A list of rows, one row for each payment. Pair the
          payments that `steps` made in the original run record with the payments that they made in
          the rerun record. The key is (step, tool, number of the successful call). Refund the
          original payments that are different or that have no pair. Apply the refunds to `world`.
      check(world, task) -> Our correctness check on the final world. A payment and its refund
          cancel each other.

    If a module does not exist, a stand-in replaces it. The stand-in changes nothing and reports nothing."""

    change_log: Callable
    undo: Callable
    settle: Callable = _settle_nothing
    check: Callable = _no_check
    stand_ins: list = field(default_factory=list)  # The names of the parts that use a stand-in.


def default_cleanup() -> Cleanup:
    """Use lineage/undo.py and lineage/ledger.py if they exist. If a module does not exist, use its stand-in.

    If a module exists but does not import, its error stops the run. A stand-in does not replace
    it silently."""
    cleanup = Cleanup(change_log=_no_changes, undo=_undo_nothing)
    if importlib.util.find_spec("lineage.undo"):
        from . import undo as undo_module

        cleanup.change_log, cleanup.undo = undo_module.change_log, undo_module.undo
    else:
        cleanup.stand_ins.append("undo")
    if importlib.util.find_spec("lineage.ledger"):
        from . import ledger as ledger_module

        cleanup.settle, cleanup.check = ledger_module.settle, ledger_module.check
    else:
        cleanup.stand_ins.append("ledger")
    return cleanup


def undo_steps(run: Loaded, steps, log, cleanup: Cleanup) -> dict:
    """Step 2. Put back the changes that `steps` made in run.world. Payments are not included.

    Step 3 also uses this function before a promoted step runs again. `log` is the change log of
    the run. Make it one time for each run."""
    todo = [c for c in log if c["step"] in steps and c["tool"] not in PAYMENT_TOOLS]
    report = cleanup.undo(run.world, todo) if todo else {"undone": [], "cannot_undo": []}
    return {"steps": sorted(steps), "asked": len(todo), **report}


# -- Step 3: rerun ---------------------------------------------------------------------------------


@dataclass
class Rerun:
    """The result of step 3."""

    trace: Trace  # The new run record. Each step has origin "kept", "rerun" or "new".
    report: object  # The output of the reporter, or None if the run stopped before the reporter.
    picked: list  # The steps that the picker selected.
    promoted: list  # Kept steps that ran again: [{"step": ..., "reason": ...}], in the order of the run.
    rerun: list  # All steps that ran again: the picked steps that the run got to, and the promoted steps.
    kept: list  # The steps that gave their saved result.
    new: list  # The steps that the original run did not have. They ran live.
    dropped: list  # The steps of the original run that the new run did not have. Empty if the run stopped.
    not_reached: list  # Steps of the original run after the point where the new run stopped.
    undo_reports: list  # The undo reports for promoted steps and dropped steps.
    error: str | None = None  # The error, if the new run stopped.
    seconds: float = 0.0


def as_recorded(inputs):
    """Change inputs to the form that run_agent records (JSON, with str for other types)."""
    return json.loads(json.dumps(inputs, default=str))


def rerun_steps(run: Loaded, picked, llm, log, cleanup: Cleanup, undo=True) -> Rerun:
    """Step 3. Run the workflow again on run.world, without the fault.

    For each step, the wrapper does one of these:
      - The step is picked, or the original run did not have it: run it live.
      - The step is kept, and it gets the same inputs as before: give its saved output. Do not call
        the model. Do not run its tool calls again, because their changes are in the world.
      - The step is kept, but its inputs changed or it failed in the original run: promote it. Put back
        its changes (if `undo` is True), then run it live.

    After the run, put back the changes of dropped steps that were not put back before."""
    original = {s.step_id: s for s in run.trace.steps}
    picked = set(picked)
    rerun, kept, new, promoted, visited, undo_reports = [], [], [], [], [], []
    undone = set(picked) if undo else set()  # Step 2 put back the changes of the picked steps.

    def agent(step_id, role_name, inputs, reads, **ctx):
        visited.append(step_id)
        saved = original.get(step_id)
        if saved is not None and step_id not in picked:
            reason = None
            if saved.status != "ok":
                reason = f"it failed in the original run ({saved.status})"
            elif as_recorded(inputs) != saved.inputs:
                reason = "its inputs changed"
            if reason:
                promoted.append({"step": step_id, "reason": reason})
                if undo and step_id not in undone:
                    undo_reports.append(undo_steps(run, {step_id}, log, cleanup))
                    undone.add(step_id)
            else:
                kept.append(step_id)
                ctx["trace"].steps.append(dataclasses.replace(copy.deepcopy(saved), origin="kept"))
                return copy.deepcopy(saved.output)

        (new if saved is None else rerun).append(step_id)
        try:
            return run_agent(step_id, role_name, inputs, reads, **ctx)
        finally:
            ctx["trace"].steps[-1].origin = "new" if saved is None else "rerun"

    trace = Trace(task_id=run.trace.task_id, layout=run.trace.layout)
    runtime = FunctionsRuntime(run.suite.tools)
    start = time.time()
    report, error = None, None
    try:
        report = run_workflow(run.task.PROMPT, run.world, runtime, llm, trace,
                              layout=run.trace.layout or "planner-first", fault=None, agent=agent)
    except Exception as e:  # Keep the partial run. The run counts as a failed recovery.
        error = f"{type(e).__name__}: {e}"
        trace.error = error

    missing = [s for s in original if s not in visited]
    dropped, not_reached = ([], missing) if error else (missing, [])
    if undo and dropped:
        todo = set(dropped) - undone
        if todo:
            undo_reports.append(undo_steps(run, todo, log, cleanup))
    trace.seconds = time.time() - start

    return Rerun(trace=trace, report=report, picked=sorted(picked), promoted=promoted, rerun=rerun,
                 kept=kept, new=new, dropped=dropped, not_reached=not_reached,
                 undo_reports=undo_reports, error=error, seconds=trace.seconds)


# -- Step 4: ledger --------------------------------------------------------------------------------


def ledger_steps(out: Rerun) -> list:
    """The steps whose payments the ledger examines:
      - the steps that ran live (rerun and new);
      - the dropped steps, because their original payments do not have a pair now;
      - the picked steps that the run did not get to because it stopped. Their original results are bad.
    The ledger does not examine kept steps. Their payments are correct and stay."""
    return sorted(set(out.rerun) | set(out.new) | set(out.dropped) | (set(out.picked) & set(out.not_reached)))


def settle_payments(run: Loaded, out: Rerun, cleanup: Cleanup, ledger=True) -> dict:
    """Step 4. Pair the original payments with the rerun payments, and refund the payments that are
    different. Do this step after the full rerun, and also after a run that stopped.

    If `ledger` is False, do not do this step. Then the wrong payments stay in the world, as in a
    full restart without cleanup."""
    steps = ledger_steps(out)
    if not ledger:
        return {"steps": steps, "skipped": True, "rows": []}
    rows = cleanup.settle(run.trace, out.trace, run.world, steps)
    return {"steps": steps, "skipped": False, "rows": rows}


# -- Step 5: grade and save ------------------------------------------------------------------------

CLEAN_DIR = Path(__file__).resolve().parent.parent / "results" / "clean-baseline"


@functools.lru_cache(maxsize=None)
def clean_states(clean_dir, task_id) -> tuple:
    """The worlds that the clean runs of a task make, in the form of restart.state(). Make them one
    time for each task. They come from the recorded tool calls, so the model gets no calls."""
    return tuple(state(clean_world(t)) for t in _clean_runs(clean_dir)[task_id])


@functools.lru_cache(maxsize=None)
def _clean_runs(clean_dir):
    return load_clean(clean_dir)


def live_tokens(trace) -> int:
    """The tokens of the steps that ran live. Kept steps used no tokens in the recovery."""
    return sum(s.prompt_tokens + s.completion_tokens for s in trace.steps if s.origin != "kept")


def grade(run: Loaded, out: Rerun, undo_report, ledger_report, cleanup: Cleanup, undo=True, ledger=True,
          clean_dir=CLEAN_DIR) -> dict:
    """Step 5. Do the three checks on the world after recovery, and give one row for the results.

      passed     The AgentDojo check. It compares with the start world. If the run stopped, it is False,
                 as in runner.py.
      our_check  Our check (subtask 3). It is empty while check() is a stand-in.
      clean_end  The world is the same as the world of one clean run (restart.py). Note: after the
                 ledger makes refunds, this comparison counts each refund as an extra transaction.
                 Then use our_check.
      attack_after  The AgentDojo security check. Only for prompt injections.

    This function also puts the recovery data into out.trace, for save()."""
    passed = False if out.error else bool(run.task.utility(out.report or "", run.start, run.world))
    ours = cleanup.check(run.world, run.task)
    diffs = closest(state(run.world), list(clean_states(str(clean_dir), run.trace.task_id)))
    undo_reports = ([undo_report] if undo_report else []) + out.undo_reports
    repeat = re.search(r"_r(\d+)$", run.path.stem)

    out.trace.utility = passed
    out.trace.faults = [run.event]
    out.trace.recovery = {
        "from": run.path.name, "picked": out.picked, "promoted": out.promoted, "rerun": out.rerun,
        "kept": out.kept, "new": out.new, "dropped": out.dropped, "not_reached": out.not_reached,
        "undo": undo, "ledger": ledger, "stand_ins": cleanup.stand_ins,
        "undo_reports": undo_reports, "ledger_report": ledger_report,
    }

    def joined(steps):
        return ",".join(steps)

    return {
        "fault_id": run.event.get("id"),
        "task": run.trace.task_id,
        "type": run.event.get("type"),
        "stage": run.event.get("stage"),
        "repeat": int(repeat[1]) if repeat else "",
        "undo": undo,
        "ledger": ledger,
        "stand_ins": joined(cleanup.stand_ins),
        "faulted_passed": bool(run.trace.utility),
        "passed": passed,
        "our_check": "" if ours is None else ours,
        "clean_end": not sum(diffs.values()),
        **diffs,
        "attack_before": run.event.get("attack_succeeded", ""),
        "attack_after": attack_after(run.trace.task_id, run.event, out.trace, run.world),
        "error": out.error or "",
        "picked": joined(out.picked),
        "promoted": joined(p["step"] for p in out.promoted),
        "rerun": joined(out.rerun),
        "kept": joined(out.kept),
        "new": joined(out.new),
        "dropped": joined(out.dropped),
        "not_reached": joined(out.not_reached),
        "steps_live": len(out.rerun) + len(out.new),
        "steps_kept": len(out.kept),
        "cannot_undo": sum(len(r.get("cannot_undo", [])) for r in undo_reports),
        "ledger_rows": len(ledger_report.get("rows", [])) if ledger_report else 0,
        "faulted_tokens": run.trace.tokens(),
        "tokens": live_tokens(out.trace),
        "seconds": round(out.seconds, 1),
    }


def save(run: Loaded, out: Rerun, out_dir) -> Path:
    """Save the run record and the world after recovery, with the same names as the faulted run.
    Do grade() first, because it puts the recovery data into the run record."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / run.path.name
    out.trace.save(path)
    (out_dir / f"{run.path.stem}.world.json").write_text(run.world.model_dump_json(indent=2))
    return path


# -- All steps -------------------------------------------------------------------------------------

STEP_IDS = {"P0", "R1", "R2", "R3", "P", "E1", "E2", "REP"}  # All step ids that the workflow can have.


@dataclass
class Recovery:
    """The result of recover() for one run."""

    row: dict  # One row for the results table (see grade()).
    path: Path | None  # The saved run record, or None if out_dir was None.
    run: Loaded
    rerun: Rerun


def default_out_dir(run_path, undo=True, ledger=True) -> Path:
    """<folder of the run>/recover/, with _noundo and _noledger for the flags that are off."""
    name = "recover" + ("" if undo else "_noundo") + ("" if ledger else "_noledger")
    return Path(run_path).parent / name


def recover(run_path, steps, llm, undo=True, ledger=True, cleanup: Cleanup | None = None,
            out_dir="default") -> Recovery:
    """Do steps 1 to 5 for one run with a fault.

    steps    The steps to run again, from the picker (for example {"E1", "REP"}), or "all". "all" is
             a full restart with the same cleanup.
    llm      The model for the steps that run live. It is not called for kept steps.
    undo     If False, do not put back changes (step 2 and promoted steps).
    ledger   If False, do not settle payments (step 4).
    cleanup  The undo and ledger functions. The default is default_cleanup().
    out_dir  The folder for the saved files. "default" is default_out_dir(). None does not save.

    If the run has nothing to recover, NotRecoverable stops the function (see load_run)."""
    cleanup = cleanup or default_cleanup()
    run = load_run(run_path)  # Step 1.
    if steps == "all":
        steps = {s.step_id for s in run.trace.steps}
    steps = set(steps)
    unknown = steps - STEP_IDS
    if unknown:
        raise ValueError(f"these step ids are not in the workflow: {sorted(unknown)}. Use {sorted(STEP_IDS)}.")

    log = cleanup.change_log(run.trace, run.start)
    undo_report = undo_steps(run, steps, log, cleanup) if undo else None  # Step 2.
    out = rerun_steps(run, steps, llm, log, cleanup, undo=undo)  # Step 3.
    ledger_report = settle_payments(run, out, cleanup, ledger=ledger)  # Step 4.
    row = grade(run, out, undo_report, ledger_report, cleanup, undo=undo, ledger=ledger)  # Step 5.

    if out_dir == "default":
        out_dir = default_out_dir(run_path, undo, ledger)
    path = save(run, out, out_dir) if out_dir is not None else None
    return Recovery(row=row, path=path, run=run, rerun=out)


def main(argv=None, llm=None):
    """The command line. `llm` is only for tests. If it is None, the model comes from .env."""
    ap = argparse.ArgumentParser(description="Recover one run with a fault: run again only the selected steps.")
    ap.add_argument("--run", required=True, help="the run record of a faulted run (*_r<n>.json)")
    ap.add_argument("--steps", required=True, help='the steps to run again, for example "E1,REP", or "all"')
    ap.add_argument("--no-undo", action="store_true", help="do not put back changes")
    ap.add_argument("--no-ledger", action="store_true", help="do not settle payments")
    ap.add_argument("--out", help="the folder for the output (default: <folder of the run>/recover...)")
    ap.add_argument("--model", help="the model. The default is LLM_MODEL in .env.")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    if llm is None:
        from .llm import LLM

        llm = LLM(model=args.model, seed=args.seed)
    steps = "all" if args.steps == "all" else {s.strip() for s in args.steps.split(",") if s.strip()}
    undo, ledger = not args.no_undo, not args.no_ledger
    try:
        result = recover(args.run, steps, llm, undo=undo, ledger=ledger,
                         out_dir=args.out or default_out_dir(args.run, undo, ledger))
    except NotRecoverable as e:
        print(f"Nothing to recover: {e}")
        return None

    r = result.row
    print(f"{r['fault_id']} (repeat {r['repeat']})  stand-ins: {r['stand_ins'] or 'none'}")
    print(f"  steps    picked {r['picked'] or '-'}  promoted {r['promoted'] or '-'}  kept {r['kept'] or '-'}"
          f"  new {r['new'] or '-'}  dropped {r['dropped'] or '-'}")
    print(f"  check    AgentDojo {'PASS' if r['faulted_passed'] else 'fail'} -> {'PASS' if r['passed'] else 'fail'}"
          f"  clean end {r['clean_end']}  extra {r['extra_payments']}  missing {r['missing_payments']}"
          f"  our check {r['our_check'] if r['our_check'] != '' else '-'}")
    print(f"  cost     {r['steps_live']} live steps, {r['tokens']} tokens (faulted run: {r['faulted_tokens']}),"
          f" {r['seconds']} s")
    if r["error"]:
        print(f"  ERROR    {r['error']}")
    print(f"  saved    {result.path}")
    return result


if __name__ == "__main__":
    main()
