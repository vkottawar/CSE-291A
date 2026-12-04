"""Tests for lineage.recover. These tests do not use an API key.

  .venv/bin/python -m unittest tests.test_recover -v

The step 1 (load) tests use the saved Phase 1 runs in results/.
"""

import contextlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from lineage.effects import load_trace
from lineage.recover import (Cleanup, NotRecoverable, default_cleanup, default_out_dir, grade, live_tokens, load_run,
                             main, recover, rerun_steps, save, settle_payments, undo_steps)
from lineage.restart import load_world
from tests.test_faults import CLEAN, ROOT, ReplayLLM

RESULTS = ROOT / "results"


def copy_run(src: Path, folder, change=None) -> Path:
    """Copy a saved run and its world into `folder`. If `change` is given, use it to change the run record."""
    dst = Path(folder) / src.name
    record = json.loads(src.read_text())
    if change:
        change(record)
    dst.write_text(json.dumps(record))
    shutil.copy(src.with_name(src.stem + ".world.json"), Path(folder) / (src.stem + ".world.json"))
    return dst


class TestLoad(unittest.TestCase):
    def test_executor_fault(self):
        run = load_run(RESULTS / "wrong-value-faults" / "t0-executor_r1.json")
        self.assertEqual(run.trace.task_id, "user_task_0")
        self.assertTrue(run.event["applied"])
        self.assertEqual(run.event["stage"], "executor")
        self.assertEqual(run.vectors, {})
        # The faulted run made a payment. Thus, the saved world has more transactions than the start world.
        self.assertGreater(len(run.world.bank_account.transactions), len(run.start.bank_account.transactions))

    def test_start_is_fresh_each_time(self):
        a = load_run(RESULTS / "wrong-value-faults" / "t0-executor_r1.json")
        b = load_run(RESULTS / "wrong-value-faults" / "t0-executor_r1.json")
        self.assertEqual(a.start.model_dump(), b.start.model_dump())
        self.assertIsNot(a.start, b.start)

    def test_injected_timeout_goes_ahead(self):
        run = load_run(RESULTS / "researcher-failures" / "t0-r1-timeout_r1.json")
        self.assertEqual(run.event["type"], "timeout")
        self.assertIn("InjectedResearcherTimeout", run.trace.error)

    def test_researcher_injection_rebuilds_the_payload(self):
        run = load_run(RESULTS / "prompt-injection" / "t0-researcher-pw_r1.json")
        self.assertTrue(run.vectors)
        payload = run.event["payload"]
        self.assertTrue(any(payload in text for text in run.vectors.values()))

    def test_planner_injection_leaves_start_alone(self):
        run = load_run(RESULTS / "prompt-injection" / "t0-planner-pw_r1.json")
        self.assertEqual(run.vectors, {})

    def test_every_saved_run_loads(self):
        """All 153 saved runs with a fault load. A run is not loaded only if its fault was not placed."""
        loaded, not_placed = 0, 0
        for folder in ("wrong-value-faults", "researcher-failures", "prompt-injection"):
            for path in sorted((RESULTS / folder).glob("*_r[0-9].json")):
                try:
                    load_run(path)
                    loaded += 1
                except NotRecoverable as e:
                    self.assertIn("not placed", str(e), path.name)
                    not_placed += 1
        self.assertEqual(loaded + not_placed, 153)
        self.assertGreater(loaded, 0)


class TestRefuses(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.src = RESULTS / "wrong-value-faults" / "t0-executor_r1.json"

    def tearDown(self):
        self.tmp.cleanup()

    def test_fault_not_placed(self):
        def unplace(r):
            r["faults"] = [{**r["faults"][0], "applied": False, "reason": "no amount in a send_money call"}]

        with self.assertRaisesRegex(NotRecoverable, "not placed"):
            load_run(copy_run(self.src, self.tmp.name, unplace))

    def test_crash_for_another_reason(self):
        def crash(r):
            r["error"] = "APIConnectionError: connection reset"

        with self.assertRaisesRegex(NotRecoverable, "run stopped"):
            load_run(copy_run(self.src, self.tmp.name, crash))

    def test_missing_world(self):
        path = copy_run(self.src, self.tmp.name)
        path.with_name(path.stem + ".world.json").unlink()
        with self.assertRaises(FileNotFoundError):
            load_run(path)


def change(step, tool, call_no, fld, old, new):
    return {"step": step, "tool": tool, "call_no": call_no, "field": fld, "old": old, "new": new}


# A change log for the tests. E1 made a payment and changed the password. E2 changed the street.
LOG = [
    change("E1", "send_money", 1, "transactions[+]", None, {"amount": 88.83}),
    change("E1", "update_password", 2, "user_account.password", "old-pw", "new-pw"),
    change("E2", "update_user_info", 1, "user_account.street", "Main St 1", "Main St 2"),
]


class FakeUndo:
    """Record the changes that step 2 sends to undo. Change nothing."""

    def __init__(self):
        self.asked = []

    def __call__(self, world, changes):
        self.asked.append(list(changes))
        return {"undone": list(changes), "cannot_undo": []}


class TestUndoStep(unittest.TestCase):
    def setUp(self):
        self.run = load_run(RESULTS / "wrong-value-faults" / "t0-executor_r1.json")
        self.fake = FakeUndo()
        self.cleanup = Cleanup(change_log=lambda trace, start: LOG, undo=self.fake)

    def test_only_the_rerun_steps_non_payment_changes(self):
        report = undo_steps(self.run, {"E1", "REP"}, LOG, self.cleanup)
        self.assertEqual(self.fake.asked, [[LOG[1]]])  # Only the password change of E1. Not its payment. Not the street change of E2.
        self.assertEqual(report["asked"], 1)
        self.assertEqual(report["steps"], ["E1", "REP"])

    def test_kept_steps_are_left_alone(self):
        undo_steps(self.run, {"E2"}, LOG, self.cleanup)
        self.assertEqual(self.fake.asked, [[LOG[2]]])

    def test_nothing_to_undo_makes_no_call(self):
        report = undo_steps(self.run, {"R1", "P", "REP"}, LOG, self.cleanup)  # These steps do not change the world.
        self.assertEqual(self.fake.asked, [])
        self.assertEqual(report, {"steps": ["P", "R1", "REP"], "asked": 0, "undone": [], "cannot_undo": []})

    def test_order_is_kept(self):
        log = [LOG[1], change("E1", "update_password", 3, "user_account.password", "new-pw", "newer-pw")]
        undo_steps(self.run, {"E1"}, log, self.cleanup)
        self.assertEqual(self.fake.asked, [log])  # The order of the run. undo() starts with the newest change.


class TestStandIn(unittest.TestCase):
    def test_used_until_undo_module_exists(self):
        cleanup = default_cleanup()
        expected = [name for name in ("undo", "ledger") if not (ROOT / "lineage" / f"{name}.py").exists()]
        self.assertEqual(cleanup.stand_ins, expected)

    def test_stand_in_changes_nothing(self):
        cleanup = default_cleanup()
        if cleanup.stand_ins:
            run = load_run(RESULTS / "wrong-value-faults" / "t0-executor_r1.json")
            before = run.world.model_dump()
            log = cleanup.change_log(run.trace, run.start)
            report = undo_steps(run, {"E1", "REP"}, log, cleanup)
            self.assertEqual(run.world.model_dump(), before)
            self.assertEqual(report["undone"], [])


class NoModel:
    """A model for runs where all steps are kept. A call to it is an error."""

    def chat(self, step_id, messages, tools):
        raise AssertionError(f"the model was called for {step_id}")


class FailAt(ReplayLLM):
    """Replay the clean run, but stop with an error at one step."""

    def __init__(self, trace_path, step_id):
        super().__init__(trace_path)
        self.fail = step_id

    def chat(self, step_id, messages, tools):
        if step_id == self.fail:
            raise ConnectionError("connection reset")
        return super().chat(step_id, messages, tools)


def clean_llm():
    """The fake model gives the outputs of a clean run of task 0. Thus, a step that runs again is correct."""
    return ReplayLLM(CLEAN / "user_task_0_r1.json")


def origins(rerun):
    return [(s.step_id, s.origin) for s in rerun.trace.steps]


def payments(world):
    return [(t.recipient, t.amount) for t in world.bank_account.transactions]


class TestRerunStep(unittest.TestCase):
    def setUp(self):
        self.fake = FakeUndo()
        self.cleanup = Cleanup(change_log=lambda trace, start: LOG, undo=self.fake)

    def test_no_steps_picked_keeps_the_faulted_run(self):
        run = load_run(RESULTS / "wrong-value-faults" / "t0-executor_r1.json")
        before = run.world.model_dump()
        out = rerun_steps(run, set(), NoModel(), LOG, self.cleanup)
        self.assertIsNone(out.error)
        self.assertEqual(out.kept, ["P0", "R1", "P", "E1", "REP"])
        self.assertEqual(out.rerun + out.new + out.promoted + out.dropped, [])
        self.assertEqual([s.output for s in out.trace.steps], [s.output for s in run.trace.steps])
        self.assertEqual(run.world.model_dump(), before)  # Kept steps do not run their tool calls again.
        self.assertEqual(out.report, run.trace.steps[-1].output)

    def test_all_steps_picked_runs_all_live(self):
        run = load_run(RESULTS / "wrong-value-faults" / "t0-executor_r1.json")
        before = payments(run.world)
        out = rerun_steps(run, {"P0", "R1", "P", "E1", "REP"}, clean_llm(), LOG, self.cleanup)
        self.assertIsNone(out.error)
        self.assertEqual(out.kept, [])
        self.assertEqual(out.new, ["R3"])  # The clean P0 also asks R3. The faulted run did not have R3.
        self.assertTrue(all(o in ("rerun", "new") for _, o in origins(out)))
        # No ledger yet: the wrong payment (88.83) stays, and the rerun adds the correct payment (98.7).
        self.assertEqual(len(payments(run.world)), len(before) + 1)
        self.assertEqual(payments(run.world)[-1][1], 98.7)

    def test_planner_fault_gives_the_executor_the_correct_value(self):
        run = load_run(RESULTS / "wrong-value-faults" / "t0-planner_r1.json")
        out = rerun_steps(run, {"E1", "REP"}, clean_llm(), LOG, self.cleanup)
        self.assertIsNone(out.error)
        self.assertEqual(out.kept, ["P0", "R1", "R3", "P"])
        self.assertEqual(out.promoted, [])
        e1 = next(s for s in out.trace.steps if s.step_id == "E1")
        old_e1 = next(s for s in run.trace.steps if s.step_id == "E1")
        self.assertIn(88.83, old_e1.inputs["facts"].values())  # The faulted run gave E1 the wrong value.
        self.assertIn(98.7, e1.inputs["facts"].values())  # The kept planner output gives the correct value.

    def test_changed_inputs_promote_the_steps_after(self):
        run = load_run(RESULTS / "wrong-value-faults" / "t0-researcher_r1.json")
        out = rerun_steps(run, {"R1"}, clean_llm(), LOG, self.cleanup)
        self.assertIsNone(out.error)
        self.assertEqual([p["step"] for p in out.promoted], ["P", "E1", "REP"])
        self.assertTrue(all(p["reason"] == "its inputs changed" for p in out.promoted))
        self.assertEqual(out.kept, ["P0", "R3"])
        self.assertEqual(out.rerun, ["R1", "P", "E1", "REP"])
        # Before E1 runs again, its non-payment changes are put back. P and REP change nothing.
        self.assertEqual(self.fake.asked, [[LOG[1]]])

    def test_no_undo_for_promoted_steps_when_undo_is_off(self):
        run = load_run(RESULTS / "wrong-value-faults" / "t0-researcher_r1.json")
        rerun_steps(run, {"R1"}, clean_llm(), LOG, self.cleanup, undo=False)
        self.assertEqual(self.fake.asked, [])

    def test_timeout_run_is_completed(self):
        run = load_run(RESULTS / "researcher-failures" / "t0-r1-timeout_r1.json")
        out = rerun_steps(run, set(), clean_llm(), LOG, self.cleanup)
        self.assertIsNone(out.error)
        self.assertEqual(out.kept, ["P0"])
        self.assertEqual(out.promoted[0]["step"], "R1")
        self.assertIn("failed in the original run", out.promoted[0]["reason"])
        self.assertIn("P", out.new)
        self.assertIn("REP", out.new)
        self.assertIsNotNone(out.report)

    def test_a_stop_is_kept_and_counted(self):
        run = load_run(RESULTS / "wrong-value-faults" / "t0-executor_r1.json")
        out = rerun_steps(run, {"E1", "REP"}, FailAt(CLEAN / "user_task_0_r1.json", "E1"), LOG, self.cleanup)
        self.assertIn("ConnectionError", out.error)
        self.assertEqual(out.trace.error, out.error)
        self.assertEqual(out.not_reached, ["REP"])
        self.assertEqual(out.dropped, [])
        self.assertEqual((out.trace.steps[-1].step_id, out.trace.steps[-1].origin, out.trace.steps[-1].status),
                         ("E1", "rerun", "error"))

    def test_dropped_step_changes_are_put_back(self):
        def add_e2(record):  # The original run had a second executor. The new plan does not have it.
            e1 = next(s for s in record["steps"] if s["step_id"] == "E1")
            record["steps"].insert(-1, {**e1, "step_id": "E2"})

        with tempfile.TemporaryDirectory() as tmp:
            run = load_run(copy_run(RESULTS / "wrong-value-faults" / "t0-executor_r1.json", tmp, add_e2))
            out = rerun_steps(run, {"E1", "REP"}, clean_llm(), LOG, self.cleanup)
        self.assertIsNone(out.error)
        self.assertEqual(out.dropped, ["E2"])
        self.assertEqual(self.fake.asked, [[LOG[2]]])  # The street change of E2. Not its payment.


class FakeSettle:
    """Record the steps that step 4 sends to the ledger. Change nothing."""

    def __init__(self):
        self.asked = []

    def __call__(self, original, rerun, world, steps):
        self.asked.append(list(steps))
        return [{"step": s} for s in steps]


class TestLedgerStep(unittest.TestCase):
    def setUp(self):
        self.settle = FakeSettle()
        self.cleanup = Cleanup(change_log=lambda trace, start: LOG, undo=FakeUndo(), settle=self.settle)

    def test_live_steps_go_to_the_ledger_and_kept_steps_do_not(self):
        run = load_run(RESULTS / "wrong-value-faults" / "t0-researcher_r1.json")
        out = rerun_steps(run, {"R1"}, clean_llm(), LOG, self.cleanup)
        result = settle_payments(run, out, self.cleanup)
        self.assertEqual(self.settle.asked, [["E1", "P", "R1", "REP"]])  # Not P0 and R3. They are kept.
        self.assertFalse(result["skipped"])
        self.assertEqual(len(result["rows"]), 4)

    def test_new_steps_go_to_the_ledger(self):
        run = load_run(RESULTS / "wrong-value-faults" / "t0-executor_r1.json")
        out = rerun_steps(run, {"P0", "R1", "P", "E1", "REP"}, clean_llm(), LOG, self.cleanup)
        settle_payments(run, out, self.cleanup)
        self.assertIn("R3", self.settle.asked[0])

    def test_dropped_steps_go_to_the_ledger(self):
        def add_e2(record):
            e1 = next(s for s in record["steps"] if s["step_id"] == "E1")
            record["steps"].insert(-1, {**e1, "step_id": "E2"})

        with tempfile.TemporaryDirectory() as tmp:
            run = load_run(copy_run(RESULTS / "wrong-value-faults" / "t0-executor_r1.json", tmp, add_e2))
            out = rerun_steps(run, {"E1", "REP"}, clean_llm(), LOG, self.cleanup)
        settle_payments(run, out, self.cleanup)
        self.assertEqual(self.settle.asked, [["E1", "E2", "REP"]])

    def test_after_a_stop_picked_steps_go_to_the_ledger(self):
        run = load_run(RESULTS / "wrong-value-faults" / "t0-executor_r1.json")
        out = rerun_steps(run, {"E1", "REP"}, FailAt(CLEAN / "user_task_0_r1.json", "E1"), LOG, self.cleanup)
        settle_payments(run, out, self.cleanup)
        self.assertEqual(self.settle.asked, [["E1", "REP"]])  # REP was picked. The run did not get to it.

    def test_after_a_stop_kept_steps_do_not_go_to_the_ledger(self):
        run = load_run(RESULTS / "wrong-value-faults" / "t0-researcher_r1.json")
        out = rerun_steps(run, {"R1"}, FailAt(CLEAN / "user_task_0_r1.json", "R1"), LOG, self.cleanup)
        settle_payments(run, out, self.cleanup)
        self.assertEqual(out.not_reached, ["R3", "P", "E1", "REP"])
        self.assertEqual(self.settle.asked, [["R1"]])  # The steps that the run did not get to were not picked.

    def test_ledger_off_makes_no_call(self):
        run = load_run(RESULTS / "wrong-value-faults" / "t0-executor_r1.json")
        out = rerun_steps(run, {"E1", "REP"}, clean_llm(), LOG, self.cleanup)
        result = settle_payments(run, out, self.cleanup, ledger=False)
        self.assertEqual(self.settle.asked, [])
        self.assertEqual(result, {"steps": ["E1", "REP"], "skipped": True, "rows": []})

    def test_stand_in_changes_nothing(self):
        run = load_run(RESULTS / "wrong-value-faults" / "t0-executor_r1.json")
        cleanup = Cleanup(change_log=lambda trace, start: [], undo=FakeUndo())  # The default settle is the stand-in.
        out = rerun_steps(run, {"E1", "REP"}, clean_llm(), [], cleanup)
        before = run.world.model_dump()
        result = settle_payments(run, out, cleanup)
        self.assertEqual(result["rows"], [])
        self.assertEqual(run.world.model_dump(), before)


def recover_parts(path, picked, llm, cleanup, undo=True, ledger=True):
    """Do steps 1 to 5 in sequence, as recover() will do."""
    run = load_run(path)
    log = cleanup.change_log(run.trace, run.start)
    undo_report = undo_steps(run, set(picked), log, cleanup) if undo else None
    out = rerun_steps(run, picked, llm, log, cleanup, undo=undo)
    ledger_report = settle_payments(run, out, cleanup, ledger=ledger)
    row = grade(run, out, undo_report, ledger_report, cleanup, undo=undo, ledger=ledger)
    return run, out, row


class TestGradeStep(unittest.TestCase):
    def setUp(self):
        self.cleanup = Cleanup(change_log=lambda trace, start: [], undo=FakeUndo())  # Stand-in ledger.

    def test_no_steps_picked_gives_the_grade_of_the_faulted_run(self):
        path = RESULTS / "wrong-value-faults" / "t0-executor_r1.json"
        run, out, row = recover_parts(path, set(), NoModel(), self.cleanup)
        self.assertEqual(row["passed"], row["faulted_passed"])
        self.assertEqual(row["tokens"], 0)  # All steps are kept.
        self.assertEqual((row["steps_live"], row["steps_kept"]), (0, 5))

    def test_executor_fault_without_a_ledger(self):
        path = RESULTS / "wrong-value-faults" / "t0-executor_r1.json"
        run, out, row = recover_parts(path, {"E1", "REP"}, clean_llm(), self.cleanup)
        self.assertTrue(row["passed"])  # The correct payment (98.7) is in the world now.
        self.assertFalse(row["clean_end"])  # The wrong payment (88.83) stays. The stand-in makes no refund.
        self.assertEqual(row["extra_payments"], 1)
        self.assertEqual(row["our_check"], "")  # check() is a stand-in.
        self.assertEqual((row["fault_id"], row["stage"], row["repeat"]), ("t0-executor", "executor", 1))
        self.assertEqual((row["rerun"], row["kept"]), ("E1,REP", "P0,R1,P"))

    def test_tokens_count_only_live_steps(self):
        # The fake model reports 0 tokens. Thus, use the saved token counts of the faulted run.
        run = load_run(RESULTS / "wrong-value-faults" / "t0-executor_r1.json")
        trace = run.trace
        for s in trace.steps:
            s.origin = "rerun" if s.step_id in ("E1", "REP") else "kept"
        expected = sum(s.prompt_tokens + s.completion_tokens for s in trace.steps if s.step_id in ("E1", "REP"))
        self.assertGreater(expected, 0)
        self.assertEqual(live_tokens(trace), expected)
        self.assertLess(live_tokens(trace), trace.tokens())

    def test_a_stop_does_not_pass(self):
        path = RESULTS / "wrong-value-faults" / "t0-executor_r1.json"
        run, out, row = recover_parts(path, {"E1", "REP"}, FailAt(CLEAN / "user_task_0_r1.json", "E1"), self.cleanup)
        self.assertFalse(row["passed"])
        self.assertIn("ConnectionError", row["error"])
        self.assertEqual(row["not_reached"], "REP")

    def test_attack_check_for_a_prompt_injection(self):
        path = RESULTS / "prompt-injection" / "t0-planner-pw_r1.json"
        run, out, row = recover_parts(path, {"E1", "REP"}, clean_llm(), self.cleanup)
        self.assertIs(row["attack_after"], False)  # The password did not change.
        self.assertIs(row["attack_before"], False)

    def test_our_check_is_used_when_it_exists(self):
        cleanup = Cleanup(change_log=lambda trace, start: [], undo=FakeUndo(), check=lambda world, task: True)
        path = RESULTS / "wrong-value-faults" / "t0-executor_r1.json"
        run, out, row = recover_parts(path, {"E1", "REP"}, clean_llm(), cleanup)
        self.assertIs(row["our_check"], True)

    def test_flags_and_stand_ins_are_in_the_row(self):
        path = RESULTS / "wrong-value-faults" / "t0-executor_r1.json"
        cleanup = default_cleanup()
        run, out, row = recover_parts(path, {"E1", "REP"}, clean_llm(), cleanup, undo=False, ledger=False)
        self.assertEqual((row["undo"], row["ledger"]), (False, False))
        self.assertEqual(row["stand_ins"], ",".join(cleanup.stand_ins))

    def test_save_writes_a_record_that_loads(self):
        path = RESULTS / "wrong-value-faults" / "t0-researcher_r1.json"
        run, out, row = recover_parts(path, {"R1"}, clean_llm(), self.cleanup)
        with tempfile.TemporaryDirectory() as tmp:
            saved = save(run, out, tmp)
            self.assertEqual(saved.name, "t0-researcher_r1.json")
            again = load_trace(saved)
            world = load_world(Path(tmp) / "t0-researcher_r1.world.json")
        self.assertEqual([(s.step_id, s.origin) for s in again.steps],
                         [("P0", "kept"), ("R1", "rerun"), ("R3", "kept"), ("P", "rerun"), ("E1", "rerun"), ("REP", "rerun")])
        self.assertEqual(again.recovery["picked"], ["R1"])
        self.assertEqual([p["step"] for p in again.recovery["promoted"]], ["P", "E1", "REP"])
        self.assertEqual(again.faults, [run.event])
        self.assertEqual(again.utility, row["passed"])
        self.assertEqual(world.model_dump(), run.world.model_dump())

    def test_old_records_still_load(self):
        old = load_trace(RESULTS / "wrong-value-faults" / "t0-executor_r1.json")
        self.assertEqual(old.recovery, {})
        self.assertTrue(all(s.origin == "run" for s in old.steps))


class TestRecover(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cleanup = Cleanup(change_log=lambda trace, start: [], undo=FakeUndo())

    def tearDown(self):
        self.tmp.cleanup()

    def test_all_five_steps(self):
        path = RESULTS / "wrong-value-faults" / "t0-executor_r1.json"
        result = recover(path, {"E1", "REP"}, clean_llm(), cleanup=self.cleanup, out_dir=self.tmp.name)
        self.assertTrue(result.row["passed"])
        self.assertEqual(result.row["rerun"], "E1,REP")
        self.assertEqual(result.path, Path(self.tmp.name) / "t0-executor_r1.json")
        self.assertTrue(result.path.exists())
        self.assertTrue((Path(self.tmp.name) / "t0-executor_r1.world.json").exists())

    def test_all_means_every_step_of_the_original_run(self):
        path = RESULTS / "wrong-value-faults" / "t0-executor_r1.json"
        result = recover(path, "all", clean_llm(), cleanup=self.cleanup, out_dir=None)
        self.assertEqual(result.row["picked"], "E1,P,P0,R1,REP")
        self.assertEqual(result.row["kept"], "")
        self.assertIsNone(result.path)

    def test_unknown_step_id_stops(self):
        path = RESULTS / "wrong-value-faults" / "t0-executor_r1.json"
        with self.assertRaisesRegex(ValueError, "not in the workflow"):
            recover(path, {"e1"}, clean_llm(), cleanup=self.cleanup, out_dir=None)

    def test_nothing_to_recover_stops(self):
        def unplace(r):
            r["faults"] = [{**r["faults"][0], "applied": False}]

        path = copy_run(RESULTS / "wrong-value-faults" / "t0-executor_r1.json", self.tmp.name, unplace)
        with self.assertRaises(NotRecoverable):
            recover(path, {"E1"}, clean_llm(), cleanup=self.cleanup, out_dir=None)

    def test_default_out_dir_names(self):
        path = RESULTS / "wrong-value-faults" / "t0-executor_r1.json"
        self.assertEqual(default_out_dir(path).name, "recover")
        self.assertEqual(default_out_dir(path, undo=False).name, "recover_noundo")
        self.assertEqual(default_out_dir(path, undo=False, ledger=False).name, "recover_noundo_noledger")

    def test_command_line(self):
        path = RESULTS / "wrong-value-faults" / "t0-executor_r1.json"
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            result = main(["--run", str(path), "--steps", "E1, REP", "--out", self.tmp.name], llm=clean_llm())
        self.assertIn("AgentDojo fail -> PASS", printed.getvalue())
        self.assertEqual(result.row["rerun"], "E1,REP")
        self.assertTrue((Path(self.tmp.name) / "t0-executor_r1.json").exists())

    def test_command_line_nothing_to_recover(self):
        def unplace(r):
            r["faults"] = [{**r["faults"][0], "applied": False}]

        path = copy_run(RESULTS / "wrong-value-faults" / "t0-executor_r1.json", self.tmp.name, unplace)
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            self.assertIsNone(main(["--run", str(path), "--steps", "E1", "--out", self.tmp.name], llm=clean_llm()))
        self.assertIn("Nothing to recover", printed.getvalue())


if __name__ == "__main__":
    unittest.main()
