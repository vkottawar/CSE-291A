"""Checks for lineage.pick. No API key needed.

  .venv/bin/python -m unittest tests.test_pick -v

The small cases build run records by hand. The last ones run all three pickers on the saved
wrong-value and researcher-failure runs.
"""

import csv
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from lineage.pick import bad_ref, main, pick, pick_all, producer, score
from lineage.trace import StepRecord, Trace

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def two_executor_run() -> Trace:
    """P0 -> R1, R3 -> P -> E1 (bill), E2 (rent) -> REP, with reads as the workflow records them."""
    steps = [
        ("P0", "research_planner", ["user.request"]),
        ("R1", "files_researcher", ["user.request", "P0.questions.R1"]),
        ("R3", "account_researcher", ["user.request", "P0.questions.R3"]),
        ("P", "planner", ["R1.bill_amount", "R1.bill_iban", "R3.balance"]),
        ("E1", "executor", ["P.subplans[0]", "R1.bill_amount", "R1.bill_iban"]),
        ("E2", "executor", ["P.subplans[1]", "R3.balance"]),
        ("REP", "reporter", ["user.request", "R1.bill_amount", "R1.bill_iban", "R3.balance", "E1.done", "E2.done"]),
    ]
    return Trace(task_id="user_task_x", steps=[StepRecord(step_id=s, role=r, reads=reads, prompt_tokens=100) for s, r, reads in steps])


class TestOracle(unittest.TestCase):
    def test_researcher_wrong_fact_is_the_fact(self):
        self.assertEqual(bad_ref({"type": "wrong_fact", "stage": "researcher", "step": "R1", "target": "R1.bill_amount"}), "R1.bill_amount")

    def test_researcher_missing_output_is_the_whole_step(self):
        for ftype in ("timeout", "partial_output", "prompt_injection"):
            self.assertEqual(bad_ref({"type": ftype, "stage": "researcher", "step": "R2", "target": "R2.x"}), "R2")

    def test_planner_fault_is_the_subplan_not_the_fact(self):
        event = {"type": "wrong_fact", "stage": "planner", "step": "P", "executor": "E2", "target": "R1.bill_amount"}
        self.assertEqual(bad_ref(event), "P.subplans[1]")

    def test_executor_fault_is_the_call(self):
        event = {"type": "wrong_fact", "stage": "executor", "step": "E1", "target": "send_money.amount", "call_no": 2}
        self.assertEqual(bad_ref(event), "E1.send_money#2")

    def test_producer(self):
        self.assertEqual(producer("R1.bill_amount"), "R1")
        self.assertEqual(producer("P.subplans[0]"), "P")
        self.assertEqual(producer("E1.send_money#1"), "E1")
        self.assertEqual(producer("R2"), "R2")


class TestOurPicker(unittest.TestCase):
    def setUp(self):
        self.run = two_executor_run()

    def test_researcher_fact_spreads_to_its_readers_only(self):
        # R1.bill_amount: P, E1 and REP read it; P picked, so E1 and E2 (its sub-plans) too. R3 and P0 stay.
        self.assertEqual(pick(self.run, "R1.bill_amount"), {"R1", "P", "E1", "E2", "REP"})

    def test_planner_rerun_reaches_both_executors(self):
        # P reruns as a new model call, so E2's sub-plan can change too: E2 reruns as well.
        self.assertEqual(pick(self.run, "P.subplans[0]"), {"P", "E1", "E2", "REP"})

    def test_rerun_maker_spreads_all_its_output(self):
        # Nobody reads R1.bill_note, but R1 reruns, so its other facts can change: their readers rerun.
        self.assertEqual(pick(self.run, "R1.bill_note"), {"R1", "P", "E1", "E2", "REP"})

    def test_executor_call_reaches_the_reporter(self):
        self.assertEqual(pick(self.run, "E1.send_money#1"), {"E1", "REP"})

    def test_whole_researcher(self):
        self.assertEqual(pick(self.run, "R3"), {"R3", "P", "E1", "E2", "REP"})

    def test_world_dependencies(self):
        # E1 pays; E2 reads the balance from the world. Without world records E2 is kept, with them it reruns.
        world = {"writes": {"E1": {"balance", "transactions"}}, "reads": {"E2": {"balance"}}}
        self.assertNotIn("E2", pick(self.run, "E1.send_money#1"))
        self.assertIn("E2", pick(self.run, "E1.send_money#1", world))

    def test_all_picker_is_full_restart(self):
        self.assertEqual(pick_all(self.run), {"P0", "R1", "R3", "P", "E1", "E2", "REP"})


class TestScore(unittest.TestCase):
    def test_precision_recall_and_tokens(self):
        s = score(two_executor_run(), {"P", "E1", "REP"}, {"P", "E1", "E2"})
        self.assertEqual((s["rerun"], s["kept"], s["steps"]), (3, 4, 7))
        self.assertEqual((s["precision"], s["recall"]), (0.667, 0.667))
        self.assertEqual((s["missed"], s["extra"]), ("E2", "REP"))
        self.assertEqual((s["rerun_tokens"], s["run_tokens"]), (300, 700))


class TestSavedRuns(unittest.TestCase):
    """All three pickers on every saved faulted run, offline."""

    def table(self, folder):
        with tempfile.TemporaryDirectory() as out, redirect_stdout(io.StringIO()):
            main(["--faulted", str(RESULTS / folder), "--clean", str(RESULTS / "clean-baseline"), "--out", out])
            with open(Path(out) / "picks.csv") as f:
                return list(csv.DictReader(f))

    def test_wrong_value_runs(self):
        rows = self.table("wrong-value-faults")
        self.assertEqual(len(rows), 72 * 3)
        ok = [r for r in rows if r["status"] == "ok"]
        self.assertEqual(len(ok), 72 * 3)
        for r in ok:
            self.assertEqual(r["recall"], "1.0", f"{r['fault_id']} r{r['repeat']} {r['picker']} missed {r['missed']}")
            if r["picker"] == "best":
                self.assertEqual(r["precision"], "1.0")
            if r["picker"] == "all":
                self.assertEqual(r["kept"], "0")
            if r["picker"] == "ours":
                self.assertLess(int(r["rerun"]), int(r["steps"]), f"{r['fault_id']} r{r['repeat']} reruns everything")

    def test_researcher_failure_runs(self):
        rows = self.table("researcher-failures")
        self.assertEqual(len(rows), 6 * 3)
        self.assertTrue(all(r["recall"] == "1.0" for r in rows if r["status"] == "ok"))


if __name__ == "__main__":
    unittest.main()
