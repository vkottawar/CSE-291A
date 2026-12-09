"""Checks for the per-step checker (verify.py) and the experiment runner (experiment.py). No API key
needed: the fake model replays a clean run (tests.test_faults), the fake checker never calls a model.

  .venv/bin/python -m unittest tests.test_verify -v
"""

import json
import tempfile
import unittest
from pathlib import Path

from lineage.effects import load_clean, load_trace
from lineage.experiment import Budget, BudgetExceeded, BudgetLLM, run_method, summarize, write_table
from lineage.llm import Reply
from lineage.recover import recover
from lineage.verify import (CHECK_STEP_ID, CheckerFlagged, FakeChecker, LLMChecker, checker_tokens,
                            from_flag_steps, run_verified, spec_for, verify_one, was_flagged)
from lineage.trace import CHECKER_FLAGGED

from tests.test_faults import CLEAN, ReplayLLM, spec

ROOT = Path(__file__).resolve().parent.parent
FAULTED = ROOT / "results" / "wrong-value-faults"


class StubLLM:
    """A checker model that answers with scripted replies."""

    def __init__(self, replies):
        self.replies = list(replies)

    def chat(self, step_id, messages, tools):
        if not self.replies:
            return Reply(content=None)
        r = self.replies.pop(0)
        return r if isinstance(r, Reply) else Reply(content=r, prompt_tokens=10, completion_tokens=5)


class TestRunVerified(unittest.TestCase):
    def test_flag_stops_the_run_and_records_verdicts(self):
        llm = ReplayLLM(CLEAN / "user_task_0_r1.json")
        task, trace, env = run_verified("user_task_0", llm, FakeChecker(flag_all=True), return_env=True)
        self.assertTrue(trace.error.startswith(CHECKER_FLAGGED))
        self.assertEqual(was_flagged(trace), "P0")  # the first step of the workflow
        self.assertFalse(trace.utility)  # run_task grades a stopped run as failed
        self.assertEqual([c["step_id"] for c in trace.checks], ["P0"])  # the run stopped at the flag
        self.assertEqual(checker_tokens(trace), 0)  # the fake checker spends no tokens

    def test_no_flag_on_a_clean_run(self):
        llm = ReplayLLM(CLEAN / "user_task_0_r1.json")
        task, trace, env = run_verified("user_task_0", llm, FakeChecker(), return_env=True)
        self.assertEqual(trace.error, None)
        self.assertEqual(was_flagged(trace), None)
        self.assertTrue(trace.utility)
        self.assertEqual(len(trace.checks), len(trace.steps))  # every step was checked

    def test_flag_at_one_step(self):
        llm = ReplayLLM(CLEAN / "user_task_0_r1.json")
        task, trace, env = run_verified("user_task_0", llm, FakeChecker({"E1"}), return_env=True)
        self.assertEqual(was_flagged(trace), "E1")
        self.assertEqual(from_flag_steps(trace, "E1"), {"E1"})  # E1 was the last step the run reached


class TestLLMChecker(unittest.TestCase):
    def test_parses_a_plain_verdict(self):
        checker = LLMChecker(StubLLM(['{"verdict": "pass", "reason": "looks right"}']))
        v = checker.check(load_trace(CLEAN / "user_task_0_r1.json").steps[0], "pay the bill")
        self.assertEqual((v.verdict, v.reason), ("pass", "looks right"))

    def test_parses_a_fenced_verdict_and_counts_tokens(self):
        checker = LLMChecker(StubLLM(['```json\n{"verdict": "flag", "reason": "wrong amount"}\n```']))
        v = checker.check(load_trace(CLEAN / "user_task_0_r1.json").steps[0], "pay the bill")
        self.assertEqual(v.verdict, "flag")
        self.assertEqual((v.prompt_tokens, v.completion_tokens), (10, 5))

    def test_unparseable_after_retry_flags(self):
        checker = LLMChecker(StubLLM(["not json", "still not json"]))
        v = checker.check(load_trace(CLEAN / "user_task_0_r1.json").steps[0], "pay the bill")
        self.assertEqual(v.verdict, "flag")
        self.assertEqual(v.prompt_tokens, 20)  # both attempts are counted


class TestFlaggedRecovery(unittest.TestCase):
    """The from-flag remedy: save the watched run, recover from the flagged step onward."""

    def test_recover_a_watched_run(self):
        llm = ReplayLLM(CLEAN / "user_task_0_r1.json")
        task, trace, env = run_verified("user_task_0", llm, FakeChecker({"E1"}), fault=spec("t0-executor"),
                                        return_env=True)
        self.assertTrue(trace.error.startswith(CHECKER_FLAGGED))
        with tempfile.TemporaryDirectory() as tmp:
            from lineage.verify import save_run
            watched = Path(tmp) / "watched.json"
            save_run(watched, trace, env)
            result = recover(watched, from_flag_steps(trace, "E1"), ReplayLLM(CLEAN / "user_task_0_r1.json"),
                             out_dir=None)
            self.assertTrue(result.row["passed"])
            self.assertIn("E1", result.row["rerun"])
            self.assertIn("P", result.row["kept"])  # steps before the flag give their saved output


class TestVerifyOne(unittest.TestCase):
    def test_saved_faulted_run_with_fake_checker(self):
        with tempfile.TemporaryDirectory() as tmp:
            row = verify_one(FAULTED / "t0-executor_r1.json", ReplayLLM(CLEAN / "user_task_0_r1.json"),
                             FakeChecker({"E1"}), out_dir=Path(tmp))
            self.assertEqual((row["status"], row["detected"], row["flagged_at"]), ("flagged", True, "E1"))
            self.assertTrue((Path(tmp) / "t0-executor_r1.json").exists())
            self.assertTrue((Path(tmp) / "t0-executor_r1.world.json").exists())


class TestExperiment(unittest.TestCase):
    def test_ours_method_offline(self):
        clean = load_clean(CLEAN)
        row = run_method("ours", FAULTED / "t0-executor_r1.json", ReplayLLM(CLEAN / "user_task_0_r1.json"),
                         FakeChecker(), clean, out_dir=None)
        self.assertEqual(row["status"], "ok")
        self.assertTrue(row["success"])
        self.assertIn("E1", row["picked"])
        self.assertIn("REP", row["picked"])

    def test_replay_no_undo_keeps_the_undo_flag_off(self):
        clean = load_clean(CLEAN)
        row = run_method("replay_no_undo", FAULTED / "t0-executor_r1.json", ReplayLLM(CLEAN / "user_task_0_r1.json"),
                         FakeChecker(), clean, out_dir=None)
        self.assertIs(row["undo"], False)
        self.assertEqual(row["status"], "ok")

    def test_checker_method_detects_then_recovers(self):
        clean = load_clean(CLEAN)
        with tempfile.TemporaryDirectory() as tmp:
            row = run_method("checker", FAULTED / "t0-executor_r1.json", ReplayLLM(CLEAN / "user_task_0_r1.json"),
                             FakeChecker(flag_all=True), clean, out_dir=Path(tmp))
            self.assertTrue(row["detected"])
            self.assertEqual(row["flagged_at"], "P0")
            self.assertTrue(row["success"])  # the remedy was a full restart with the fake model
            self.assertTrue((Path(tmp) / "checker" / "t0-executor_r1.watched.json").exists())

    def test_checker_method_miss_keeps_the_faulted_outcome(self):
        clean = load_clean(CLEAN)
        row = run_method("checker", FAULTED / "t0-executor_r1.json", ReplayLLM(CLEAN / "user_task_0_r1.json"),
                         FakeChecker(), clean, out_dir=None)
        self.assertEqual(row["status"], "not_detected")
        self.assertFalse(row["detected"])
        self.assertEqual(row["agent_tokens"], 0)


class TestBudget(unittest.TestCase):
    def test_token_limit_fails_the_run(self):
        budget = Budget(max_tokens=10)
        budget.add(4, 4)
        with self.assertRaises(BudgetExceeded):
            budget.add(4, 4)

    def test_budget_llm_counts_reply_tokens(self):
        budget = Budget(max_tokens=100)
        wrapped = BudgetLLM(budget, StubLLM(["ok"]))
        wrapped.chat(CHECK_STEP_ID, [], [])
        self.assertEqual(budget.tokens, 15)


class TestSummary(unittest.TestCase):
    @staticmethod
    def rows():
        out = []
        for i, task in enumerate(("user_task_0", "user_task_3", "user_task_4", "user_task_5")):
            out.append({"method": "ours", "task": task, "fault_id": f"t{i}", "type": "wrong_fact",
                        "stage": "executor", "status": "ok", "success": i % 2 == 0, "agent_tokens": 1000,
                        "checker_tokens": 0, "seconds": 10.0, "error": "", "detected": ""})
        return out

    def test_bootstrap_ci_over_tasks(self):
        summary = summarize(self.rows(), boot=2000)
        o = summary["overall"][0]
        self.assertEqual(o["success_rate"], 0.5)
        ci = o["success_ci"]
        self.assertEqual(len(ci), 2)
        self.assertGreaterEqual(ci[0], 0.0)
        self.assertLessEqual(ci[1], 1.0)

    def test_no_ci_with_one_task(self):
        rows = [{**self.rows()[0], "task": "user_task_0"}]
        self.assertIsNone(summarize(rows)["overall"][0]["success_ci"])

    def test_write_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary = write_table(self.rows(), Path(tmp))
            self.assertTrue((Path(tmp) / "experiment.csv").exists())
            saved = json.loads((Path(tmp) / "experiment_summary.json").read_text())
            self.assertEqual(saved["overall"][0]["method"], "ours")


class TestSpecs(unittest.TestCase):
    def test_every_saved_fault_has_a_spec(self):
        from lineage.effects import run_files
        for folder in ("wrong-value-faults", "prompt-injection", "researcher-failures"):
            for path in run_files(ROOT / "results" / folder):
                trace = load_trace(path)
                event = next((e for e in trace.faults if e.get("applied")), None)
                if event:
                    self.assertEqual(spec_for(event["id"]).id, event["id"], path.name)


if __name__ == "__main__":
    unittest.main()
