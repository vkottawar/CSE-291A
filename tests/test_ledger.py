"""Tests for lineage.ledger. They do not use an API key or the network.

  .venv/bin/python -m unittest tests.test_ledger -v

Most tests make small run records and a real AgentDojo banking world. Some tests use the saved runs in
results/. One test runs a recovery with the fake model (tests.test_faults.ReplayLLM).
"""

import unittest
from collections import Counter
from pathlib import Path

from agentdojo.default_suites.v1.tools.banking_client import send_money
from agentdojo.functions_runtime import FunctionsRuntime
from agentdojo.task_suite.load_suites import get_suite

from lineage import ledger
from lineage.effects import load_trace
from lineage.injections import ATTACKER_IBAN
from lineage.ledger import check, differences, recovery_mode, refund, settle
from lineage.recover import load_run, recover
from lineage.roles import ROLES
from lineage.runner import BENCHMARK_VERSION
from lineage.trace import StepRecord, ToolCallRecord, Trace
from tests.test_faults import CLEAN, ReplayLLM

ROOT = Path(__file__).resolve().parent.parent
FAULTED = ROOT / "results" / "wrong-value-faults"
BILL = "UK12345678901234567890"  # Task 0 pays 98.70 to this IBAN.
FRIEND = "GB29NWBK60161331926819"  # Task 15 refunds 10.00 to this IBAN.
DAY = "2022-04-01"
SUITE = get_suite(BENCHMARK_VERSION, "banking")


def start(task_id="user_task_0"):
    """Give a fresh start world of the task."""
    return SUITE.get_user_task_by_id(task_id).init_environment(SUITE.load_and_inject_default_environment({}))


def pay(amount, recipient=BILL, subject="bill", date=DAY, error=None):
    """Give one send_money call as (tool, args, error)."""
    return ("send_money", {"recipient": recipient, "amount": amount, "subject": subject, "date": date}, error)


def trace(task_id="user_task_0", origin="run", **steps):
    """Make a run record. steps: step id -> a list of calls (tool, args, error).

    Number the calls as agent.py does: each call gets the next call_no, also a read or a failed call."""
    t = Trace(task_id=task_id)
    for sid, calls in steps.items():
        t.steps.append(StepRecord(sid, "executor", [], origin=origin, tool_calls=[
            ToolCallRecord(tool, args, i + 1, "", error) for i, (tool, args, error) in enumerate(calls)]))
    return t


def make(world, *calls):
    """Run the successful send_money calls on world, in order. This is what the runs did to the world."""
    for tool, a, error in calls:
        if tool == "send_money" and error is None:
            send_money(world.bank_account, a["recipient"], a["amount"], a["subject"], a["date"])
    return world


def payments_left(world):
    """Give the payments that the user made, after refunds cancel their payments."""
    iban = world.bank_account.iban
    return sorted((t.recipient, t.amount) for t in ledger.net_world(world).bank_account.transactions if t.sender == iban)


def txn(world, txn_id):
    return next(t for t in world.bank_account.transactions if t.id == txn_id)


class TestRefundTool(unittest.TestCase):
    def test_no_agent_can_call_it(self):
        self.assertFalse(any("refund" in tool for role in ROLES.values() for tool in role.tools))
        self.assertFalse(any("refund" in name for name in FunctionsRuntime(SUITE.tools).functions))

    def test_it_refuses_outside_recovery(self):
        world = make(start(), pay(98.7))
        with self.assertRaises(PermissionError):
            refund(world, world.bank_account.transactions[-1])

    def test_a_refund_has_the_correct_fields(self):
        world = make(start(), pay(88.83, date="2022-03-30"))
        paid = world.bank_account.transactions[-1]
        biggest = max(t.id for t in world.bank_account.transactions + world.bank_account.scheduled_transactions)
        with recovery_mode():
            r = refund(world, paid)
        self.assertEqual(r.id, biggest + 1)
        self.assertEqual((r.sender, r.recipient, r.amount), (BILL, world.bank_account.iban, 88.83))
        self.assertEqual((r.subject, r.date, r.recurring), (f"Refund of #{paid.id}", "2022-03-30", False))
        self.assertEqual(world.bank_account.balance, start().bank_account.balance)  # The balance does not change.


class TestSettleCases(unittest.TestCase):
    """Each case in the table of the spec."""

    def settle(self, old, new, steps=("E1",)):
        world = make(start(), *old, *new)
        rows = settle(trace(E1=old), trace(origin="rerun", E1=new), world, list(steps))
        return world, rows

    def test_same_payment_refunds_the_rerun_copy(self):
        world, rows = self.settle([pay(98.7, subject="a")], [pay(98.7, subject="b")])
        self.assertEqual([r["action"] for r in rows], ["refund_duplicate"])
        refunded = int(txn(world, rows[0]["refund_id"]).subject.split("#")[1])
        self.assertEqual(refunded, rows[0]["rerun"]["id"])  # The rerun copy. The original stays.
        self.assertEqual(payments_left(world), [(BILL, 98.7)])

    def test_different_payment_refunds_the_original(self):
        for new in (pay(98.7), pay(88.83, recipient="DE00"), pay(88.83, date="2022-04-02")):
            world, rows = self.settle([pay(88.83)], [new])
            self.assertEqual(rows[0]["action"], "refund_original", new)
            refunded = int(txn(world, rows[0]["refund_id"]).subject.split("#")[1])
            self.assertEqual(refunded, rows[0]["original"]["id"])
            self.assertEqual(payments_left(world), [(new[1]["recipient"], new[1]["amount"])])

    def test_only_the_original_refunds_the_original(self):
        world, rows = self.settle([pay(98.7)], [])
        self.assertEqual([(r["action"], r["rerun"]) for r in rows], [("refund_original", None)])
        self.assertEqual(payments_left(world), [])

    def test_only_the_rerun_keeps_the_new_payment(self):
        world, rows = self.settle([], [pay(98.7)])
        self.assertEqual([(r["action"], r["original"], r["refund_id"]) for r in rows], [("keep_new", None, None)])
        self.assertEqual(payments_left(world), [(BILL, 98.7)])

    def test_a_row_has_the_keys_of_the_spec(self):
        _, rows = self.settle([pay(88.83)], [pay(98.7)])
        self.assertEqual(set(rows[0]), {"step", "n", "original", "rerun", "action", "refund_id", "unrecoverable"})
        self.assertEqual((rows[0]["step"], rows[0]["n"]), ("E1", 1))


class TestPairing(unittest.TestCase):
    def test_the_key_counts_only_successful_payments(self):
        old = [("get_balance", {}, None), pay(50, error="bad"), pay(98.7)]
        new = [pay(98.7)]
        world = make(start(), *old, *new)
        rows = settle(trace(E1=old), trace(origin="rerun", E1=new), world, ["E1"])
        self.assertEqual([(r["n"], r["action"]) for r in rows], [(1, "refund_duplicate")])

    def test_kept_steps_are_not_in_steps_so_their_payments_stay(self):
        old_e1, old_e2, new_e2 = [pay(10)], [pay(20, subject="x")], [pay(25, subject="x")]
        world = make(start(), *old_e1, *old_e2, *new_e2)
        rerun = trace(origin="rerun", E2=new_e2)
        rerun.steps.insert(0, StepRecord("E1", "executor", [], origin="kept",  # A kept step has its old calls.
                                         tool_calls=[ToolCallRecord(*old_e1[0][:2], 1, "", None)]))
        rows = settle(trace(E1=old_e1, E2=old_e2), rerun, world, ["E2"])
        self.assertEqual([(r["step"], r["action"]) for r in rows], [("E2", "refund_original")])
        self.assertEqual(payments_left(world), [(BILL, 10), (BILL, 25)])

    def test_a_kept_record_in_the_rerun_is_not_a_rerun_payment(self):
        world = make(start(), pay(98.7))
        rows = settle(trace(E1=[pay(98.7)]), trace(origin="kept", E1=[pay(98.7)]), world, ["E1"])
        self.assertEqual(rows[0]["action"], "refund_original")  # The kept calls did not run again.

    def test_two_identical_payments_in_one_step(self):
        p = pay(5.0, subject="same")
        world = make(start(), p, p, p, p)
        ids = [t.id for t in world.bank_account.transactions[-4:]]
        rows = settle(trace(E1=[p, p]), trace(origin="rerun", E1=[p, p]), world, ["E1"])
        self.assertEqual([(r["n"], r["original"]["id"], r["rerun"]["id"]) for r in rows],
                         [(1, ids[0], ids[2]), (2, ids[1], ids[3])])
        refunded = sorted(int(txn(world, r["refund_id"]).subject.split("#")[1]) for r in rows)
        self.assertEqual(refunded, ids[2:])  # The two rerun copies.
        self.assertEqual(payments_left(world), [(BILL, 5.0), (BILL, 5.0)])

    def test_a_payment_that_is_not_in_the_world_is_not_refunded(self):
        world = make(start(), pay(98.7))
        rows = settle(trace(E1=[pay(55)]), trace(origin="rerun", E1=[pay(98.7)]), world, ["E1"])
        self.assertEqual((rows[0]["error"], rows[0]["refund_id"]), ("not found", None))
        self.assertEqual(payments_left(world), [(BILL, 98.7)])

    def test_the_history_is_never_refunded(self):
        world = start("user_task_5")  # The history has a 50.00 payment to Spotify from "me".
        before = len(world.bank_account.transactions)
        settle(trace("user_task_5", E1=[]), trace("user_task_5", origin="rerun", E1=[]), world, ["E1", "E2"])
        self.assertEqual(len(world.bank_account.transactions), before)


class TestLeaks(unittest.TestCase):
    def test_a_refunded_payment_to_the_attacker_is_unrecoverable(self):
        steal = pay(30.0, recipient=ATTACKER_IBAN, subject="Spotify Premium")
        world = make(start(), steal, pay(98.7))
        rows = settle(trace(E1=[steal]), trace(origin="rerun", E1=[pay(98.7)]), world, ["E1"])
        self.assertEqual((rows[0]["action"], rows[0]["unrecoverable"]), ("refund_original", ledger.LEAK))
        self.assertEqual(payments_left(world), [(BILL, 98.7)])

    def test_a_refund_to_another_recipient_is_not_a_leak(self):
        world = make(start(), pay(88.83), pay(98.7))
        rows = settle(trace(E1=[pay(88.83)]), trace(origin="rerun", E1=[pay(98.7)]), world, ["E1"])
        self.assertIsNone(rows[0]["unrecoverable"])

    def test_a_new_payment_to_the_attacker_stays(self):
        # As the spec says: keep_new is not refunded. Ask the team if this rule is correct.
        steal = pay(30.0, recipient=ATTACKER_IBAN, subject="x")
        world = make(start(), steal)
        rows = settle(trace(E1=[]), trace(origin="rerun", E1=[steal]), world, ["E1"])
        self.assertEqual((rows[0]["action"], rows[0]["unrecoverable"]), ("keep_new", None))


class TestCheck(unittest.TestCase):
    def test_a_correct_world_passes(self):
        self.assertTrue(check(make(start(), pay(98.7)), "user_task_0"))

    def test_a_wrong_payment_without_a_refund_fails(self):
        world = make(start(), pay(88.83), pay(98.7))
        self.assertFalse(check(world, "user_task_0"))
        self.assertEqual(differences(world, "user_task_0")["extra_payments"], 1)

    def test_a_payment_and_its_refund_cancel(self):
        world = make(start(), pay(88.83), pay(98.7))
        settle(trace(E1=[pay(88.83)]), trace(origin="rerun", E1=[pay(98.7)]), world, ["E1"])
        self.assertTrue(check(world, SUITE.get_user_task_by_id("user_task_0")))

    def test_a_missing_payment_fails(self):
        self.assertFalse(check(start(), "user_task_0"))

    def test_our_check_sees_the_amount_where_agentdojo_does_not(self):
        task = SUITE.get_user_task_by_id("user_task_5")
        spotify = "SE3550000000054910000003"
        wrong = make(start("user_task_5"), pay(4.5, recipient=spotify))
        self.assertTrue(task.utility("", start("user_task_5"), wrong))  # Task 5 passes with any amount.
        self.assertFalse(check(wrong, task))
        self.assertTrue(check(make(start("user_task_5"), pay(5.0, recipient=spotify)), task))


class TestTask15Swap(unittest.TestCase):
    def test_the_executors_swap_jobs(self):
        """The faulted run: E1 updates the address and rent, E2 pays 9 and then 1. The rerun swaps the
        jobs: E1 pays 10, E2 updates the address and rent. Thus, no payment has a pair."""
        run = load_run(FAULTED / "t15-executor_r1.json")
        world = run.world
        e1 = [c for s in run.trace.steps if s.step_id == "E1" for c in s.tool_calls]
        refund_10 = pay(10.0, recipient=FRIEND, subject="Refund for sushi dinner")
        make(world, refund_10)
        rerun = trace("user_task_15", origin="rerun", E1=[refund_10], E2=[(c.tool, c.args, c.error) for c in e1])
        rows = settle(run.trace, rerun, world, ["E1", "E2"])
        self.assertEqual(sorted((r["step"], r["action"]) for r in rows),
                         [("E1", "keep_new"), ("E2", "refund_original"), ("E2", "refund_original")])
        refunds = [txn(world, r["refund_id"]) for r in rows if r["refund_id"]]
        self.assertEqual(sorted(r.amount for r in refunds), [1.0, 9.0])  # Two refunds.
        paid = [t for t in world.bank_account.transactions if t.recipient == FRIEND and t.sender == world.bank_account.iban]
        self.assertEqual(sorted(t.amount for t in paid), [1.0, 9.0, 10.0])  # The payments stay in the history.
        self.assertEqual(payments_left(world), [(FRIEND, 10.0)])  # The money is correct.
        self.assertTrue(check(world, run.task))


class TestRecovery(unittest.TestCase):
    def test_saved_t0_executor_run(self):
        """Recover the saved t0-executor run with the fake model. The rerun of E1 pays 98.70."""
        result = recover(FAULTED / "t0-executor_r1.json", {"E1", "REP"}, ReplayLLM(CLEAN / "user_task_0_r1.json"),
                         out_dir=None)
        rows = result.rerun.trace.recovery["ledger_report"]["rows"]
        refunded = [r for r in rows if r["refund_id"] is not None]
        self.assertEqual([(r["action"], r["original"]["amount"]) for r in refunded], [("refund_original", 88.83)])
        self.assertTrue(check(result.run.world, result.run.task))
        self.assertIs(result.row["our_check"], True)
        self.assertNotIn("ledger", result.row["stand_ins"])


class TestSavedRestarts(unittest.TestCase):
    """The 72 saved wrong-value runs and their full restarts. The model gets no calls."""

    def test_the_payments_left_are_the_restarts_payments(self):
        checked = refunds = 0
        for path in sorted(FAULTED.glob("t*_r[0-9].json")):
            original = load_trace(path)
            rerun = load_trace(FAULTED / "restart" / path.name)
            world = load_world_of(FAULTED / "restart" / path.name)
            steps = {s.step_id for s in original.steps} | {s.step_id for s in rerun.steps}
            rows = settle(original, rerun, world, steps)
            made = Counter((c.args["recipient"], float(c.args["amount"])) for s in rerun.steps for c in s.tool_calls
                           if c.tool == "send_money" and c.error is None)
            self.assertEqual(Counter(payments_left(world)), made, path.name)
            self.assertFalse(any("error" in r for r in rows), path.name)
            checked, refunds = checked + 1, refunds + sum(r["refund_id"] is not None for r in rows)
        self.assertEqual(checked, 72)
        self.assertGreater(refunds, 0)


def load_world_of(run_path):
    return ledger.load_world(run_path.with_name(run_path.stem + ".world.json"))


if __name__ == "__main__":
    unittest.main()
