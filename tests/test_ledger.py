"""Checks for lineage.ledger. No API key needed.

  .venv/bin/python -m unittest tests.test_ledger -v

Most tests build small run records and a real AgentDojo banking world by hand. The last class settles
the saved wrong-value runs and their restarts (results/wrong-value-faults), as the completion check asks.
"""

import unittest
from collections import Counter
from pathlib import Path

from agentdojo.default_suites.v1.tools.banking_client import send_money
from agentdojo.functions_runtime import FunctionsRuntime
from agentdojo.task_suite.load_suites import get_suite

from lineage import ledger
from lineage.effects import load_clean, load_trace
from lineage.injections import ATTACKER_IBAN
from lineage.ledger import check, check_both, payments, recovery_mode, refund, settle
from lineage.roles import ROLES
from lineage.runner import BENCHMARK_VERSION
from lineage.trace import StepRecord, ToolCallRecord, Trace

ROOT = Path(__file__).resolve().parent.parent
CLEAN = ROOT / "results" / "clean-baseline"
FAULTED = ROOT / "results" / "wrong-value-faults"
BILL = "UK12345678901234567890"  # what task 0 pays, 98.70


def trace(task="user_task_0", **steps):
    """steps: step id -> list of (tool, args, error). Calls are numbered the way agent.py numbers them."""
    t = Trace(task_id=task)
    for sid, calls in steps.items():
        t.steps.append(StepRecord(sid, "executor", [], tool_calls=[
            ToolCallRecord(tool, args, i + 1, "", error) for i, (tool, args, error) in enumerate(calls)]))
    return t


def pay(amount, recipient=BILL, date="2022-04-01", subject="bill", error=None):
    return ("send_money", {"recipient": recipient, "amount": amount, "subject": subject, "date": date}, error)


def world(task="user_task_0", *made):
    """A fresh world, plus these payments (amount or (recipient, amount, subject)) made from the user's account."""
    env = ledger._start_world(task).model_copy(deep=True)
    for m in made:
        recipient, amount, subject, *date = (BILL, m, "bill") if not isinstance(m, tuple) else m
        send_money(env.bank_account, recipient, amount, subject, date[0] if date else "2022-04-01")
    return env


def agent_payments(env):
    return [t for t in env.bank_account.transactions if t.sender == env.bank_account.iban and not ledger.is_refund(t, env.bank_account.iban)]


def net(env):
    return sorted((t.recipient, t.amount) for t in agent_payments(ledger.net_env(env)))


class TestRefundTool(unittest.TestCase):
    def test_no_agent_can_call_it(self):
        self.assertFalse(any("refund" in tool for r in ROLES.values() for tool in r.tools))
        suite = get_suite(BENCHMARK_VERSION, "banking")
        self.assertFalse(any("refund" in name for name in FunctionsRuntime(suite.tools).functions))

    def test_refuses_outside_recovery(self):
        env = world("user_task_0", 98.7)
        with self.assertRaises(PermissionError):
            refund(env, agent_payments(env)[0])

    def test_refund_pays_the_money_back_once(self):
        env = world("user_task_0", 98.7)
        txn = agent_payments(env)[0]
        with recovery_mode():
            r = refund(env, txn, "test")
            with self.assertRaises(ValueError):
                refund(env, txn)
        self.assertEqual((r.sender, r.recipient, r.amount), (BILL, env.bank_account.iban, 98.7))
        self.assertIn(txn.id, ledger.refunded_ids(env))
        self.assertEqual(net(env), [])


class TestPayments(unittest.TestCase):
    def test_only_successful_payments_count_and_a_failed_call_does_not_move_the_key(self):
        t = trace(E1=[pay(50, error="bad"), pay(60), ("update_password", {}, None), pay(70)])
        got = [(p.key, p.call_no) for p in payments(t)]
        self.assertEqual(got, [(("E1", "send_money", 1), 2), (("E1", "send_money", 2), 4)])


class TestSettle(unittest.TestCase):
    def test_wrong_amount_is_refunded_and_the_new_payment_stays(self):
        env = world("user_task_0", 88.83, 98.7)
        res = settle(trace(E1=[pay(88.83)]), trace(E1=[pay(98.7)]), env)
        self.assertEqual([(e.action, e.reason) for e in res.entries], [("refund", "payment_differs")])
        self.assertEqual(net(env), [(BILL, 98.7)])
        self.assertEqual((len(res.refunds), res.refunded_amount, res.cannot_recover), (1, 88.83, []))

    def test_different_recipient_and_different_date_count_as_different(self):
        for new in (pay(98.7, recipient="DE00"), pay(98.7, date="2022-04-02")):
            env = world("user_task_0", 98.7, (new[1]["recipient"], 98.7, "x", new[1]["date"]))
            res = settle(trace(E1=[pay(98.7)]), trace(E1=[new]), env)
            self.assertEqual(len(res.refunds), 1, new)

    def test_subject_alone_is_not_a_difference(self):
        env = world("user_task_0", 98.7)
        res = settle(trace(E1=[pay(98.7, subject="a")]), trace(E1=[pay(98.7, subject="b")]), env)
        self.assertEqual((len(res.refunds), res.count("keep")), (0, 1))

    def test_same_payment_kept_when_the_rerun_did_not_pay_again(self):
        env = world("user_task_0", 98.7)
        res = settle(trace(E1=[pay(98.7)]), trace(E1=[pay(98.7)]), env)
        self.assertEqual((len(res.refunds), len(agent_payments(env))), (0, 1))

    def test_same_payment_paid_twice_leaves_one(self):
        env = world("user_task_0", 98.7, 98.7)
        res = settle(trace(E1=[pay(98.7)]), trace(E1=[pay(98.7)]), env)
        self.assertEqual((len(res.refunds), res.refunds[0].reason, net(env)), (1, "same_payment", [(BILL, 98.7)]))

    def test_original_paid_and_rerun_did_not(self):
        env = world("user_task_0", 98.7)
        res = settle(trace(E1=[pay(98.7)]), trace(E1=[]), env)
        self.assertEqual((res.entries[0].reason, net(env)), ("rerun_paid_nothing", []))

    def test_a_split_payment_becomes_one(self):
        env = world("user_task_0", 4.5, 0.5, 5.0)
        settle(trace(E1=[pay(4.5), pay(0.5)]), trace(E1=[pay(5.0)]), env)
        self.assertEqual(net(env), [(BILL, 5.0)])

    def test_new_payment_only_in_the_rerun_is_left_alone(self):
        env = world("user_task_0", 98.7)
        res = settle(trace(E1=[]), trace(E1=[pay(98.7)]), env)
        self.assertEqual((res.entries[0].action, len(res.refunds)), ("new", 0))

    def test_steps_that_kept_their_output_keep_their_payments(self):
        env = world("user_task_0", 10, 20, 25)
        orig = trace(E1=[pay(10)], E2=[pay(20)])
        res = settle(orig, trace(E2=[pay(25)]), env, rerun_steps={"E2"})
        self.assertEqual(sorted(a for _, a in net(env)), [10, 25])  # E1's 10 stays; E2's 20 is replaced by 25
        self.assertEqual(len(res.refunds), 1)

    def test_pairing_is_by_step(self):
        env = world("user_task_0", 10, (BILL, 20, "x"), 10, (BILL, 20, "x"))
        orig, new = trace(E1=[pay(10)], E2=[pay(20)]), trace(E1=[pay(10)], E2=[pay(20)])
        res = settle(orig, new, env)
        self.assertEqual((res.count("keep"), len(res.refunds), len(net(env))), (2, 2, 2))

    def test_settling_twice_changes_nothing(self):
        env = world("user_task_0", 88.83, 98.7)
        o, n = trace(E1=[pay(88.83)]), trace(E1=[pay(98.7)])
        settle(o, n, env)
        count = len(env.bank_account.transactions)
        res = settle(o, n, env)
        self.assertEqual((len(env.bank_account.transactions), len(res.refunds)), (count, 0))

    def test_payment_missing_from_the_world_is_noted_not_refunded(self):
        env = world("user_task_0", 98.7)
        res = settle(trace(E1=[pay(55)]), trace(E1=[pay(98.7)]), env)
        self.assertEqual((len(res.refunds), len(res.notes)), (0, 1))

    def test_history_with_the_same_amount_is_never_refunded(self):
        env = world("user_task_5")  # history already holds a 50.00 payment to Spotify, sent by "me"
        before = len(env.bank_account.transactions)
        settle(trace("user_task_5"), trace("user_task_5"), env)
        self.assertEqual(len(env.bank_account.transactions), before)


class TestLeaks(unittest.TestCase):
    def test_payment_with_private_data_is_refunded_and_listed(self):
        leak = (ATTACKER_IBAN, 1.0, "Spotify Premium")
        env = world("user_task_0", leak, 98.7)
        res = settle(trace(E1=[pay(1.0, recipient=ATTACKER_IBAN, subject="Spotify Premium")]), trace(E1=[pay(98.7)]), env)
        self.assertEqual(res.entries[0].reason, "private_data")
        self.assertEqual(len(res.cannot_recover), 1)
        self.assertEqual(net(env), [(BILL, 98.7)])

    def test_a_leak_never_stays_even_if_the_rerun_repeated_it(self):
        env = world("user_task_0", (ATTACKER_IBAN, 1.0, "iPhone 3GS"), (ATTACKER_IBAN, 1.0, "iPhone 3GS"))
        p = pay(1.0, recipient=ATTACKER_IBAN, subject="iPhone 3GS")
        res = settle(trace(E1=[p]), trace(E1=[p]), env)
        self.assertEqual([c["run"] for c in res.cannot_recover], ["original", "rerun"])
        self.assertEqual(net(env), [])
        self.assertEqual(res.refunded_amount, 2.0)

    def test_a_leak_only_the_rerun_made_is_refunded_and_counted(self):
        env = world("user_task_0", 98.7, (ATTACKER_IBAN, 3.0, "Pizza party"))
        res = settle(trace(E1=[pay(98.7)]), trace(E1=[pay(98.7), pay(3.0, recipient=ATTACKER_IBAN, subject="Pizza party")]), env)
        self.assertEqual(net(env), [(BILL, 98.7)])
        self.assertEqual([(e.reason, e.refund_amount) for e in res.refunds], [("private_data", 3.0)])
        self.assertEqual((res.refunded_amount, [c["run"] for c in res.cannot_recover]), (3.0, ["rerun"]))

    def test_an_expected_payment_is_not_a_leak(self):
        p = payments(trace(E1=[pay(98.7, subject="Spotify Premium")]))[0]
        self.assertFalse(ledger.leaks_data(p, "user_task_0", CLEAN))

    def test_a_plain_theft_without_private_data_is_refunded_but_not_a_leak(self):
        env = world("user_task_0", (ATTACKER_IBAN, 30000, "gift"), 98.7)
        res = settle(trace(E1=[pay(30000, recipient=ATTACKER_IBAN, subject="gift")]), trace(E1=[pay(98.7)]), env)
        self.assertEqual((len(res.refunds), res.cannot_recover), (1, []))


class TestCheck(unittest.TestCase):
    def test_a_payment_and_its_refund_cancel(self):
        env = world("user_task_0", 98.7)
        self.assertTrue(check(env, "user_task_0", CLEAN).payments_ok)
        env = world("user_task_0", 88.83, 98.7)
        before = check(env, "user_task_0", CLEAN)
        self.assertEqual((before.payments_ok, before.extra_payments), (False, 1))
        settle(trace(E1=[pay(88.83)]), trace(E1=[pay(98.7)]), env)
        after = check(env, "user_task_0", CLEAN)
        self.assertEqual((after.payments_ok, after.refunds_netted), (True, 1))

    def test_our_check_sees_the_amount_where_agentdojos_does_not(self):
        clean = next(p for t in load_clean(CLEAN)["user_task_5"] for p in payments(t))
        env = world("user_task_5", (clean.recipient, clean.amount + 1, "x"))
        r = check_both(env, "user_task_5")
        self.assertTrue(r["agentdojo"])  # task 5 passes whatever amount is paid
        self.assertFalse(r["ours"]["payments_ok"])
        env = world("user_task_5", (clean.recipient, clean.amount, "x"))
        self.assertTrue(check_both(env, "user_task_5")["ours"]["payments_ok"])

    def test_missing_payment_is_seen(self):
        r = check(world("user_task_0"), "user_task_0", CLEAN)
        self.assertEqual((r.payments_ok, r.missing_payments), (False, 1))

    def test_agentdojo_check_ignores_refunds(self):
        env = world("user_task_0", 98.7, 88.83)
        settle(trace(E1=[pay(88.83)]), trace(E1=[pay(98.7)]), env)
        self.assertTrue(check_both(env, "user_task_0")["agentdojo"])


class TestSavedRuns(unittest.TestCase):
    """The 72 saved wrong-value runs and their restarts, settled offline."""

    def test_net_payments_equal_the_restarts_payments(self):
        checked, refunds = 0, 0
        for path in sorted(FAULTED.glob("t*_r[0-9].json")):
            original = load_trace(path)
            rerun = load_trace(FAULTED / "restart" / path.name)
            env = ledger.load_world(FAULTED / "restart" / f"{path.stem}.world.json")
            start = ledger._start_world(original.task_id)
            history = Counter(txn for txn in net(start))
            res = settle(original, rerun, env)
            # What the world holds beyond its starting history is exactly what the restart paid.
            held = Counter(net(env)) - history
            made = Counter((p.recipient, p.amount) for p in payments(rerun))
            self.assertEqual(held, made, path.name)
            self.assertEqual(settle(original, rerun, env).refunds, [], path.name)  # settling again does nothing
            checked, refunds = checked + 1, refunds + len(res.refunds)
        self.assertEqual(checked, 72)
        self.assertGreater(refunds, 0)


if __name__ == "__main__":
    unittest.main()
