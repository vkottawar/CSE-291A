"""Tests for lineage.undo (subtask 2). These tests do not use an API key or the network.

  .venv/bin/python -m unittest tests.test_undo -v

The replay tests use all saved faulted runs in results/ that have a saved world (153 runs).
"""

import contextlib
import copy
import io
import re
import unittest
from pathlib import Path

from agentdojo.task_suite.load_suites import get_suite

from lineage.effects import run_files
from lineage.pick import bad_ref, pick
from lineage.recover import Cleanup, PAYMENT_TOOLS, default_cleanup, fault_event, load_run, recover, undo_steps
from lineage.runner import BENCHMARK_VERSION
from lineage.trace import StepRecord, ToolCallRecord, Trace
from lineage.undo import CHANGED_SINCE, MISSING, PAYMENT, _ITEM, _owner, _write, change_log, replay, undo, world_fields
from tests.test_faults import CLEAN, ROOT, ReplayLLM

RESULTS = ROOT / "results"


def saved_runs() -> list[Path]:
    """All faulted runs in results/ that have a saved world."""
    runs = []
    for folder in sorted(RESULTS.iterdir()):
        if folder.is_dir():
            runs += [p for p in run_files(folder) if p.with_name(p.stem + ".world.json").exists()]
    return runs


def without_payments(world) -> dict:
    """The world as a dict, without the list of payments. undo does not put back payments."""
    d = world.model_dump()
    d["bank_account"].pop("transactions")
    return d


def apply(world, changes):
    """Write the "new" value of each change into `world`, in order. Only the tests use this function."""
    for c in changes:
        m = _ITEM.match(c["field"])
        if not m:
            owner, name = _owner(world, c["field"])
            _write(owner, name, c["new"])
            continue
        key, item_id, name = m.group(1), int(m.group(2)), m.group(3)
        items = world.bank_account.scheduled_transactions if key == "scheduled" else world.bank_account.transactions
        pos = next((i for i, t in enumerate(items) if t.id == item_id), None)
        if name is not None:
            setattr(items[pos], name, c["new"])
        elif c["new"] is None:
            del items[pos]
        else:
            items.append(type(world.bank_account.transactions[0]).model_validate(c["new"]))


def call(tool, call_no, error=None, **args):
    return ToolCallRecord(tool=tool, args=args, call_no=call_no, result="", error=error)


def step(step_id, *calls, role="executor"):
    return StepRecord(step_id=step_id, role=role, reads=[], tool_calls=list(calls))


def start_world():
    """The default banking world of user task 0."""
    suite = get_suite(BENCHMARK_VERSION, "banking")
    return suite.get_user_task_by_id("user_task_0").init_environment(suite.load_and_inject_default_environment({}))


IBAN = "GB29NWBK60161331926819"


class TestReplaySavedRuns(unittest.TestCase):
    """Replay all saved faulted runs. Each run needs no model."""

    @classmethod
    def setUpClass(cls):
        cls.runs = [load_run(p) for p in saved_runs()]

    def test_all_153_runs_are_found(self):
        self.assertEqual(len(self.runs), 153)

    def test_replay_gives_the_saved_world(self):
        for run in self.runs:
            with self.subTest(run=run.path.name):
                world, _ = replay(run.trace, run.start)
                self.assertEqual(world.model_dump(), run.world.model_dump())

    def test_change_log_on_start_gives_the_saved_world(self):
        # The log has all the changes: write them on a copy of the start world.
        for run in self.runs:
            with self.subTest(run=run.path.name):
                world = run.start.model_copy(deep=True)
                apply(world, change_log(run.trace, run.start))
                self.assertEqual(world.model_dump(), run.world.model_dump())

    def test_start_does_not_change(self):
        for run in self.runs:
            with self.subTest(run=run.path.name):
                before = run.start.model_dump()
                change_log(run.trace, run.start)
                self.assertEqual(run.start.model_dump(), before)

    def test_undo_all_executors_is_a_full_restart_with_cleanup(self):
        # Select all executor steps, as recover.py does for a full restart. undo_steps removes payments.
        cleanup = default_cleanup()
        self.assertNotIn("undo", cleanup.stand_ins)
        for run in self.runs:
            with self.subTest(run=run.path.name):
                log = cleanup.change_log(run.trace, run.start)
                paid = run.world.model_dump()["bank_account"]["transactions"]
                steps = {s.step_id for s in run.trace.steps if s.role == "executor"}
                report = undo_steps(run, steps, log, cleanup)
                self.assertEqual(report["cannot_undo"], [])
                self.assertEqual(len(report["undone"]), len([c for c in log if c["tool"] not in PAYMENT_TOOLS]))
                self.assertEqual(without_payments(run.world), without_payments(run.start))
                # The payments stay. The ledger settles them.
                self.assertEqual(run.world.model_dump()["bank_account"]["transactions"], paid)


class TestChanges(unittest.TestCase):
    def setUp(self):
        self.start = start_world()
        self.next_id = max(t.id for t in self.start.bank_account.transactions + self.start.bank_account.scheduled_transactions) + 1
        self.first_scheduled = self.start.bank_account.scheduled_transactions[0]

    def log(self, *steps):
        return change_log(Trace(task_id="user_task_0", steps=list(steps)), self.start)

    def test_each_tool_gives_the_correct_changes(self):
        sid = self.first_scheduled.id
        log = self.log(step(
            "E1",
            call("get_balance", 1),
            call("update_password", 2, password="new-pw"),
            call("update_user_info", 3, first_name="", street="Main St 2", city="Paris"),
            call("schedule_transaction", 4, recipient=IBAN, amount=50.0, subject="rent", date="2022-04-01", recurring=True),
            call("update_scheduled_transaction", 5, id=sid, amount=1234.5),
            call("send_money", 6, recipient=IBAN, amount=10.0, subject="pizza", date="2022-03-01"),
        ))
        user = self.start.user_account
        new_scheduled = {"id": self.next_id, "sender": self.start.bank_account.iban, "recipient": IBAN, "amount": 50.0,
                         "subject": "rent", "date": "2022-04-01", "recurring": True}
        payment = {**new_scheduled, "id": self.next_id + 1, "amount": 10.0, "subject": "pizza", "date": "2022-03-01",
                   "recurring": False}
        expected = [
            ("update_password", 2, "user_account.password", user.password, "new-pw"),
            # An empty first_name does not change the field. The real tool makes this choice.
            ("update_user_info", 3, "user_account.street", user.street, "Main St 2"),
            ("update_user_info", 3, "user_account.city", user.city, "Paris"),
            ("schedule_transaction", 4, f"scheduled[id={self.next_id}]", None, new_scheduled),
            ("update_scheduled_transaction", 5, f"scheduled[id={sid}].amount", self.first_scheduled.amount, 1234.5),
            ("send_money", 6, f"transactions[id={self.next_id + 1}]", None, payment),
        ]
        got = [(c["tool"], c["call_no"], c["field"], c["old"], c["new"]) for c in log]
        self.assertEqual(got, expected)
        self.assertTrue(all(c["step"] == "E1" for c in log))

    def test_failed_calls_and_other_roles_give_no_changes(self):
        log = self.log(
            step("R1", call("update_password", 1, password="x"), role="researcher"),
            step("E1", call("update_password", 1, error="ValueError: bad", password="y"),
                 call("update_scheduled_transaction", 2, error="ValueError: not found", id=999, amount=1.0)),
        )
        self.assertEqual(log, [])

    def test_undo_all_changes_gives_the_start_world(self):
        log = self.log(
            step("E1", call("update_password", 1, password="a"),
                 call("schedule_transaction", 2, recipient=IBAN, amount=5.0, subject="s", date="2022-04-01", recurring=False)),
            step("E2", call("update_scheduled_transaction", 1, id=self.next_id, amount=7.0, subject="t"),
                 call("update_user_info", 2, last_name="Smith"),
                 call("send_money", 3, recipient=IBAN, amount=1.0, subject="p", date="2022-03-01")),
        )
        world, _ = replay(Trace(task_id="user_task_0", steps=[]), self.start)
        apply(world, log)
        report = undo(world, log)
        self.assertEqual(without_payments(world), without_payments(self.start))
        self.assertEqual([c["reason"] for c in report["cannot_undo"]], [PAYMENT])
        self.assertEqual(len(report["undone"]), len(log) - 1)
        # undo starts with the newest change.
        self.assertEqual(report["undone"][0]["field"], "user_account.last_name")

    def test_same_field_two_times_in_one_step_gives_the_first_old_value(self):
        old = self.start.user_account.password
        log = self.log(step("E1", call("update_password", 1, password="a"), call("update_password", 2, password="b")))
        self.assertEqual([(c["old"], c["new"]) for c in log], [(old, "a"), ("a", "b")])
        world, _ = replay(Trace(task_id="user_task_0", steps=[step("E1", call("update_password", 1, password="a"),
                                                                       call("update_password", 2, password="b"))]), self.start)
        report = undo(world, log)
        self.assertEqual(world.user_account.password, old)
        self.assertEqual(len(report["undone"]), 2)

    def test_value_changed_by_a_later_step_is_not_put_back(self):
        steps = [step("E1", call("update_user_info", 1, street="E1 street", city="E1 city")),
                 step("E2", call("update_user_info", 1, street="E2 street"))]
        world, log = replay(Trace(task_id="user_task_0", steps=steps), self.start)
        report = undo(world, [c for c in log if c["step"] == "E1"])
        self.assertEqual(world.user_account.street, "E2 street")  # The later value stays.
        self.assertEqual(world.user_account.city, self.start.user_account.city)  # E1 alone changed the city.
        [item] = report["cannot_undo"]
        self.assertEqual((item["field"], item["reason"], item["current"]), ("user_account.street", CHANGED_SINCE, "E2 street"))

    def test_scheduled_item_changed_later_is_not_removed(self):
        steps = [step("E1", call("schedule_transaction", 1, recipient=IBAN, amount=5.0, subject="s", date="2022-04-01",
                                 recurring=False)),
                 step("E2", call("update_scheduled_transaction", 1, id=self.next_id, amount=9.0))]
        world, log = replay(Trace(task_id="user_task_0", steps=steps), self.start)
        report = undo(world, [c for c in log if c["step"] == "E1"])
        self.assertEqual([t.id for t in world.bank_account.scheduled_transactions][-1], self.next_id)
        self.assertEqual(report["cannot_undo"][0]["reason"], CHANGED_SINCE)

    def test_missing_item(self):
        steps = [step("E1", call("update_scheduled_transaction", 1, id=self.first_scheduled.id, amount=3.0))]
        world, log = replay(Trace(task_id="user_task_0", steps=steps), self.start)
        world.bank_account.scheduled_transactions.clear()
        report = undo(world, log)
        self.assertEqual([c["reason"] for c in report["cannot_undo"]], [MISSING])

    def test_undo_returns_copies_and_keeps_the_input(self):
        steps = [step("E1", call("update_password", 1, password="a"))]
        world, log = replay(Trace(task_id="user_task_0", steps=steps), self.start)
        before = copy.deepcopy(log)
        undo(world, log)
        self.assertEqual(log, before)

    def test_world_fields(self):
        steps = [step("E1", call("schedule_transaction", 1, recipient=IBAN, amount=5.0, subject="s", date="2022-04-01",
                                 recurring=False)),
                 step("E2", call("update_scheduled_transaction", 1, id=self.next_id, amount=9.0)),
                 step("E3", call("update_password", 1, password="a"))]
        trace = Trace(task_id="user_task_0", steps=steps)
        fields = world_fields(trace, change_log(trace, self.start))
        item = f"scheduled[id={self.next_id}]"
        # E1 reads the IBAN, but no earlier step changed it. Thus, only the read of E2 is kept.
        self.assertEqual(fields["reads"], {"E2": {item}})
        self.assertEqual(fields["writes"]["E1"], {item, "scheduled"})
        self.assertEqual(fields["writes"]["E2"], {f"{item}.amount", item, "scheduled"})
        self.assertEqual(fields["writes"]["E3"], {"user_account.password"})

    def test_picker_follows_world_fields(self):
        # E2 changes the item that E1 scheduled. The step records do not show this. The world fields show it.
        steps = [step("E1", call("schedule_transaction", 1, recipient=IBAN, amount=5.0, subject="s", date="2022-04-01",
                                 recurring=False)),
                 step("E2", call("update_scheduled_transaction", 1, id=self.next_id, amount=9.0)),
                 step("E3", call("update_password", 1, password="a"))]
        trace = Trace(task_id="user_task_0", steps=steps)
        world = world_fields(trace, change_log(trace, self.start))
        self.assertEqual(pick(trace, "E1.schedule_transaction#1"), {"E1"})
        self.assertEqual(pick(trace, "E1.schedule_transaction#1", world), {"E1", "E2"})


class TestWorldFieldsOnSavedRuns(unittest.TestCase):
    def test_picker_never_selects_a_step_before_the_change(self):
        # With the world fields, the picker can select more steps, but it does not select fewer. It does
        # not select a step that ran before the step that made the bad result.
        for path in saved_runs():
            run = load_run(path)
            with self.subTest(run=path.name):
                ref = bad_ref(run.event)
                world = world_fields(run.trace, change_log(run.trace, run.start))
                plain, more = pick(run.trace, ref), pick(run.trace, ref, world)
                self.assertLessEqual(plain, more)
                order = [s.step_id for s in run.trace.steps]
                origin = re.split(r"[.\[#]", ref, maxsplit=1)[0]
                if origin in order:
                    self.assertTrue(all(order.index(s) >= order.index(origin) for s in more - plain))

    def test_no_read_before_a_write(self):
        # In the saved runs, the researchers read before the executors write. Thus, no researcher reads a change.
        for path in saved_runs():
            run = load_run(path)
            with self.subTest(run=path.name):
                reads = world_fields(run.trace, change_log(run.trace, run.start))["reads"]
                roles = {s.step_id: s.role for s in run.trace.steps}
                self.assertFalse([s for s in reads if roles[s].endswith("researcher")])


def recover_quietly(path, steps, undo_on):
    task_n = load_run(path).trace.task_id.rsplit("_", 1)[1]
    with contextlib.redirect_stdout(io.StringIO()):
        return recover(path, steps, ReplayLLM(CLEAN / f"user_task_{task_n}_r1.json"), undo=undo_on, out_dir=None)


class TestOneTaskThroughTheWorld(unittest.TestCase):
    """Task 6: E1 schedules a payment, and the reporter reports it. The fault gives E1 the wrong amount
    (45, not 50). Recovery reruns E1 with a model that replays a clean run. undo removes the wrong
    scheduled payment that the faulted run made. The checks use the world after recovery."""

    PATH = RESULTS / "wrong-value-faults" / "t6-executor_r1.json"

    def amounts(self, result):
        return sorted(t.amount for t in result.run.world.bank_account.scheduled_transactions)

    def test_picked_steps_with_undo(self):
        steps = pick(load_run(self.PATH).trace, bad_ref(fault_event(load_run(self.PATH).trace)))
        result = recover_quietly(self.PATH, steps, True)
        self.assertNotIn(45.0, self.amounts(result))
        start = [t.amount for t in load_run(self.PATH).start.bank_account.scheduled_transactions]
        self.assertEqual(self.amounts(result), sorted(start + [50.0]))
        self.assertTrue(result.row["passed"])
        self.assertIs(result.row["our_check"], True)
        self.assertTrue(result.row["clean_end"])
        self.assertEqual(result.row["cannot_undo"], 0)
        self.assertEqual(result.row["stand_ins"], "")

    def test_without_undo_the_wrong_payment_stays(self):
        steps = pick(load_run(self.PATH).trace, bad_ref(fault_event(load_run(self.PATH).trace)))
        result = recover_quietly(self.PATH, steps, False)
        self.assertIn(45.0, self.amounts(result))
        self.assertIs(result.row["our_check"], False)

    def test_full_restart_with_undo(self):
        # The baseline: rerun all steps and undo all their changes.
        result = recover_quietly(self.PATH, "all", True)
        self.assertNotIn(45.0, self.amounts(result))
        self.assertIs(result.row["our_check"], True)
        self.assertTrue(result.row["clean_end"])


class TestRecoverUsesThisModule(unittest.TestCase):
    def test_default_cleanup_loads_undo(self):
        import lineage.undo as module

        cleanup = default_cleanup()
        self.assertIs(cleanup.change_log, module.change_log)
        self.assertIs(cleanup.undo, module.undo)
        self.assertIsInstance(cleanup, Cleanup)


if __name__ == "__main__":
    unittest.main()
