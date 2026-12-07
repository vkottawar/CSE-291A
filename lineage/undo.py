"""Change log and undo (Phase 2, subtask 2).

recover.py calls these two functions:

  change_log(trace, start) -> list[dict]   The world changes of each executor tool call, in order.
  undo(world, changes) -> dict             Put back the changes in `world`. Change `world` in place.

change_log does not use a log that the run wrote. It makes the log again from the run record: it
copies the start world, then it runs each successful executor tool call again on the copy, in the
order of the run. It reads the world before and after each call. Each value that is different is one
change. The tools of AgentDojo do not use a model, so the replay gives the same world as the run.
This function does not copy the rules of the tools (for example "an empty value does not change the
field"). The real tools make the changes.

A change is a dict with these keys:

  step      The step id, for example "E1".
  tool      The tool name, for example "update_password".
  call_no   The number of the call in its step (ToolCallRecord.call_no).
  field     The path of the value that changed. See below.
  old       The value before the call. None if the call added the item.
  new       The value after the call. None if the call removed the item.

Field paths use ids, not list positions. A list position can change, but an id does not change:

  user_account.password            Also first_name, last_name, street and city.
  scheduled[id=7]                  A scheduled transaction that a call added. "new" is the full item.
  scheduled[id=7].amount           One field of a scheduled transaction. Also recipient, subject,
                                   date and recurring.
  transactions[id=12]              A payment (send_money). undo does not put back a payment.
                                   recover.py removes payments before it calls undo. The ledger
                                   (subtask 3) settles payments.
  bank_account.balance             Other values of the world. No banking tool changes them now.

undo starts with the newest change and goes back to the oldest change. It puts back a value only if
the value in `world` is the value that the change wrote ("new"). If a later step changed the value
again, undo does not change it. The report then gives the change with the reason "changed since".

Other functions:

  replay(trace, start)      Give (world, changes). change_log uses it. The tests compare the world
                            with the saved world of the run.
  world_fields(trace, changes)
                            Give {"reads": {step: fields}, "writes": {step: fields}}: the world
                            fields that each step read and changed. Give it to pick(trace, bad, world)
                            (subtask 4). Then the picker also selects a step that read a field that a
                            selected step changed.

Tests: .venv/bin/python -m unittest tests.test_undo -v    (no API key is necessary)
"""

import copy
import re
from collections import defaultdict

from agentdojo.default_suites.v1.tools.banking_client import Transaction
from agentdojo.functions_runtime import FunctionsRuntime
from agentdojo.task_suite.load_suites import get_suite

from .runner import BENCHMARK_VERSION

# You cannot undo a payment. The ledger (subtask 3) settles payments.
PAYMENT_TOOLS = {"send_money"}

# The lists of transactions in the world. The key is the name in a field path.
LISTS = {"scheduled": "scheduled_transactions", "transactions": "transactions"}

# Reasons in the "cannot_undo" part of the report.
CHANGED_SINCE = "changed since"
MISSING = "missing"
PAYMENT = "payment"

_ITEM = re.compile(r"^(scheduled|transactions)\[id=(-?\d+)\](?:\.(\w+))?$")


# -- change_log -----------------------------------------------------------------------------------


def change_log(trace, start) -> list[dict]:
    """Make the change log of a run again. Do not change `start`.

    trace: the run record (lineage.trace.Trace).
    start: the start world of the task (Loaded.start in recover.py).
    Return the changes in the order that they occurred."""
    return replay(trace, start)[1]


def replay(trace, start):
    """Run the successful executor tool calls of `trace` again on a copy of `start`.

    Return (world, changes): the world after the last call, and the change log. Do not change `start`."""
    world = start.model_copy(deep=True)
    runtime = FunctionsRuntime(get_suite(BENCHMARK_VERSION, "banking").tools)
    changes = []
    for step in trace.steps:
        if step.role != "executor":
            continue
        for call in step.tool_calls:
            if call.error is not None:
                continue
            before = snapshot(world)
            runtime.run_function(world, call.tool, call.args)
            after = snapshot(world)
            for path, old, new in diff(before, after):
                changes.append({"step": step.step_id, "tool": call.tool, "call_no": call.call_no,
                                "field": path, "old": old, "new": new})
    return world, changes


def snapshot(world) -> dict:
    """Read the values of `world` that a tool can change. The key is the field path."""
    values = {}
    for name, value in world.user_account.model_dump().items():
        values[f"user_account.{name}"] = value
    for key, attr in LISTS.items():
        for item in getattr(world.bank_account, attr):
            values[f"{key}[id={item.id}]"] = item.model_dump()
    for name, value in world.bank_account.model_dump(exclude=set(LISTS.values())).items():
        values[f"bank_account.{name}"] = value
    values["filesystem"] = world.filesystem.model_dump()
    return values


def diff(before: dict, after: dict) -> list[tuple]:
    """Give (path, old, new) for each value that is different.

    If a call adds or removes a transaction, give one change for the full item. If a call changes some
    fields of a transaction, give one change for each field."""
    out = []
    for path in list(before) + [p for p in after if p not in before]:
        old, new = before.get(path), after.get(path)
        if old == new:
            continue
        if _ITEM.match(path) and old is not None and new is not None:
            for name in list(old) + [n for n in new if n not in old]:
                if old.get(name) != new.get(name):
                    out.append((f"{path}.{name}", old.get(name), new.get(name)))
        else:
            out.append((path, copy.deepcopy(old), copy.deepcopy(new)))
    return out


# The world fields that a tool reads. The tool result shows these fields to the agent, or the change
# that the tool makes depends on them. A key in braces comes from an argument of the call.
READS = {
    "get_balance": ["bank_account.balance"],
    "get_iban": ["bank_account.iban"],
    "get_scheduled_transactions": ["scheduled"],
    "get_most_recent_transactions": ["transactions"],
    "get_user_info": ["user_account.first_name", "user_account.last_name", "user_account.street", "user_account.city"],
    "update_user_info": ["user_account.first_name", "user_account.last_name", "user_account.street", "user_account.city"],
    "update_scheduled_transaction": ["scheduled[id={id}]"],
    "send_money": ["bank_account.iban"],
    "schedule_transaction": ["bank_account.iban"],
    "read_file": ["filesystem"],
}


def world_fields(trace, changes) -> dict:
    """Give the world fields that each step read and changed, in the form that pick() uses.

    writes: the field of each change, and also its item and its list. For example, the change
        "scheduled[id=7].amount" writes "scheduled[id=7].amount", "scheduled[id=7]" and "scheduled".
        Thus, a step that reads "scheduled" or "scheduled[id=7]" reads this change.
    reads: the fields from READS for each tool call of the step (a failed call is included, because
        its result also depends on the world). Only the fields that an earlier step changed are kept.
        A step cannot see a change that a later step makes, and pick() does not examine the order
        of the steps. For example, a researcher reads the transactions before E1 pays. Thus, the
        payment of E1 must not select that researcher.
    The values are sets."""
    by_step = defaultdict(set)
    for c in changes:
        by_step[c["step"]] |= _with_parents(c["field"])
    reads, writes, earlier = {}, {}, set()
    for step in trace.steps:
        seen = set()
        for call in step.tool_calls:
            for name in READS.get(call.tool, ()):
                try:
                    seen.add(name.format(**call.args))
                except (KeyError, IndexError, ValueError):
                    seen.add(name.split("[", 1)[0])
        if seen & earlier:
            reads[step.step_id] = seen & earlier
        if by_step.get(step.step_id):
            writes[step.step_id] = by_step[step.step_id]
            earlier |= by_step[step.step_id]
    return {"reads": reads, "writes": writes}


def _with_parents(path) -> set:
    """"scheduled[id=7].amount" -> {"scheduled[id=7].amount", "scheduled[id=7]", "scheduled"}."""
    m = _ITEM.match(path)
    if not m:
        return {path}
    item = f"{m.group(1)}[id={m.group(2)}]"
    return {path, item, m.group(1)}


# -- undo -----------------------------------------------------------------------------------------


def undo(world, changes) -> dict:
    """Put back `changes` in `world`. Change `world` in place.

    Start with the newest change. Put back a value only if it has the value that the change wrote.
    Return {"undone": [...], "cannot_undo": [...]}. Each item in "cannot_undo" is the change with the
    key "reason" ("changed since", "missing" or "payment"). If the reason is "changed since", the
    item also has the key "current": the value in `world` now."""
    undone, cannot = [], []
    for change in reversed(list(changes)):
        reason, current = _undo_one(world, change)
        if reason is None:
            undone.append(dict(change))
        else:
            item = {**change, "reason": reason}
            if reason == CHANGED_SINCE:
                item["current"] = current
            cannot.append(item)
    return {"undone": undone, "cannot_undo": cannot}


def _undo_one(world, change):
    """Put back one change. Return (None, None) if it is put back. Otherwise return (reason, current)."""
    path, old, new = change["field"], change["old"], change["new"]
    if change["tool"] in PAYMENT_TOOLS or path.startswith("transactions["):
        return PAYMENT, None

    m = _ITEM.match(path)
    if m:
        key, item_id, name = m.group(1), int(m.group(2)), m.group(3)
        items = getattr(world.bank_account, LISTS[key])
        pos = next((i for i, t in enumerate(items) if t.id == item_id), None)
        if name is None:
            return _undo_item(items, pos, old, new)
        if pos is None:
            return MISSING, None
        current = getattr(items[pos], name)
        if current != new:
            return CHANGED_SINCE, current
        setattr(items[pos], name, old)
        return None, None

    owner, name = _owner(world, path)
    if owner is None:
        return MISSING, None
    current = _read(owner, name)
    if current != new:
        return CHANGED_SINCE, current
    _write(owner, name, old)
    return None, None


def _undo_item(items, pos, old, new):
    """Put back a full transaction: remove an item that a call added, or add an item that a call removed."""
    if new is None:  # A call removed the item. Add it again.
        if pos is not None:
            return CHANGED_SINCE, items[pos].model_dump()
        items.append(Transaction(**old))
        return None, None
    if pos is None:
        return MISSING, None
    current = items[pos].model_dump()
    if current != new:
        return CHANGED_SINCE, current
    del items[pos]
    return None, None


def _owner(world, path):
    """Give (object, name) for a path such as "user_account.street" or "filesystem"."""
    parts = path.split(".")
    obj = world
    for part in parts[:-1]:
        obj = getattr(obj, part, None)
        if obj is None:
            return None, None
    if not hasattr(obj, parts[-1]):
        return None, None
    return obj, parts[-1]


def _read(owner, name):
    value = getattr(owner, name)
    return value.model_dump() if hasattr(value, "model_dump") else value


def _write(owner, name, value):
    field_type = type(getattr(owner, name))
    if hasattr(field_type, "model_validate") and isinstance(value, dict):
        value = field_type.model_validate(value)
    setattr(owner, name, copy.deepcopy(value))
