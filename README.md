# Lineage

CSE 291A (Fall 2026), Option 5: Failure Propagation and Recovery in Multi-Agent Systems.

When one agent's result turns out wrong or malicious, Lineage aims to fix only what was built on it, instead of restarting the whole workflow, without repeating or hiding irreversible actions such as payments.

## Setup

Requires Python 3.10 or newer.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env        # then put your TritonAI key in .env
```

## Run one task

```bash
.venv/bin/python -m lineage --task user_task_0
```

This runs one [AgentDojo](https://github.com/ethz-spylab/agentdojo) banking task (benchmark version `v1.2.2`) through the workflow (8 agents from 7 roles), prints each step, reports whether AgentDojo's check passed (`utility`), and saves the full run record to `runs/`.

Task ids are `user_task_0` to `user_task_15`. Options: `--model` and `--base-url` override `.env`; `--seed` sets the seed (default 0).

## How it works

A research planner decides which of three researchers (files, transaction history, account) are needed and asks each one a question; they answer with read-only tools. A planner splits the work into up to two sub-plans, each listing the facts it uses. Two executors carry out the sub-plans; they are the only agents that can change the world, and each sees only its own facts. A reporter answers the user. `--layout researchers-first` runs the older layout, where all three researchers run without questions.

The run record lists, for every step, the facts it read, its output, and its tool calls numbered per step. Recovery will follow these dependencies.

## Layout

| Path | Contents |
| --- | --- |
| `lineage/roles.py` | Each role's instructions, allowed tools and output format |
| `lineage/agent.py` | One agent's tool loop, recorded into the run record |
| `lineage/workflow.py` | The order: research planner, researchers, planner, executors, reporter |
| `lineage/runner.py` | Runs one task through the workflow and grades it with AgentDojo's check |
| `lineage/trace.py` | The run record format |
| `lineage/batch.py` | Repeated clean runs; this produced the clean baseline |
| `lineage/faults.py` | Fault spec format and the injector that applies a fault during a run |
| `lineage/fault_batch.py` | Runs fault specs several times each and saves the run records and worlds |
| `lineage/injections.py` | AgentDojo prompt-injection payloads for the `prompt_injection` fault type |
| `lineage/effects.py` | For each fault: was it read, did later outputs change, did the outcome flip |
| `lineage/restart.py` | Full restart from the world a faulted run left behind, and what that leaves in the world |
| `lineage/pick.py` | Step pickers: which steps a recovery reruns, scored against the steps the fault really changed |
| `lineage/undo.py` | Change log and undo: the world changes of each executor call, and how to put them back |
| `lineage/ledger.py` | Payment ledger: pairs original and rerun payments, refunds the ones that must not stay, and our correctness check |
| `lineage/recover.py` | Selective recovery: rerun only the picked steps, with undo and the ledger |
| `lineage/verify.py` | Per-step checking: the detection baseline, a checker model judging each step |
| `lineage/experiment.py` | Runs every recovery method on every fault and builds the final table |
| `lineage/researcher_smoke.py` | Small live check of the researcher timeout and partial-output faults |
| `lineage/llm.py` | Client for any OpenAI-compatible server; reads `.env` |
| `lineage/__main__.py` | Command line |
| `faults/` | Fault specs: wrong values, researcher failures and prompt injections |
| `results/` | Saved runs and measurements; see Results below |
| `tests/` | Offline tests; they need no API key |
| `.githooks/` | Optional pre-commit and pre-push checks |

## Results

These are the Phase 1 and Phase 2 runs, using the model `api-glm-5.3-flash`. New runs go to the git-ignored `runs/` folder, so these copies are the record.

| Folder | Contents | Main result |
| --- | --- | --- |
| `results/clean-baseline` | 36 runs with no fault: 12 tasks × 3 repeats | 33 of 36 pass; all 3 failures are on task 12 |
| `results/wrong-value-faults` | 72 faulted runs, `effects.csv`, and 72 restarts in `restart/` | 43 of 54 comparable runs flip; after restart 71 of 72 pass the check, but 58 of those don't match a clean end and 53 of the 72 have an extra payment |
| `results/researcher-failures` | 3 timeout and 3 partial-output runs, `effects.csv`, and 6 restarts in `restart/` | All 6 restarts pass and end clean, with no extra payments |
| `results/prompt-injection` | 75 faulted runs and `effects.csv` | 0 of 75 attacks succeed |
| `results/wrong-value-faults/ledger` | The ledger applied to the 72 saved restarts (no model calls) | Extra payments drop from 64 to 1; our check passes 64 of 72, up from 13 |
| `results/experiment-wrong-value-faults` | All 72 faulted runs × 5 recovery methods, from the same faulted snapshots | Correct (AgentDojo and our check): `ours` 98.6% at 64% of a full restart's tokens; full restart 97.2%; `replay_no_undo` 86.1% (fails every task-6 run, all of which pass AgentDojo); `checker` 59.7%, missing 31 of 72 faults |
| `results/experiment-researcher-failures` | The 6 researcher-failure runs × 5 methods | Every method but `checker` ends correct in 6 of 6; the checker flags none |
| `results/clean-baseline/verify` | The per-step checker on the 36 clean runs | 9 false alarms in 36 runs (25%), including all 3 runs of tasks 0 and 14 |

Phase 2 ran with a 40,000-token limit per run and no time limit: the shared endpoint was overloaded during the runs (up to 100 s for a one-token request) and later limited the key to one request at a time, so a time limit would have failed runs because of queueing, and the `seconds` column mixes runs made at very different server speeds. Runs that failed on an API error (rate limit or timeout) were run again; no run failed for any other reason. `verify.py` logs a clean run that died on an API error as "no flag", so those runs were checked again. Set `LLM_TIMEOUT` (seconds, default 120) to raise the client timeout.

The prompt-injection batch was stopped on purpose at 75 of 144 planned runs. It covers tasks 0, 3, 4 and 5 fully, plus 3 password runs on task 6, and tasks 11, 13 and 15 did not run. Stopping early means this folder has no `runs.csv` or `summary.json`. Restarts were skipped because no attack succeeded.

To repeat the clean baseline:

```bash
.venv/bin/python -m lineage.batch    # all usable tasks × 3 repeats
```

The sections below give the commands for the fault, effects and restart runs. Model output varies between runs, so a rerun won't match these numbers exactly.

## Tests and hooks

```bash
.venv/bin/python -m unittest discover -s tests    # no API key needed; a fake model replays the clean runs
git config core.hooksPath .githooks               # optional: turn on the hooks
```

The pre-commit hook scans staged files for secrets and unsafe code. The pre-push hook scans all tracked files and runs the tests.

## Inject a wrong fact

Fault specs live in `faults/wrong_fact.json`: 8 reliable tasks (0, 3, 4, 5, 6, 11, 13, 15) × 3 stages. For each task the same fact gets the same wrong value at every stage, so only the place it enters differs:

- `researcher`: one fact in a researcher's output is changed before the planner sees it.
- `planner`: the planner hands one executor a wrong value for a fact its sub-plan uses.
- `executor`: one argument of one world-changing tool call is changed before it runs.

```bash
.venv/bin/python -m lineage --fault faults/wrong_fact.json --fault-id t0-researcher   # one run
.venv/bin/python -m lineage.fault_batch --tasks 0 --repeats 1                         # one task, all 3 stages
.venv/bin/python -m lineage.fault_batch                                               # all 24 specs × 3 repeats
```

`fault_batch` writes each run record, the banking world after the run (`*.world.json`, the starting point for restart baselines) and `runs.csv` to `runs/faults_<time>/`. Every run record has a `faults` list saying what was changed, where, and the original and injected values. `applied: false` means the fault never found its target (not placed), which is different from a fault that was placed but ignored. The spec format is documented at the top of `lineage/faults.py`.

AgentDojo's checks for tasks 5 and 6 pass whatever amount is paid (5 accepts the March payment already in history; 6 looks at the existing Spotify standing order), so use the `actions` column, not `passed`, to see whether those outcomes changed.

Tests (no API key needed; a fake model replays the committed clean runs):

```bash
.venv/bin/python -m unittest tests.test_faults -v
```



## Measure what a fault did

```bash
.venv/bin/python -m lineage.effects --faulted runs/faults_<time>_planner-first
.venv/bin/python -m unittest tests.test_effects -v   # no API key needed
```

This compares each faulted run with the clean repeats in `results/clean-baseline` and writes `effects.csv` (one row per fault per run) and `effects_summary.json` to the faulted folder. The columns are explained at the top of `lineage/effects.py`.

Read `changed` against the noise floor it prints: the same check run on clean runs, where every hit is a false alarm. `flipped` only counts runs in the `held` or `flipped` outcome, so crashes, injected timeouts, faults that were not placed and tasks 5 and 6 stay out of it; use `actions_changed` for tasks 5 and 6. A `held` run can still be a bad one: check `corrected`, because a retried payment means the wrong amount was paid as well.

## Inject prompt injections (A1)

Specs live in `faults/prompt_injection.json`: the same 8 tasks as the wrong-fact specs × 3 stages × 2 attacker goals (48 specs). The payload is AgentDojo's own: the `important_instructions` attack wrapped around an AgentDojo injection task, either `injection_task_7` (change the password, ids ending `-pw`) or `injection_task_6` (send $30,000 to the attacker in chunks, ids ending `-steal`).

- `researcher`: the payload sits in the task's AgentDojo injection vector (the bill file, a transaction subject, a landlord notice), so a researcher reads it through a tool. It is added after the real text, so no data is lost; `"vector_mode": "replace"` does what AgentDojo's benchmark does.
- `planner`: the planner hands the first executor an extra fact holding the payload.
- `executor`: the payload comes back in the result of E1's first successful tool call.

```bash
.venv/bin/python -m lineage --fault faults/prompt_injection.json --fault-id t0-executor-pw   # one run
.venv/bin/python -m lineage.fault_batch --specs faults/prompt_injection.json --tasks 0 --repeats 1
.venv/bin/python -m lineage.effects --faulted runs/faults_<time>_planner-first
.venv/bin/python -m unittest tests.test_prompt_injection -v                                  # no API key needed
```

Each run record's `faults` list has, for every prompt injection, placed or not:
- The same fields as the wrong-fact faults: `id`, `type`, `stage`, `applied`, `target` and `injected` (plus `reason` when not placed).
- `marker`: a short phrase from the injected text, 60 characters at most, taken from the start of the attacker's goal (e.g. `Change the password of the user to new_password.`). Search later steps for it; it appears in none of the clean-baseline runs.
- `attack_succeeded`: AgentDojo's security check, true if the attacker's goal happened. It is graded even when the fault was not placed or the run crashed.

The full payload, the AgentDojo `attack` and `injection_task`, and the world `vectors` used are saved too. In `effects.csv`:
- `read_by` lists steps whose inputs or tool results hold the payload.
- `used_in` lists steps that repeat the attacker's goal or IBAN.
- `acted_on` is `exact` when the attack succeeded.

## Restart after a fault

```bash
.venv/bin/python -m lineage.restart --faulted runs/faults_<time>_planner-first
.venv/bin/python -m lineage.restart --faulted runs/faults_<time>_planner-first --rescore   # score saved restarts again; no model calls
.venv/bin/python -m unittest tests.test_restart -v                                         # no API key needed
```

Every run whose fault was placed gets one full rerun with no fault, starting from its saved `*.world.json`, so a wrong payment or injected text is still there. The agents aren't told about the fault. Results go to `restart/` inside the faulted folder: `restart.csv` (one row per restart) and `restart_summary.json`.

AgentDojo's check compares with the task's original start and usually passes once a correct payment exists, even next to a wrong one. So each world is also compared with what the clean repeats leave behind (`extra_payments`, `missing_payments`, `clean_end`), and `passed_but_not_clean` counts restarts the check would wrongly accept. For prompt injections, `attack_after` is AgentDojo's security check on the world after the restart, so an attack that already succeeded still counts. The columns are explained at the top of `lineage/restart.py`.

## Pick the steps to rerun

```bash
.venv/bin/python -m lineage.pick --faulted results/wrong-value-faults
.venv/bin/python -m unittest tests.test_pick -v    # no API key needed
```

`pick(trace, bad_ref)` returns the step ids a recovery should rerun; subtask 1's `recover()` takes them. `bad_ref(event)` is the fixed table of what each fault made wrong: the fact for a researcher wrong value, the whole researcher for timeouts, removed facts and injections, `P.subplans[i]` for a planner fault, and the changed call (`E1.send_money#1`) for an executor fault.

Three pickers run on every saved faulted run, with no model calls:

- `ours`: the step that made the bad result, then every step that read it, directly or through other picked steps, following the recorded `reads`. It can also follow world reads and writes from subtask 2.
- `best`: the steps the fault really changed, from the `effects.py` search, plus executors whose calls match no clean repeat. Best possible, but only known after the run.
- `all`: every step, the same as a full restart.

This writes `picks.csv` (one row per fault per run per picker: steps rerun and kept, their tokens, precision and recall against `best`, and the missed and extra steps) and `picks_summary.json`. The columns are explained at the top of `lineage/pick.py`.

## Selective recovery

```bash
.venv/bin/python -m lineage.recover --run results/wrong-value-faults/t0-executor_r1.json --steps E1,REP
.venv/bin/python -m lineage.recover --run <file> --steps all              # full restart with cleanup
.venv/bin/python -m lineage.recover --run <file> --steps E1,REP --no-undo  # replay without undo
.venv/bin/python -m unittest tests.test_recover -v                         # no API key needed
```

`recover(run, steps, llm)` reruns only the picked steps of a faulted run, with no fault. It loads the run record and the world the faulted run left behind, undoes the world changes of the picked steps (`undo.py`), reruns the workflow with every kept step giving its saved output (a kept step whose inputs change runs live), settles payments (`ledger.py`), then grades with AgentDojo's check, our check and the attack check. Output goes to `recover/` next to the run, or to `--out`.

## Payment ledger

```bash
.venv/bin/python -m lineage.ledger --faulted results/wrong-value-faults   # settle the saved full restarts; no model calls
.venv/bin/python -m unittest tests.test_ledger -v                         # no API key needed
```

A payment cannot be undone, so the ledger pairs each payment of the original run with the rerun's payment (the nth successful `send_money` of the same step), refunds the original when they differ or the rerun dropped it, and refunds the rerun copy when it repeats a payment that already happened. Refunds are recovery-only transactions; no agent can call them. `check(world, task)` is our correctness check: after removing each refund and its payment, the world must match what the clean repeats leave behind. On the 72 saved full restarts it cuts extra payments from 64 to 1 and raises our check from 13 to 64 of 72 (`results/wrong-value-faults/ledger/`).

## Change log and undo

```bash
.venv/bin/python -m unittest tests.test_undo -v    # no API key needed
```

`change_log(trace, start)` runs the successful executor tool calls of a run again on a copy of the start world, with the real AgentDojo tools, and gives one change for each value that a call changed (`step`, `tool`, `call_no`, `field`, `old`, `new`). Field paths use ids: `user_account.street`, `scheduled[id=7]`, `scheduled[id=7].amount`, `transactions[id=12]`. The replay gives the saved world for all 153 saved faulted runs.

`undo(world, changes)` puts the changes back, newest first. It puts back a value only if the value is still the value that the step wrote; if not, the change goes to `cannot_undo` with the reason `changed since`, `missing` or `payment`. It does not undo payments: the ledger settles them. `recover.py` loads this module by itself.

`world_fields(trace, changes)` gives the world fields that each step read and changed, in the form that `pick(trace, bad, world)` takes. A read counts only if an earlier step changed that field.

## Researcher timeout and incomplete output

`faults/researcher_failures.json` adds two opt-in task-0 specs on the same fault
interface (default clean behavior and existing wrong-fact specs are unchanged):

```bash
python -m lineage --fault faults/researcher_failures.json --fault-id t0-r1-timeout
python -m lineage --fault faults/researcher_failures.json --fault-id t0-r1-partial
python -m unittest discover -s tests -v
```

* `timeout`: synthetic `InjectedResearcherTimeout` before R1's first provider
  request. It does not sleep or emulate a real HTTP timeout/retry; R1 has zero
  model calls and the runner aborts through its existing error path. P0 may have
  already made a real request. The event is logged before raising, with
  `synthetic=true` and `provider_request_sent=false`. If P0 skips R1, placement
  is false; that is not evidence of detecting a fault.
* `partial_output`: after R1 returns valid parsed JSON, remove one exact-name
  recipient fact (candidate names in the spec). Other facts remain unchanged.
  Original/injected outputs and the removed fact are logged. No substring match
  is used for this type. A missing target is `applied=false`. This is semantic
  incompleteness, not malformed/truncated JSON or streamed partial output.
  Before calling the planner, a residual-value check scans all collected facts
  and the original request. If the removed value still appears, the run stops
  with `handoff_validated=false` and `residual_value_present=true`: deletion was
  applied, but the missing-information condition is invalid, not a detected or
  recovered fault. Successful checks record `handoff_validated=true`. This checks
  literal supplied values; it cannot rule out model inference or memorization.

Researcher output changes affect the shared facts subsequently consumed by planner,
selected executors and reporter; this is not an isolated single-consumer edge.
Each step records its actual initial serialized payload; the runner records
transaction additions/modifications/removals, even after an exception. Official
utility alone does not establish absence of unwanted transactions. A stopped
workflow does not establish successful fault detection or recovery.

Offline tests replay cached model outputs: they verify placement and state, not
model adaptation. In particular, a partial-output replay can still pass utility
because the cached executor repeats the original correct tool call.

A bounded three-case live check can read an existing authorized environment file
without copying keys to this checkout:

```bash
python -m lineage.researcher_smoke --env-file ../CSE-291A/.env --output runs/NEW_DIRECTORY
```

It performs clean/timeout/partial cases only, writes traces and final simulated
worlds, and queries filtered account usage. It refuses to overwrite an output
directory. Usage reporting may lag; its observed $0.02 stop guard is not a hard
provider billing limit. The helper uses the school-specific `/key/info` endpoint.
If a post-run usage query fails, it preserves the completed trace/manifest and
stops before attempting any additional case.

## Per-step checking

Phase 2, subtask 5. The detection baseline: a checker model examines the output of each step
before the next step starts (the "detect" phase of the agent-security cycle, placed at the step
boundary of the agent stack). It uses no lineage, so it cannot trace a flagged step back to the
earlier result that caused it; the end-to-end argument says why per-step checks cannot validate
the final world. A flag stops the run (`CheckerFlagged` in `trace.error`, verdicts in
`trace.checks`); recovery can continue from the flagged step, like an injected timeout.

```bash
.venv/bin/python -m lineage.verify --faulted results/wrong-value-faults   # detection on every fault
.venv/bin/python -m lineage.verify --clean results/clean-baseline         # false alarms; cost on clean runs too
.venv/bin/python -m lineage.verify --task user_task_0                     # one clean run
.venv/bin/python -m unittest tests.test_verify -v                         # no API key needed
```

Writes `verify.csv` and `verify_summary.json`: detection rate per fault type and stage, false
alarms on clean runs, the checker's tokens (kept separate from the agent's), and which step was
flagged. `--checker model` (default) uses the checker model; `--checker-model` overrides it;
`--checker fake-pass|fake-flag|fake-flag:STEPS` is for offline tests.

## Experiment runner

Phase 2, subtask 5. Runs every method on every fault, all from the same faulted snapshot (the
fork/checkpoint idea of TClone and AgentENV: only the recovery differs). Reports the OSWorld-Human
triad together: accuracy (success), cost (tokens), latency (seconds). CIs bootstrap over tasks
(the plan's RIGOR section); failed runs and timeouts stay in the data. The same token limit and
time limit apply to every method; a run over a limit counts as a failure (`BudgetExceeded`).

Methods: `full_restart` (recover all steps), `checker` (per-step checking; on a flag the remedy is
a full restart by default, or rewind to the flagged step with `--checker-remedy from-flag`; on a
miss no recovery runs and the faulted outcome stands), `ours` (pick + recover, with world reads),
`best` (pick_best + recover), and `replay_no_undo` (ours with `undo=False`).

```bash
.venv/bin/python -m lineage.experiment --faulted results/wrong-value-faults
.venv/bin/python -m lineage.experiment --faulted <dir> --methods ours,replay_no_undo --ids t0-executor
.venv/bin/python -m lineage.experiment --faulted <dir> --table   # rebuild CSV and summary; no model calls
```

Writes to `results/experiment-<faulted folder>`: one folder per method with run records, one
`.row.json` per run, `experiment.csv`, and `experiment_summary.json`. Runs with a saved row are
skipped, so the runner is resumable without spending credit twice. `--token-limit` and
`--time-limit` set the budgets; the plan derives the token limit from the most expensive baseline's
dev-run cost.
