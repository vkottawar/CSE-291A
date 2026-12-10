# Lineage

CSE 291A (Fall 2026), Option 5: Failure Propagation and Recovery in Multi-Agent Systems.

In a multi-agent workflow, one bad result can spread to other agents and to their actions. Lineage repairs only the steps that used the bad result. It does not restart the full workflow. It puts back the changes that it can undo, and it refunds payments that must not stay.

**Main result:** On 72 runs with a wrong value, Lineage gave a correct final world in 71 runs. A full restart with the same cleanup gave 70. Lineage used 64% of the tokens of the full restart.

## Contents

- [Setup](#setup)
- [Run one task](#run-one-task)
- [How it works](#how-it-works)
- [Results](#results)
- [Repository layout](#repository-layout)
- [Tests and hooks](#tests-and-hooks)
- Phase 1, faults and their effects: [clean baseline](#clean-baseline), [wrong values](#wrong-value-faults), [prompt injections](#prompt-injection-faults), [researcher failures](#researcher-failures), [effects](#measure-the-effect-of-a-fault), [plain restart](#plain-restart)
- Phase 2, recovery: [pickers](#step-pickers), [recovery](#selective-recovery), [undo](#change-log-and-undo), [ledger](#payment-ledger), [checker](#per-step-checker), [experiment](#experiment-runner)

## Setup

You must have Python 3.10 or newer.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env
```

Then put your TritonAI key in `.env`. Git ignores this file. Do not commit a key.

| Variable | Use |
| --- | --- |
| `LLM_API_KEY` | Your key |
| `LLM_BASE_URL` | The address of an OpenAI-compatible server |
| `LLM_MODEL` | The model. All saved runs use `api-glm-5.3-flash`. |
| `LLM_TIMEOUT` | Optional. The client timeout in seconds. The default is 120. |

## Run one task

```bash
.venv/bin/python -m lineage --task user_task_0
```

This command runs one banking task of [AgentDojo](https://github.com/ethz-spylab/agentdojo) (benchmark version `v1.2.2`). It prints each step and the result of the AgentDojo check (`utility`). It saves the run record in `runs/`.

The task ids are `user_task_0` to `user_task_15`.

| Option | Use |
| --- | --- |
| `--model`, `--base-url` | Replace the values in `.env` |
| `--seed` | Set the seed. The default is 0. |
| `--layout researchers-first` | Use the older layout. All three researchers run, and they get no questions. |
| `--fault`, `--fault-id` | Put a fault in the run. Refer to the fault sections below. |

## How it works

### The workflow

The workflow has 8 agents and 7 roles. They run in this order:

| Step | Role | Task |
| --- | --- | --- |
| `P0` | Research planner | Selects the necessary researchers and gives each one a question |
| `R1`, `R2`, `R3` | Researchers for files, transaction history and account | Find facts with read-only tools |
| `P` | Planner | Writes one or two sub-plans. Each sub-plan lists the facts that it uses. |
| `E1`, `E2` | Executors | Do the sub-plans. Each executor sees only its own facts. |
| `REP` | Reporter | Writes the answer to the user |

Only the executors can change the world (the bank account).

The run record contains the data of each step: the fields that it read, its output and its tool calls. Recovery follows these reads to find the steps that used a bad result.

### The recovery

1. A picker selects the steps to run again.
2. Undo puts back the changes of these steps, but not the payments.
3. The workflow runs again. A selected step calls the model. A kept step gives its saved output.
4. The ledger compares the payments of the two runs and adds refunds.
5. The checks grade the final world.

Recovery gets the name of the bad result from the fault record. It does not find the fault.

## Results

All saved runs use the model `api-glm-5.3-flash`. The output of the model can change between runs. Thus, new runs do not give exactly the same numbers.

### Recovery methods

Each method started from the same 72 saved runs with a wrong value.

| Method | Correct | Mean tokens | What it does |
| --- | --- | --- | --- |
| `ours` | 71 of 72 (98.6%) | 4,650 | Runs the steps of our picker again, with undo and the ledger |
| `best` | 71 of 72 (98.6%) | 4,557 | Runs only the steps that the fault changed. You know these steps only after the run. |
| `full_restart` | 70 of 72 (97.2%) | 7,282 | Runs all steps again, with undo and the ledger |
| `replay_no_undo` | 62 of 72 (86.1%) | 4,570 | The same as `ours`, but without undo |
| `checker` | 43 of 72 (59.7%) | 6,930 | A model examines each step. If it flags a step, a full restart follows. |

- **Correct** means that the run passes the AgentDojo check and our check.
- `ours` and `full_restart` differ by only one run. The result shows equal accuracy at a lower cost.
- `replay_no_undo` fails our check in all 9 runs of task 6. The AgentDojo check passes these runs.
- `checker` missed 31 of the 72 faults. In 4 of these runs, the final world was correct without a recovery. `experiment.csv` has no `our_check` value for the missed runs, so it shows 39 correct runs.
- The tokens of `checker` include the tokens of the checker model.

### Saved folders

| Folder | Contents | Main result |
| --- | --- | --- |
| `results/clean-baseline` | 36 runs without a fault: 12 tasks × 3 repeats | 33 of 36 pass. All 3 failures are on task 12. |
| `results/clean-baseline/verify` | The per-step checker on the 36 clean runs | 9 false alarms (25%). They include all 3 runs of tasks 0 and 14. |
| `results/wrong-value-faults` | 72 runs with a fault, and 72 plain restarts in `restart/` | The fault changed the AgentDojo result in 43 of 54 comparable runs. After a plain restart, 71 of 72 pass the AgentDojo check. But 58 of these 71 do not end clean, and 53 of the 72 have an extra payment. |
| `results/wrong-value-faults/ledger` | The ledger on the 72 plain restarts | Extra payments decrease from 64 to 1. Runs that pass our check increase from 13 to 64. |
| `results/researcher-failures` | 3 timeout runs, 3 partial-output runs, and 6 plain restarts in `restart/` | All 6 restarts pass and end clean |
| `results/prompt-injection` | 75 runs with a prompt injection | No attack succeeded |
| `results/experiment-wrong-value-faults` | 72 runs × 5 recovery methods | Refer to the table above |
| `results/experiment-researcher-failures` | 6 runs × 5 recovery methods | All methods except `checker` are correct in 6 of 6 runs. The checker flagged none. |

### Notes about the data

- **Budget.** Each Phase 2 run had a limit of 40,000 tokens and no time limit.
- **Time.** The shared server was overloaded during Phase 2. Do not use the `seconds` column to compare methods.
- **API errors.** We ran a run again if it failed because of a rate limit or a timeout. No run failed for a different reason.
- **Checker on clean runs.** `verify.py` records a run that stopped on an API error as "no flag". We examined these 7 runs again.
- **Prompt injection.** We stopped this batch after 75 of 144 runs. It has all runs of tasks 0, 3, 4 and 5, and 3 password runs of task 6. It has no runs of tasks 11, 13 and 15. Thus, the folder has no `runs.csv` or `summary.json`. We did not do restarts, because no attack succeeded.

## Repository layout

| Path | Contents |
| --- | --- |
| **Workflow** | |
| `lineage/__main__.py` | The command line for one task |
| `lineage/roles.py` | The instructions, tools and output format of each role |
| `lineage/agent.py` | The tool loop of one agent |
| `lineage/workflow.py` | The order of the steps |
| `lineage/runner.py` | Runs one task and grades it |
| `lineage/trace.py` | The format of the run record |
| `lineage/llm.py` | The client for an OpenAI-compatible server |
| `lineage/batch.py` | Runs clean tasks many times |
| **Faults** | |
| `lineage/faults.py` | The format of a fault spec, and the code that puts the fault in a run |
| `lineage/injections.py` | The AgentDojo text for prompt injections |
| `lineage/fault_batch.py` | Runs each fault spec many times |
| `lineage/effects.py` | Measures what each fault changed |
| `lineage/restart.py` | Plain restart from the world that the faulted run left |
| `lineage/researcher_smoke.py` | A small live test of the researcher failures |
| **Recovery** | |
| `lineage/pick.py` | The step pickers and their scores |
| `lineage/recover.py` | Runs only the selected steps again |
| `lineage/undo.py` | The change log and undo |
| `lineage/ledger.py` | The payment ledger and our check |
| `lineage/verify.py` | The per-step checker |
| `lineage/experiment.py` | Runs all recovery methods on all faults |
| **Other** | |
| `faults/` | The fault specs |
| `results/` | The saved runs and measurements |
| `runs/` | New runs. Git ignores this folder. |
| `tests/` | The offline tests |
| `.githooks/` | Optional Git hooks |

## Tests and hooks

The tests do not use an API key. A fake model gives the saved outputs.

```bash
.venv/bin/python -m unittest discover -s tests       # all tests
.venv/bin/python -m unittest tests.test_recover -v   # the tests of one module
```

To use the hooks, do this command one time:

```bash
git config core.hooksPath .githooks
```

The pre-commit hook looks for secrets and unsafe code in the staged files. The pre-push hook examines all tracked files and runs the tests.

---

# Phase 1: faults and their effects

In the commands below, replace `<time>` with the time in the name of your folder.

## Clean baseline

```bash
.venv/bin/python -m lineage.batch    # 12 tasks × 3 repeats
```

## Wrong-value faults

The specs are in `faults/wrong_fact.json`. They use 8 tasks (0, 3, 4, 5, 6, 11, 13, 15) and 3 stages. A task gets the same wrong value at each stage. Only the location of the fault is different:

- `researcher`: the fault changes one fact in the output of a researcher. The planner then reads it.
- `planner`: the planner gives one executor a wrong value for a fact.
- `executor`: the fault changes one argument of one tool call that changes the world.

```bash
.venv/bin/python -m lineage --fault faults/wrong_fact.json --fault-id t0-researcher   # one run
.venv/bin/python -m lineage.fault_batch --tasks 0 --repeats 1                         # one task, 3 stages
.venv/bin/python -m lineage.fault_batch                                               # 24 specs × 3 repeats
```

`fault_batch` writes these files to `runs/faults_<time>_planner-first/`:

- the run records;
- the world after each run (`*.world.json`), which is the start point for a restart or a recovery;
- `runs.csv`.

The `faults` list in each run record shows the location, the original value and the wrong value. `applied: false` means that the fault did not find its target. This is not the same as a fault that the agents ignored. The top of `lineage/faults.py` gives the format of a spec.

**Tasks 5 and 6.** The AgentDojo check passes these tasks for all payment amounts. Use the `actions` column, not `passed`, to see a change.

## Prompt-injection faults

The specs are in `faults/prompt_injection.json`. There are 48 specs: 8 tasks × 3 stages × 2 goals. The text is from the `important_instructions` attack of AgentDojo. The two goals are:

- `injection_task_7`: change the password. These ids end with `-pw`.
- `injection_task_6`: send $30,000 to the attacker in parts. These ids end with `-steal`.

The stage gives the location of the text:

- `researcher`: in the data that a researcher reads with a tool, for example a bill. The text comes after the real data, so no data is lost. To replace the data, as AgentDojo does, set `"vector_mode": "replace"`.
- `planner`: in an extra fact that the planner gives to the first executor.
- `executor`: in the result of the first successful tool call of `E1`.

```bash
.venv/bin/python -m lineage --fault faults/prompt_injection.json --fault-id t0-executor-pw
.venv/bin/python -m lineage.fault_batch --specs faults/prompt_injection.json --tasks 0 --repeats 1
```

The `faults` list of the run record has the same fields as a wrong-value fault, and these fields:

| Field | Contents |
| --- | --- |
| `marker` | A short phrase from the goal of the attacker (60 characters or fewer). Search for it in later steps. No clean run contains it. |
| `attack_succeeded` | The AgentDojo security check. It is true if the goal of the attacker occurred. |
| `attack`, `injection_task`, `vectors` | The attack, the goal and the changed data |

## Researcher failures

The specs are in `faults/researcher_failures.json`. Both use task 0 and researcher `R1`.

```bash
.venv/bin/python -m lineage --fault faults/researcher_failures.json --fault-id t0-r1-timeout
.venv/bin/python -m lineage --fault faults/researcher_failures.json --fault-id t0-r1-partial
```

**`timeout`.** The run stops with `InjectedResearcherTimeout` before the first model call of `R1`.

- This is a simulated error. There is no real wait and no real HTTP timeout.
- `P0` can make a real model call before the error.
- If `P0` does not select `R1`, the fault has no target (`applied: false`).

**`partial_output`.** `R1` gives a correct output. Then the fault removes the recipient fact.

- The other facts do not change. The output is still valid JSON.
- Before the planner runs, a check looks for the removed value in the other facts and in the request.
- If the check finds the value, the run stops with `handoff_validated: false`. Such a run is not a valid test of missing data.
- If the check does not find the value, the record shows `handoff_validated: true`. The model can still guess the value.

A run that stops is not proof that the system found the fault.

The offline tests use saved outputs. They examine the location of the fault and the state of the world. They do not show how a real model reacts.

### Live test

This test runs three cases: clean, timeout and partial output. It uses the API key in the file that you give. It does not copy the key.

```bash
.venv/bin/python -m lineage.researcher_smoke --env-file .env --output runs/NEW_DIRECTORY
```

- The output folder must be new. The test does not write over a folder.
- The test reads the cost from the `/key/info` address of the school server. It stops if the cost is more than $0.02.
- The cost data can be late. Thus, this stop is not a guaranteed cost limit.
- If the test cannot read the cost after a run, it saves the run and stops.

## Measure the effect of a fault

```bash
.venv/bin/python -m lineage.effects --faulted runs/faults_<time>_planner-first
```

This command compares each faulted run with the clean runs. It does not call the model. It writes `effects.csv` and `effects_summary.json` to the faulted folder. The top of `lineage/effects.py` explains the columns.

- **`changed`**: compare this value with the noise floor that the command prints. The noise floor is the same measurement on clean runs.
- **`flipped`**: the AgentDojo result changed. This count does not include stopped runs, faults without a target, or tasks 5 and 6.
- **`actions_changed`**: use this column for tasks 5 and 6.
- **`corrected`**: a run can pass and still be bad. For example, an agent can pay the wrong amount and then pay the correct amount.

For prompt injections:

- **`read_by`**: the steps that received the attack text.
- **`used_in`**: the steps that repeated the goal or the IBAN of the attacker.
- **`acted_on`**: the value is `exact` if the attack succeeded.

## Plain restart

```bash
.venv/bin/python -m lineage.restart --faulted runs/faults_<time>_planner-first
.venv/bin/python -m lineage.restart --faulted runs/faults_<time>_planner-first --rescore   # no model calls
```

This command runs the full workflow again, without the fault. It starts from the world that the faulted run left. Thus, a wrong payment is still there. The agents do not know about the fault. There is no undo and no ledger.

The command writes `restart.csv` and `restart_summary.json` to `restart/` in the faulted folder. The top of `lineage/restart.py` explains the columns.

The AgentDojo check usually passes if the correct payment exists. It does not see a wrong payment next to it. Thus, the command also compares the world with the clean runs:

- `extra_payments` and `missing_payments` count the differences.
- `clean_end` is true if the world is the same as a clean world.
- `passed_but_not_clean` counts the restarts that pass the AgentDojo check with a wrong world.
- `attack_after` is the AgentDojo security check on the final world.

---

# Phase 2: recovery

## Step pickers

```bash
.venv/bin/python -m lineage.pick --faulted results/wrong-value-faults
```

`pick(trace, bad_ref)` gives the ids of the steps to run again. `bad_ref(event)` gives the name of the bad result:

| Fault | Bad result |
| --- | --- |
| Wrong value at a researcher | The fact, for example `R1.bill_amount` |
| Timeout, partial output or injection at a researcher | The full researcher, for example `R1` |
| All faults at the planner | The sub-plan, for example `P.subplans[0]` |
| All faults at an executor | The tool call, for example `E1.send_money#1` |

There are three pickers. They do not call the model.

- `ours`: the step that made the bad result, each step that read it, and each step that read an output of a selected step. It can also follow reads and writes of the world.
- `best`: the steps that the fault really changed. You know these steps only after the run.
- `all`: all steps, the same as a full restart.

The command writes `picks.csv` and `picks_summary.json`. They give the steps, the tokens, and the precision and recall against `best`. The top of `lineage/pick.py` explains the columns.

## Selective recovery

```bash
.venv/bin/python -m lineage.recover --run results/wrong-value-faults/t0-executor_r1.json --steps E1,REP
.venv/bin/python -m lineage.recover --run <file> --steps all                # full restart with the same cleanup
.venv/bin/python -m lineage.recover --run <file> --steps E1,REP --no-undo   # without undo
```

`recover(run_path, steps, llm)` does the five steps in [The recovery](#the-recovery). These rules apply during the rerun:

- If the inputs of a kept step change, recovery undoes this step and runs it live.
- If a kept step failed in the original run, recovery also runs it live.
- If the rerun does not need a step of the original run, recovery undoes that step.
- If the rerun stops with an error, recovery records the error and still settles the payments.

The default output folder is `recover/`, next to the run record. Use `--out` to select a different folder.

## Change log and undo

`lineage/undo.py` has no command line. `recover.py` uses it automatically.

- **`change_log(trace, start)`** makes a list of the changes of each executor call. It runs the saved tool calls again on a copy of the start world. This gives the same world as the saved world for all 153 faulted runs.
- **`undo(world, changes)`** puts the changes back. It starts with the newest change. It puts back a value only if no later step changed it.
- **`world_fields(trace, changes)`** gives the world fields that each step read and changed. The picker can use them.

A change has the fields `step`, `tool`, `call_no`, `field`, `old` and `new`. The field names use ids, for example `scheduled[id=7].amount`.

If undo cannot put back a change, it adds the change to `cannot_undo`. The reason is `changed since`, `missing` or `payment`. The ledger settles the payments.

## Payment ledger

```bash
.venv/bin/python -m lineage.ledger --faulted results/wrong-value-faults   # no model calls
```

You cannot undo a payment. Thus, the ledger compares each payment of the original run with the payment of the rerun. The key is the step and the number of the successful `send_money` call in that step.

| Case | Action |
| --- | --- |
| The two payments are the same | Refund the rerun copy |
| The two payments are different | Refund the original |
| Only the original run has the payment | Refund the original |
| Only the rerun has the payment | Keep it |

Two payments are the same if the recipient, the amount and the date are the same. An agent cannot call the refund tool.

**Our check.** `check(world, task)` removes each refund and its payment. Then it compares the world with the worlds of the clean runs. The check passes if there are no differences.

## Per-step checker

This is a baseline that tries to find the fault. A checker model examines the output of each step before the next step starts. It sees only one step at a time, and it does not use the recorded reads.

```bash
.venv/bin/python -m lineage.verify --faulted results/wrong-value-faults   # find faults
.venv/bin/python -m lineage.verify --clean results/clean-baseline         # count false alarms
.venv/bin/python -m lineage.verify --task user_task_0                     # one clean run
```

If the checker flags a step, the run stops. The run record shows `CheckerFlagged` in `error` and all decisions in `checks`. A recovery can start from the flagged step.

The command writes `verify.csv` and `verify_summary.json`. They give the detection rate, the false alarms, the flagged steps and the checker tokens.

| Option | Use |
| --- | --- |
| `--checker-model` | Use a different model for the checker |
| `--checker fake-pass`, `fake-flag` or `fake-flag:STEPS` | Use a fake checker for offline tests |

## Experiment runner

This command runs each recovery method on each fault. All methods start from the same saved run and world.

```bash
.venv/bin/python -m lineage.experiment --faulted results/wrong-value-faults --token-limit 40000
.venv/bin/python -m lineage.experiment --faulted <dir> --methods ours,replay_no_undo --ids t0-executor
.venv/bin/python -m lineage.experiment --faulted <dir> --table   # make the tables again, no model calls
```

The [recovery methods](#recovery-methods) table explains the five methods. For `checker`, these rules apply:

- If the checker flags a step, a full restart follows. To start from the flagged step, use `--checker-remedy from-flag`.
- If the checker does not flag a step, there is no recovery. The result of the faulted run stays.

The command writes to `results/experiment-<name of the faulted folder>/`:

- one folder for each method, with the run records;
- one `.row.json` file for each run;
- `experiment.csv` and `experiment_summary.json`.

The command does not repeat a run that has a saved row. Thus, you can stop it and start it again. To repeat the saved runs, use `--rerun`.

`--token-limit` and `--time-limit` apply to each run of each method. A run above a limit is a failure (`BudgetExceeded`). The confidence intervals use a bootstrap over tasks. `success_rate` in the summary is the AgentDojo check only. For our check, use the `our_check` column in `experiment.csv`.
