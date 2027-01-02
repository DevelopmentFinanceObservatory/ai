# Planner eval

`harness-planner-entry-v1` runs the planner one entry at a time and compares a changed planner (an arm) with the planner as served. Use it to judge a change to what the planner is shown, such as its `plan` declaration, its instruction or a new requirement kind.

It calls the live planner model, so it never runs in CI. CI runs `validate.py` and the tests, which use no model and no network.

There are two kinds of run:

- **A recorded run** answers the planner from each task's recording. It reads nothing from dev, and shows whether plans are accepted, use the right kinds, and what they cost. It can say little about results, since a plan unlike the recorded ones asks for calls the recording lacks.
- **A live run** reads dev, runs each plan there and compares its result with the task's references. A decision to change the planner needs one.

## Add an arm

Add the arm to `arms.py`. An arm can edit each request the planner's client sends, so you can try a new declaration or instruction before writing it into the planner. A planner with another output shape runs as an arm with an entry that returns an `EntryRun`. `baseline` is the planner as served, and `baseline-replica` is the same planner again, whose difference from `baseline` shows the noise.

## Recorded run

Fill `.env` with `just env`. The run needs `GOOGLE_API_KEY`, and the services it starts need `LIVE_REFRESH_PRINCIPAL` to be set, though a recorded run never sends it. Then:

```bash
just eval-planner-entry baseline-replica
```

This runs the arm, `baseline` and `baseline-replica` on every task three times, interleaved, and writes `records.jsonl` and `summary.md` to `.results/<time>-<arm>/` in this directory. `python -m evals.planner_entry.run --help` lists the options. These need care:

- `--out <run>` resumes a run: finished entries are skipped and errors are tried again. It refuses when the model, code, thinking level, timeout or references have changed, so that one arm's records never mix two experiments.
- `--break` throws the arm's output away. Use it as a control: the summary has to show the arm compiling nothing.
- `--run-timeout` (300 s) ends an entry as `timeout`, which counts against the arm and is not tried again.
- `PLANNER_THINKING_LEVEL` is `LOW`, as served. A run at another level is another experiment.

## Live run

1. Start the proxy to dev's dfo-apis with `just apis-proxy`, and leave it running. Your gcloud account needs `roles/run.invoker` on `dfo-dev-apis`. The eval refuses an address that is not a proxy to a `dfo-dev-` service, so it never touches production.
1. Put `GOOGLE_API_KEY`, `LIVE_REFRESH_PRINCIPAL` and `DATASETS_FIRST_PARTY_PRINCIPAL` in `.env`, as `just env` does, or `APIS_SERVICE_ACCOUNT` and `APIS_ID_TOKEN_AUDIENCE` in place of the two principals ([maintainer notes](../../../../docs/development.md)).
1. Record the day's searches and references, then run on them the same UTC day:

```bash
uv run --env-file .env --package evals python -m evals.planner_entry.refresh --all
just eval-planner-entry ARM --live --recordings evals/src/evals/planner_entry/.results/recordings/<day>
```

The set has to be from the same day because definitions on dev move with each dfo-apis and graph release, and a correct plan bound to an old one is refused (`stat_var_family_moved`, `choice_required`). `--stale-recordings` runs on an older set anyway, and such a run cannot decide an arm.

`refresh` exits 1 when a recording or a reference failed, and prints each reason. A task without a reference scores `no_reference`. `moved.json` in the set shows where each pin of a reference plan went and why. Use `--only` to refresh single tasks into the day's set.

`run.py` exits 1 while an entry ended in an error, or a cell is unscored because dev failed. Run it again with the same `--out` to try those again. A bug in scoring stops the run with the arm, the task and the traceback. Fix it and resume.

## Decide

```bash
uv run --package evals python -m evals.planner_entry.decide --run <run> --arm ARM
```

`<run>` is the directory of one `run.py` invocation with all three arms and repetitions 1 to 3. The exit status is 0 when the arm is adopted, 1 when it is not, and 2 when the records cannot be decided, with the reason. To decide without a task that dev never let finish, name it with `--leave-out-task TASK`. Run the `--break` control first, to see a failing arm read as one.

The rule is fixed. `decide.RULE` has the same text, and a test fails when the two differ or the text changes without its hash.

```text
An arm is adopted over the baseline when every item holds. The baseline-replica arm,
run the same day, gives the A/A gap: the replica's figure minus the baseline's, taken
as an absolute value. The arm named is neither the baseline nor the replica. Only
repetitions 1 to 3 are read.

1. Net lost cases: the arm loses no more than 2 tasks net against the baseline.
2. Sign test: over the tasks the two arms disagree on, a one-sided exact sign test
   does not favour the baseline at p < 0.1.
3. Kinds: no task kind loses 2 or more tasks net.
4. Plan calls: the arm's mean plan calls per entry is 1.4 or lower.
5. p90 wall time: the arm's is no higher than the baseline's plus the A/A gap. An
   entry's wall time is its draft, from start to the plan's recording, plus its
   translation, so a stall after the plan is recorded costs no arm.
6. Long reasoning: the share of entries thinking 2,000 tokens or more is no
   higher than the baseline's plus 2 points plus the A/A gap. An entry
   with a model call whose answer never arrived counts as long, in every arm.

A task passes on more than half of its repetitions; a task with a first-proposal
refusal passes when its run ends in that refusal and an ask of the user.

An entry has three stages, each with its own fault rule. A fault is a call that
raised, a degraded fetch, an answer saying a later try may differ (transient or
internal), a dataset frame lost, or an answer frame not held.

- Draft: the model, the planner's tool calls and admission. A fault here voids the
  attempt, which is run again from the model. A draft with no fault belongs to its arm
  however it ended: no plan, a timeout, a refusal, a plan.
- Translation: a function of the recorded plan. A fault runs the same plan through
  translation again, with no model call, up to 3 times.
- Run: a function of the compiled workflow. A verdict is a match, a mismatch, or a
  stop the executor calls data, seen with no fault. Anything else runs the same plan
  again. 2 runs that stop the same way with no fault seen, or 3 that stop with no
  fault seen, are lost by the arm, whatever faults came between; a fault buys a run, up
  to 6 in all, and a plan that reaches neither is unscored. Two arms that compile one
  workflow share one verdict, kept against the digest of the task's references. A
  plan whose translation stopped with no fault seen is lost by its arm.
- A provider transient from the model (429, a 5xx, a connection or read error) is a
  fault of the draft and voids the attempt. Any other exception of the draft (a 4xx, a
  first-chunk timeout, an empty response) and a plan that fails to validate are lost by
  the arm, as a timeout is. An exception in scoring that is neither aborts the run and
  charges no arm.

A refusal is dev's, not the arm's, when the executor calls its cause transient or the
harness's, or its code is internal, in the draft and in the run alike. Every workflow
runs, one named in a reference file included, so a drift of the data moves every arm.

A cell still faulted after its attempts is unscored and counts for no arm. The records
are not decided while one is left, or while a cell has only error records, unless
`--leave-out-task` names its task, which drops the task from all three arms, is
printed in the decision, and is refused above 10% of the tasks scored in
all three arms. The records are also not decided when fewer than 30 tasks have a
scored result in all three arms, while a cell missed its recording, while a lost or
won task has no kind, while a record lacks its plan calls, its draft time or its
treatment, or when the arms differ in treatment (surface, recording set, references,
day, model, revision, thinking level, run timeout). They are one run: the
records of an arm hold one experiment, each cell one scored record, every task
repetitions 1 to 3 in each arm, and each task the same inputs in every arm. They are
refused when the treatment states stale recordings, and when the arm voids a larger share
of its attempts than the baseline by more than the replica's gap from the baseline.
```

## Read the summary

Errors, entries that asked for something their recording lacks, and tasks whose arms saw different inputs are left out of every figure and listed apart. Check their number first.

| Figure                                     | What it tells you, and what it does not                                                                                                   |
| ------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------- |
| First proposal accepted                    | The first plan met the contract. It says little about whether the plan answers the user.                                                  |
| Kind pass                                  | The plan used the requirement kinds the task expects. Another correct decomposition can fail it.                                          |
| Result match                               | The plan computed what a reference plan does. Live runs only.                                                                             |
| Unasked units                              | The plan set a currency or price basis nobody asked for. It does not check a unit that was asked for.                                     |
| Years as the task expects                  | The plan added up several years only where the task asks for one figure over them.                                                        |
| Refusal tasks, new questions, plan changes | Tasks that should end in a refusal and a question, or that start from a user's change to a plan card. They are outside the other figures. |
| Generations, tokens, wall time             | Costs of finished entries. A timeout counts at its full wall time.                                                                        |

"Paired against the baseline" gives the tasks each arm won and lost, with a sign test and an interval. A "Switch triggers" row that fired means that the arm is worse than the baseline by more than the limit in `summarise.triggers`. A turn-budget alarm can fire in identical arms, since one stalled model call causes it.

The tasks were chosen to separate the requirement kinds, so a pass rate here says nothing about production's. An entry is measured up to its first compiled plan, and has the whole turn budget, part of which the orchestrator spends first in production.

To rebuild a summary from records:

```bash
uv run --package evals python -m evals.planner_entry.summarise --records <run>/records.jsonl --arm ARM --out <run>
```

### Replay recorded drafts

This sends the drafts of earlier runs through the current planner code with no model, and shows what a change to lowering or admission does to them:

```bash
uv run --package evals python -m evals.planner_entry.replay_drafts --records <run> --recordings <set> --arms baseline
```

`<set>` is the recordings directory the run read. The report says where each draft stopped and on which code. `unreplayable` means that the record has no answer for a tool call the draft followed, and says nothing about the code. With `--corpus <name>` the command compares the result with a stored figure: it exits 1 when fewer drafts are admitted or more are refused as `invalid_plan`, and 2 when another number of drafts replays, as when a path names the wrong run.

## Compare with a stored baseline

`--baseline-records <file>` sets an arm against the baseline of an earlier run without running it again, and `--baseline-langfuse '<name>'` against one that was pushed to Langfuse. Both are for the summary only, and `decide.py` refuses such a run. The two runs met the model at different times, so do not read much into their difference in wall time. A task whose inputs have changed since is left out, and records of an older schema are refused. Run the baseline again in both cases. Name an arm other than `baseline`.

To share a run, add `--push` or push its directory later:

```bash
just eval-planner-entry-push evals/src/evals/planner_entry/.results/<run>
```

This needs the `LANGFUSE_*` keys of the "DFO website" project in `.env`. It prints the name of each experiment, which is the name to give `--baseline-langfuse`, and fails unless everything it sent shows in Langfuse within 180 s. Pushing again sends only what is missing. To write a pushed experiment to a file:

```bash
uv run --env-file .env --package evals python -m evals.planner_entry.langfuse_store pull '<name>' --out <file>
```

## Change the tasks

Each task is a directory, `cases/<kind>/<id>/`, with `task.json`, its recording and `answers/`, its `reference.json` and its `amendments/`. The fields that are not obvious from their names (`recordings.Task`, `recordings.Amendment`):

| Field                                                   | Value                                                                                                                                          |
| ------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| `kind`                                                  | The requirement kind the task is filed under, which a correct plan uses.                                                                       |
| `origin`                                                | `pilot`, `trace <session id>` or `authored`.                                                                                                   |
| `required_kinds`, `required_one_of`, `acceptable_kinds` | Kinds a correct plan must use, kinds it must use one of, and every kind it may use.                                                            |
| `neighbour`                                             | The kind the task is most easily mistaken for, and what tells them apart.                                                                      |
| `unit_asked`                                            | Whether the question or the brief names a unit.                                                                                                |
| `user_message_searched`                                 | Whether each search sends the question too, as a served turn does, so that Search applies a scope it states.                                   |
| `first_proposal_refusal`                                | The refusal a correct first plan gets, when the task should end in it and a question to the user.                                              |
| `period_reduction`                                      | `across_years` when the plan turns several years into one figure, otherwise `none`.                                                            |
| `reference_payload`, `alternative_payloads`             | The correct plans. Together they use exactly `acceptable_kinds`. An alternative that treats the years otherwise states its `period_reduction`. |
| `picks`                                                 | Options the task's words choose that Search's reader does not find in them.                                                                    |
| `new_question_in` (amendment)                           | Which message a new question may hand back: `amendment`, `answer` or `none`.                                                                   |
| `removes_asks` (amendment)                              | The asks a plan change removes. `reference_payload` is then the whole plan with the change applied.                                            |

When you write or trace a task:

- Mark an ask `across_years` when the question wants one figure or ranking over several years together. Follow the task's `question`, whatever the traced ask says.
- Keep a search part that found nothing if the orchestrator would plan over it. Served turns have them too.
- Leave out a traced task whose orchestrator answered a different question from the user's. It measures the orchestrator.
- List every other correct plan in `alternative_payloads`, or a correct arm fails the task.

Then check it, with no model call. `LIVE_REFRESH_PRINCIPAL` has to be set for this, in `.env` or the shell, and any value does:

```bash
just eval-planner-entry-validate --only <id>
just eval-planner-entry-validate
```

The second command also checks that the set as a whole covers each kind. `no recording for <call>` means that the task asks for something new, so record it.

### Record the answers

```bash
just eval-planner-entry-record
```

This records the tasks whose recording is missing, stale or incomplete, and deletes recordings no task uses. It needs `just apis-proxy`, or another dfo-apis at port 8083, and the same principals as a live run. It prints a task it could not record and leaves it unsaved. Record a task again only to take in a change to Search or the guides, and run the baseline again afterwards, since its inputs have changed.

After a change to a recording or to what a reference plan compiles to, write the calculations that data-mcp's tests compile. This uses no model:

```bash
just eval-planner-entry-calculations
```

### Before the version 1 Graph routes are retired

Run `just eval-planner-entry-validate --require-v2-graph-links`. It lists the recordings that still have version 1 Graph links. Record those tasks again with `--only` against a dfo-apis that serves version 2.

`--offline-v2-graph-fixture` checks the two health sector tasks against the version 2 answers in `graph_v2_fixture.json`, with no network:

```bash
just eval-planner-entry-validate --offline-v2-graph-fixture --only aggregate-health-population-oda-germany-by-sector,aggregate-health-population-oda-kenya-by-sector
```
