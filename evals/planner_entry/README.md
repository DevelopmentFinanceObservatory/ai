# evals/planner_entry: harness-planner-entry-v1

A paired eval of the planner, one entry at a time. It measures how often the planner's first plan is accepted, whether its plans use the right requirement kinds, and what an entry costs in model calls, tokens and time. Use it to judge a change to what the planner is shown, such as its `propose_plan` declaration or a new requirement kind, against the planner as served.

It calls the live planner model, so it never runs in CI. CI runs `validate.py`, which needs no model and no network (`services/harness/tests/test_planner_entry_eval.py`).

## Run it

```bash
just eval-planner-entry baseline-replica
```

That runs the arm, the baseline and the baseline-replica on every task, three times each, interleaved in one invocation, and writes `evals/planner_entry/.results/<time>-<arm>/records.jsonl` and `summary.md`. A run of the three arms is 918 entries (102 tasks, amendments included, three arms, three repetitions), four in flight at a time by default. `--only` takes task ids, `--reps` and `--concurrency` what they say. `--break` runs the arm as a control whose output is thrown away before it is translated (`run.broken`), so its summary has to show it compiling nothing and fire the `Compiled` trigger.

Pass `--out` with an earlier run's directory to resume it: finished runs are skipped and errors retried. Each record carries a `planner_runner` field, always `pydantic_ai`, and a fingerprint of its arm's treatment (`run.experiment`: the arm, the model, the code, the turn budget and prefix cache, `planner_runner`, `--run-timeout`, the translation every entry runs, the digest of the reference files, and `--break`), and a resume is refused when the directory holds runs of the same arm under another one, so one arm's runs never mix two experiments. The code is the commit, marked `+dirty.<digest>` when `services/harness/src`, `packages` or this eval differs from it, the digest covering the difference.

An entry still running after `--run-timeout` (300 s) is scored as `timeout` with that wall time and not retried, so it counts in the latency figures. A timeout raised inside the entry, such as the model client's own, is an error and is retried.

The arms live in `arms.py`. `baseline` is the planner as served, and `baseline-replica` is the same planner under a second name, for the A/A run that shows the noise floor. An arm edits each request the planner's google-genai client is sent (`entry.RequestEdit`), so add one there to try a declaration or instruction change before writing it into the planner. An arm also names its entry (`Arm.entry`, an `entry.Entry` taking the task, its recording and an `entry.EntrySurface`), `entry.baseline_entry` by default, so a planner that writes another output shape runs as an arm with an entry of its own that returns an `entry.EntryRun`: its output, whether translation compiled it, the plan it became, and its generations, tokens and wall time. A request sent against the prefix cache carries no system instruction or tools, so an edit of either is made on the cache's create, and each arm with edits gets a prefix cache of its own.

`minimal` runs the minimal planner (`planner.minimal`) through its own entry, `minimal_entry.py`, and fills every field of `entry.EntryRun` the baseline's entry fills. `replay_drafts.py` replays the drafts runs of it recorded through Studio's adapter with a scripted model, answering each tool call with the answer the run recorded for it, and reports where each stopped and on which code; a draft after a tool call the record holds no answer for stops `unreplayable`.

An A/A run at b77afb2d put the two arms +1.1% [-4.0%, +6.2%] apart in first-proposal acceptance, level in kind pass, and 3.0 s apart in p90 wall time. At three repetitions, a change has to move acceptance by more than about 5 points to show.

`--baseline-records` and `--baseline-langfuse` (below) set an arm against stored baseline records in the summary only, which a decision never reads. `run.py` refuses them with the arm `baseline`, whose stored runs would replace the new ones.

```bash
just eval-planner-entry baseline-replica --baseline-records evals/planner_entry/.results/<base run>/records.jsonl
```

The two runs then meet the model at different times, so read their wall-time difference with that in mind. Each record also carries a digest of what the planner was shown (`entry.inputs_digest`: the question, searches, brief, asks, and the recorded searches and answers), and the summary leaves out and lists any task whose runs were shown different inputs, such as a task edited or recorded again between the two runs. An ask marked `across_years` changes its task's digest and an unmarked ask leaves it as it was, so a baseline stored before asks carried the mark pairs on the tasks that mark none. A baseline stored before a task's `searches` took `parts` and `text` pairs with no task, because the digest covers them, and must be run again.

## Run it on dev

A run needs a model key and, to translate and score plans, deployed dev. The eval reads dev only through a local proxy and refuses any other host or any listener that is not a proxy to a `dfo-dev-` service, so a run never touches prod.

1. Start the proxy to dev's dfo-apis, which authenticates as your gcloud account: `just apis-proxy`. It listens on `DFO_APIS_URL` (`http://localhost:8083`). A loopback URL is the only one `--live` accepts.
1. Put `GOOGLE_API_KEY` in `.env`; `just eval-planner-entry` loads it. The planner reasons at `LOW`, the level it is served at (`PLANNER_THINKING_LEVEL`, default `LOW`); a run at another level is a different experiment and cannot resume or pair with one at `LOW`.
1. Refresh the searches and references on dev, then run against that set:

```bash
uv run --package harness python evals/planner_entry/refresh.py
just eval-planner-entry baseline --live --recordings evals/planner_entry/.results/recordings/<day>
```

A live run replays the orchestrator's searches from the set, serves the planner's tool calls and the translation from dev, and scores each plan by running it on dev against the task's references. The eval has no `--base-url` and sends no bearer token, since it runs the planner in process and calls dev's apis through the proxy rather than the deployed harness.

A run that decides an arm is one `run.py` invocation: it runs the arm, `baseline` and `baseline-replica` interleaved, repetition by repetition, so all three meet the same revision, model, thinking level, run timeout, recording set, references and UTC day, and writes one run directory, which is the only input `decide.py` takes (see "The decision rule"). `decide.py` refuses a directory that joins invocations: records of one arm under more than one experiment, a cell with more than one scored record, a task short of repetitions 1 to 3 in any arm, or a task whose inputs differ between arms. `--break` first, as the control that shows a failing arm reads as one.

## Share a run through Langfuse

A run's records stay in its directory as the source of truth, and a copy in Langfuse lets a baseline run on one machine pair against an arm run on another. Pass `--push` to `run.py` to push a run once it ends, or push a run directory already on disk:

```bash
just eval-planner-entry-push evals/planner_entry/.results/<run>
```

A push writes to the Langfuse project the `LANGFUSE_*` keys in `.env` name, and refuses keys that are missing or name any project but "DFO website" (`langfuse_store.PROJECT_ID`), where the apis service's search evals keep their experiments. The dataset `harness-planner-entry-v1` holds one item per task: its question, brief and asks, and its input digest. Each arm in the run directory becomes one experiment, named `<run directory>/<arm> <revision> <experiment> <records>` and printed by the push, where `<records>` begins a digest of the arm's records. Langfuse shows one item run per dataset item in an experiment, so each task gets one item run, whose output holds all the task's records: every repetition, and every attempt that errored and was retried. Its scores are the task's, over its runs as the summary counts them, one per repetition: `runs_scored` and `runs_left_out`, the shares `first_proposal_accepted` and `kind_pass` (or `expected_ending` on a refusal task), and the means `model_calls`, `wall_s`, and the four token counts over the runs whose usage is known. The push then reads Langfuse back and fails unless every task and score shows within 180 s. Pushing a directory again sends only what Langfuse lacks, and a directory changed since its push, as by a resume, goes up as a new experiment.

A run pairs against a pushed baseline by its experiment's name, exactly as against its records file. Langfuse lists every pushed experiment on the dataset's page. Every item run carries the number of tasks and records its arm pushed and a digest of them all, so a pull refuses an experiment Langfuse shows only in part, or one whose records differ from those pushed. The records come back in their file order and stay beside the new run as `baseline-records.jsonl`, from which `summarise.py` rebuilds the summary offline.

```bash
just eval-planner-entry baseline-replica --baseline-langfuse '<base run>/baseline <revision> <experiment> <records>'
```

`uv run --env-file .env --package harness python evals/planner_entry/langfuse_store.py pull '<name>' --out <file>` writes a pushed experiment's records to a file.

An item run's trace holds the task's records and no planner spans. The eval sets up no telemetry, so no entry trace exists to link to, and the push sends on a tracer provider of its own, so `--push` exports none either.

## What a run is

Each run is one planner entry, as the served harness runs it from the orchestrator's `plan` call onward (`entry.py`):

1. The orchestrator's own `search` tool replays each of the task's searches from its recording, and stores the readings, spec blocks and warnings as a served turn does.
1. Its `plan` tool checks the task's brief and asks and records the hand-off.
1. The graph's `route`, `plan_start` and `planner` nodes run the real `PlannerAdapter`, wrapped as `harness.server.create_app` wraps it, inside a conversation holding those spec blocks as `harness.studio` holds a turn's, so `propose_plan` reads each pin's identity on record (`planner.plan.recorded_identity`) and moves a pin over other years to its copy over the requirement's period. The planner sees the user's message, then the adapter's brief: the search readings, the skills they name, the question and the numbered asks. It runs the Pydantic AI planner. Its instruction, tools and prefix cache are production's, and each request runs under the turn budget a served request gets (`harness.turn_budget`): 90 s of model time, 30 model calls and 600 s of wall time, with one resend of a call whose first chunk takes over 12 s. In production the orchestrator's calls earlier in the request spend part of that budget first.

Two edges are replaced. Every call the planner makes to data-mcp answers from the recording: each skill the readings name and `dfo-faq`, with every file and page, the first-year read `propose_plan` makes for a window rolling from the start of a dataset the planner was shown, and each call `propose_plan` makes to admit a plan, such as the `resolve_definition` call that checks a `whole_of` total can be counted. A call the recording lacks, such as a guessed skill name, is answered as an unreachable server is, and the run is left out of the summary, since production would have answered it. The entry ends when `propose_plan` first records a plan, so a run measures the draft up to its first accepted plan. Before it ends, production's translation runs on that plan over the recording's `translation` (`entry.recorded_surface`), so costs include it. The record says whether the plan compiled (`compiled`), holds the plan whole as translation left it (`plan`, its `workflow` and dataset requirements included) and the seconds translation took (`translation_s`), and lists each call the recording lacked (`translation_misses`); `compiled` is `None` where one was missing, as it is for most plans unlike the task's payloads, since the recording holds only the calls their translations make. `result_match` holds a result scorer's verdict (`score_result.ResultMatch.record`: `match`, `mismatch`, `not_executed` or `no_reference`), `None` where none ran. `run.py --live` reads dev instead of the recording for the planner's tool calls and the translation (`live_surface`, behind `just apis-proxy` on port 8083), in the process that then runs each plan on dev and compares its result with the task's stored references (`score_result.result_scorer`); a plan translated from a recording cannot run there, since its definitions were never registered with this process's data-mcp. The orchestrator's searches replay from the recording in both modes; a live run takes them from a fresh set (see "Live runs on a fresh set"). Every entry runs at the planner's served thinking level. The planner streams, as it does in a studio turn.

## Amendment tasks

An amendment task (`amendments/<id>.json`, `entry.Amendment`) opens the planner on the user's amendment of a plan card instead of a first draft. It names a `base` task, whose searches, brief, asks and recording it reuses, the `prior_plan` the planner drafted for it (a `Plan` dump, as a run's record keeps it), the `text` the user typed on the card, and the `answer` the user gives in their own words when the planner asks about it. A task whose text asks a new question states in `new_question_in` the value a `starts_new_plan` call may name, or a list of the values it may: `amendment` or `answer`, whose text the turn hands back, or `none`, for which the turn hands back nothing and asks the user for their question. `amend-new-question-by-answer-malawi` accepts `answer` and `none`, since the user is asked for the question either way. `run_entry` runs `plan_start` on the base task's hand-off, then the `planner` node on the `approve` node's `amend` edge, and replies to the planner's first question with the task's `answer`. The entry ends `new_question` when the planner reads the text as a new question. A task whose text changes the plan states instead `reference_payload`, the whole re-draft with the change applied, written as `propose_plan` takes a first draft of the base task, and `removes_asks`, the asks the change removes; the re-draft numbers the asks left. `entry.plan_change_task` turns it into a first-turn task of its own, which `record.py` records into the base task's recording and `reference.py` and `refresh.py` record a reference for under the amendment's id. The baseline amends the prior plan by patch, in its own shape. `run.py` runs the amendment tasks beside the first-turn ones, and the summary leaves them out of the first-turn figures. A new-question run passes on a hand-back, whichever message it names; the summary reports apart, for an arm that names one (`new_question_in` in its record), the runs that named a message the task accepts and handed back its words, or nothing for `none`. A plan-change run passes on an accepted plan whose result matches the re-draft's, or, where no scorer ran, on an accepted plan, and a hand-back fails it; the summary reports per arm the runs handed back, accepted, matched and re-planned. `validate.py` checks each new-question task with a scripted planner naming each value the task accepts, and each plan-change re-draft through admission and translation over the base task's recording. The prior plan is a first draft that was never translated, and the session holds none of the state the base task's own first-draft entry would have left, so a run starts the amendment entry from the plan and the hand-off alone.

Every first-turn task is a conversation's first turn: the brief carries no canvas or earlier turns. Tasks replay the orchestrator's `search` calls but not its `fetch` calls, so no reading shows what a fetch returned, and the orchestrator has read no skill, so none is marked read.

An entry also ends when the planner asks the user and the tool takes the ask (`asked_user`), when the adapter stops it (a bound of its request's turn budget, its round budget, `plan_not_ready` when the planner stopped before a plan compiled, `gave_up` when corrections drew no plan), or on an error.

## What it measures

First-proposal acceptance says the planner drafted a plan its contract admits; it checks little of whether the source, country, years, grouping or calculation answer the user. Kind pass says the plan uses the kinds the task's reference does, and the acceptable kinds encode the decompositions the task prefers: two donor series added with `sum_of` can equal an `aggregate` of one retrieval and still score apart. Unasked units count only currency and price-basis constraints the user never asked for, not whether a requested unit is right. A plan's period reduction says whether a step turns several years into one figure and whether every ask it answers is marked `across_years`; `none` covers both a plan that keeps the years and one that reads a single year. The tasks are a curated regression set chosen to separate the kinds, so their pass rate says nothing about production's. The refusal tasks all end in `combination_unasked`. The amendment tasks test new questions and five plan changes typed on the card; other clarifications are untested. No task scripts a `period_reduction_unstated` refusal. Each task states the plan `propose_plan` accepts for its asks, and a live run shows whether the planner reaches it at once. A run's quality and costs are those of runs that finished; attempts, errors and recording misses are reported beside them.

## What the summary reports

Per arm: the runs scored and the attempts made, retries included; the runs that errored, missed their recording or are unscored, which are left out of every figure; first proposals accepted; kind pass over runs and over tasks (a task passes when more than half its scored runs do: two of three); refusal tasks that ended as they should; unasked units; runs whose output compiled and runs whose result matched, each over the runs where it is known; generations per entry; input, cached, output and thinking tokens; mean, p90 and maximum wall time; mean translation seconds; and runs the turn budget closed. The outcomes read from `propose_plan` calls count only the runs of an arm whose records hold `proposals`. A second table, Years, reports what accepted plans do with the years of their data. Then, paired by task against the baseline, each outcome's better, worse and same task counts with a sign test and a bootstrap interval, the cost differences, and the switch triggers below.

- A run passes kind selection when its plan, or its last proposal when none was accepted, uses every `required_kinds` kind, at least one `required_one_of` kind when the task lists any, and nothing outside `acceptable_kinds` (`Task.selects_kinds`).
- Tasks with a `first_proposal_refusal` are scored only on ending in that refusal followed by an ask the tool takes, which awaits the user's answer.
- Unasked units count the dataset requirements that state a `unit` in first proposals of tasks whose question and brief name no unit (`unit_asked` false).
- A plan's period reduction is `none`, `across_years` or `unstated` (`entry.PeriodReduction`). It is read with the rule `propose_plan` enforces, `planner.plan.unstated_period_reductions`: each `aggregate` that leaves `period` out of its `group_by`, and each `rank` with a `reduction` over more than one year, is a period reduction. A plan with none is `none`. A plan is `across_years` when it holds one and every ask its results answer is marked `across_years`, and `unstated` when the rule refuses one, as it does where a result answers an unmarked ask or no ask. `propose_plan` accepts no `unstated` plan, so an accepted plan reads `unstated` only in a record from a revision without the rule. Each record keeps the steps (`period_reductions`) and the plan's reading (`period_reduction`). A record from a revision before asks carried the mark keeps neither, and its plan is read with the asks its task marks `across_years`, the marks a run of the current revision hands the planner, so both arms are scored on the same asks (`entry.record_period_reduction`).
- Years as the task expects counts the accepted plans whose period reduction is their task's `period_reduction`, over all accepted plans. A stored plan that `Plan` refuses to validate, such as one a stricter rule refuses, counts as a miss, and the column Accepted plans that no longer load gives their number. The per-task table gives the same count for each task as its third figure, so a plan that keeps the years its task sums, or sums the years its task keeps, shows there as a miss.
- No ask across years counts, over the accepted plans that load of the tasks that mark no ask `across_years`, those that hold a period reduction. The rule refuses every such plan, so the count is zero for a run with the rule, and it is the figure a baseline stored from a revision without the rule is compared on.
- First proposals refused `period_reduction_unstated` counts runs whose first proposal held a period reduction the rule refused.
- Rounds to acceptance where the rule applied is the mean number of `propose_plan` calls in the accepted runs of the tasks the rule touched: those where, in any arm, it refused a proposal or accepted a period reduction for asks marked across years. Beside it are the accepted runs, all runs and tasks it covers.
- A record written before records kept `period_reduction`, as in a baseline stored from an earlier revision, is read from the accepted plan it holds (`entry.record_period_reduction`). That plan marks no ask, so a period reduction in it reads `unstated`. A stored plan that `Plan` refuses to validate is not read and counts in neither of the table's first two columns.
- Generations per entry count every model call a run started, including one an entry ended before it answered. A call sent again, after its first chunk took too long or its prefix cache was found gone, counts once. Tokens are means over runs whose every call finished; the table says how many runs' usage is unknown.
- The triggers are the conditions for adding a refusal-driven extension tier to the planner's declaration: first-proposal acceptance down 5 points or more with the interval below zero, kind pass down two or more tasks, p90 wall time up 10 s or more, or more than two more runs closed by the turn budget than the baseline, all compared over the tasks both arms scored. Compiled and result match each have a trigger where both arms know them: more than five tasks lost net, or the sign test over the tasks that differ favouring the baseline at p below 0.1, a task passing on more than half its runs. Any run the budget closed in either arm is reported apart, as a budget alarm naming the bounds that closed them, since a single model call that stalls fires it in identical arms.
- The trigger section names the tasks whose runs errored or missed their recording.

`summarise.py` rebuilds a summary from any records: `uv run --package harness python evals/planner_entry/summarise.py --records <files> --arm <arm> --out <dir>`. It refuses an arm whose records come from more than one experiment.

## Tasks

`tasks/<id>.json`, one task per file (`entry.Task`):

| Field                                | What it holds                                                                                                                                                                                                                                                                                                                                                                                                                            |
| ------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `kind`                               | The requirement kind the task is filed under, one a correct plan uses                                                                                                                                                                                                                                                                                                                                                                    |
| `origin`                             | `pilot` (the planner's first hand-built task set), `trace <session id>` (a conversation on the dev deployment), or `authored`                                                                                                                                                                                                                                                                                                            |
| `question`                           | The user's message, which the planner sees first                                                                                                                                                                                                                                                                                                                                                                                         |
| `searches`                           | The orchestrator's `search` calls before it planned: `parts`, `text`                                                                                                                                                                                                                                                                                                                                                                     |
| `brief`, `asks`                      | The orchestrator's `plan` call. An ask is its text, or an object with `text`, the parties it lists (`by`) or totals across (`over`), and `across_years`: true when the question asks for one figure, or one ranking, over several years taken together, as in "the total between 2015 and 2022" or "in total, over all years". It stays unset for a series, a single year, a change between two years, and a question that names no span |
| `required_kinds`, `acceptable_kinds` | Kinds a correct plan must use, and may use                                                                                                                                                                                                                                                                                                                                                                                               |
| `required_one_of`                    | Kinds of which a correct plan uses at least one, when any of several calculations answers the task                                                                                                                                                                                                                                                                                                                                       |
| `neighbour`                          | The kind the task is most easily mistaken for, and what tells them apart                                                                                                                                                                                                                                                                                                                                                                 |
| `unit_asked`                         | Whether the question or the brief names a unit                                                                                                                                                                                                                                                                                                                                                                                           |
| `user_message_searched`              | Whether each search carries the `question` as the user's message, as a served turn's searches do, so Search applies a scope the words state, such as "including imputed multilateral aid"                                                                                                                                                                                                                                                |
| `first_proposal_refusal`             | The refusal a correct first proposal draws, when the task's right ending is that refusal and an ask                                                                                                                                                                                                                                                                                                                                      |
| `period_reduction`                   | What the task's plans do with the years of their data: `none` (no step turns several years into one figure) or `across_years` (a step does, and every ask its results answer is marked `across_years`)                                                                                                                                                                                                                                   |
| `reference_payload`                  | `propose_plan` arguments the real tool accepts in this task's state                                                                                                                                                                                                                                                                                                                                                                      |
| `alternative_payloads`               | Other correct plans; with the reference they use exactly `acceptable_kinds`. One with a `first_proposal_refusal` passes kind selection but counts against first-proposal acceptance, since it asks the user a question the reference plan does not. One whose plan does something else with its years states its own `period_reduction`, and a run that takes it is a miss on years                                                      |

A search part that finds nothing stays in a task when a production orchestrator would plan over it: the planner meets `no_data` readings in served turns. The mark on an ask follows the task's `question`, whatever the traced ask's own text says. A traced task stays only when its brief keeps the scope of the user's question; one whose orchestrator answered a different question, such as all donors' aid where the user asked about one donor, measures the orchestrator, not the planner. Two OECD aid tables pinned from the readings add up without asking the user, so a sum of them is an ordinary task; a refusal task sums datasets across publishers, such as aid and debt.

`validate.py` proposes each task's plans through the same entry with a scripted model and checks each task's fields, including that `unit_asked` agrees with the text, that each plan's period reduction is the one declared for it, that its recording holds every first-year read the planner can make, and that each accepted plan translates and compiles, and the set: at least 60 tasks, a task requiring each kind, a task filed under each kind that names a neighbour, at least two refusal tasks, and no recording or answer that no task uses. `entry.KINDS` is checked against the kinds `propose_plan` declares.

The translation is production's own (`translator.tool.build_translate`), run on the plan `propose_plan` records, as a served entry runs it: `discover_source` finds each dataset requirement's source, reusing a pin's block where it covers the requirement's years exactly, resolving a windowed copy, or setting a pin aside and searching; entity names the sources do not label are resolved; and the workflow is compiled against the real data-mcp and analysis-mcp schemas. Its calls to data-mcp, and the names it sends the graph's resolve door, are answered only from the recording's `translation`, under the exact arguments the requirement sends now. A call the recording lacks fails the task with `no recording for <call>`, so an edited task cannot pass on a search recorded for its old wording, and an answer no payload asks for any more asks for a new recording. A translation that ends on a referral fails the task with its kind, the issue code that closed it and the requirement it names. The newest-year read a rolling step makes at translation is left out: it reads the data, which no recording holds, so a replayed translation skips it as production does when the entry has no time left for it. `build_translate` takes the resolve door and the newest-year read as keywords beside its surface; the served planner takes the defaults, and the eval passes its replay and a read that reads nothing.

```bash
just eval-planner-entry-validate
```

## Recordings

`recordings/<id>.json` holds what data-mcp answered for a task: each search envelope, and the answers to reading each skill its readings name, and `dfo-faq`, with every file and page, to each first-year read the planner can make, and to each call `propose_plan` makes while it admits each of the task's payloads. Under `translation` it holds every call the translation of each of the task's payloads makes: each search `discover_source` sends, with its envelope and warnings, each definition read, and each entity name resolved. Each tool answer, the translation's included, is stored once in `recordings/answers/`, named by a hash of the call and its answer, however many tasks read it, so a skill that changes shows up as one changed file. The task's file names the answers it holds, under `answers` and `translation.answers`, and keeps the resolved names inline. The eval replays them, so a run does not depend on apis or its data on the day. A replay whose searches differ from the recorded ones is refused, and so is an answer whose content no longer matches its name. GitHub folds the recordings in diffs (`.gitattributes`), and codespell leaves them alone, since it would rewrite the ISO country codes it takes for misspelt words in the envelopes.

```bash
just eval-planner-entry-record
```

records every task with no recording or a stale one, running data-mcp in process against `DFO_APIS_URL`; adds any first-year read, proposal call or translation call a recording lacks without repeating its orchestrator searches, and drops translation calls no payload makes any more; and removes any recording or answer no task uses any more. A first-year read may take up to 180 s while recording, against production's 10 s, since a replay answers at once. Each live translation may take a served request's wall-clock bound (`turn_wall_s`). Each live proposal may take the same bound. A task is not saved, and its call is printed, when a proposal or translation runs past that bound or errors, when a live call raises or is refused for now (`retry_mode: retry_after_delay`), including one the translator itself would carry on past, or when a replay of what it kept would still miss a call. Record a task again only to take in a change to search or the skills, and run the baseline again after, since its readings change.

## Live runs on a fresh set

Dev's search answers move with apis releases, and a spec id moves whenever a definition's identity does, a netting basis or a provenance facet included. A live run that replayed a weeks-old recording would pin definitions dev no longer offers, and its correct plans would be refused (`stat_var_family_moved`, `choice_required`). So a live run reads a set made on dev on the day it runs:

```bash
uv run --package harness python evals/planner_entry/refresh.py --all
just eval-planner-entry baseline --live --recordings evals/planner_entry/.results/recordings/<day>
```

`refresh.py` needs `just apis-proxy`. It writes `.results/recordings/<YYYY-MM-DD>/` (UTC); `--only` takes task ids and `--out` another directory, and a second refresh on the same day adds to the set or replaces the tasks it names. For each task it runs the orchestrator's searches on dev, the calls a replay makes, and writes `<task>.json` and `answers/`, stamped with the time and the search engine build (`engine_builds`). The recording holds no tool answers, since a live run makes those calls on dev, so a set serves `--live` alone.

It then re-pins each first-turn task's reference payload and alternatives under the house policy (`house_policy.py`). A pin names a part of the task's own searches: the part of the committed recording whose own definition it is. The fresh search made with the same arguments answers that part again, and the pin becomes the part's compiled spec, or Search's compile of the option the task's question, brief or amendment states where Search's stated-scope reader reads one the part's default does not hold and no other part's words already state. Nothing the old spec id encodes carries over. Every mention of the old id in the payload changes with it. The re-pinned payloads go to `payloads/<task>.json`, with the compiled pins the entry holds; `tasks/` is left alone. `moved.json` lists, by task, every pin: its `search` and `part`, the spec id it now names, how it was resolved, a row per scope axis with the option the committed and fresh parts hold, its provenance and both rule versions, and, for a pin that failed, the reason; a payload holding one is stored as failed. Last, it records each task's references from the re-pinned payloads into `reference_results/` (`reference.py`), so references and searches share one day. A reference whose plan reads a scope choice that departs from Search's default with no licence in the task's words or `picks` is stored as failed, and so is one that failed to translate or run; each is printed with the reason and scores `no_reference`. A live run's record lists the same departures for each arm's accepted plan under `departures`.

`run.py --live --recordings DIR` replays that set's searches in every arm and scores against its references. A live run refuses any recording or reference older than the day it runs, the committed ones included, and names `refresh.py`. `--stale-recordings` runs on them anyway: it prints a warning, and the run's experiment fingerprint records it, as it records the set's name, so such runs never pair with fresh ones. A live run's `result_match` states how many runs of the plan it took (`attempts`) and lists under `faults` each fault of dev those runs saw, among them a `get_data` digest's note that its frame was not fetched in time.

A result table matches a reference's with the columns ending `_type` left out on both sides (`score_result.ENRICHMENT_SUFFIX`), since a place-level filter adds a place's type beside its name and two plans with the same rows differ in it by the steps they took.

## The decision rule

`decide.py` applies the rule below to a run directory and exits 0 when the arm is adopted, 1 when it is not, and 2 when the records cannot be decided; the last paragraph of the rule lists each case. It takes the arm to judge, never `baseline` or `baseline-replica`, and reads repetitions 1 to 3 only. `cells.scored_cells` says which cells count, for `decide.py` and the summary alike.

An entry has three stages, and `attribution.py` holds the one predicate for a fault of dev (`observed_fault`). A live run reads dev through a `live_surface.FaultWatch` per stage and keeps what each saw under `faults` in the record: `draft`, `translate`, `execute`. A fault in the draft voids the attempt; `run.py` writes it as an error and drafts it again on the next pass. A provider transient from the model (HTTP 429, a 5xx, a connection or read error) is a fault of the draft and voids the attempt. Any other exception of the draft (a 4xx, a first-chunk timeout, an empty response) is the arm's loss: the record is `NOT_EXECUTED` with `entry_raised` and the error. A plan that fails to validate is `NOT_EXECUTED` with `plan_invalid`. Any other exception in scoring or the departures check is a bug of the eval: `run.py` aborts with a non-zero exit, names the arm, the task and the traceback, and leaves the records written so far for a resume. A fault in translation translates the recorded plan again from a snapshot of the session (`entry.translate_snapshot`), up to three times with no model call; the entry's time limit bounds the draft, so a translation it cancels is such a fault, and the retry runs outside the limit. A fault in the run runs the workflow again (`score_result.score_plan`): each fault buys a run, up to six in all, and two fault-free runs that stop the same way, or three that stop at all, are the arm's loss. Every workflow runs, one that hashes to a reference's included, so a drift of the data moves every arm alike. Every result but `unscored` (a match, a mismatch, a stop the executor calls data, a stop reproduced with no fault seen) is kept by task, workflow hash and the digest of the task's references (`score_result.VerdictStore`, in the run directory's `verdicts`), so two arms that compile one workflow share one run. A refusal is dev's when the executor calls its cause transient or the harness's, or its code is `internal` (`attribution.refusal_is_dev_fault`), in the draft and the run alike. A cell still faulted is `unscored` at the stage that faulted, which its record names (`faulted_stage`): each later pass of `run.py` runs that stage again from the record, translating from its snapshot (kept only for a translation fault); a run stage re-registers the definitions the record holds (`definitions`, the arguments of each `resolve_definition` the entry made) in the new process and does not translate again, and `run.py` exits non-zero while one is left. `decide.py` exits 2 on any failure to decide, an unreadable file or a schema error included, and refuses a run whose treatment states stale recordings, or whose arm voids a larger share of its attempts than the baseline by more than the replica's gap. It refuses a run holding an unscored cell, or a cell with only error records, unless `--leave-out-task TASK` names its task; that drops the task from all three arms, is printed in the decision, and is refused above a tenth of the tasks scored in all three arms. A refusal task (`first_proposal_refusal`) has no result reference: `score_result.expected_ending` passes it when the first proposal is refused with that code and the run ends in an ask, so an arm that skips the refusal loses it. The rule is frozen: `decide.RULE` holds this text, built from the constants it names, and a test fails when the two differ or the text's hash moves.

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

```bash
uv run --package harness python evals/planner_entry/decide.py --run <run> --arm ARM
```
