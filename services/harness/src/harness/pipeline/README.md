# pipeline

The pipeline turns a drafted plan into a recorded run, all in code. **Translation** finds the data for each requirement. **Compilation** writes and checks the workflow. **Execution** runs the approved workflow and checks what comes back.

Anything that a stage cannot do goes back as a typed result with a code. It is never approximated.

## Decisions

### Translation

- **Translation uses no model.** A search is built from the requirement's fields, so it cannot contradict the plan. When nothing matches, the planner changes the requirement. Rewording the search would be a second judgement that the user does not see.
- **No model can reach observations.** Code reads them once before approval, to learn the newest year of rolling steps, and shows the user nothing from that read.
- **A source is used only from a definite answer for its own requirement.** Several candidates mean a method choice, which the planner or the user makes by pinning one.
- **An answer that dropped words of the question is refused.** Search can ignore a phrase that it does not recognise, and the data would then answer another question.
- **A source that would lose the scope of a pin is withheld.** Discovery sets a pin aside when it does not fit `across`. A new source without the pin's scope is not offered as a candidate, because the planner would pin it.
- **Searches are limited to eight for each plan revision and four for each requirement.** One requirement then cannot use up the searches that the others need. An amendment starts again.
- **The years approved are the years that the run reads.** Translation reads the newest year through the run's own calls, and dfo-apis keeps the results for the run. If the data ends earlier than the plan says, the plan is restated and compiled again before the user sees it.
- **The same failure twice in a session ends the planner's run.** The referral is marked `repeated`.

### Compilation

- **The compiler writes every tool argument.** A proposal has no tool name, column name, dcid or frame reference, so there is nothing for a model to get wrong.
- **Each requirement has exactly one operation, which repeats its fields.** This shows that the workflow does what the plan says.
- **The order of a workflow comes from the requirement ids.** The same operations listed in another order then give the same approved hash.
- **A source that cannot meet a requirement is refused before approval.** What the source does not state is a warning in the approval summary.
- **No step converts prices.** A requirement in constant prices needs a source in constant prices of that base year.
- **`share_of` needs one unit on both sides and a whole that holds its part. `quotient_of` accepts any two units.** The planner chooses by what the question asks, and the compiler suggests the other kind when the units differ.
- **Two sides deflated by different prices are refused only at run time.** The request does not state the deflation basis, and only the converted frame does.
- **All problems come back in one pass**, so the planner can correct them in one call.
- **Tool schemas are pinned by hash.** A tool that changes its arguments would otherwise get calls that were written for the old form. A change of wording does not move the hash.

### Execution

- **Only an approved plan runs.** The plan's hash must match the approval, and the tools must be as they were when the plan was compiled (`surface_changed`).
- **A run continues with every step that does not rest on a stopped one.** The user then gets the other answers, and a replan sees every stale source at once. The run is still recorded as `failed`, so its key allows a new run.
- **The executor never corrects a call.** A corrected call is a different plan. A refusal is retried, sent to the planner as a choice, sent back to discovery, or ends the step.
- **Evidence is checked against the source that was approved**, whatever `spec_id` the tool's answer has. A check that cannot run does not pass.
- **Missing years are recorded or refused as the requirement says** (`coverage.on_missing`). Under `report_gaps`, the answer names the entities that are left out or short.
- **Steps that share a newest year go to dfo-apis as one calculation.** dfo-apis then counts one latest year for all of them. A step that is also an answer of its own is called separately and can have another year, which the answer says.
- **A newest year earlier than the plan's stops the run** (`rolling_anchor_behind_plan`). The user approved other years, so they must ask again.
- **An empty result is an answer only for a filter.** Any other final step with no rows is `empty_answer`.
- **A derived result's unit is not checked**, because the verbs do not return one. Their own refusals are the guard.

## Limits

| Limit                                                                                     | Reason                                                                                                      |
| ----------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------- |
| Four steps of one wave at once (`EXECUTOR_MAX_CONCURRENT_STEPS`)                          | A wide plan would otherwise open every call together.                                                       |
| Three attempts for each call                                                              | After that, the failure is final.                                                                           |
| 30 s for any wait between attempts, drawn at random between the delay and twice the delay | A server that names an hour cannot hold a run, and calls that were refused together do not return together. |
| 180 s for a `get_data` call and 150 s for a verb                                          | Each must be longer than the timeouts of the services below it, so that their typed refusal arrives first.  |
| One deadline for a step, 630 s for `get_data`                                             | It covers three full calls, the waits between them, and 30 s to check the evidence.                         |

Keep the order when you change a timeout: dfo-apis, then data-mcp or analysis-mcp, then the harness.

## Traps in the services below

- **A lost `get_data` answer is not retried.** dfo-apis may still be building the version, so a second request is not safe. A `retry_after_delay` refusal is safe and is retried.
- **`retry_mode` can mislead.** `definition_not_held` and `open_role_unavailable` say `correct_and_retry`, but the same source fails again. They go back to discovery, and so does `upstream_version_changed`.
- **A moved source can appear in two forms.** A queued build reports it as `upstream_error`, which is retried in place. A direct call reports `upstream_version_changed`.
- **Frame columns have other names than the source's roles.** The compiler writes `origin`, and a frame can call it `financingProvider`. The executor renames columns before each step.
- **A dataset can be a family of several StatVars.** dfo-apis sums it into one only when a verb reads the retrieval directly. Once a filter has read it, the sum is no longer possible and the compiler refuses the step. A `get_data` that was asked to sum and returns several is refused as `family_not_summed`.
- **A rolling step cannot read a family whose party totals were cut.** dfo-apis makes the sum a version of its own, with another newest year. Sum the family at retrieval (`stat_vars='sum'`) or use fixed years.
- **A sector code can have nothing below it, or all its amounts under one code.** Neither has a breakdown, so the planner reads it whole (`sector_undivided`, `sector_unsplit`).

## When a tool changes

**A changed schema or version** fails `tests/pipeline/surface/test_capabilities.py`, and no plan that uses the tool compiles (`capability_schema_drift` or `capability_unpinned`).

1. Read the tool's new schema, and check that the inputs of its row in `surface/capabilities.py` still name the right arguments.

1. Paste the served hash or version into the row. The nine verbs share `_VERB_RESULT_HASH`.

1. Record the stored planner runs again, then run the same tests without the variable. The first run fails each test whose file it changes. Review the changed files.

   ```sh
   PLANNER_EXPECTATIONS=write uv run --package harness pytest \
       services/harness/tests/agents/host/test_planner_turns.py \
       services/harness/tests/agents/host/test_planner_events.py \
       services/harness/tests/telemetry/test_planner_spans.py
   ```

**A new refusal code** fails `tests/pipeline/execution/test_classify.py` until it is in one of the five sets in `execution/classify.py`. Use `METHOD_CHOICE_CODES` only when the refusal's `fix` offers alternatives that the user can choose between. `COMPILER_PROVABLE_CODES` is for faults that the compiler should have prevented, so one of those at run time is a bug.
