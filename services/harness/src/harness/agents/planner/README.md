# planner

The planner drafts a plan for a question that needs a calculation: what data the answer rests on, which steps compute it, and the choices behind both. Code then finds the data, writes the operations and compiles the workflow ([pipeline](../../pipeline/README.md)). The plan waits for the user's approval.

`harness.agents.host.adapter` handles each entry: a first draft, an amendment of the card, a repair after a refused run, a choice on the card, or the answer to a question. The plan model is in `harness.plan.model` and the rules that refuse a plan are in `harness.plan.shapes` and `harness.agents.planner.submit`. Each refusal has a code and a message that says how to fix the plan.

## Decisions

### The run

- **The model writes a short draft, and code writes the plan.** The draft has only what the question decides: readings, steps, the years that the question names, and the ask that each step answers. Code adds the parties, periods, units and filters, so the model cannot state them wrongly.
- **Every `plan` call sends the whole program and gets every problem back at once.** The model can then correct them in one call.
- **A draft that compiles ends the run.** Code marks it ready for approval, with no further model call.
- **A run has limits**: three `plan` calls that do not compile and six model calls. An entry can record four plan versions, because each version starts a new search budget and a loop would otherwise have no end.
- **The turn's question is fixed.** A reply that asks something else ends the run, and the client sends it as the next turn. Otherwise the question would change under the plan that the workflow holds.
- **The planner runs on the Gemini developer API only.** It refuses a client that would call Vertex AI.

### The plan record

- **A plan is an immutable value, and approval is for its hash.** `plan_revision()` covers everything that the user reviewed. The run refuses a plan whose content has a different hash.
- **Only translation writes `PENDING_APPROVAL`.** A plan therefore cannot be approved before it compiles. Session state has no owner for each key, so only a test keeps this rule.
- **An amendment is a new version.** It clears the approval, the translation and the workflow, since they came from decisions that may have changed.
- **A value is stated once, on the requirement.** A decision names the fields that it settles, and code reads the values from the requirements that cite it. Every decision has at least two options and is cited.
- **A user's decision stands until the user speaks again.** The planner cannot drop or contradict it before then.
- **Code writes the licences.** The years that the user named, a request for projections and a permitted total across years are on the plan, and the model cannot set them.

### Sources and names

- **A search is not repeated for a pinned source.** The pin moves to a copy of the dataset over the years that the plan states, so the run retrieves exactly those years.
- **A pin keeps every party that its definition has.** Data found for three recipients retrieves all three, even when the step names one. A step that would add them together is refused until a filter keeps the right ones.
- **The user decides whether two datasets can be added.** Aid and debt flows both count ODA loans, so their sum can count money twice. Only the answer `add them` to that exact question counts. Tables of one provider's flows are the exception, because their skill says how they add up.
- **The user or the question decides an ambiguous name.** "Congo" fits two countries. The planner can set a `dcid` only from the candidates offered, and the user's pick binds until they say something else about it.
- **A source that the executor refused is not tried again**, unless the refusal is one that a refresh clears and a later search settles on the same source.
- **A whole must hold its part.** The United States' aid over a total of the United States alone divides the figure by itself, so such a plan is refused with the way out.
- **A ranking or a total over places keeps one level of place.** An open place holds the world, regions, countries and their subdivisions together, and adding them counts the same money several times.

### Prices

The plan reads all its money in one unit, so that its figures can be compared. The unit is the first of these that applies:

1. The one that the user chose.
1. The prices that the user's latest message about prices names, where every amount has them.
1. The one that the edited plan uses.
1. The one in which the conversation already has the plan's data.
1. The one that the last turn with money used, where every amount has exactly it.
1. Constant prices over several years, and current prices over one.

These rules go with the order:

- **Only the user's words choose prices.** The model writes the words of a search, so prices that it adds count as nobody's choice. Words about one dataset, such as "nominal GDP", fix only that dataset.
- **A share of money, or a ratio of two amounts of money, uses current prices.** Constant prices use each donor's own price index, so a share of them gives a different figure. If either side is a change over time, the ratio uses the prices of that change.
- **A share over several years divides one total by another.** Adding yearly shares gives a wrong figure and is refused.
- **Amounts that cannot all be read in the plan's unit are compared or added in current prices.**
- **A unit that the user chose never gives way silently.** The plan is refused with the reason and a way on.
- **The answer says when prices differ from the last ones shown**, and when a share uses other prices than its amounts.

### Years

New data moves the years of an open dataset, so a plan that is correct today can be empty or wrong when it runs again. `harness.plan.shapes.rules.PeriodDrift` has the rules. The reasons are:

- **A period that ends at the newest year follows new data unless the user named that year.** This is so even if the model wrote a calendar year. The exception is a step that sets it beside data of fixed years.
- **The newest year is the latest one that at least half of the series have.** One series that reports early does not move the answer to a year that most lack.
- **Rolling years that one result reads count from one newest year.** Otherwise a step could compare different years.
- **A fixed last year cannot meet a first year that moves.** Each new year would remove one until none is left.
- **A dataset whose first year moves is read from its first year on record.** The newest year can be earlier than the one the plan read, and the window must still be in the data.
- **The rules assume that every series covers the years that Search states.** A series that starts late, lags or has stopped is visible only in the data. The run then answers, refuses or records what it left out, and the answer says so.
- **A step that turns several years into one figure needs the user's words for it.** "Aid to Kenya, 2015 to 2020" does not say total or average.
- **A partly reported or projected year is read only when the user's words allow it.** Partial years look like a fall, and projections are not results. A range that the user names permits the partial years inside it, and a comparison needs the year itself. A turn that names a year or the future replaces the earlier permission. Periods that follow new data never include these years, because dfo-apis leaves them out.

## Change the plan model

A stored plan must keep its hash when a model gains a field, or its approval stops matching.

- Give the field a default and annotate it with `HASHED_WHEN_SET` from `dfo_analysis_engine.spec.hashed_fields`. The hash then leaves it out while it has its default.
- Do not add it to `tests/fixtures/plan/revision_base_fields.json`, which lists the fields that are always hashed. `tests/plan/model/test_revision_format.py` fails for a field in neither place.
- A plan stored without its draft program is projected back to one (`draft/project.py`), so an edit of an old plan still works.

After a change to the instruction, the tool declarations, the brief or the history, run `just context-baseline` and review the change in `context_baseline.json`. Run `just eval-planner-entry` to measure its effect ([planner-entry evals](../../../../../../evals/src/evals/planner_entry/README.md)).

## Traps in data-mcp

- **A deployment can lack the Skills API.** `get_skill` then answers `capability_unavailable`, and the planner drafts without the skill.
- **Search answers over the years that the question names.** To learn a dataset's first year, the pin is read again with no window.
- **A filter refuses the same predicate twice.** Two names that resolve to one entity count as the same, which only the compiler can see.
- **Two sides of a division can have no entity in common.** Two names can stand for one entity, so the compiler checks this against the sources (`keys_disjoint`).
- **Steps leave out rows that have no match.** They count them in `dropped_key_count` and `right_dropped_key_count`, and the answer must state the count.
