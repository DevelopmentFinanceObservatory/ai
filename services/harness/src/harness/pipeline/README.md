# pipeline

The pipeline turns a plan into a recorded run in three stages: translation finds the data and proposes the operations, compilation builds and checks the workflow, and execution runs the approved workflow and checks what comes back.

## Translation

The translator turns a plan the planner has drafted into the workflow the user
approves, as code that admission runs on every plan it records. It finds the data
each evidence requirement needs, proposes the operations that carry the plan's
decisions out, and has the compiler build and check the result. What cannot be
carried out goes back to the planner as a typed referral rather than being
approximated.

Translation lives in `harness.pipeline.translation`, with its tool in `harness.agents.planner.translate.tool`. Its tests live in `services/harness/tests/pipeline/translation/`.

### What it does

One function, built by `harness.agents.planner.translate.tool.build_translate()` and handed to the
planner's run by `harness.agents.host.adapter.PlannerAdapter`. Each `plan` call lowers
the model's draft program to a plan and admits it as a `propose_plan` call
(`harness.agents.planner.tools.propose_and_translate`), which runs translation on every plan it
records. Admission writes the plan
to session state (`harness.plan.state.held_plan.save_plan`, keyed on `PLAN_STATE_KEY`), and
translation reads it back itself (`harness.pipeline.translation.discovery.describe.current_draft`,
`harness.plan.state.held_plan.load_plan`). The planner's model never calls it, so it spends
no generation on it.

Translation runs the whole discover-then-compile loop as code
(`harness.pipeline.translation.mechanical.run_translate`): `discover_source` for every dataset
requirement, then `propose_operations`, following each step's own next
action. None of that costs a model call. It answers one verdict from a
closed set, which admission returns under `translation`:

| Outcome           | Meaning                                                                        |
| ----------------- | ------------------------------------------------------------------------------ |
| `ok`              | The plan compiled; `declare_ready` reads the summary off the plan's record.    |
| `choice_required` | Several sources answer a requirement; the referral carries the candidates.     |
| `invalid_input`   | A requirement the planner repairs or the user amends; the referral says which. |
| `unsupported`     | No operation or search serves what the requirement asks.                       |
| `transient`       | A data service did not answer just now; proposing the same plan again retries. |
| `internal`        | A fault no plan change repairs, logged under the referral's `reference`.       |

Every outcome but `ok` is the typed `Referral` itself, its fields at the top
of the answer. A plan that is not a translatable draft answers with the
`ToolProblem` that says so.

When `discover_source` finds more than one source for a requirement and none
is pinned, translation closes on a `source_ambiguous` referral (outcome
`choice_required`) carrying the candidates as the discovery log recorded
them. The planner records the choice as a source decision naming one of them,
or puts the candidates to the user, and the pin settles the requirement on
the next translation. A `no_data`/
`unsupported_ask` answer refers straight to the planner instead: no wording
a model could try reaches an entity, role or unit that never resolved, and
the planner already re-asks the user with the question in hand.

Every referral carries an `outcome` from the planner's own `Outcome`
vocabulary (`harness.pipeline.translation.referral.OUTCOME_OF`): `choice_required`,
`invalid_input` for input the planner can repair, `unsupported`, `transient`
and `internal`. `harness.agents.planner.translate.repairs.issue_resolution` maps every
`CompileIssueCode` to one resolution: discover the source again, refer the
requirement for repair (naming the `constraint` and the permitted `repair`),
refer it as unmeetable or unsupported, or close as an `internal_failure`,
logged under the `reference` the referral carries. The planner adapter ends the
planner's entry on an internal failure. A translation that fails with the
same issues it failed with before in the session is referred again marked
`repeated`, and the adapter stops the planner's run on it.

A requirement stating a breakdown reads its source's named codes up the code
hierarchy, through the graph's node door
(`harness.pipeline.translation.discovery.definitions.fetch_code_paths`), immediately before compiling. The
paths set the level the breakdown reads (`harness.plan.search.breakdowns.breakdown_level`):
health (120) and population (130) share social infrastructure (100) at level
0, so a breakdown of the two reads level 1, and health alone reads level 2,
its subsectors. A code with none below it has no breakdown, and compile
refuses one as `sector_undivided`, a repair: the planner reads it whole. It refuses a code
with others below it, whose source shows that all its amounts sit under one code, as `sector_unsplit`,
with the same repair. A node door that does not answer ends the proposal as
`surface_unavailable`, a transient referral, and the next translate reads
again. A code the graph holds no path for leaves the breakdown without a
level, and compile refuses it as `source_unusable`.

None of this is confirmation-gated. Discovery reads metadata; compiling
writes a workflow that nothing runs before the user approves it. The gate
is the harness workflow's `approve` node. The one read of observations is a
rolling workflow's newest years, below, which shows the user nothing and
records nothing.

Translation reads the tool surface through a `ToolSurface` (`harness.pipeline.surface.tool_surface`),
the same object the compiler checks against, so what it discovers on and what a
workflow is compiled against are one surface.

### The properties that define done

**Observations and computation are out of a model's reach.** The translator's tool
wraps `search`; `get_data` and the analysis verbs are not reachable from it,
so no instruction has to forbid them. Code reads observations once, for the
newest years of a rolling workflow. `describe` is reached only from code,
at compile time or to enrich a candidate, never by a model call.

**Discovery is bounded, per plan revision.** Every `discover_source` call
counts against `DISCOVERY_CALL_BUDGET` for the plan _revision_ it serves, not
the plan's version number, which a session may share across an amendment,
and not the session as a whole, which may hold more than one question. The
call past the budget comes back as `discovery_budget_exhausted`,
pointing at `return_to_planner`. A new revision (an amendment, or a second
question) gets a fresh budget; what an earlier revision discovered stays known
in the log, but out of reach of a later revision's selection.

**The search is built from the requirement, not proposed by the model.**
`discover_source` takes a requirement id and nothing else. The variable,
entities and roles, time window and unit (currency and price basis, "constant
2015 USD") it searches with are all read off the requirement the plan already
states, so a model cannot supply a search that contradicts it. A `no_data` or
`unsupported` answer refers straight back to the planner rather than inviting
a reworded search: rewording is a second model judgement, and the planner is
where the requirement itself changes instead, with a `no_data` referral
carrying the reason and the nearest real sources search found. Whatever
phrase was sent is stamped on each source as `searched_as`, so the approved
workflow shows the words the source answered. An answer `search` reached by
dropping a phrase it did not recognise (a `role_text_not_recognised` or
`time_text_not_parsed` warning) is refused as `ask_not_understood`, pointing
at a referral of the same kind; its record is never selectable, pinned or not.
A `definite` answer to a requirement with no pin whose part left out scope
choices the requirement's words state, counting other options on those axes, is
refused as `stated_choice_not_applied` and its record blocked the same way. The
refusal names every drop and the readings a code path reaches, and refers the
plan back as `requirement_unmeetable`: the user picks a reading
(`stated_drop.py`). Drops the user accepted this turn are not refused again.
Other warnings are advisory and ride out with the answer.

**A source is selected only from a definite answer, for its own requirement.**
The `DiscoveryLog` records every source a call returned and which answer
returned it, scoped by `(revision, requirement_id)`. The compiler is handed
only the sources `definite` answers named for each requirement's own retrieval,
so a retrieval naming any other `spec_id` (another requirement's source
included) is refused, whatever it looks like. A requirement whose
`source_spec_id` pins a source is selected from that pin instead, from among
what a `definite` or `candidates` answer recorded for it (pinning is how a
user settles a `source_ambiguous` referral), and never from a `no_data`
answer's nearest series; when the pin was never named, discovery says so with a
`pinned_source_not_found` action. When discovery read the pin's own source
and set it aside because it holds closed a side `across` asks for, a source
the fresh search finds that drops that source's scope (a group or named
members on a role it leaves open or binds in part) goes under the referral's
`withheld`, never under `candidates`, so the planner cannot pin it. The
referral's `repair` then names the change that keeps that scope, when the
pinned source held the side to one group or one entity ("name 'Africa' as
recipient in `entities` with `dcid: africa` and drop 'recipient' from `across`"). That holds
only while every requirement reading the pinned one sums the side away, or
ranks over a side the pin holds to one group's members, where the repair
names the group with `members: true` so the rank orders them. Any other
reader, such as a filter or a rank over a side held to one member, reads the
side per member, which naming one member cannot answer: the pin gives way,
and the referral offers the sources found as `candidates`. A pin set aside
for leaving open the side a named entity sits on keeps its scope, whatever
reads the requirement, on each side it closes that the requirement names no
party on. The fresh search sends those parties, a source that drops them is
withheld, and the repair names each in `entities` under its role, as Kenya
named recipient does for "Japan's ODA" pinned to every donor's aid to Kenya
(`harness.pipeline.translation.discovery.log._kept_columns`,
`harness.pipeline.translation.referral.kept_scope_repair`). A side the requirement names a party
on is its own, so Japan named out of the donors the pin binds is offered
Japan's aid to Kenya. The pin gives way too on a total a
`share_of` or `quotient_of` divides by, when its source binds the side to the
numerator's own members and no others, compared by graph ref: "the United
States' share of ODA to Kenya" with the total pinned to the United States'
figure would divide the United States by itself, so the referral offers every
donor's total and states no repair. That holds for a pin set aside for
leaving a named side open too: a side whose bound parties the numerator
names is not kept. A total pinned to a group the numerator
is one member of keeps its scope, as G7 does in "Germany's share of G7 ODA".
A total pinned to the numerator's own group is not renamed to that group
either, so "G7's share of ODA to Kenya" keeps the whole
(`harness.pipeline.translation.discovery.log.divides_its_member_by_itself`). The pin's source is read for
this check from the discovery log too, when a search the translator ran found
it. A pin `propose_plan` moved to a copy over the requirement's period, or a
pin whose identity a search in the conversation recorded over that period,
is honoured from Search's answer for that identity with no `search` call,
read through data-mcp's `resolve_definition` on the surface the translator
calls (`harness.pipeline.translation.discovery.resolution.resolve_definition`, `resolved_spec`): the
sentence, coverage and StatVars are the ones Search states for the
requirement's period, and data-mcp stores the copy's definition as it
answers, so its retrieval finds it wherever data-mcp runs. When Search does
not answer that identity with that one dataset, the translator searches as
for a pin with nothing on record. One Search could not be asked about is
refused as `surface_unavailable` and referred back as
`discovery_unavailable`. `propose_operations` answers with each dataset
described once (`harness.pipeline.translation.discovery.describe.described_sources`): a dataset several requirements
retrieve, under one spec_id or under a copy over each period, lists its other
retrievals as `also_retrieved_as`, each a spec_id, the phrase it was
searched as, the coverage Search states for its period, and its `has_data`
when that differs from the first retrieval's. Two sources are one dataset
when their identities are equal apart from the years
(`harness.plan.state.plan_slots.dataset_of`). The log keeps each requirement's own view of a
source, so a spec two requirements both resolve is recorded once for each,
each with the words it was searched under. `candidates`, `no_data` and
`unsupported` are referred to the planner: the choice of source is
methodological, and a requirement no data meets is one to amend. Each such
answer arrives with an `action` naming the referral kind to use, and describes
its sources without their `spec_id`s, so there is nothing for a retrieval to
name.

**A referral's candidates come from the log.** `return_to_planner` attaches the
candidate sources discovery recorded for the requirement in this revision; it
refuses a `source_ambiguous` referral for a requirement discovery never
answered with candidates. A `requirement_unmeetable` referral carries candidates
only when it is marked `source_mismatch`, meaning the source the requirement
states names none of the sources discovery found. Those sources are offered for
the user to take one in its place. A period or price basis the source cannot meet
offers none. A referral names the requirement or decision it is
about, and both have to exist in the plan. Saved to session state under
`harness.pipeline.translation.referral.REFERRAL_STATE_KEY` rather than returned inline, so the
planner reads it on its own turn.

**Translation is compiled or it is nothing.** `propose_operations` runs
`harness.pipeline.compilation.compile.compile_plan`. Only a workflow that compiles reaches the plan, through
`Plan.with_translation`, which is what moves a `DRAFT` to `PENDING_APPROVAL`.
Otherwise the plan is untouched and every issue comes back, with an `action`
when the issues mean the plan rather than the proposal has to change.

**The years approved are the years the run reads.** A workflow with a rolling
step has each group's newest year read before it reaches the plan, through the
run's own path (`harness.pipeline.execution.entry.read_anchors`): the retrievals the group rests on,
whole-history copies included, and the steps from them to the group's first
rolling steps, whose answers state the year. dfo-apis keeps what they compute, so
the run is answered from it.
The read takes no longer than the planner entry has left
(`harness.plan.state.plan_slots.discovery_time_left`).
A group whose newest year is the one its rolling years state, or later, keeps
its years, since the run reads them moved later (`harness.pipeline.execution.run`). So does every
group when the read runs out of time, which the trace records as
`translation.anchor_read_skipped`, and a group whose read meets a method choice
or a source to discover again, since the run meets those as it does for any
plan and refuses a newest year before the stated one. A group behind has its
rolling years, in the plan and in the translation, moved to the newest year
(`harness.plan.model.plan.restated_to_anchors`, `restated_translation`), and the moved plan
is compiled again. The `ok` answer then lists each requirement moved under
`restated`, with the newest year and its years before and after
(`harness.plan.model.text.Restatement`), and the approval card reads the moved plan. A plan
rule or a compile that refuses the moved plan comes back as a
`rolling_anchor_behind` issue on the requirement refused, naming the year and
quoting the refusal, a repair for the planner. A read the run would stop on
answers `run_would_stop`, whose `detail` names the step the run would report
(`harness.pipeline.execution.outcomes.failed_step`): its id, the run's own `code`, its message and
its requirement. The referral carries the code as `stop_code` and goes by whose
stop it is (`harness.pipeline.execution.outcomes.stop_cause`): a transient stop as
`surface_unavailable`, the harness's own fault as `internal_failure`, and a fact
of the data as `requirement_unmeetable` on that requirement.

**Only a draft is translated.** A plan in any other status is refused, as is one
that states no evidence requirements.

**Every core function returns a typed result.** Nothing answers `{"error": "..."}`.
Success is `{"outcome": "ok", ...}`; a referral saved is `{"outcome": "referred", "referral": {...}}`, which translation answers the planner with as the referral alone; anything else is a `ToolProblem`
(`harness.pipeline.results`): a stable `outcome` (`invalid_input`, `state_missing`
or `refused`), a `code` from one shared vocabulary naming what went wrong, a
`message`, and, where the next step is known, an `action` (which tool to
call next and with which arguments) in place of a hint a caller had to parse
out of prose.

## Compilation

The compiler turns a plan's translation into the workflow that runs it, and
checks both against the plan's requirements and the live tool surface before
anyone approves the plan. It makes no judgement beyond the translator's choice
of operations, and everything it writes from that choice is checked.

Compilation lives in `harness.pipeline.compilation`, with the tool surface in `harness.pipeline.surface` and evidence checks in `harness.pipeline.evidence`. Its tests live in `services/harness/tests/pipeline/compilation/`.

### What it does

| Module                     | Role                                                                                                                                                         |
| -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `surface/tool_surface.py`  | Defines the tool surface (`ToolSurface`, `FixtureSurface`) and hashes each tool's argument schema                                                            |
| `surface/parent.py`        | Serves the surface in process, through the vouched child executors (`ParentSurface`); `call_child` runs one call, also for `harness.studio.clients.executor` |
| `surface/capabilities.py`  | The hand-maintained table of what each tool implements, takes and returns, pinned to a schema hash                                                           |
| `plan/search/envelope.py`  | Reads a `search` envelope into the `SelectedSource`s a retrieval may name                                                                                    |
| `evidence/`                | Compares a requirement with what is known about a retrieval; before approval, with the selected source                                                       |
| `surface/arguments.py`     | Validates a step's literal arguments against the tool's JSON Schema and an analysis verb's op-spec                                                           |
| `compilation/compile.py`   | `compile_plan`: checks the translation, maps operations to tools, writes every argument, builds steps                                                        |
| `surface/frame_columns.py` | Binds a step's role columns to a retrieved frame's and bounds its StatVar count, for the executor                                                            |

The records it consumes and produces live in `planner`: `Translation` and the
`Operation` union in `harness.plan.terms.operations`, `Workflow`, `WorkflowStep`,
`Binding` and `SelectedSource` in `harness.plan.terms.workflow`, and `mismatches` --
which proves an operation carries out the requirement it names -- in
`harness.plan.model.proof`.

### The properties that define done

**The compiler writes every tool argument.** A `RetrieveOperation` names a
requirement and a `spec_id`, and the compiler writes `get_data`'s arguments. An
`AggregateOperation` names a reduction and what to group by in the plan's
vocabulary (`period`, `entity`), and the compiler writes the frame grammar's
period column and the role columns the requirement's own entities resolve
under -- not every role column the source happens to carry, since a source
often resolves a creditor alongside the debtor that was asked for. A `CompareOperation` names
entities by the requirement's names, and the compiler writes `{role_column: ref}`
entity arguments as literal args from what the source resolved. Only frame
references are `Binding`s. No proposal carries a tool name, a column name, a
dcid, or a frame reference.

**A retrieval names a source discovery recorded.** A retrieval's `spec_id` has
to be what discovery recorded for _its own_ requirement -- naming a real
`spec_id` discovered for a different requirement is `source_not_discovered_ for_requirement` just the same as naming one nothing discovered. A requirement
whose `source_spec_id` pins one exact definition refuses any other with
`source_pin_violated`. The `SelectedSource` the workflow keeps is copied from
the search result, so the approved plan states what was known about its
source, and every non-blocking finding the compiler raised, so the record the
user approves carries its own caveats rather than leaving them in the turn
that produced them.

**One translation compiles to one workflow.** Step order, source order and
terminal order follow the requirement ids rather than the order the translator
happened to list its operations in, so two listings of the same operations
compile to the same bytes and therefore the same approved revision. Inputs
still precede the steps that read them.

**Coverage is a proof.** Every requirement is carried out by
exactly one operation (`requirement_unsatisfied`, `duplicate_satisfaction`,
`requirement_unknown` for an operation naming one the plan does not state),
and that operation repeats the requirement's calculation fields --
`harness.plan.model.proof.mismatches` compares them field for field, so a `kind` that
does not correspond is `kind_mismatch` and any other disagreement (a
reduction, a window, a side's entity, an unresolved upstream reference) is
`operation_mismatch`, naming the fields. Beyond that: every operation feeds a
terminal one (`operation_unreachable`); every input names an operation whose
frame rests on one requirement, and no operation reads itself, directly or
through others (`dangling_input`, `input_is_a_comparison`, `cycle`). A
retrieved frame is a legal terminal when it answers a question that asks to
see a level or a trend: under `answer_mode="series"` whether or not a
calculation reads it, and under `answer_mode="computed"` only when one does
and an ask names it in `Plan.answered`. `Plan` already refuses an unread
dataset requirement under `computed`, so this module checks no answer mode of
its own. Any terminal may also be read by another operation, since an ask
answered by an interior result still gets that result. A comparison's result
answers the question and feeds nothing further.
Decisions are covered because the plan's requirements cite them.

**A requirement a source cannot meet is refused before approval.**
`check_evidence` runs on the selected source and compares it against the
requirement on seven counts: whether the source holds data; each entity by
name, and by role once a name resolves under more than one role column; the
requirement's period against the source's coverage window, under
`coverage.on_missing`; the currency and the price basis the source's unit
names; what the source's identity document binds, in entities and in the
window it was minted for; and the source the requirement pins by `spec_id` or
states in prose. No data, a missing or role-ambiguous entity, a currency or a
price basis that names something other than what was asked for, an entity the
definition does not bind, and a pinned or stated source that does not match
what was found are all errors, and the plan does not compile; a short coverage
window is an error only when `coverage.on_missing` is `"fail"`, and a warning
under `"report_gaps"`.

A stated role is checked by side of the flow. `creditor` and `debtor`,
`donor` and `recipient`, `lender` and `borrower` name a party whichever way
the money moves, so a requirement asking for one and a source resolving the
other is an error. A phrase the lexicon cannot place, and a role column it
cannot place, are warnings rather than silence. The exact check needs
`search` to say which requested entity each resolved entity answers.

A requirement that states `across` covers every member of each party it names,
one word per party, such as every donor of aid to Kenya (`['donor']`) or every
donor by every recipient (`['donor', 'recipient']`). `open_axes_for` matches
each word to one entity axis the source leaves open: `origin` for the giving
side, `destination` for the receiving side, and for a place noun such as
`country` the `observationAbout` axis when it is open over several members,
else the one flow axis open over several members that no other word covers, as
on a source keyed by debtor. The finding is `open_axis_unresolved`, an error,
when a word is narrower than a party (`bilateral donor`, `donor countries`),
when no open axis or more than one sits on a word's party, when a covered axis
holds fewer than two members or `search` did not count them, and when an open
axis no word covers holds more than one member or is uncounted, since each
member of the population would repeat once per member of it. At run time the
retrieved series have to hold at least two distinct entities under each
approved axis's column. A sum or a breakdown of the approved dataset names no
entity on an axis it adds up, so there the count of members its result states
(`SummedDataset.added_up`) has to be two or more. A source recorded without its open entity axes is
discovered again for a requirement that states `across`
(`DiscoveryLog.selectable`).

What a source cannot confirm -- no entities resolved at all, no coverage
window, coverage stated as breadth rather than an exact window, no
recognisable currency, no price basis for a current-price requirement, no
provenance to check a stated source against -- comes back as a warning for the approval summary,
at the severity `coverage.on_missing` asks for. A source stating no identity
document at all is an error: nothing was written to the definition store for
it, so no retrieval could serve it and no drift check could protect it. No
operation restates a series in other prices, so a requirement in constant
prices is met only by a source already in constant prices of that base year,
stated by the unit the definition binds by request or by the unit id. A
retrieved series states its unit in those two forms alone, so `get_data`'s
manifest is checked against the same reading. A source in current prices, in
another base year, stating no basis or no base year, or stating constant
prices only in its label, is `source_unusable`.

**Each step is checked against the tool it will call.** Its literal arguments
validate against the live `inputSchema`, with bound arguments held out of
`required`; a bound argument names a parameter the tool declares; the kind of
value a binding takes is the kind its producer yields and its consumer expects.
An analysis-mcp verb's arguments then pass the verb's own op-spec checks
(`arguments.op_spec_errors`), which refuse what the schema admits and the tool
refuses as `op_spec_invalid`, such as one predicate written twice. Each
refusal is `bad_args`.

**A tool the compiler builds calls for is pinned.** Each capability row carries
the hash of the argument schema it was written against, and -- once a server
declares one -- the hash of its output schema and its version too. A live
schema with a different pinned hash or version is `capability_schema_drift`;
a live schema declaring an output schema or a version the row pins as `None`
is `capability_unpinned`. Either way the plan does not compile, and `tests/pipeline/surface/test_capabilities.py` fails until the row is
re-read and re-pinned. Changing a tool the compiler targets therefore costs a
reviewed change here, which is the point.
Each hash covers the schema's structure as `surface.structural_schema` keeps
it: property names, types, `required`, enums, defaults and every other
validation keyword, with titles, descriptions, examples and comments dropped.
A reworded description moves no pin; analysis-mcp's
`tests/fixtures/tool_schemas.json` is where that wording is reviewed.

**The six analysis verbs beyond aggregate, growth and compare.** `rank`
orders `RankRequirement`'s entities and writes the requirement's own role
columns as `rank_by`. A rank stating no `reduction` is `rank_reduction_required`
in two cases. One is a retrieval, read directly or through filters, whose source
leaves open an axis the rank's input keeps no column of, holding several members
or an uncounted number. Each entity then holds one row per member of that axis in
each period, which `rank` refuses at run time without an `aggregation`. The other
is an input of several roles where a role other than the axis holds several
parties on the source, since only a role whose name binds one party alone
(`RoleDimension.single`) leaves one row per ranked entity. `sum_of`, `share_of`, `quotient_of` and `join` are two-sided
like a comparison, writing
`{role_column: ref}` entity bindings the same way and, for `join`, every key
explicitly: `join_keys` in the left frame's names and `right_keys` mapping each
to the right frame's column. The keys are the role pairs
`harness.plan.shapes.rules.join_key_pairs` finds, the roles both sides carry under one
name plus, where they share no entity role and each keeps one, those two
matched by value (WHO's `observationAbout` against CRS's `destination`). A join
with no pair, or one side keeping a breakdown or an open party outside its pairs,
is refused by that rule's `rejects`, at `propose_plan` and as
`input_shape_unsupported` here alike; `filter` writes each `Predicate` as the frame
grammar's own `ordered_threshold` or `category_match` shape, resolving an
`EntityIn`'s names against the upstream requirement's entities and the
source, the same way a comparison's side does. A `PlaceLevel` becomes a
`place_level` predicate on the type column of the role it filters
(`observationAbout_type` for a place, `destination_type` for a flow's destination, and so on;
`_place_level_column`), and the retrieval that filter
reads, directly or through other filters, asks `get_data` for that column with
`place_types: true` (`_read_by_level_filter`). A flow retrieval asks for no
party-totals option: a `/v2` definition with an open party role leaves out the donors and
recipients that total other parties (`party_totals: left_out`, dfo-apis' default), and
the version build cuts them. Admission moves a pin whose definition keeps them to route
5's copy that leaves them out wherever a step ranks, aggregates, or divides by a total of
the retrieval (`_window_pins`). Every kind gets `mismatches`'s
proof and its own operation-level checks (`entity_unresolved`,
`entity_ambiguous`, `entity_not_on_frame` for a name the frame it is read from
carries no column for, `keys_disjoint` for two keyed sides holding no entity in
common, `degenerate_sides`, `periods_disjoint`, and so on) exactly
as aggregate, growth and compare already did.

**`share_of` and `quotient_of` divide differently.** A `share_of` divides a part by
its whole, so two sides in different units, or one unit against none, are
`share_units_differ`, which the translator refers back to the planner for repair
with `quotient_of` among the permitted repairs. A share's denominator also has to
hold its numerator: on the donor and recipient sides, a denominator that shows it
does not hold a party the numerator keeps is `share_part_outside_whole`
(`harness.plan.search.groups.parties_outside`). A denominator Search derived as the numerator's
whole (`whole_of`) is not checked, since Search refuses a whole that does not hold its
part. Its permitted repairs are a `whole_of` of the
numerator's requirement, where the denominator's sources hold another population,
and a `quotient_of`, where the plan narrowed the denominator to a figure that does
not hold the numerator, such as each donor's aid over one donor's total. A `quotient_of`
takes any pair of units, as money over a population needs. A plan's money is read in one
unit before the compile (`harness.turn.price_gate.price_plan_reads`), but the
amounts of a share, or of a ratio of two amounts of money, are read in current prices, unless a side is a change over time: these are read in the prices of that change. The step pins each side's own unit (`numerator_unit`, `denominator_unit`) when its
source declares a unit ref, and analysis-mcp states the result in the unit the two
compose. A quotient's numerator is keyed by `axis` and its denominator by
`denominator_axis`, each resolved on that side's own frame, and `denominator_by`
maps the numerator's key column to the denominator's. A numerator that still holds
several members with no `axis` is `quotient_axis_required`, and a key its frame
carries no column for is `quotient_key_unknown`; both are repairs the planner makes.

**`compare` and `sum_of` pair two sides in one unit.** Two units are one when they
denote one currency, price basis and base year, whatever form each states: `USDollar`
at current prices and a request for current US dollars are one unit. A
requirement may ask for current prices or for constant prices of one base year,
and a side whose requirement pins its source is always served in that source's
own unit. When the pinned source serves constant prices, and either states no
base year by request or unit id or the other side is pinned too, no
requirement change states both sides in one unit. The pair is then `frame_units_irreconcilable`:
it names the pinned side's requirement, the translator refers it as
`requirement_unmeetable` so the planner asks the user, and it records a
`no_operation_covers` answer so a plan that then shows the two series apart may
decline the pairing. Any other pair with a side in constant prices is
`frame_price_bases_differ`, repaired by stating one unit on both sides, in
current prices or in constant prices of one base year;
`frame_units_differ` covers the rest. A side bound to
a unit by request is not pinned. Its converted frame states whose prices deflated
it (`deflation_basis`), which the request does not, so two sides in one currency
and base year deflated by different prices are refused when they run, by
analysis-mcp's `cross_frame_unit_mismatch`, which names each unit with its basis.

**Every issue is reported in one pass.** `compile_plan` never stops at the
first problem: a failed attempt returns the whole list, each issue naming the
operation, requirement or tool it is about, and a `Workflow` only when the list
is empty.

## Execution

The executor runs an authorised workflow as a recorded run and checks what
comes back. It makes no choice a plan did not state, and it stops with a typed
outcome the moment something is not as approved.

Execution lives in `harness.pipeline.execution`. Its tests live in `services/harness/tests/pipeline/execution/`.

### What it does

| Module          | Role                                                                                                                                                                                                                            |
| --------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `run.py`        | `execute_authorised`, which runs a workflow under a plan's approval; `execute_approved_plan`, which runs an approved plan through it; `resume_run`; and the private step loop underneath them: retries, checks, and transitions |
| `ledger.py`     | The run ledger: run records, typed authorisations, idempotency keys, and the run's status machine                                                                                                                               |
| `completion.py` | The completion gate: publishes each derived terminal frame with its replay recipe before a run completes                                                                                                                        |
| `artifacts.py`  | Reads the frame reference a step was compiled to produce out of the tool's structured result                                                                                                                                    |
| `classify.py`   | Decides what a tool's refusal calls for: retry, a choice for the planner, rediscovery, or a stop                                                                                                                                |
| `outcomes.py`   | `Accepted`, `MethodChoiceNeeded`, `Refused`, `RediscoveryNeeded`, and the session-state slot that holds the latest                                                                                                              |

`execute_approved_plan` is a library function for the harness to call once a
plan is `APPROVED`; it moves the plan to `EXECUTING`, runs it, and returns the
plan beside the outcome: `COMPLETED` once the run completed, `EXECUTING` while
an accepted run's publication is unfinished, and `FAILED` when the run stopped
or failed. Its caller is the `execute`
node of the studio workflow (`harness.graph`), which keeps the finished plan as
the workflow's own record of it. Nothing wires the executor into the
planner's turn: the planner and the executor never speak directly, and a run can
take longer than a model turn should.

### The properties that define done

**What runs is what was approved.** `execute_approved_plan` is the entry
point for every calculation: a plan that is not `APPROVED` is refused
(`not_approved`) untouched, and one that is starts through
`Plan.start_execution`, which refuses a plan whose content no longer hashes
to its `approved_revision` (`stale_revision`). The step loop underneath,
`_run_workflow`, is private -- reachable only for a run the ledger admitted
under an authorisation -- so nothing runs that was not authorised. Before the
first call it re-reads the tool surface and refuses to run
(`surface_changed`) if any step's tool has changed since the plan was
compiled: a different argument schema, a different output schema, or a
different declared version.

**Independent steps run together; dependent steps run in binding order.** The
step loop groups the workflow's steps into waves from `WorkflowStep.bindings`.
A step with no unmet frame binding joins the first wave it can, and a step
that binds another step's frame waits for the wave that step is in. Steps in
one wave run concurrently, and every one of them runs to completion.

**A run goes on with every step that does not rest on a stopped one.** A step
rests on the calls that give the frames its own call reads. Its call computes some
earlier steps itself, so it can finish when the separate call of such a step stopped.
Each call counts its own newest year. A stop in one ask's steps
therefore leaves the others their answers. A stop about the whole run ends it
once its wave is over: an expired approval, data outside the approval, a changed
tool surface, or a stop that names no step. The outcome a stopped run raises is
the first stop met, and its `also_stopped` names the rest, so each ask gets its
own reason and a replan can act on every stale source. `completed` names every
step that finished, in the plan's own step order, and `answers` each terminal
frame that stands, none when the run stopped before its reads were checked against the
approval, and a derived `ops_` one only once it is published with its replay
recipe (`harness.pipeline.execution.completion.published_answers`). The run is
recorded `failed` whatever it answers, so its key admits a new run.

**A wave's concurrency is bounded.** `Settings.executor_max_concurrent_steps`
(default 4) caps how many of one wave's steps may have their tool call in
flight against the MCP servers at once; a wave wider than the bound queues
at the point of call rather than opening every call in the wave together.

**Every argument is checked before every call.** A step's bindings are resolved
from the frames earlier steps produced, each checked as a `FrameRef`, and the
full arguments are validated against the tool's live schema. A step that cannot
be given valid arguments is `binding_invalid`, a compiler fault the run reports
rather than hides.

**Role columns are spelled the way the frame spells them.** The compiler names
a role column by the source's entity role, a flow axis such as `origin` on a
flow dataset; the frame `get_data` registers names it by declared property
(`financingProvider`) and may carry more role columns (`stat_var_*`).
`get_data`'s result reports the frame's `role_keys` and each coverage
dimension's axis, and before each step downstream of a retrieval runs, the
executor rewrites every column the step's arguments name and the role keys it
must declare (`harness.pipeline.surface.frame_columns`). A filter must declare every role
column of its input; every other verb the columns its arguments name. A `/v2` result may
leave out the columns that describe a role, such as a place's type, which dfo-apis does not
store on a calculated version (`harness.pipeline.execution.artifacts.holds_the_keys`). A role
the frame carries no column for is `column_unbound`, before the call.

**A step's StatVar count is bounded by the frame it reads.** A family retrieval read separately holds one StatVar per member the source has data for, which only the minted frame states. Which inputs a verb reads is decided in two places. The compiler (`harness.plan.shapes.roles`) refuses a several-StatVar input only where dfo-apis' analysis runner can never accept it: a frame a step such as a filter computed, whose stored recipe the runner reads unsummed, or a family apis may not sum over every axis it varies along. A `/v2` part lists every axis its variables differ on, marks those its definition binds, and says of each whether a build adds the variables over it; the family is summed only where every listed axis is summable (`harness.plan.search.families.default_reading`). Each refusal logs the step's kind and the check that made it (`harness.pipeline.compilation.shapes.log_shape_refused`). A retrieval no step has read, of a family apis may sum, goes to the runner whole, and the runner sums it into one StatVar before the verb runs, or refuses `stat_var_unresolved` with the fix. A rolling step over an open period is refused where a step under it reads such a retrieval of a flow source, its party totals cut, and the source counts more than one StatVar or Search did not settle its membership: the sum of a cut frame is a dataset version of its own that the step's newest year was not resolved over, so the plan reads that family summed at retrieval (`stat_vars='sum'`) or drops the step's `rolling` for fixed years (`harness.pipeline.compilation.shapes._rolls_over_a_cut_sum`). Read summed, every step gives the same figures except a filter and the retrieval itself, which show the total in place of each StatVar. dfo-apis names no base version for a sum over a cut rendering. A user's pick of `separate` on the plan card holds in the replan (`harness.agents.planner.submit.chain._picked_decision`), so the family cannot be read summed. The replan can drop the step's `rolling` only where the step's requirement cites the picked decision (`harness.agents.planner.submit.chain._outside_pick`); otherwise the entry ends `plan_not_ready`. After the call, `get_data` and every analysis verb declare their frame's `stat_var_count`, and a non-empty result must declare at least one StatVar and at most its verb's bound (`harness.pipeline.surface.frame_columns.bound_stat_var_count`):

| Verb                                                               | Compiler refuses a several-StatVar input       | Runner over a retrieval it may sum | Most StatVars declared |
| ------------------------------------------------------------------ | ---------------------------------------------- | ---------------------------------- | ---------------------- |
| `filter`                                                           | never                                          | keeps every StatVar                | its input's count      |
| `aggregate` grouping by `stat_var`                                 | never                                          | keeps every StatVar                | its input's count      |
| `aggregate` otherwise, `growth`, `rank`, `share_of`, `quotient_of` | a computed input, or a family apis may not sum | sums it into one                   | 1                      |
| `compare`                                                          | a computed input, or a family apis may not sum | sums each slice                    | its left input's count |
| `sum_of`                                                           | a computed input, or a family apis may not sum | sums each side                     | 1                      |
| `join`                                                             | a computed input, or a family apis may not sum | sums each side                     | 2                      |

A count outside the bound is `shape_mismatch`. A `get_data` asked to sum its family that declares more than one StatVar is one too, and it carries a `family_not_summed` payload with `do_not_retry`, so the turn closes on a message and remedy written for the user and spends no replan. A verb the runner refuses over a several-StatVar input stops the run with the runner's refusal. An input whose count is unknown (a `get_data` call that did not read the frame) leaves a `filter`, `compare` or grouped `aggregate` with the lower bound alone.

**A rolling step's years are written from the data the run retrieved.** A
`growth`, `rank` or `filter` step that states a period against the newest data
carries the tool's `rolling` argument beside the years the plan read from
Search (`harness.pipeline.compilation.rolling.is_rolling`). A call states its years relative to
the latest one (`harness.pipeline.compilation.rolling.relative_arguments`). dfo-apis counts that
year over the data the call reads, the newest one at least half of its series hold, and the
answer names it (`common.mcp.meta_keys.LATEST_YEAR_META_KEY`).

A rolling step, or a step that pairs rolling rows, such as a share or a join, goes to
`calculate` with every step under it that rests on a rolling step
(`harness.pipeline.compilation.rolling.calculations`). They are one derived dataset, which counts
one latest year, and its stored definition names no year. The run keeps that result as the
step's. A step computed inside another's call is called by itself only when it is an answer
of its own or another call reads its frame. That call counts its own latest year, which can
differ, and the answer's notes then say so (`harness.graph.answer.answer_notes`). The outcome
carries the year of each call in `anchors`. A calculation past the limits of one derived
dataset is refused `calculation_too_long`.

The rolling steps that some step reads together form a group
(`harness.pipeline.compilation.rolling.anchor_groups`), and the plan states one newest period
for it. The group's rolling years, less
their offsets, state the newest year the plan was checked against, and the run
reads them moved later only. A call that counts from an earlier year stops the run, and the user
asks again to plan from the year the data holds. Translation reads the same newest
years before approval (`read_anchors`, the run's own calls, with no
ledger) and states the plan from the earliest of them, so this stop
fires when the data changed between approval and the run, when translation had
no time to read them or met a method choice or a source to discover again, and
for a plan translated before translation read them.

| Stop                                                                                   | Reported as                                                                                       |
| -------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------- |
| A call's newest year is before the one the group's rolling years, less offsets, state  | `rolling_anchor_behind_plan`, with a payload of the same code                                     |
| A rolled start is before the first year its retrieval's evidence records               | `rolling_window_outside_dataset`, with a payload of the same code                                 |
| The two sides of a paired step have no row in common                                   | `empty_answer`, with a payload of code `rolling_pair_unmatched` naming each side's newest year    |
| A rolling step answers rows and names no latest year                                   | `step_result_unusable`                                                                            |

Each payload classifies as a stop, so the turn closes
on it and spends no replan.

**Results are read as the values they were declared to be.** A step's frame
reference is read the way its capability says (`Extract`), never from digest
text; a result that does not carry one is `step_result_unusable`.

**Retrieved evidence is checked against the source it was bound to, not
whatever a tool answers with.** Each retrieval named in the workflow's
`evidence_bindings` is checked against the one `SelectedSource` that binding's
`spec_id` names -- the source the step was compiled to retrieve -- never one
looked up by whatever `spec_id` the tool's own answer happens to carry. The
manifest `get_data` returned is read into `RetrievalEvidence` and
`check_evidence` runs it against that bound source: a manifest under another
dataset id is `source_drift`, the required entities have to
be present, the period covered, each series one observation per year, rows
returned, and its statistics present -- missing per-series statistics, `None`
or a table with no rows alike, always refuse, since a check that cannot run is
not a passed one. Per-series figures are computed from the version's registered
frame: `FetchSeriesStats` (`harness.pipeline.execution.statistics.default_fetch_series_stats` by
default) reads the frame back from the materialisation store and computes the Arrow
table `evidence_from_retrieved` reads column by column
(`data_mcp.frames.frame_statistics.frame_series_statistics_table`). A caller whose tool surface allows no real
upstream call, such as the scripted studio eval
(`testkit.harness.scripted_plan.scripted_fetch_series_stats`), injects its own. A
series short of its period, or missing years, keeps its entities and its
largest absolute value on the finding; the entities the approved source names none
for, such as the donors of an open population, are named through
`LabelRefs` (`harness.pipeline.execution.statistics.default_label_refs`, the graph's node batch
route, and before it the label a calculation's own rows give a code, which says when the row
holds only the amounts recorded on the code itself), at most `LABELLED_REFS` refs a check, the largest series' first. A
lookup that fails or outruns `LABEL_ALLOWANCE_S` leaves them unnamed. A
statistics fetch that times out or fails in transit (`StatisticsUnreachableError`)
stops the run as `transport_failed`, and an artifact the run cannot trust or
read (`StatisticsUnusableError`) as `step_result_unusable`: neither says anything
about the data. An error stops the run as `requirement_unmet` with every finding attached. Under `coverage.on_missing = report_gaps`, missing years are recorded
on the evidence instead of stopping it, and so is a named entity the approved
source resolved but the retrieval holds no series for, such as a donor whose
reporting stopped before the period, while another named entity on the same
column of the approved source remains: the run answers for the rest, and the answer names the one left
out (`harness.graph.answer._left_out_entity_sentences`). A series that starts
late, ends early or misses years is recorded as `window_short` or
`coverage_gaps`, naming its entities (`EvidenceIssue.entities`), and the answer
states it where it misses the period the model wrote
(`harness.graph.answer._short_series_sentences`). A step that narrows
to left-out entities alone, a side narrowed to one or a filter keeping only
them, stops as `requirement_unmet` before the first derived step runs
(`_left_out_narrowing_stops`, reading the narrowings off the
compiled arguments through `harness.pipeline.surface.frame_columns.entity_narrowings`).

**No in-place refresh: what a tool says can be retried is retried, and what
needs rediscovering goes back to the planner.** A transport failure and a
`retry_after_delay` refusal are retried up to three attempts, waiting the
delay the refusal names or a doubling backoff, capped at thirty seconds -- a
delay that is negative, not finite, or not a number at all is ignored rather
than honoured. Each wait is drawn uniformly between that delay and twice it,
still capped at thirty seconds, so calls refused together retry at different
moments. The studio's direct calls (`harness.studio.clients.executor.McpExecutor`)
retry a `retry_after_delay` refusal on the same policy. A queued mint that
failed on a moved source revision arrives as one (`upstream_error` naming
`upstream_version_changed` as its `upstream_code`), so it is retried in place.
Neither a bare retry fixes: a synchronous `upstream_version_changed` says
`refresh_then_retry` on the wire, and `definition_not_held` says
`correct_and_retry`, but the approved `spec_id` has already left the store, so
retrying reaches the same absence. `open_role_unavailable` is
`correct_and_retry` too, yet Search refuses a re-resolved identity that keeps
an open role the StatVars it elects declare no role on, so the same
identity refuses again and the source must be searched for afresh. All three
come straight back as `RediscoveryNeeded`, naming the requirement and source
that need discovering again -- a new discovery under a new plan revision,
which only the translator can do. A rediscovery for a step carrying no evidence binding names nothing to
rediscover. When the same call can get past it (`repost_recovers`, over `common.mcp.refusal.REPOST_RECOVERS_CODES`: `upstream_version_changed`,
which the analysis runner answers when a root read at its newest version met an upstream refresh
mid-load) the step is called once more at once, within `MAX_ATTEMPTS_PER_STEP`. Otherwise, or when
that call refuses too, it is `step_refused` with the refusal's message.

**A step runs under one absolute budget.** Every workflow tool's capability pins
`call_timeout_s` (180 seconds for `get_data`, 150 for a verb, which waits while
dfo-apis builds its result), and a step runs
every attempt and every retry delay under one deadline, `step_budget_s`: three
calls at the full timeout, the longest delay before each retry, and a
30-second evidence allowance on top for a retrieval, 630 seconds for `get_data`. A
verb's step reports "Still computing" with the seconds taken every five seconds. Each call's
timeout is clipped to what remains. The evidence check's own statistics fetch
runs under a deadline of its own -- what's left of the step budget once the
check starts, capped at that 30-second allowance -- so a fetch that outruns
it stops the step `transport_failed` with its own detail instead of spending
the rest of the step's budget. A step that runs past its own budget is
`transport_failed` too.

A `correct_and_retry` refusal is never corrected here either, and
`classify.py` places every code both servers can send. Fourteen whose `fix` is a
set of alternatives -- which unit, which facet, which entity, which window,
which denominator -- are `MethodChoiceNeeded`, with the candidates attached
for the planner to settle with the user. Nine more are stops **because the
compiler already rules them out**: it writes every column list from the
source's own roles, validates each argument against the live schema, checks
the capability implements the kind, reports a join with no common key itself,
and writes the predicates. One of those arriving is a compiler bug, not a
choice for the user. `quotient_of_side_unit_unsupported` is a stop of the other
kind. Its `fix` names the side and why it has no unit to compose, and dividing
something else is a different plan. Every remaining refusal is `step_refused`. A stop keeps
the refusal's own `fix` on `Refused.payload` either way -- what it withholds
is an action, not the alternatives.

**A run is accepted only when everything holds.** `Accepted` carries an
`EvidenceRecord` per requirement -- the frame, the source, the measures and
window found, the citation, and any gaps the requirement accepted -- and a
`StepRecord` per step, so an answer can say what it rests on.

### What waits on the analysis service

Analysis verbs return only `{spec_id, content_version}` as structured content,
so a derived result's unit, window and coverage cannot be checked here yet; the
verbs' own typed refusals are the guard. When analysis-mcp adds a structured
result summary, `check_evidence` gains a second adapter and `evidence_bindings`
can name terminal steps too.
