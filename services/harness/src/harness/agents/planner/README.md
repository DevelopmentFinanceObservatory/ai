# planner

The planner drafts a methodological plan for a development finance question and
holds it at the user's approval. Nothing computes until they say yes; the harness
may start retrieving the card's data when it offers the card
(`harness.pipeline.early_mint`).

It settles methodology and states what evidence the answer rests on, then stops.
Finding the data, proposing the operations and compiling the workflow are the
translator's and the compiler's, so no tool name, column or operation appears
here.

The package is `harness.agents.planner` (`services/harness/src/harness/agents/planner/`), and its
tests live in `services/harness/tests/agents/planner/`.

## What it does

`harness.agents.host.adapter.PlannerAdapter` runs the planner in the turn's `planner`
node, one run of `harness.agents.planner.run.run_minimal_planner` per entry. The run is
a Pydantic AI run (`harness.agents.planner.pydantic_run.run_planner`) on the planner's Gemini
model (`harness.agents.models.gemini_model`), with a short system instruction
(`harness.agents.planner.prompt.instruction`), a brief rendered from the entry's session state
(`harness.agents.planner.prompt.brief`), and three tools (`harness.agents.planner.prompt.declaration`):

| Tool        | Behaviour                                                                                                                                                                |
| ----------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `plan`      | Takes the whole draft program (`harness.agents.planner.draft.model.Draft`): read steps, the steps that compute from them, the ask each answers, and the asks it declines |
| `ask_user`  | Asks the user one question and ends the run; the turn pauses on it, and the answer runs the planner again with the question and answer in its brief                      |
| `get_skill` | Reads a skill page through data-mcp (`harness.pipeline.surface.skills.read_skill_page`)                                                                                  |

The model writes what the question decides: which reading each read uses, the
ops, the side an op runs over, years only where the question names them, and the
ask each step answers. `harness.agents.planner.draft.lower` writes the rest of the plan from the
draft and the turn's readings: its decisions, each pin's parties and period, the
unit of a pin whose prices the user chose, the place-level filter before a step
over every country, and the like. Any other pin states no unit, and the plan reads
all its money in one (`harness.turn.price_gate.price_plan_reads`): the unit the user
chose, else the prices their latest message naming any names, whichever turn it is of
(`harness.pipeline.evidence.named_prices.named_prices`), where every amount offers them, else the one the plan being edited reads, else the one the conversation holds data
of the plan in, else the one the last turn that showed money used, where every amount of
the plan offers exactly it (`harness.turn.slots.units.last_money`), else constant prices
over several years and current prices over one. Current prices that were only the default
for a single year bind no later plan over several. The unit that one amount divided by itself, as in two years, took stands in where a turn
showed no money (`harness.turn.price_gate.plan_money`). An answer in other prices than the
last earlier turn that showed money says so, and so does one in current prices of
data the conversation holds in constant ones by default. Either gives a reason only where
the user chose the prices, or where a trend follows one year's default. One that this order keeps in the
same prices says it follows them (`harness.turn.price_gate.moved_prices`). Constant prices that were only the
default give way to current ones over years they are not served for. A plan's default lasts
the conversation once an answer has shown its figures (`harness.turn.slots.units.show_money`).
A fetch outside a plan chooses in the same order (`harness.turn.price_gate._fetch_unit`),
keeps the currency its data was searched in, as a plan reading that data alone does,
and takes the unit another fetch of its turn chose. Words
that fix the prices of one dataset ("nominal GDP") fix that dataset's alone. A question about
prices, a remark on the figures shown, and a denial that leaves no one kind choose none, and a
denial of one kind chooses the other (`harness.pipeline.evidence.chosen_prices`). Amounts
compared or added that cannot all be read in the plan's unit are read in current prices, and so
are those a join sets side by side in one table, unless one of them has no
current prices or is in constant ones the user chose (`harness.turn.price_gate._level_tables`). A
share of money, or a ratio of two amounts of money such as aid over national income, is
calculated in current prices, for one year, for each of several, and pooled over years,
whatever prices the user, the conversation, or the plan gives its amounts: the constant prices
of each donor use that donor's own price index, so a share of them differs. A share or a ratio
with a change over time on either side is calculated in the prices of that change, so it is
what dividing the changes shown gives (`harness.plan.model.requirements.divides_change`), and
its amounts follow the order above as any other does. A share pooled
over years divides the total of its part over those years by the total of its whole, and a
program that adds yearly shares up is refused with that way on
(`harness.agents.planner.draft.lower_reads.rests_on_yearly_share`). A share in current prices
decides no prices for later reads. An amount of money per person, or per any other count, keeps its
prices, and so does one amount divided by itself, a change over time. An amount the plan
also shows keeps its own prices, and the share reads a copy of it
(`harness.plan.model.plan.Plan.share_copies`). The plan card and the answer say so
(`harness.agents.planner.translate.asked_prices.share_prices`). Where an amount of the share
has no current prices, the share follows the plan's rule for amounts it combines, and the
answer says why (`harness.plan.model.plan.Plan.money_shares`). An edit that moves
figures out of the prices they had says so in the answer (`PRICES_MOVED_SLOT`). A unit the
user chose gives way to no other: the plan is refused with the reason and a way on, and the
reader hears why. The model writes the words of a search and the unit of a read, so prices they name count only
where a message of the user names them too (`harness.pipeline.answer_digest.answer_digest`,
`harness.turn.slots.units.prices_in_words`), and a base year only where it names that year. A pick
and words are one order of the user's choices: the newest wins, each pick holding its place
among the user's words (`harness.cards.units.price_decisions.decided`). Where an amount does not
come in the prices named, the reader of a fetch hears which (`harness.turn.price_gate.lacked_prices`) and
the figures follow the rest of this order. Prices
only the model named find the data and are settled as if nobody named any: data found in constant
prices takes the default base year over several years, in a fetch as in a plan, and a read with no
reading is searched in its unit (`DatasetRequirement.search_unit`) and held to its currency alone. A read of a reading that states a unit, measure, code or
source goes back only where it contradicts the reading (`harness.agents.planner.draft.lower_reads`).

Every `plan` call lowers the draft and admits the plan as a `propose_plan` call,
the name every proposal is stored and admitted under
(`harness.agents.planner.submit.chain.PROPOSE_PLAN`). `harness.agents.planner.tools.propose_and_translate` records
the plan, runs the translation on it, and declares it ready for the user's answer
in code when it compiles (`declare_ready`), adding the approval summary to its
answer under `summary`. The rest of this document calls that admission
`propose_plan`. A compiled program ends the run with no further model call. Any
other answer goes back to the model as every problem found at that stage, each
`{step, field, code, say, fix}` in the draft's words (`harness.agents.planner.prompt.refusals`),
and the model sends the whole program again. An ask declined for a reason no code states is
asked about once a run, while a `plan` call is left; a draft that compiled with one is
the run's plan where no later draft compiles. After `MAX_PLAN_CALLS` drafts that do
not compile, or `MAX_GENERATIONS` model calls, the run ends refused.

An entry is a first draft, an amendment of the plan on the card, a repair after a
run-time refusal, a pick of a decision on the card, or the resume of an ask; the
`harness.agents.host.adapter` module docstring says what each drafts. An amendment
drafts the whole program again from the prior program, which
`harness.agents.planner.draft.program.store_program` keeps beside each plan it compiled. A plan stored
with no program is projected to one (`harness.agents.planner.draft.project`), or, where the draft
vocabulary cannot state it, redrafted from the card's step lines.

The run writes each model response and the answers of its calls to the turn's
transcript. A tool call reads its steps from that transcript through
`harness.agents.planner.session.SessionCall`.

## Skills

The brief lists the skills its readings name, each with its description, and the
instruction has the model call `get_skill` when one covers a choice the program
makes. `get_skill` calls data-mcp's `get_skill` through the harness's
`harness.pipeline.surface.tool_surface.ToolSurface`, the surface translation discovers on: a skill's
first page, or one file with `path`. The tool answers with data-mcp's text, a
refusal included, so a deployment with no Skills API answers
`capability_unavailable` and the planner drafts without the skill.

## Typed results

Admission, translation and the planner's tool bodies answer with one of
`harness.pipeline.results`' typed shapes (`ok`, `problem`, `referred`). A `problem`
carries a stable `code` from the shared `ProblemCode` vocabulary and, where the
next step is known, an `action` naming the call to make next. The translator's
core functions answer the same way, from one vocabulary. `propose_plan`'s
`translation` is `ok` once the plan compiled, or the `Referral`'s own fields, with
its `outcome` from the closed set, read straight off the tool result. The
proposal's own `outcome` stays `ok` either way, since the version is recorded. A
call amending the recorded version and changing nothing retries a transient
referral: translation runs again on that version, and no new version is recorded
and no plan round is spent (`harness.agents.planner.tools._transient_retry`).

## The plan record

A `Plan` states the question, its `answer_mode` (`series`, the default, or
`computed`), every `Decision` the plan makes, the `EvidenceRequirement`s those
decisions fix, and, once translated, the `Translation` and `Workflow` that
carry them out (`harness.plan.terms.operations`, `harness.plan.terms.workflow`).
`propose_plan` gives a first draft stating no `answer_mode` the one its
requirements define (`harness.plan.model.requirements.answer_mode_of`): `series` where a dataset
requirement nothing reads is the answer, and `computed` where every dataset
requirement feeds a calculation.

A `Decision` carries the alternatives considered, the choice, a one-line
rationale, and whether the user or the planner settled it. Its `slot` names it,
and a plan's slots are unique.

An `EvidenceRequirement` is one of a typed family. A `DatasetRequirement` states
what data an acceptable retrieved result rests on, in fields code can check a
retrieved frame against: the `measure`, the `entities` and optional `source` in
the words of the question; a closed `period` of calendar years, an `annual`
frequency, an optional `unit` keyed the way the frame grammar states one
(`currency`, `prices`, `base_year`), and what to do about missing years
(`coverage.on_missing`), and an optional `breakdown` that splits the total by a
classification's codes at one level, such as sector groups. Every other
calculation the plan needs is a derived requirement stated in plan vocabulary:
`AggregateRequirement` reduces an input's rows by `group_by` (period, entity,
or a breakdown's codes alone), and an empty `group_by` reduces every row to one
figure over every year, party and code; `GrowthRequirement` states a
window analysis-mcp computes `(value_end - value_start) / value_start` over;
`ComparisonRequirement` takes the difference between two requirements' results
(`minuend` minus `subtrahend`) at each common period and answers the question outright; `SumOfRequirement`
adds two single-series results at each period both report, leaving out a
period only one reports; `RankRequirement`
orders every entity, and keeps the top or bottom N when it states `limit`,
reading one year when `window_start` and `window_end` state the same year and
reducing an input that spans several years to one value each first otherwise; `ShareOfRequirement` divides one
requirement's result by another's, period by period, when the two sources declare one unit
or both declare none; `QuotientRequirement` divides one measure by another
at each period both report, in the unit the two compose, either as one figure
or per entity of `axis`, where `denominator_axis` names the same entities
on the denominator, by the role they state there or `'country'` where they
state none, so each divides by its own counterpart; `JoinRequirement` joins
two requirements' results on the keys they share; and `FilterRequirement` keeps
the rows that satisfy every one of a conjunction of predicates: a value or
year threshold, a `PeriodIn` listing the years to keep, an `EntityIn` naming
entities, or a `PlaceLevel` keeping one level of place, each stated once, since analysis-mcp's filter refuses a predicate
stated twice, an `EntityIn` naming the same entities in another order
included. Two `EntityIn`s whose names resolve to one entity, such as one
naming it under its role and one under none, write one predicate too, and the
compiler refuses that filter with `bad_args`, by analysis-mcp's own op-spec
check (`harness.pipeline.surface.arguments.op_spec_errors`). A `PeriodIn` states years asked
for apart, as 2000 and 2020, in one predicate over a dataset read from the
first to the last. Each year it lists has to be one its input holds, it takes
no `rolling`, and the compiler writes it as analysis-mcp's `category_match` on
`time_period` (`harness.plan.shapes.roles.year_filter`). An `EntityIn` keeps only names
the dataset requirements behind its input state, under its `role` when it
gives one (`harness.plan.model.plan.unknown_names`, which the compiler reads for
`unknown_entity`). A breakdown's codes are no entities. The frame holds the
labels apis decodes for them, which no plan knows, so a filter keeps no
sector by name, and a requirement whose measure names the sector reads it. A
two-sided step reads a side naming no entity as one series on every role but
its key, so a side over an `across` party nobody named is refused with the
pooling remedy (`harness.plan.shapes.roles.open_on_whole_side`, which the compiler reads
for `entity_required`). A dataset
requirement may pin `source_spec_id` to the exact dataset definition
discovery is to use, after which discovery has to find that definition and
nothing else. A pin needs no decision, since the requirement states it. A pin
of a dataset the planner was shown, a series the orchestrator fetched
included, is honoured from its block or its identity on record with no
search. A referral names the candidates' `spec_id`s, since pinning one is
how a `source_ambiguous` referral is settled.

`propose_plan` refuses a `SumOfRequirement` adding two datasets unless
it cites a decision resolved by `user` (`combination_unasked`): whether two
datasets add up without counting a flow twice, as ODA loans count in both
aid and debt flows, is the user's to settle. Tables of a provider's flows,
the OECD and ONE aid tables whose provenance Search serves with account
`provider` (`harness.plan.search.envelope.PROVIDER_ACCOUNT`), are the exception: their
skill says how they add up, so a sum of them needs no user decision. Its
sides read one dataset, or only those tables, when every dataset
requirement they read pins a source whose provenance states it: a
block the planner was shown, or a source the translator's discovery
recorded. The check reads the pins the planner wrote, before `propose_plan`
moves a pin to its copy over the requirement's period. A `user` decision a
`SumOfRequirement` cites needs the user's pick on a combination ask: the
`combination_unasked` refusal's action carries the ask's options
(`harness.agents.planner.submit.pins.COMBINATION_OPTIONS`), Studio shows them with no free-text
box, and the pick comes back as the option's id. A combination ask asks about
the sum the `combination_unasked` refusal before it names in its `detail`:
the requirement id and the datasets its sides read. Each refusal binds the
first ask after it and no other, so a second ask with no new refusal before
it asks about nothing. A dataset requirement whose dataset no pin states
reads a dataset of its own, named `spec:<source_spec_id>` for a pin whose
dataset the turn cannot read and `requirement:<id>:<revision>` for an
unpinned requirement, where the revision is the
`harness.pipeline.translation.discovery.describe.requirement_revision()` hash of what it asks for. A pick
over one unknown side settles nothing for a sum over another, nor for the same
requirement id asking for something else. A sum over datasets that
are not all tables of a provider's flows passes `combination_unasked` only when the
user's latest pick for that requirement over those datasets is `add them`
and the sum cites a `user` decision whose `chosen` is `add them`. Typed
text, a skip, an answer to another question, or a pick for another sum or
for the same sum over other datasets does not count. A Studio turn opens its
own session, so a sum the amended plan already stated unchanged, over the
same datasets and citing the same `user` decisions to add them, keeps its
sum without a new ask, unless the user has answered any combination ask in
the session, about this sum, another, or nothing, with anything but
`add them`.

While a `pinned_source_not_found` referral withholds the sources found in
place of a pin, because they drop the pinned source's scope, `propose_plan`
refuses the requirement unpinned with its `entities` and `across` unchanged
(`source_not_offered`): the translator's fresh search would settle on a
withheld source. The planner makes the referral's `repair` or asks the user.

`propose_plan` refuses as `source_not_offered` a plan that retrieves a
spec_id the executor refused since the session's last first draft
(`harness.plan.state.plan_slots.REFUSED_SPECS_STATE_KEY`), unless the refusal's code is one
a refreshed or re-registered definition recovers from
(`harness.pipeline.execution.classify.RECOVERABLE_SPEC_CODES`) and a Search call made after the
refusal settled on that spec_id: a reading of the conversation, the search
for an input the planner pinned nothing for, or a compile
(`harness.agents.planner.submit.chain.refused_in_force`). An answer the turn served from
before the refusal keeps its own time. The rule covers the pin a
requirement it states or carries names
(`harness.agents.planner.submit.chain._refused_spec_pinned`), and the pin the plan records
for it. That is the copy over the requirement's period that `_window_pins`
makes, the pin the compile alignment moves it to, and the one dataset Search
settles on for a calculation input the planner pins nothing for
(`_refused_spec_retrieved`). Search answers one dataset the harness cannot
steer, so the same words settle on the refused spec_id again. The planner
pins another source or changes what the input asks for. `detail` names the
requirement as the planner states it and any pin it states, and for a
recorded pin adds that pin as `retrieved`. `harness.agents.host.adapter` leaves
those spec_ids out of the pin sources and names them in the brief.

An entity's words can name more than one graph node, as "Congo" names both
the Republic of the Congo and the Democratic Republic of the Congo. Search
then answers an `entity_name_ambiguous` referral. Each reading in its
`ambiguous_entities` holds one entity's `(name, role)` and the candidate nodes,
each a `ref`, its graph `label` and a `pick`, so "aid from Congo to Congo" gives
two readings, one per role. A `pick` names the requirement and the reading as
well as the node (`harness.plan.terms.records.entity_pick`), as
`flows|donor|Congo|country/COD`. The planner
settles a reading itself when the question or brief decides it and asks the
user otherwise, one ask per reading offering its candidates by `pick`, and
states the node in the entity's `dcid`, keeping its name and role. While the
referral is pending, `ask_user` refuses an ask whose candidates are
not all the picks of one reading. The referral's
`repair` carries that instruction (`harness.pipeline.translation.referral.REPAIR_OF`), so the
planner reads it only when such a referral is pending, and the planner's
instruction does not name the kind. Two entities of one requirement never state
the same `dcid`. `propose_plan` refuses as
`invalid_plan` a `dcid` that is neither among the candidates a pending
`entity_name_ambiguous` referral offers for that entity nor unchanged from the
plan being amended (`harness.agents.planner.submit.pins._entity_dcid_unoffered`). It refuses
too a `dcid` other than the node the user last picked for that entity, and one
stated for an entity an ask offered that the user has not answered
(`harness.agents.planner.submit.pins._entity_dcid_unpicked`). A pick keeps binding when Search
refers the same requirement again, since the new referral offers the same pick.
The latest answer about a reading stands, so an answer in the user's own words
releases an earlier pick, and a message the user types or an amendment of the
approval card releases every pick. An ask the tool refused offered
nothing. An entity nobody asked about, or one
the user answered in their own words, the planner settles.

A name an aggregate step leaves out (`without`) or a filter keeps of an open side
can fit several nodes too
(`harness.pipeline.translation.discovery.definitions.resolve_left_out`). The
referral holds each such name of the plan once, with every node it fits and all of
them together as one more choice, and only the user settles it. The server writes
the nodes they picked on the name in every step that states it, so it means the same
bodies in a sum that leaves it out and in a filter that keeps it, and
`propose_plan` refuses any other statement of it
(`harness.agents.planner.submit.pins._left_out_dcid_unpicked`). A filter keeping
several nodes for one name yields a row for each, so a share, a comparison, or a change
that feeds one, reads their total per period, which the server adds
(`harness.agents.planner.draft.lower_ops.bodies_totalled`).
A name that is no one body of its side, such as a sector or a town, is refused
before approval as `member_unknown`.

A row asked for its members cannot pin a group's own node, so Search offers
such a candidate, the UN's "Central Africa" beside the African Union's, by the
group's registered name. The candidate carries that name as `restate_as` and
its `pick` ends with it in place of the node. The planner states it by setting
the entity's `name` to `restate_as`, `members` true and no `dcid`, and both
checks count such an entity as that candidate's, keyed by the reading whose
candidate it restates. Two readings of one role that offer the same group
restate it alike, so an entity restating it passes when either reading admits
that group, even if the user picked another candidate for the other.

A pin's identity carries the years of the search that found it.
`propose_plan` moves each pin whose identity is on record to the dataset
dfo-apis' route 5 stores for the edit setting its window to the requirement's
own period (`_window_pins`, `mint_window`), so the plan retrieves the years it
states, and records the copy beside the original. One decision
cannot fix a pin over two periods.

A pin keeps every party its definition binds. A definition found for aid to
Afghanistan, Somalia and Haiti, pinned by a read naming Afghanistan, retrieves
all three recipients. A step that pools such a read, an aggregate grouped by no
entity or a whole side of a two-sided step, and a `named` rank over it are
refused as `source_wider_than_requirement` over any column binding a party the
requirement does not name on it. A `population` rank is refused only over a
column, other than its axis, on which the requirement names a party, and only
once it states a reduction; its axis is the field it ranks, and stays whole
(`harness.pipeline.compilation.checks.width.WidthChecks._check_source_width`). Where the requirement names a
party on the column, the repair is a filter on the read keeping those parties
before the step, under the role a filter on the read accepts for that column,
or with no role where none does. Where it names none there, the repair is to
name on the read the parties the question asks for.

Each requirement cites the decisions that fixed it
in `decision_ids` and, if derived, names the requirements it reads: the
requirements form a DAG, and a comparison is terminal: nothing may read one.
Under `answer_mode="computed"`, every dataset requirement has to feed some
calculation; under `answer_mode="series"`, a dataset requirement nothing
reads is itself the answer. Once a plan states any requirement, every
decision has to be cited by one.

The planner chooses between the two dividing kinds by what the question asks
for, without reading a source's unit: `share_of` for a part of its whole, both
in one unit, and `quotient_of` for any other division, such as a per-head
figure or "divide one by the other". An `axis` or a
`denominator_axis` names a role its side's entities state, or `'country'` for
places that state none.

An ask the orchestrator marks as totalled across a party (`AskBreakdown.over`)
holds a `share_of` or `quotient_of` answering it to a whole spanning that
party; a share keyed by the party and pooled across it needs a pool of two or
more. A denominator naming, on that side, only entities its numerator names
divides the member by itself, as the United States' ODA to Kenya over a total
naming the United States and Kenya does, and the plan is refused with the way
out as `whole_is_its_member`: keep that party open in the denominator's
`across`, name the group the user named as the whole, or, when translation
finds no source holding every member, decline the ask with the code its answer
names (`harness.plan.model.plan.check_wholes_span_their_totals`). `Plan` validation
compares names as the plan writes them. Admission checks again by graph ref,
each side's names resolved against the source its dataset requirement pins
(`harness.agents.planner.submit.pins.entity_refs`), so "United States" over a whole naming
"United States of America" is refused when both resolve to one ref; two
names are compared as written where either resolves no ref. `Plan` validation
checks the ask's `over` alone, so a stored plan keeps loading; admission also
checks each share's own `over` and the axis a keyed share pools across, for the
shares and quotients a plan adds or changes. The
orchestrator's `plan` call is refused until each party a search held open is named
in the `by` or `over` of some ask, where `country` in `by` names a receiving party
(`harness.tools.asks.breakdowns_missing`).

A dataset requirement whose `across` states the place party, such as
`'country'`, names no place. When its source
leaves `observationAbout` open, the retrieval holds every place with data at
every level: the world, regions, World Bank groups, countries and their
subdivisions, or the countries alone when apis cannot list them all. A rank,
an aggregate that does not group by entity, a `share_of` and a `quotient_of`
over it are refused until a filter with a `PlaceLevel` predicate keeps one
level, named by its Data Commons type (`PlaceType`: `Country`, `Continent`,
`AdministrativeArea1` and the rest). That filter reads the requirement directly
or through other filters, and states one level. The rule lives in
`harness.plan.shapes.rules.rejects` (`FrameShape.mixed_levels` and `place_typed`, each
read from the frame's roles), and `harness.plan.shapes.roles.level_filter` names the role
each `PlaceLevel` keeps one level of. The plan permits the filter, since it
cannot know which axis the word covers, and the compiler demands it from the
selected source (`harness.pipeline.evidence.entities.opens_place_axis`); analysis-mcp refuses
the same calls at run time as `place_levels_mixed`. Where the word covers a flow
axis instead, as IDS holds its debtors on `destination`, the axis holds parties
served without their group totals. A `PlaceLevel` naming that `role` reads the
flow side's type column, and sets `strict` to keep a party's countries, so
analysis-mcp refuses the filter when a party on the role has no known type.
A draft's `filter` names the level the question names. Lowering writes a
filter keeping `Country` after a read across countries whose one reader is not
a filter (`harness.agents.planner.draft.lower`). The card names the level
(`harness.cards.plan_card.display`): "Keep countries", "Rank the top 10 countries".

Every part of a plan is a `StrictModel`: frozen, and closed to fields it does not
declare, which makes a revision a value. `plan_revision()` hashes one (canonical
JSON under SHA-256, leaving out `status` and `approved_revision`), `approve()`
records that hash on the plan, and `start_execution()` refuses a plan whose
content no longer hashes to what was approved.

`PlanStatus` runs `DRAFT` → `PENDING_APPROVAL` → `APPROVED`, then
`EXECUTING` → `COMPLETED` | `FAILED` for whatever runs an approved plan. The
planner writes `DRAFT`; `with_translation`, which only the translator calls,
writes `PENDING_APPROVAL`. No code writes `REJECTED`, which plans stored by
earlier planners can carry. Every transition returns a new `Plan` rather than
mutating one, and each refuses the statuses it does not apply to: a plan is
translated only as a draft, approved only while pending, completed or failed
only while running.

`harness.agents.models.settings.AgentSettings` holds the model the planner runs on,
`PLANNER_MODEL_NAME`, pinned to a concrete version rather than a floating alias
so an eval score stays attributable to one model. It sits here rather than in `harness.settings`, which
configures the service around the agents, so that reading a model string costs a
caller none of that surface.

## Years a step reads

A frame holds some years today, and newer data moves them as `harness.plan.shapes.rules.PeriodDrift` says. Each first or last year is fixed, follows the newest data, or, for a last year, is open to each series' own newest. A year stated with `rolling` follows the anchor, the newest year at least half the series hold, moved by its offset. The plan states the rolling years of one group (`harness.plan.model.requirements.rolling_groups`) from one anchor. The run sends a calculation as one call (`harness.pipeline.compilation.rolling.calculations`), and dfo-apis counts one anchor for every rolling year in it, so a rolling step that is an answer of its own can stand on another year than the calculation that reads it. A dataset retrieved with `period_end_open` keeps every later year a series reports, so one year of it counts as several while newer data can add years; a fixed last year still ahead of the data stops them only once the data reaches it. A filter from a year that follows the newest data therefore keeps one year only beside a last year that follows too. A dataset that a rolling-start reader reads through steps that keep observation years (`harness.plan.model.requirements.rolls_from_its_start`, `harness.plan.model.requirements.passes_observation_years`) is read whole: its retrieval starts at the first year on record (`Plan.first_years`), and only those readers and the steps between read it (`harness.plan.model.requirements.whole_history_split`), so each holds the years from there unless its own window or threshold sets a later start. Where the first year on record is the dataset's stated start, nothing splits. Where a step outside those paths or an answering result reads a step on them, the code gives the readers their own copies of it (`Plan.rolling_copies`) and the originals keep the stated years. A rolling reader above a collapse is admitted only beside another rolling-start reader that already makes its dataset a whole-history read, so the rolled-start check (`harness.pipeline.execution.run.Run._rolled_start_refusal`) always finds a whole-history root under it. The model and the card see the plan as written, with no copy and no first year (`harness.plan.model.plan.authored`, `harness.cards.plan_card.steps.shown_plan`, `harness.agents.planner.authored.authored_answer`), and every refusal and referral the model reads names the requirements it wrote (`harness.plan.model.text.authored_text`). A keyed two-sided step returns rows only for the keys both sides hold in a year. A `share_of` or `quotient_of` leaves out a numerator key with no denominator group, or one sharing no year with its group, and counts it in the result's `dropped_key_count`, which the answer states. A `join` counts each side's entities that match in no year, the left side's in `dropped_key_count` and the right side's in `right_dropped_key_count`, and the answer says each had no figure on the other side for the same year, naming both measures. An entity both sides hold in years that never overlap counts on each side. A per-axis `share_of`, or a `quotient_of` stating `denominator_axis`, whose two sides hold no entity in common has no key to divide. The plan does not refuse it, because two names can stand for one entity and only the sources know which; the compiler does, by the members each side's source resolves after its filters (`keys_disjoint`). A dataset requirement's own entities narrow nothing, since its retrieval holds every member its source resolves. A rank `limit` keeps entities only the data decides, so a numerator ranked with a `limit` pairs with a denominator filtered to France and Germany; when the ranked donor is neither, no key is left and the step refuses, which is the true answer. Every later step keeps the years an `ne` removed (`PeriodDrift.excluded`), so a later bound or window ending on one ends on the year beyond it. Whether a year stays inside years that move is written once, in `harness.plan.shapes.rules.stays`, which `years_run_out`, `anchor_year_stays`, `growth_endpoint_leaves`, `span_end_leaves` and `_picked_year_leaves` read. It compares two years by how each moves and, where both are known, by their offsets on the anchor and their order today: a first year a fixed one holds today, with a bound on the anchor behind it, stays at or after a bound on the anchor at an offset no later than that bound's (`PeriodDrift.start_offset`).

The anchor a run reads is the newest year the plan states or a later one. Translation reads each group's anchor before approval, through the run's own steps up to each group's first rolling steps (`harness.pipeline.execution.entry.read_anchors`), and states the group's rolling years from it where it is earlier (`harness.plan.model.plan.restated_to_anchors`). A restated plan the rules refuse goes back to the planner (`rolling_anchor_behind`). The run refuses an anchor earlier than the stated one (`rolling_anchor_behind_plan`), which only data changed after approval can give, and the user asks again. Every rule here holds of years that move only later. Each rule also assumes stated coverage: each series of a dataset holds every year of the period Search states for that dataset, and newer years reach every series together. Under those two conditions an admitted plan reads a year at every step, its two-sided steps match periods, and newer data leaves each step years to read. Stated coverage is the assumption only for a series that starts late, lags or has stopped. Three checks cover those series. `harness.plan.shapes.roles.anchor_misses` refuses an open side the anchor is not taken over, since a dataset outside the group can lag it. `harness.pipeline.execution.run.Run._rolled_start_refusal` compares a rolled start with the retrieved frame's own first year, which a named entity can push past the first year Search states. `harness.plan.terms.records.PeriodThreshold` refuses a `gt` at offset 0, which asks for the years after the anchor. The plan cannot see a series that lags the newest year, starts after the stated first year or has stopped, so there the run decides, and it answers, refuses or records what it left out. A run whose answering step is empty refuses `empty_answer` (`harness.pipeline.execution.run`), except a filter, whose empty result is an answer (`harness.pipeline.surface.capabilities.ToolCapability.empty_is_an_answer`). Each retrieved series is held to its requirement's period (`harness.pipeline.evidence.series.series_issues`). A series that starts late, lags or has stopped is recorded as `window_short` or `coverage_gaps` in the run's evidence (`harness.pipeline.execution.outcomes.EvidenceRecord.gaps`), or refused as `requirement_unmet` under `coverage.on_missing="fail"`. analysis-mcp refuses two sides that match no period (`comparison_periods_disjoint`, `share_of_grain_mismatch`), leaves out of a growth each entity missing an endpoint and names it (`endpoint_missing`), and counts the keys a `share_of`, `quotient_of` or `join` leaves out in `dropped_key_count` and `right_dropped_key_count`, which the answer states. A retrieval holding no series for an entity the plan names and the approved source resolved, such as a donor whose series stopped before the period, leaves it out and records it as `entity_no_series` in the run's evidence, and the answer names it, while another entity the plan names on the same column of the approved source remains (`harness.pipeline.evidence.entities._left_out_severity`). With none remaining, or under `coverage.on_missing="fail"`, the executor refuses the run with `requirement_unmet`, carrying that finding as an error. A name the approved source never resolved refuses it the same way with `entity_missing`. A step that narrows to left-out entities alone, a side narrowed to one or a filter keeping only them, is refused before it runs, with `requirement_unmet` naming that step and carrying the finding as an error, and no step that rests on it runs, while the run's other steps go on (`harness.pipeline.execution.run.Run._left_out_narrowing_stops`). The anchor read at translation refuses it before its first derived step. A total over a span labels every key with the span across all keys, so a key whose series starts late, lags or has stopped totals fewer years under the same label. The answer states each series that misses part of the period the model wrote, or misses years inside it, such as "Germany's series ends in 2021" (`harness.graph.answer._short_series_sentences`), naming up to three in one note and counting the rest. A period open to the newest data (`period_end_open`) ends there at the anchor of the answer's own rolling steps over its retrieval (`harness.pipeline.execution.outcomes.AnchorResult.steps` and `roots`), or else at the newest year the retrieval holds, and the evidence check holds each series of it to that newest year (`harness.pipeline.evidence.period_scope.held_period`). Under rolling steps, the answer states only the series their anchor was taken over (`AnchorResult.populations`), so a sibling answer over the same retrieval changes neither its window nor the series it names. A series with an entity the approved source gives no label is counted without a name, and so is a series whose name another in the note shares, such as each StatVar's series of one entity. Series of several requirements are named with their measure.

`propose_plan` refuses:

- A step that turns more than one year into one figure per entity, unless every ask its result answers is marked `(across years)`: `period_reduction_unstated`, from `harness.plan.model.plan.unstated_period_reductions`. Such a step is an `AggregateRequirement` whose `group_by` leaves out `period`, an empty one included, or a `RankRequirement` with a `reduction` and `per_period` unset whose window keeps more than one year. An aggregate that keeps `period` in its `group_by`, a rank stating `per_period`, and a rank whose `window_start` and `window_end` state the same year reduce no years. Every answering result computed from the step, the step included, answers at least one ask, and each ask it answers carries the mark. The orchestrator sets the mark on an ask from the user's words, the plan holds the marked asks' numbers as `asks_across_years`, and the planner reads the mark beside the ask in its message.
- A rank with no `reduction` whose window does not stay one year, with both ends fixed on it or both following the newest data at one offset: `invalid_plan`, from `harness.plan.model.requirements._rank_reduction_reason`.
- A rank with no `reduction` over an input of several roles, unless every role but its axis names one entity, not as a set's members: `invalid_plan`, from the same function. Where each does, `propose_plan` reads the pinned source and refuses the rank `invalid_plan` when a name binds several parties, the source binds others beside it on that column, or the source leaves open an axis `across` does not cover (`harness.agents.planner.submit.pins._rank_roles_expand`). The compiler refuses the same rank `rank_reduction_required` when its source changes under it.
- A first year that follows the newest data, in a filter, a rank window or a growth window, below a fixed last year, whichever step states either: a fixed `lte` or `eq` in the same filter, an earlier filter, or the other side of a two-sided verb. Each new year moves the first year toward that last year until no year is left. A rolling bound behind a later fixed first year passes it once the newest year has moved far enough, and is refused the same way: `rolling_years_run_out`, from `harness.plan.shapes.roles.years_run_out`.
- A growth window year that newer data takes out of its input. A growth reads each entity's values in exactly its window's first and last years, so a window year that follows the newest data needs an input whose last year no fixed bound caps, and a fixed window year needs an input whose first year does not follow the newest data: `rolling_years_run_out`, from `harness.plan.shapes.roles.growth_endpoint_leaves`.
- A growth window whose first or last year is one an `ne` removed, which leaves no entity both endpoints: `invalid_plan`, from `harness.plan.shapes.rules._rejects_growth_window`.
- Two sides of a two-sided verb that share no year, or only years an `ne` removed: `invalid_plan`, from `harness.plan.shapes.rules._rejects_years_apart`.
- A two-sided step pairing a side whose years follow the newest year with a side open to each series' own newest that the newest year is not resolved over: `rolling_side_unanchored`, from `harness.plan.shapes.roles.anchor_misses`.
- Rolling years that stand for different newest years where a run reads one, or for a newest year later than the datasets they read hold: `rolling_years_disagree`, from `harness.plan.model.requirements.check_rolling_years_agree`.
- A year that follows the newest data over a dataset retrieved with a closed end: `rolling_needs_open_period`, from `harness.plan.model.requirements.check_rolling_reads_open_periods`.
- An `ne` that follows the newest data, or removes a year from a dataset retrieved with `period_end_open`. An `ne` names a fixed year over datasets of fixed years alone: `rolling_exclusion`, from `harness.plan.model.requirements.check_exclusions_fixed`.
- A `gt` with `rolling` at offset 0, which keeps only years after the newest, years most series lack: `invalid_plan`, from `harness.plan.terms.records.PeriodThreshold`.
- A span that newer data moves out of the window or side that reads it: `invalid_plan`, from `harness.plan.shapes.rules.span_end_leaves`. A step that collapses years labels its rows with one span: a total with every year it summed, across all its rows, a growth with its window, and a rank with the years its window kept. A rank window keeps a span row only while it holds the span's years, and the other side of a two-sided verb matches it only while it carries the same span. So a fixed window or a fixed span meets no span whose years newer data moves, and two spans that move match only where one step wrote both (`harness.plan.shapes.rules.FrameShape.span_of`) or both follow the newest data alike. A total of years open to the data ends at the newest year each dataset reports, so it pairs only with a span the same step wrote, such as a total of that total by period. A value filter keeps the rows whose values pass, so which years a total over them spans only the data decides (`harness.plan.shapes.rules.PeriodDrift.decided_by_data`), and that total too pairs only with a span the same step wrote. No change to such a pair computes the figure it states, so the refusal offers none. A rank window reads its stated years as a bound, since the label lies inside them.
- A max or min by entity, matched on each entity's own year against a series that misses a year the max or min can fall in, today or as newer data moves either side, from which a filter removed such a year alone, or whose rows a value filter kept, which can leave out any such year: `invalid_plan`, from `harness.plan.shapes.rules._rejects_paired_picked`. A max or min over a dataset read from its first year can fall in any year back to it, so the series has to be read from its first year too, or the max or min's input bounded from the series' first year, following the newest data where the series' first year does. A series and a max or min read from the same datasets may both stay open to the newest data.
- A year filter over a max or min by entity whose thresholds keep a year that newer data can move a picked year past. A picked year moves only later, and only while the max or min's input years move. So a fixed first year keeps every entity whose max or min falls at or after it, today and later, and a first year that follows the newest data keeps them only while the input's own first year follows it at the same offset or further ahead. A last year keeps them only while the input's last year sits at or before it today and stays there, unless the input's years do not move at all. The entity whose max or min moves past the year drops out: `invalid_plan`, from `harness.plan.shapes.rules._picked_year_leaves`. Filter the years before the max or min. A filter with no year threshold keeps every entity it keeps today.
- A year a source holds back that the user's words do not license. Search states on a pin's coverage every run of years its sources hold back, whatever the pin's window (`resolved.coverage.held_back`, `common.apis.held_back.HeldBack`): a source's partly reported years, such as CRS 2025, and projected years continuing a reported series, such as IDS 2026 to 2030. A dataset requirement of fixed years is checked over its `period` against its pin's runs (`harness.plan.terms.licence.unlicensed_year`), and a growth at each fixed window end against the runs of the datasets it rests on (`harness.plan.terms.licence.endpoint_licensed`). The rules live in `harness.plan.terms.licence`, whose `include_for` also writes the `include` of the windows a plan's retrievals pin and of the orchestrator's `fetch`. A partly reported year in a `period` is licensed when it lies between the first and last of `Plan.named_years`, so "2023 to 2026" licenses 2025 and "since 2015" read to 2025 does not. A partly reported run directly before a licensed projected run the same read reaches is licensed too, since a read into the projections passes through it. At a growth's window end a partly reported year is licensed only when `Plan.named_years` holds it, since that field holds points and range ends alone. With 2024 and 2028 named, a read of 2024 to 2028 is admitted and a growth from 2024 to 2025 is not. A projected year, read or compared at, is licensed when `Plan.projection_asked` is set or a named year in the read, or in the growth's window, falls at or after the first year of its run, so "2026 to 2028" licenses IDS projections from 2026 and a growth from an actual year to a projected one is admitted under the ask. A period open to the newest data and a rolling window end are not checked, since dfo-apis leaves held-back rows out of open and rolling reads. `harness.agents.planner.submit.pins._held_back_years_read` refuses every step reading an unlicensed year in one answer, `period_partial_unnamed` where any of them is partly reported and `period_projected_unasked` otherwise. Its `detail.gaps` holds one entry per step, dataset requirements first, then growths: `requirement_id`; `held`, `partial` or `projected`; `period`, the step's `start` and `end`; `newest_complete`, the year before the earliest run the step's pins hold back, so never a partial year; and `change`, the fields ending the step's years there, `{"period": {...}}` for a dataset requirement and `{"window_start": ..., "window_end": ...}` for a growth.

Where the planner reads the user's own words, a step is also admitted when the `propose_plan` call names it in `across_years`. The planner reads them only in an entry the user's amendment at the approval card opened (`harness.plan.state.plan_slots.AMENDMENT_ENTRY_SLOT`). Elsewhere `propose_plan` ignores the field, so a step it names takes no licence and is refused `period_reduction_unstated` unless a marked ask or a licence the amended plan holds admits it. In an amendment entry, a call naming a step that keeps its years is refused `invalid_plan`. Each named step becomes a `PeriodLicence` in `Plan.period_licences` (step id, kind and `reduction`), which `propose_plan` writes and the model cannot (`harness.plan.model.plan.period_licences_held`). `Plan.amend` clears the field, and `propose_plan` carries each licence of the plan it amends onto the new one while that step keeps its id and kind and combines its years with the licensed `reduction`, whatever its years: a replan that narrows a licensed total or ranking to one year and a later one that restores its years both keep it. The licence lies unused while a licensed rank states no `reduction`, and admits the rank again once it states the licensed one. An aggregate grouping by `period`, a rank set `per_period`, a step stating another reduction, a step of another kind, or a removed step drops the licence, since each states another figure. A step renamed in an amendment entry holds none of its old id and takes a new one when the call names it. The field is hashed once it holds a licence, so a plan holding none keeps its revision.

The plan also holds the calendar years the user's words name and whether they ask about the future, the user's licence to read held-back years. The licence is one record for the conversation in session state (`harness.pipeline.stated_scope.LICENCE_STATE_KEY`) holding the named years and the projection ask. Studio keeps it on the conversation between turns (`harness.turn.conversation.state.ConversationState.licence`), puts it into each turn's state as the turn opens (`harness.studio.answers.turn_opening`) and keeps it back at the close (`harness.turn.conversation.store.writes.keep_turn_records`). No model reads it. The turn's words are read once. The `seed` node starts the read as the turn opens and goes on without waiting (`harness.graph.nodes.seed.seed_node`, `harness.pipeline.stated_scope.start_stated_scope_read`). The first read of the turn's licence or reading awaits it, and so does a pause or the turn's end, so a turn that never needs the licence never waits on Search and its close still keeps it. The read is cancelled with the turn's task. That read updates the record from Search's reading (`harness.pipeline.stated_scope.TextReading.named_years` and `projection`). A read that fails is recorded for the turn. A failure that can pass, a 5xx or a timeout, is read again by the next read of the turn, once. Any other failure, and a second one, is answered from the record without calling Search. The planner, admission and the orchestrator's `fetch` read the turn's licence through `harness.pipeline.stated_scope.turn_licence`, which writes nothing. A turn whose words name a year or ask about the future replaces it with that turn's years and ask alone, ascending, at most `MAX_NAMED_YEARS` of the newest, so "just show 2015 to 2020" withdraws an earlier projection ask and "show me the projections" sets it. A typed turn naming neither, such as "and for Uganda?", carries it, and a turn with no words of the user's, a chip's or a plan-card switch's, reads it unchanged. A typed turn whose words hold no reading licenses nothing for that turn: one whose apis serves no stated-scope route, or one whose read failed. The record stays for later turns. `propose_plan` writes the turn's licence to `Plan.named_years` and `Plan.projection_asked`, and the model cannot. Each field is hashed once set, so a plan holding neither keeps its revision. A dataset requirement of fixed years is retrieved with the `include` its licence grants over the runs its pin's block states (`harness.plan.model.plan.licensed_include`), and the orchestrator's `fetch` computes a fetch's `include` the same way, replacing any the model or Search wrote. Admission and the translator resolve that block in one place (`harness.plan.state.standing.include_block`), over the same blocks on record and the same windowed copies: for a windowed copy, the block of the pin it was copied from. A requirement with no pin is searched for with its time words, and Search may read them as opting into a held-back year. The translator resolves the source again over the `include` its block's runs and the licence grant (`harness.pipeline.translation.discovery.discover_source._licensed_outcome`), so Search's reading never opts in by itself. With no block on record the words license alone: a partly reported year where the read's last year lies between the first and last named year, and projected years under the projection ask alone.

The `period_reduction_unstated` refusal's `detail.gaps` holds one entry per refused step, in the order `unstated_period_reductions` finds them. Each entry holds:

- `requirement_id`, the step.
- `output_id`, the result computed from it.
- `asks`, the numbers of the asks that result answers.
- `years`, the `start` and `end` of the years the step holds today, with `start` the first year on record where the step reads its dataset whole.
- `follows_newest`, whether newer data adds later years.
- `until`, the last year a fixed bound lets them reach, `null` when nothing stops them.
- `dataset_requirement_id`, the dataset requirement the years come from, the first of them for a step over several.
- `keep_years`, the change that keeps the step's years: `{"group_by": [...]}`, the aggregate's group with `period` added (`entity` and `period` where the group already names two columns), or `{"per_period": true}` for a rank. It is `null` where another result computed from the step answers an ask across years and the step stays as it is.
- `one_year`, the change that has the step read one year, which edits that step alone, and `together_with`, the other refused steps whose changes the plan has to make with it.

`one_year` is `null` where another result computed from the step answers an ask across years and the step stays as it is. It is also `null` where neither year below gives a plan that validates under the refused plan's first years on record (`harness.plan.model.requirements.one_year_followed`, the same change applied to the step alone), and the plan making the change on every such step at once does not pass either. Where that plan passes, as for the two sides of a quotient of two totals over the same years, where either side read alone in one year matches no row of the other's span, each of those steps is offered its year with `together_with` naming the others, and the plan following one alone is refused (`harness.plan.model.plan._one_year_offered`). Each step is tried on its first year below, then each on its second. `together_with` is empty for a change admitted alone. A change that edits a window a decision the rank cites fixes gives no such plan, so the years a user chose stay as they chose them. Its `change` is a `harness.agents.planner.submit.pins.OneYear` value, `window` to set a rank's `window_start` and `window_end` on `year`, or `filter` to have an aggregate read its own input through a `filter` keeping `year` with op `eq`.

`year` is the last year the step holds today, `years.end`, except where it follows the newest data and the last year is open to each series' newest: there it is the newest year the step's other rolling years stand for (`harness.plan.model.requirements.rolling_groups`), moved by `offset`. A rolling year has the step read its dataset whole, from the first year on record, through copies of its own where another result needs the stated years (`harness.plan.model.requirements.whole_history_split`). So where no first year is on record for the dataset (an unpinned open dataset, a pin with no first year on record, or a whole history over `max_frame_rows`), where the rules refuse the rolling year, or where the step's other rolling years stand for several newest years, the change offers `years.end` fixed. `offset` is `null` for a fixed year, which the change states wherever a fixed bound stops the input's last year, and otherwise the `rolling` offset the change states: that of the input's last year where a bound sets it, one less than the bound's own for `lt`, or 0 where the last year is open to the data (`harness.plan.model.requirements.YearsHeld.one_year`).

## v1 completion criteria

Eleven properties: the first three gate submission, the rest keep `Plan` state
consistent.

**Submission requires a compiled plan.** `declare_ready` declares nothing for
a plan that is still a `DRAFT` or carries no workflow, answering
`workflow_missing` under `submission` with `action.call == "propose_plan"`. A
draft states what to do rather than what to run, so declaring one ready would
put nothing real in front of the user. A pending referral is checked first and
refused the same way, as `referral_pending`, with the referral itself in
`detail`. Its `action.call` names the ask (`harness.plan.texts.PLANNER_ASK`)
for an `unsupported_ask` or `requirement_unmeetable` referral the user has not
answered, and `propose_plan` for every other case.

**Rejection blocks submission.** A plan stored `REJECTED` answers
`plan_rejected`, with `action.call == "propose_plan"`. A proposal with
`amends_version` naming the rejected version amends the lineage into a fresh
`DRAFT` version.

**Submission is bound to the plan on record.** `declare_ready` reads the plan
the proposal just recorded and translated, so the summary's version and
revision are that plan's. It approves nothing and gates nothing itself.
Approving the revision it reports, and running what an approved plan compiles
to, is the harness workflow's business.

**The planner never writes `PENDING_APPROVAL`.** Admission writes `DRAFT`. The status that says a plan is
ready to approve is the translator's alone, minted by `Plan.with_translation`,
which refuses anything but a `DRAFT`; `APPROVED` is the harness workflow's to
write, once the user answers. Session state has no per-key owner, so
this is an invariant a test holds rather than the framework.

**An amendment mints a new version.** A proposal with `amends_version` naming
the recorded version amends rather than resets:
`version` increments, `previous_version` points back, `status` returns to
`DRAFT`, and `approved_revision`, `translation` and `workflow` are cleared,
since the operations were translated from decisions this version may no longer
make. A successful `propose_plan` also clears any pending referral: a new
proposal supersedes whatever the translator referred back about the version it
replaces. For an `unsupported_ask` or `requirement_unmeetable` referral,
`propose_plan` refuses until the user has answered an ask made after the
referral, since a patch replaces a requirement whole and would
otherwise drop what the referral names. Under `harness.agents.host.adapter` that ask
is made in code for a referral the user decides that carries candidates (a
`requirement_unmeetable` marked `source_mismatch`, or a `source_name_ambiguous`),
led by the referral's sentence from `harness.cards.plan_card.sentences`, so no model turn
composes it. A `requirement_unmeetable` referral
marked `source_mismatch` offers the sources discovery found in place of the
source the requirement states. A requirement the next proposal pins to the one
the user picked, answering an ask raised after the referral, drops its stated
`source`, so the compiler accepts the source they chose. A pin the planner chose
keeps the stated source, and the compiler refuses it again. The amended plan
passes through the same validators as a first draft. In an entry the user's
amendment at the approval card opened (`harness.plan.state.plan_slots.AMENDMENT_ENTRY_SLOT`), the
patch names each ask the user removed in `removed_asks` and narrows or removes
the requirements that answered it. The ask moves to `Plan.dropped_asks`. It
counts as accounted for, the plan card gives "you removed it from the plan" as
its reason, and `plan_done` reports it as removed. Admission refuses
`removed_asks` in any other entry and an ask the same patch answers or
declines. A dropped ask stays dropped through later patches. A replan's brief
marks it "(removed by the user)", and admission refuses a replan that answers
or declines it. Only a later amendment of the user's restores it, by
answering it. An ask left out with nothing naming it is unaccounted for.
The wording of `question` plays no part in which plan a call means, so a
reworded question cannot be read as a new plan.

**The turn's question is fixed.** The orchestrator's `plan` brief fixes a
turn's `question` before the planner ever runs, and a restart would silently
swap the question out from under the plan the workflow holds. A `plan` call with
`new_question` and no steps is how the model tells the harness the user's reply
asks a different question: it records nothing, the run ends as a hand-back, and
the harness hands the user's words, the answer on a run that resumed on one and
the amendment otherwise, to the client to send as the next turn
(`harness.graph.nodes.planning`). At admission, an amendment whose own `question`
states something other than the one recorded is refused as `invalid_plan`
(`harness.agents.planner.submit.held.resolve_intent`).

Rounds are capped. Every proposal opens a fresh discovery budget, so one entry
into the planner may make `MAX_PLAN_ROUNDS` proposals (counted under
`PLAN_ROUNDS_STATE_KEY`, beside the plan rather than on it, since a count on
the plan would enter the revision it counts), and a proposal past that is `budget_exhausted` with
`detail.scope == "plan_rounds"`, no `action`, and nothing touched; the last
version that compiled stays approvable. Every entry into the planner (a new
message, an answer that amends, a replan after a refused run) starts the count
over while `Plan.version` keeps climbing, so a plan can pass version
`MAX_PLAN_ROUNDS` without exceeding the budget. A proposal that fails
validation spends nothing.

**A `Decision`'s `chosen` value must be one of its `options`, and `options` has
to hold at least two of them.** Anything else fails validation, so a plan cannot
state a choice it never considered, and a decision whose only option is what was
chosen records no decision at all. `propose_plan` re-validates both lists itself,
because admission receives its arguments as raw values, so a list of raw dicts,
or a value that isn't a list, would otherwise build a `Plan` from unvalidated
data. A plan states
at least one requirement, and the plan-level rules (unique slots and ids, every
citation naming a decision, every decision cited, and a rank that collapses its
input) come back from `propose_plan` as
`invalid_plan`, carrying the validator's own message and, for a malformed list,
the pydantic errors in
`detail`.

**A requirement cites decisions the plan makes, and every decision is cited.**
Duplicate slots, duplicate requirement ids, a `decision_ids` entry naming no
decision, and a decision no requirement cites all fail validation. A decision no
requirement rests on is a decision about nothing, or a requirement the planner
left out. The requirements themselves have to agree with each other, too: every
input a derived requirement names has to be a requirement the plan states, the
requirements form a DAG, and nothing reads a comparison. Under
`answer_mode="computed"`, every dataset requirement has to be read by some
calculation; under `answer_mode="series"` (the default), a dataset
requirement nothing reads is itself the answer, one series per entity. A
`RequirementSide.entity` and a growth window each have to fit the one dataset
requirement their input chain rests on, when that chain is single-input all
the way down, and a rank whose chain still spans several years has to state a
reduction, since an entity with more than one row has no single value to
rank.

**A decision names what it settles, and the requirement citing it states the value.**
Lowering writes a decision to `propose_plan` as a `DecisionDraft`, whose
`fixes` lists field names only (period, unit, entities, measure, or a
calculation field). `settle_decisions` reads each value off the requirements
citing the decision and leaves out a field none of them states or that they
state differently, so a value lives once, on the requirement, and nothing is
refused for it. `Plan` holds every requirement citing a decision to each value
its `fixes` states, `source_spec_id` aside (`fix_disagreements`). The plan
record says whether the planner assumed a period, and the answer says a summed
reading was the user's. A `share_of`'s `denominator_scope='pooled'` cites a
decision whose `fixes` states the claim. A rank's `among` is no decision a draft
can fix: a rank stating none takes the one value its input admits
(`ranks_among_settled`), 'named' over an axis a filter narrowed, else
'population', and its step states the population it ranks. A decision fixing
one field whose values are an enum (`ENUM_FIXED_FIELDS`: `stat_vars`,
`reduction`, `direction`, `denominator_scope`, `change`) lists those values as
its options, as the plan card words each value. Code writes `fixes.source_spec_id`.
`propose_plan` sets it on the measure decision it writes for a pin of a measure
a settled source offers (`_measure_decisions`) and moves it with the pin. A
source a pending referral offers in place of a pin counts as settled, so a
re-pin to it states its measure decision too. A decision the patch states
whose `fixes` lists `measure`, cited by a requirement that also cites the
measure decision written for its pin, lists the flow twice and is refused as
`measure_fixed_by_pin`
(`_measure_fixed_by_pin`); a decision a stored plan carries unchanged stands. A
decision the plan being amended records goes once a patch leaves no requirement
citing it (`_uncited_carried_decisions`); one the patch itself states has to be
cited. A patch moving a value a carried decision fixes drops a planner's
decision with its citations, unless another requirement citing it still rests
on it, which is refused as `shared_decision_contradicted`
(`_contradicted_carried_decisions`). Until the user says something after the
plan was recorded (an answer, an amendment, a message, or a new turn:
`harness.agents.planner.call.user_spoke_since_recorded`), each of their decisions stands as
they made it (`_user_decision_refused`). A patch removing one or leaving no
requirement citing it is refused as `user_decision_dropped`, and one changing
its `chosen`, `resolved_by` or `fixes`, or citing it from a requirement that
states another value, as `user_decision_contradicted`. Both point at the
planner's ask. Once the user has spoken, their decisions go the way a
planner's do. The prices the user picks for a part, a search reading whose
prices were open, answering the orchestrator's prices question are their
decision too (`harness.pipeline.prices`): `propose_plan` writes one per part,
fixing the price basis alone (`DecisionFixes.prices`), cited by each dataset
requirement pinning one of the part's series: the part, one it offers, or one
a later search found measuring what one of those measures in the same currency. The pin is
read as the planner wrote it where alignment moved it. It refuses such a
requirement that leaves its unit out, states other prices, or pins a series in
other prices, naming the unit with its own pin's base year, or the series of
the part to pin, one the user picked or a later search found. With neither, the
planner asks the user which prices to go on in (`PRICES_OPTIONS`); a pick of
the other prices replaces the choice. When the user keeps constant prices, the
entry ends on `prices_unserved`, naming the series the plan reads, and the
orchestrator searches for it in constant prices. A unit question's answer
holds the part to the whole unit, currency and base year included, of the
series the agent fetches for it: the chosen unit, or the unit the part is
served in when Search refused the chosen one. A requirement pinning a series
of that measure in another unit is refused, naming the unit and that series.
With several parts priced, each card row names the inputs it covers.

**A period can follow the newest data.** A growth, a rank and a period threshold state their years as the plan read them, and a `rolling` field beside the years says which of them are relative to the newest year the data holds (`harness.plan.terms.records.RelativePeriod`, an offset of 0 or less from `latest`). Every rule that compares years reads the stated years. A relative period needs `period_end_open` on each dataset requirement it rests on, and `propose_plan` pins such a requirement to its dataset over a range with no end year (`_window_pins`, `harness.plan.state.plan_slots.period_window`), which apis ends at the current year at every mint. The range starts at the requirement's own first year when only ends roll. When a start rolls, the newest year the data holds can sit behind the one the plan read, so the rolling-start readers read the dataset whole, from the first year the dataset holds (`harness.plan.state.plan_slots.full_history`, read from a Search answer over no window, kept in `Plan.first_years`), and every other step keeps the range from the requirement's own first year. Search answers a question that names years over those years, so when no answer on record is over no window `propose_plan` reads the pinned identity over no window itself, with one `resolve_definition` call through the planner's tool surface (`read_full_history`), and holds the answer in session state for the turn (`harness.plan.state.plan_slots.FULL_HISTORIES_SLOT`). That window is read for its first year and never retrieved. An unpinned requirement whose start is fixed stays unpinned, and the translator searches for it from that year on. `propose_plan` refuses with `detail.issue` `rolling_needs_open_period` when a dataset is closed (`dataset_closed`), has no identity on record where it needs one (`no_source_on_record`), or has no first year because the read did not complete or stated none (`first_year_read_failed`), `rolling_years_disagree` when rolling years that one run counts from one newest year, in one step or in steps one result reads (`harness.plan.model.requirements.rolling_groups`), less their offsets, give different newest years or one after the last year of a dataset they rest on (its `period`, the years Search found it over), `rolling_years_run_out` when a first year that follows the newest data meets a fixed last year (`harness.plan.shapes.roles.years_run_out`), or newer data takes a growth window's first or last year out of its input (`harness.plan.shapes.roles.growth_endpoint_leaves`), `rolling_side_unanchored` when a two-sided step pairs a side whose years follow the newest year with a side open to each series' own newest year that the newest year is not read over (`harness.plan.shapes.roles.anchor_misses`), since the run reads the newest year over the datasets the rolling steps counting from it reach (`harness.plan.model.text.anchored_over`, `harness.pipeline.compilation.rolling.anchor_groups`), so the open side's dataset can lag it, and a rolling bound on a step reading both sides reads it over both, `rolling_exclusion` when a filter's `ne` follows the newest data or reads a dataset stating `period_end_open`, where newer data can make the removed year the one a step reads (the years before the newest are `lte` with `rolling` at offset -1), and `rolling_frame_too_large` when Search counted more rows in the whole history than data-mcp's `max_frame_rows`.

**The model counts no first year.** A read or a ranking of the latest years states how many, by `last` (`harness.agents.planner.draft.model.Step`). A read of a reading over the latest year (`harness.agents.planner.draft.model.Reading.latest_year`) reads Search's own dataset, whose year moves with the data (`period_latest`), alone or under a ranking or a total. Where a step matches it with another read, as a share of another dataset does, it counts one latest year, since the two datasets can end in different years. It keeps the year by name where the draft names one on it, on a step over it, or on a read of that same year paired with it (`harness.agents.planner.draft.paired_years.with_latest_year_settled`). The brief lists such a reading as `latest year`. A year the draft names is fixed only where the user's words, in this turn or an earlier one, name it (`harness.pipeline.stated_scope.years_named`): a period that ends at the newest year of data that moves, written as a calendar year the user never named, follows the newest year (`harness.agents.planner.draft.paired_years.with_unnamed_years_moving`), unless a step sets it beside data of fixed years. Its first year stays, as 2020 does for "since the pandemic", unless the plan it changes counted that many years back from the newest. Lowering turns a read's count into a filter after it, whose first and last year both follow the newest year (`harness.agents.planner.draft.lower_ops.latest_years`), and the card names the count and the years from that filter. Reads one step rests on count from one newest year, the earliest of their datasets' own (`harness.agents.planner.draft.lower_reads.newest_years`); a read that another answer rests on without the earlier source is read a second time, so that each answer counts from the newest year of its own sources (`harness.agents.planner.draft.paired_years.with_own_newest_years`), and the whole a share divides by is kept to its part's years. Where a step over two results pairs a counted read with one that is not, that one is a problem for the model (`harness.agents.planner.draft.paired_years.with_paired_years`), since the question may set different years against each other: the server sets no years on a read by itself. The problem names the years the read holds, and its fix states the same count, on a second read where an ask is also answered from the first. A read paired more than once takes the largest count. A change with no first year of its own over such a read starts at the first year the read keeps. A step that states no years over a read that names its last year counts from that year. A first year counted back from the newest and run to it is refused `bad_year`. So is a read whose stated last year comes before its first. A change states such a year as `5 years before latest` (`harness.agents.planner.draft.model.before_latest`), which is the year it compares the newest with. The run logs the years each draft states (`harness.agents.planner.run.stated_years`) and the years its lowering reads (`lowered_years`). A read no reading serves is lowered to the last `last` of the years Search finds, which are fixed.

**A plan is a value.** No part of a plan can be assigned to after construction,
and none accepts a field it does not declare. `plan_revision()` is therefore
stable across a JSON round trip and across approval, and changes whenever any
reviewed content does.

**A saved plan keeps its revision when a model gains a field.** A field added to
any model a plan holds carries `HASHED_WHEN_SET` (`dfo_analysis_engine.spec.hashed_fields`) in its
annotation and declares a default. `revision_content()`, which `plan_revision()`
and `harness.pipeline.translation.discovery.describe.requirement_revision()` hash, leaves such a field out
while it holds that default, so a plan saved without the field hashes as it did,
and includes it once it holds anything else.
`tests/fixtures/plan/revision_base_fields.json` lists the fields hashed
unconditionally, and `tests/plan/model/test_revision_format.py` fails for a field
that is in neither place.
