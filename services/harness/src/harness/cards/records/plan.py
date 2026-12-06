"""What one Studio turn planned and what its searches read, as records and text.

`PlanRecord` is a compiled `planner.plan.Plan` reduced to what a model needs
to answer for the plan afterwards: the question, the period and whether the
planner assumed it, each source by name and spec_id with its coverage and
where it came from, each decision with who settled it and why, the
revision, the outputs, and one line per step. `SearchReading` is one part of
a `search` result as `harness.tool_contracts._part_summary` builds it, plus
the facts a later `fetch` of its spec_id adds.

A family of StatVars appears as a count, and no rendering of either record
inlines a StatVar dcid. The identities a record keeps for later pins
(`PlanSource.identity`, a scope's identities) can name one, and no
rendering reads them.

`PlanRecord.render` and `render_readings` are deterministic and take a
character budget. Over budget they shed detail in the fixed order each
docstring states (shortening text, folding steps, sources or readings into
a count) and say what they folded, so a shed field leaves a trace. A text
still over budget after the last level is cut with
`planner.plan.CUT_MARKER`.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from datetime import datetime
from typing import Any, Literal, NamedTuple, cast

from common.apis.held_back import HeldBack
from common.reading.held_note import (
    NO_PROJECTIONS_NOTE,
    held_fact_line,
    held_period_facts,
    held_period_notes,
)
from common.reading.lists import joined
from data_mcp.search.scope import ChoiceOrigin, ScopeAxis, ScopeEntry, TextOrigin
from dfo_analysis_engine.place_type import FLOW_ROLE_COLUMNS
from pydantic import ConfigDict, Field, ValidationError, model_validator

from harness.cards.plan_card import display as plan_display
from harness.cards.units.offer import constant_unit, served_unit
from harness.pipeline.contracts import reading_facts, requested_range, series_description
from harness.pipeline.evidence.units import read_unit_currency, read_unit_dcid
from harness.pipeline.execution.classify import RECOVERABLE_SPEC_CODES
from harness.pipeline.execution.ledger import RunStatus
from harness.pipeline.translation.discovery.pins import NARROWING_WARNING_CODES
from harness.plan.model.decisions import PlanStatus, ResolvedBy
from harness.plan.model.phrasing import CONSTANT_PRICES, CURRENT_PRICES
from harness.plan.model.plan import Plan, plan_revision
from harness.plan.model.requirements import (
    DatasetRequirement,
    Decline,
    FilterRequirement,
    UnsupportedOperation,
    inputs_of,
)
from harness.plan.model.text import cut_user_text
from harness.plan.search.envelope import PROVIDER_ACCOUNT, warning_code
from harness.plan.search.families import stat_var_count
from harness.plan.search.groups import block_concept_label
from harness.plan.search.scope_choices import (
    PROVIDER_STREAMS,
    REASON_COPY,
    SERVED_OTHERWISE,
    EntitiesBinding,
    Option,
    PartScope,
    ProviderScope,
    ScopeChoice,
    ServedScope,
    ShapeBinding,
    block_dataset,
    dropped_changed_nothing,
)
from harness.plan.state.plan_slots import RefusedSpec
from harness.plan.terms.parties import PARTY_ROLES, column_party_roles, party_role
from harness.plan.terms.records import (
    AmbiguousSourceReading,
    PlaceLevel,
    ResolvedSourceMention,
    StatVarReading,
    StrictModel,
)
from harness.plan.terms.workflow import ElectedMeasure, MeasureAlternative, ResolvedGroup
from harness.wire.frames import SuggestionItem
from harness.wire.units import UnitChoice, UnitPrices

# Where a source or reading came from: the orchestrator's `search`, the
# translator's own discovery, or a dataset the user brought from Search
# (`harness.graph`'s `seed` node).
Origin = Literal["search", "translator", "seed"]

# How many characters of a decision rationale or warning detail, a reading's
# sentence, or a candidate's label the first shortening level keeps.
_RATIONALE_CUT = 80
_SENTENCE_CUT = 160
_LABEL_CUT = 60
_REFUSED_PHRASES_CUT = 80
_FLAGGED_MATCH_CUT = 160
_TIGHT_REFUSED_PHRASES_CUT = 40
_TIGHT_FLAGGED_MATCH_CUT = 80
_FOLDED_REFUSED_PHRASES_CUT = 30
_FOLDED_FLAGGED_MATCH_CUT = 60

# A revision is a SHA-256 hex digest; this many characters name it in text.
_REVISION_CHARS = 12


class YearSpan(StrictModel):
    """An inclusive range of years."""

    start: int
    end: int

    def text(self) -> str:
        return f"{self.start}-{self.end}"


class PlanPeriod(StrictModel):
    """A period the plan's dataset requirements ask for.

    `decision` is the slot of the cited decision that fixes the period, and
    `assumed` holds when that decision is a `planner_default`. With no such
    decision the period is the one the requirements state.
    """

    start: int
    end: int
    assumed: bool
    decision: str | None = None
    requirement_ids: tuple[str, ...]


class AlignedBasis(StrictModel):
    """How a compile alignment moved inputs onto counts them, for the basis line.

    `scope` is the compile's own scope (`SearchReading.scope` of its block),
    and `name` the part's name in a basis line naming several parts
    (`part_name`), read off the compile's block under the words of the
    stated input's reading (`aligned_basis`). `served` is how the plan's
    retrieval of the compile was counted, as a search reading's fetch keeps
    it (`FetchReading.served`); `None` when no retrieval of it was recorded.
    Only `basis_line` reads it: a later turn takes no block, pin or marks
    from it.
    """

    name: str
    scope: PartScope
    served: ServedScope | None = Field(default=None, exclude_if=lambda served: served is None)


class RoleNarrowing(StrictModel):
    """The level of place a filter keeps on one `role` of a source's rows,
    in a decision option's words (`plan_display.place_level_words`)."""

    role: str
    words: str


class PlanSource(StrictModel):
    """One source the compiled plan retrieves.

    `name` is the provenance label. `members` counts the StatVars a family
    reads (`compiler.sources.stat_var_count`). `None` for a source that binds
    one StatVar.

    `coverage_source` says what bounds `coverage`: `requested` when the
    identity's own range (`harness.tool_contracts.requested_range`) holds
    it, since a spec minted for a range reports coverage only within the
    years asked; `coverage` when it is the span the source holds data
    across. `None` when no coverage is stated.

    `identity` is the identity document `spec_id` hashes from
    (`planner.workflow.SelectedSource.identity`), `None` when the source
    carried none. It is kept so a later turn's pin of a source only the
    translator found has its definition on record
    (`harness.studio_state.ConversationState.recorded_identity`). No
    rendering of the record reads it. `groups` are the sets its places were
    asked for as, kept beside it for the same pin, and left out when none.
    `elected_measure` is the source's `SelectedSource.elected_measure`, so a
    later turn's reading of the source states how it is counted
    (`source_readings`); left out when the source carried none.
    `windowed_from` is the spec_id a windowed copy was copied from
    (`planner.plan.WindowedPin.windowed_from`), the one the turn's search
    read, so the basis line finds that reading; left out for a source
    retrieved as it was found. `aligned_from` are the pins the inputs
    alignment moved onto this source state (`planner.plan.AlignedInput.stated_pin`),
    so a later turn holds the block of each one the user's search read
    (`harness.studio_state.ConversationState.close_turn`) and the answer's
    loose-match notes name a loose stated series (`loose_match_notes`); left
    out when alignment moved none onto it. `aligned_basis` is how the source
    counts those inputs, which `basis_line` states, since the turn holds no
    reading of a compile; left out when alignment moved none onto it or its
    block carries no scope choices. `narrowed` is the level of place each filter
    reading the source's rows keeps on a role (`RoleNarrowing`), so the basis
    line states a stated scope entry Search dropped on that role's axis as
    read through the filter (`basis_line`); left out when no filter keeps a
    level on a role.

    A record ignores keys it does not declare, since the conversation ledger
    holds records written before a field was removed: `stat_vars`, the
    StatVars Search listed, which records stored before Search stopped
    listing members still carry.
    """

    model_config = ConfigDict(extra="ignore")

    spec_id: str
    name: str | None
    measure: str | None
    coverage_kind: str | None
    coverage: YearSpan | None
    coverage_source: Literal["requested", "coverage"] | None
    members: int | None
    origin: Origin
    identity: dict[str, Any] | None = None
    groups: tuple[ResolvedGroup, ...] = Field(default=(), exclude_if=lambda groups: not groups)
    resolved_sources: tuple[ResolvedSourceMention, ...] = Field(
        default=(), exclude_if=lambda mentions: not mentions
    )
    provenance_ref: str | None = Field(default=None, exclude_if=lambda ref: ref is None)
    provenance_account: str | None = Field(default=None, exclude_if=lambda account: account is None)
    elected_measure: ElectedMeasure | None = Field(
        default=None, exclude_if=lambda elected: elected is None
    )
    windowed_from: str | None = Field(default=None, exclude_if=lambda origin: origin is None)
    aligned_from: tuple[str, ...] = Field(default=(), exclude_if=lambda stated: not stated)
    aligned_basis: AlignedBasis | None = Field(default=None, exclude_if=lambda basis: basis is None)
    narrowed: tuple[RoleNarrowing, ...] = Field(default=(), exclude_if=lambda kept: not kept)


class RecordedIdentity(StrictModel):
    """A source's definition as a later turn resubmits it to Search.

    `identity` is the identity document its spec_id hashes from. Search
    derives the population from it. `groups` are the sets its places were
    asked for as, which a resubmit posts beside it; left out of the record
    when there are none. Like `PlanSource`, it ignores the
    `stat_vars` that ledger records stored before Search stopped listing
    members carry.
    """

    model_config = ConfigDict(extra="ignore")

    identity: dict[str, Any]
    resolved_sources: tuple[ResolvedSourceMention, ...] = Field(
        default=(), exclude_if=lambda mentions: not mentions
    )
    groups: tuple[ResolvedGroup, ...] = Field(default=(), exclude_if=lambda groups: not groups)


class PlanDecision(StrictModel):
    """One decision: its slot, the option chosen, who settled it, and the first line of why.

    A record ignores keys it does not declare, so a ledger record written by
    a release that adds a field still loads in one that does not.
    """

    model_config = ConfigDict(extra="ignore")

    slot: str
    chosen: str
    resolved_by: ResolvedBy
    rationale: str


class PlanWarning(StrictModel):
    """One evidence finding the compiled workflow carries."""

    code: str
    requirement_id: str
    detail: str


class PlanStep(StrictModel):
    """One workflow step: its id, the card's label, and the source and reading of a retrieval."""

    id: str
    label: str
    spec_id: str | None = None
    reading: StatVarReading | None = None
    failed: bool = False


class PlanAsk(StrictModel):
    """One output the user asked for and how the plan accounts for it.

    `outputs` are the workflow steps whose results answer it. `declined` is
    the code a decline of it names and `not_computed` the part that decline
    leaves out, in the user's words. An ask carries outputs, a decline, or
    both when the plan computes part of it. A `dropped` ask is one the
    user's amendment removed from the plan, and it carries neither.
    """

    ask: str
    outputs: tuple[str, ...] = ()
    declined: UnsupportedOperation | None = None
    not_computed: str | None = None
    dropped: bool = Field(default=False, exclude_if=lambda dropped: not dropped)


class PlanRecord(StrictModel):
    """A compiled plan as the agents that act on it after approval read it.

    The `Plan` itself stays in session state as the execution authority;
    this record is a projection of it. `revision` is `plan_revision(plan)`
    and `approved_revision` the revision the user approved, `None` before
    approval. `decisions` are those `plan_display.shown_decisions` lists.
    Periods, sources, warnings and steps name the requirements the model
    wrote, with the copies the split added folded into them
    (`plan_display.shown_plan`).
    `outputs` are the workflow's terminal step ids. `asks` are the outputs
    the user asked for, in the brief's order, each with the steps that
    answer it, its decline, or both. `declined` are the other parts of the
    question the plan does not compute. `run_id` is the run of the run
    ledger the plan executed as, left out when the plan admitted none, so a
    later turn reads an `EXECUTING` record's status from that run
    (`with_run_status`).

    A record ignores keys it does not declare, so a ledger record written by
    a release that adds a field still loads in one that does not.
    """

    model_config = ConfigDict(extra="ignore")

    question: str
    status: PlanStatus
    revision: str
    approved_revision: str | None
    periods: tuple[PlanPeriod, ...]
    sources: tuple[PlanSource, ...]
    decisions: tuple[PlanDecision, ...]
    asks: tuple[PlanAsk, ...] = ()
    declined: tuple[Decline, ...] = ()
    warnings: tuple[PlanWarning, ...]
    outputs: tuple[str, ...]
    steps: tuple[PlanStep, ...]
    run_id: str | None = Field(default=None, exclude_if=lambda run_id: run_id is None)

    @classmethod
    def from_plan(
        cls,
        plan: Plan,
        *,
        searched: Collection[str] = (),
        failed_steps: Collection[str] = (),
        run_id: str | None = None,
        windowed_from: Mapping[str, str] | None = None,
        aligned_from: Mapping[str, Collection[str]] | None = None,
        aligned_bases: Mapping[str, AlignedBasis] | None = None,
    ) -> PlanRecord:
        """Build the record of compiled `plan`.

        Args:
            plan: A plan carrying a translation and a workflow.
            searched: Spec ids the turn's `search` calls returned.
            failed_steps: The ids of the steps the run's stop landed on, if any.
            run_id: The run the plan executed as, if the ledger admitted one.
            windowed_from: The spec_id each windowed copy the plan pins was
                copied from, by the copy's spec_id (`planner.plan.windowed_pins`).
            aligned_from: The pins the inputs alignment moved onto each compile
                state, by the compile's spec_id (`aligned_from`).
            aligned_bases: How each of those compiles counts the inputs moved
                onto it, by the compile's spec_id (`aligned_basis`).

        A source's origin is `search` when `searched` names it, else
        `translator`.
        """
        assert plan.workflow is not None, "PlanRecord needs a compiled plan"
        shown = plan_display.shown_plan(plan)
        assert shown.workflow is not None
        steps = tuple(
            PlanStep(
                id=str(row["id"]),
                label=str(row["label"]),
                spec_id=_str_or_none(_args(row).get("spec_id")),
                reading=_reading(_args(row).get("stat_vars")),
                failed=row["id"] in failed_steps,
            )
            for row in plan_display.step_rows(plan)
        )
        return cls(
            question=plan.question,
            status=plan.status,
            revision=plan_revision(plan),
            approved_revision=plan.approved_revision,
            periods=_periods(shown),
            sources=_sources(
                shown,
                searched=searched,
                windowed_from=windowed_from or {},
                aligned_from=aligned_from or {},
                aligned_bases=aligned_bases or {},
            ),
            decisions=tuple(
                PlanDecision(
                    slot=decision.slot,
                    chosen=plan_display.with_source_names(decision.chosen, plan),
                    resolved_by=decision.resolved_by,
                    rationale=plan_display.with_source_names(_first_line(decision.rationale), plan),
                )
                for decision in plan_display.shown_decisions(plan)
            ),
            asks=_asks(plan),
            declined=tuple(decline for decline in plan.declined if decline.ask_ref is None),
            warnings=tuple(
                PlanWarning(
                    code=str(issue.code.value),
                    requirement_id=issue.requirement_id,
                    detail=_first_line(issue.detail),
                )
                for issue in shown.workflow.warnings
            ),
            outputs=tuple(shown.workflow.terminal_steps),
            steps=steps,
            run_id=run_id,
        )

    def with_run_status(self, runs: Mapping[str, RunStatus]) -> PlanRecord:
        """The record with an `EXECUTING` status replaced by its run's.

        `runs` maps run ids to their status in the run ledger. A run that an
        earlier turn left unfinished and a later one carried on finishes
        after its record was written, so the ledger states it now
        (`plan_status_of`). A record with another status, or whose run
        `runs` does not hold, is returned as it is.
        """
        run = runs.get(self.run_id) if self.run_id is not None else None
        if self.status is not PlanStatus.EXECUTING or run is None:
            return self
        return self.model_copy(update={"status": plan_status_of(run)})

    def digest_line(self) -> str:
        """The record as one line for the conversation digest.

        Segments, separated by ` | `: each period and its basis; each
        decision the planner assumed, with its rationale cut to 80
        characters; each source by spec_id and name with its coverage and
        origin; each decline with its code. Unbounded, since the digest cuts it.
        """
        segments = [
            "; ".join(f"period {p.start}-{p.end}, {_period_basis(p)}" for p in self.periods)
        ]
        assumed = [
            f"{d.slot} = {d.chosen}: {_cut(d.rationale, _RATIONALE_CUT)}"
            for d in self.decisions
            if d.resolved_by is ResolvedBy.PLANNER_DEFAULT
        ]
        if assumed:
            segments.append("assumed: " + "; ".join(assumed))
        segments.append(
            "sources: " + ", ".join(_source_text(s, measure=False) for s in self.sources)
        )
        not_computed = [f"{d.ask} [{d.code.value}]" for d in self.declined] + [
            f"{a.not_computed if a.outputs and a.not_computed else a.ask} [{a.declined.value}]"
            for a in self.asks
            if a.declined is not None
        ]
        if not_computed:
            segments.append("not computed: " + "; ".join(not_computed))
        return " | ".join(segment for segment in segments if segment)

    def source_readings(self, *, observed_at: datetime) -> tuple[SearchReading, ...]:
        """A reading for each source no `search` of the turn returned.

        A source the translator discovered is otherwise in no ledger, so a
        later turn's planner would never be shown it
        (`harness.studio_state.ConversationState.prior_ledger_state`). The
        reading carries no spec block, so a later pin of it is confirmed by
        a fresh search. The reading states the source's measure, spec_id,
        coverage kind, origin, how it is counted, the other counts it
        offers (`ElectedMeasure.other_counts`) and the other prices it offers
        (its alternatives on axis `unit`) and, when the record states
        coverage, its window.
        """
        return tuple(
            SearchReading(
                text=source.measure,
                status="definite",
                spec_id=source.spec_id,
                counted_as=source.elected_measure.label if source.elected_measure else None,
                alternatives=tuple(
                    CandidateReading(spec_id=other.spec_id, label=other.label)
                    for other in source.elected_measure.other_counts()
                )
                if source.elected_measure
                else (),
                other_prices=tuple(
                    CandidateReading(spec_id=other.spec_id, label=other.label)
                    for other in source.elected_measure.alternatives
                    if other.axis == "unit"
                )
                if source.elected_measure
                else (),
                window=(
                    WindowReading(
                        start=source.coverage.start,
                        end=source.coverage.end,
                        source=source.coverage_source or "coverage",
                    )
                    if source.coverage is not None
                    else None
                ),
                coverage_kind=source.coverage_kind,
                provenance_ref=source.provenance_ref,
                provenance_account=source.provenance_account,
                origin=source.origin,
                observed_at=observed_at,
            )
            for source in self.sources
            if source.origin != "search"
        )

    def render(self, *, budget: int) -> str:
        """The record as text of at most `budget` characters.

        Sections run header, periods, asks, declines, decisions, warnings,
        sources, outputs, steps. Asks and declines are never shed. Over
        budget the record sheds detail in `_SHED` order, one more each try, until it
        fits: steps other than outputs and the failed step folded into a
        count; outputs folded too; source measures dropped; sources folded
        into a count; rationales and warning details cut to 80 characters;
        then dropped, leaving each decision's choice and each warning's
        code. Text still over budget is cut to `budget`, which takes the
        steps, outputs and sources line before any warning, decision,
        decline or ask.
        """
        text = ""
        for level in range(len(_SHED) + 1):
            text = "\n".join(self._lines(frozenset(_SHED[:level])))
            if len(text) <= budget:
                return text
        return cut_user_text(text, budget)

    def _lines(self, shed: frozenset[str]) -> Iterator[str]:
        if self.approved_revision is None:
            approval = "not approved"
        elif self.approved_revision == self.revision:
            approval = "approved"
        else:
            approval = f"approved revision {self.approved_revision[:_REVISION_CHARS]}"
        yield (
            f"Plan {self.revision[:_REVISION_CHARS]} ({approval}), status {self.status.value}: "
            f'"{self.question}"'
        )
        for period in self.periods:
            yield f"period {period.start}-{period.end}, {_period_basis(period)}"
        if self.asks:
            yield "asks:"
        for number, ask in enumerate(self.asks):
            accounts = []
            if ask.outputs:
                accounts.append(f"answered by {', '.join(ask.outputs)}")
            if ask.declined is not None:
                part = f' "{ask.not_computed}"' if ask.outputs and ask.not_computed else ""
                accounts.append(f"not computed{part} [{ask.declined.value}]")
            if ask.dropped:
                accounts.append("removed by the user's amendment")
            yield f'- {number} "{ask.ask}": {"; ".join(accounts)}'
        if self.declined:
            yield "not computed, the system cannot do it:"
        for decline in self.declined:
            yield f"- {decline.ask} [{decline.code.value}]"
        if self.decisions:
            yield "decisions:"
        for decision in self.decisions:
            line = f"- {decision.slot} = {decision.chosen} [{decision.resolved_by.value}]"
            if "drop_details" not in shed:
                yield f"{line}: {_detail(decision.rationale, shed)}"
            else:
                yield line
        if self.warnings:
            yield "warnings:"
        for warning in self.warnings:
            line = f"- {warning.code} on {warning.requirement_id}"
            if "drop_details" not in shed:
                yield f"{line}: {_detail(warning.detail, shed)}"
            else:
                yield line
        yield "sources:"
        if "fold_sources" in shed:
            yield f"- {_count(len(self.sources), 'source')}"
        else:
            for source in self.sources:
                yield f"- {_source_text(source, measure='drop_measures' not in shed)}"
        yield f"outputs: {', '.join(self.outputs)}"
        yield "steps:"
        shown = [
            step
            for step in self.steps
            if "fold_steps" not in shed
            or step.failed
            or ("fold_outputs" not in shed and step.id in self.outputs)
        ]
        yield from (f"- {_step_text(step)}" for step in shown)
        if folded := len(self.steps) - len(shown):
            yield f"- and {_count(folded, 'more step')}" if shown else f"- {_count(folded, 'step')}"


def plan_status_of(status: RunStatus) -> PlanStatus:
    """The plan status a record states for a run at `status`: `COMPLETED`
    or `FAILED` once the run is, else `EXECUTING`."""
    return _PLAN_STATUS_OF_RUN.get(status, PlanStatus.EXECUTING)


_PLAN_STATUS_OF_RUN = {
    RunStatus.COMPLETED: PlanStatus.COMPLETED,
    RunStatus.FAILED: PlanStatus.FAILED,
}


# What `PlanRecord.render` sheds over budget, in order. Each try sheds one more.
_SHED = (
    "fold_steps",
    "fold_outputs",
    "drop_measures",
    "fold_sources",
    "cut_details",
    "drop_details",
)


def _detail(text: str, shed: frozenset[str]) -> str:
    return _cut(text, _RATIONALE_CUT) if "cut_details" in shed else text


def _count(number: int, noun: str) -> str:
    return f"{number} {noun}{'' if number == 1 else 's'}"


class WindowReading(StrictModel):
    """The window a search part states and which side settled it.

    `source` is `requested` when the window echoes the question's own range,
    `coverage` when it is the span the resolved items hold data across, and
    `elected` when it is the one year Search chose for a question naming no
    period (`harness.tool_contracts.settled_window`).
    """

    start: int
    end: int
    source: str


class WarningReading(StrictModel):
    """One search warning, by code."""

    code: str
    severity: str | None = None
    message: str | None = None


class DepartureReading(StrictModel):
    """One way a search part's answer differs from what was asked: its code and its text."""

    code: str
    text: str


class CandidateReading(StrictModel):
    """One spec a `candidates` part offers."""

    spec_id: str
    label: str


class SiblingReading(StrictModel):
    """The reading that offered a reading's spec_id as another reading of its flow.

    `spec_id` is the offering reading's own. `axis` is `what` for another
    count (`SearchReading.alternatives`) and `unit` for the same count in
    other prices (`SearchReading.other_prices`). `label` is the offer's own
    label ("net disbursements", "constant prices"), `None` when the
    stored reading carries no label.
    """

    spec_id: str
    axis: Literal["what", "unit"]
    label: str | None = None


class OpenAxisReading(StrictModel):
    """An entity axis a search left open, and how many members it holds when counted."""

    column: str
    members: int | None = None


class YearCount(StrictModel):
    """Observations, and series when stated, in one recent year."""

    year: int
    observations: int
    series: int | None = None


class FetchReading(StrictModel):
    """What a retrieval of the reading's spec_id returned: a `fetch`'s summary
    or refusal code, or, when `plan_step`, a plan step's retrieval, which the
    planner's ledger text does not show (`render_readings`). `served` is how
    the figures served were counted, kept for a reading with scope choices
    whose retrieval stated it. `args` holds, for each distinct `fetch` of the
    reading that returned data, oldest first, the arguments that shaped its
    frame (`scope`, `stat_vars`, `breakdown`), as JSON, so a chip fetches the
    switched reading, or the other count it moves to, each of those ways
    (`harness.graph.switch.apply_stored_choice`)."""

    summary: str | None = None
    refusal_code: str | None = None
    plan_step: bool = Field(default=False, exclude_if=lambda plan_step: not plan_step)
    served: ServedScope | None = Field(default=None, exclude_if=lambda served: served is None)
    args: tuple[dict[str, Any], ...] = Field(default=(), exclude_if=lambda args: not args)


# The reading statuses whose own spec_id a search settled on: a `definite`
# part, and a candidate or nearest series the orchestrator fetched (`chosen`).
SETTLED_STATUSES = frozenset({"definite", "chosen"})


class SearchReading(StrictModel):
    """One search part as the turn read it.

    `text` is the part's variable text and `sentence` the resolved sentence
    of a `definite` part. `separate` preserves the part's comparison intent
    when search keeps it independent of other parts. `departures` are the ways search says the answer
    differs from what was asked. `skills` are the ids of the skills the search
    result named. `coverage_kind` (`exact`, `breadth`, `bare`),
    `requested_window_kind` (`range`, `all`, `latest`), `roles` and
    `open_axes` are empty when the part did not state them. `recent_years`
    is read from a stored conversation only: no reading gains it and it is
    not rendered. `roles` and `open_axes` are the series' own;
    `asked_roles` are the flow parties the search part asked for, each a
    `planner.parties.PARTY_ROLES` word, empty when it named none, and
    `open_roles` those of them it asked to hold open, every member listed,
    rather than name: each a `PARTY_ROLES` word, or the role column
    (`origin`, `destination`) for a word that names a side of the flow
    alone (`planner.parties.open_party`). `share_over` is the role column
    of each side a `share_of` operation of the part runs over, whose whole
    spans every member of it. `refusal_code` is the reason code a `no_data`
    part gave, and `category` its category: `unresolved` when search
    could not read the words, `absent` when it read them and found nothing.
    `unbound_qualifiers` and `flagged_match` explain a
    `qualifier_not_bound` refusal: its rejected phrase and the broader match
    search left unused. `fetch` is what a later `fetch` of `spec_id` returned.
    `counted_as` is the measure the part's block names, `alternatives`
    each other way of counting the flow it offers and `other_prices` the
    same count in each other prices it offers, each with its spec_id
    (`harness.tool_contracts.measure_choice`); all empty when it offers
    none. `sibling_of` names the reading that offered this one's spec_id
    among its `alternatives` or `other_prices`, set on the reading a `fetch`
    of such a spec_id gains (`harness.orchestrator_tools`), whose
    `counted_as` is then the count it reads: the offered count, or the
    offering reading's own in other prices. `scope` is how search counted
    the part (`harness.scope_choices.PartScope`), its scope choices with
    their options and the entries that settled them; `None` when the part's
    block carries none. `planner_axes` are the scope axes the planner's own
    words settled on the part (`harness.scope_choices.PLANNER_AXES_BLOCK_KEY`,
    copied from its block): their entries are the planner's.
    `entity_groups` are the named sets the part's places were asked for as
    (`resolved.entity_groups`), each holding what a resubmit of the reading posts
    again (`harness.graph.switch`); stored and not rendered.
    `entity_groups_unreadable` is true when the part's block named sets whose
    posted identity this release could not read (`compiler.sources.block_wire_groups`), so
    `entity_groups` is empty without the part having none, and that resubmit
    refuses. It is stored and not rendered, as is `observed_at`. `held_back`
    is each run of partial or projected years the part's read reached
    (`resolved.coverage.held_back`), rendered as the data line a get_data
    digest gives it (`common.reading.held_note.held_fact_line`), such as
    "held: 2026-2030 projected (World Bank IDS), left out".
    """

    text: str | None
    status: str
    separate: bool = Field(default=False, exclude_if=lambda separate: not separate)
    spec_id: str | None = None
    sentence: str | None = None
    warnings: tuple[WarningReading, ...] = ()
    departures: tuple[DepartureReading, ...] = ()
    candidates: tuple[CandidateReading, ...] = ()
    ambiguous_sources: tuple[AmbiguousSourceReading, ...] = Field(
        default=(), exclude_if=lambda groups: not groups
    )
    provenance_ref: str | None = Field(default=None, exclude_if=lambda ref: ref is None)
    provenance_account: str | None = Field(default=None, exclude_if=lambda account: account is None)
    window: WindowReading | None = None
    wide: bool | None = None
    skills: tuple[str, ...] = ()
    coverage_kind: str | None = None
    requested_window_kind: str | None = None
    roles: tuple[str, ...] = ()
    open_axes: tuple[OpenAxisReading, ...] = ()
    asked_roles: tuple[str, ...] = ()
    open_roles: tuple[str, ...] = Field(default=(), exclude_if=lambda roles: not roles)
    share_over: tuple[str, ...] = Field(default=(), exclude_if=lambda sides: not sides)
    recent_years: tuple[YearCount, ...] = ()
    refusal_code: str | None = None
    category: str | None = Field(default=None, exclude_if=lambda category: category is None)
    # Search may refuse a same-variable match rather than silently widen the
    # request. These carry the rejected user language and the broader match it
    # deliberately left unused; neither is a source a later turn may fetch.
    unbound_qualifiers: tuple[str, ...] = ()
    flagged_match: str | None = None
    fetch: FetchReading | None = None
    counted_as: str | None = None
    alternatives: tuple[CandidateReading, ...] = ()
    other_prices: tuple[CandidateReading, ...] = Field(
        default=(), exclude_if=lambda prices: not prices
    )
    sibling_of: SiblingReading | None = Field(default=None, exclude_if=lambda link: link is None)
    scope: PartScope | None = Field(default=None, exclude_if=lambda scope: scope is None)
    planner_axes: tuple[ScopeAxis, ...] = Field(default=(), exclude_if=lambda axes: not axes)
    entity_groups: tuple[ResolvedGroup, ...] = Field(
        default=(), exclude_if=lambda groups: not groups
    )
    entity_groups_unreadable: bool = Field(
        default=False, exclude_if=lambda unreadable: not unreadable
    )
    held_back: tuple[HeldBack, ...] = Field(default=(), exclude_if=lambda runs: not runs)
    origin: Origin = "search"
    observed_at: datetime | None = None

    @model_validator(mode="before")
    @classmethod
    def _stored_count_link(cls, data: Any) -> Any:
        """A stored `other_count_of`, the bare spec_id of the offering reading,
        reads as a `sibling_of` on axis `what`."""
        if not isinstance(data, Mapping) or "other_count_of" not in data:
            return data
        data = dict(data)
        offering = data.pop("other_count_of")
        if offering is not None and "sibling_of" not in data:
            data["sibling_of"] = {"spec_id": offering, "axis": "what"}
        return data

    @property
    def other_count_of(self) -> str | None:
        """The spec_id of the reading that offered this one as another count of
        its flow (`sibling_of` on axis `what`): search elected that reading's
        measure for the part, not this one's `counted_as`. `None` for any other
        reading, a fetched price sibling included, whose count is the one search
        elected."""
        link = self.sibling_of
        return link.spec_id if link is not None and link.axis == "what" else None

    @classmethod
    def from_part(
        cls,
        part: Mapping[str, Any],
        *,
        skills: Sequence[str] = (),
        origin: Origin = "search",
        observed_at: datetime | None = None,
    ) -> SearchReading:
        """Read one `_part_summary` entry.

        Besides the keys `_part_summary` writes, reads the keys
        `harness.tool_contracts.reading_facts` writes and `asked_roles` and
        `open_roles` (`harness.orchestrator_tools`) when present, `scope`
        among them, `planner_axes`, `entity_groups`,
        `entity_groups_unreadable` and `held_back` too. A `no_data` part's `reason` is the
        reading's `refusal_code` and its `category` the reading's own, and
        `counted_as`, `alternatives` and
        `other_prices` are `harness.tool_contracts.measure_choice`'s.
        """
        window = part.get("window")
        return cls(
            text=_str_or_none(part.get("variable")),
            status=str(part.get("status") or "unsupported"),
            separate=part.get("separate") is True,
            spec_id=_str_or_none(part.get("spec_id")),
            sentence=_str_or_none(part.get("resolved")),
            warnings=tuple(
                WarningReading(
                    code=warning_code(warning),
                    severity=_str_or_none(warning.get("severity")),
                    message=_str_or_none(warning.get("message")),
                )
                for warning in part.get("warnings") or ()
                if isinstance(warning, Mapping)
            ),
            departures=tuple(
                DepartureReading.model_validate(departure)
                for departure in part.get("departures") or ()
            ),
            candidates=tuple(
                CandidateReading(spec_id=str(c["spec_id"]), label=str(c.get("label") or ""))
                for c in part.get("candidates") or ()
                if isinstance(c, Mapping) and c.get("spec_id")
            ),
            ambiguous_sources=tuple(
                AmbiguousSourceReading.model_validate(group)
                for group in part.get("ambiguous_sources") or ()
            ),
            provenance_ref=_str_or_none(part.get("provenance_ref")),
            provenance_account=_str_or_none(part.get("provenance_account")),
            window=WindowReading.model_validate(window) if isinstance(window, Mapping) else None,
            wide=part.get("wide"),
            skills=tuple(skills),
            coverage_kind=_str_or_none(part.get("coverage_kind")),
            requested_window_kind=_str_or_none(part.get("requested_window_kind")),
            roles=tuple(str(role) for role in part.get("entity_roles") or ()),
            open_axes=tuple(
                OpenAxisReading(column=str(axis["column"]), members=axis.get("members"))
                for axis in part.get("open_entity_axes") or ()
                if isinstance(axis, Mapping) and axis.get("column")
            ),
            asked_roles=tuple(str(role) for role in part.get("asked_roles") or ()),
            open_roles=tuple(str(role) for role in part.get("open_roles") or ()),
            share_over=tuple(str(side) for side in part.get("share_over") or ()),
            refusal_code=_str_or_none(part.get("reason")),
            category=_str_or_none(part.get("category")),
            unbound_qualifiers=tuple(
                dict.fromkeys(
                    qualifier
                    for qualifier in part.get("unbound_qualifiers") or ()
                    if isinstance(qualifier, str) and qualifier
                )
            ),
            flagged_match=(
                flagged_match
                if isinstance(flagged_match := part.get("flagged_match"), str)
                else None
            ),
            counted_as=_str_or_none(part.get("counted_as")),
            alternatives=_offers(part.get("alternatives")),
            other_prices=_offers(part.get("other_prices")),
            scope=part.get("scope"),
            planner_axes=tuple(part.get("planner_axes") or ()),
            entity_groups=tuple(part.get("entity_groups") or ()),
            entity_groups_unreadable=part.get("entity_groups_unreadable") is True,
            held_back=tuple(part.get("held_back") or ()),
            origin=origin,
            observed_at=observed_at,
        )

    def with_fetch(
        self,
        result: Mapping[str, Any],
        *,
        served: Mapping[str, Any] | None = None,
        args: Mapping[str, Any] | None = None,
    ) -> SearchReading:
        """This reading with the outcome of a `fetch` result for its spec_id,
        and `served`, the retrieval's `harness.scope_choices.served_facts`,
        when the reading has scope choices. A fetch that returned data adds
        `args`, the arguments that shaped it, to those of the reading's earlier
        fetches (`FetchReading.args`) unless they hold the same; a refused one
        keeps the earlier ones. Only a reading that offers chips keeps them,
        since only its chips read them: one with scope choices, or one
        offering other counts (`alternatives`)."""
        held = self.fetch.args if self.fetch is not None else ()
        if result.get("code"):
            fetched = FetchReading(refusal_code=str(result["code"]), args=held)
        else:
            shaped = dict(args or {})
            fetched = FetchReading(
                summary=_str_or_none(result.get("summary")),
                args=(
                    held
                    if (self.scope is None and not self.alternatives) or shaped in held
                    else (*held, shaped)
                ),
            )
        reading = self.model_copy(update={"fetch": fetched})
        return reading.with_served(served) if served is not None else reading

    def with_served(self, served: Mapping[str, Any]) -> SearchReading:
        """This reading with `served`, a retrieval's
        `harness.scope_choices.served_facts`, kept on its fetch. A reading
        no `fetch` reached gains a `plan_step` one. A reading with no scope
        choices is returned as it is, since nothing reads the record without
        them."""
        if self.scope is None:
            return self
        fetched = self.fetch or FetchReading(plan_step=True)
        record = ServedScope.of(served, scope=self.scope)
        return self.model_copy(update={"fetch": fetched.model_copy(update={"served": record})})


def _offers(offers: Sequence[Any] | None) -> tuple[CandidateReading, ...]:
    """A `measure_choice` list of `{spec_id, label}` offers, each with a spec_id."""
    return tuple(
        CandidateReading(spec_id=str(offer["spec_id"]), label=str(offer.get("label") or ""))
        for offer in offers or ()
        if isinstance(offer, Mapping) and offer.get("spec_id")
    )


def newest_per_spec_id(readings: Sequence[SearchReading]) -> list[SearchReading]:
    """`readings`, oldest first, with each spec_id held only by its last reading.

    A reading with no spec_id of its own (a `no_data` or `candidates` part)
    is kept wherever it stands.
    """
    last = {reading.spec_id: index for index, reading in enumerate(readings) if reading.spec_id}
    return [
        reading
        for index, reading in enumerate(readings)
        if reading.spec_id is None or last[reading.spec_id] == index
    ]


def refusals_in_force(
    refused: Iterable[RefusedSpec], settled: Iterable[tuple[str, datetime | None]]
) -> frozenset[str]:
    """Every refused spec_id the planner may not pin, given when Search settled on each spec_id.

    `settled` holds a spec_id Search settled on and when the search was made,
    `None` when no time is known (`settled_by_readings`,
    `submission.service.refused_in_force`). It is read only when a refusal
    could be lifted. A refusal whose code
    `executor.classify.RECOVERABLE_SPEC_CODES` names is lifted by a search
    settling on its spec_id made after it: Search answered the refreshed or
    re-registered definition. Any other refusal holds until the next first
    draft, as does one stored with no code or time.
    """
    refused = tuple(refused)
    recoverable = {
        spec.spec_id: spec.refused_at
        for spec in refused
        if spec.code in RECOVERABLE_SPEC_CODES and spec.refused_at is not None
    }
    if not recoverable:
        return frozenset(spec.spec_id for spec in refused)
    recovered = {
        spec_id
        for spec_id, at in settled
        if at is not None
        and (refused_at := recoverable.get(spec_id)) is not None
        and at > refused_at
    }
    return frozenset(spec.spec_id for spec in refused if spec.spec_id not in recovered)


def settled_by_readings(
    readings: Iterable[Mapping[str, Any] | SearchReading],
) -> Iterator[tuple[str, datetime | None]]:
    """Each spec_id a search reading settles on (`SETTLED_STATUSES`), with when it was observed.
    A reading already validated is read as it is."""
    for raw in readings:
        reading = raw if isinstance(raw, SearchReading) else SearchReading.model_validate(raw)
        if reading.spec_id is not None and reading.status in SETTLED_STATUSES:
            yield reading.spec_id, reading.observed_at


type PricesForm = Literal["unit", "options", "closed"]


def _lists_both_bases(resolved: Mapping[str, Any]) -> bool:
    """True when `resolved.price_bases` lists a current and a constant route.

    An absent list (search does not know the served bases) and an empty one
    (not money) both read as False, so prices are offered only on a listed route.
    """
    routes = resolved.get("price_bases")
    if not isinstance(routes, Sequence) or isinstance(routes, str):
        return False
    bases = {route.get("prices") for route in routes if isinstance(route, Mapping)}
    return {"current", "constant"} <= bases


def _converts_both_bases(resolved: Mapping[str, Any]) -> bool:
    """True when some currency of `resolved.unit_conversion` serves current years and
    constant years with a base-year range."""
    conversion = resolved.get("unit_conversion")
    currencies = conversion.get("currencies") if isinstance(conversion, Mapping) else None
    return any(
        isinstance(currency, Mapping)
        and currency.get("current_years") is not None
        and currency.get("constant_years") is not None
        and currency.get("base_year_min") is not None
        and currency.get("base_year_max") is not None
        for currency in currencies or ()
    )


# Why a part's prices take no default (`price_default`): its window covers one
# period or none (`single_period`), the request bound the prices
# (`prices_bound`), the part is not money in current prices
# (`not_current_money`), Search states no `price_bases` (`bases_not_listed`)
# or serves no constant route the harness can read (`constant_not_served`),
# the parts share no constant unit in the currency they are served in
# (`no_shared_unit`), or the constant reading offered names no base year in
# its unit id (`sibling_unit_unread`).
type PriceDefaultOff = Literal[
    "single_period",
    "prices_bound",
    "not_current_money",
    "bases_not_listed",
    "constant_not_served",
    "no_shared_unit",
    "sibling_unit_unread",
]


def single_period(window: Mapping[str, Any] | None) -> bool:
    """Whether `window`, a settled window (`harness.tool_contracts.settled_window`),
    covers one period or none: figures over it take no price default."""
    return not isinstance(window, Mapping) or window.get("start") == window.get("end")


def _prices_closed(
    block: Mapping[str, Any], window: Mapping[str, Any] | None
) -> PriceDefaultOff | None:
    """Why the part's prices are closed by its window, its request or its unit,
    `None` when the window spans several years of money the request left in
    current prices."""
    if single_period(window):
        return "single_period"
    unit = ((block.get("resolved") or {}).get("facets") or {}).get("unit") or {}
    if (unit.get("request_basis") or {}).get("prices") == "bound":
        return "prices_bound"
    identity = (block.get("definition") or {}).get("identity") or {}
    request = ((identity.get("facets") or {}).get("unit") or {}).get("request")
    if isinstance(request, Mapping) and request.get("prices") is not None:
        return None if request["prices"] == "current" else "not_current_money"
    ref = unit.get("ref")
    reading = read_unit_dcid(ref if isinstance(ref, str) else None)
    if reading.currency in (None, "PPP") or reading.prices == "constant":
        return "not_current_money"
    return None


def _prices_open(block: Mapping[str, Any], window: Mapping[str, Any] | None) -> bool:
    """True when the part's window spans several years of money the request left in
    current prices."""
    return _prices_closed(block, window) is None


def prices_form(
    block: Mapping[str, Any],
    *,
    window: Mapping[str, Any] | None,
    other_prices: Sequence[Mapping[str, Any]],
) -> PricesForm:
    """How a `definite` part's prices question is asked: "unit", "options" or "closed".

    Prices are open when the part's `window` (`harness.tool_contracts.settled_window`)
    spans more than one year, its spec block's unit is money in current
    prices, and the request did not bind the prices. The unit's prices are
    the request's (`definition.identity.facets.unit.request.prices`) when
    search bound the unit through the request form, and otherwise the
    native unit's own: a currency unit id with no constant base year
    (`compiler.evidence.read_unit_dcid` on `resolved.facets.unit.ref`). The
    request bound the prices when `resolved.facets.unit.request_basis.prices`
    is `bound`.

    An open part is still closed unless the harness holds a concrete way to
    serve both bases. `resolved.price_bases` must list a current and a constant
    route; an absent list is closed. Then:

    - "unit": `resolved.unit_conversion` has a currency serving both bases.
    - "options": otherwise, an `other_prices` offer (`harness.tool_contracts.measure_choice`)
      carries the spec_id of the constant reading.
    - "closed": otherwise.
    """
    if not _prices_open(block, window):
        return "closed"
    resolved = block.get("resolved") or {}
    if not _lists_both_bases(resolved):
        return "closed"
    if _converts_both_bases(resolved):
        return "unit"
    if any(offer.get("spec_id") for offer in other_prices):
        return "options"
    return "closed"


class PriceDefault(NamedTuple):
    """The unit figures read over several years default to (`price_default`):
    `unit`, constant prices at a base year, and `route`, how its series is
    read: `unit_request`, the part re-read in `unit` through Search's request
    form (`harness.unit_series.resolve_series`), or `sibling`, the
    constant reading Search offered beside the part, `spec_id`."""

    unit: UnitChoice
    route: Literal["unit_request", "sibling"]
    spec_id: str | None = None


class NoPriceDefault(NamedTuple):
    """Figures that keep the prices they are served in, and why (`PriceDefaultOff`)."""

    reason: PriceDefaultOff


def price_default(
    blocks: Sequence[Mapping[str, Any]],
    *,
    window: Mapping[str, Any] | None,
    other_prices: Sequence[Mapping[str, Any]],
) -> PriceDefault | NoPriceDefault:
    """The unit the parts `blocks`, which must share one unit, are read in when
    the user left their prices open, DFO's house basis for figures read over
    several years: constant prices at the latest base year.

    It fires when `window` spans more than one period and every part's prices
    are open in the "unit" or "options" form (`prices_form`): money in
    current prices whose request did not bind the prices, with Search listing
    both bases. A part whose unit the user settled is the caller's to leave
    out, since a choice the user made replaces the default.

    - "unit" form: constant prices in the currency the parts are served in
      (`harness.unit_offer.served_unit`), at the first part's
      `unit_conversion.default_base_year` clamped into the base years every
      part serves (`harness.unit_offer.constant_unit`), read by `unit_request`.
    - "options" form, for one part: the first reading of `other_prices` whose
      unit id (`compiler.evidence.read_unit_dcid` on its identity's unit
      facet) names constant prices, at that base year, read as that `sibling`.

    The parts move together or not at all: one part closed, a part on the
    options route beside others, parts served in different currencies, or no
    constant unit every part serves leaves every part in its own prices.
    """
    for block in blocks:
        if (closed := _prices_closed(block, window)) is not None:
            return NoPriceDefault(closed)
        routes = (block.get("resolved") or {}).get("price_bases")
        if not isinstance(routes, Sequence) or isinstance(routes, str):
            return NoPriceDefault("bases_not_listed")
    offered = other_prices if len(blocks) == 1 else ()
    forms = [prices_form(block, window=window, other_prices=offered) for block in blocks]
    if not forms or "closed" in forms:
        return NoPriceDefault("constant_not_served")
    if forms == ["options"]:
        return _sibling_default(blocks[0], other_prices)
    served = [served_unit(block) for block in blocks]
    currencies = {unit.currency for unit in served if unit is not None}
    shared = None not in served and len(currencies) == 1
    unit = constant_unit(blocks, currency=currencies.pop()) if shared else None
    if unit is None:
        return NoPriceDefault("no_shared_unit")
    return PriceDefault(unit, "unit_request")


def _sibling_default(
    block: Mapping[str, Any], other_prices: Sequence[Mapping[str, Any]]
) -> PriceDefault | NoPriceDefault:
    """The first of `other_prices` whose definition among `block`'s
    `resolved.alternative_measures` states constant prices at a base year in
    its unit id."""
    definitions = {
        definition.get("spec_id"): definition
        for alternative in (block.get("resolved") or {}).get("alternative_measures") or ()
        if isinstance(alternative, Mapping)
        and isinstance(definition := alternative.get("definition"), Mapping)
    }
    for offer in other_prices:
        definition = definitions.get(offer.get("spec_id"))
        if definition is None:
            continue
        identity = definition.get("identity") or {}
        ref = ((identity.get("facets") or {}).get("unit") or {}).get("ref")
        reading = read_unit_dcid(ref if isinstance(ref, str) else None)
        if reading.currency is None or reading.prices != "constant" or reading.base_year is None:
            continue
        unit = UnitChoice(
            currency=reading.currency, prices=UnitPrices.CONSTANT, base_year=reading.base_year
        )
        return PriceDefault(unit, "sibling", str(offer["spec_id"]))
    return NoPriceDefault("sibling_unit_unread")


def open_prices(
    block: Mapping[str, Any],
    *,
    window: Mapping[str, Any] | None,
    other_prices: Sequence[Mapping[str, Any]],
) -> list[dict[str, str]]:
    """The options of the prices choice a `definite` part leaves open, empty when its prices are closed (`prices_form`).

    The first option is the prices search read, with no spec_id. Each of
    the part's `other_prices` follows with its spec_id, or constant prices
    with none when search offers no other prices.
    """
    if prices_form(block, window=window, other_prices=other_prices) == "closed":
        return []
    others = [dict(offer) for offer in other_prices] or [{"label": CONSTANT_PRICES}]
    return [{"label": CURRENT_PRICES}, *others]


def measure_choice_text(
    counted_as: str,
    alternatives: Sequence[CandidateReading | MeasureAlternative],
    *,
    other_prices: Sequence[CandidateReading] = (),
    cap: int | None = None,
) -> str:
    """How a source is counted, each other count and each other prices, with its spec_id.

    For example "counted as gross disbursements; other counts: net
    disbursements [spec_…]; other prices: constant prices [spec_…]", at
    most `cap` characters when set. An offer past the cap is left out
    whole, since a cut spec_id pins nothing, and so is every offer after it.
    Empty when none is offered or none fits.
    """
    text = f"counted as {counted_as}"
    offered = False
    for lead, offers in (("other counts", alternatives), ("other prices", other_prices)):
        listed: list[str] = []
        for offer in offers:
            entry = f"{offer.label} [{offer.spec_id}]"
            section = f"; {lead}: " + ", ".join([*listed, entry])
            if cap is not None and len(text) + len(section) > cap:
                break
            listed.append(entry)
        if listed:
            text += f"; {lead}: " + ", ".join(listed)
            offered = True
        if len(listed) < len(offers):
            break
    return text if offered else ""


# What marks a search part as a loose match: search's weak-score warning on a
# reading search left as candidates, or its departure saying the answer shows
# the closest measure it holds. Search attaches the weak-score warning to
# `definite` readings too, and every recorded one bound the measure asked for
# ("official development assistance" to gross ODA disbursements), so on a
# `definite` reading the warning alone marks nothing.
RETRIEVAL_SCORE_WEAK = "retrieval_score_weak"
CLOSEST_MATCH = "closest_match"
# What a loose match whose scope is the one place `Earth` lacks.
_WORLDWIDE = "a worldwide total with no breakdown by country"


def loose_match_notes(
    readings: Sequence[Mapping[str, Any]],
    *,
    specs: Mapping[str, Mapping[str, Any]],
    plans: Sequence[Mapping[str, Any]],
) -> list[str]:
    """One sentence for each spec_id the turn used as a loose match, on what its series covers and lacks.

    A reading is a loose match when it carries a `closest_match` departure,
    or `retrieval_score_weak` and is no `definite` reading. The turn used it
    as `_used_readings` reads it, a stated pin alignment moved onto a compile
    (`PlanSource.aligned_from`) included: the looseness is the Search's that
    answered the user's words with that pin, and the compile moved only the
    input's basis or provider. The sentence
    names what was asked and the series' heading and byline
    (`harness.tool_contracts.series_description` of its block in `specs`,
    the reading's resolved sentence when the block is missing), then what
    the series lacks, read from its block:

    - "a worldwide total with no breakdown by country" when the block's
      scope (`resolved.scope.members`) is the one place `Earth`;
    - "no donor or recipient detail" when the search part asked for a flow
      party (`SearchReading.asked_roles`), the series measures money, and
      neither flow side is one of its entity roles or open axes. The clause
      names the two parties of each kind of flow asked about, so a creditor
      asked gives "no creditor or debtor detail". A block
      measures money when its unit (`resolved.facets.unit`) names a
      currency (`compiler.evidence.read_unit_currency`) or its provenance
      (`resolved.facets.provenance`) states account `provider`
      (`compiler.sources.PROVIDER_ACCOUNT`).

    A reading with no block gets neither clause.

    Args:
        readings: The turn's search readings, as `SearchReading` JSON.
        specs: The spec blocks the turn's searches returned, by spec_id.
        plans: The turn's plan records, as `PlanRecord` JSON.
    """
    notes: dict[str, str] = {}
    for reading in _used_readings(readings, plans=plans, stated=True):
        assert reading.spec_id is not None
        if reading.spec_id not in notes and _loose(reading):
            notes[reading.spec_id] = _loose_match_note(reading, specs.get(reading.spec_id))
    return list(notes.values())


def _used_readings(
    readings: Sequence[Mapping[str, Any]],
    *,
    plans: Sequence[Mapping[str, Any]],
    stated: bool = False,
) -> list[SearchReading]:
    """The turn's readings of parts it used, in order.

    The turn used a part when a fetch of its spec_id returned data, or a
    plan record names it as a source, directly or as the spec_id a windowed
    copy was copied from (`PlanSource.windowed_from`), and, when `stated`,
    as a pin alignment moved onto a compile (`PlanSource.aligned_from`).

    Args:
        readings: The turn's search readings, as `SearchReading` JSON.
        plans: The turn's plan records, as `PlanRecord` JSON.
        stated: Whether the stated pins of aligned inputs count as used.
    """
    planned = {
        spec_id
        for plan in plans
        for source in plan.get("sources") or ()
        if isinstance(source, Mapping)
        for spec_id in (
            source.get("spec_id"),
            source.get("windowed_from"),
            *(source.get("aligned_from") or () if stated else ()),
        )
        if spec_id is not None
    }
    return [
        reading
        for reading in (SearchReading.model_validate(r) for r in readings)
        if reading.spec_id is not None
        and (
            (reading.fetch is not None and reading.fetch.refusal_code is None)
            or reading.spec_id in planned
        )
    ]


def _loose(reading: SearchReading) -> bool:
    weak = reading.status != "definite" and any(
        w.code == RETRIEVAL_SCORE_WEAK for w in reading.warnings
    )
    return weak or any(d.code == CLOSEST_MATCH for d in reading.departures)


def _loose_match_note(reading: SearchReading, block: Mapping[str, Any] | None) -> str:
    asked = f' to "{reading.text}"' if reading.text else ""
    described = series_description(block) if block else None
    if described is not None:
        heading, byline = described
        series = f"{heading} ({', '.join(byline)})" if byline else heading
    else:
        series = (reading.sentence or "").strip().removesuffix(".")
    lead = f"The closest series{asked} is a loose match"
    lacks = _lacks(reading, block) if block else ""
    return f"{lead}: {series}{lacks}." if series else f"{lead}{lacks}."


# Each `PARTY_ROLES` word's flow kind, as its giving and receiving words:
# `PartyRole` lists one giving and one receiving word per kind, in that order.
_FLOW_PARTIES: dict[str, tuple[str, str]] = {
    role: pair for pair in zip(PARTY_ROLES[::2], PARTY_ROLES[1::2], strict=True) for role in pair
}


def _lacks(reading: SearchReading, block: Mapping[str, Any]) -> str:
    """The clause `loose_match_notes` closes a note with, on what the series lacks."""
    worldwide = _worldwide(block)
    sides = set(reading.roles) | {axis.column for axis in reading.open_axes}
    parties = list(
        dict.fromkeys(word for role in reading.asked_roles for word in _FLOW_PARTIES.get(role, ()))
    )
    no_parties = bool(parties) and _measures_money(block) and not sides & FLOW_ROLE_COLUMNS.keys()
    detail = f"no {joined(parties, conjunction='or')} detail"
    if worldwide and no_parties:
        return f", {_WORLDWIDE} and {detail}"
    if worldwide:
        return f", {_WORLDWIDE}"
    return f", with {detail}" if no_parties else ""


def _worldwide(block: Mapping[str, Any]) -> bool:
    """Whether a spec block's scope is the one place `Earth`."""
    members = ((block.get("resolved") or {}).get("scope") or {}).get("members") or ()
    return (
        len(members) == 1 and isinstance(members[0], Mapping) and members[0].get("ref") == "Earth"
    )


def _measures_money(block: Mapping[str, Any]) -> bool:
    """Whether a spec block's unit names a currency or its dataset is a table of a provider's flows."""
    facets = (block.get("resolved") or {}).get("facets") or {}
    unit = facets.get("unit") or {}
    ref, label = unit.get("ref"), unit.get("label")
    currency = read_unit_currency(
        ref if isinstance(ref, str) else None, label if isinstance(label, str) else None
    )
    return (
        currency is not None or (facets.get("provenance") or {}).get("account") == PROVIDER_ACCOUNT
    )


def aligned_basis(
    block: Mapping[str, Any], *, words: str | None, served: Mapping[str, Any] | None
) -> AlignedBasis | None:
    """How the compile `block` counts the inputs alignment moved onto it, as
    a reading of it under `words`, the stated input's, would read: its scope
    and its name (`part_name`), with `served`, the plan's retrieval of it as
    `harness.scope_choices.served_facts` reads it, when one was recorded.
    `None` when the block carries no scope choices."""
    reading = SearchReading.from_part(
        {"variable": words, "status": "definite", **reading_facts(block)}
    )
    if reading.scope is None:
        return None
    return AlignedBasis(
        name=part_name(reading, block),
        scope=reading.scope,
        served=ServedScope.of(served, scope=reading.scope) if served is not None else None,
    )


def _aligned_bases(
    plans: Sequence[Mapping[str, Any]], *, read: Collection[str | None]
) -> list[AlignedBasis]:
    """The basis of each compile `plans` moved inputs onto and no spec_id in
    `read` names, the newest plan's for each, in the order the plans first
    name them. A windowed copy of a compile is that compile."""
    bases: dict[str, AlignedBasis] = {}
    for plan in plans:
        for source in plan.get("sources") or ():
            if not isinstance(source, Mapping) or not source.get("aligned_basis"):
                continue
            compiled = str(source.get("windowed_from") or source["spec_id"])
            if compiled not in read and source["spec_id"] not in read:
                bases[compiled] = AlignedBasis.model_validate(source["aligned_basis"])
    return list(bases.values())


# How the basis line opens and joins one part's clauses.
_BASIS_LEAD = "Counted as: "
_CLAUSE_JOIN = " · "


def basis_line(
    readings: Sequence[Mapping[str, Any]],
    *,
    specs: Mapping[str, Mapping[str, Any]],
    plans: Sequence[Mapping[str, Any]],
) -> str | None:
    """One line on how the turn's figures were counted, from its stored readings.

    `None` when the turn used no part with scope choices or an elected
    count. A part is used as `_used_readings` reads it; its newest reading
    speaks for it. A compile
    alignment moved inputs onto speaks through its plan source's
    `PlanSource.aligned_basis`, the newest plan's, unless a reading of its
    own does. The stated pin's reading does not speak for it, since its
    choices on the moved axes name the basis the compile left. A part whose
    count search elected (`SearchReading.counted_as`) and that holds no
    scope choice on `measure_basis` states that count first. Each
    scope choice of a used part gives one clause (`_choice_clause`), and
    each entry search left out of the part another. Parts whose
    clauses are the same share them. Otherwise the clauses every part
    holds come first, in the first part's order, and each part's other
    clauses follow its name (`part_name`). Parts left with the same other
    clauses share one name list; a part left with none goes unnamed. An
    entry the user stated that Search dropped, on the axis of a role a
    filter of the newest plan narrows the part's rows on, reads as the
    filter's words (`PlanSource.narrowed`), since the plan met the request
    another way: "bilateral: read as only donor countries".


        Counted as: health incl. population and reproductive health
        (CRS 120 + 130) · Africa incl. regional buckets · gross disbursements.

        Counted as: gross disbursements, current USD · bilateral plus
        imputed multilateral, 2023; health: health incl. population and
        reproductive health (CRS 120 + 130).

        Counted as: "health aid": ... · ...; "education aid": ... · ....

    Args:
        readings: The turn's search readings, as `SearchReading` JSON.
        specs: The spec blocks the turn's searches returned, by spec_id.
        plans: The turn's plan records, as `PlanRecord` JSON.
    """
    used = newest_per_spec_id(
        [
            reading
            for reading in _used_readings(readings, plans=plans)
            if reading.scope is not None or reading.counted_as
        ]
    )
    narrowed = _newest_narrowings(plans)
    own_choices = {
        choice["id"]
        for reading in readings
        for choice in (reading.get("scope") or {}).get("choices") or ()
    }
    parts: dict[tuple[str, ...], list[str]] = {}
    for reading in used:
        served = reading.fetch.served if reading.fetch is not None else None
        clauses = (
            _scope_clauses(
                reading.scope,
                served,
                narrowed=narrowed.get(reading.spec_id or "", ()),
                own_choices=own_choices,
            )
            if reading.scope is not None
            else ()
        )
        if reading.counted_as and not (
            reading.scope is not None
            and any(choice.axis == "measure_basis" for choice in reading.scope.choices)
        ):
            clauses = (reading.counted_as, *clauses)
        if clauses:
            parts.setdefault(clauses, []).append(
                part_name(reading, specs.get(reading.spec_id or ""))
            )
    scoped = {reading.spec_id for reading in used if reading.scope is not None}
    for basis in _aligned_bases(plans, read=scoped):
        clauses = _scope_clauses(basis.scope, basis.served, own_choices=own_choices)
        if clauses:
            parts.setdefault(clauses, []).append(basis.name)
    if not parts:
        return None
    first, *others = parts
    shared = tuple(clause for clause in first if all(clause in other for other in others))
    # Parts grouped again by the clauses they hold beyond the shared ones.
    remainders: dict[tuple[str, ...], list[str]] = {}
    for clauses, names in parts.items():
        remainder = tuple(clause for clause in clauses if clause not in shared)
        if remainder:
            remainders.setdefault(remainder, []).extend(names)
    pieces = [_CLAUSE_JOIN.join(shared)] if shared else []
    pieces += [
        f"{' and '.join(names)}: {_CLAUSE_JOIN.join(remainder)}"
        for remainder, names in remainders.items()
    ]
    return f"{_BASIS_LEAD}{'; '.join(pieces)}."


# The keys of a `turn_components` entry stating the card's partial and
# projected runs (`harness.turn.conversation.state.card_runs`): every run its manifests
# state, from its own first year, as `HeldPeriod` JSON with `source` and
# `reached`. Also whether any manifest states a projected run (`None` for a
# card read from no manifest, whose runs are unknown) and the spec_ids its
# data reads (`harness.wire.frames.Provenance.inputs`).
TURN_CARD_RUNS = "runs"
TURN_CARD_PROJECTED = "projected"
TURN_CARD_SPECS = "specs"


def held_back_line(cards: Sequence[Mapping[str, Any]], *, projection_asked: bool) -> str | None:
    """The sentences saying the turn's cards drew, or stopped short of,
    partial or projected years: each run a card reaches (`_said_runs`) said
    once across the cards, in the words `common.reading.held_note` gives it, the
    runs a card drew first (`common.reading.held_note.held_period_notes`). A run is
    worded from its own first year, so a card drawing part of a projected
    run names the latest reported year before it, and a drawn run ends where
    the card's window ends. Where the turn's own words asked about
    projections (`projection_asked`) and no card's manifests state a
    projected run, or may (`TURN_CARD_PROJECTED`, true or `None`),
    `NO_PROJECTIONS_NOTE` follows. `None` when there is nothing to say, and
    always for a turn that drew no card.

    Args:
        cards: The cards the turn drew that the user still sees
            (`harness.studio_state.ConversationState.turn_cards_shown`).
        projection_asked: Whether the turn's own words asked about
            projections.
    """
    if not cards:
        return None
    notes = held_period_notes(_said_runs(cards, projection_asked=projection_asked))
    if projection_asked and not any(TURN_CARD_PROJECTED in card for card in cards):
        notes.append(NO_PROJECTIONS_NOTE)
    return " ".join(notes) or None


def projection_chip(
    cards: Sequence[Mapping[str, Any]],
    *,
    block_of: Callable[[str], Mapping[str, Any] | None],
    projection_asked: bool = False,
) -> SuggestionItem | None:
    """The chip that asks for the projected years a card of the turn left
    out (`_said_runs`), where no card drew and reaches a projected run of the
    same source (`source`): "Show projections for 2026 to 2030", sending
    "Show projected {part} for 2026 to 2030" with what the card's data
    counts as its spec block names it (`_block_name`, the first of the
    spec_ids of the first card leaving the run out, `TURN_CARD_SPECS`, whose
    block `block_of` finds and names), or sending the label where none does.
    The first such run gives it, its years merged across the cards as the
    closing line merges them (`common.reading.held_note.held_period_facts`); `None`
    when there is none.

    Args:
        cards: The cards the turn drew that the user still sees.
        block_of: The spec block of a spec_id, `None` where none is held.
        projection_asked: Whether the turn's own words asked about
            projections.
    """
    said = [
        (card, run)
        for card in cards
        for run in _said_runs([card], projection_asked=projection_asked)
        if run.get("status") == "projected"
    ]
    drawn = {run.get("source") for _, run in said if run.get("served")}
    left_out = [(card, run) for card, run in said if run.get("source") not in drawn]
    fact = next(iter(held_period_facts(run for _, run in left_out)), None)
    if fact is None:
        return None
    card = next(card for card, run in left_out if str(run.get("source") or "") == fact.source)
    years = fact.start if fact.start == fact.end else f"{fact.start} to {fact.end}"
    label = f"Show projections for {years}"
    name = next(
        (
            named
            for spec_id in card.get(TURN_CARD_SPECS) or ()
            if (named := _block_name(block_of(str(spec_id))))
        ),
        None,
    )
    return SuggestionItem(
        label=label, prompt=f"Show projected {name} for {years}" if name else label
    )


def _said_runs(
    cards: Sequence[Mapping[str, Any]], *, projection_asked: bool
) -> list[Mapping[str, Any]]:
    """The runs of `cards` the reply speaks of, a served run ending where its
    card's drawn years end (`studio_state.card_runs`): each run a card's
    window reaches (`reached`), and, on a turn whose own words asked about
    projections, each projected run a card left out wherever its window
    ends."""
    return [
        run
        for card in cards
        for run in _card_runs(card)
        if run.get("reached")
        or (projection_asked and run.get("status") == "projected" and not run.get("served"))
    ]


def _card_runs(card: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """The runs a turn card states (`TURN_CARD_RUNS`)."""
    runs = card.get(TURN_CARD_RUNS)
    return [run for run in runs if isinstance(run, Mapping)] if isinstance(runs, list) else []


def _block_name(block: Mapping[str, Any] | None) -> str | None:
    """What `block` counts, as Search labels it (`_served_name`), else its
    measure label, else the name of the dataset it counts from; `None` when
    it states none of them."""
    measure = ((block or {}).get("resolved") or {}).get("measure_label")
    return (
        _served_name(block)
        or (measure if isinstance(measure, str) and measure else None)
        or block_dataset(block).name
    )


# The axis a count chip names: a part's other ways of counting its flow
# (`SearchReading.alternatives`), which Search offers as datasets of their own
# rather than as a scope choice of the part. No scope axis
# (`data_mcp.search.scope.ScopeAxis`) takes this name, so a count choice's id
# (`count_choice_id`) cannot equal a scope choice's. A plan card's count row
# names the same axis (`harness.cards.plan_card.display.count_choice_id`).
COUNT_AXIS = plan_display.COUNT_AXIS
# The order chips take by axis, and how many an answer offers.
_CHIP_AXES: tuple[str, ...] = (COUNT_AXIS, "sector", "region", "provider", "measure_basis")
MAX_SCOPE_CHIPS = 4


class ScopeChip(NamedTuple):
    """One other option of a choice the answer's figures were counted on, and
    the spec_id of the reading that holds the choice. `label` is the
    option's label, such as "health, CRS 120 alone" on the sector axis or
    "net disbursements" for another count, after the part's name
    (`part_name`) and a colon when the answer's chips span several parts.

    A scope choice's chip has the choice's id (`"<base spec_id>:<axis>"`)
    and the option's id. A count chip has `count_choice_id` of the reading's
    spec_id and, as its option, the spec_id of the other count."""

    label: str
    choice_id: str
    option_id: str
    spec_id: str


def count_choice_id(spec_id: str) -> str:
    """The id of the choice between the count a reading of `spec_id` reads
    and the other counts it offers (`SearchReading.alternatives`):
    `"<spec_id>:count"`."""
    return f"{spec_id}:{COUNT_AXIS}"


def is_count_choice(choice_id: str) -> bool:
    """Whether `choice_id` names a count choice (`count_choice_id`)."""
    return choice_id.endswith(f":{COUNT_AXIS}")


def scope_chips(
    readings: Sequence[Mapping[str, Any]], *, specs: Mapping[str, Mapping[str, Any]]
) -> list[ScopeChip]:
    """The chips an answer offers: one per other option of each choice on
    the parts its fetches used, at most `MAX_SCOPE_CHIPS`.

    A part is used when a `fetch` of its spec_id returned data; its newest
    reading speaks for it. A plan step's retrieval is no fetch, and the plan card
    switches those. A scope choice offers chips only on the newest of
    `readings` holding it (`stored_choice`), the one a chip applies to, so a
    reading a switch compiled again offers none on the choices it shares.
    Each scope choice offers every option other than its active one that
    Search can serve (`available` or `partial`), labelled with the option's
    label. A part offers a count chip for each other count it lists
    (`SearchReading.alternatives`), labelled with that count's label, while
    the count is on the part's own spec_id (`stored_count`). Each label
    follows the part's name (`part_name`) when the chips offered span
    several parts. Chips run by axis (`_CHIP_AXES`, the count first), then
    part, then option. A choice whose options bind entities (a region's
    members) offers none when the fetch named its own places (`entities` in
    the scope of any of `FetchReading.args`). The chip refetches with those
    places, which replace every role's entities, so the choice would change
    nothing.

    Args:
        readings: The turn's search readings, as `SearchReading` JSON.
        specs: The spec blocks the turn's searches returned, by spec_id,
            which name a part `part_name` does not name by its words.
    """
    used = newest_per_spec_id(
        [
            reading
            for reading in (SearchReading.model_validate(r) for r in readings)
            if reading.spec_id is not None
            and reading.fetch is not None
            and reading.fetch.refusal_code is None
            and not reading.fetch.plan_step
        ]
    )
    # Each chip offered: its axis's rank, the reading, the choice and the option's id and label.
    offered: list[tuple[int, SearchReading, str, str, str]] = []
    for reading in used:
        assert reading.spec_id is not None
        assert reading.fetch is not None
        counted = stored_count(readings, count_choice_id(reading.spec_id))
        if counted is not None and counted.current == reading.spec_id:
            offered.extend(
                (0, reading, count_choice_id(reading.spec_id), other.spec_id, other.label)
                for other in reading.alternatives
            )
        if reading.scope is None:
            continue
        placed = any("entities" in (args.get("scope") or {}) for args in reading.fetch.args)
        for choice in reading.scope.choices:
            if placed and any(isinstance(o.binding, EntitiesBinding) for o in choice.options):
                continue
            newest = stored_choice(readings, choice.id)
            if newest is None or newest[0].spec_id != reading.spec_id:
                continue
            rank = _CHIP_AXES.index(choice.axis) if choice.axis in _CHIP_AXES else len(_CHIP_AXES)
            offered.extend(
                (rank, reading, choice.id, option.option_id, option.label)
                for option in choice.options
                if option.option_id != choice.active and option.availability.status != "unavailable"
            )
    offered.sort(key=lambda item: item[0])
    offered = offered[:MAX_SCOPE_CHIPS]
    several = len({id(reading) for _, reading, _, _, _ in offered}) > 1
    return [
        ScopeChip(
            label=(
                f"{part_name(reading, specs.get(reading.spec_id or ''))}: {label}"
                if several
                else label
            ),
            choice_id=choice_id,
            option_id=option_id,
            spec_id=cast(str, reading.spec_id),  # `used` holds readings with a spec_id
        )
        for _, reading, choice_id, option_id, label in offered
    ]


# What a chip that no longer applies to its answer says: the studio's refusal of
# it (`harness.studio.routes`) and the turn that finds it stale (`harness.graph.nodes.switch`).
CHIP_STALE_NOTE = "This answer has changed since that suggestion was offered, so nothing changed."


def stored_choice(
    readings: Sequence[Mapping[str, Any]], choice_id: str
) -> tuple[SearchReading, ScopeChoice] | None:
    """The newest of `readings` whose scope holds the choice `choice_id`, with that choice.

    A choice keeps its id through a switch (`"<base spec_id>:<axis>"`), so
    the newest reading holds the option it is on now. A reading this release
    cannot read is passed over.

    Args:
        readings: Stored readings, oldest first, as `SearchReading` JSON.
    """
    for raw in reversed(readings):
        try:
            reading = SearchReading.model_validate(raw)
        except ValidationError:
            continue
        if reading.scope is None or reading.spec_id is None:
            continue
        choice = next((c for c in reading.scope.choices if c.id == choice_id), None)
        if choice is not None:
            return reading, choice
    return None


class CountChoice(NamedTuple):
    """A count choice as the stored readings hold it (`stored_count`).

    `reading` is the newest reading of the spec_id the choice names, whose
    `alternatives` are the other counts it offers. `current` is the spec_id
    of the count the part reads now: `reading`'s own, or that of a newer
    reading of one of its other counts (`SearchReading.other_count_of`),
    which a fetch of that count, a chip's among them, leaves. A reading
    whose fetch was refused (`FetchReading.refusal_code`) read no data, so
    the part does not read its count."""

    reading: SearchReading
    current: str


def stored_count(readings: Sequence[Mapping[str, Any]], choice_id: str) -> CountChoice | None:
    """The count choice `choice_id` (`count_choice_id`) as `readings` hold it.

    `None` when `choice_id` names no count choice or no reading of its
    spec_id offers another count. A reading this release cannot read is
    passed over.

    Args:
        readings: Stored readings, oldest first, as `SearchReading` JSON.
    """
    if not is_count_choice(choice_id):
        return None
    spec_id = choice_id.removesuffix(f":{COUNT_AXIS}")
    current: str | None = None
    for raw in reversed(readings):
        try:
            reading = SearchReading.model_validate(raw)
        except ValidationError:
            continue
        refused = reading.fetch is not None and reading.fetch.refusal_code is not None
        if (
            current is None
            and not refused
            and reading.other_count_of == spec_id
            and reading.spec_id is not None
        ):
            current = reading.spec_id
        if reading.spec_id == spec_id:
            if not reading.alternatives:
                return None
            return CountChoice(reading=reading, current=current or spec_id)
    return None


def chip_kept(applied: Mapping[str, Any], readings: Sequence[Mapping[str, Any]]) -> bool:
    """Whether the turn after one that applied a chip kept it.

    `applied` is the earlier turn's `applied_choice` record
    (`harness.graph.state.ORCHESTRATOR_APPLIED_KEY`). The turn reversed it
    when its newest reading holding the chip's choice is back on the option
    the chip moved from, by a chip or a plan card's switch; it kept it
    otherwise, a turn that read no part with that choice included. A count
    chip's choice is back on its option when the turn's newest reading of
    the count it moved from (`stored_count`) is that count's own.

    Args:
        readings: The later turn's search readings, as `SearchReading` JSON.
    """
    choice_id = str(applied.get("choice_id"))
    if is_count_choice(choice_id):
        counted = stored_count(readings, choice_id)
        return counted is None or counted.current != applied.get("from_option_id")
    found = stored_choice(readings, choice_id)
    return found is None or found[1].active != applied.get("from_option_id")


def part_name(reading: SearchReading, block: Mapping[str, Any] | None) -> str:
    """The part's name, for a basis line naming several parts and for a
    sentence naming a requirement that pins it (`harness.planner_adapter`).

    The part's own words, quoted, while they describe the pin it was served
    from. They do not once the pin was compiled again from one of its scope
    choices, by a switch on the plan card (`harness.graph.switch`) or onto
    its calculation's basis (`planner.source_reads.compile_on_basis`), each an
    explicit entry from a choice (`ChoiceOrigin`): the reading keeps the
    words written for the pin it replaced. Nor do they when an option they
    stated is not the one the part's choice on that axis holds. Then the
    part is named by Search's label for its block (`_served_name`), unquoted,
    or by Search's sentence for the pin when the block yields no label.

    A part with no scope choices keeps its own words. A part with no words
    of its own, or none left to name it by, is named
    by what its block measures (`_served_name`, else `measure_label`), else
    by the title of the dataset it counts from, else "these figures".
    """
    words = reading.text or reading.sentence
    scope = reading.scope
    if scope is None:
        return f'"{words}"' if words else _unworded_name(block)
    active = {choice.axis: choice.active for choice in scope.choices}
    stated = [*scope.entries, *(dropped.entry for dropped in scope.dropped_entries)]
    repinned = any(
        entry.provenance == "explicit" and entry.origin.kind == "choice" for entry in scope.entries
    )
    contradicted = any(
        entry.origin.kind == "text" and active.get(entry.axis) != entry.option_id
        for entry in stated
    )
    if repinned or contradicted:
        return _served_name(block) or reading.sentence or _unworded_name(block)
    return f'"{words}"' if words else _unworded_name(block)


def _unworded_name(block: Mapping[str, Any] | None) -> str:
    """A part's name with none of its own words: what `block` counts
    (`_block_name`), else "these figures"."""
    return _block_name(block) or "these figures"


def _served_name(block: Mapping[str, Any] | None) -> str | None:
    """Search's name for what `block` counts: `resolved.concept_label`, which
    states no basis, since the basis line states the measure as a clause, else
    `resolved.shape.label`, the `measure` the search digest shows the model
    (`data_mcp.search.digest`), as Search composed it. `None` when the block states
    neither.
    """
    concept = block_concept_label(block)
    if concept:
        return concept
    resolved = (block or {}).get("resolved") or {}
    label = (resolved.get("shape") or {}).get("label")
    return label if isinstance(label, str) and label else None


def _newest_narrowings(
    plans: Sequence[Mapping[str, Any]],
) -> dict[str, tuple[RoleNarrowing, ...]]:
    """What the newest of `plans` keeps by filter on each role of each
    source's rows (`PlanSource.narrowed`), by the source's spec_id and the
    spec_id a windowed copy was copied from."""
    if not plans:
        return {}
    narrowed: dict[str, tuple[RoleNarrowing, ...]] = {}
    for source in plans[-1].get("sources") or ():
        if not isinstance(source, Mapping) or not source.get("narrowed"):
            continue
        kept = tuple(RoleNarrowing.model_validate(n) for n in source["narrowed"])
        for spec_id in (source.get("spec_id"), source.get("windowed_from")):
            if spec_id is not None:
                narrowed[str(spec_id)] = kept
    return narrowed


def _scope_clauses(
    scope: PartScope,
    served: ServedScope | None,
    *,
    narrowed: Sequence[RoleNarrowing] = (),
    own_choices: Collection[str] = (),
) -> tuple[str, ...]:
    """The basis line's clauses for one used part's `scope`: one per scope
    choice that names its active option, then one per entry Search dropped.

    A composite frame's `served` components state what its figures count
    (`ServedScope.composite_clause`) in place of the choice on that clause's
    axis, or after the choices when the part has none on it. An entry the
    user stated reads as what a filter keeps (`narrowed`) on the role its
    axis names (`planner.parties.party_role`), where one does; otherwise as
    why it was dropped (`REASON_COPY`). A carried entry that changed nothing
    (`dropped_changed_nothing`) reads as none when it was carried from a choice
    of one of the turn's own searches (`own_choices`, the choice ids of the turn's
    readings): the harness's search context, not a choice the user made.
    """
    composite = served.composite_clause() if served is not None else None
    clauses = [
        composite[1]
        if composite is not None and choice.axis == composite[0]
        else _choice_clause(choice, served)
        for choice in scope.choices
    ]
    clauses = [clause for clause in clauses if clause is not None]
    if composite is not None and all(choice.axis != composite[0] for choice in scope.choices):
        clauses.append(composite[1])
    active = {choice.axis: choice.active for choice in scope.choices}
    for dropped in scope.dropped_entries:
        if (
            dropped.code == "carried_choice_not_applied"
            and isinstance(dropped.entry.origin, ChoiceOrigin)
            and dropped.entry.origin.choice_id in own_choices
            and dropped_changed_nothing(
                dropped.cause, dropped.entry.option_id, active.get(dropped.entry.axis)
            )
        ):
            continue
        stood_in = (
            _stood_in(dropped.entry, narrowed)
            if dropped.code == "stated_choice_not_applied"
            else None
        )
        if stood_in is not None:
            clauses.append(f"{_asked_words(dropped.entry)}: read as {stood_in}")
            continue
        label = next(
            (
                option.label
                for choice in scope.choices
                if choice.axis == dropped.entry.axis
                for option in choice.options
                if option.option_id == dropped.entry.option_id
            ),
            None,
        )
        why = REASON_COPY[dropped.code]
        clauses.append(f"{why}: {label}" if label else why)
    return tuple(dict.fromkeys(clauses))


def _stood_in(entry: ScopeEntry, narrowed: Sequence[RoleNarrowing]) -> str | None:
    """The words of the narrowing in `narrowed` on the role `entry`'s axis
    names ("provider" names the donor), or `None` when none is on it."""
    role = party_role(entry.axis)
    if role is None:
        return None
    return next((n.words for n in narrowed if party_role(n.role) == role), None)


def _asked_words(entry: ScopeEntry) -> str:
    """The user's words `entry` was read from, else its option's value as
    words: "bilateral" for `provider:bilateral`."""
    if isinstance(entry.origin, TextOrigin):
        asked = entry.origin.text[entry.origin.start : entry.origin.end].strip()
        if asked:
            return asked
    return entry.option_id.partition(":")[2].replace("_", " ")


def _choice_clause(choice: ScopeChoice, served: ServedScope | None) -> str | None:
    """One scope choice in the basis line.

    The active option's label, unless the served record says the figures
    hold another option of the choice: then that option's label, or the
    active label with `SERVED_OTHERWISE` when they match none. A partial
    active option adds why (`REASON_COPY`) and the years it covers. `None`
    when the record lists no option by the active id, or when the active
    option adds entities to a role the fetch narrowed (`ServedRole.narrowed`):
    figures for some of a region's places hold none of its options.
    """
    active = choice.active_option
    if active is None:
        return None
    binding = active.binding
    if (
        served is not None
        and isinstance(binding, EntitiesBinding)
        and served.narrowed(binding.role)
    ):
        return None
    if served is not None and _serves(active, served, choice=choice) is False:
        other = next(
            (
                option
                for option in choice.options
                if option.option_id != choice.active and _serves(option, served, choice=choice)
            ),
            None,
        )
        if other is None:
            return f"{active.label} ({SERVED_OTHERWISE})"
        return other.label
    availability = active.availability
    if availability.status != "partial" or availability.code is None:
        return active.label
    years = ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in availability.years or ())
    why = REASON_COPY[availability.code]
    return f"{active.label} ({why}: {years})" if years else f"{active.label} ({why})"


def _serves(option: Option, served: ServedScope, *, choice: ScopeChoice) -> bool | None:
    """Whether the served figures hold `option`, one of `choice`'s; `None` when the record cannot tell.

    An entities option holds when the residual buckets served on its role
    are the ones it adds, and cannot be told on a role the fetch narrowed;
    a measure option when the served measure and
    netting are its own. A provider option counts whose spending is counted,
    by its scope binding or, binding a published total's slot, by its id
    (`Option.provider_scope`):
    one whose scope counts imputed multilateral aid (`PROVIDER_STREAMS`)
    holds exactly when that is a served component, and any other (bilateral
    flows, core contributions to multilaterals, or both, as published totals
    count them) only when it is not. The record does not tell those apart,
    so with no imputed component such an option holds only when `choice`
    offers no other. The record holds no what/how slot, so any other slot
    option cannot be told.
    """
    binding = option.binding
    if isinstance(binding, EntitiesBinding):
        if all(role.role != binding.role for role in served.roles) or served.narrowed(binding.role):
            return None
        return frozenset(binding.add) == served.residuals(binding.role)
    if isinstance(binding, ShapeBinding):
        if served.measured_property is None:
            return None
        return (binding.measured_property, binding.netting_basis) == (
            served.measured_property,
            served.netting_basis,
        )
    if (scope := option.provider_scope) is not None:
        return _serves_provider(scope, served, choice=choice)
    return None


def _serves_provider(
    scope: ProviderScope, served: ServedScope, *, choice: ScopeChoice
) -> bool | None:
    """`_serves` for a provider option of `choice` counting `scope`
    (`Option.provider_scope`), whether it binds the scope or a slot."""
    imputed = any(component.role == "imputed" for component in served.components)
    if _counts_imputed(scope) or imputed:
        return _counts_imputed(scope) == imputed
    untold = {
        offered
        for option in choice.options
        if (offered := option.provider_scope) is not None and not _counts_imputed(offered)
    }
    return None if len(untold) > 1 else True


def _counts_imputed(scope: ProviderScope) -> bool:
    """Whether `scope` counts an imputed share of multilateral spending (`PROVIDER_STREAMS`)."""
    return "imputed_multilateral" in PROVIDER_STREAMS[scope]


def named_spec_ids(reading: SearchReading) -> list[str]:
    """The reading's own spec_id, when it has one, and each candidate's."""
    own = [reading.spec_id] if reading.spec_id else []
    return own + [candidate.spec_id for candidate in reading.candidates]


class RenderedReadings(NamedTuple):
    """`render_readings`' text, the spec_ids it names, and the other counts it names.

    `spec_ids` are the readings' own and their candidates', in the order the
    text names them. `other_counts` are the spec_ids of the other ways of
    counting a reading's flow the text names (`measure_choice_text`). A pin
    of one is honoured through the measure choice of the reading that
    offered it (`submission.service.measure_choices`), so it needs no pin source
    of its own.
    """

    text: str
    spec_ids: tuple[str, ...]
    other_counts: tuple[str, ...] = ()


def render_readings(
    readings: Sequence[SearchReading], *, budget: int, skills_read: Collection[str] = ()
) -> RenderedReadings:
    """Number `readings` oldest first, as text of at most `budget` characters.

    Every warning code shows once per reading, one under which a pin of the
    reading's source answers a narrower question (`NARROWING_WARNING_CODES`)
    marked `!`. The skills every reading named
    close the text, once each, those in `skills_read` marked `*`.

    Levels, tried in order until one fits: everything, then sentences cut to
    160 characters and candidate and scope option labels to 60, then
    sentences and labels dropped, then the oldest readings folded one at a
    time to their first line and whether a fetch ran, then the oldest
    readings dropped one at a time with a count of how many. The last level's text is cut to `budget`
    if it still does not fit, and by then it names no reading.

    `spec_ids` holds each reading's own spec_id and, unless the reading is
    folded, each of its candidates', for every reading the text shows.
    `other_counts` holds the spec_id of each other count an unfolded
    reading names. A folded reading drops its measure choice and its scope
    choices, each otherwise one line (`_scope_text`).
    """
    rendered = RenderedReadings("", ())
    for detail in range(3):
        rendered = _ledger(readings, detail=detail, folded=0, dropped=0, skills_read=skills_read)
        if len(rendered.text) <= budget:
            return rendered
    for folded in range(1, len(readings) + 1):
        rendered = _ledger(readings, detail=2, folded=folded, dropped=0, skills_read=skills_read)
        if len(rendered.text) <= budget:
            return rendered
    for dropped in range(1, len(readings) + 1):
        rendered = _ledger(
            readings, detail=2, folded=len(readings), dropped=dropped, skills_read=skills_read
        )
        if len(rendered.text) <= budget:
            return rendered
    return rendered._replace(text=cut_user_text(rendered.text, budget))


def _ledger(
    readings: Sequence[SearchReading],
    *,
    detail: int,
    folded: int,
    dropped: int,
    skills_read: Collection[str],
) -> RenderedReadings:
    lines = ["Search readings (oldest first):"]
    named: dict[str, None] = {}
    counts: dict[str, None] = {}
    if dropped:
        lines.append(f"({dropped} earlier reading{'s' if dropped > 1 else ''} not shown)")
    for number, reading in enumerate(readings, 1):
        if number <= dropped:
            continue
        lines.extend(_reading_lines(number, reading, detail=detail, folded=number <= folded))
        if reading.spec_id:
            named[reading.spec_id] = None
        if number > folded:
            named.update(dict.fromkeys(candidate.spec_id for candidate in reading.candidates))
            if _measure_choice(reading):
                counts.update(dict.fromkeys(other.spec_id for other in reading.alternatives))
    skills = dict.fromkeys(skill for reading in readings for skill in reading.skills)
    if skills:
        listed = ", ".join(skill + ("*" if skill in skills_read else "") for skill in skills)
        lines.append(f"Skills named (* = already read): {listed}")
    return RenderedReadings("\n".join(lines), tuple(named), tuple(counts))


def _reading_lines(number: int, reading: SearchReading, *, detail: int, folded: bool) -> list[str]:
    status = f"no data: {reading.refusal_code}" if reading.refusal_code else reading.status
    if reading.category:
        status += f" ({reading.category})"
    head = f'{number}. "{reading.text}" {status}' if reading.text else f"{number}. {status}"
    if reading.spec_id:
        head += f" {reading.spec_id}"
    if reading.origin != "search":
        head += f" (from {reading.origin})"
    codes = _warning_codes(reading)
    if folded:
        if reading.fetch is not None and not reading.fetch.plan_step:
            head += "; fetch refused" if reading.fetch.refusal_code else "; fetched"
        if refusal := _refusal_context(reading, detail=3):
            head += f"; {refusal}"
        return [head + (f"; warnings: {codes}" if codes else "")]
    lines = [head]
    if reading.sentence and detail < 2:
        sentence = reading.sentence if detail == 0 else _cut(reading.sentence, _SENTENCE_CUT)
        lines.append(f"   {sentence}")
    if refusal := _refusal_context(reading, detail=detail):
        lines.append(f"   {refusal}")
    for candidate in reading.candidates:
        label = "" if detail == 2 else f" {_cut(candidate.label, _LABEL_CUT if detail else None)}"
        lines.append(f"   candidate {candidate.spec_id}{label}")
    for group in reading.ambiguous_sources:
        lines.append(f"   source {group.text!r} could mean:")
        lines.extend(
            f"   {candidate.label} [{candidate.ref}] ({candidate.kind})"
            for candidate in group.candidates
        )
    facts = _reading_facts(reading)
    if facts:
        lines.append(f"   {facts}")
    if choice := _measure_choice(reading):
        lines.append(f"   {choice}")
    if sibling := _sibling_text(reading):
        lines.append(f"   {sibling}")
    if reading.scope is not None:
        lines.extend(f"   {_scope_text(choice, detail=detail)}" for choice in reading.scope.choices)
    if codes:
        lines.append(f"   warnings: {codes}")
    if reading.fetch is not None and not reading.fetch.plan_step:
        if reading.fetch.refusal_code:
            lines.append(f"   fetch refused: {reading.fetch.refusal_code}")
        else:
            lines.append(f"   fetched: {reading.fetch.summary or 'no summary'}")
    return lines


def _measure_choice(reading: SearchReading) -> str:
    if reading.counted_as is None:
        return ""
    return measure_choice_text(
        reading.counted_as, reading.alternatives, other_prices=reading.other_prices
    )


def _scope_text(choice: ScopeChoice, *, detail: int) -> str:
    """One scope choice: its axis, active option, what settled it and how many
    other options could be served.

    "scope region: region:members_and_residuals Africa incl. regional buckets
    (default; 1 of 1 other options available)". The label is cut to 60
    characters at detail 1 and dropped at detail 2. A partial option, served
    for some of the years asked, is counted apart.
    """
    active = choice.active_option
    label = (
        ""
        if active is None or detail == 2
        else f" {_cut(active.label, _LABEL_CUT if detail else None)}"
    )
    others = [
        option.availability.status for option in choice.options if option.option_id != choice.active
    ]
    served = f"{others.count('available')} of {len(others)} other options available"
    if partial := others.count("partial"):
        served += f", {partial} partial"
    return f"scope {choice.axis}: {choice.active}{label} ({choice.provenance}; {served})"


def _sibling_text(reading: SearchReading) -> str:
    """What a fetched sibling reads and the reading that offered it.

    "counted as net disbursements, another count of spec_…" on axis
    `what`; "counted as gross disbursements in constant prices, other prices
    of spec_…" on axis `unit`. Empty for a reading no other offered.
    """
    link = reading.sibling_of
    if link is None:
        return ""
    if link.axis == "what":
        measure = f"counted as {reading.counted_as}, " if reading.counted_as else ""
        return f"{measure}another count of {link.spec_id}"
    prices = f" in {link.label}" if link.label else ""
    measure = f"counted as {reading.counted_as}{prices}, " if reading.counted_as else ""
    return f"{measure}other prices of {link.spec_id}"


def _reading_facts(reading: SearchReading) -> str:
    facts: list[str] = []
    if reading.window is not None:
        facts.append(
            f"window {reading.window.start}-{reading.window.end} ({reading.window.source})"
        )
    if reading.coverage_kind:
        facts.append(f"coverage {reading.coverage_kind}")
    if reading.requested_window_kind:
        facts.append(f"asked {reading.requested_window_kind}")
    if reading.wide:
        facts.append("wide")
    if reading.roles:
        facts.append(f"roles {', '.join(column_party_roles(role) for role in reading.roles)}")
    for axis in reading.open_axes:
        members = f" ({axis.members:,} members)" if axis.members is not None else ""
        facts.append(f"open {column_party_roles(axis.column)}{members}")
    facts.extend(held_fact_line(run) for run in reading.held_back)
    return "; ".join(facts)


def _refusal_context(reading: SearchReading, *, detail: int) -> str:
    """The user language a `qualifier_not_bound` refusal must keep visible.

    The flagged sentence is explanatory only. It has no spec id and is not a
    candidate, so rendering it cannot make the broader match fetchable.
    """
    facts: list[str] = []
    if detail == 0:
        phrase_cap, match_cap = None, None
    elif detail == 1:
        phrase_cap, match_cap = _REFUSED_PHRASES_CUT, _FLAGGED_MATCH_CUT
    elif detail == 2:
        phrase_cap, match_cap = _TIGHT_REFUSED_PHRASES_CUT, _TIGHT_FLAGGED_MATCH_CUT
    else:
        phrase_cap, match_cap = _FOLDED_REFUSED_PHRASES_CUT, _FOLDED_FLAGGED_MATCH_CUT
    if reading.unbound_qualifiers:
        phrases = ", ".join(reading.unbound_qualifiers)
        facts.append(f"refused phrases: {_cut(phrases, phrase_cap)}")
    if reading.flagged_match:
        facts.append(f"broader unused match: {_cut(reading.flagged_match, match_cap)}")
    return "; ".join(facts)


def _warning_codes(reading: SearchReading) -> str:
    codes = dict.fromkeys(warning.code for warning in reading.warnings)
    return ", ".join(("!" if code in NARROWING_WARNING_CODES else "") + code for code in codes)


def _periods(plan: Plan) -> tuple[PlanPeriod, ...]:
    """One entry per distinct period the dataset requirements ask for, with the decision fixing it."""
    decisions = {decision.slot: decision for decision in plan.decisions}
    grouped: dict[tuple[int, int, str | None], list[str]] = {}
    for requirement in plan.evidence_requirements:
        if not isinstance(requirement, DatasetRequirement):
            continue
        fixing = next(
            (
                slot
                for slot in requirement.decision_ids
                if (fixes := decisions[slot].fixes) is not None and fixes.period is not None
            ),
            None,
        )
        key = (requirement.period.start, requirement.period.end, fixing)
        grouped.setdefault(key, []).append(requirement.id)
    return tuple(
        PlanPeriod(
            start=start,
            end=end,
            assumed=slot is not None and decisions[slot].resolved_by is ResolvedBy.PLANNER_DEFAULT,
            decision=slot,
            requirement_ids=tuple(ids),
        )
        for (start, end, slot), ids in grouped.items()
    )


def _sources(
    plan: Plan,
    *,
    searched: Collection[str],
    windowed_from: Mapping[str, str],
    aligned_from: Mapping[str, Collection[str]],
    aligned_bases: Mapping[str, AlignedBasis],
) -> tuple[PlanSource, ...]:
    """One entry per distinct spec_id the workflow retrieves, in binding order.

    A windowed copy of a compile takes the stated pins and the basis of the
    compile it copies.
    """
    assert plan.workflow is not None
    measures = {
        requirement.id: requirement.measure
        for requirement in plan.evidence_requirements
        if isinstance(requirement, DatasetRequirement)
    }
    seen: dict[str, PlanSource] = {}
    for binding in plan.workflow.evidence_bindings:
        source = plan.workflow.source_of(binding.step_id)
        if source is None or source.spec_id in seen:
            continue
        family = source.stat_var_reading is not None
        window = source.coverage_window
        asked = requested_range(source.identity or {})
        origin: Origin = "search" if source.spec_id in searched else "translator"
        compiled = windowed_from.get(source.spec_id, source.spec_id)
        seen[source.spec_id] = PlanSource(
            spec_id=source.spec_id,
            name=source.provenance_label,
            provenance_ref=source.provenance_ref,
            provenance_account=source.provenance_account,
            resolved_sources=source.resolved_sources,
            measure=measures.get(binding.requirement_id),
            coverage_kind=source.coverage_kind,
            coverage=YearSpan(start=window.start, end=window.end) if window else None,
            coverage_source=(
                None
                if window is None
                else "requested"
                if asked is not None and asked[0] <= window.start and window.end <= asked[1]
                else "coverage"
            ),
            members=stat_var_count(source) if family else None,
            origin=origin,
            identity=source.identity,
            groups=source.groups,
            elected_measure=source.elected_measure,
            windowed_from=windowed_from.get(source.spec_id),
            aligned_from=tuple(sorted(aligned_from.get(compiled, ()))),
            aligned_basis=aligned_bases.get(compiled) if compiled in aligned_from else None,
            narrowed=_narrowed(plan, source.spec_id),
        )
    return tuple(seen.values())


def _narrowed(plan: Plan, spec_id: str) -> tuple[RoleNarrowing, ...]:
    """The level each filter of compiled `plan` reading the rows retrieved
    from `spec_id`, directly or through other steps, keeps on a role, the
    first filter's words for each role. A level keeps a class of party
    ("only donor countries"), which can stand in for a class the user stated;
    a list of names (`EntityIn`) applies no class, so it is not one."""
    assert plan.workflow is not None
    retrieved = {b.requirement_id for b in plan.workflow.evidence_bindings if b.spec_id == spec_id}
    kept: dict[str, str] = {}
    for requirement in plan.evidence_requirements:
        if not isinstance(requirement, FilterRequirement) or not _reads(
            requirement, retrieved, plan
        ):
            continue
        for predicate in requirement.predicates:
            if isinstance(predicate, PlaceLevel) and predicate.role is not None:
                kept.setdefault(
                    predicate.role,
                    plan_display.place_level_words(predicate.level, role=predicate.role),
                )
    return tuple(RoleNarrowing(role=role, words=words) for role, words in kept.items())


def _reads(requirement: FilterRequirement, retrieved: Collection[str], plan: Plan) -> bool:
    """Whether `requirement` reads the result of a requirement in `retrieved`,
    directly or through the steps between them."""
    pending = list(inputs_of(requirement))
    while pending:
        upstream = pending.pop()
        if upstream in retrieved:
            return True
        pending.extend(inputs_of(plan.requirement(upstream)))
    return False


def _period_basis(period: PlanPeriod) -> str:
    if period.decision is None:
        return "as the requirements state it, no period decision"
    if period.assumed:
        return f"assumed by the planner (decision {period.decision})"
    return f"chosen by the user (decision {period.decision})"


def _source_text(source: PlanSource, *, measure: bool) -> str:
    text = source.spec_id
    if source.name:
        text += f" {source.name}"
    if measure and source.measure:
        text += f" for {source.measure}"
    facts = []
    if source.coverage is not None:
        kind = f" ({source.coverage_kind})" if source.coverage_kind else ""
        if source.coverage_source == "requested":
            facts.append(f"data {source.coverage.text()}{kind} within the years asked")
        else:
            facts.append(f"coverage {source.coverage.text()}{kind}")
    else:
        facts.append("coverage not stated")
    if source.members is not None:
        facts.append(f"family of {source.members:,} StatVars")
    facts.append(f"from {source.origin}")
    return f"{text}; {'; '.join(facts)}"


def _step_text(step: PlanStep) -> str:
    text = f"{step.id}: {step.label}"
    retrieval = ", ".join(
        part for part in (step.spec_id, step.reading.value if step.reading else None) if part
    )
    if retrieval:
        text += f" ({retrieval})"
    if step.failed:
        text += " [failed]"
    return text


def _args(row: Mapping[str, object]) -> dict[str, Any]:
    return cast("dict[str, Any]", row["args"])


def _reading(value: object) -> StatVarReading | None:
    return StatVarReading(value) if value is not None else None


def _asks(plan: Plan) -> tuple[PlanAsk, ...]:
    """Each ask `plan` carries, with the steps answering it or its decline (`plan_display.ask_rows`)."""
    return tuple(
        PlanAsk(
            ask=str(row["ask"]),
            outputs=tuple(cast("list[str]", row["answered_by"])),
            declined=cast("UnsupportedOperation | None", row["declined"]),
            not_computed=cast("str | None", row["not_computed"]),
            dropped=bool(row["dropped"]),
        )
        for row in plan_display.ask_rows(plan)
    )


def _str_or_none(value: object) -> str | None:
    return str(value) if value is not None else None


def _first_line(text: str) -> str:
    return text.strip().splitlines()[0] if text.strip() else ""


def _cut(text: str, cap: int | None) -> str:
    """`text` cut to `cap` characters ending in `CUT_MARKER`, or whole when `cap` is `None`."""
    return text if cap is None else cut_user_text(text, cap)
