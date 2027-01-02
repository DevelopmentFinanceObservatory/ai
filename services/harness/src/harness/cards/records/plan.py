"""What one Studio turn planned and what its searches read, as records and text.

`PlanRecord` is a compiled `harness.plan.model.plan.Plan` reduced to what a model needs
to answer for the plan afterwards: the question, the period and whether the
planner assumed it, each source by name and spec_id with its coverage and
where it came from, each decision with who settled it and why, the
revision, the outputs, and one line per step. `SearchReading` is one part of
a `search` result as `harness.pipeline.answer_digest.answer_digest` builds it, plus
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
`harness.plan.model.text.CUT_MARKER`.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Iterator, Mapping
from datetime import datetime
from typing import Any, Literal, NamedTuple, cast

from common.mcp.echoed_text import quoted_value
from pydantic import ConfigDict, Field

from harness.cards.plan_card import display as plan_display
from harness.cards.plan_card import steps as steps_
from harness.cards.plan_card import titles
from harness.cards.records.text import (
    AlignedBasis,
    CandidateReading,
    Origin,
    PlanPeriod,
    PlanStep,
    SearchReading,
    WindowReading,
    YearSpan,
    args,
    cut,
    first_line,
    period_basis,
    periods,
    reading,
    shared_names,
    step_text,
    str_or_none,
)
from harness.pipeline.contracts import requested_range
from harness.pipeline.execution.ledger import RunStatus
from harness.plan.model.decisions import PlanStatus, ResolvedBy
from harness.plan.model.plan import Plan, plan_revision
from harness.plan.model.requirements import (
    AggregateRequirement,
    DatasetRequirement,
    Decline,
    EvidenceRequirement,
    UnsupportedOperation,
    inputs_of,
)
from harness.plan.model.text import cut_user_text
from harness.plan.search.alternatives import PartAlternatives
from harness.plan.search.families import stat_var_count
from harness.plan.terms.records import ResolvedSourceMention, StrictModel
from harness.plan.terms.workflow import ElectedMeasure, ResolvedGroup

# How many characters of a decision rationale or warning detail, a reading's
# sentence, or a candidate's label the first shortening level keeps.
_RATIONALE_CUT = 80

# The side a sum names a sector it leaves out on (`harness.plan.terms.records.LeftOut.role`).
_SECTOR = "sector"

# A revision is a SHA-256 hex digest; this many characters name it in text.
_REVISION_CHARS = 12


class PlanSource(StrictModel):
    """One source the compiled plan retrieves.

    `name` is the provenance label. `measure` is the planner's wording, and `concept`
    what the source counts in Search's words (`SelectedSource.concept_label`), which may
    cover more than that wording; left out when the source states none. `members` counts the StatVars a family
    reads (`harness.plan.search.families.stat_var_count`). `None` for a source that binds
    one StatVar.

    `coverage_source` says what bounds `coverage`: `requested` when the
    identity's own range (`harness.pipeline.contracts.requested_range`) holds
    it, since a spec minted for a range reports coverage only within the
    years asked; `coverage` when it is the span the source holds data
    across. `None` when no coverage is stated.

    `identity` is the identity document `spec_id` hashes from
    (`harness.plan.terms.workflow.SelectedSource.identity`), `None` when the source
    carried none. It lets a later turn's pin of a source only the
    translator found has its definition on record
    (`harness.turn.conversation.state.ConversationState.recorded_identity`). No
    rendering of the record reads it. `groups` are the sets its places were
    asked for as, kept beside it for the same pin, and left out when none.
    `elected_measure` is the source's `SelectedSource.elected_measure`, so a
    later turn's reading of the source states how it is counted
    (`source_readings`); left out when the source carried none.
    `windowed_from` is the spec_id a windowed copy was copied from
    (`harness.plan.state.plan_slots.WindowedPin.windowed_from`), the one the turn's search
    read, so the basis line finds that reading; left out for a source
    retrieved as it was found. `aligned_from` are the pins the inputs
    alignment moved onto this source state
    (`harness.plan.model.requirements.AlignedInput.stated_pin`), so a later turn holds the block of
    each one the user's search read (`harness.turn.conversation.state.ConversationState.close_turn`)
    and the answer's loose-match notes name a loose stated series (`loose_match_notes`); left
    out when alignment moved none onto it. `aligned_basis` is how the source
    counts those inputs, which `basis_line` states, since the turn holds no
    reading of a compile; left out when alignment moved none onto it or its
    block carries no scope choices. `series_of` is the spec_id of the part the source
    serves in the unit the conversation reads it in (`PlanSeries`), and `series_options`
    the scope alternatives the source's own block states, whose labels name that unit;
    left out for a source read as search found it. `sectors_left_out` names the sectors
    every output of the plan leaves out of the source's figures (`_sectors_left_out`).

    A record ignores keys it does not declare, so ledger records that carry a
    `stat_vars` list still load.
    """

    model_config = ConfigDict(extra="ignore")

    spec_id: str
    name: str | None
    measure: str | None
    concept: str | None = Field(default=None, exclude_if=lambda concept: concept is None)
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
    series_of: str | None = Field(default=None, exclude_if=lambda part: part is None)
    series_options: PartAlternatives | None = Field(
        default=None, exclude_if=lambda options: options is None
    )
    sectors_left_out: tuple[str, ...] = Field(default=(), exclude_if=lambda names: not names)


class PlanSeries(NamedTuple):
    """What a series a plan reads a part through states: `part`, the spec_id search gave the
    part, and `options`, the scope alternatives of the series' own block, `None` when the
    block states none."""

    part: str
    options: PartAlternatives | None


class RecordedIdentity(StrictModel):
    """A source's definition as a later turn resubmits it to Search.

    `identity` is the identity document its spec_id hashes from. Search
    derives the population from it. `groups` are the sets its places were
    asked for as, which a resubmit posts beside it; left out of the record
    when there are none. Like `PlanSource`, it ignores a stored `stat_vars` list.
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
    approval. `decisions` are those `harness.cards.plan_card.display.shown_decisions` lists.
    Periods, sources, warnings and steps name the requirements the model
    wrote, with the copies the split added folded into them
    (`harness.cards.plan_card.steps.shown_plan`).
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
        series: Mapping[str, PlanSeries] | None = None,
    ) -> PlanRecord:
        """Build the record of compiled `plan`.

        Args:
            plan: A plan carrying a translation and a workflow.
            searched: Spec ids the turn's `search` calls returned.
            failed_steps: The ids of the steps the run's stop landed on, if any.
            run_id: The run the plan executed as, if the ledger admitted one.
            windowed_from: The spec_id each windowed copy the plan pins was
                copied from, by the copy's spec_id (`harness.plan.state.plan_slots.WINDOWED_PINS_SLOT`).
            aligned_from: The pins the inputs alignment moved onto each compile
                state, by the compile's spec_id (`aligned_from`).
            aligned_bases: How each of those compiles counts the inputs moved
                onto it, by the compile's spec_id (`aligned_basis`).
            series: The part each source serves in the conversation's unit for it, by
                the source's spec_id (`PlanSeries`).

        A source's origin is `search` when `searched` names it, else
        `translator`.
        """
        assert plan.workflow is not None, "PlanRecord needs a compiled plan"
        shown = steps_.shown_plan(plan)
        assert shown.workflow is not None
        steps = tuple(
            PlanStep(
                id=str(row["id"]),
                label=str(row["label"]),
                spec_id=str_or_none(args(row).get("spec_id")),
                reading=reading(args(row).get("stat_vars")),
                failed=row["id"] in failed_steps,
            )
            for row in steps_.step_rows(plan)
        )
        return cls(
            question=plan.question,
            status=plan.status,
            revision=plan_revision(plan),
            approved_revision=plan.approved_revision,
            periods=periods(shown),
            sources=_sources(
                shown,
                searched=searched,
                windowed_from=windowed_from or {},
                aligned_from=aligned_from or {},
                aligned_bases=aligned_bases or {},
                series=series or {},
                left_out=_sectors_left_out(plan, failed_steps=failed_steps),
            ),
            decisions=tuple(
                PlanDecision(
                    slot=decision.slot,
                    chosen=titles.with_source_names(decision.chosen, plan),
                    resolved_by=decision.resolved_by,
                    rationale=titles.with_source_names(first_line(decision.rationale), plan),
                )
                for decision in plan_display.shown_decisions(plan)
            ),
            asks=_asks(plan),
            declined=tuple(decline for decline in plan.declined if decline.ask_ref is None),
            warnings=tuple(
                PlanWarning(
                    code=str(issue.code.value),
                    requirement_id=issue.requirement_id,
                    detail=first_line(issue.detail),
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
        segments = ["; ".join(f"period {p.start}-{p.end}, {period_basis(p)}" for p in self.periods)]
        assumed = [
            f"{d.slot} = {d.chosen}: {cut(d.rationale, _RATIONALE_CUT)}"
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
        (`harness.turn.conversation.state.ConversationState.prior_ledger_state`). The
        reading carries no spec block, so a later pin of it is confirmed by
        a fresh search. The reading states the source's measure, spec_id,
        coverage kind, origin, how it is counted, the other counts it
        offers (`ElectedMeasure.other_counts`) and, when the record states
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
            f"{quoted_value(self.question, cap=False)}"
        )
        for period in self.periods:
            yield f"period {period.start}-{period.end}, {period_basis(period)}"
        if self.asks:
            yield "asks:"
        for number, ask in enumerate(self.asks):
            accounts = []
            if ask.outputs:
                accounts.append(f"answered by {', '.join(ask.outputs)}")
            if ask.declined is not None:
                part = (
                    f" {quoted_value(ask.not_computed, cap=False)}"
                    if ask.outputs and ask.not_computed
                    else ""
                )
                accounts.append(f"not computed{part} [{ask.declined.value}]")
            if ask.dropped:
                accounts.append("removed by the user's amendment")
            yield f"- {number} {quoted_value(ask.ask, cap=False)}: {'; '.join(accounts)}"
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
        yield from (f"- {step_text(step)}" for step in shown)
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
    return cut(text, _RATIONALE_CUT) if "cut_details" in shed else text


def _count(number: int, noun: str) -> str:
    return f"{number} {noun}{'' if number == 1 else 's'}"


def _sources(
    plan: Plan,
    *,
    searched: Collection[str],
    windowed_from: Mapping[str, str],
    aligned_from: Mapping[str, Collection[str]],
    aligned_bases: Mapping[str, AlignedBasis],
    series: Mapping[str, PlanSeries],
    left_out: Mapping[str, tuple[str, ...]],
) -> tuple[PlanSource, ...]:
    """One entry per distinct spec_id the workflow retrieves, in binding order.

    A windowed copy of a compile, and a series serving one in another unit, takes the
    stated pins and the basis of that compile, the series' own scope alternatives in it.
    `left_out` names the sectors the outputs leave out, by spec_id (`_sectors_left_out`).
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
        served = series.get(source.spec_id)
        compiled = windowed_from.get(
            source.spec_id, served.part if served is not None else source.spec_id
        )
        basis = aligned_bases.get(compiled) if compiled in aligned_from else None
        if basis is not None and served is not None and served.options is not None:
            basis = basis.model_copy(update={"scope_options": served.options})
        seen[source.spec_id] = PlanSource(
            spec_id=source.spec_id,
            name=source.provenance_label or source.published_tables,
            provenance_ref=source.provenance_ref,
            provenance_account=source.provenance_account,
            resolved_sources=source.resolved_sources,
            measure=measures.get(binding.requirement_id),
            concept=source.concept_label,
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
            aligned_basis=basis,
            series_of=served.part if served is not None else None,
            series_options=served.options if served is not None else None,
            sectors_left_out=left_out.get(source.spec_id, ()),
        )
    return tuple(seen.values())


def _sectors_left_out(plan: Plan, *, failed_steps: Collection[str]) -> dict[str, tuple[str, ...]]:
    """The sectors every output `plan` drew leaves out of a dataset it reads, by the
    dataset's spec_id. One that an output counts anywhere, as in the whole of a share whose
    part leaves it out, is not among them. An output that failed, or rests on a step that
    did, was not drawn."""
    assert plan.workflow is not None and plan.translation is not None
    steps = {step.id: step for step in plan.workflow.steps}
    spec_ids = {
        binding.requirement_id: source.spec_id
        for binding in plan.workflow.evidence_bindings
        if (source := plan.workflow.source_of(binding.step_id)) is not None
    }

    def drew(step_id: str) -> bool:
        return step_id not in failed_steps and all(
            drew(binding.from_step) for binding in steps[step_id].bindings.values()
        )

    def beneath(requirement: EvidenceRequirement) -> dict[str, tuple[str, ...]]:
        if isinstance(requirement, DatasetRequirement):
            return {spec_ids[requirement.id]: ()} if requirement.id in spec_ids else {}
        own = (
            tuple(one.name for one in requirement.without if one.role == _SECTOR)
            if isinstance(requirement, AggregateRequirement)
            else ()
        )
        return {
            read: tuple(dict.fromkeys((*names, *own)))
            for read, names in shared(inputs_of(requirement)).items()
        }

    def shared(ids: Iterable[str]) -> dict[str, tuple[str, ...]]:
        return shared_names(pair for one in ids for pair in beneath(plan.requirement(one)).items())

    operations = {operation.id: operation for operation in plan.translation.operations}
    return shared(
        operations[steps[step_id].operation_id].requirement_id
        for step_id in plan.workflow.terminal_steps
        if drew(step_id)
    )


def _source_text(source: PlanSource, *, measure: bool) -> str:
    text = source.spec_id
    if source.name:
        text += f" {source.name}"
    if measure and source.measure:
        text += f" for {source.measure}"
    facts = []
    if measure and source.concept:
        facts.append(f"covers {source.concept}")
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


def _asks(plan: Plan) -> tuple[PlanAsk, ...]:
    """Each ask `plan` carries, in the words its card shows
    (`harness.cards.plan_card.display.shown_asks`), with the steps answering it or its decline
    (`harness.cards.plan_card.steps`)."""
    return tuple(
        PlanAsk(
            ask=ask,
            outputs=tuple(cast("list[str]", row["answered_by"])),
            declined=cast("UnsupportedOperation | None", row["declined"]),
            not_computed=cast("str | None", row["not_computed"]),
            dropped=bool(row["dropped"]),
        )
        for ask, row in zip(plan_display.shown_asks(plan), steps_.ask_rows(plan), strict=True)
    )
