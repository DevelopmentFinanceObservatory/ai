"""The checks a proposed plan passes before it is recorded, over any `SessionView`.

Rules that do not depend on alignment run before any Search read, so a plan they refuse costs none.
Alignment settles the pins, decisions are derived on them, and only then is the `Plan` built and
each pin moved to its period.
"""

from __future__ import annotations

import functools
import itertools
import logging
import re
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from itertools import chain
from types import MappingProxyType
from typing import Annotated, Any, Final, NamedTuple, cast

from common.apis.definition_roles import kept_apart, open_roles, word_of
from common.apis.identity_view import engine_view, is_version_2, same_window
from common.reading.lists import joined
from data_mcp.search.scope import ChoiceProvenance, ScopeAxis
from data_mcp.settings import settings as data_mcp_settings
from pydantic import BaseModel, Field, TypeAdapter, ValidationError, model_validator
from pydantic_core import to_jsonable_python

from harness.agents.planner.authored import authored_answer
from harness.agents.planner.submit.alignment.bases import (
    Admission,
    InputBasis,
    Proposer,
    ProviderRecord,
    SessionView,
    SourceReadings,
    bound_parties,
    held_origin,
    invalid_plan,
    origin_of,
    pin_block,
    pin_exact_codes,
    scope_unread_problem,
    unsupported,
    windows_unminted,
)
from harness.agents.planner.submit.alignment.bases import _Origin as _HeldOrigin
from harness.agents.planner.submit.alignment.derivations import aligned_bases, input_groups
from harness.agents.planner.submit.alignment.pins import (
    PROVIDER_ALIGNED,
    SECTOR_AXIS,
    Realignment,
    ScopeRead,
    WindowsUnminted,
    WindowWanted,
    searched_pins,
)
from harness.agents.planner.submit.held import (
    DIFFERENCES,
    Difference,
    derived_slot,
    held_prices,
    resolve_intent,
    rows_left,
    slot_code_writes,
    unit_fixed_with_more,
    units_the_user_holds,
    unmade_prices_citations,
    whole_slot,
    without_held_unit_citations,
    without_user_prices,
)
from harness.agents.planner.submit.pins import (
    ask_list,
    breakdowns_to_keep,
    canonical_pins,
    entity_refs,
    left_out_unasked,
    owed_asks,
    pinned_sources,
    repinned_decisions,
    sets_read_whole,
    sides_held,
    statement,
    unrecordable,
    unwindowed_pins,
    unwindowed_slots,
    with_breakdown_declines,
)
from harness.cards.plan_card.display import plan_words
from harness.cards.plan_card.sentence_tables import PlanWords
from harness.cards.records.search import refusals_in_force, settled_by_readings
from harness.cards.records.text import SearchReading
from harness.pipeline.evidence.entities import open_axes_for
from harness.pipeline.prices import (
    Parts,
    absorbed,
    absorbed_rows,
    base_year_refusal,
    part_readings,
    prices_decisions,
    unread_measures,
    whole_unit_slots,
)
from harness.pipeline.results import Action, Outcome, ProblemCode, ok, problem
from harness.pipeline.stated_scope import StatedScopeRecord, stated_scope_record, turn_licence
from harness.pipeline.translation.discovery.log import load_log
from harness.pipeline.translation.discovery.pins import narrowed_pin
from harness.pipeline.translation.referral import USER_DECIDES, Referral, load_referral
from harness.plan.checks.references import (
    AnswerMode,
    AskRoleDroppedError,
    AsksUnaccountedError,
    DecisionsUncitedError,
    ShareWholeUnstatedError,
    WholeIsItsMemberError,
    WholeSum,
)
from harness.plan.model.asks import AskBreakdown
from harness.plan.model.decisions import (
    MAX_DECISION_OPTIONS,
    MAX_DECISION_RATIONALE_CHARS,
    MAX_OPTION_CHARS,
    Decision,
    DecisionDraft,
    DecisionFixes,
    DecisionScope,
    FixDisagreement,
    ResolvedBy,
    ScopeOptionState,
    ScopeWords,
    UnreadablePickError,
    bound_fixes,
    content_digest,
    fix_disagreements,
    fixes_changes,
    is_code_written,
    is_scope_choice,
    is_search_pin,
    pin_slot_moves,
    read_fixes,
    scope_choice_slot,
    search_pin_slot,
    settle_decisions,
)
from harness.plan.model.keys import roles_apart
from harness.plan.model.plan import (
    DecisionPick,
    Plan,
    answering_results,
    authored,
    check_asks_keep_their_parties,
    check_shares_state_their_whole,
    check_wholes_span_their_totals,
    frame_shapes,
    licensed_include,
    period_licences_held,
    plan_origins,
    ranks_among_settled,
    repinned,
    split_of,
)
from harness.plan.model.requirements import (
    MAX_DECLINES,
    MAX_PLAN_ASKS,
    MAX_PLAN_DECISIONS,
    MAX_PLAN_REQUIREMENTS,
    AlignedInput,
    AskAnswer,
    DatasetRequirement,
    Decline,
    EvidenceRequirement,
    FirstYear,
    QuotientRequirement,
    UnsupportedOperation,
    UnsupportedPlanError,
    YearsApartError,
    aligned_entry,
    answer_mode_of,
    check_acyclic,
    check_references,
    inputs_of,
    members_beneath,
    named_party_reads,
    open_window,
    opened_role,
    party_totals_split,
    read_across_parties,
    requirement_digest,
    requirement_readings,
    requirement_roots,
    requirements_over,
    stated_coverage_fault,
    unaligned_requirement,
    with_whole_sums,
)
from harness.plan.model.text import cut_user_text
from harness.plan.search.alternatives import (
    SWITCHED,
    AxisAlternatives,
    DatasetWhole,
    HeldScope,
    ScopeAlternative,
    answered_part,
    held_scope,
    measure_named_by_words,
)
from harness.plan.search.answer import role_column
from harness.plan.search.families import (
    PARTY_TOTALS_LEFT_OUT,
    keeps_party_totals,
    stat_var_reading_of,
)
from harness.plan.search.groups import (
    WHOLE_COLUMNS,
)
from harness.plan.search.scope_choices import (
    PROVIDER_AXIS,
    PROVIDER_OPTION_LABELS,
    block_dataset,
    option_axis,
    planner_axes,
)
from harness.plan.shapes.rules import PLACE_PHRASE
from harness.plan.state.held_plan import load_plan
from harness.plan.state.plan_slots import (
    ALIGNMENTS_SLOT,
    AMENDMENT_ENTRY_SLOT,
    ASK_BREAKDOWNS_SLOT,
    ASKS_ACROSS_YEARS_SLOT,
    ASKS_SLOT,
    FULL_HISTORIES_SLOT,
    LATEST_WINDOW,
    MINTED_WINDOWS_SLOT,
    PIN_SOURCES_SLOT,
    PLAN_ROUNDS_SLOT,
    SPEC_SEARCHED_SLOT,
    WINDOWED_PINS_SLOT,
    YEARS_APART_REASON,
    AlignedPin,
    CompileKey,
    FullHistory,
    MintedWindow,
    PinSource,
    PinVerdict,
    RecordedDefinition,
    WindowedPin,
    aligned_input,
    aligned_pins,
    answer_full_history,
    dataset_window,
    full_history,
    identity_on_record,
    identity_or_refusal,
    load_refused_specs,
    period_window,
)
from harness.plan.state.slot import SessionState
from harness.plan.state.standing import compile_warnings, held_sources, include_block
from harness.plan.terms.parties import (
    COUNTRY,
    PARTY_ROLES,
    BreakdownWord,
    Party,
    across_party,
    flow_side,
    party_role,
)
from harness.plan.terms.records import (
    MAX_IDENTIFIER_CHARS,
    Identifier,
    OpenPeriodFault,
    RequirementRefusedError,
    RollingIssue,
    RollingPlanError,
    SideReadWholeError,
    StatVarReading,
    Year,
)
from harness.plan.terms.workflow import SelectedSource
from harness.plan.texts import ASK_USER_NAME, PLANNER_ASK
from harness.turn.slots.keys import CONVERSATION_IDS_SLOT
from harness.turn.slots.searches import conversation_readings
from harness.turn.slots.units import compiled_counts, definitions_on_record

logger = logging.getLogger(__name__)


class PartyTotalsKept(Exception):  # noqa: N818 -- a refusal of the plan, not a fault
    """A rank or an aggregate reads a pin that keeps its open roles' group totals, and dfo-apis has
    no copy without them. `kept` names each such copy and why there is none.
    """

    def __init__(self, kept: Sequence[MintedWindow], requirement_ids: Sequence[str]) -> None:
        super().__init__(kept, requirement_ids)
        self.kept = tuple(kept)
        self.requirement_ids = tuple(requirement_ids)


class SideNotOpened(Exception):  # noqa: N818 -- a refusal of the plan, not a fault
    """A step reads member by member a side its pin's definition does not open, and dfo-apis has no
    copy that opens it. `closed` gives each such answer by the requirement pinning the dataset.
    """

    def __init__(self, closed: Mapping[str, MintedWindow]) -> None:
        super().__init__(closed)
        self.closed = dict(closed)


@dataclass(frozen=True)
class Proposal:
    """What one proposal states. The lists are as the caller received them, unvalidated."""

    question: str | None = None
    answer_mode: AnswerMode | None = None
    decisions: Sequence[Any] = ()
    evidence_requirements: Sequence[Any] = ()
    removed_decisions: Sequence[Any] = ()
    removed_evidence_requirements: Sequence[Any] = ()
    declined: Sequence[Any] = ()
    answered: Sequence[Any] = ()
    removed_asks: Sequence[Any] = ()
    across_years: Sequence[Any] = ()
    amends_version: int | None = None


# The model corrects the first few before it proposes again.
_MAX_REPORTED_ERRORS = 10


PROPOSE_PLAN = Proposer(call="propose_plan")


def submit(
    view: SessionView,
    proposal: Proposal,
    *,
    proposer: Proposer,
) -> dict[str, object]:
    """Check `proposal` against `view` and record it. A refusal records no plan."""
    admitted = admit(view, proposal, proposer=proposer)
    if not isinstance(admitted, Admission):
        return admitted
    view.record_admission(admitted)
    plan = admitted.plan
    # Only what the model cannot read off its call: translation reads the plan from session state.
    return ok(
        status=plan.status.value,
        version=plan.version,
        previous_version=plan.previous_version,
        question=plan.question,
    )


def admit(  # noqa: PLR0911 -- one return per stage of the chain that can refuse
    view: SessionView,
    proposal: Proposal,
    *,
    proposer: Proposer,
) -> Admission | dict[str, object]:
    """The plan to record, or the refusal that stops the chain.

    `across_years` counts only in an entry the user's amendment opened, the one place the planner
    reads the user's words. Besides the reads' answers, only an `unsupported` answer and the asks of
    a `PERIOD_REDUCTION_UNSTATED` refusal are written.
    """
    try:
        # The lists are raw dicts, or no list at all. Validating here turns a fault into a problem
        # the model can retry.
        patch = _Patch.model_validate(
            {
                "decisions": proposal.decisions,
                "evidence_requirements": proposal.evidence_requirements,
                "removed_decisions": proposal.removed_decisions,
                "removed_evidence_requirements": proposal.removed_evidence_requirements,
                "declined": proposal.declined,
                "answered": proposal.answered,
                "removed_asks": proposal.removed_asks,
                "across_years": proposal.across_years,
            }
        )
    except ValidationError as exc:
        # Validation has refused these, so they may have any shape.
        stated = raw if isinstance(raw := proposal.evidence_requirements, list) else []
        readings = SourceReadings.of_shown(held_sources(view.state))
        intent = _intent(view, proposal)
        amended = intent[0] if not isinstance(intent, dict) else None
        return base_year_refusal(
            exc,
            stated,
            choices=held_prices(
                view,
                statement(
                    amended,
                    to_origin={
                        copy.spec_id: copy.windowed_from
                        for copy in WINDOWED_PINS_SLOT.read(view.state).values()
                    },
                    alignments=ALIGNMENTS_SLOT.read(view.state),
                )
                if amended is not None
                else None,
            ),
            parts=Parts.of_shown(
                PIN_SOURCES_SLOT.read(view.state),
                readings.get,
                readings.block,
                pinned=[
                    pin
                    for requirement in stated
                    if isinstance(requirement, dict)
                    and isinstance(pin := requirement.get("source_spec_id"), str)
                ],
                definitions=definitions_on_record(view.state),
                compiled=compiled_counts(view.state),
            ),
            propose=proposer.call,
        ) or _invalid_data(exc, proposer)
    in_amendment_entry = AMENDMENT_ENTRY_SLOT.read(view.state)
    question = proposal.question
    answer_mode = proposal.answer_mode
    removed_evidence_requirements = patch.removed_evidence_requirements
    existing = load_plan(view.state)
    referral = _authored_referral(view, existing)
    resolved = _intent(view, proposal)
    if isinstance(resolved, dict):
        return resolved
    previous, rounds = resolved
    held_copies = WINDOWED_PINS_SLOT.read(view.state)
    minted_windows = MINTED_WINDOWS_SLOT.read(view.state)
    to_origin = {copy.spec_id: copy.windowed_from for copy in held_copies.values()}
    # Alignments belong to the plan this call amends. A fresh plan states its pins anew.
    held_alignments = ALIGNMENTS_SLOT.read(view.state) if previous is not None else {}
    # A pin naming an id from before the conversation's conversion names the `/v2` dataset it
    # became.
    aliased, history_only = canonical_pins(
        patch.evidence_requirements, CONVERSATION_IDS_SLOT.read(view.state)
    )
    if history_only is not None:
        return history_only
    patch = _moved_patch(_moved_patch(patch, aliased), to_origin)
    removed_decisions = patch.removed_decisions
    drafts = without_user_prices(patch.decisions)
    evidence_requirements = [
        unaligned_requirement(requirement, held_alignments)
        for requirement in patch.evidence_requirements
    ]
    if previous is not None:
        previous = statement(previous, to_origin=to_origin, alignments=held_alignments)
    pins = PIN_SOURCES_SLOT.read(view.state)
    on_record = held_sources(view.state)
    sources = SourceReadings.of_shown(on_record)
    measures = measure_choices(
        pins,
        compiled=previous.workflow.sources if previous is not None and previous.workflow else (),
        offered=chain.from_iterable(referral.offered().values()) if referral else (),
        sources=sources,
    )
    user_settled = _user_settled_measures(measures, view, pins)
    evidence_requirements = _stated_source_given_way(evidence_requirements, referral, view)
    written = _requirements_after(previous, evidence_requirements, removed_evidence_requirements)
    try:
        # Every stage below walks what each requirement reads, which a cycle would never end.
        check_acyclic({requirement.id: requirement for requirement in written})
    except ValueError as exc:
        return _invalid_data(exc, proposer)
    # A rank stating no `among` takes the one its input admits, before any decision reads it. A
    # whole history is read from its first year on record, as the plan will read it.
    evidence_requirements = ranks_among_settled(
        evidence_requirements,
        graph=written,
        first_years=_first_years_on_record(
            written, shown=on_record, read=FULL_HISTORIES_SLOT.read(view.state)
        ),
    )
    written = _requirements_after(previous, evidence_requirements, removed_evidence_requirements)
    # These refusals do not depend on alignment, so they come before its Search reads. A pending
    # referral outranks an overridden user decision, since answering it may change the patch.
    #
    # A pick on the plan card is no word of the user's: the rest of the card stays as the planner
    # wrote it, checked before admission derives anything.
    try:
        pick = view.decision_pick()
    except UnreadablePickError:
        return problem(
            ProblemCode.USER_PICK_NOT_HELD,
            "The option the user picked on the plan card cannot be read, so no plan can be "
            "recorded for it in this entry; the user has to pick it again.",
            outcome=Outcome.REFUSED,
        )
    user_spoke = pick is None and (previous is None or view.user_spoke_since(previous.version))
    refused = refused_in_force(view.state, conversation_readings(view.state))
    patch = _across_years_read(patch, in_amendment_entry=in_amendment_entry)
    blocked = (
        _removed_asks_refused(patch, previous, view)
        or _refused_spec_pinned(written, refused)
        or _referral_unanswered(existing, referral, view)
        or _draft_unreferenced(
            patch,
            written if previous is not None else evidence_requirements,
            previous=previous,
            user_spoke=user_spoke,
            proposer=proposer,
        )
        or (
            _outside_pick(
                pick,
                _decisions_after(
                    previous,
                    settle_decisions(drafts, written),
                    removed=removed_decisions,
                ),
                written,
                proposer,
            )
            if pick is not None
            else None
        )
    )
    if blocked is not None:
        return blocked
    record = stated_scope_record(view.state)
    words = _scope_words(record, previous)
    realigned = aligned_bases(
        written,
        evidence_requirements,
        shown=on_record,
        sources=sources,
        aligned=aligned_pins(view.state),
        searched=searched_pins(view.state),
        pick=pick,
        words=words,
        view=view,
        proposer=proposer,
    )
    if isinstance(realigned, dict):
        return realigned
    evidence_requirements, targets, records = realigned
    # A carried input is restated too, so its decisions are derived on the pin it states.
    own = {requirement.id for requirement in evidence_requirements}
    evidence_requirements = [
        *evidence_requirements,
        *(r for r in written if r.id in held_alignments and r.id not in own),
    ]
    # Moved requirements are pinned to their compiles once every decision is derived.
    aligned_after = _requirements_after(
        previous, evidence_requirements, removed_evidence_requirements
    )
    wholes = {rid: pin for rid, pin in targets.items() if pin.whole_axis is not None}
    moved = {rid: pin for rid, pin in targets.items() if pin.whole_axis is None}
    sums = _whole_sums(wholes, aligned_after)
    settled, evidence_requirements = _without_replaced_whole_decisions(
        settle_decisions(drafts, aligned_after),
        evidence_requirements,
        carried=previous.decisions if previous is not None else (),
        after=aligned_after,
        wholes=wholes.keys(),
    )
    settled, evidence_requirements = _measure_decisions(
        settled,
        evidence_requirements,
        previous=previous,
        measures=measures,
        user_settled=user_settled,
    )
    scopes = scope_choice_decisions(on_record)
    settled, evidence_requirements = _scope_decisions(
        settled,
        evidence_requirements,
        previous=previous,
        scopes=scopes,
        wholes=_whole_decisions(wholes, aligned_after, shown=on_record),
        moved=moved,
        lines={
            requirement_id: line
            for requirement_id, record in records.items()
            if (line := _provider_line(record)) is not None
        },
        unpublished={
            requirement_id: caveat
            for requirement_id, record in records.items()
            if (caveat := _unpublished_caveat(record)) is not None
        },
        recorded=records.keys(),
        calculations=_difference_decisions(
            aligned_after,
            sources=sources,
            moved_to={rid: pin.spec_id for rid, pin in targets.items()},
            plan_decisions=_decisions_after(previous, settled, removed=removed_decisions),
            scope_decisions=scopes,
        ),
        removed=removed_decisions,
    )
    requirements_after = _requirements_after(
        previous, evidence_requirements, removed_evidence_requirements
    )
    answers = view.prices_answers()
    chosen = held_prices(view, previous)
    if left := rows_left(view, answers, previous):
        evidence_requirements = without_held_unit_citations(
            requirements_after, evidence_requirements, held=left
        )
        requirements_after = _requirements_after(
            previous, evidence_requirements, removed_evidence_requirements
        )
    shown_parts = Parts.of_shown(
        pins,
        sources.get,
        sources.block,
        pinned=[
            requirement.source_spec_id
            for requirement in requirements_after
            if isinstance(requirement, DatasetRequirement)
            and requirement.source_spec_id is not None
        ],
        definitions=definitions_on_record(view.state),
        compiled=compiled_counts(view.state),
    )
    if unread := unread_measures(chosen, requirements_after, parts=shown_parts):
        # A pin with no definition on record is read before the user's prices are weighed against
        # it.
        return scope_unread_problem(
            [
                ScopeRead(spec_id=item.pin, requirement_id=item.requirement_id, step_id=item.slot)
                for item in unread
            ],
            proposer,
        )
    priced = prices_decisions(
        chosen,
        evidence_requirements,
        requirements_after,
        parts=shown_parts,
        propose=proposer.call,
    )
    if isinstance(priced, dict):
        return priced
    prices, evidence_requirements = priced
    if prices:
        priced_slots = {decision.slot for decision in prices}
        settled = [*(d for d in settled if d.slot not in priced_slots), *prices]
        requirements_after = _requirements_after(
            previous, evidence_requirements, removed_evidence_requirements
        )
    unit_rows = absorbed(
        absorbed_rows(view.state) if previous is not None else {},
        answers.chosen,
        part_readings(chosen, requirements_after, parts=shown_parts),
    )
    unmade = unmade_prices_citations(
        requirements_after, _decisions_after(previous, settled, removed=removed_decisions)
    )
    if unmade:
        evidence_requirements = _without_citations(
            requirements_after, evidence_requirements, slots=unmade
        )
        requirements_after = _requirements_after(
            previous, evidence_requirements, removed_evidence_requirements
        )
    stated_decisions = _decisions_after(previous, settled, removed=removed_decisions)
    held_units = units_the_user_holds(
        requirements_after, stated_decisions, whole_units=whole_unit_slots(chosen)
    )
    if (refusal := unit_fixed_with_more(held_units, stated_decisions, proposer)) is not None:
        return refusal
    if held_units:
        evidence_requirements = without_held_unit_citations(
            requirements_after, evidence_requirements, held=held_units
        )
        requirements_after = _requirements_after(
            previous, evidence_requirements, removed_evidence_requirements
        )
        cited = {slot for requirement in requirements_after for slot in requirement.decision_ids}
        gone = {slot for slots in held_units.values() for slot in slots} - cited
        settled = [decision for decision in settled if decision.slot not in gone]
        if previous is not None and gone:
            previous = previous.model_copy(
                update={"decisions": tuple(d for d in previous.decisions if d.slot not in gone)}
            )
    read = FULL_HISTORIES_SLOT.read(view.state)
    definition_lookup = load_log(view.state).recorded_definition
    settled = [
        *settled,
        *_user_settled_rewrites(
            previous,
            settled,
            requirements_after,
            measures=measures,
            user_settled=user_settled,
        ),
    ]
    contradicted = _contradicted_carried_decisions(
        previous, settled, requirements_after, removed=removed_decisions, user_spoke=user_spoke
    )
    if contradicted:
        evidence_requirements = _without_citations(
            requirements_after,
            evidence_requirements,
            slots=frozenset(c.decision.slot for c in contradicted),
        )
        requirements_after = _requirements_after(
            previous, evidence_requirements, removed_evidence_requirements
        )
    removed_decisions = [
        *removed_decisions,
        *_uncited_carried_decisions(
            previous,
            settled,
            requirements_after,
            removed=removed_decisions,
            user_spoke=user_spoke,
            picked=pick is not None,
        ),
    ]
    decisions_after = _decisions_after(previous, settled, removed=removed_decisions)
    held = (
        _picked_decision(pick, decisions_after, requirements_after, proposer)
        if pick is not None
        else None
    )
    if isinstance(held, dict):
        return held
    blocked = (
        None
        if user_spoke or pick is not None
        else _user_decision_refused(
            previous, settled, requirements_after, removed=removed_decisions
        )
    ) or _shared_decision_contradicted(contradicted, proposer)
    if blocked is not None:
        return blocked
    # Checked once no read is pending that moves the pins: a pin waiting for its copy is checked
    # when the copy is stored.
    pins_checked = functools.partial(
        _measure_fixed_by_pin,
        patch.decisions,
        requirements_after,
        decisions_after,
        measures,
        proposer,
    )
    if held is not None:
        settled = [*(d for d in settled if d.slot != held.slot), held]
    # Last, so a requirement pinning the same compile directly shares none of these decisions.
    entries = {
        requirement.id: aligned_input(requirement, targets[requirement.id])
        for requirement in requirements_after
        if isinstance(requirement, DatasetRequirement)
        and requirement.id in targets
        and requirement.source_spec_id != targets[requirement.id].spec_id
    }
    answered = patch.answered or (previous.answered if previous is not None else ())
    in_code = previous is not None and view.revised_in_code()
    listed = (
        previous.ask_breakdowns
        if previous is not None and in_code
        else ASK_BREAKDOWNS_SLOT.read(view.state)
    )
    breakdowns = breakdowns_to_keep(listed, answered, requirements_after, sources)
    declining = _breakdowns_declined(patch.declined)
    carried = _breakdowns_declined(previous.declined) if previous is not None else set()
    if not in_code:
        # An answer sent with no decline takes a carried one out.
        carried -= {answer.ask for answer in patch.answered} - declining
    whole = sets_read_whole(breakdowns, answered, requirements_after, sources, declined=carried)
    as_stated = requirements_after
    evidence_requirements = _aligned_requirements(evidence_requirements, entries, on_record)
    requirements_after = _aligned_requirements(requirements_after, entries, on_record)
    try:
        if previous is not None:
            plan = previous.amend(
                question=question,
                answer_mode=answer_mode,
                decisions=settled,
                evidence_requirements=evidence_requirements,
                removed_decisions=removed_decisions,
                removed_evidence_requirements=removed_evidence_requirements,
                declined=patch.declined,
                asks=ASKS_SLOT.read(view.state),
                ask_breakdowns=breakdowns,
                asks_across_years=ASKS_ACROSS_YEARS_SLOT.read(view.state),
                answered=patch.answered,
                first_years=_first_years_on_record(requirements_after, shown=on_record, read=read),
                dropped=sorted(set(patch.removed_asks)),
            )
        elif question is None:
            raise ValueError("a first draft states the `question` it answers")
        else:
            plan = Plan(
                question=question,
                answer_mode=answer_mode or answer_mode_of(evidence_requirements),
                decisions=settled,
                evidence_requirements=evidence_requirements,
                declined=patch.declined,
                asks=ASKS_SLOT.read(view.state),
                ask_breakdowns=breakdowns,
                asks_across_years=ASKS_ACROSS_YEARS_SLOT.read(view.state),
                answered=patch.answered,
                first_years=_first_years_on_record(requirements_after, shown=on_record, read=read),
            )
        if sums:
            plan = Plan.model_validate(
                {
                    **plan.model_dump(),
                    "evidence_requirements": with_whole_sums(plan.evidence_requirements, sums),
                    "whole_sums": sums,
                }
            )
        licence = turn_licence(view.state)
        stated = plan.model_copy(
            update={
                "period_licences": period_licences_held(
                    plan, named=patch.across_years, previous=previous
                ),
                "scope_words": words,
                "named_years": licence.named,
                "projection_asked": licence.projection,
            }
        )
        if in_code:
            stated = with_breakdown_declines(stated, whole)
        check_asks_keep_their_parties(stated, read_whole=whole)
        check_shares_state_their_whole(stated, previous=previous)
        check_wholes_span_their_totals(
            stated, refs=entity_refs(view, sources), admitting=True, previous=previous
        )
        split = split_of(stated)
        # Validation checks the copies are the split of `stated` before each pin gets its window.
        materialized = (
            Plan.model_validate(
                {
                    **stated.model_dump(),
                    "evidence_requirements": split.requirements,
                    "rolling_copies": split.copies,
                }
            )
            if split.copies
            else stated
        )
        verdicts = _pin_verdicts(
            materialized,
            shown=pins,
            compiled=aligned_pins(view.state),
            recorded_warnings=compile_warnings(view.state),
            entries=entries,
        )
        plan, copies = _window_pins(
            materialized,
            shown=on_record,
            copies=held_copies,
            minted=minted_windows,
            definition_lookup=definition_lookup,
            narrowed={verdict.requirement_id for verdict in verdicts if verdict.narrowed},
            sources=sources,
        )
        verdicts = _verdicts_on_final_pins(verdicts, plan)
    except WindowsUnminted as exc:
        return windows_unminted(exc.wanted, proposer)
    except PartyTotalsKept as exc:
        return _party_totals_kept(exc, proposer)
    except SideNotOpened as exc:
        return _side_not_opened(exc, proposer)
    except (ValidationError, ValueError) as exc:
        if (fixed := pins_checked()) is not None:
            return fixed
        # A removal naming an item the plan does not state, and a first draft with no `question`,
        # are `ValueError`s too.
        cause = _unsupported_cause(exc)
        if cause is not None:
            outputs = {
                answer.ask: answer.outputs
                for answer in (*(previous.answered if previous else ()), *patch.answered)
            }
            view.record_unsupported(
                cause.operation,
                owed_asks(
                    cause, requirements_after, answered=outputs, asks=ASKS_SLOT.read(view.state)
                ),
            )
        dropping = _role_dropped_cause(exc)
        if dropping is not None:
            dropping = _with_sides_read_whole(
                dropping,
                ASKS_SLOT.read(view.state),
                breakdowns,
                {ask: words for ask, words in whole.items() if ask not in declining | carried},
            )
            held_sides = sides_held(dropping.dropped, breakdowns, answered, as_stated, whole, pins)
            return _ask_role_dropped(dropping, held=held_sides)
        unknown = _first_year_unknown_cause(exc)
        if unknown is not None:
            exc = _first_year_refusal(
                unknown, shown=on_record, read=read, definition_lookup=definition_lookup
            )
        return _invalid_data(exc, proposer)
    blocked = (
        pins_checked()
        or _refused_spec_retrieved(plan, written, refused)
        or unrecordable(
            plan,
            view,
            referral=referral,
            stated=stated,
            statement=statement(stated, to_origin={}, alignments=entries),
            previous=previous,
            proposer=proposer,
            sources=sources,
            whole=whole,
        )
    )
    if blocked is not None:
        return blocked
    # A plan reading no whole history keeps no `first_years`, which would change its
    # `plan_revision`.
    whole = set(split_of(plan).first_years_read)
    plan = plan.model_copy(
        update={
            "first_years": tuple(
                entry for entry in plan.first_years if entry.requirement_id in whole
            )
        }
    )
    return Admission(
        plan=plan,
        rounds=rounds,
        windowed_pins=tuple(copies) if copies or held_copies else None,
        alignments=tuple(entries.values()),
        pin_verdicts=verdicts,
        unit_rows=unit_rows,
    )


def _intent(view: SessionView, proposal: Proposal) -> tuple[Plan | None, int] | dict[str, object]:
    return resolve_intent(
        load_plan(view.state),
        amends_version=proposal.amends_version,
        rounds_so_far=PLAN_ROUNDS_SLOT.read(view.state),
        question=proposal.question,
    )


def _draft_unreferenced(
    patch: _Patch,
    requirements: Sequence[EvidenceRequirement],
    *,
    previous: Plan | None,
    user_spoke: bool,
    proposer: Proposer,
) -> dict[str, object] | None:
    """The `INVALID_PLAN` refusal of drafts and requirements that do not name each other once each.

    It runs before any Search read, so it checks only what code cannot change once the pins are
    known. Code may cite, drop or replace a decision under a slot it writes, and a cited one fixing
    the measure. A carried decision left uncited is swept or kept for the user later. Until the user
    speaks again (`user_spoke`), a draft restating a decision of theirs is left to
    `_user_decision_refused`. `Plan` validation refuses whatever this refuses.
    """
    cited = {slot for requirement in requirements for slot in requirement.decision_ids}
    amends = previous is not None
    removed = set(patch.removed_decisions) if amends else set()
    user_held = (
        set()
        if previous is None or user_spoke
        else {d.slot for d in previous.decisions if d.resolved_by is ResolvedBy.USER}
    )
    drafted = [draft.slot for draft in patch.decisions]
    slots = [
        draft.slot
        for draft in patch.decisions
        if not slot_code_writes(draft.slot)
        and not ("measure" in (draft.fixes or ()) and draft.slot in cited)
        and draft.slot not in removed
        and draft.slot not in user_held
    ]
    made = {
        *drafted,
        *(decision.slot for decision in (previous.decisions if previous is not None else ())),
        *(slot for slot in cited if slot_code_writes(slot)),
    }
    try:
        check_references(
            requirements,
            slots=list(dict.fromkeys(slots)) if amends else slots,
            declines=() if amends else [decline.key for decline in patch.declined],
            made=made,
        )
    except ValueError as exc:
        return _invalid_data(exc, proposer)
    return None


class _Patch(BaseModel):
    """The lists one `propose_plan` call states, checked before they reach a `Plan`.

    A `Proposal` carries raw values, and no declaration states a list's
    limits, so the count and shape of each list is enforced here. A
    removal names a slot or an id, so it is held to `Identifier`; each list
    holds no more items than a plan does.
    """

    decisions: Annotated[list[DecisionDraft], Field(max_length=MAX_PLAN_DECISIONS)]
    evidence_requirements: Annotated[
        list[EvidenceRequirement], Field(max_length=MAX_PLAN_REQUIREMENTS)
    ]
    removed_decisions: Annotated[list[Identifier], Field(max_length=MAX_PLAN_DECISIONS)]
    removed_evidence_requirements: Annotated[
        list[Identifier], Field(max_length=MAX_PLAN_REQUIREMENTS)
    ]
    declined: Annotated[list[Decline], Field(max_length=MAX_DECLINES)]
    answered: Annotated[list[AskAnswer], Field(max_length=MAX_PLAN_ASKS)]
    removed_asks: Annotated[list[int], Field(max_length=MAX_PLAN_ASKS)]
    across_years: Annotated[list[Identifier], Field(max_length=MAX_PLAN_REQUIREMENTS)]

    @model_validator(mode="after")
    def _roles_are_party_words(self) -> _Patch:
        """Reject an entity `role` outside `PARTY_ROLES`. A place the measure is about states no
        role.
        """
        refused = []
        for requirement in self.evidence_requirements:
            if not isinstance(requirement, DatasetRequirement):
                continue
            for entity in requirement.entities:
                if entity.role is None or entity.role in PARTY_ROLES:
                    continue
                meant = party_role(entity.role)
                advice = ""
                if meant is not None:
                    advice = f", write {meant!r}"
                elif across_party(entity.role) == "place":
                    advice = f", leave it unset: an axis names such places {PLACE_PHRASE!r}"
                refused.append(f"{requirement.id}/{entity.name}: {entity.role!r}{advice}")
        if refused:
            raise ValueError(
                f"an entity's role is one of {', '.join(PARTY_ROLES)}, or unset for a place "
                f"the measure is about; {'; '.join(refused)}"
            )
        return self

    @model_validator(mode="after")
    def _wholes_state_no_coverage(self) -> _Patch:
        faults = [
            fault
            for requirement in self.evidence_requirements
            if isinstance(requirement, DatasetRequirement)
            and (fault := stated_coverage_fault(requirement))
        ]
        if faults:
            raise ValueError("; ".join(faults))
        return self


_MAX_LOC_ELEMENT_CHARS = 80


def _cut_loc_element(element: str | int) -> str | int:
    return cut_user_text(element, _MAX_LOC_ELEMENT_CHARS) if isinstance(element, str) else element


def _invalid_data(exc: ValueError, proposer: Proposer) -> dict[str, object]:
    """The problem for data a plan's rules refused.

    A `ValidationError` gives each failing field's path, rule and limit. The refused value is left
    out: the response is in the model's next request and in the history of every retry. A location
    can still have the model's text in it, so it is cut. A rule's typed error gets its typed
    problem, and one the system cannot serve answers `unsupported`.

    `exc.errors()` may have a tuple and the raised exception in it, neither of which is JSON, so
    `to_jsonable_python` renders both.
    """
    if isinstance(exc, RollingPlanError):
        return _rolling_refused(exc)
    if not isinstance(exc, ValidationError):
        return _rule_refused(exc, proposer) or problem(
            ProblemCode.INVALID_PLAN,
            f"Invalid plan data: {exc}",
            outcome=Outcome.INVALID_INPUT,
            detail=_refused_requirements(exc) or None,
        )
    cause = _unsupported_cause(exc)
    if cause is not None:
        return unsupported(cause, proposer)
    errors = exc.errors(include_url=False, include_input=False)
    for error in errors:
        refused = _rule_refused(error.get("ctx", {}).get("error"), proposer)
        if refused is not None:
            return refused
    reported = [
        {**error, "loc": tuple(_cut_loc_element(element) for element in error["loc"])}
        for error in errors[:_MAX_REPORTED_ERRORS]
    ]
    lines = [
        f"{'.'.join(map(str, error['loc'])) or 'the plan'}: {error['msg']}" for error in reported
    ]
    if len(errors) > len(reported):
        lines.append(f"and {len(errors) - len(reported)} more")
    named = [
        shown | _refused_requirements(error.get("ctx", {}).get("error"))
        for shown, error in zip(reported, errors, strict=False)
    ]
    return problem(
        ProblemCode.INVALID_PLAN,
        f"Invalid plan data: {'; '.join(lines)}",
        outcome=Outcome.INVALID_INPUT,
        detail={"errors": to_jsonable_python(named, serialize_unknown=True)},
    )


def _refused_requirements(raised: object) -> dict[str, object]:
    """What `raised` says of the requirements it refuses, for a problem's `detail`. Empty for an
    error naming none.
    """
    if not isinstance(raised, RequirementRefusedError):
        return {}
    named: dict[str, object] = {
        "requirement_ids": list(raised.requirement_ids),
        "reason": str(raised),
    }
    if isinstance(raised, SideReadWholeError):
        named |= {"party": raised.party, "dataset_requirement_id": raised.dataset_id}
    return named


def _rule_refused(raised: object, proposer: Proposer) -> dict[str, object] | None:
    match raised:
        case DecisionsUncitedError():
            refused = _decisions_uncited(raised)
        case AsksUnaccountedError():
            refused = _asks_unaccounted(raised, proposer)
        case AskRoleDroppedError():
            refused = _ask_role_dropped(raised)
        case WholeIsItsMemberError():
            refused = _whole_is_its_member(raised)
        case ShareWholeUnstatedError():
            refused = _share_whole_unstated(raised)
        case RollingPlanError():
            refused = _rolling_refused(raised)
        case YearsApartError():
            refused = _years_apart(raised)
        case _:
            refused = None
    return refused


def _decisions_uncited(exc: DecisionsUncitedError) -> dict[str, object]:
    return problem(
        ProblemCode.INVALID_PLAN,
        f"Invalid plan data: {exc}. Cite each on the requirements it fixes, or drop it.",
        outcome=Outcome.INVALID_INPUT,
        detail={"uncited": list(exc.slots)},
    )


def _years_apart(exc: YearsApartError) -> dict[str, object]:
    """The `INVALID_PLAN` problem for a share or quotient over different years."""
    return problem(
        ProblemCode.INVALID_PLAN,
        f"Invalid plan data: {exc}",
        outcome=Outcome.INVALID_INPUT,
        detail={"issue": YEARS_APART_REASON, "requirement_id": exc.requirement_ids[0]},
    )


def _rolling_refused(exc: RollingPlanError) -> dict[str, object]:
    """The `INVALID_PLAN` problem for a rolling period a plan rule refused."""
    detail: dict[str, Any] = {
        "issue": exc.issue.value,
        "requirement_ids": list(exc.requirement_ids),
    }
    if exc.fault is not None:
        detail["fault"] = exc.fault.value
    if exc.spec_id is not None:
        detail["spec_id"] = exc.spec_id
    return problem(
        ProblemCode.INVALID_PLAN,
        f"Invalid plan data: {exc}",
        outcome=Outcome.INVALID_INPUT,
        detail=detail,
    )


def _party_totals_kept(exc: PartyTotalsKept, proposer: Proposer) -> dict[str, object]:
    named = "; ".join(
        f"{requirement_id!r} pins {held.origin}: {held.reason or 'no copy was stored'}"
        for requirement_id, held in zip(exc.requirement_ids, exc.kept, strict=True)
    )
    return problem(
        ProblemCode.PARTY_TOTALS_KEPT,
        "A rank or an aggregate reads these datasets, which hold group totals beside "
        "the parties they total, and no copy without those totals could be made: "
        f"{named}. Pin each to another dataset a search answered, or drop the rank or "
        "aggregate that reads it.",
        outcome=Outcome.REFUSED,
        action=proposer.action(needs=("evidence_requirements",)),
        detail={
            "requirement_id": exc.requirement_ids[0],
            "kept": [
                {
                    "requirement_id": requirement_id,
                    "spec_id": held.origin,
                    "reason": held.reason,
                }
                for requirement_id, held in zip(exc.requirement_ids, exc.kept, strict=True)
            ],
        },
    )


def _side_not_opened(exc: SideNotOpened, proposer: Proposer) -> dict[str, object]:
    closed = [
        {
            "requirement_id": requirement_id,
            "spec_id": held.origin,
            "open_roles": list(held.open_roles),
            "reason": held.reason or "the copy stored does not open them",
        }
        for requirement_id, held in exc.closed.items()
    ]
    named = "; ".join(
        f"{one['requirement_id']!r} pins {one['spec_id']}: {one['reason']}" for one in closed
    )
    return problem(
        ProblemCode.SIDE_NOT_OPENED,
        "A step names members of a side, or needs a row per member of it, that these "
        f"datasets do not list member by member, and no copy listing them could be made: {named}. "
        "Pin each to a dataset a search answered with that side open, or decline the ask.",
        outcome=Outcome.REFUSED,
        action=proposer.action(needs=("evidence_requirements",)),
        detail={"requirement_id": closed[0]["requirement_id"], "closed": closed},
    )


def _unsupported_cause(exc: ValueError) -> UnsupportedPlanError | None:
    if not isinstance(exc, ValidationError):
        return None
    for error in exc.errors(include_url=False, include_input=False):
        cause = error.get("ctx", {}).get("error")
        if isinstance(cause, UnsupportedPlanError):
            return cause
    return None


def _asks_unaccounted(exc: AsksUnaccountedError, proposer: Proposer) -> dict[str, object]:
    return problem(
        ProblemCode.ASKS_UNACCOUNTED,
        f"{exc}. Answer an ask in `answered` with the ids of the requirements whose results "
        "answer it, or, when `declined` permits it, "
        "decline it in `declined` with its number as `ask_ref`; an ask the plan computes in "
        "part takes one "
        "of each. A patch that answers or declines an ask replaces whatever accounted for it "
        "before, so state each once.",
        outcome=Outcome.INVALID_INPUT,
        action=proposer.action(
            {"answered": [{"ask": number} for number in exc.uncovered]},
            needs=("answered.outputs",),
        )
        if exc.uncovered
        else None,
        detail={"uncovered": list(exc.uncovered), "repeated": list(exc.repeated)},
    )


def _breakdowns_declined(declined: Iterable[Decline]) -> set[int]:
    return {
        decline.ask_ref
        for decline in declined
        if decline.code is UnsupportedOperation.BREAKDOWN_NOT_KEPT and decline.ask_ref is not None
    }


def _with_sides_read_whole(
    exc: AskRoleDroppedError,
    asks: Sequence[str],
    breakdowns: Sequence[AskBreakdown],
    whole: Mapping[int, Collection[BreakdownWord]],
) -> AskRoleDroppedError:
    """`exc` naming each side of `whole` too, so one refusal states every side an answer drops."""
    listed = {breakdown.ask: breakdown.by for breakdown in breakdowns}
    dropped = {
        ask: tuple(
            word for word in by if word in exc.dropped.get(ask, ()) or word in whole.get(ask, ())
        )
        for ask, by in listed.items()
        if ask in exc.dropped or ask in whole
    }
    together = {ask: listed[ask] for ask in dropped if len(listed[ask]) > 1}
    return AskRoleDroppedError(asks=asks, dropped=dropped, together=together, lost_at=exc.lost_at)


def _role_dropped_cause(exc: ValueError) -> AskRoleDroppedError | None:
    if isinstance(exc, AskRoleDroppedError):
        return exc
    if not isinstance(exc, ValidationError):
        return None
    causes = (error.get("ctx", {}).get("error") for error in exc.errors(include_url=False))
    return next((cause for cause in causes if isinstance(cause, AskRoleDroppedError)), None)


def _ask_role_dropped(
    exc: AskRoleDroppedError, *, held: Mapping[int, Sequence[str]] = MappingProxyType({})
) -> dict[str, object]:
    """The `ASK_ROLE_DROPPED` problem for a plan whose answer drops a party its ask breaks down by.

    `together` is every party one output has to keep, for an ask that breaks down by several. `held`
    are those a read under the answer can keep, which no decline of the breakdown covers; an ask
    with none may decline it. A dropped `country` is kept by places named with no role, since no
    entity's `role` takes that word.
    """
    words = {word for roles in exc.dropped.values() for word in roles}
    if COUNTRY not in words:
        named_with = "that role"
    elif len(words) == 1:
        named_with = "no role"
    else:
        named_with = f"that role, or no role for {COUNTRY!r},"
    declined = UnsupportedOperation.BREAKDOWN_NOT_KEPT.value
    joint = (
        " The parties an ask lists together are one result: one output keeps them all."
        if exc.together
        else ""
    )
    return problem(
        ProblemCode.ASK_ROLE_DROPPED,
        f"{exc}.{joint} Keep each party to the answer: name its members as `entities` with "
        f"{named_with} when the question names them; otherwise pin a source whose search reading "
        "holds it open and name it in the dataset requirement's `across`. Carry it to the "
        "output, through a rank whose `axis` is that party or no aggregate that sums it away. When "
        "the source this ask's answer pins cannot hold the party open, answer the ask "
        f"with what the plan computes and decline the breakdown in `declined` with code "
        f"{declined!r} and the ask's number as `ask_ref`.",
        outcome=Outcome.INVALID_INPUT,
        detail={
            "dropped": [
                {"ask": number, "by": list(roles)}
                | ({"together": list(exc.together[number])} if number in exc.together else {})
                | ({"held": list(held[number])} if held.get(number) else {})
                | (
                    {"requirement_id": lost.requirement_id, "lost": list(lost.by)}
                    if (lost := exc.lost_at.get(number)) is not None
                    else {}
                )
                for number, roles in exc.dropped.items()
            ]
        },
    )


def _whole_is_its_member(exc: WholeIsItsMemberError) -> dict[str, object]:
    """The `WHOLE_IS_ITS_MEMBER` problem. Keeping the party open always passes the rule."""
    party = exc.party
    return problem(
        ProblemCode.WHOLE_IS_ITS_MEMBER,
        f"{exc}. Keep {party} open in {exc.denominator_id!r}'s `across`, naming no {party} in "
        "its `entities`, so its total spans every one; or name there the group the user "
        f"named as the whole; or, when translation finds no source holding every {party}, "
        f"decline ask {exc.ask} in `declined` with the code its answer names and the ask's "
        "number as `ask_ref`.",
        outcome=Outcome.INVALID_INPUT,
        detail={
            "requirement_id": exc.requirement_id,
            "ask": exc.ask,
            "party": party,
            "denominator_id": exc.denominator_id,
            "named": list(exc.named),
        },
    )


def _share_whole_unstated(exc: ShareWholeUnstatedError) -> dict[str, object]:
    return problem(
        ProblemCode.SHARE_WHOLE_UNSTATED,
        f"{exc}. State them in its `over`: name the side its denominator totals across, "
        "such as donor for one donor's share of the aid every donor gives a recipient, which "
        "holds the denominator to every donor; or none where it totals across no side, as a "
        "sector's share of all aid to one recipient from one donor.",
        outcome=Outcome.INVALID_INPUT,
        detail={"requirement_id": exc.requirement_id, "ask": exc.ask},
    )


def _removed_asks_refused(
    patch: _Patch, previous: Plan | None, view: SessionView
) -> dict[str, object] | None:
    """The `INVALID_PLAN` refusal of a patch's `removed_asks`, or of its answer to a dropped ask, or
    `None`.

    Only the user's amendment of a recorded plan removes an ask, and only their amendment restores
    one, by answering it. A replan cannot put back what the user took out, so elsewhere a patch may
    neither answer nor decline a dropped ask while the asks stay the same.
    """
    accounted = {answer.ask for answer in patch.answered} | {
        decline.ask_ref for decline in patch.declined if decline.ask_ref is not None
    }
    amending = AMENDMENT_ENTRY_SLOT.read(view.state)
    if not amending or previous is None:
        if patch.removed_asks:
            why = (
                "the user amended nothing in this entry"
                if not amending
                else "this entry records no plan to remove them from"
            )
            rest = (
                ": an ask marked (removed by the user) stays removed with nothing naming it, "
                "and every other ask is answered or declined."
                if previous is not None and previous.dropped_asks
                else ", and answer or decline each ask."
            )
            return invalid_plan(
                "`removed_asks` names the asks the user's own amendment of a recorded plan "
                f"removes, and {why}. Leave it empty{rest}"
            )
        restored = sorted(
            accounted & set(previous.dropped_asks)
            if previous is not None and tuple(ASKS_SLOT.read(view.state)) == previous.asks
            else ()
        )
        if restored:
            return invalid_plan(
                f"The user's amendment removed ask {ask_list(restored)} from the plan, and "
                "only their own amendment puts it back. Leave it out of `answered` and "
                "`declined`."
            )
        return None
    both = sorted(accounted & set(patch.removed_asks))
    if both:
        return invalid_plan(
            f"`removed_asks` names ask {ask_list(both)}, and this patch also answers or "
            "declines it. Leave a removed ask out of `answered` and `declined`."
        )
    return None


def refused_in_force(
    state: SessionState, readings: Iterable[Mapping[str, Any] | SearchReading]
) -> frozenset[str]:
    """Every spec_id refused since the entry's first draft that no later search lifted."""
    refused = load_refused_specs(state)
    if not refused:
        return frozenset()
    return refusals_in_force(
        refused,
        itertools.chain(settled_by_readings(readings), SPEC_SEARCHED_SLOT.read(state).items()),
    )


def _refused_spec_pinned(
    requirements: Sequence[EvidenceRequirement], refused: frozenset[str]
) -> dict[str, object] | None:
    """The `SOURCE_REFUSED` refusal of a requirement pinning a spec_id the executor refused, or
    `None`. A pin of one would fail the same way again. `requirements` include carried ones.
    """
    for requirement in requirements:
        if (
            isinstance(requirement, DatasetRequirement)
            and requirement.source_spec_id is not None
            and requirement.source_spec_id in refused
        ):
            return problem(
                ProblemCode.SOURCE_REFUSED,
                f"{requirement.id!r} pins {requirement.source_spec_id!r}, which the executor "
                "refused on an earlier run of this plan. Pin another source the readings "
                "show, or unpin the requirement and change what it asks for.",
                outcome=Outcome.REFUSED,
                detail={
                    "requirement_id": requirement.id,
                    "spec_id": requirement.source_spec_id,
                },
            )
    return None


def _refused_spec_retrieved(
    plan: Plan, written: Sequence[EvidenceRequirement], refused: frozenset[str]
) -> dict[str, object] | None:
    """The `SOURCE_REFUSED` refusal of a pin `plan` retrieves as a spec_id the executor refused, or
    `None`.

    An executor refusal names the recorded pin, which is the stated one moved to its windowed copy
    or its compile. Both moves are pure functions of the stated pin and what the requirement reads,
    so a refused one comes back unless the requirement changes. Search settles an unpinned input's
    words the same way each time too. The refusal names the requirement and pin as the planner
    states them in `written`.
    """
    if not refused:
        return None
    origins = plan_origins(plan)
    stated = {requirement.id: requirement for requirement in written}
    for requirement in plan.evidence_requirements:
        retrieved = (
            requirement.source_spec_id if isinstance(requirement, DatasetRequirement) else None
        )
        if retrieved is None or retrieved not in refused:
            continue
        requirement_id = origins.get(requirement.id, requirement.id)
        own = stated.get(requirement_id)
        pin = own.source_spec_id if isinstance(own, DatasetRequirement) else None
        if pin is None:
            return problem(
                ProblemCode.SOURCE_REFUSED,
                f"{requirement_id!r} states no pin, and Search settles it on a source this "
                f"plan retrieves as {retrieved!r}, which the executor refused on an earlier "
                "run of this plan. Pin another source the readings show, or change what it "
                "asks for.",
                outcome=Outcome.REFUSED,
                detail={"requirement_id": requirement_id, "retrieved": retrieved},
            )
        return problem(
            ProblemCode.SOURCE_REFUSED,
            f"{requirement_id!r} pins {pin!r}, which this plan retrieves over the "
            f"requirement's period and alignment as {retrieved!r}, and the executor refused "
            f"{retrieved!r} on an earlier run of this plan. Change the requirement's period "
            "or what it reads, or pin another source the readings show.",
            outcome=Outcome.REFUSED,
            detail={"requirement_id": requirement_id, "spec_id": pin, "retrieved": retrieved},
        )
    return None


def _referral_unanswered(
    existing: Plan | None, referral: Referral | None, view: SessionView
) -> dict[str, object] | None:
    """The refusal for a proposal over a referral the user has not answered, or `None` to let it
    through.

    A patch replaces a requirement whole and a proposal clears the referral, so a plan over an
    `unsupported_ask` or `requirement_unmeetable` referral would drop what it names. Which node a
    name a sum leaves out means is the user's to say too. Every other kind is the planner's to
    settle. A first draft is never stopped.
    """
    if (
        existing is None
        or referral is None
        or not (referral.kind in USER_DECIDES or left_out_unasked(existing, referral, view))
        or view.answers_since_referral().answered
    ):
        return None
    return problem(
        ProblemCode.REFERRAL_PENDING,
        f"The translator handed requirement `{referral.requirement_id}` back as "
        f"{referral.kind.value}, and the user has said nothing since. Tell them what "
        f"cannot be done and put the choice to them through `{ASK_USER_NAME}` "
        "before proposing again.",
        outcome=Outcome.REFUSED,
        action=Action(call=PLANNER_ASK),
    )


def _stated_source_given_way(
    requirements: Sequence[EvidenceRequirement], referral: Referral | None, view: SessionView
) -> list[EvidenceRequirement]:
    """`requirements`, with the stated `source` dropped from one that pins the source the user
    chose.

    A `source_mismatch` referral hands a requirement back because no source found matches the one it
    states. A pin the user picked answering an ask raised since then names their exact source. The
    stated source left in place would refuse it and refer the plan back again. Any other pin keeps
    the stated source, so the compiler still refuses a source the user neither named nor chose.
    """
    if referral is None or not referral.source_mismatch:
        return list(requirements)
    offered = {candidate.spec_id for candidate in referral.candidates}
    chosen = offered.intersection(view.answers_since_referral().picked)
    return [
        requirement.model_copy(update={"source": None})
        if isinstance(requirement, DatasetRequirement)
        and requirement.id == referral.requirement_id
        and requirement.source_spec_id in chosen
        else requirement
        for requirement in requirements
    ]


def _authored_referral(view: SessionView, recorded: Plan | None) -> Referral | None:
    """The pending referral, naming each requirement by the id the model wrote."""
    referral = load_referral(view.state)
    if (
        referral is None
        or recorded is None
        or not (recorded.rolling_copies or recorded.party_copies or recorded.share_copies)
    ):
        return referral
    return Referral.model_validate(
        authored_answer(referral.model_dump(mode="json"), split_of(recorded))
    )


def _across_years_read(patch: _Patch, *, in_amendment_entry: bool) -> _Patch:
    if in_amendment_entry or not patch.across_years:
        return patch
    return patch.model_copy(update={"across_years": []})


@dataclass(frozen=True)
class MeasureChoice:
    """How a flow is counted: `options` are labels, the one Search elected first."""

    options: tuple[str, ...]
    spec_ids: tuple[str, ...]
    chosen: str


def measure_choices(
    shown: Mapping[str, PinSource],
    *,
    compiled: Sequence[SelectedSource] = (),
    offered: Iterable[SelectedSource] = (),
    sources: SourceReadings | None = None,
) -> dict[str, MeasureChoice]:
    """The measure choice a pin of each spec_id states, for every measure a settled source offers.

    `offered` sources count as settled, since discovery found them. Of `compiled`, `offered` and
    `shown`, a later one overrides an earlier. A source settled only as another count of one takes
    the choice of the source that offered it, since its block names its measure as if Search had
    elected it.

    Labels over `MAX_OPTION_CHARS`, repeated, or past `MAX_DECISION_OPTIONS` are left out, and one
    option is no choice. Price alternatives (axis `unit`) count the flow the same way and offer
    none.
    """
    if sources is None:
        sources = SourceReadings.of_shown(shown)
    elections = {source.spec_id: source.elected_measure for source in (*compiled, *offered)}
    for spec_id, source in shown.items():
        if not source.settled or source.other_count_of:
            continue
        if (read := sources.get(spec_id)) is not None:
            elections[spec_id] = read.elected_measure
    choices: dict[str, MeasureChoice] = {}
    for spec_id, elected in elections.items():
        if elected is None or len(elected.label) > MAX_OPTION_CHARS:
            continue
        labels = {elected.label: spec_id}
        for alternative in elected.other_counts():
            if len(alternative.label) <= MAX_OPTION_CHARS and len(labels) < MAX_DECISION_OPTIONS:
                labels.setdefault(alternative.label, alternative.spec_id)
        if len(labels) < 2:
            continue
        options, spec_ids = tuple(labels), tuple(labels.values())
        choices[spec_id] = MeasureChoice(options=options, spec_ids=spec_ids, chosen=elected.label)
        for label, measure in labels.items():
            # An elected source states its choice, whatever another source offers it as.
            choices.setdefault(
                measure, MeasureChoice(options=options, spec_ids=spec_ids, chosen=label)
            )
    return choices


def _aligned_requirements(
    requirements: Sequence[EvidenceRequirement],
    entries: Mapping[str, AlignedInput],
    on_record: Mapping[str, PinSource],
) -> list[EvidenceRequirement]:
    """`requirements` with each one `entries` names pinned to its compile. The decisions it cites
    stay on the pin it states.
    """
    return [
        repinned(requirement, entry.spec_id, pin_exact_codes(entry.spec_id, on_record))
        if isinstance(requirement, DatasetRequirement)
        and (entry := entries.get(requirement.id)) is not None
        else requirement
        for requirement in requirements
    ]


def _moved_patch(patch: _Patch, to_origin: Mapping[str, str]) -> _Patch:
    """`patch` with every pin `to_origin` names, and every slot code wrote for one, moved to the pin
    it maps to. The planner reads a recorded plan whose pins and slots name windowed copies, and
    the patch applies to the plan as it stated it.
    """
    if not to_origin:
        return patch
    slots = unwindowed_slots(to_origin)
    _, requirements = unwindowed_pins((), patch.evidence_requirements, to_origin, slots=slots)
    return patch.model_copy(
        update={
            "decisions": [
                draft.model_copy(update={"slot": slots.get(draft.slot, draft.slot)})
                for draft in patch.decisions
            ],
            "evidence_requirements": requirements,
            "removed_decisions": [slots.get(slot, slot) for slot in patch.removed_decisions],
        }
    )


def _first_year_on_record(
    pin: str,
    *,
    shown: Mapping[str, PinSource],
    read: Mapping[str, FullHistory | None],
) -> FullHistory | None:
    """What is on record about every year `pin` has: the Search answer, else what `read` has."""
    source = shown.get(pin)
    if source is not None and source.answer is not None:
        history = answer_full_history(source.answer, source.definition)
    else:
        block = source.spec_block(pin) if source is not None else None
        history = full_history(block) if block is not None else None
    if history is None or not _is_year(history.first_year):
        history = read.get(pin)
    return history if history is not None and _is_year(history.first_year) else None


_YEAR = TypeAdapter(Year)


def _is_year(year: int) -> bool:
    try:
        _YEAR.validate_python(year)
    except ValidationError:
        return False
    return True


def _first_years_on_record(
    requirements: Iterable[EvidenceRequirement],
    *,
    shown: Mapping[str, PinSource],
    read: Mapping[str, FullHistory | None],
) -> list[FirstYear]:
    """The first year on record of each pinned requirement stating `period_end_open`, where a frame
    can hold every year. Where Search counted no rows, `get_data` refuses one too large.
    """
    ceiling = data_mcp_settings().max_frame_rows
    years = []
    for requirement in requirements:
        if not isinstance(requirement, DatasetRequirement) or not requirement.period_end_open:
            continue
        pin = requirement.source_spec_id
        history = _first_year_on_record(pin, shown=shown, read=read) if pin is not None else None
        if history is None or (history.rows is not None and history.rows > ceiling):
            continue
        years.append(FirstYear(requirement_id=requirement.id, year=history.first_year))
    return years


def _first_year_unknown_cause(exc: ValueError) -> RollingPlanError | None:
    raised: list[object] = [exc]
    if isinstance(exc, ValidationError):
        raised = [error.get("ctx", {}).get("error") for error in exc.errors(include_url=False)]
    for cause in raised:
        if (
            isinstance(cause, RollingPlanError)
            and cause.fault is OpenPeriodFault.FIRST_YEAR_UNKNOWN
        ):
            return cause
    return None


def _no_source_on_record(
    requirement_id: str, pin: str | None, *, cause: str | None
) -> RollingPlanError:
    """The refusal of a requirement stating `period_end_open` whose pin has no identity on record.

    With `cause`, the pin's definition cannot be put on record, so the refusal asks for fixed years:
    no pin of that dataset can be retrieved with no end year.
    """
    if cause is not None:
        message = (
            f"{requirement_id!r} states `period_end_open`, which retrieves its dataset with "
            f"no end year, and the definition of {pin} cannot be retrieved that way: {cause}. "
            f"State fixed years for {requirement_id!r}: drop `period_end_open` and every "
            "`rolling` reading it"
        )
    else:
        stated = (
            "pin a search result's `spec_id` as its `source_spec_id`"
            if pin is None
            else f"no search recorded a definition of {pin}, and no search result on record "
            "carries one a retrieval can use, so pin a search result's `spec_id`"
        )
        message = (
            f"{requirement_id!r} states `period_end_open`, which takes a dataset on record "
            f"to retrieve with no end year: {stated}, or drop `period_end_open` and every "
            "`rolling` reading it for fixed years"
        )
    return RollingPlanError(
        RollingIssue.NEEDS_OPEN_PERIOD,
        message,
        requirement_ids=[requirement_id],
        fault=OpenPeriodFault.NO_SOURCE_ON_RECORD,
    )


def _first_year_refusal(
    refused: RollingPlanError,
    *,
    shown: Mapping[str, PinSource],
    read: Mapping[str, FullHistory | None],
    definition_lookup: Callable[[str], RecordedDefinition | None] | None,
) -> RollingPlanError:
    """`refused`, a requirement whose dataset has no first year in the plan, restated to match what
    the session read.

    It is `NO_SOURCE_ON_RECORD` for a pin with no identity, and `refused` as it is before the
    dataset was read over no window, which `with_source_reads` answers by reading it. After that it
    is `FIRST_YEAR_READ_FAILED` when the read stated none (`read` has the pin with `None`), or
    `FRAME_TOO_LARGE`.
    """
    (requirement_id,) = refused.requirement_ids
    pin = refused.spec_id
    if pin is None:
        return _no_source_on_record(requirement_id, None, cause=None)
    on_record = identity_or_refusal(pin, shown=shown, definition_lookup=definition_lookup)
    if on_record.definition is None:
        return _no_source_on_record(requirement_id, pin, cause=on_record.reason)
    history = _first_year_on_record(pin, shown=shown, read=read)
    if history is None and pin in read:
        return RollingPlanError(
            RollingIssue.NEEDS_OPEN_PERIOD,
            f"{requirement_id!r} is read from a start that follows the newest data, and "
            f"Search's answer for {pin} over all its years states no first year, so the "
            "retrieval cannot be started there. This is a limit of what was read, not a "
            "fault in the question. Where the window covers several years, state the "
            "start as a fixed year and roll only the end; a window of one year cannot, so "
            "drop `rolling` and `period_end_open` there for fixed years",
            requirement_ids=[requirement_id],
            fault=OpenPeriodFault.FIRST_YEAR_READ_FAILED,
            spec_id=pin,
        )
    if history is None:
        return RollingPlanError(
            RollingIssue.NEEDS_OPEN_PERIOD,
            f"{requirement_id!r} is read from a start that follows the newest data, which "
            f"needs the first year {pin} holds, and no search result over all its years "
            "states one. Where the window covers several years, state the start as a "
            "fixed year and roll only the end; a window of one year cannot, so drop "
            "`rolling` and `period_end_open` there for fixed years",
            requirement_ids=[requirement_id],
            fault=OpenPeriodFault.FIRST_YEAR_UNKNOWN,
            spec_id=pin,
        )
    ceiling = data_mcp_settings().max_frame_rows
    assert history.rows is not None and history.rows > ceiling, history
    return RollingPlanError(
        RollingIssue.FRAME_TOO_LARGE,
        f"{requirement_id!r} is read from a start that follows the newest data, so it "
        f"retrieves every year {pin} holds: {history.rows:,} rows, over the {ceiling:,} "
        "one retrieval may return. Name fewer entities, or, where the window covers "
        "several years, state the start as a fixed year and roll only the end, or "
        "drop `rolling` and `period_end_open` for fixed years",
        requirement_ids=[requirement_id],
    )


def _open_window(
    requirement: DatasetRequirement, *, whole_history: Mapping[str, int]
) -> dict[str, object]:
    """The window with no end year, from the requirement's first year or the dataset's."""
    first_year = whole_history.get(requirement.id)
    if first_year is None:
        return period_window(requirement.period, end_open=True)
    return open_window(first_year)


def first_year_identity(pin: str, state: SessionState) -> Mapping[str, Any] | None:
    recorded = identity_on_record(
        pin,
        shown=held_sources(state),
        definition_lookup=load_log(state).recorded_definition,
    )
    return recorded.identity if recorded is not None else None


def first_year_reads(state: SessionState) -> list[str]:
    """Each dataset on record whose first year `propose_plan` can still read."""
    held = held_sources(state)
    read = FULL_HISTORIES_SLOT.read(state)
    definition_lookup = load_log(state).recorded_definition
    reads = []
    for pin in held:
        if pin in read or _first_year_on_record(pin, shown=held, read=read) is not None:
            continue
        if identity_on_record(pin, shown=held, definition_lookup=definition_lookup) is not None:
            reads.append(pin)
    return reads


def _pin_verdicts(
    plan: Plan,
    *,
    shown: Mapping[str, PinSource],
    compiled: Sequence[AlignedPin],
    recorded_warnings: Mapping[CompileKey, tuple[str, ...]],
    entries: Mapping[str, AlignedInput],
) -> tuple[PinVerdict, ...]:
    """The verdict on each pinned dataset requirement's pin.

    A pin answers a narrower question than the one asked when its compile's recorded warnings say
    so, else the search part it was shown from, else the compiles answered as it. The translator
    reads the verdict recorded with the plan, so the two never disagree.
    """
    return tuple(
        PinVerdict(
            requirement_id=requirement.id,
            spec_id=requirement.source_spec_id,
            narrowed=narrowed_pin(
                requirement.source_spec_id,
                entry=aligned_entry(requirement, entries),
                shown=shown,
                compiled=compiled,
                recorded=recorded_warnings,
            ),
        )
        for requirement in plan.evidence_requirements
        if isinstance(requirement, DatasetRequirement) and requirement.source_spec_id is not None
    )


def _verdicts_on_final_pins(verdicts: Sequence[PinVerdict], plan: Plan) -> tuple[PinVerdict, ...]:
    """`verdicts`, each stamped with the pin its requirement has in `plan`, once pins moved to their
    copies. The translator compares that pin with the requirement's. A party copy takes its
    origin's verdict under its id and pin.
    """
    pinned = {
        requirement.id: requirement.source_spec_id
        for requirement in plan.evidence_requirements
        if isinstance(requirement, DatasetRequirement)
    }
    stamped = [
        verdict.model_copy(
            update={"spec_id": pinned.get(verdict.requirement_id) or verdict.spec_id}
        )
        for verdict in verdicts
    ]
    by_origin = {verdict.requirement_id: verdict for verdict in verdicts}
    stamped.extend(
        origin.model_copy(
            update={
                "requirement_id": copy.copy_id,
                "spec_id": pinned.get(copy.copy_id) or origin.spec_id,
            }
        )
        for copy in plan.party_copies
        if (origin := by_origin.get(copy.origin_id)) is not None
    )
    return tuple(stamped)


def _party_totals_split(
    plan: Plan,
    *,
    shown: Mapping[str, PinSource],
    definition_lookup: Callable[[str], RecordedDefinition | None] | None,
    narrowed: Collection[str],
) -> Plan:
    """`plan` with a copy, for its readers across parties, of each pinned requirement that keeps
    party totals and that a side naming one entity also reads.

    Reading across the parties wants group totals left out, so no member counts twice. The side
    wants the pin, which has the row it names even where that is a group's total. A pin in
    `narrowed` is not copied.
    """
    across = read_across_parties(plan.evidence_requirements)
    named = named_party_reads(plan.evidence_requirements)
    origins: list[str] = []
    for requirement in plan.evidence_requirements:
        if (
            not isinstance(requirement, DatasetRequirement)
            or requirement.id not in across
            or requirement.id not in named
            or requirement.source_spec_id is None
            or requirement.id in narrowed
        ):
            continue
        recorded = identity_or_refusal(
            requirement.source_spec_id, shown=shown, definition_lookup=definition_lookup
        ).definition
        if recorded is not None and keeps_party_totals(recorded.identity):
            origins.append(requirement.id)
    if not origins:
        return plan
    requirements, copies = party_totals_split(plan.evidence_requirements, origins)
    return Plan.model_validate(
        {
            **plan.model_dump(),
            "evidence_requirements": requirements,
            "party_copies": (*plan.party_copies, *copies),
        }
    )


_SIDE_ROLES: Mapping[Party, str] = {"giving": "provider", "receiving": "recipient"}


def _roles_read_apart(
    plan: Plan, *, sources: SourceReadings, narrowed: Collection[str]
) -> dict[str, set[str]]:
    """The `/v2` roles each pin has to have member by member, by pin: of the sides its requirement
    reads whole, over variables fetched summed, that a step names members of or needs a row per
    member of, or that an answer lists.

    A read that is not summed lists every member already. Requirements sharing a pin share its
    roles, so they stay one dataset. One in `narrowed` keeps its pin.
    """
    split = split_of(plan)
    shapes = frame_shapes(plan)
    named = members_beneath(plan.evidence_requirements)
    apart: dict[str, set[str]] = {}
    for step in split.requirements:
        for role in roles_apart(
            step,
            output=shapes[step.id].roles,
            inputs=[shapes[input_id].roles for input_id in inputs_of(step)],
        ):
            if role.role is not None:
                apart.setdefault(role.requirement_id, set()).add(role.role)
    for output in answering_results(authored(plan)):
        for role in shapes[output].roles:
            if role.open and role.role is not None:
                apart.setdefault(role.requirement_id, set()).add(role.role)
    roles: dict[str, set[str]] = {}
    for requirement in plan.evidence_requirements:
        if (
            not isinstance(requirement, DatasetRequirement)
            or requirement.source_spec_id is None
            or requirement.id in narrowed
        ):
            continue
        members = {flow_side(one.role) for one in named.get(requirement.id, ())} - {None}
        words = {
            word
            for word in requirement.across
            if word in apart.get(requirement.id, ()) or across_party(word) in members
        }
        if not words:
            continue
        source = sources.get(requirement.source_spec_id)
        if _fetched_summed(requirement, source):
            roles.setdefault(requirement.source_spec_id, set()).update(
                _side_roles(requirement, words, source)
            )
    return roles


def _fetched_summed(requirement: DatasetRequirement, source: SelectedSource | None) -> bool:
    """Whether `get_data` adds up the variables of the dataset `requirement` pins."""
    if requirement.breakdown is not None:
        return True
    reading = (
        requirement.stat_vars
        if source is None
        else stat_var_reading_of(source, requirement.stat_vars)
    )
    return reading is StatVarReading.SUM


def _side_roles(
    requirement: DatasetRequirement, words: Collection[str], source: SelectedSource | None
) -> set[str]:
    axes = open_axes_for(requirement.across, source.open_entity_axes) if source else ""
    if isinstance(axes, str):
        found = {_SIDE_ROLES.get(party) for word in words if (party := across_party(word))}
    else:
        covered = zip(requirement.across, axes, strict=True)
        found = {word_of(axis.column) for word, axis in covered if word in words}
    return {role for role in _SIDE_ROLES.values() if role in found}


def _open_roles(identity: Mapping[str, Any], named: Collection[str]) -> tuple[str, ...]:
    """The `open_roles` of a copy of `identity` that has each role of `named` member by member."""
    missing = set(named) - set(kept_apart(identity))
    return (*open_roles(identity), *sorted(missing)) if missing else ()


def _window_pins(
    plan: Plan,
    *,
    shown: Mapping[str, PinSource],
    copies: Mapping[str, WindowedPin],
    minted: Mapping[str, MintedWindow],
    definition_lookup: Callable[[str], RecordedDefinition | None] | None,
    narrowed: Collection[str],
    sources: SourceReadings | None = None,
) -> tuple[Plan, list[WindowedPin]]:
    """`plan` with each pin on record moved to dfo-apis' copy over its requirement's period, and the
    copies. A retrieval reads the pinned spec_id as it is, over the years of the search that
    found it. A `narrowed` pin keeps its window.

    Raises:
        RollingPlanError: No identity or copy for a requirement stating `period_end_open`.
        WindowsUnminted: A pin needs a copy `minted` has no answer for; raised before the two below.
        PartyTotalsKept: No copy leaves the group totals out.
        SideNotOpened: No copy opens a side read member by member.
    """
    plan = _party_totals_split(
        plan, shown=shown, definition_lookup=definition_lookup, narrowed=narrowed
    )
    whole_history = split_of(plan).whole_history
    collapsed = read_across_parties(plan.evidence_requirements)
    named_as = {copy.copy_id: copy.origin_id for copy in plan.party_copies}
    wanted: dict[str, WindowWanted] = {}
    pinning: dict[str, str] = {}
    retrieved: dict[str, str] = {}
    minted_copies: dict[str, WindowedPin] = {}
    kept: dict[str, MintedWindow] = {}
    closed: dict[str, MintedWindow] = {}
    read_apart = _roles_read_apart(
        plan, sources=sources or SourceReadings.of_shown(shown), narrowed=narrowed
    )
    for requirement in plan.evidence_requirements:
        if not isinstance(requirement, DatasetRequirement):
            continue
        pin = requirement.source_spec_id
        if pin is None or requirement.id in narrowed:
            continue
        on_record = identity_or_refusal(pin, shown=shown, definition_lookup=definition_lookup)
        recorded = on_record.definition
        if recorded is None:
            if requirement.period_end_open:
                raise _no_source_on_record(requirement.id, pin, cause=on_record.reason)
            # The translator honours the pin's block where it covers the period, and searches
            # otherwise.
            logger.debug(
                "pin not windowed, no identity on record: requirement=%s pin=%s",
                requirement.id,
                pin,
            )
            continue
        include = licensed_include(
            requirement, plan, include_block(pin, blocks=shown, copies=copies)
        )
        if requirement.period_end_open:
            window = _open_window(requirement, whole_history=whole_history)
        elif requirement.period_latest:
            window = dict(LATEST_WINDOW)
        else:
            window = period_window(requirement.period, include=include)
        stated = dataset_window(window)
        identity = recorded.identity
        totals = (
            PARTY_TOTALS_LEFT_OUT
            if requirement.id in collapsed and keeps_party_totals(identity)
            else None
        )
        open_roles = (
            _open_roles(identity, read_apart.get(pin, ())) if is_version_2(identity) else ()
        )
        if (
            is_version_2(identity)
            and same_window(identity, window)
            and totals is None
            and not open_roles
        ):
            pinning[requirement.id] = pin
            retrieved[requirement.id] = pin
            continue
        copy_wanted = WindowWanted(
            spec_id=pin,
            requirement_id=named_as.get(requirement.id, requirement.id),
            window=stated,
            party_totals=totals,
            open_roles=open_roles,
        )
        held = minted.get(copy_wanted.key)
        if held is None:
            wanted.setdefault(copy_wanted.key, copy_wanted)
            continue
        if open_roles and (
            held.windowed is None or _open_roles(held.windowed.identity, read_apart[pin])
        ):
            closed[copy_wanted.requirement_id] = held
            continue
        if held.windowed is None:
            if totals is not None:
                # The pin's versions would rank or sum each group total as a party.
                kept[named_as.get(requirement.id, requirement.id)] = held
                continue
            if requirement.period_end_open:
                raise _no_source_on_record(requirement.id, pin, cause=held.reason)
            logger.debug(
                "pin not windowed, copy refused: requirement=%s pin=%s", requirement.id, pin
            )
            continue
        pinning[requirement.id] = pin
        retrieved[requirement.id] = held.windowed.spec_id
        # A copy that is a dataset on record is recorded as no copy, so no later proposal moves it
        # back to another pin.
        if held.windowed.spec_id not in shown:
            minted_copies.setdefault(held.windowed.spec_id, held.windowed)
    if wanted:
        raise WindowsUnminted(tuple(wanted.values()))
    if closed:
        raise SideNotOpened(closed)
    if kept:
        raise PartyTotalsKept(tuple(kept.values()), tuple(kept))
    targets: dict[str, set[str]] = {}
    for requirement in plan.evidence_requirements:
        if requirement.id not in retrieved:
            continue
        for slot in requirement.decision_ids:
            targets.setdefault(slot, set()).add(retrieved[requirement.id])
    origins = set(pinning.values())
    decision_pins: dict[str, str] = {}
    slots: dict[str, str] = {}
    for decision in plan.decisions:
        pin = decision.fixes.source_spec_id if decision.fixes is not None else None
        # An axis alignment moved for one requirement fixes the pin it states.
        if pin is None or pin not in origins or _moved_for_one(decision):
            continue
        pinned = targets.get(decision.slot, set())
        if len(pinned) == 1 and pinned != {pin}:
            decision_pins[decision.slot] = next(iter(pinned))
            if is_search_pin(decision) or is_scope_choice(decision):
                slots[decision.slot] = pin_slot_moves(pin, decision_pins[decision.slot])[
                    decision.slot
                ]
    held_slots = {decision.slot for decision in plan.decisions} - slots.keys()
    taken = Counter(slots.values())
    for slot, target in list(slots.items()):
        # Two pins of one dataset may move to one copy. Each decision then keeps its pin and slot.
        if target in held_slots or taken[target] > 1:
            del slots[slot]
            del decision_pins[slot]
    requirement_pins = {
        requirement_id: target
        for requirement_id, target in retrieved.items()
        if target != pinning[requirement_id]
    }
    if not requirement_pins and not decision_pins:
        return plan, []
    decisions, requirements = repinned_decisions(
        plan.decisions,
        plan.evidence_requirements,
        decision_pins=decision_pins,
        requirement_pins=requirement_pins,
        slots=slots,
    )
    moved = plan.model_copy(
        update={"decisions": tuple(decisions), "evidence_requirements": tuple(requirements)}
    )
    return Plan.model_validate(moved.model_dump()), list(minted_copies.values())


def _measure_decisions(
    decisions: Sequence[Decision],
    evidence_requirements: Sequence[EvidenceRequirement],
    *,
    previous: Plan | None,
    measures: Mapping[str, MeasureChoice],
    user_settled: Mapping[str, UserChoice] = {},
) -> tuple[list[Decision], list[EvidenceRequirement]]:
    """`decisions` and `evidence_requirements` with the measure decision each pin in `measures`
    states, cited.

    The user settled it when the pin is in `user_settled`, else the planner did. Only this call's
    requirements are examined. A citation of a decision written here for a pin the requirement no
    longer states is dropped, so a re-pin does not have to edit `decision_ids`.
    """
    known = {decision.slot: decision for decision in (previous.decisions if previous else ())}
    known.update({decision.slot: decision for decision in decisions})

    def _uncited_pin(requirement: EvidenceRequirement) -> str | None:
        if not isinstance(requirement, DatasetRequirement):
            return None
        pin = requirement.source_spec_id
        if pin is None or pin not in measures:
            return None
        for slot in requirement.decision_ids:
            cited = known.get(slot)
            if (
                cited is not None
                and cited.fixes is not None
                and cited.fixes.source_spec_id == pin
                and not is_scope_choice(cited)
            ):
                return None
        return pin

    def _stale_citation(requirement: EvidenceRequirement, slot: str) -> bool:
        cited = known.get(slot)
        return (
            isinstance(requirement, DatasetRequirement)
            and cited is not None
            and is_search_pin(cited)
            and cited.fixes is not None
            and cited.fixes.source_spec_id != requirement.source_spec_id
        )

    written: list[Decision] = []
    patched_requirements: list[EvidenceRequirement] = []
    for stated in evidence_requirements:
        kept = tuple(slot for slot in stated.decision_ids if not _stale_citation(stated, slot))
        requirement = (
            stated
            if kept == stated.decision_ids
            else stated.model_copy(update={"decision_ids": kept})
        )
        pin = _uncited_pin(requirement)
        if pin is None:
            patched_requirements.append(requirement)
            continue
        slot = search_pin_slot(pin)
        patched_requirements.append(
            requirement.model_copy(update={"decision_ids": (*requirement.decision_ids, slot)})
        )
        if slot in known:
            continue
        known[slot] = _measure_decision(slot, pin, measures[pin], user=user_settled.get(pin))
        written.append(known[slot])
    return [*decisions, *written], patched_requirements


class UserChoice(StrEnum):
    """How the user chose a measure: `PICKED` answering an ask that offered
    it, `NAMED` in the words of their question
    (`harness.plan.search.alternatives.measure_named_by_words`)."""

    PICKED = "picked"
    NAMED = "named"


def _measure_decision(
    slot: str, pin: str, choice: MeasureChoice, *, user: UserChoice | None
) -> Decision:
    elected = choice.options[0]
    if user is UserChoice.PICKED:
        rationale = f"The user chose {choice.chosen}."
    elif user is UserChoice.NAMED:
        rationale = f"Counted as {choice.chosen}."
    elif choice.chosen == elected:
        rationale = f"Search elected {elected} for this source."
    else:
        rationale = f"Chosen in place of {elected}, the measure search elected."
    return Decision(
        slot=slot,
        description="How the flow is counted.",
        options=choice.options,
        chosen=choice.chosen,
        resolved_by=ResolvedBy.PLANNER_DEFAULT if user is None else ResolvedBy.USER,
        rationale=rationale,
        fixes=DecisionFixes(source_spec_id=pin),
    )


def _user_settled_measures(
    measures: Mapping[str, MeasureChoice], view: SessionView, shown: Mapping[str, PinSource]
) -> dict[str, UserChoice]:
    """The spec_ids of `measures` whose measure the user chose, with how: by picking one in an ask,
    or by the question's words, where the source's `/v2` part says so. A typed answer names no
    spec_id, so its measure stays the planner's. The part of a source settled as another count
    says nothing of the question.
    """
    chosen = dict.fromkeys(view.elected_spec_ids() & measures.keys(), UserChoice.PICKED)
    for spec_id, source in shown.items():
        if spec_id in chosen or spec_id not in measures:
            continue
        if not source.settled or source.other_count_of is not None:
            continue
        part = source.answer or answered_part(source.spec_block(spec_id))
        if part is not None and measure_named_by_words(part):
            chosen[spec_id] = UserChoice.NAMED
    return chosen


def _user_settled_rewrites(
    previous: Plan | None,
    decisions: Sequence[Decision],
    requirements: Sequence[EvidenceRequirement],
    *,
    measures: Mapping[str, MeasureChoice],
    user_settled: Mapping[str, UserChoice],
) -> list[Decision]:
    """Each measure decision `previous` records as the planner's that the user has since settled, as
    theirs. Only one the patched plan cites and this call does not restate is rewritten.
    """
    if previous is None:
        return []
    restated = {decision.slot for decision in decisions}
    cited = {slot for requirement in requirements for slot in requirement.decision_ids}
    rewritten: list[Decision] = []
    for decision in previous.decisions:
        pin = decision.fixes.source_spec_id if decision.fixes is not None else None
        choice = measures.get(pin) if pin is not None else None
        if (
            pin is not None
            and choice is not None
            and (user := user_settled.get(pin)) is not None
            and is_search_pin(decision)
            and decision.resolved_by is ResolvedBy.PLANNER_DEFAULT
            and decision.slot in cited
            and decision.slot not in restated
        ):
            rewritten.append(_measure_decision(decision.slot, pin, choice, user=user))
    return rewritten


_ALIGNED_REASONS: dict[str, str] = {
    "measure_basis": "so that every input of the calculation is on one basis",
    "flow_scope": "so that every input of the calculation counts the same spending",
}

# The plan card hides this reason, since it says only that nobody chose.
SEARCH_DEFAULT_RATIONALE = "Search's default for this question."

_SCOPE_QUESTIONS: dict[str, str] = {
    "sector": "Which sector codes the figures count.",
    "region": "Which places the region's figures count.",
    "measure_basis": "Which basis the figures are measured on.",
    "flow_scope": "Whose spending the figures count.",
}


def scope_choice_decisions(shown: Mapping[str, PinSource]) -> dict[str, tuple[Decision, ...]]:
    """The scope decisions a pin of each spec_id of `shown` states, in Search's order, one for each
    rule axis that states one. An axis the block marks as the planner's is the planner's
    decision.
    """
    decisions: dict[str, tuple[Decision, ...]] = {}
    for spec_id, source in shown.items():
        block = source.spec_block(spec_id)
        held = held_scope(spec_id, block, answer=source.answer)
        if held is None:
            continue
        written = tuple(
            decision
            for axis in held.alternatives.axes
            if (decision := _scope_decision(spec_id, axis, held, planner=planner_axes(block)))
            is not None
        )
        if written:
            decisions[spec_id] = written
    return decisions


_PROVENANCE_OF: Mapping[str, ChoiceProvenance] = {
    "asked": "explicit",
    "carried": "carried",
    "assumed": "default",
}


# The prices a basis label ends in, as in "net disbursements, constant 2024 USD, donor prices".
_LABELLED_PRICES: Final = re.compile(r", (?:current|constant \d{4}) [A-Z]{3}(?:,.*)?$")


def _scope_decision(
    pin: str,
    axis: AxisAlternatives,
    held: HeldScope,
    *,
    planner: Collection[str] = frozenset(),
) -> Decision | None:
    """The decision a pin of `pin` states for `axis`, or `None`.

    It states one when another option can be served at least for some years, or is blocked only by
    another choice, or when alignment moved the axis. Unavailable options are listed, so the card
    can say why each is out of reach. Repeated labels, or ones past a plan limit, state none.

    A choice Search's words settled reads as what the figure is counted as, since the words may be
    the assistant's. That rationale, and one giving the user's choice, leaves out a basis label's
    prices, which those words do not settle.
    """
    active = axis.active
    if active is None or axis.axis not in _SCOPE_QUESTIONS:
        return None
    how = held.settled_by(axis.axis)
    switched = how == SWITCHED
    provenance: ChoiceProvenance = (
        "explicit" if switched else _PROVENANCE_OF.get(str(how), "default")
    )
    by_planner = axis.axis in planner and provenance != "default"
    aligned = by_planner and switched and axis.axis in _ALIGNED_REASONS
    if not (
        aligned
        or any(
            option.status != "unavailable" or option.reason == "conflicts_with"
            for option in axis.options
            if not option.active
        )
    ):
        return None
    theirs = _LABELLED_PRICES.sub("", active.label)
    if aligned:
        rationale = f"Counted as {active.label} {_ALIGNED_REASONS[axis.axis]}."
    elif by_planner:
        rationale = f"The plan's wording of this input asked for {active.label}."
    elif switched:
        rationale = f"The user chose {theirs} on the plan."
    elif provenance == "explicit":
        rationale = f"Counted as {theirs}."
    elif provenance == "carried":
        rationale = f"The user chose {theirs} earlier in the conversation."
    else:
        rationale = SEARCH_DEFAULT_RATIONALE
    try:
        return Decision(
            slot=scope_choice_slot(pin, cast(ScopeAxis, axis.axis)),
            description=_SCOPE_QUESTIONS[axis.axis],
            options=tuple(option.label for option in axis.options),
            chosen=active.label,
            resolved_by=ResolvedBy.PLANNER_DEFAULT
            if by_planner or provenance == "default"
            else ResolvedBy.USER,
            rationale=rationale,
            fixes=DecisionFixes(source_spec_id=pin),
            scope=DecisionScope(
                choice_id=held.choice_id(axis.axis, pin=pin),
                axis=cast(ScopeAxis, axis.axis),
                provenance=provenance,
                options=tuple(
                    ScopeOptionState(
                        option_id=option.id,
                        status=option.status,
                        years=option.years,
                        code=option.reason,
                    )
                    for option in axis.options
                ),
            ),
        )
    except ValidationError as exc:
        logger.warning("scope decision not stated: spec_id=%s axis=%s: %s", pin, axis.axis, exc)
        return None


def _moved_axis_slot(requirement_id: str, axis: str) -> str:
    """The slot of the decision saying alignment moved `requirement_id` on `axis`. A pin's scope
    slot has a spec_id, which starts `spec_`, so the two never meet.
    """
    return derived_slot(f"scope_{axis}_of_", requirement_id)


def _moved_for_one(decision: Decision) -> bool:
    return decision.scope is not None and not is_scope_choice(decision)


def _moved_axis_decisions(
    moved: Mapping[str, AlignedPin], *, lines: Mapping[str, _RowWords] = {}
) -> dict[str, tuple[Decision, ...]]:
    """The decision each input alignment moves states for each axis it moves on, by requirement id.

    It fixes the pin the requirement states, as its other decisions do, under a slot of the
    requirement's. So a requirement pinning the compile directly shares none of these. `lines` are
    the words its provider axis reads.
    """
    decisions: dict[str, tuple[Decision, ...]] = {}
    for requirement_id, pin in moved.items():
        block = pin.block
        axes = {option_axis(option_id) for option_id in pin.option_ids}
        held = held_scope(pin.spec_id, block)
        if held is None:
            continue
        decisions[requirement_id] = tuple(
            _worded(
                decision.model_copy(update={"slot": _moved_axis_slot(requirement_id, axis.axis)}),
                lines.get(requirement_id) if axis.axis == PROVIDER_AXIS else None,
            )
            for axis in held.alternatives.axes
            if axis.axis in axes
            and (decision := _scope_decision(pin.origin, axis, held, planner=planner_axes(block)))
            is not None
        )
    return decisions


def _scope_decisions(
    decisions: Sequence[Decision],
    evidence_requirements: Sequence[EvidenceRequirement],
    *,
    previous: Plan | None,
    scopes: Mapping[str, Sequence[Decision]],
    wholes: Mapping[str, Sequence[Decision]],
    moved: Mapping[str, AlignedPin],
    calculations: Mapping[str, Sequence[Decision]],
    removed: Collection[str],
    lines: Mapping[str, _RowWords] = {},
    unpublished: Mapping[str, Decision] = {},
    recorded: Collection[str] = (),
) -> tuple[list[Decision], list[EvidenceRequirement]]:
    """`decisions` and `evidence_requirements` with the scope decisions each pin states, cited.

    It runs after the model's and the measure decisions, so those come first under
    `MAX_PLAN_DECISIONS`. Past the limit a decision is neither written nor cited. A caveat is always
    written and not counted, as `Plan` counts. The count includes every carried slot that may stay,
    so it never falls short of the plan's.

    Citations of a scope, moved-axis, whole's or calculation's decision that no longer applies are
    dropped. Carried calculations and provider rows are derived again, since an input re-pinned
    under them can change their words. A user's decision stands.
    """
    # Code writes these, so a planner's draft restating one of their slots gives way.
    derived_slots = {
        *(
            derived.slot
            for stated_by in (*wholes.values(), *calculations.values())
            for derived in stated_by
        ),
        *(caveat.slot for caveat in unpublished.values()),
        *(
            _moved_axis_slot(requirement_id, option_axis(option_id))
            for requirement_id, pin in moved.items()
            for option_id in pin.option_ids
        ),
    }
    decisions = [decision for decision in decisions if decision.slot not in derived_slots]
    carried = previous.decisions if previous is not None else ()
    known = {decision.slot: decision for decision in (*carried, *decisions)}
    stated = {decision.slot for decision in decisions}
    restated = {requirement.id for requirement in evidence_requirements}
    # Derived again too, since an input re-pinned under them can change what they say.
    own_count = len(evidence_requirements)
    noted = {*lines, *unpublished, *recorded}
    evidence_requirements = [
        *evidence_requirements,
        *(
            requirement
            for requirement in (previous.evidence_requirements if previous is not None else ())
            if requirement.id not in restated
            and (
                requirement.id in calculations
                or (isinstance(requirement, DatasetRequirement) and requirement.id in noted)
            )
        ),
    ]
    aligned = _moved_axis_decisions(moved, lines=lines)
    # An input alignment leaves on its pin's provider option reads its line on the pin's provider
    # row, which a switch on the card moves. One moved on that axis reads it on its moved row, or
    # nowhere. A pin two such inputs state reads the first one's line.
    scopes = dict(scopes)
    lined: set[str] = set()
    for requirement in evidence_requirements:
        pin = requirement.source_spec_id if isinstance(requirement, DatasetRequirement) else None
        line = lines.get(requirement.id)
        if pin is None or line is None or pin in lined:
            continue
        moved_to = moved.get(requirement.id)
        if moved_to is not None and any(
            option_axis(option_id) == PROVIDER_AXIS for option_id in moved_to.option_ids
        ):
            continue
        lined.add(pin)
        scopes[pin] = tuple(
            _worded(d, line) if d.scope is not None and d.scope.axis == PROVIDER_AXIS else d
            for d in scopes.get(pin, ())
        )

    def moved_axes(requirement: EvidenceRequirement) -> set[str]:
        pin = moved.get(requirement.id)
        return {option_axis(option_id) for option_id in pin.option_ids} if pin else set()

    def stale(requirement: DatasetRequirement, decision: Decision) -> bool:
        if decision.caveat == "scope_unpublished":
            stated_here = unpublished.get(requirement.id)
            return stated_here is None or stated_here.slot != decision.slot
        if decision.scope is not None and not is_scope_choice(decision):
            return decision.slot not in {d.slot for d in aligned.get(requirement.id, ())}
        return (
            (is_scope_choice(decision) or decision.caveat == "derived_whole")
            and decision.fixes is not None
            and (
                decision.fixes.source_spec_id != requirement.source_spec_id
                # A declared whole states no scope row, and only a declared whole states the whole's
                # decision.
                or (decision.caveat == "derived_whole") == (requirement.whole_of is None)
                or (decision.scope is not None and decision.scope.axis in moved_axes(requirement))
            )
        )

    citations = [
        [
            slot
            for slot in requirement.decision_ids
            if (decision := known.get(slot)) is None or not stale(requirement, decision)
        ]
        if isinstance(requirement, DatasetRequirement)
        else [
            slot
            for slot in requirement.decision_ids
            if (decision := known.get(slot)) is None
            or decision.caveat not in _CALCULATION_CAVEATS
            or slot in {derived.slot for derived in calculations.get(requirement.id, ())}
        ]
        for requirement in evidence_requirements
    ]

    def derived_for(requirement: EvidenceRequirement) -> Sequence[Decision]:
        if not isinstance(requirement, DatasetRequirement):
            return calculations.get(requirement.id, ())
        pin = requirement.source_spec_id
        own = scopes.get(pin, ()) if pin is not None and requirement.whole_of is None else ()
        axes = moved_axes(requirement)
        return (
            *(d for d in own if d.scope is None or d.scope.axis not in axes),
            *aligned.get(requirement.id, ()),
            *wholes.get(requirement.id, ()),
            *((unpublished[requirement.id],) if requirement.id in unpublished else ()),
        )

    cited_after = {
        *(slot for cited in citations for slot in cited),
        *(
            slot
            for requirement in (previous.evidence_requirements if previous is not None else ())
            if requirement.id not in restated
            for slot in requirement.decision_ids
        ),
        *(
            derived.slot
            for requirement in evidence_requirements
            for derived in derived_for(requirement)
        ),
    }
    held = stated | {
        decision.slot
        for decision in carried
        if decision.slot not in removed
        and decision.caveat is None
        and (decision.slot in cited_after or decision.resolved_by is not ResolvedBy.PLANNER_DEFAULT)
    }
    written: list[Decision] = []
    patched: list[EvidenceRequirement] = []
    for index, (requirement, cited) in enumerate(
        zip(evidence_requirements, citations, strict=True)
    ):
        for derived in derived_for(requirement):
            standing = known.get(derived.slot)
            if standing is None:
                if derived.caveat is None:
                    if len(held) >= MAX_PLAN_DECISIONS:
                        continue
                    held.add(derived.slot)
                known[derived.slot] = derived
                written.append(derived)
            elif (
                standing != derived
                and standing.resolved_by is ResolvedBy.PLANNER_DEFAULT
                and derived.slot not in stated
            ):
                known[derived.slot] = derived
                written.append(derived)
            if derived.slot not in cited:
                cited.append(derived.slot)
        if tuple(cited) != requirement.decision_ids:
            patched.append(requirement.model_copy(update={"decision_ids": tuple(cited)}))
        elif index < own_count:
            patched.append(requirement)
    return [*decisions, *written], patched


def _scope_words(record: StatedScopeRecord | None, previous: Plan | None) -> ScopeWords | None:
    """The provider options the user's words name: this turn's where they name one or ask for a
    total, else those of the plan this call amends. `None` where no words were read at all.
    """
    turn = record.readings.get(record.words) if record is not None else None
    held = previous.scope_words if previous is not None else None
    if turn is None:
        return held
    if not turn.mentions and not turn.total and held is not None:
        return held
    stated = turn.stated
    return ScopeWords(
        mentions=turn.mentions,
        summing=stated.option_id if stated is not None and stated.sums_providers else None,
        total=turn.total,
    )


class _RowWords(NamedTuple):
    text: str
    line: bool


def _provider_line(record: ProviderRecord) -> _RowWords | None:
    """The words `record`'s provider row reads in place of its scope decision's sentence, or `None`.

    A row the user settled reads their choice. An option the words name and the dataset does not
    publish is stated with no offer to change it, since the card cannot switch to it. With no words
    read, a declaration moved onto its option keeps the planner's sentence.
    """
    if record.settled in ("switched", "chosen"):
        return None
    basis = record.basis
    counted = _option_label(basis, record.counted)
    parts: list[str] = []
    if record.unpublished:
        parts.append(
            f"Your words name {_option_label(basis, record.unpublished[0])}, which this "
            f"dataset does not publish; this figure is counted as {counted}."
        )
    if record.declared is not None and record.words == "not_named" and not record.unpublished:
        parts.append(
            f"Counted as {counted}, which your words do not name; the planner chose it. "
            "Change it here if you did not mean it."
        )
    elif record.declared is None and record.offered:
        parts.append(
            f"Your words name {_option_label(basis, record.offered[0])}, and no figure in "
            f"this plan is counted that way; this one is counted as {counted}. Change it "
            "here if you meant it."
        )
    if parts:
        return _RowWords(" ".join(parts), line=True)
    if record.declared is not None and record.words == "named" and record.counted != basis.active:
        return _RowWords(f"The user's question asked for {counted}.", line=False)
    if (
        record.declared is not None
        and record.words == "not_read"
        and record.counted != basis.active
        and not record.combined
    ):
        return _RowWords(f"The plan's wording of this input asked for {counted}.", line=False)
    return None


def _unpublished_caveat(record: ProviderRecord) -> Decision | None:
    """The caveat where the user's words name a provider option the dataset does not publish."""
    if not record.unpublished or record.settled in ("switched", "chosen"):
        return None
    basis = record.basis
    named = _option_label(basis, record.unpublished[0])
    counted = _option_label(basis, record.counted)
    try:
        return Decision(
            slot=derived_slot("scope_unpublished_of_", basis.requirement_id),
            description=_SCOPE_QUESTIONS[PROVIDER_AXIS],
            options=(counted, named),
            chosen=counted,
            resolved_by=ResolvedBy.PLANNER_DEFAULT,
            rationale=(
                f"The user's words ask for {named}, which the dataset does not publish for "
                f"this figure; it is counted as {counted}."
            ),
            caveat="scope_unpublished",
        )
    except ValidationError as exc:
        logger.warning("unpublished scope not noted: %s: %s", basis.requirement_id, exc)
        return None


def _worded(decision: Decision, words: _RowWords | None) -> Decision:
    if words is None or decision.scope is None:
        return decision
    return decision.model_copy(
        update={
            "rationale": words.text,
            "scope": decision.scope.model_copy(update={"line": words.line}),
        }
    )


def _option_label(basis: InputBasis, option_id: str) -> str:
    return PROVIDER_OPTION_LABELS.get(option_id) or basis.label(option_id)


def stated_compile_unanswered(
    realignment: Realignment, *, shown: Mapping[str, PinSource], cause: str
) -> dict[str, object]:
    """The `SURFACE_UNAVAILABLE` refusal for a stated option Search did not compile yet."""
    (option_id,) = [o for o in realignment.option_ids if option_axis(o) == PROVIDER_AXIS]
    label = _provider_label(realignment.spec_id, option_id, shown=shown)
    return problem(
        ProblemCode.SURFACE_UNAVAILABLE,
        f"Search did not compile {realignment.spec_id}, which {realignment.requirement_id!r} "
        f"pins, counted as {label}, which it declares. The plan is sound "
        "and nothing was recorded; propose it again.",
        outcome=Outcome.REFUSED,
        detail={"basis": realignment.detail(), "cause": cause},
    )


def stated_alone_unanswered(
    realignment: Realignment, *, option_id: str, shown: Mapping[str, PinSource], cause: str
) -> dict[str, object]:
    """The `SURFACE_UNAVAILABLE` refusal for `option_id` alone, once Search refused all options
    together.
    """
    label = _provider_label(realignment.spec_id, option_id, shown=shown)
    return problem(
        ProblemCode.SURFACE_UNAVAILABLE,
        f"Search did not compile {realignment.spec_id}, which {realignment.requirement_id!r} "
        f"pins, counted as {label} alone, which it declares. Nothing was "
        "recorded; propose the plan again.",
        outcome=Outcome.REFUSED,
        detail={
            "basis": {**realignment.detail(), "option_ids": [option_id]},
            "cause": cause,
        },
    )


def _provider_label(pin: str, option_id: str, *, shown: Mapping[str, PinSource]) -> str:
    origin = origin_of(pin, SourceReadings.of_shown(shown))
    held = origin.axes.get(PROVIDER_AXIS) if origin is not None else None
    return held.label(option_id) if held is not None else option_id


def _whole_sums(
    wholes: Mapping[str, AlignedPin], requirements: Sequence[EvidenceRequirement]
) -> tuple[WholeSum, ...]:
    """The aggregate each compiled whole takes over the side it opens, in plan order.

    Only a whole left open to be summed over its members takes one. A side bound to one published
    total is read as it is. The compiler checks the same axes on the whole's source, and refers the
    whole back where they disagree.
    """
    by_id = {requirement.id: requirement for requirement in requirements}
    taken = set(by_id)
    sums: list[WholeSum] = []
    for requirement in requirements:
        pin = wholes.get(requirement.id)
        if pin is None or not isinstance(requirement, DatasetRequirement):
            continue
        if requirement.whole_of is None:
            continue
        part = by_id.get(requirement.whole_of.part)
        if not isinstance(part, DatasetRequirement):
            continue
        if opened_role(requirement, part) is None:
            continue
        if pin.whole is None or pin.whole.kind != SUM_OF_MEMBERS:
            continue
        stem = requirement.id[: MAX_IDENTIFIER_CHARS - len("_sum_99")]
        sum_id = next(
            candidate
            for candidate in itertools.chain(
                (f"{stem}_sum",), (f"{stem}_sum_{n}" for n in itertools.count(2))
            )
            if candidate not in taken
        )
        taken.add(sum_id)
        sums.append(WholeSum(whole_id=requirement.id, sum_id=sum_id))
    return tuple(sums)


def _without_replaced_whole_decisions(
    decisions: Sequence[Decision],
    evidence_requirements: Sequence[EvidenceRequirement],
    *,
    carried: Sequence[Decision],
    after: Sequence[EvidenceRequirement],
    wholes: Collection[str],
) -> tuple[list[Decision], list[EvidenceRequirement]]:
    """`decisions` and `evidence_requirements` less each planner decision fixing the measure that
    only `wholes` cite, and its citations.

    Such a decision chose the dataset of a total now compiled from its part's dataset, so it can be
    false of the plan. Scope decisions, a user's, and one another requirement cites stay. Citations
    are read over `after`, so carried requirements count. The candidates include `carried` ones.
    """
    citers: dict[str, set[str]] = {}
    for requirement in after:
        for slot in requirement.decision_ids:
            citers.setdefault(slot, set()).add(requirement.id)
    restated = {decision.slot for decision in decisions}
    replaced = {
        decision.slot
        for decision in [
            *decisions,
            *(decision for decision in carried if decision.slot not in restated),
        ]
        if decision.resolved_by is ResolvedBy.PLANNER_DEFAULT
        and decision.fixes is not None
        and decision.fixes.measure is not None
        and not (is_scope_choice(decision) or is_search_pin(decision))
        and decision.caveat != "derived_whole"
        and citers.get(decision.slot)
        and citers[decision.slot] <= set(wholes)
    }
    if not replaced:
        return list(decisions), list(evidence_requirements)
    return [decision for decision in decisions if decision.slot not in replaced], [
        requirement.model_copy(
            update={
                "decision_ids": tuple(
                    slot for slot in requirement.decision_ids if slot not in replaced
                )
            }
        )
        if replaced & set(requirement.decision_ids)
        else requirement
        for requirement in evidence_requirements
    ]


def _whole_decisions(
    wholes: Mapping[str, AlignedPin],
    requirements: Sequence[EvidenceRequirement],
    *,
    shown: Mapping[str, PinSource],
) -> dict[str, tuple[Decision, ...]]:
    """The caveat each whole compiled from its part states, by the whole's requirement id.

    It says what the calculation divides by and what both sides count alike, with the part's dataset
    title where that fits. The part is the pin the whole was compiled from, which alignment may have
    moved.
    """
    by_id = {requirement.id: requirement for requirement in requirements}
    decisions: dict[str, tuple[Decision, ...]] = {}
    sources = SourceReadings.of_shown(shown)
    for requirement_id, whole in wholes.items():
        minted = whole.whole
        if minted is None:
            continue
        whole_held = _whole_origin(whole)
        over_whole = requirements_over(requirement_id, by_id)
        divides = (
            "quotient"
            if any(
                isinstance(reader, QuotientRequirement)
                and reader.denominator.input_id in over_whole
                for reader in requirements
            )
            else "share"
        )
        part_block = pin_block(whole.origin, shown)
        part_held = held_origin(whole.origin, sources)
        dataset = _dataset_title(part_block)
        total = _whole_total(minted)
        alike = _whole_shares(minted, part_block, part_held, whole_held)
        chosen = f"the {dataset} {total}" if dataset is not None else f"the {total}"
        if len(chosen) > MAX_OPTION_CHARS:
            chosen = f"the {total}"

        # From the fullest name to the shortest.
        titled_side = _side_name(part_block, part_held)
        side = _side_name(part_block, part_held, titled=False)
        named = (
            (
                f"the {dataset}, the same dataset as"
                if dataset is not None
                else "the same dataset as",
                f"the {titled_side} figures" if titled_side is not None else "its part",
            ),
            ("the same dataset as", f"the {side} figures" if side is not None else "its part"),
            ("the same dataset as", "its part"),
        )
        try:
            decision = Decision(
                slot=whole_slot(requirement_id),
                description=f"Which total the {divides} divides by.",
                options=(chosen, "a total from another dataset"),
                chosen=chosen,
                resolved_by=ResolvedBy.PLANNER_DEFAULT,
                rationale=_fitting_rationale(
                    *(
                        f"The {divides} divides by the {total} from {source} {part_named}{alike}"
                        for source, part_named in named
                    )
                ),
                fixes=DecisionFixes(source_spec_id=whole.spec_id),
                caveat="derived_whole",
            )
        except ValidationError as exc:
            logger.warning("whole not noted: requirement=%s: %s", requirement_id, exc)
            continue
        decisions[requirement_id] = (decision,)
    return decisions


# What a whole and its part can count alike besides the providers, by the axis the whole widens.
_WHOLE_ALIKE: Mapping[str, tuple[str, ...]] = {
    "flow_scope": ("donors", "recipients", "sectors", "measure basis"),
    "donor": ("recipients", "sectors", "measure basis"),
    "recipient": ("donors", "sectors", "measure basis"),
}
# The role column each party side of `_WHOLE_ALIKE` reads. Any other name is a scope axis.
_ALIKE_COLUMNS: Mapping[str, str] = {"donors": "origin", "recipients": "destination"}
_ALIKE_AXES: Mapping[str, str] = {"sectors": "sector", "measure basis": "measure_basis"}


def _whole_origin(pin: AlignedPin) -> _HeldOrigin | None:
    return held_origin(pin.spec_id, SourceReadings(lambda _: pin.block))


def _whole_total(whole: DatasetWhole) -> str:
    """The total dfo-apis made, as its caveat names it: "total counting bilateral plus core
    contributions, for all recipients (DAC)", "total for official donors (DAC)" or "sum over
    every donor".
    """
    if whole.axis == PROVIDER_AXIS:
        total = f"total counting {whole.option.label}"
        if _rebound_axis(whole) is None or whole.rebind is None:
            return total
        return f"{total}, for {whole.rebind.label}"
    if whole.kind == SUM_OF_MEMBERS:
        return f"sum over every {whole.axis}"
    return f"total for {whole.option.label}"


def _rebound_axis(whole: DatasetWhole) -> str | None:
    """The donor or recipient axis moved beside the one the whole widened, or `None`."""
    if whole.rebind is None:
        return None
    axis = option_axis(whole.rebind.id)
    return axis if axis in WHOLE_COLUMNS else None


def _active_provider(held: _HeldOrigin | None) -> ScopeAlternative | None:
    axis = held.axes.get(PROVIDER_AXIS) if held is not None else None
    return axis.active if axis is not None else None


def _option_of(held: _HeldOrigin | None, option_id: str | None) -> ScopeAlternative | None:
    axis = held.axes.get(PROVIDER_AXIS) if held is not None else None
    if axis is None or option_id is None:
        return None
    return axis.option(option_id)


def _whole_shares(
    whole: DatasetWhole,
    part_block: Mapping[str, Any] | None,
    part_held: _HeldOrigin | None,
    whole_held: _HeldOrigin | None,
) -> str:
    """What a whole and its part count alike, as the end of its caveat's rationale.

    It names only what the part's dataset has, and never the side moved beside the widened axis,
    which the total names. Providers are named as alike only where both are counted on one provider
    option. Otherwise it says what each counts, or nothing where neither states an option.
    """
    rebound = _rebound_axis(whole)
    moved = WHOLE_COLUMNS[rebound] if rebound is not None else None
    alike = [
        name
        for name in _WHOLE_ALIKE[whole.axis]
        if (moved is None or _ALIKE_COLUMNS.get(name) != moved) and _dataset_holds(part_held, name)
    ]
    part_option, whole_option = _active_provider(part_held), _active_provider(whole_held)
    part = part_option.id if part_option is not None else None
    counted = whole_option.id if whole_option is not None else None
    same = part is not None and part == counted
    if same:
        alike.append("providers")
    named = joined(alike, oxford=False)
    if same or (part is None and counted is None):
        return f", so both sides count the same {named}." if named else "."
    # A part listing no provider options takes the whole's label: both list every option of the
    # axis.
    providers = _providers_counted(
        whole_option, _option_of(part_held, part) or _option_of(whole_held, part)
    )
    said = f" {providers}" if providers is not None else ""
    if named:
        return f", so both sides count the same {named}.{said}"
    if part is not None and counted is not None:
        return f", so both sides count different providers.{said}"
    return f".{said}"


def _providers_counted(whole: ScopeAlternative | None, part: ScopeAlternative | None) -> str | None:
    if whole is None and part is None:
        return None
    if whole is None:
        return (
            f"The total does not say which providers it counts, and the part counts "
            f"{cast(ScopeAlternative, part).label}."
        )
    if part is None:
        return (
            f"The total counts {whole.label}, and the part does not say which providers it counts."
        )
    return f"The total counts {whole.label}, and the part counts {part.label}."


def _dataset_holds(held: _HeldOrigin | None, name: str) -> bool:
    """Whether the part's dataset has what `name` of `_WHOLE_ALIKE` counts."""
    column = _ALIKE_COLUMNS.get(name)
    if column is not None:
        if held is None:
            return False
        open_roles = (held.definition or {}).get("open_roles")
        return bool(bound_parties(held, column)) or (
            isinstance(open_roles, list)
            and column in {role_column(role) for role in open_roles if isinstance(role, str)}
        )
    return held is not None and _ALIKE_AXES[name] in held.axes


def _card_names(
    requirements: Sequence[EvidenceRequirement],
    *,
    decisions: Sequence[Decision],
    scope_decisions: Mapping[str, Sequence[Decision]],
    sources: SourceReadings,
) -> PlanWords:
    """How the plan card will name each retrieval, by requirement id, read off the plan before it is
    compiled. Names must match the compiled plan's card, so retrievals named alike are numbered
    in the card's order.
    """
    datasets = [
        requirement.model_copy(
            update={
                "decision_ids": (
                    *requirement.decision_ids,
                    *(
                        decision.slot
                        for decision in scope_decisions.get(requirement.source_spec_id, ())
                    ),
                )
            }
        )
        if requirement.source_spec_id is not None
        else requirement
        for requirement in requirements
        if isinstance(requirement, DatasetRequirement)
    ]
    draft = Plan.model_construct(
        decisions=(*decisions, *(d for held in scope_decisions.values() for d in held)),
        evidence_requirements=tuple(datasets),
    )
    return plan_words(draft, pinned=pinned_sources(datasets, sources))


_UNRECORDED_PROVIDER_LEAD = (
    "One input's dataset does not say which providers it counts, so the inputs may "
    "count different providers' spending."
)
_CALCULATION_CAVEATS = frozenset(difference.caveat for difference in DIFFERENCES.values())


def _difference_decisions(
    requirements: Sequence[EvidenceRequirement],
    *,
    sources: SourceReadings,
    moved_to: Mapping[str, str] = {},
    plan_decisions: Sequence[Decision] = (),
    scope_decisions: Mapping[str, Sequence[Decision]] | None = None,
) -> dict[str, tuple[Decision, ...]]:
    """The caveats each comparison, share, quotient or sum states where its inputs count different
    provider scopes or measure bases, by requirement id. One that states none has an empty entry,
    so a carried calculation loses a caveat that no longer applies.

    Each group of inputs is read apart: of two shares, numerators are compared with numerators. An
    input measuring a flow whose dataset has no provider choice is unrecorded, and a caveat is
    stated where another input declares its option. A declared whole is left out of its part's
    group, since its caveat says what both count.
    """
    pinned = [
        (requirement, sources.block(pin), held_origin(pin, sources))
        for requirement in requirements
        if isinstance(requirement, DatasetRequirement)
        and (pin := moved_to.get(requirement.id, requirement.source_spec_id)) is not None
    ]
    words: PlanWords | None = None
    whole_parts = {
        requirement.id: requirement.whole_of.part
        for requirement in requirements
        if isinstance(requirement, DatasetRequirement) and requirement.whole_of is not None
    }
    groups = input_groups(requirements)
    declared = {
        requirement.id
        for requirement in requirements
        if isinstance(requirement, DatasetRequirement) and requirement.scope_options
    }
    decisions: dict[str, tuple[Decision, ...]] = {}
    for step in requirements:
        if not isinstance(step, PROVIDER_ALIGNED):
            continue
        stated: list[Decision] = []
        for axis, difference in DIFFERENCES.items():
            # On the provider axis, an input with no choice that measures a flow has unknown
            # providers (`None`). On another axis, one whose dataset states no scope at all is
            # unknown.
            held = [
                (requirement, block, _active_option(origin, axis))
                for requirement, block, origin in pinned
                if (origin is not None and axis in origin.axes)
                or (
                    axis == PROVIDER_AXIS
                    and _states_a_flow(origin.definition if origin is not None else None)
                )
                or (axis != PROVIDER_AXIS and origin is None)
            ]
            differing: set[str] = set()
            # Whether two records differ, and whether a group is stated only for an unrecorded input
            # beside a declared one.
            recorded = unrecorded = False
            for group in groups[step.id]:
                members = group.members - {
                    whole for whole, part in whole_parts.items() if part in group.members
                }
                counted = {
                    _counted_as(option, axis)
                    for requirement, _, option in held
                    if requirement.id in members
                }
                if len(counted - {None}) > 1:
                    differing |= members
                    recorded = True
                elif axis == PROVIDER_AXIS and None in counted and members & declared:
                    differing |= members
                    unrecorded = True
            inputs = [entry for entry in held if entry[0].id in differing]
            if not inputs:
                continue
            if words is None:
                words = _card_names(
                    requirements,
                    decisions=plan_decisions,
                    scope_decisions=scope_decisions or {},
                    sources=sources,
                )
            lead = _UNRECORDED_PROVIDER_LEAD if unrecorded and not recorded else difference.lead
            try:
                decision = Decision(
                    slot=derived_slot(difference.prefix, step.id),
                    description=difference.description,
                    options=difference.options,
                    chosen=difference.options[0],
                    resolved_by=ResolvedBy.PLANNER_DEFAULT,
                    rationale=_fitting_rationale(
                        *(
                            " ".join(
                                (
                                    lead,
                                    *(
                                        sentence
                                        for requirement, block, option in inputs
                                        if (
                                            sentence := _difference_sentence(
                                                difference,
                                                words.names[requirement.id],
                                                block,
                                                option,
                                                named=axis in words.options.get(requirement.id, ()),
                                                titled=titled,
                                            )
                                        )
                                        is not None
                                    ),
                                )
                            )
                            for titled in (True, False)
                        ),
                        f"{lead} The calculation reads {len(inputs)} inputs.",
                    ),
                    caveat=difference.caveat,
                )
            except ValidationError as exc:
                logger.warning("%s not noted: step=%s: %s", difference.caveat, step.id, exc)
                continue
            stated.append(decision)
        decisions[step.id] = tuple(stated)
    return decisions


_PROVIDED_MONEY_POPULATIONS = frozenset({"FinancialFlow", "FinancialPosition"})


def _states_a_flow(definition: Mapping[str, Any] | None) -> bool:
    """Whether a dataset measures money a provider gives or lends. One with no definition on record
    or no population type might, so it is read as one that does.
    """
    shape = engine_view(definition or {}).get("shape")
    population = shape.get("population_type") if isinstance(shape, Mapping) else None
    return not isinstance(population, str) or (
        population.removeprefix("dcid:") in _PROVIDED_MONEY_POPULATIONS
    )


def _counted_as(option: ScopeAlternative | None, axis: str) -> object:
    if option is None:
        return None
    return option.provider_scope if axis == PROVIDER_AXIS else option.id


def _fitting_rationale(*forms: str) -> str:
    """The first of `forms`, fullest first, within `MAX_DECISION_RATIONALE_CHARS`, else the last."""
    return next((form for form in forms if len(form) <= MAX_DECISION_RATIONALE_CHARS), forms[-1])


def _difference_sentence(
    difference: Difference,
    name: str,
    block: Mapping[str, Any] | None,
    option: ScopeAlternative | None,
    *,
    named: bool = False,
    titled: bool = True,
) -> str | None:
    """One sentence saying what an input counts on `difference`'s axis, or that its dataset does not
    say. Where the card's name already states the option (`named`), it says only where the input
    comes from, and is `None` without `titled` or a dataset name.
    """
    concept = f"{name[:1].upper()}{name[1:]}"
    title = _dataset_title(block) if titled else None
    if named:
        return None if title is None else f"{concept} comes from {title}."
    if option is None:
        if title is None:
            return f"{concept} {difference.unstated}."
        return f"{concept}, from {title}, {difference.unstated}."
    counts = difference.counts.format(label=option.label)
    if title is None:
        return f"{concept} {counts}."
    return f"{concept} {counts}, from {title}."


def _active_option(held: _HeldOrigin | None, axis: str) -> ScopeAlternative | None:
    options = held.axes.get(axis) if held is not None else None
    return options.active if options is not None else None


def _dataset_title(block: Mapping[str, Any] | None) -> str | None:
    return block_dataset(block).name


def _side_name(
    block: Mapping[str, Any] | None, held: _HeldOrigin | None, *, titled: bool = True
) -> str | None:
    sector = held.axes.get(SECTOR_AXIS) if held is not None else None
    active = sector.active if sector is not None else None
    if active is not None:
        return active.label
    return _dataset_title(block) if titled else None


# The `DatasetWhole.kind` of a whole left open on its widened side, to be summed over its members.
SUM_OF_MEMBERS = "sum_of_members"


def _uncited_carried_decisions(
    previous: Plan | None,
    decisions: Sequence[Decision],
    requirements: Sequence[EvidenceRequirement],
    *,
    removed: Collection[str],
    user_spoke: bool,
    picked: bool = False,
) -> list[str]:
    """The slot of each decision `previous` records that no requirement of the patched plan cites.

    Such a decision lost its last citation to this patch and goes with the requirements resting on
    it, so the model never has to remove it. One this call restates or removes is left as the call
    says.

    A user's decision is swept only once they have spoken since `previous` (`user_spoke`). Before
    that, the patch is refused instead. A replan for a pick (`picked`) also sweeps a user's decision
    code wrote, as the scope Search read off their words for a pin it replaces.
    """
    if previous is None:
        return []
    restated = {decision.slot for decision in decisions} | set(removed)
    cited = {slot for requirement in requirements for slot in requirement.decision_ids}
    return [
        decision.slot
        for decision in previous.decisions
        if decision.slot not in restated
        and decision.slot not in cited
        and (
            user_spoke
            or decision.resolved_by is ResolvedBy.PLANNER_DEFAULT
            or (picked and is_code_written(decision))
        )
    ]


class _Contradiction(NamedTuple):
    """A carried decision fixing a value a requirement citing it now states otherwise. `backing` is
    every other requirement it binds that cites it and agrees with it.
    """

    decision: Decision
    requirement_id: str
    disagreement: FixDisagreement
    backing: tuple[str, ...]


def _contradicted_carried_decisions(
    previous: Plan | None,
    decisions: Sequence[Decision],
    requirements: Sequence[EvidenceRequirement],
    *,
    removed: Collection[str],
    user_spoke: bool,
) -> list[_Contradiction]:
    """Each decision carried unchanged from `previous` that a requirement still citing it
    contradicts, with the first such requirement and field. A patch replaces a requirement whole,
    so it can move a value a carried decision fixes.

    A user's decision is read only once they have spoken since `previous` (`user_spoke`); before
    that `_user_decision_refused` answers.
    """
    if previous is None:
        return []
    restated = {decision.slot for decision in decisions} | set(removed)
    found: list[_Contradiction] = []
    for decision in previous.decisions:
        if decision.slot in restated or not (
            user_spoke or decision.resolved_by is ResolvedBy.PLANNER_DEFAULT
        ):
            continue
        citing = [r for r in requirements if decision.slot in r.decision_ids]
        contradiction = next(
            (
                (requirement.id, disagreements[0])
                for requirement in citing
                if (disagreements := fix_disagreements(requirement, decision))
            ),
            None,
        )
        if contradiction is None:
            continue
        backing = tuple(
            requirement.id
            for requirement in citing
            if bound_fixes(requirement, decision) and not fix_disagreements(requirement, decision)
        )
        found.append(_Contradiction(decision, *contradiction, backing))
    return found


def _without_citations(
    requirements: Sequence[EvidenceRequirement],
    patch: Sequence[EvidenceRequirement],
    *,
    slots: frozenset[str],
) -> list[EvidenceRequirement]:
    """`patch` with every requirement citing one of `slots` restated without those citations."""
    rewritten = {
        requirement.id: requirement.model_copy(
            update={
                "decision_ids": tuple(
                    slot for slot in requirement.decision_ids if slot not in slots
                )
            }
        )
        for requirement in requirements
        if not slots.isdisjoint(requirement.decision_ids)
    }
    stated = {requirement.id for requirement in patch}
    return [
        *(rewritten.get(requirement.id, requirement) for requirement in patch),
        *(requirement for rid, requirement in rewritten.items() if rid not in stated),
    ]


def _user_decision_refused(
    previous: Plan | None,
    decisions: Sequence[Decision],
    requirements: Sequence[EvidenceRequirement],
    *,
    removed: Collection[str],
) -> dict[str, object] | None:
    """The refusal for a patch that drops or changes a decision the user made, or `None`.

    Valid only when the user has said nothing since `previous` was recorded, so nothing the patch
    does can rest on their words. Each decision of theirs must then stay, be cited, keep its
    `chosen`, `resolved_by` and `fixes`, and be contradicted by no requirement citing it.
    """
    if previous is None:
        return None
    stated = {decision.slot: decision for decision in decisions}
    for decided in previous.decisions:
        if decided.resolved_by is not ResolvedBy.USER:
            continue
        citing = [r for r in requirements if decided.slot in r.decision_ids]
        if decided.slot in removed or not citing:
            return _user_decision_dropped(decided, removed=decided.slot in removed)
        change = _user_decision_change(decided, stated.get(decided.slot, decided), citing)
        if change is not None:
            return _user_decision_contradicted(decided, *change)
    return None


def _user_decision_change(
    decided: Decision, standing: Decision, citing: Sequence[EvidenceRequirement]
) -> tuple[str | None, FixDisagreement] | None:
    """The first way `standing`, or a requirement citing it, departs from the user's `decided`, and
    the requirement showing it. That is `None` when the change is in the decision alone.
    """
    for name in ("chosen", "resolved_by"):
        if getattr(standing, name) != getattr(decided, name):
            return None, FixDisagreement(name, getattr(decided, name), getattr(standing, name))
    for change in fixes_changes(decided.fixes, standing.fixes):
        showing = next(
            (
                requirement.id
                for requirement in citing
                if any(d.field == change.field for d in fix_disagreements(requirement, decided))
            ),
            None,
        )
        return showing, change
    for requirement in citing:
        disagreements = fix_disagreements(requirement, standing)
        if disagreements:
            return requirement.id, disagreements[0]
    return None


def _user_decision_dropped(decision: Decision, *, removed: bool) -> dict[str, object]:
    """The `USER_DECISION_DROPPED` refusal. `removed` tells a removal from a lost last citation."""
    how = "names it in `removed_decisions`" if removed else "leaves no requirement citing it"
    return problem(
        ProblemCode.USER_DECISION_DROPPED,
        f"The user decided {decision.chosen!r} in decision {decision.slot!r}, and this patch "
        f"{how}. They have said nothing since the plan was recorded, so it stands: keep it "
        "cited on the requirements it fixes, or ask them through "
        f"`{ASK_USER_NAME}`; once they answer, a patch may drop it.",
        outcome=Outcome.REFUSED,
        action=Action(call=PLANNER_ASK),
        detail={"slot": decision.slot, "chosen": decision.chosen, "removed": removed},
    )


def _user_decision_contradicted(
    decision: Decision, requirement_id: str | None, disagreement: FixDisagreement
) -> dict[str, object]:
    """The `USER_DECISION_CONTRADICTED` refusal. `requirement_id` may be `None`."""
    field, fixed, stated = disagreement
    decided = to_jsonable_python(fixed)
    now = to_jsonable_python(stated)
    where = f"{requirement_id!r} states" if requirement_id is not None else "this patch states"
    return problem(
        ProblemCode.USER_DECISION_CONTRADICTED,
        f"{where} {field} {now}, but the user decided {decided} in decision "
        f"{decision.slot!r} ({decision.chosen!r}), and they have said nothing since the plan "
        f"was recorded, so it stands as they made it. Keep {field} as they decided, or ask "
        f"them through `{ASK_USER_NAME}`; once they answer, a patch may "
        "change it.",
        outcome=Outcome.REFUSED,
        action=Action(call=PLANNER_ASK),
        detail={
            "slot": decision.slot,
            "field": field,
            "decided": decided,
            "stated": now,
            "requirement_id": requirement_id,
        },
    )


def _shared_decision_contradicted(
    contradicted: Sequence[_Contradiction], proposer: Proposer
) -> dict[str, object] | None:
    """The `SHARED_DECISION_CONTRADICTED` refusal for the first of `contradicted` other requirements
    still rest on, or `None`. Dropping the decision, as `admit` does with any other, would take
    their backing with it.
    """
    contradiction = next((c for c in contradicted if c.backing), None)
    if contradiction is None:
        return None
    decision = contradiction.decision
    moved = contradiction.requirement_id
    field, fixed, stated = contradiction.disagreement
    decided = to_jsonable_python(fixed)
    now = to_jsonable_python(stated)
    backing = ", ".join(repr(requirement_id) for requirement_id in contradiction.backing)
    return problem(
        ProblemCode.SHARED_DECISION_CONTRADICTED,
        f"{moved!r} now states {field} {now}, but decision {decision.slot!r} fixes "
        f"{decided}, and {backing} still rest on it, so it cannot be dropped. Restate "
        f"decision {decision.slot!r} in `decisions`: its values are read again off every "
        "requirement citing it, and a field they state differently is left off. Or cite on "
        f"{moved!r} a decision of its own and leave {decision.slot!r} out of its "
        "`decision_ids`.",
        outcome=Outcome.REFUSED,
        action=proposer.action(needs=("decisions",)),
        detail={
            "slot": decision.slot,
            "field": field,
            "decided": decided,
            "stated": now,
            "requirement_id": moved,
            "still_cited_by": list(contradiction.backing),
        },
    )


def _measure_fixed_by_pin(
    drafts: Sequence[DecisionDraft],
    requirements: Sequence[EvidenceRequirement],
    decisions: Iterable[Decision],
    measures: Mapping[str, MeasureChoice],
    proposer: Proposer,
) -> dict[str, object] | None:
    """The `MEASURE_FIXED_BY_PIN` refusal for the first of `drafts` restating a pin's measure, or
    `None`.

    A draft fixing `measure` lists the flow twice when a requirement citing it also cites the
    decision written for its pin. A carried decision is not checked, and `Plan` validation does not
    refuse one either, so a stored plan with one still loads.
    """
    by_slot = {decision.slot: decision for decision in decisions}
    for draft in drafts:
        if "measure" not in (draft.fixes or ()):
            continue
        for requirement in requirements:
            if (
                not isinstance(requirement, DatasetRequirement)
                or draft.slot not in requirement.decision_ids
            ):
                continue
            pinned = next(
                (
                    decision
                    for slot in requirement.decision_ids
                    if slot != draft.slot
                    and (decision := by_slot.get(slot)) is not None
                    and is_search_pin(decision)
                    and decision.fixes is not None
                    and decision.fixes.source_spec_id == requirement.source_spec_id
                ),
                None,
            )
            if pinned is not None:
                return _measure_fixed(draft, requirement, pinned, measures, proposer)
    return None


def _measure_fixed(
    draft: DecisionDraft,
    requirement: DatasetRequirement,
    pinned: Decision,
    measures: Mapping[str, MeasureChoice],
    proposer: Proposer,
) -> dict[str, object]:
    pin = requirement.source_spec_id
    choice = measures.get(pin) if pin is not None else None
    counts = dict(zip(choice.options, choice.spec_ids, strict=True)) if choice else {}
    others = ", ".join(
        f"{label} ({spec_id})" for label, spec_id in counts.items() if spec_id != pin
    )
    another_way = (
        f" To count the flow another way, pin that count's own `spec_id`: {others}."
        if others
        else ""
    )
    return problem(
        ProblemCode.MEASURE_FIXED_BY_PIN,
        f"Decision {draft.slot!r} lists `measure` in `fixes`, but {requirement.id!r} pins "
        f"{pin}, and a pin decides how its flow is counted: `propose_plan` records "
        f"{pinned.chosen} as decision {pinned.slot!r}. Cite {draft.slot!r} on no "
        "requirement pinning such a source, and leave it out of `decisions` when no other "
        f"requirement rests on it.{another_way} To choose between candidate readings, pin "
        "the chosen candidate's `spec_id` and state a `Decision` naming the candidates you "
        "weighed, with no `measure` in its `fixes`.",
        outcome=Outcome.REFUSED,
        action=proposer.action(needs=("decisions",)),
        detail={
            "slot": draft.slot,
            "requirement_id": requirement.id,
            "spec_id": pin,
            "measure_decision": pinned.slot,
            "chosen": pinned.chosen,
            "counts": counts,
        },
    )


def _outside_pick(
    pick: DecisionPick,
    decisions: Sequence[Decision],
    requirements: Sequence[EvidenceRequirement],
    proposer: Proposer,
) -> dict[str, object] | None:
    """The refusal for a replan that changes the plan card outside the user's `pick`, or `None`.

    `decisions` and `requirements` are the plan as the planner wrote it. The replan passes when:

    - every kept requirement has the same content, and every kept decision is unchanged, cited and
      not contradicted;
    - a requirement replaces the card's that cited the picked decision, and the new figures do not
      read all that those did, though one of those may survive as an input;
    - every replacing requirement cites each of `pick.cited_by_every`, and some one each of
      `pick.cited_by_any`.
    """
    code_written = {decision.slot for decision in decisions if is_code_written(decision)}
    by_slot = {decision.slot: decision for decision in decisions}
    by_id = {requirement.id: requirement for requirement in requirements}

    def refused(states: str, broken: str | None) -> dict[str, object]:
        return _pick_not_held(pick, states, broken, proposer, stated=by_slot.get(pick.slot))

    for requirement_id, digest in pick.kept_requirements.items():
        kept = by_id.get(requirement_id)
        if kept is None or requirement_digest(kept, code_written=code_written) != digest:
            return refused(f"changes or drops requirement {requirement_id!r}", requirement_id)
    for slot, digest in pick.kept_decisions.items():
        decision = by_slot.get(slot)
        citing = [r for r in requirements if slot in r.decision_ids]
        if decision is None or content_digest(decision) != digest:
            states = f"changes or drops decision {slot!r}"
        elif not citing:
            states = f"leaves decision {slot!r} cited by no requirement"
        elif contradicting := next((r.id for r in citing if fix_disagreements(r, decision)), None):
            states = f"states on {contradicting!r} a value decision {slot!r} fixes otherwise"
        else:
            continue
        return refused(states, slot)
    replacing = [r for r in requirements if r.id not in pick.kept_requirements]
    if not replacing:
        return refused("replaces the requirements that cited it with none", None)
    readings = requirement_readings(requirements)
    surviving = [
        r.id for r in requirement_roots(replacing) if readings[r.id] in pick.replaced_readings
    ]
    if {readings[requirement_id] for requirement_id in surviving} >= set(pick.replaced_readings):
        states = f"ends in {', '.join(map(repr, surviving))}, as the requirements citing it did"
        return refused(f"{states} on the card", surviving[0])
    cited = {slot for requirement in replacing for slot in requirement.decision_ids}
    uncited = next(
        (
            (slot, requirement.id)
            for requirement in replacing
            for slot in pick.cited_by_every
            if slot not in requirement.decision_ids
        ),
        None,
    ) or next(((slot, None) for slot in pick.cited_by_any if slot not in cited), None)
    if uncited is None:
        return None
    slot, requirement_id = uncited
    where = f"on {requirement_id!r}" if requirement_id else "on every requirement it adds"
    return refused(f"leaves decision {slot!r} uncited {where}", requirement_id or slot)


def _picked_decision(
    pick: DecisionPick,
    decisions: Sequence[Decision],
    requirements: Sequence[EvidenceRequirement],
    proposer: Proposer,
) -> Decision | dict[str, object]:
    """The decision stating the user's `pick`, recorded as theirs, or the refusal.

    It is under the pick's slot with the picked label and some `fixes`. Where the replan keeps the
    plan's shape, its requirements must also no longer read what the card's decision fixed.
    """
    stated = next((decision for decision in decisions if decision.slot == pick.slot), None)
    if stated is None:
        states = "drops that decision"
    elif stated.chosen != pick.chosen:
        states = f"states {stated.chosen!r} for it"
    elif stated.fixes is None:
        states = "states it, but the requirements citing it fix none of what it names"
    elif _same_shape(pick, requirements) and _fixes_kept(pick, requirements):
        states = "states it, but the requirements citing it fix what the card's option fixed"
    else:
        return stated.model_copy(update={"resolved_by": ResolvedBy.USER})
    return _pick_not_held(pick, states, None, proposer, stated=stated)


def _same_shape(pick: DecisionPick, requirements: Sequence[EvidenceRequirement]) -> bool:
    """Whether the replacing requirements end in figures of the same kinds as the card's. Where the
    shape changes, as a share for a total, the fields the card's option fixed can keep their
    values.
    """
    replacing = [r for r in requirements if r.id not in pick.kept_requirements]
    return {r.kind for r in requirement_roots(replacing)} == set(pick.replaced_kinds)


def _fixes_kept(pick: DecisionPick, requirements: Sequence[EvidenceRequirement]) -> bool:
    """Whether the requirements citing the pick's slot still settle every field the card's decision
    fixed to the card's value, so the pick changes nothing. A field they no longer agree on has
    changed. One both options fix alike does not hold the pick back.
    """
    origin = pick.origin_fixes
    read = read_fixes(
        requirements, slot=pick.slot, fields=[name for name, value in origin if value is not None]
    )
    return not fixes_changes(origin, read)


def _pick_not_held(
    pick: DecisionPick,
    states: str,
    broken: str | None,
    proposer: Proposer,
    *,
    stated: Decision | None = None,
) -> dict[str, object]:
    """The `USER_PICK_NOT_HELD` refusal for a replan that `states` something else. `broken` is the
    requirement id or slot it broke, `None` when the fault is the picked decision or the
    replacement as a whole.
    """
    slot, chosen = pick.slot, pick.chosen
    every = ", ".join(repr(cited) for cited in pick.cited_by_every)
    some = (
        f", and between them {', '.join(repr(cited) for cited in pick.cited_by_any)}"
        if pick.cited_by_any
        else ""
    )
    return problem(
        ProblemCode.USER_PICK_NOT_HELD,
        f"The user picked {chosen!r} for decision {slot!r} on the plan card, and this plan "
        f"{states}. A replan for that pick may change two things only: decision {slot!r}, "
        f"restated with `chosen` {chosen!r}, and the evidence requirements that cited it on "
        "the card, replaced by requirements that state what that option asks for, end in "
        f"something other than those did, and each cite {every}{some}. Keep every other "
        "requirement and decision exactly as the card had them, ids and citations included.",
        outcome=Outcome.REFUSED,
        action=proposer.action(needs=("decisions", "evidence_requirements")),
        detail={
            "slot": slot,
            "chosen": chosen,
            "stated": stated.chosen if stated is not None else None,
            "kept": broken,
        },
    )


def _decisions_after(
    previous: Plan | None, decisions: Sequence[Decision], *, removed: Collection[str]
) -> list[Decision]:
    restated = {decision.slot for decision in decisions}
    carried = previous.decisions if previous is not None else ()
    return [
        *(d for d in carried if d.slot not in removed and d.slot not in restated),
        *decisions,
    ]


def _requirements_after(
    previous: Plan | None,
    requirements: Sequence[EvidenceRequirement],
    removed: Collection[str],
) -> list[EvidenceRequirement]:
    """Every requirement the plan states once this call's patch lands, in `Plan.amend`'s order."""
    by_id = {
        requirement.id: requirement
        for requirement in (previous.evidence_requirements if previous else ())
    }
    by_id.update({requirement.id: requirement for requirement in requirements})
    return [
        requirement
        for requirement_id, requirement in by_id.items()
        if requirement_id not in removed
    ]
