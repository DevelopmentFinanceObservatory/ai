"""The admission checks on what a plan pins, declines and picks, and what it may not record."""

from __future__ import annotations

import functools
import unicodedata
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal, NamedTuple, cast

from common.apis.held_back import HeldBack
from common.mcp.search_gap import GAP_MENDS, Mend
from pydantic_core import to_jsonable_python

from harness.agents.planner.submit.alignment.bases import (
    Proposer,
    SessionView,
    SourceReadings,
    invalid_plan,
)
from harness.pipeline.evidence.entities import (
    named_members,
    open_axes_for,
    own_parties,
)
from harness.pipeline.results import Action, Outcome, ProblemCode, problem
from harness.pipeline.translation.discovery.describe import requirement_revision
from harness.pipeline.translation.discovery.log import load_log
from harness.pipeline.translation.discovery.search import requirement_open_roles
from harness.pipeline.translation.referral import Referral, ReferralKind
from harness.plan.model.asks import AskBreakdown
from harness.plan.model.decisions import (
    Decision,
    ResolvedBy,
    is_scope_choice,
    is_search_pin,
    pin_slot_moves,
)
from harness.plan.model.plan import (
    Plan,
    authored,
    keep_years_admits,
    rank_single_roles,
    roles_not_kept,
    unstated_period_reductions,
    unstated_result_scopes,
)
from harness.plan.model.requirements import (
    MAX_GROUP_BY,
    TERMINAL_REQUIREMENTS,
    AggregateRequirement,
    AlignedInput,
    AskAnswer,
    ComparisonRequirement,
    DatasetRequirement,
    Decline,
    Entity,
    EvidenceRequirement,
    FilterRequirement,
    GrowthRequirement,
    OneYearRead,
    QuotientRequirement,
    RankRequirement,
    ShareOfRequirement,
    SumOfRequirement,
    UnsupportedOperation,
    UnsupportedPlanError,
    dataset_roots,
    inputs_of,
    members_named,
    unaligned_requirement,
)
from harness.plan.search.answer import block_source, pin_block_held_back
from harness.plan.search.envelope import PROVIDER_ACCOUNT
from harness.plan.search.groups import is_country
from harness.plan.shapes.roles import pooling_remedy
from harness.plan.state.held_plan import load_plan
from harness.plan.state.plan_slots import (
    AMENDMENT_ENTRY_SLOT,
    DECLINE_REASONS_SLOT,
    OPTIONAL_DECLINES_SLOT,
    OWED_ASKS_SLOT,
    PIN_SOURCES_SLOT,
    REDUCTION_REFUSED_ASKS_SLOT,
    TERMINAL_DECLINES_SLOT,
    UNSUPPORTED_SLOT,
    OwedAsk,
    PinSource,
)
from harness.plan.terms.licence import (
    Licence,
    endpoint_licensed,
    unlicensed_year,
)
from harness.plan.terms.parties import (
    COUNTRY,
    BreakdownWord,
    Party,
    across_party,
    flow_side,
    flow_word,
    party_among,
    party_role,
    same_party,
)
from harness.plan.terms.records import (
    AmbiguousEntityReading,
    EntityCandidate,
    EntityKey,
    GroupBy,
    picked_entity,
)
from harness.plan.terms.workflow import OpenEntityAxis, SelectedSource
from harness.plan.texts import ASK_USER_NAME, PLANNER_ASK
from harness.turn.conversation.store.convert import HistoryOnlyError, canonical_in


def owed_asks(
    refused: UnsupportedPlanError,
    requirements: Iterable[EvidenceRequirement],
    *,
    answered: Mapping[int, Sequence[str]],
    asks: Sequence[str],
) -> list[OwedAsk]:
    """Empty where a refused step serves no ask, so the plan as a whole owes the operation."""
    by_id = {requirement.id: requirement for requirement in requirements}

    def reads(output: str, step_id: str) -> bool:
        return output == step_id or (
            output in by_id and any(reads(each, step_id) for each in inputs_of(by_id[output]))
        )

    owed: list[OwedAsk] = []
    for step_id in refused.requirement_ids:
        serves = [
            OwedAsk(
                refused.operation,
                asks[ask],
                _calculation(by_id[step_id], by_id) if step_id in outputs else None,
            )
            for ask, outputs in answered.items()
            if ask < len(asks) and any(reads(output, step_id) for output in outputs)
        ]
        if not serves:
            return []
        owed += serves
    return owed


def _calculation(
    step: EvidenceRequirement, by_id: Mapping[str, EvidenceRequirement]
) -> tuple[str, ...] | None:
    """The kind `step` computes, then each side's figure, empty for a comparison or a join."""
    if not isinstance(
        step, ComparisonRequirement | SumOfRequirement | ShareOfRequirement | QuotientRequirement
    ):
        return None
    figures = [_figure(by_id.get(input_id), by_id) for input_id in inputs_of(step)]
    return (step.kind, *figures) if any(figures) else None


def _figure(step: EvidenceRequirement | None, by_id: Mapping[str, EvidenceRequirement]) -> str:
    while isinstance(step, FilterRequirement):
        step = by_id.get(step.input_id)
    if step is None or isinstance(step, TERMINAL_REQUIREMENTS):
        return ""
    if isinstance(step, AggregateRequirement):
        return f"{step.kind}:{step.reduction.value}"
    if isinstance(step, GrowthRequirement):
        return f"{step.kind}:{step.change.value}"
    return step.kind


def _settled(owed: OwedAsk, plan: Plan) -> bool:
    """Whether `plan` declines the ask `owed` names, or answers it with the calculation refused."""
    numbers = {number for number, ask in enumerate(plan.asks) if ask == owed.ask}
    if any(
        decline.code is owed.operation
        and (not numbers or decline.ask_ref is None or decline.ask_ref in numbers)
        for decline in plan.declined
    ):
        return True
    if owed.calculation is None:
        return False
    by_id = {requirement.id: requirement for requirement in plan.evidence_requirements}
    return any(
        (made := _calculation(by_id[output], by_id)) is not None
        and len(made) == len(owed.calculation)
        and all(was in ("", now) for was, now in zip(owed.calculation, made, strict=True))
        for answer in plan.answered
        if answer.ask in numbers
        for output in answer.outputs
    )


def _decline_missing(plan: Plan, view: SessionView, proposer: Proposer) -> dict[str, object] | None:
    """Refuse a plan that drops an ask answered `unsupported` in this planner entry.

    Each such answer needs a `Decline` with its operation as `code`, so the ask stays on the record.
    Where the answer named its asks, the refused calculation in a form the system computes
    (`_settled`) also settles one.
    """
    declined = {decline.code for decline in plan.declined}
    owed = OWED_ASKS_SLOT.read(view.state)
    unsettled = [each for each in owed if not _settled(each, plan)]
    whole = UNSUPPORTED_SLOT.read(view.state) - declined - {each.operation for each in owed}
    missing = sorted(code.value for code in whole | {each.operation for each in unsettled})
    if not missing:
        return None
    unsettled_asks = {each.ask for each in unsettled}
    asks = [number for number, ask in enumerate(plan.asks) if ask in unsettled_asks]
    return problem(
        ProblemCode.DECLINE_MISSING,
        f"An `unsupported` answer named {missing!r} earlier in this turn, and this plan does "
        "not say so. State each in `declined`, with the part of the question it leaves "
        "unanswered, in the user's words.",
        outcome=Outcome.INVALID_INPUT,
        action=proposer.action(
            {"declined": [{"code": code} for code in missing]}, needs=("declined.ask",)
        ),
        detail={"operations": list(missing)} | ({"asks": asks} if asks else {}),
    )


def _decline_unearned(
    plan: Plan, previous: Plan | None, view: SessionView
) -> dict[str, object] | None:
    """Refuse a plan declining what no tool answered `unsupported` in this planner entry.

    A decline carried from `previous`, or restated with the same `Decline.key`, was earned when it
    was recorded. `_breakdown_decline_unearned` checks every `BREAKDOWN_NOT_KEPT` decline, a carried
    one too.
    """
    carried = {decline.key for decline in previous.declined} if previous is not None else set()
    declines = [
        decline
        for decline in plan.declined
        if decline.key not in carried
        and decline.code is not UnsupportedOperation.BREAKDOWN_NOT_KEPT
        and not _declinable(decline, view, permitted=OPTIONAL_DECLINES_SLOT.read(view.state))
    ]
    if not declines:
        return None
    unearned = sorted({decline.code.value for decline in declines})
    refused = sorted(
        {decline.ask_ref for decline in declines if decline.ask_ref is not None}
        & REDUCTION_REFUSED_ASKS_SLOT.read(view.state)
    )
    message = (
        f"`declined` names {unearned!r}, and nothing in this planner entry earned that "
        "code. A decline is earned when a proposal or its `translation` answers `unsupported` "
        "with its code, when a `requirement_unmeetable` translation's reason says it earns "
        "that code, or when the refusal this entry replans from means no operation "
        "covers the step. To earn it, propose the computation the ask states; if nothing "
        "carries it out, that answer names the code."
    )
    if refused:
        message += (
            f" A `period_reduction_unstated` refusal named ask {ask_list(refused)} in this "
            "entry, so a computation states it: make the change that refusal offers."
        )
    if AMENDMENT_ENTRY_SLOT.read(view.state):
        message += " An ask the user's amendment removes goes in `removed_asks` instead."
    return problem(
        ProblemCode.DECLINE_UNEARNED,
        message,
        outcome=Outcome.INVALID_INPUT,
        detail={"operations": unearned} | ({"asks": refused} if refused else {}),
    )


def _declinable(
    decline: Decline, view: SessionView, *, permitted: frozenset[UnsupportedOperation]
) -> bool:
    """Whether this planner entry earned `decline`, with `permitted` the declines it allows unasked.

    A permission covers no ask a `PERIOD_REDUCTION_UNSTATED` refusal named, since that refusal
    offered the change that answers it. Search giving no series for a read the ask rests on earns
    its decline only where no other call can put that right.
    """
    if decline.code in UNSUPPORTED_SLOT.read(view.state):
        return True
    if decline.ask_ref in REDUCTION_REFUSED_ASKS_SLOT.read(view.state):
        return False
    if decline.code in permitted:
        return True
    if decline.ask_ref is None or decline.code is not UnsupportedOperation.UNSUPPORTED_ASK:
        return False
    reason = DECLINE_REASONS_SLOT.read(view.state).get(decline.ask_ref)
    if reason is None:
        return False
    return reason in _FINAL_GAPS or UnsupportedOperation.NO_OPERATION_COVERS in permitted


_FINAL_GAPS = frozenset(gap.value for gap, mend in GAP_MENDS.items() if mend is Mend.NO_CALL)


def ask_list(asks: Sequence[int]) -> str:
    return " and ".join(str(ask) for ask in asks)


def _breakdown_decline_unearned(
    plan: Plan, view: SessionView, whole: Mapping[int, Collection[BreakdownWord]]
) -> dict[str, object] | None:
    """Refuse a `BREAKDOWN_NOT_KEPT` decline where a dataset requirement under the ask's answer can
    keep more of the parties, on the source it pins, than the answer's best output keeps.

    `plan` pins the sources as the planner named them (`statement`), since `PIN_SOURCES_SLOT` has a
    dataset under the spec_id its search returned. Carried declines are checked too: an amendment
    can move the answer to a source or an output that keeps the parties. A revision in code is not
    checked, as no model is there to take a decline out.
    """
    if view.revised_in_code():
        return None
    declines = [
        decline
        for decline in plan.declined
        if decline.code is UnsupportedOperation.BREAKDOWN_NOT_KEPT
    ]
    if not declines:
        return None
    dropped = roles_not_kept(plan, read_whole=whole)
    parties = {breakdown.ask: breakdown.by for breakdown in plan.ask_breakdowns}
    sources = PIN_SOURCES_SLOT.read(view.state)
    requirements = {requirement.id: requirement for requirement in plan.evidence_requirements}
    problems: list[str] = []
    held: dict[str, list[dict[str, object]]] = {"held_open": [], "held_named": []}
    for decline in declines:
        if decline.ask_ref is None:
            problems.append(
                "a `breakdown_not_kept` decline names no ask: give the number of the ask whose "
                "answer drops a party it breaks down by as `ask_ref`"
            )
            continue
        outputs = next((a.outputs for a in plan.answered if a.ask == decline.ask_ref), ())
        if decline.ask_ref not in dropped:
            problems.append(
                f"ask {decline.ask_ref}'s answer keeps every party the ask breaks down by, so "
                "it has no breakdown to decline"
            )
            continue
        by = parties[decline.ask_ref]
        holding = _holding_dropped(
            by,
            dropped[decline.ask_ref],
            whole.get(decline.ask_ref, ()),
            outputs,
            requirements,
            sources,
        )
        if holding is None:
            continue
        for key, roles in (("held_open", holding.open), ("held_named", holding.named)):
            held[key] += [
                {"ask": decline.ask_ref, "role": role, "spec_id": holding.spec_id} for role in roles
            ]
        root = holding.root
        stating = " and ".join(
            f"{role!r} in place of {word!r}" if word is not None else repr(role)
            for role, word in holding.to_state
        )
        together = [role for role in by if role in {*holding.open, *holding.named}]
        problems.append(
            f"{holding.spec_id}, which {root!r} pins for ask {decline.ask_ref}, can keep "
            f"{' and '.join(together)}: "
            + (f"state {stating} in {root!r}'s `across`, and " if stating else "")
            + f"keep {' and '.join(together)} to one output, with no aggregate summing "
            f"{'it' if len(together) == 1 else 'them'} away"
        )
    if not problems:
        return None
    return problem(
        ProblemCode.DECLINE_UNEARNED,
        f"`declined` names 'breakdown_not_kept', and this turn's search did not earn it: "
        f"{'; '.join(problems)}.",
        outcome=Outcome.INVALID_INPUT,
        detail={
            "operations": [UnsupportedOperation.BREAKDOWN_NOT_KEPT.value],
            "held_open": held["held_open"],
            **({"held_named": held["held_named"]} if held["held_named"] else {}),
        },
    )


@dataclass(frozen=True)
class _PinHolding:
    """The parties of an ask a dataset requirement can keep on the source it pins.

    `open` are those the source leaves open and `named` those the requirement names members for.
    `to_state` pairs each open party `across` does not name with the `across` word it replaces, if
    any.
    """

    root: str
    spec_id: str
    open: tuple[str, ...]
    named: tuple[str, ...]
    to_state: tuple[tuple[str, str | None], ...]


def breakdowns_to_keep(
    breakdowns: Sequence[AskBreakdown],
    answered: Sequence[AskAnswer],
    requirements: Sequence[EvidenceRequirement],
    sources: SourceReadings,
) -> list[AskBreakdown]:
    """`breakdowns` without each word for a side the ask's answer reads one country or agency on,
    since that party's figure is the whole list. A lone region or group keeps the word, since it
    has countries the answer leaves out. Only the pinned source tells the two apart.
    """
    by_id = {requirement.id: requirement for requirement in requirements}
    outputs = {answer.ask: answer.outputs for answer in answered}
    kept: list[AskBreakdown] = []
    for breakdown in breakdowns:
        roots = _roots_of(outputs.get(breakdown.ask, ()), by_id)
        by = tuple(
            word
            for word in breakdown.by
            if (lone := _lone_party(roots, word, sources)) is None or _is_set(lone, word)
        )
        if by or breakdown.over:
            kept.append(breakdown.model_copy(update={"by": by}))
    return kept


def sets_read_whole(
    breakdowns: Sequence[AskBreakdown],
    answered: Sequence[AskAnswer],
    requirements: Sequence[EvidenceRequirement],
    sources: SourceReadings,
    *,
    declined: Collection[int] = (),
) -> dict[int, tuple[BreakdownWord, ...]]:
    """The words of each ask whose side its answer reads as one region's or group's figure, listing
    none of its countries.

    The plan being amended declines the breakdown of each ask in `declined`. A side such an ask
    names one party on, in a source stating no party for the name, is still a set, as after a card
    switch to a count Search has not described.
    """
    by_id = {requirement.id: requirement for requirement in requirements}
    outputs = {answer.ask: answer.outputs for answer in answered}
    whole: dict[int, tuple[BreakdownWord, ...]] = {}
    for breakdown in breakdowns:
        roots = _roots_of(outputs.get(breakdown.ask, ()), by_id)
        words = tuple(
            word
            for word in breakdown.by
            if (
                _is_set(lone, word)
                if (lone := _lone_party(roots, word, sources)) is not None
                else breakdown.ask in declined and _party_unread(roots, word, sources)
            )
        )
        if words:
            whole[breakdown.ask] = words
    return whole


def with_breakdown_declines(plan: Plan, whole: Mapping[int, Collection[BreakdownWord]]) -> Plan:
    """A revision made in code has no model to add a `BREAKDOWN_NOT_KEPT` decline or take one out."""
    dropped = roles_not_kept(plan, read_whole=whole)
    code = UnsupportedOperation.BREAKDOWN_NOT_KEPT
    kept = [
        decline
        for decline in plan.declined
        if decline.code is not code or decline.ask_ref is None or decline.ask_ref in dropped
    ]
    declining = {decline.ask_ref for decline in kept if decline.code is code}
    added = [
        Decline(ask=plan.asks[answer.ask], code=code, ask_ref=answer.ask)
        for answer in plan.answered
        if answer.ask in dropped and answer.ask not in declining
    ]
    if added:
        kept = sorted([*kept, *added], key=lambda d: -1 if d.ask_ref is None else d.ask_ref)
    return plan.model_copy(update={"declined": tuple(kept)})


def sides_held(
    dropped: Mapping[int, Collection[str]],
    breakdowns: Sequence[AskBreakdown],
    answered: Sequence[AskAnswer],
    requirements: Sequence[EvidenceRequirement],
    whole: Mapping[int, Collection[BreakdownWord]],
    pins: Mapping[str, PinSource],
) -> dict[int, tuple[str, ...]]:
    """The parties of each ask of `dropped` that a dataset requirement under its answer can keep.
    Must agree with `_breakdown_decline_unearned`, which refuses the decline of any ask that has
    one.
    """
    by_id = {requirement.id: requirement for requirement in requirements}
    outputs = {answer.ask: answer.outputs for answer in answered}
    held: dict[int, tuple[str, ...]] = {}
    for breakdown in breakdowns:
        ask = breakdown.ask
        if ask not in dropped:
            continue
        holding = _holding_dropped(
            breakdown.by, dropped[ask], whole.get(ask, ()), outputs.get(ask, ()), by_id, pins
        )
        if holding is not None:
            held[ask] = tuple(
                word for word in breakdown.by if word in {*holding.open, *holding.named}
            )
    return held


def _roots_of(
    outputs: Iterable[str], requirements: Mapping[str, EvidenceRequirement]
) -> list[DatasetRequirement]:
    return [
        root
        for output in outputs
        if output in requirements
        for root_id in sorted(dataset_roots(requirements, output))
        if isinstance(root := requirements[root_id], DatasetRequirement)
    ]


class _LoneParty(NamedTuple):
    """The one party an answer reads on a side. `is_set` also covers the published total of a set."""

    ref: str
    is_set: bool


def _party_refs(entity: Entity, source: SelectedSource) -> tuple[str, ...]:
    return tuple(party.ref for party in own_parties(entity, source))


def _is_set(lone: _LoneParty, word: BreakdownWord) -> bool:
    """Whether `lone`, read on the side of `word`, is a set of countries. On the receiving side any
    party but a country is one. On the giving side only one its source states as a set is, since
    an agency is no country and has no members.
    """
    return not is_country(lone.ref) and (
        lone.is_set or same_party(flow_word(COUNTRY), flow_word(word))
    )


def _named_alone(root: DatasetRequirement, word: BreakdownWord) -> Entity | None:
    """A place named with no role is on the side receiving the flow."""
    side = flow_word(word)
    receiving = same_party(flow_word(COUNTRY), side)
    named = [
        entity
        for entity in root.entities
        if (receiving if entity.role is None else same_party(side, entity.role))
    ]
    opened = any(
        same_party(side, held) or (receiving and across_party(held) == "place")
        for held in root.across
    )
    return None if opened or len(named) != 1 or named[0].members else named[0]


def _party_unread(
    roots: Sequence[DatasetRequirement], word: BreakdownWord, sources: SourceReadings
) -> bool:
    """Whether `roots` name one party on the side of `word` that some source does not identify."""
    unread = False
    for root in roots:
        if (entity := _named_alone(root, word)) is None:
            return False
        source = sources.get(root.source_spec_id) if root.source_spec_id is not None else None
        unread = unread or source is None or not _party_refs(entity, source)
    return unread


def _lone_party(
    roots: Sequence[DatasetRequirement], word: BreakdownWord, sources: SourceReadings
) -> _LoneParty | None:
    """The one party every one of `roots` names on the side of `word`, or `None`."""
    refs: set[str] = set()
    is_set = False
    for root in roots:
        entity = _named_alone(root, word)
        source = sources.get(root.source_spec_id) if root.source_spec_id is not None else None
        if entity is None or source is None:
            return None
        members = _party_refs(entity, source)
        if len(members) != 1:
            return None
        [ref] = members
        refs.add(ref)
        # One source can state a set another names as a plain party.
        is_set = is_set or any(ref in (group.ref, group.total) for group in source.groups)
    return _LoneParty(refs.pop(), is_set) if len(refs) == 1 else None


def _holding_dropped(
    by: Sequence[BreakdownWord],
    dropped: Collection[str],
    whole: Collection[BreakdownWord],
    outputs: Sequence[str],
    requirements: Mapping[str, EvidenceRequirement],
    pins: Mapping[str, PinSource],
) -> _PinHolding | None:
    """A side read `whole`, as a set's figure, names no member to keep."""
    members = tuple(word for word in by if word not in whole)
    kept = sum(word not in dropped for word in members)
    return _answer_pin_holding(requirements, outputs, pins, members, kept=kept)


def _answer_pin_holding(
    requirements: Mapping[str, EvidenceRequirement],
    outputs: Sequence[str],
    sources: Mapping[str, PinSource],
    by: Sequence[BreakdownWord],
    *,
    kept: int,
) -> _PinHolding | None:
    """The dataset requirement under `outputs` that keeps the most parties of `by`, when more than
    `kept`.

    A flow has one party on each side, so words match by side: a search that asked for "donor" asked
    for the creditor of a debt flow. Places named with no role close the place axis, and keep
    `country` unless they are one place named alone. `open_axes_for` has to cover the open parties
    as one set, since one of two open parties alone leaves the other uncovered.

    A missing link (no answer, no pin, no block here, a source the search did not settle on) names
    no holder, so the decline stands.
    """
    best: _PinHolding | None = None
    most = kept
    roots = sorted({root for output in outputs for root in dataset_roots(requirements, output)})
    for root_id in roots:
        root = requirements[root_id]
        if not isinstance(root, DatasetRequirement) or root.source_spec_id is None:
            continue
        source = sources.get(root.source_spec_id)
        if source is None or not source.settled or source.block is None:
            continue
        open_axes = _open_entity_axes(source)
        sides: dict[str, Party | None] = {
            word: _country_lands_on(root, open_axes) if word == COUNTRY else flow_side(word)
            for word in by
        }
        named_roles = [entity.role for entity in root.entities if entity.role is not None]
        places = [entity for entity in root.entities if entity.role is None]
        places_kept = len(places) > 1 or any(entity.members for entity in places)
        named = tuple(
            word
            for word in by
            if (
                places_kept if sides[word] == "place" else party_among(flow_word(word), named_roles)
            )
        )
        named_sides: set[Party] = {
            side for role in named_roles if (side := flow_side(role)) is not None
        }
        if places and "place" in sides.values():
            named_sides.add("place")
        axes = [axis for axis in open_axes if _axis_party(axis) not in named_sides]
        open_sides = {_axis_party(axis) for axis in axes if axis.member_count != 1}
        covers = _sides_covered(root.across, axes)
        if COUNTRY in sides:
            # A place word no axis was matched to stands for the ask's `country`.
            covers = {
                word: sides[COUNTRY] if side is None and across_party(word) == "place" else side
                for word, side in covers.items()
            }
        candidates = tuple(
            word
            for word in by
            if word not in named
            and (side := sides[word]) in open_sides
            and (
                side in covers.values()
                or not source.asked_roles
                or party_among(flow_word(word), source.asked_roles)
            )
        )
        stated = {sides[word]: word for word in reversed(candidates)}
        restated = dict.fromkeys(
            (*(stated.get(covers[word], word) for word in root.across), *candidates)
        )
        if restated and isinstance(open_axes_for(tuple(restated), axes), str):
            candidates = ()
        if len(named) + len(candidates) <= most:
            continue
        most = len(named) + len(candidates)
        replaced = {side: word for word, side in reversed(covers.items()) if side is not None}
        best = _PinHolding(
            root=root_id,
            spec_id=root.source_spec_id,
            open=candidates,
            named=named,
            to_state=tuple(
                (word, replaced.get(sides[word]))
                for word in candidates
                if not (
                    sides[word] in replaced if word == COUNTRY else party_among(word, root.across)
                )
            ),
        )
    return best


def _open_entity_axes(source: PinSource) -> tuple[OpenEntityAxis, ...]:
    """The entity axes `source` leaves open, empty where its block does not read as a source."""
    try:
        read = block_source(source.block or {}, definition=source.definition)
    except ValueError:
        return ()
    return read.open_entity_axes or ()


def _country_lands_on(root: DatasetRequirement, open_axes: Sequence[OpenEntityAxis]) -> Party:
    """The party an ask's `country` names on the source `root` pins. Where the receiving axis is
    open and the place axis is not, it is the receiving party, since an entity named with no role
    is then bound on another axis.
    """
    held = {_axis_party(axis) for axis in open_axes if axis.member_count != 1}
    if "place" in held:
        return "place"
    if "receiving" not in held and any(entity.role is None for entity in root.entities):
        return "place"
    return "receiving"


def _axis_party(axis: OpenEntityAxis) -> Party:
    return flow_side(axis.column) or "place"


def _sides_covered(
    across: Sequence[str], axes: Sequence[OpenEntityAxis]
) -> dict[str, Party | None]:
    """Where `across` does not fit `axes`, a party word covers its side and a place word none."""
    if not across:
        return {}
    fit = open_axes_for(across, axes)
    if isinstance(fit, str):
        return {
            word: None if (party := across_party(word)) == "place" else party for word in across
        }
    return {word: _axis_party(axis) for word, axis in zip(across, fit, strict=True)}


def _nothing_to_plan(plan: Plan, view: SessionView) -> dict[str, object] | None:
    """The answer for a plan that declines every ask and states nothing else. An optional decline of
    incompatible sources leaves their separate figures to show, so it alone cannot close the
    entry.
    """
    terminal = TERMINAL_DECLINES_SLOT.read(view.state)
    if not plan.declined or not all(
        _declinable(decline, view, permitted=terminal) for decline in plan.declined
    ):
        return None
    reasons = DECLINE_REASONS_SLOT.read(view.state)
    return problem(
        ProblemCode.NOTHING_TO_PLAN,
        "Nothing in the question can be planned once its unsupported asks are declined.",
        outcome=Outcome.REFUSED,
        detail={
            "declined": [
                decline.model_dump(mode="json")
                | ({"reason": reasons[ask]} if (ask := decline.ask_ref) in reasons else {})
                for decline in plan.declined
            ]
        },
    )


COMBINE_OPTION = "add them"

# Each `id` is what the user's pick comes back as, and Studio shows each `label`.
COMBINATION_OPTIONS: tuple[dict[str, str], ...] = (
    {"id": COMBINE_OPTION, "label": "Add them into one total"},
    {"id": "show them separately", "label": "Show them side by side, without adding them"},
)


def _combination_ask() -> Action:
    return Action(
        call=PLANNER_ASK,
        arguments={"options": [dict(option) for option in COMBINATION_OPTIONS]},
        needs=("message",),
    )


def _choice_not_offered(
    plan: Plan, referral: Referral | None, view: SessionView
) -> dict[str, object] | None:
    """Refuse a pin a pending `choice_required` referral did not offer. Pinning nothing passes,
    except where `_withheld_scope_dropped` refuses it. An `entity_name_ambiguous` referral offers
    graph nodes and no sources, so it leaves every pin as it is.
    """
    if (
        referral is None
        or referral.outcome is not Outcome.CHOICE_REQUIRED
        or referral.kind is ReferralKind.ENTITY_NAME_AMBIGUOUS
    ):
        return None
    for requirement_id, candidates in referral.offered().items():
        try:
            requirement = plan.requirement(requirement_id)
        except KeyError:
            continue
        if not isinstance(requirement, DatasetRequirement):
            continue
        if requirement.source_spec_id is None:
            refused = _withheld_scope_dropped(requirement, referral, view)
            if refused is not None:
                return refused
            continue
        offered = [candidate.spec_id for candidate in candidates]
        if requirement.source_spec_id in offered:
            continue
        return problem(
            ProblemCode.SOURCE_NOT_OFFERED,
            f"{requirement.id!r} pins {requirement.source_spec_id!r}, which the "
            f"{referral.kind.value} referral did not offer. Pin one of its candidates, put "
            "them to the user, or unpin the requirement and change what it asks for.",
            outcome=Outcome.REFUSED,
            detail={"requirement_id": requirement.id, "candidates": offered},
        )
    return None


def _withheld_scope_dropped(
    requirement: DatasetRequirement, referral: Referral, view: SessionView
) -> dict[str, object] | None:
    """Refuse `requirement`, stated unpinned with the search scope it had in the recorded plan,
    since the translator's search would find the sources `referral` withholds again.
    """
    if requirement.id == referral.requirement_id:
        withheld, repair = referral.withheld, referral.repair
    else:
        stale = next(
            (pin for pin in referral.stale_pins if pin.requirement_id == requirement.id), None
        )
        withheld, repair = (stale.withheld, stale.repair) if stale is not None else ((), None)
    recorded = load_plan(view.state)
    if not withheld or recorded is None:
        return None
    try:
        referred = recorded.requirement(requirement.id)
    except KeyError:
        return None
    if not isinstance(referred, DatasetRequirement) or (
        _search_scope(requirement) != _search_scope(referred)
    ):
        return None
    return problem(
        ProblemCode.SOURCE_NOT_OFFERED,
        f"{requirement.id!r} is unpinned but asks for what it asked before, so the search "
        "would find again the sources the referral withholds for dropping the pinned "
        "source's scope. "
        + (
            f"Make the referral's repair, {repair}, and propose again."
            if repair is not None
            else f"Ask the user through `{ASK_USER_NAME}` what to change."
        ),
        outcome=Outcome.REFUSED,
        detail={"requirement_id": requirement.id, "repair": repair},
    )


def _search_scope(
    requirement: DatasetRequirement,
) -> tuple[
    frozenset[tuple[str, str | None, bool]],
    frozenset[str],
    tuple[str | None, str | None, bool],
    str | None,
]:
    """The scope `search` is asked for `requirement`, equal for another order of entities or
    `across` words and for other words for one role. The named source must be normalised as
    Search matches words: casefold, punctuation as spaces, a leading "the" dropped and whitespace
    collapsed.
    """
    entities = frozenset(
        (
            " ".join(entity.name.casefold().split()),
            party_role(entity.role) if entity.role is not None else None,
            entity.members,
        )
        for entity in requirement.entities
    )
    source = None
    if requirement.source is not None:
        words = "".join(
            " " if unicodedata.category(char).startswith("P") else char
            for char in requirement.source.casefold()
        ).split()
        if len(words) > 1 and words[0] == "the":
            words = words[1:]
        source = " ".join(words)
    return (
        entities,
        frozenset(requirement_open_roles(requirement)),
        (source, requirement.source_ref, requirement.source_exclude),
        requirement.source_code,
    )


def pinned_sources(
    requirements: Iterable[EvidenceRequirement], sources: SourceReadings
) -> dict[str, SelectedSource]:
    return {
        requirement.source_spec_id: source
        for requirement in requirements
        if isinstance(requirement, DatasetRequirement)
        and requirement.source_spec_id is not None
        and (source := sources.get(requirement.source_spec_id)) is not None
    }


def _pinned_source(
    spec_id: str | None, view: SessionView, sources: SourceReadings
) -> SelectedSource | None:
    """The source `spec_id` pins, from a block the planner was shown or from the discovery log."""
    if spec_id is None:
        return None
    if sources.block(spec_id) is not None:
        return sources.get(spec_id)
    return load_log(view.state).recorded_source(spec_id)


def entity_refs(
    view: SessionView, sources: SourceReadings
) -> Callable[[DatasetRequirement | None, Entity], frozenset[str]]:
    """The graph refs `check_wholes_span_their_totals` compares an entity by. A group names its
    published total, or its members. A name its pin does not resolve has no ref and is compared
    by its name.
    """

    # `load_log` rebuilds the discovery log on every read, so this caches its source too.
    @functools.cache
    def source(spec_id: str) -> SelectedSource | None:
        return _pinned_source(spec_id, view, sources)

    def refs(dataset: DatasetRequirement | None, entity: Entity) -> frozenset[str]:
        if dataset is None or dataset.source_spec_id is None:
            return frozenset()
        pinned = source(dataset.source_spec_id)
        return frozenset() if pinned is None else frozenset(_party_refs(entity, pinned))

    return refs


class _SumDatasets(NamedTuple):
    """The datasets both sides of a `sum_of` read, and whether pins state them all. `provider_flows`
    says each is on `PROVIDER_ACCOUNT`: the OECD and ONE aid tables, whose skill says how they
    add up.
    """

    datasets: frozenset[str]
    stated: bool
    provider_flows: bool


def _sum_datasets(
    plan: Plan, requirement: SumOfRequirement, view: SessionView, sources: SourceReadings
) -> _SumDatasets:
    """The datasets both sides of `requirement` read in `plan`. Two sides whose dataset is not
    stated read one dataset only when they share the pin, or the requirement with the content it
    was asked about, so an unpinned one is named by its revision too.
    """
    datasets: set[str] = set()
    stated = True
    provider_flows = True
    pending = [requirement.left.input_id, requirement.right.input_id]
    while pending:
        read = plan.requirement(pending.pop())
        if isinstance(read, DatasetRequirement):
            source = _pinned_source(read.source_spec_id, view, sources)
            prior = PIN_SOURCES_SLOT.read(view.state).get(read.source_spec_id or "")
            dataset = (
                source.provenance_ref
                if source is not None
                else prior.provenance_ref
                if prior is not None
                else None
            )
            account = (
                source.provenance_account
                if source is not None
                else prior.provenance_account
                if prior is not None
                else None
            )
            if dataset is None:
                stated = False
                dataset = (
                    f"requirement:{read.id}:{requirement_revision(read)}"
                    if read.source_spec_id is None
                    else f"spec:{read.source_spec_id}"
                )
            if account != PROVIDER_ACCOUNT:
                provider_flows = False
            datasets.add(dataset)
        pending.extend(inputs_of(read))
    return _SumDatasets(frozenset(datasets), stated, provider_flows)


def _combination_unasked(
    plan: Plan, view: SessionView, *, previous: Plan | None, sources: SourceReadings
) -> dict[str, object] | None:
    """Refuse a `sum_of` of two datasets the user was not asked to combine.

    Whether they add up without counting a flow twice is the user's to settle: ODA loans count in
    both aid and debt flows. A `user` decision is the model's claim, so it settles nothing without
    the user's latest pick for this sum over these datasets.

    A later Studio turn has no pick on record, so a sum `previous` states with the same datasets and
    `user` decisions passes, unless a combination ask in this session was answered with anything but
    `COMBINE_OPTION`. `plan` pins the sources the planner named, since no store records a windowed
    copy's dataset until the plan is recorded.
    """
    picks, declined = view.combination_picks()
    for requirement in plan.evidence_requirements:
        if not isinstance(requirement, SumOfRequirement):
            continue
        datasets, stated, provider_flows = _sum_datasets(plan, requirement, view, sources)
        if stated and (len(datasets) == 1 or provider_flows):
            continue
        consent = _consenting_decisions(plan, requirement)
        pick = picks.get((requirement.id, datasets))
        if consent and pick == COMBINE_OPTION:
            continue
        if (
            consent
            and previous is not None
            and not declined
            and requirement in previous.evidence_requirements
            and _sum_datasets(previous, requirement, view, sources).datasets == datasets
            and _consenting_decisions(previous, requirement) == consent
        ):
            continue
        return problem(
            ProblemCode.COMBINATION_UNASKED,
            f"{requirement.id!r} adds two datasets, and whether they add up without "
            "counting a flow twice is the user's to decide: ODA loans, for one, count in "
            f"both aid and debt flows. Ask the user through `{ASK_USER_NAME}` "
            "with this action's `options` unchanged and a `message` naming that overlap. "
            f"If they pick {COMBINE_OPTION!r}, cite a `Decision` resolved by `user` whose "
            "`options` are those option ids and whose `chosen` is the one they picked; "
            f"otherwise remove {requirement.id!r} and show the two series separately.",
            outcome=Outcome.REFUSED,
            action=_combination_ask(),
            detail={
                "requirement_id": requirement.id,
                "datasets": sorted(datasets),
            },
        )
    return None


def _consenting_decisions(plan: Plan, requirement: SumOfRequirement) -> dict[str, Decision]:
    return {
        decision.slot: decision
        for decision in plan.decisions
        if decision.slot in requirement.decision_ids
        and decision.resolved_by is ResolvedBy.USER
        and decision.chosen == COMBINE_OPTION
    }


def _source_ref_unpicked(
    plan: Plan, referral: Referral | None, view: SessionView, previous: Plan | None
) -> dict[str, object] | None:
    """Refuse a new source reference that is not a source option the user picked. The options are
    the open referral's candidates for the requirement's `source` wording, or for its
    `source_code` when more than one publisher has the code.
    """
    picked = view.answers_since_referral().picked
    for requirement in plan.evidence_requirements:
        if not isinstance(requirement, DatasetRequirement) or requirement.source_ref is None:
            continue
        old = (
            next((r for r in previous.evidence_requirements if r.id == requirement.id), None)
            if previous
            else None
        )
        if (
            isinstance(old, DatasetRequirement)
            and old.source_ref == requirement.source_ref
            and old.source == requirement.source
            and old.source_exclude == requirement.source_exclude
        ):
            continue
        asked = {
            " ".join(wording.casefold().split())
            for wording in (requirement.source, requirement.source_code)
            if wording is not None
        }
        offered = (
            {
                candidate.ref
                for group in referral.ambiguous_sources
                if " ".join(group.text.casefold().split()) in asked
                for candidate in group.candidates
            }
            if referral
            and referral.kind is ReferralKind.SOURCE_NAME_AMBIGUOUS
            and referral.requirement_id == requirement.id
            else set()
        )
        if requirement.source_ref not in picked or requirement.source_ref not in offered:
            return invalid_plan(
                "The source_ref must be a source reference Search offered and the user picked. Ask the user before resolving source ambiguity."
            )
    return None


def _kept_entities(
    previous: Plan | None, requirement_id: str
) -> set[tuple[str, str | None, str | None]]:
    if previous is None:
        return set()
    old = next((r for r in previous.evidence_requirements if r.id == requirement_id), None)
    if not isinstance(old, DatasetRequirement):
        return set()
    return {(e.name, e.role, e.dcid) for e in old.entities}


def stated_nodes(plan: Plan | None) -> dict[EntityKey, tuple[str, ...]]:
    names = _left_out_names(plan) if plan is not None else ()
    return {key: nodes for _, key, nodes in names if nodes}


def left_out_picks(view: SessionView, plan: Plan | None) -> dict[EntityKey, tuple[str, ...]]:
    """The graph nodes the user last picked for each name a sum leaves out or a filter keeps. An
    answer stands while the user is asked about the next name, and settles its name for every
    step. A pick for a party a read of `plan` is about is not one of them.
    """
    reads = {
        step.id
        for step in (plan.evidence_requirements if plan is not None else ())
        if isinstance(step, DatasetRequirement)
    }
    picked = map(picked_entity, view.answers_since_referral().picked_ever)
    return {one.entity: one.choices for one in picked if one and one.requirement_id not in reads}


def _left_out_dcid_unpicked(
    plan: Plan, view: SessionView, previous: Plan | None
) -> dict[str, object] | None:
    """Refuse nodes of a left-out or kept name that are neither the user's pick nor the previous
    plan's, or that differ between steps. A name the user picked no node for states none, and its
    resolve refers it to them.
    """
    picks = left_out_picks(view, plan)
    kept = stated_nodes(previous)
    first: dict[EntityKey, tuple[str, ...]] = {}
    for _, key, nodes in _left_out_names(plan):
        picked = picks.get(key)
        allowed = ((), kept.get(key, ())) if picked is None else (picked,)
        same = set(nodes) == set(first.setdefault(key, nodes))
        if not same or set(nodes) not in [set(each) for each in allowed]:
            stated = ", ".join(map(repr, nodes)) or "no node"
            return invalid_plan(
                f"The user has not picked {stated} for {key.name!r} (role {key.role!r}), which a "
                "step leaves out or keeps. State its dcid only as the user picked it, and the "
                "same in every step that names it."
            )
    return None


def left_out_unasked(existing: Plan, referral: Referral, view: SessionView) -> bool:
    """Whether the referral asks about a left-out or kept name, and the user has not replied."""
    return (
        referral.kind is ReferralKind.ENTITY_NAME_AMBIGUOUS
        and any(
            bool(members_named(step)) and step.id == referral.requirement_id
            for step in existing.evidence_requirements
        )
        and not view.user_spoke_since(existing.version)
    )


def _left_out_names(
    plan: Plan,
) -> Iterator[tuple[EvidenceRequirement, EntityKey, tuple[str, ...]]]:
    for step in plan.evidence_requirements:
        nodes: dict[EntityKey, tuple[str, ...]] = {}
        for one in members_named(step):
            key = EntityKey(name=one.name, role=one.role)
            nodes[key] = (*nodes.get(key, ()), *([] if one.dcid is None else [one.dcid]))
        for key, stated in nodes.items():
            yield step, key, stated


def _entity_dcid_unoffered(
    plan: Plan, referral: Referral | None, previous: Plan | None
) -> dict[str, object] | None:
    """Refuse a new entity `dcid` that is no graph node Search offered for that entity. The user
    need not have picked it, since the planner settles the choice when the question decides it. A
    candidate restated by a group's name offers no node, since Search refuses a pinned group
    asked for its members.
    """
    for requirement in plan.evidence_requirements:
        if not isinstance(requirement, DatasetRequirement):
            continue
        kept = _kept_entities(previous, requirement.id)
        readings: tuple[AmbiguousEntityReading, ...] = ()
        if (
            referral is not None
            and referral.kind is ReferralKind.ENTITY_NAME_AMBIGUOUS
            and referral.requirement_id == requirement.id
        ):
            readings = referral.ambiguous_entities
        for entity in requirement.entities:
            if entity.dcid is None or (entity.name, entity.role, entity.dcid) in kept:
                continue
            offered = {
                candidate.ref
                for reading in readings
                if reading.entity == EntityKey(name=entity.name, role=entity.role)
                for candidate in reading.candidates
                if candidate.restate_as is None
            }
            if entity.dcid not in offered:
                return invalid_plan(
                    "An entity's dcid must be a graph node an entity_name_ambiguous referral "
                    "offered for that entity. Leave dcid unset unless Search asked which node "
                    "the entity is."
                )
    return None


def _entity_dcid_unpicked(
    plan: Plan, referral: Referral | None, view: SessionView, previous: Plan | None
) -> dict[str, object] | None:
    """Refuse an entity that does not state the candidate the user picked for it.

    A pick names its requirement, so one made under an earlier referral still binds its reading when
    this referral offers it again. A reading an ask offered since this referral stays unsettled
    until the user answers. The planner settles a reading nobody asked about, and one the user
    answered in their words.
    """
    if referral is None or referral.kind is not ReferralKind.ENTITY_NAME_AMBIGUOUS:
        return None
    readings = {
        candidate.pick: (reading.entity, candidate)
        for reading in referral.ambiguous_entities
        for candidate in reading.candidates
    }
    answers = view.answers_since_referral()
    chosen = {
        readings[pick][0]: readings[pick][1] for pick in answers.picked_ever if pick in readings
    }
    held = {readings[pick][0] for pick in answers.unanswered if pick in readings} - chosen.keys()
    for requirement in plan.evidence_requirements:
        if (
            not isinstance(requirement, DatasetRequirement)
            or requirement.id != referral.requirement_id
        ):
            continue
        kept = _kept_entities(previous, requirement.id)
        for entity in requirement.entities:
            if (entity.name, entity.role, entity.dcid) in kept:
                continue
            if entity.dcid is not None:
                keys = [EntityKey(name=entity.name, role=entity.role)]
            elif not (keys := _restated(entity, referral.ambiguous_entities)):
                continue
            stated = (entity.dcid, None if entity.dcid is not None else entity.name)
            if any(
                key not in held and (key not in chosen or _stated_as(chosen[key]) == stated)
                for key in keys
            ):
                continue
            key = keys[0]
            if key in chosen:
                return invalid_plan(
                    f"The user picked {chosen[key].label!r} for the entity {key.name!r} "
                    f"(role {key.role!r}). State it with {_statement(chosen[key])}."
                )
            return invalid_plan(
                f"The user was asked which node the entity {key.name!r} "
                f"(role {key.role!r}) names and has not picked one. Leave its dcid "
                "unset or ask again; do not choose it for them."
            )
    return None


def _restated(entity: Entity, readings: Sequence[AmbiguousEntityReading]) -> list[EntityKey]:
    """The group's name replaces the reading's, so the match is on role and `restate_as`."""
    if entity.dcid is not None or not entity.members:
        return []
    return [
        reading.entity
        for reading in readings
        if reading.entity.role == entity.role
        and any(candidate.restate_as == entity.name for candidate in reading.candidates)
    ]


def _stated_as(candidate: EntityCandidate) -> tuple[str | None, str | None]:
    """The `(dcid, name)` an entity stating `candidate` has, the name only for a restated group."""
    if candidate.restate_as is None:
        return candidate.ref, None
    return None, candidate.restate_as


def _statement(candidate: EntityCandidate) -> str:
    if candidate.restate_as is None:
        return f"{candidate.ref!r} as its dcid"
    return f"the name {candidate.restate_as!r}, members true and no dcid"


def unrecordable(
    plan: Plan,
    view: SessionView,
    *,
    referral: Referral | None,
    stated: Plan,
    statement: Plan,
    previous: Plan | None,
    proposer: Proposer,
    sources: SourceReadings,
    whole: Mapping[int, Collection[BreakdownWord]],
) -> dict[str, object] | None:
    """The refusal for a built plan `propose_plan` may not record. A patch carries forward what it
    does not name, so the amended plan is checked whole.

    `stated` is the plan before its split and `_window_pins`. `statement` also has each requirement
    alignment moved pinned as the planner stated it. `referral` names the requirements the model
    wrote.
    """
    if not plan.evidence_requirements:
        return (
            _nothing_to_plan(plan, view)
            or _decline_unearned(plan, previous, view)
            or invalid_plan(
                "A plan states at least one evidence requirement: what data the answer "
                "rests on, citing the decisions that fixed it. State the requirements this "
                "question needs, or name the ones a patch removes in "
                "`removed_evidence_requirements`."
            )
        )
    return (
        _source_ref_unpicked(stated, referral, view, previous)
        or _entity_dcid_unoffered(stated, referral, previous)
        or _entity_dcid_unpicked(stated, referral, view, previous)
        or _left_out_dcid_unpicked(stated, view, previous)
        or _choice_not_offered(statement, referral, view)
        or _combination_unasked(statement, view, previous=previous, sources=sources)
        or _decline_unearned(plan, previous, view)
        or _breakdown_decline_unearned(statement, view, whole)
        or _decline_missing(plan, view, proposer)
        or _result_scope_unstated(plan, previous)
        or _rank_roles_expand(stated, sources)
        or _period_reduction_unstated(stated, view)
        or _held_back_years_read(stated, sources)
    )


def _rank_roles_expand(plan: Plan, sources: SourceReadings) -> dict[str, object] | None:
    """Plan validation admits a rank where each other role names one entity. A group read as its
    members, a source binding other parties too, an open axis `across` does not cover, or a pin
    whose source cannot be read still gives each ranked entity several rows.
    """
    by_id = {requirement.id: requirement for requirement in plan.evidence_requirements}
    for rank, role in rank_single_roles(plan):
        requirement = by_id.get(role.requirement_id)
        if not isinstance(requirement, DatasetRequirement):
            continue
        entity = next(entity for entity in requirement.entities if entity.role == role.role)
        spec_id = requirement.source_spec_id
        source = sources.get(spec_id) if spec_id is not None else None
        reason = _role_expansion(entity, requirement, source)
        if reason is not None:
            return invalid_plan(
                f"{rank.id!r} ranks by axis {rank.axis!r} with no reduction over "
                f"{requirement.id!r}, which reads one value per {rank.axis!r} only while "
                f"{entity.name!r} is one party and no other axis is open, but {reason}; state "
                "the reduction that collapses each entity's rows to one value"
            )
    return None


def _role_expansion(
    entity: Entity, requirement: DatasetRequirement, source: SelectedSource | None
) -> str | None:
    if source is None:
        return "its pinned source cannot be read"
    members = named_members(entity, source)
    if len(members) != 1:
        return f"the source binds {len(members)} parties to that name"
    bound = {one.ref for one in source.entities if one.role == members[0].role}
    if len(bound) != 1:
        return f"the source binds {len(bound)} parties on its column"
    covered = (
        open_axes_for(requirement.across, source.open_entity_axes) if requirement.across else ()
    )
    if source.open_entity_axes is None or isinstance(covered, str):
        return "the source's open axes cannot be matched to `across`"
    if any(axis not in covered and axis.member_count != 1 for axis in source.open_entity_axes):
        return "the source also leaves an axis open that `across` does not cover"
    return None


def _result_scope_unstated(plan: Plan, previous: Plan | None) -> dict[str, object] | None:
    """A result an aggregate lists by a party its ask totals across can be settled only by summing
    the party away. An ask `previous` answered the same way has no such entry.
    """
    gaps = unstated_result_scopes(plan, previous=previous)
    if not gaps:
        return None
    sentences = []
    for gap in gaps:
        answers = (
            f"answers ask {gap.ask} ({plan.asks[gap.ask]!r})"
            if gap.ask is not None
            else "is the plan's answer"
        )
        if gap.listed_at is not None:
            sentences.append(
                f"{gap.output_id!r} {answers} with one figure per {gap.role}, because "
                f"{gap.listed_at!r} totals by {gap.role}, and the ask totals across every "
                f"{gap.role}. Answer it from an aggregate that states no `by` for {gap.role!r}."
            )
            continue
        # Every calculation that keeps an open party past the shape checks reads
        # the years apart, so no result here takes one figure over them.
        pool = pooling_remedy(one_figure=False)
        sentences.append(
            f"{gap.output_id!r} {answers} with one figure per {gap.role}, because "
            f"{gap.dataset_id!r} reads every {gap.role} (`across`) and nothing sums them. "
            f"If the ask wants them taken together, total {gap.dataset_id!r} with reduction "
            f"`sum` and have any calculation read the total: {pool}, with `entity` in a "
            "per-year `group_by` to keep the entities it names apart. "
            f"If it wants a figure per {gap.role}, cite on "
            f"{gap.dataset_id!r} a decision whose `fixes` names `across`."
        )
    return problem(
        ProblemCode.RESULT_SCOPE_UNSTATED,
        " ".join(sentences),
        outcome=Outcome.INVALID_INPUT,
        detail={
            "gaps": [
                {
                    "requirement_id": gap.output_id,
                    "ask": gap.ask,
                    "role": gap.role,
                    "dataset_requirement_id": gap.dataset_id,
                }
                | ({"listed_at": gap.listed_at} if gap.listed_at is not None else {})
                for gap in gaps
            ]
        },
    )


class OneYear(StrEnum):
    """The change a `PERIOD_REDUCTION_UNSTATED` refusal offers to have a step read one year.

    Each edits the refused step alone, so no other result's years or inputs
    move (`one_year_followed`), save those of the refused
    steps it is offered together with. `WINDOW` sets a rank's own
    window to the year. `FILTER` has an aggregate read its own input through
    an `eq` filter on the year. The year is one every series keeps holding
    as newer data arrives (`YearsHeld.one_year`): the last one
    the step's input holds, fixed where that year is fixed or a fixed bound
    stops it, and rolling at the offset newer data moves it by otherwise,
    or that last year fixed where the rolling one gives a plan
    `_one_year_offered` does not pass. A change is offered
    only where the plan it gives, alone or with the changes it is offered
    together with, validates and retrieves every dataset over
    the window the refused plan does, so it meets no rule the refused plan
    did not and leaves every other result's years as they were.
    """

    WINDOW = "window"
    FILTER = "filter"


def _one_year_rolling(offset: int | None, *, rolls: str) -> str:
    if offset is None:
        return "`rolling` unset"
    year = "the newest year" if offset == 0 else f"the year {-offset} before the newest"
    return f"{rolls} at offset {offset}, so it keeps {year} as newer data arrives"


def _one_year_offer(
    change: OneYear, read: OneYearRead, together_with: Sequence[str]
) -> dict[str, object]:
    return {
        "change": change,
        "year": read.year,
        "offset": read.offset,
        "together_with": list(together_with),
    }


def _one_year_together(together_with: Sequence[str]) -> str:
    if not together_with:
        return ""
    steps = " and ".join(repr(step) for step in together_with)
    return (
        f" Make this change together with the one-year change offered to {steps}: the plan "
        "is admitted with all of them, and refused with any one alone."
    )


def _period_reduction_unstated(plan: Plan, view: SessionView) -> dict[str, object] | None:
    """Refuse every step that reduces across years for a result no ask across years asks for.

    Only in an amendment entry, where the planner reads the user's words, may the refusal offer to
    name the step in `across_years`. In `detail.gaps`, `one_year.offset` is `None` for a fixed year,
    and `together_with` lists the other steps whose changes the plan has to make with this one. The
    asks named are recorded for the rest of the planner entry, where no permission to decline
    unasked covers them.
    """
    gaps = unstated_period_reductions(plan)
    if not gaps:
        return None
    view.record_reduction_refused(ask for gap in gaps for ask in gap.asks)
    in_amendment_entry = AMENDMENT_ENTRY_SLOT.read(view.state)
    steps = {requirement.id: requirement for requirement in plan.evidence_requirements}
    sentences = []
    offered: list[dict[str, object] | None] = []
    kept: list[dict[str, object] | None] = []
    for gap in gaps:
        held = gap.held
        offer: dict[str, object] | None = None
        keep: dict[str, object] | None = None
        read = held.one_year
        years = held.phrase()
        step = repr(gap.step_id)
        output = repr(gap.output_id)
        result = "which" if gap.output_id == gap.step_id else f"and {output}, computed from it,"
        if gap.asks:
            answers = " and ".join(f"ask {ask} ({plan.asks[ask]!r})" for ask in gap.asks)
            unasked = (
                "That ask is not marked (across years) and does not ask"
                if len(gap.asks) == 1
                else "Those asks are not marked (across years) and do not ask"
            ) + " for one figure over those years"
        else:
            answers = "no ask"
            unasked = "No ask asks for that figure"
        reducing = steps[gap.step_id]
        if gap.asked_across and gap.asks:
            listed = "that ask's" if len(gap.asks) == 1 else "each of those asks'"
            remedies = (
                f"{step} also feeds an ask marked (across years), so keep it as it is. Answer "
                f"{answers} with a result of its own that keeps the years or reads one year, "
                f"and take {output} out of {listed} `answered` outputs."
            )
        elif gap.asked_across:
            remedies = (
                f"{step} also feeds an ask marked (across years), so keep it as it is and list "
                f"{output} in `answered` under an ask marked (across years) that it answers, "
                "or remove it."
            )
        elif isinstance(reducing, RankRequirement):
            keep = _keep_years(plan, gap.step_id, {"per_period": True})
            remedies = f"To keep the years, set `per_period` to true on {step}." if keep else ""
            if read is not None:
                offer = _one_year_offer(OneYear.WINDOW, read, gap.together_with)
                remedies += (
                    f" To read one year, set `window_start` and `window_end` on {step} to "
                    f"{read.year}, with "
                    f"{_one_year_rolling(read.offset, rolls='`rolling` naming both')}."
                    f"{_one_year_together(gap.together_with)}"
                )
            if in_amendment_entry:
                remedies += (
                    f" If the user's own words ask for one ranking over {years}, leave "
                    f"`per_period` false on {step} and name {step} in `across_years`."
                )
        else:
            assert isinstance(reducing, AggregateRequirement)
            kept_by = _years_kept(reducing)
            keep = _keep_years(plan, gap.step_id, {"group_by": kept_by})
            remedies = f"To keep the years, {_keep_the_years(reducing, kept_by)}." if keep else ""
            if read is not None:
                offer = _one_year_offer(OneYear.FILTER, read, gap.together_with)
                remedies += (
                    f" To read one year, have {step} read its input {reducing.input_id!r} "
                    f"through a `filter` whose `period_threshold` keeps {read.year} alone, with "
                    f"op `eq` and {_one_year_rolling(read.offset, rolls='`rolling`')}."
                    f"{_one_year_together(gap.together_with)}"
                )
            if in_amendment_entry:
                remedies += (
                    f" If the user's own words ask for one figure over {years}, name {step} "
                    "in `across_years`."
                )
        offered.append(offer)
        kept.append(keep)
        sentences.append(
            f"{step} reduces {years} to one figure, {result} answers {answers}. {unasked}. "
            f"{remedies.lstrip()}"
        )
    return problem(
        ProblemCode.PERIOD_REDUCTION_UNSTATED,
        " ".join(sentences),
        outcome=Outcome.INVALID_INPUT,
        detail={
            "gaps": [
                {
                    "requirement_id": gap.step_id,
                    "output_id": gap.output_id,
                    "asks": list(gap.asks),
                    "years": {"start": gap.held.years.start, "end": gap.held.years.end},
                    "follows_newest": gap.held.follows_newest,
                    "until": gap.held.until,
                    "dataset_requirement_id": gap.held.dataset_id,
                    "keep_years": keep_years,
                    "one_year": one_year,
                }
                for gap, keep_years, one_year in zip(gaps, kept, offered, strict=True)
            ]
        },
    )


class _HeldYearRead(NamedTuple):
    """`newest_complete` is the year before the earliest run the step's pins hold back."""

    requirement_id: str
    start: int
    end: int
    year: int
    run: HeldBack
    newest_complete: int
    field: Literal["period", "window_end"]

    def change(self) -> dict[str, object]:
        end = self.newest_complete
        if self.field == "period":
            return {"period": {"start": min(self.start, end), "end": end}}
        return {"window_start": min(self.start, end - 1), "window_end": end}


def _pin_held_back(spec_id: str | None, sources: SourceReadings) -> tuple[HeldBack, ...]:
    return () if spec_id is None else pin_block_held_back(sources.block(spec_id))


def _held_years_read(plan: Plan, sources: SourceReadings) -> list[_HeldYearRead]:
    """One entry per step of `plan` reading an unlicensed held-back year, at its first such year. A
    read whose years follow the newest data has none: dfo-apis leaves the held-back rows out of
    it.
    """
    licence = Licence(named=plan.named_years, projection=plan.projection_asked)
    by_id = {requirement.id: requirement for requirement in plan.evidence_requirements}
    found: list[_HeldYearRead] = []
    for requirement in plan.evidence_requirements:
        if not isinstance(requirement, DatasetRequirement) or requirement.follows_newest:
            continue
        period = requirement.period
        spec_id = requirement.source_spec_id
        runs = _pin_held_back(spec_id, sources)
        hit = unlicensed_year(period.start, period.end, licence=licence, runs=runs)
        if hit is not None:
            newest = min(run.start_year for run in runs) - 1
            found.append(
                _HeldYearRead(requirement.id, period.start, period.end, *hit, newest, "period")
            )
    for requirement in plan.evidence_requirements:
        if not isinstance(requirement, GrowthRequirement):
            continue
        rolling = requirement.rolling
        ends = [
            year
            for year, rolls in (
                (requirement.window_start, rolling is not None and rolling.window_start),
                (requirement.window_end, rolling is not None and rolling.window_end),
            )
            if not rolls
        ]
        runs = [
            run
            for root in sorted(dataset_roots(by_id, requirement.input_id))
            for run in _pin_held_back(cast(DatasetRequirement, by_id[root]).source_spec_id, sources)
        ]
        window = (requirement.window_start, requirement.window_end)
        hit = next(
            (
                (year, run)
                for year in ends
                for run in runs
                if run.start_year <= year <= run.end_year
                and not endpoint_licensed(year, run, window=window, licence=licence)
            ),
            None,
        )
        if hit is not None:
            newest = min(run.start_year for run in runs) - 1
            found.append(
                _HeldYearRead(
                    requirement.id,
                    requirement.window_start,
                    requirement.window_end,
                    *hit,
                    newest,
                    "window_end",
                )
            )
    return found


def _years_phrase(start: int, end: int) -> str:
    return str(start) if start == end else f"{start} to {end}"


def _held_year_sentence(read: _HeldYearRead) -> str:
    step = repr(read.requirement_id)
    source = read.run.source_name or read.run.source
    held = _years_phrase(read.run.start_year, read.run.end_year)
    end = read.newest_complete
    field = "its `period`" if read.field == "period" else "its window"
    if read.run.kind == "partial":
        why = (
            f"{source} has reported {held} only in part, and the user's words do not name "
            f"{read.year}"
        )
    else:
        why = (
            f"{source}'s figures for {held} are projections, and the user's words neither "
            "ask about the future nor name a projected year"
        )
    return (
        f"{step} reads {_years_phrase(read.start, read.end)}, and {why}. End {field} at "
        f"{end}, the newest complete year."
    )


def _held_back_years_read(plan: Plan, sources: SourceReadings) -> dict[str, object] | None:
    """Refuse every step reading a year a source holds back, as partly reported or projected, that
    the user's words do not license. The code is `PERIOD_PROJECTED_UNASKED` only where every step
    refused reads a projected year.
    """
    reads = _held_years_read(plan, sources)
    if not reads:
        return None
    code = (
        ProblemCode.PERIOD_PARTIAL_UNNAMED
        if any(read.run.kind == "partial" for read in reads)
        else ProblemCode.PERIOD_PROJECTED_UNASKED
    )
    return problem(
        code,
        " ".join(_held_year_sentence(read) for read in reads),
        outcome=Outcome.INVALID_INPUT,
        detail={
            "gaps": [
                {
                    "requirement_id": read.requirement_id,
                    "held": read.run.kind,
                    "period": {"start": read.start, "end": read.end},
                    "newest_complete": read.newest_complete,
                    "change": read.change(),
                }
                for read in reads
            ]
        },
    )


def _years_kept(aggregate: AggregateRequirement) -> tuple[GroupBy, ...]:
    """At the `MAX_GROUP_BY` cap `period` replaces `breakdown`, whose codes `entity` already keeps."""
    if len(aggregate.group_by) < MAX_GROUP_BY:
        return (*aggregate.group_by, GroupBy.PERIOD)
    assert set(aggregate.group_by) == {GroupBy.ENTITY, GroupBy.BREAKDOWN}
    return (GroupBy.ENTITY, GroupBy.PERIOD)


def _keep_years(plan: Plan, step_id: str, change: dict[str, object]) -> dict[str, object] | None:
    """`None` where the plan fails, as when a cited decision fixes `group_by` or `per_period`."""
    if not keep_years_admits(plan, step_id, change):
        return None
    return to_jsonable_python(change)


def _keep_the_years(aggregate: AggregateRequirement, kept: tuple[GroupBy, ...]) -> str:
    step = repr(aggregate.id)
    if kept == (*aggregate.group_by, GroupBy.PERIOD):
        return f"add `period` to the `group_by` of {step}"
    return (
        f"group {step} by `entity` and `period`: `entity` keeps the breakdown's codes too, "
        "and a group names two columns at most"
    )


def repinned_decisions(
    decisions: Sequence[Decision],
    requirements: Sequence[EvidenceRequirement],
    *,
    decision_pins: Mapping[str, str],
    requirement_pins: Mapping[str, str],
    slots: Mapping[str, str] = {},
) -> tuple[list[Decision], list[EvidenceRequirement]]:
    """`decisions` and `requirements` with each source pin moved as the maps say. `slots` moves a
    decision `propose_plan` wrote for a pin, and every citation of it, so it stays one code
    wrote. A measure or scope choice keeps its options, since each reads the same over any
    period.
    """
    moved_decisions: list[Decision] = []
    for decision in decisions:
        if decision.fixes is None or decision.slot not in decision_pins:
            moved_decisions.append(decision)
            continue
        pin = decision_pins[decision.slot]
        update: dict[str, object] = {
            "fixes": decision.fixes.model_copy(update={"source_spec_id": pin})
        }
        if (is_search_pin(decision) or is_scope_choice(decision)) and decision.slot in slots:
            update["slot"] = slots[decision.slot]
        moved_decisions.append(decision.model_copy(update=update))
    moved_requirements: list[EvidenceRequirement] = []
    for requirement in requirements:
        update = {}
        if isinstance(requirement, DatasetRequirement) and requirement.id in requirement_pins:
            update["source_spec_id"] = requirement_pins[requirement.id]
        if slots.keys() & set(requirement.decision_ids):
            update["decision_ids"] = tuple(
                slots.get(slot, slot) for slot in requirement.decision_ids
            )
        moved_requirements.append(requirement.model_copy(update=update) if update else requirement)
    return moved_decisions, moved_requirements


def statement(
    plan: Plan, *, to_origin: Mapping[str, str], alignments: Mapping[str, AlignedInput]
) -> Plan:
    """The model is shown no copy the split added, so a patch naming a copy's id names a new
    requirement. Windowed copies move back first, since a copy of a compile maps to the compile
    by spec_id.
    """
    plan = unwindowed(authored(plan), to_origin)
    if not alignments:
        return plan
    return plan.model_copy(
        update={
            "evidence_requirements": tuple(
                unaligned_requirement(requirement, alignments)
                for requirement in plan.evidence_requirements
            )
        }
    )


def unwindowed(plan: Plan, to_origin: Mapping[str, str]) -> Plan:
    if not to_origin:
        return plan
    decisions, requirements = unwindowed_pins(
        plan.decisions,
        plan.evidence_requirements,
        to_origin,
        slots=unwindowed_slots(to_origin),
    )
    return plan.model_copy(
        update={"decisions": tuple(decisions), "evidence_requirements": tuple(requirements)}
    )


def unwindowed_pins(
    decisions: Sequence[Decision],
    requirements: Sequence[EvidenceRequirement],
    to_origin: Mapping[str, str],
    *,
    slots: Mapping[str, str],
) -> tuple[list[Decision], list[EvidenceRequirement]]:
    """Move every pin of a windowed copy back to the pin it copies. The planner was shown only that
    pin's spec_id, so a patch and the plan it amends always agree on what they pin.
    """
    return repinned_decisions(
        decisions,
        requirements,
        decision_pins={
            decision.slot: origin
            for decision in decisions
            if decision.fixes is not None
            and (origin := to_origin.get(decision.fixes.source_spec_id or ""))
        },
        requirement_pins={
            requirement.id: origin
            for requirement in requirements
            if isinstance(requirement, DatasetRequirement)
            and (origin := to_origin.get(requirement.source_spec_id or ""))
        },
        slots=slots,
    )


def canonical_pins(
    requirements: Sequence[EvidenceRequirement], ids: Mapping[str, object]
) -> tuple[dict[str, str], dict[str, object] | None]:
    """The moves from each version 1 id `requirements` pin to its `/v2` dataset, or the refusal of
    the first pinned dataset dfo-apis refused to import. Earlier messages keep the ids they were
    written with, so the model can pin one from before the conversion.
    """
    moves: dict[str, str] = {}
    for requirement in requirements:
        if not isinstance(requirement, DatasetRequirement) or requirement.source_spec_id is None:
            continue
        pin = requirement.source_spec_id
        try:
            moved = canonical_in(ids, pin)
        except HistoryOnlyError as exc:
            return {}, problem(
                ProblemCode.SOURCE_NOT_OFFERED,
                f"{requirement.id!r} pins {pin!r}, which is no longer served ({exc.refused}). "
                "Search again for the data, or unpin the requirement.",
                outcome=Outcome.REFUSED,
                detail={"requirement_id": requirement.id, "spec_id": pin, "refused": exc.code},
            )
        if moved != pin:
            moves[pin] = moved
    return moves, None


def unwindowed_slots(to_origin: Mapping[str, str]) -> dict[str, str]:
    return {
        slot: moved
        for copy, origin in to_origin.items()
        for slot, moved in pin_slot_moves(copy, origin).items()
    }
