"""Run the translator's discover-then-compile loop as code, spending no model turn.

Each step is a function of data the process already has. An operation's id is the id of the
requirement it carries out, so every input field, which names a requirement, names the right
operation too. Several candidate sources close the call on a referral: this loop must not pick one.

Every stop is a typed referral. A translation that fails again with the issues it failed with before
is marked `repeated`, so the planner learns the plan did not change where it failed.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, cast

import rfc8785
from common.canonical import canonical_digest

from harness.pipeline.results import Action, Outcome, ProblemCode, problem
from harness.pipeline.surface.tool_surface import ToolSchema, ToolSurfaceUnavailableError
from harness.pipeline.translation.discovery.describe import current_draft
from harness.pipeline.translation.discovery.log import dataset_keys, load_log
from harness.pipeline.translation.referral import ReferralKind
from harness.plan.model.plan import Plan
from harness.plan.model.requirements import (
    AggregateRequirement,
    ComparisonRequirement,
    DatasetRequirement,
    EvidenceRequirement,
    FilterRequirement,
    GrowthRequirement,
    JoinRequirement,
    QuotientRequirement,
    RankRequirement,
    ShareOfRequirement,
    SumOfRequirement,
    inputs_of,
)
from harness.plan.state.slot import SessionState, Slot, tuple_of
from harness.plan.terms.operations import (
    AggregateOperation,
    CompareOperation,
    FilterOperation,
    GrowthOperation,
    JoinOperation,
    Operation,
    QuotientOfOperation,
    RankOperation,
    RetrieveOperation,
    ShareOfOperation,
    Side,
    SumOfOperation,
    Translation,
)

# A determinate fix is applied at most once per issue class, so few rounds suffice. This bounds
# `propose_operations`, not searches.
MAX_ROUNDS = 4

DiscoverSource = Callable[..., Awaitable[dict[str, object]]]
ProposeOperations = Callable[..., Awaitable[dict[str, object]]]
ReturnToPlanner = Callable[..., dict[str, object]]
ListTools = Callable[[], Awaitable[list[ToolSchema]]]


@dataclass(frozen=True)
class TranslatorCore:
    discover_source: DiscoverSource
    propose_operations: ProposeOperations
    return_to_planner: ReturnToPlanner
    list_tools: ListTools


# The fingerprint of every translation that failed to compile with no fix this loop applies itself,
# in the planner's current entry. An entry's start clears it, so an ask-the-user resume keeps it.
COMPILE_FAILURES_STATE_KEY = "translator:compile_failures"
COMPILE_FAILURES_SLOT: Final[Slot[tuple[Any, ...], Sequence[Any]]] = Slot(
    COMPILE_FAILURES_STATE_KEY, load=tuple_of
)


def build_translation(plan: Plan, discovered: Mapping[str, str]) -> Translation:
    """Build the `Translation` of a plan from each dataset requirement's discovered `spec_id`.

    The terminal operations are the requirements nothing reads, then every other one `plan.answered`
    names. `run_translate` checks first that every requirement's type has a builder.

    Raises `KeyError` when a dataset requirement is missing from `discovered`.
    """
    operations: list[Operation] = [
        _operation_for(requirement, discovered) for requirement in plan.evidence_requirements
    ]
    read_ids = {
        input_id
        for requirement in plan.evidence_requirements
        for input_id in inputs_of(requirement)
    }
    answered = {output for answer in plan.answered for output in answer.outputs}
    terminal = tuple(
        requirement.id
        for requirement in plan.evidence_requirements
        if requirement.id not in read_ids or requirement.id in answered
    )
    return Translation(operations=tuple(operations), terminal=terminal)


def _side(input_id: str, entity: str | None) -> Side:
    return Side(input=input_id, entity=entity)


def _retrieve(requirement: DatasetRequirement, discovered: Mapping[str, str]) -> Operation:
    return RetrieveOperation(
        id=requirement.id, requirement_id=requirement.id, spec_id=discovered[requirement.id]
    )


def _aggregate(requirement: AggregateRequirement, discovered: Mapping[str, str]) -> Operation:
    del discovered
    return AggregateOperation(
        id=requirement.id,
        requirement_id=requirement.id,
        input=requirement.input_id,
        reduction=requirement.reduction,
        group_by=requirement.group_by,
        by=requirement.by,
        without=requirement.without,
    )


def _growth(requirement: GrowthRequirement, discovered: Mapping[str, str]) -> Operation:
    del discovered
    return GrowthOperation(
        id=requirement.id,
        requirement_id=requirement.id,
        input=requirement.input_id,
        window_start=requirement.window_start,
        window_end=requirement.window_end,
        change=requirement.change,
        rolling=requirement.rolling,
    )


def _compare(requirement: ComparisonRequirement, discovered: Mapping[str, str]) -> Operation:
    """analysis-mcp's `compare` subtracts the left slice from the right, so the subtrahend goes on
    the left and the minuend on the right.
    """
    del discovered
    return CompareOperation(
        id=requirement.id,
        requirement_id=requirement.id,
        left=_side(requirement.subtrahend.input_id, requirement.subtrahend.entity),
        right=_side(requirement.minuend.input_id, requirement.minuend.entity),
    )


def _sum_of(requirement: SumOfRequirement, discovered: Mapping[str, str]) -> Operation:
    del discovered
    return SumOfOperation(
        id=requirement.id,
        requirement_id=requirement.id,
        left=_side(requirement.left.input_id, requirement.left.entity),
        right=_side(requirement.right.input_id, requirement.right.entity),
    )


def _rank(requirement: RankRequirement, discovered: Mapping[str, str]) -> Operation:
    del discovered
    return RankOperation(
        id=requirement.id,
        requirement_id=requirement.id,
        input=requirement.input_id,
        direction=requirement.direction,
        among=requirement.among,
        axis=requirement.axis,
        reduction=requirement.reduction,
        window_start=requirement.window_start,
        window_end=requirement.window_end,
        per_period=requirement.per_period,
        limit=requirement.limit,
        rolling=requirement.rolling,
    )


def _share_of(requirement: ShareOfRequirement, discovered: Mapping[str, str]) -> Operation:
    del discovered
    return ShareOfOperation(
        id=requirement.id,
        requirement_id=requirement.id,
        numerator=_side(requirement.numerator.input_id, requirement.numerator.entity),
        denominator=_side(requirement.denominator.input_id, requirement.denominator.entity),
        axis=requirement.axis,
        denominator_scope=requirement.denominator_scope,
        denominator_axis=requirement.denominator_axis,
    )


def _quotient_of(requirement: QuotientRequirement, discovered: Mapping[str, str]) -> Operation:
    del discovered
    return QuotientOfOperation(
        id=requirement.id,
        requirement_id=requirement.id,
        numerator=_side(requirement.numerator.input_id, requirement.numerator.entity),
        denominator=_side(requirement.denominator.input_id, requirement.denominator.entity),
        axis=requirement.axis,
        denominator_axis=requirement.denominator_axis,
    )


def _join(requirement: JoinRequirement, discovered: Mapping[str, str]) -> Operation:
    del discovered
    return JoinOperation(
        id=requirement.id,
        requirement_id=requirement.id,
        left=requirement.left_id,
        right=requirement.right_id,
    )


def _filter(requirement: FilterRequirement, discovered: Mapping[str, str]) -> Operation:
    del discovered
    return FilterOperation(
        id=requirement.id,
        requirement_id=requirement.id,
        input=requirement.input_id,
        predicates=requirement.predicates,
    )


# Keyed by type rather than `kind`, because a dataset requirement's `kind` is a plain `Literal` and
# no member of the union's tag space.
_BUILDERS: dict[type, Callable[[Any, Mapping[str, str]], Operation]] = {
    DatasetRequirement: _retrieve,
    AggregateRequirement: _aggregate,
    GrowthRequirement: _growth,
    ComparisonRequirement: _compare,
    SumOfRequirement: _sum_of,
    RankRequirement: _rank,
    ShareOfRequirement: _share_of,
    QuotientRequirement: _quotient_of,
    JoinRequirement: _join,
    FilterRequirement: _filter,
}


def _operation_for(requirement: EvidenceRequirement, discovered: Mapping[str, str]) -> Operation:
    builder = _BUILDERS[type(requirement)]
    return builder(requirement, discovered)


def _unsupported_requirement(plan: Plan) -> EvidenceRequirement | None:
    for requirement in plan.evidence_requirements:
        if type(requirement) not in _BUILDERS:
            return requirement
    return None


# --- discovery: every unsettled requirement at once, stopping at the first referral --


def _action_of(payload: Mapping[str, object]) -> Action | None:
    raw = payload.get("action")
    return Action.model_validate(raw) if raw else None


# The referral each problem code becomes where the answer has no `action`. An answer with one
# follows it instead.
_NAMED_FAILURES: Mapping[object, ReferralKind] = {
    ProblemCode.SURFACE_UNAVAILABLE.value: ReferralKind.DISCOVERY_UNAVAILABLE,
    ProblemCode.SEARCH_REFUSED.value: ReferralKind.SEARCH_REFUSED,
}


def _spec_id_of(answer: Mapping[str, object]) -> str | None:
    if answer.get("outcome") != "ok":
        return None
    sources = answer.get("sources")
    if not isinstance(sources, list):
        return None
    spec_ids = [
        spec_id
        for s in sources
        if isinstance(s, dict) and isinstance(spec_id := s.get("spec_id"), str)
    ]
    # Anything but one selectable source with no action is not a shape this loop expects, and
    # escalates rather than guessing.
    return spec_ids[0] if len(spec_ids) == 1 else None


@dataclass
class _Stopped:
    result: dict[str, object]


def _internal_failure(core: TranslatorCore, state: SessionState, reason: str) -> dict[str, object]:
    return core.return_to_planner(state=state, kind=ReferralKind.INTERNAL_FAILURE, reason=reason)


async def _discover_answer(
    core: TranslatorCore,
    state: SessionState,
    *,
    arguments: dict[str, object],
) -> dict[str, object]:
    """Call `discover_source` once, settling nothing, so it is safe to run alongside its siblings."""
    return await core.discover_source(**arguments, state=state)


def _settle_discovery(
    core: TranslatorCore,
    state: SessionState,
    *,
    requirement_id: str,
    answer: dict[str, object],
) -> str | _Stopped:
    """Settle one `discover_source` answer: the `spec_id` to continue with, or the result the whole
    translation ends on.

    It writes the single-slot referral state when it stops, so settle one answer at a time and check
    for a `_Stopped` before the next: the later of two in flight would clobber the earlier one's
    referral.
    """
    action = _action_of(answer)
    if action is not None:
        if action.call == "return_to_planner" and not action.needs:
            referral = core.return_to_planner(state=state, **(action.arguments or {}))
            return _Stopped(referral)
        # An incomplete action, or one naming a call this loop cannot drive: a fault until the loop
        # is taught it.
        return _Stopped(
            _internal_failure(
                core,
                state,
                f"discover_source named an action this loop cannot complete for "
                f"{requirement_id!r}: {action.model_dump_json()}",
            )
        )
    spec_id = _spec_id_of(answer)
    if spec_id is not None:
        return spec_id
    if (failure := _NAMED_FAILURES.get(answer.get("code"))) is not None:
        # The search gave no answer about the data, so `requirement_unmeetable` would claim one.
        reason = str(answer.get("message") or "discover_source could not reach the data service")
        return _Stopped(
            core.return_to_planner(
                state=state,
                kind=failure,
                reason=reason,
                requirement_id=requirement_id,
            )
        )
    return _Stopped(
        _internal_failure(
            core,
            state,
            f"discover_source answered {requirement_id!r} with no action and no single "
            f"source to use: {answer.get('code') or answer.get('outcome')}",
        )
    )


async def _discover_one(
    core: TranslatorCore,
    state: SessionState,
    *,
    arguments: dict[str, object],
) -> str | _Stopped:
    """Call `discover_source` and settle its answer at once, which is safe only where no other
    requirement's discovery is in flight.
    """
    requirement_id = cast(str, arguments["requirement_id"])
    answer = await _discover_answer(core, state, arguments=arguments)
    return _settle_discovery(core, state, requirement_id=requirement_id, answer=answer)


async def _resolve_dataset_sources(
    core: TranslatorCore, state: SessionState, *, plan: Plan
) -> dict[str, str] | _Stopped:
    """Discover every dataset requirement's source, or the result the loop stops with.

    A requirement with a settled record takes its source without a fresh call, except one stating
    `across` whose source was recorded without its open entity axes. The others are called together,
    but settled one at a time in requirement order, since settling writes the single-slot referral.
    The first stop ends the loop, and its siblings' answers are already in the log, so a re-entry
    spends no call on them.
    """
    dataset_requirements = [
        requirement
        for requirement in plan.evidence_requirements
        if isinstance(requirement, DatasetRequirement)
    ]
    keys = dataset_keys(plan)
    log = load_log(state)
    settled = log.selectable(
        requirement_keys=keys.requirement_keys,
        pinned=keys.pinned,
        across=keys.across,
    )

    discovered: dict[str, str] = {}
    unsettled: list[DatasetRequirement] = []
    for requirement in dataset_requirements:
        selected = settled.get(requirement.id)
        if selected is not None:
            discovered[requirement.id] = selected.spec_id
        else:
            unsettled.append(requirement)

    answers = await asyncio.gather(
        *(_discover_answer(core, state, arguments={"requirement_id": r.id}) for r in unsettled),
        return_exceptions=True,
    )
    for requirement, answer in zip(unsettled, answers, strict=True):
        if isinstance(answer, BaseException):
            raise answer
        step = _settle_discovery(core, state, requirement_id=requirement.id, answer=answer)
        if isinstance(step, _Stopped):
            return step
        discovered[requirement.id] = step
    return discovered


def _failure_fingerprint(translation: Translation, result: Mapping[str, object]) -> str:
    """The hash of `translation` plus every issue it failed to compile with. Each issue counts
    whole, its `reason` included, so a failure that moved within one code (no entity named "G7",
    then none named "United States") is a new failure.
    """
    detail = result.get("detail")
    issues = detail.get("issues") if isinstance(detail, dict) else None
    failed = sorted(
        (
            rfc8785.dumps(cast("Any", issue)).decode()
            for issue in (issues if isinstance(issues, list) else ())
            if isinstance(issue, dict)
        ),
    )
    content: dict[str, Any] = {
        "translation": translation.model_dump(mode="json"),
        "issues": failed,
    }
    if isinstance(detail, dict) and (refusal := detail.get("refusal")) is not None:
        content["refusal"] = refusal
    return canonical_digest(content)


def clear_compile_failures(state: Any) -> None:
    COMPILE_FAILURES_SLOT.write(state, [])


def _seen_before(state: Any, fingerprint: str) -> bool:
    """Whether `fingerprint` failed before in this planner entry, recording it if not."""
    seen = list(COMPILE_FAILURES_SLOT.read(state))
    if fingerprint in seen:
        return True
    COMPILE_FAILURES_SLOT.write(state, [*seen, fingerprint])
    return False


def _uncompiled(
    core: TranslatorCore, state: SessionState, result: Mapping[str, object]
) -> dict[str, object]:
    """Refer a `propose_operations` answer that is not a compile failure. A surface that could not
    be listed is transient, an answer with an `action` closes on its referral, and anything else
    is a fault in this loop.
    """
    message = str(result.get("message") or "")
    action = _action_of(result)
    if result.get("code") == ProblemCode.SURFACE_UNAVAILABLE.value:
        if action is not None and action.call == "return_to_planner":
            return core.return_to_planner(state=state, **(action.arguments or {}))
        return core.return_to_planner(
            state=state,
            kind=ReferralKind.SURFACE_UNAVAILABLE,
            reason=message or "the tool surface could not be listed",
        )
    if result.get("code") == ProblemCode.RUN_WOULD_STOP.value and action is not None:
        return core.return_to_planner(state=state, **(action.arguments or {}))
    return _internal_failure(
        core, state, f"propose_operations answered {result.get('code')}: {message}"
    )


async def _propose_until_settled(
    core: TranslatorCore,
    state: SessionState,
    *,
    plan: Plan,
    discovered: dict[str, str],
    schemas: list[ToolSchema],
) -> dict[str, object]:
    """Build and propose a translation, up to `MAX_ROUNDS`. A source to discover again is the one
    fix this loop applies itself; any other compile failure closes on the referral its action
    names.

    Only a compile failure counts towards the repeat guard, since a transient failure repeats
    legitimately. Every round compiles against `schemas`.
    """
    for _round in range(MAX_ROUNDS):
        translation = build_translation(plan, discovered)
        result = await core.propose_operations(
            translation=translation, state=state, schemas=schemas
        )
        if result.get("outcome") == "ok":
            return result

        action = _action_of(result)
        if action is None or result.get("code") != ProblemCode.COMPILE_FAILED.value:
            return _uncompiled(core, state, result)
        if action.call == "return_to_planner":
            repeated = _seen_before(state, _failure_fingerprint(translation, result))
            return core.return_to_planner(
                state=state, **(action.arguments or {}), repeated=repeated
            )
        if action.call != "discover_source":
            return _internal_failure(
                core, state, f"propose_operations named an unknown next call {action.call!r}"
            )

        step = await _discover_one(core, state, arguments=dict(action.arguments or {}))
        if isinstance(step, _Stopped):
            return step.result
        requirement_id = cast(str, (action.arguments or {})["requirement_id"])
        discovered[requirement_id] = step

    return _internal_failure(
        core, state, f"propose_operations did not settle within {MAX_ROUNDS} rounds"
    )


async def run_translate(state: SessionState, *, core: TranslatorCore) -> dict[str, object]:
    """Run the translator's whole discover-then-compile loop without a model turn.

    Returns `{"outcome": "ok", ...}` once the plan compiles, `{"outcome": "referred", "referral":
    {...}}` the moment any step stops short of it, or the typed problem that stops a call on a plan
    that is not a translatable draft.
    """
    plan = current_draft(state)
    if isinstance(plan, dict):
        return plan

    unsupported = _unsupported_requirement(plan)
    if unsupported is not None:
        return core.return_to_planner(
            state=state,
            kind=ReferralKind.NO_OPERATION_COVERS,
            requirement_id=unsupported.id,
            reason=(
                f"no operation this translator builds carries out a {unsupported.kind!r} "
                "requirement."
            ),
        )

    resolved = await _resolve_dataset_sources(core, state, plan=plan)
    if isinstance(resolved, _Stopped):
        return resolved.result

    # Listed once for every proposal round.
    try:
        schemas = await core.list_tools()
    except ToolSurfaceUnavailableError as exc:
        if not exc.retryable:
            return _internal_failure(core, state, f"the tool surface could not be listed: {exc}")
        return _uncompiled(
            core,
            state,
            problem(ProblemCode.SURFACE_UNAVAILABLE, str(exc), outcome=Outcome.REFUSED),
        )
    return await _propose_until_settled(
        core, state, plan=plan, discovered=resolved, schemas=schemas
    )
