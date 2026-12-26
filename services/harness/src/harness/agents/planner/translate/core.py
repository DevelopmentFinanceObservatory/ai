"""The translator core `build_translator_core` builds, and the anchor reads a session keeps."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import suppress
from typing import Any, Final

from common.telemetry.tracing import record_event
from pydantic import ValidationError

from harness.agents.planner.translate.repairs import (
    left_out_ambiguous,
    not_compiled,
    other_stale_pins,
    referral_payload,
    restated_to_the_data,
    restatement_not_compiled,
    run_would_stop,
    surface_unlisted,
    unit_not_served,
)
from harness.pipeline.compilation.compile import compile_plan
from harness.pipeline.compilation.issues import CompileResult
from harness.pipeline.compilation.rolling import anchor_groups
from harness.pipeline.execution.entry import read_anchors
from harness.pipeline.execution.outcomes import MethodChoiceNeeded, RediscoveryNeeded, Refused
from harness.pipeline.execution.records import AnchorRead, HeldAnchor
from harness.pipeline.results import Outcome, ProblemCode, ok, problem, referred
from harness.pipeline.surface.tool_surface import (
    ToolSchema,
    ToolSurface,
    ToolSurfaceUnavailableError,
)
from harness.pipeline.translation.discovery.definitions import (
    DescribeNodes,
    ResolveEntities,
    apply_definitions,
    fetch_code_paths,
    fetch_definitions,
    graph_describe,
    graph_resolve,
    resolve_entity_refs,
    resolve_left_out,
)
from harness.pipeline.translation.discovery.describe import (
    current_draft,
    described_sources,
    requirement_revision,
)
from harness.pipeline.translation.discovery.discover_source import build_discover_source
from harness.pipeline.translation.discovery.log import (
    DiscoveryLog,
    dataset_keys,
    discovery_lock,
    load_log,
)
from harness.pipeline.translation.mechanical import TranslatorCore
from harness.pipeline.translation.referral import (
    MAY_CARRY_CANDIDATES,
    REPAIR_OF,
    Referral,
    ReferralKind,
    StalePin,
    WithheldSource,
    load_referral,
    save_referral,
)
from harness.plan.model.plan import Plan, plan_revision, restatements
from harness.plan.model.requirements import (
    DatasetRequirement,
    FilterRequirement,
    left_out_beneath,
    members_beneath,
    members_named,
)
from harness.plan.model.text import Restatement
from harness.plan.state.held_plan import save_plan
from harness.plan.state.plan_slots import discovery_time_left
from harness.plan.state.slot import SessionState, Slot, valid_entries
from harness.plan.terms.operations import Translation
from harness.plan.terms.records import EntityKey, LeftOut
from harness.plan.terms.workflow import SelectedSource, Workflow
from harness.turn.price_gate import UnitNotServed, price_plan_reads

logger = logging.getLogger(__name__)

# The newest-year read of a compiled workflow's rolling steps, as
# `read_within_entry` makes it: `None` when it was skipped.
type AnchorReader = Callable[
    ...,
    Awaitable[tuple[AnchorRead, ...] | MethodChoiceNeeded | Refused | RediscoveryNeeded | None],
]

# The groups the latest newest-year read of this session resolved
# (`harness.pipeline.execution.records.HeldAnchor`), by key, which the next translation's read
# stands on in place of running their retrievals again.
ANCHOR_READS_STATE_KEY = "translator:anchor_reads"
ANCHOR_READS_SLOT: Final[Slot[object, Mapping[str, Any]]] = Slot(ANCHOR_READS_STATE_KEY)


def held_anchor_reads(state: SessionState) -> tuple[HeldAnchor, ...]:
    """The groups `save_anchor_reads` kept, less any stored in a shape `HeldAnchor` rejects.

    A value that is no mapping of groups holds none, and the omission is logged.
    """
    stored = ANCHOR_READS_SLOT.read(state) or {}
    if not isinstance(stored, Mapping):
        logger.warning(
            "%s: left out a stored value that is no mapping, a %s",
            ANCHOR_READS_STATE_KEY,
            type(stored).__name__,
        )
        return ()
    return tuple(
        valid_entries(stored.values(), HeldAnchor, logger=logger, state_key=ANCHOR_READS_STATE_KEY)
    )


def save_anchor_reads(state: SessionState, read: Sequence[AnchorRead]) -> None:
    """Keep the groups `read` resolved, in place of those an earlier read kept."""
    ANCHOR_READS_SLOT.write(
        state,
        {
            group.held.key: group.held.model_dump(mode="json")
            for group in read
            if group.held is not None
        },
    )


def _translatable_draft(state: SessionState) -> Plan | dict[str, object]:
    """Return the draft plan `propose_operations` may compile, or the problem that stops it.

    Needs a draft plan with no referral pending on it and at least one
    evidence requirement to carry out. No translator tool settles a pending
    referral, so there is no action to point at. The planner reads it and
    proposes or rejects.
    """
    plan = current_draft(state)
    if isinstance(plan, dict):
        return plan
    pending = load_referral(state)
    if pending is not None:
        return problem(
            ProblemCode.REFERRAL_PENDING,
            f"A {pending.kind.value} referral is pending on this plan; the planner settles "
            "it before the plan is translated again.",
            outcome=Outcome.REFUSED,
            detail={"kind": pending.kind.value, "requirement_id": pending.requirement_id},
        )
    if not plan.evidence_requirements:
        return problem(
            ProblemCode.INVALID_PLAN,
            "This plan states no evidence requirements; the planner records them "
            "before a plan can be translated.",
            outcome=Outcome.REFUSED,
        )
    return plan


def _logged_reference(reason: str) -> str:
    """Log an internal translation failure and return the reference it is logged under."""
    reference = uuid.uuid4().hex[:12]
    logger.error("translation internal failure %s: %s", reference, reason)
    return reference


async def read_within_entry(
    workflow: Workflow,
    plan: Plan,
    *,
    surface: ToolSurface,
    held: Sequence[HeldAnchor] = (),
) -> tuple[AnchorRead, ...] | MethodChoiceNeeded | Refused | RediscoveryNeeded | None:
    """`harness.pipeline.execution.entry.read_anchors` over `workflow`, or `None` when the planner
    entry has no time for it.

    `held` are the groups an earlier read resolved, as `read_anchors` takes them.
    Inside a planner entry the read may take the time the entry has left
    (`harness.plan.state.plan_slots.discovery_time_left`). A read that time cuts short, or
    one there is no time to start, is logged and recorded on the trace as
    skipped, with its groups, the time it had and the time it took.
    """
    time_left = discovery_time_left()
    began = time.monotonic()
    if time_left is None or time_left > 0:
        deadline = asyncio.timeout(time_left)
        try:
            async with deadline:
                return await read_anchors(
                    workflow,
                    revision=plan_revision(plan),
                    requirements=[
                        r for r in plan.evidence_requirements if isinstance(r, DatasetRequirement)
                    ],
                    surface=surface,
                    held=held,
                )
        except TimeoutError:
            if not deadline.expired():
                raise
    metadata: dict[str, str | int | float | bool] = {
        "groups": len(anchor_groups(workflow)),
        "time_left_s": round(time_left or 0.0, 3),
        "elapsed_s": round(time.monotonic() - began, 3),
    }
    logger.warning(
        "translation: the newest-year read was skipped for want of time groups=%s "
        "time_left_s=%s elapsed_s=%s",
        metadata["groups"],
        metadata["time_left_s"],
        metadata["elapsed_s"],
    )
    record_event("translation.anchor_read_skipped", metadata=metadata)
    return None


def _groups_read(
    read: tuple[AnchorRead, ...] | MethodChoiceNeeded | Refused | RediscoveryNeeded | None,
) -> tuple[AnchorRead, ...] | Refused:
    """The groups `read` resolved, or the stop that answers the translation.

    A refusal answers it, the whole read's or the first group's. A read
    skipped, or one stopping on a method choice or a source to discover
    again, resolves no group, and the run meets those itself.
    """
    if read is None or isinstance(read, MethodChoiceNeeded | RediscoveryNeeded):
        return ()
    if isinstance(read, Refused):
        return read
    for group in read:
        if isinstance(group.result, Refused):
            return group.result
    return read


def _restated_answer(restated: Sequence[Restatement]) -> dict[str, object]:
    """`restated` as the `ok` answer carries it, under `restated`, or nothing when no year moved."""
    if not restated:
        return {}
    return {"restated": [restatement.model_dump(mode="json") for restatement in restated]}


def build_translator_core(
    *,
    surface: ToolSurface,
    resolve_entities: ResolveEntities = graph_resolve,
    anchor_read: AnchorReader = read_within_entry,
    describe_nodes: DescribeNodes = graph_describe,
) -> TranslatorCore:
    """Build the translator's three core functions, for `build_translate` or a test to drive.

    `build_translate` drives the three in Python through
    `harness.pipeline.translation.mechanical.run_translate`. They are built here so a test can
    exercise `propose_operations`'s and `return_to_planner`'s own logic
    without going through `build_translate`. `resolve_entities` is the
    graph's resolve door `resolve_entity_refs` asks, `anchor_read` the
    newest-year read of a workflow's rolling steps, and `describe_nodes`
    the graph's node door `fetch_code_paths` climbs a breakdown's named
    codes through; the served translation takes the defaults, and
    `evals.planner_entry` replays all three.
    """

    async def stated_from_the_data(
        plan: Plan,
        translation: Translation,
        result: CompileResult,
        *,
        compiled: Callable[[Plan, Translation], CompileResult],
        state: SessionState,
    ) -> tuple[Plan, Translation, CompileResult] | dict[str, object]:
        """`plan`, `translation` and `result`, its compiled workflow, with each group's rolling years stated from the newest year the data holds.

        A workflow with a rolling step has its newest years read as its run
        reads them (`harness.pipeline.execution.entry.read_anchors`), over its own
        retrievals, before the user approves anything, within the time the planner
        entry has left (`harness.plan.state.plan_slots.discovery_time_left`). Every group on
        or after the year its rolling years state keeps them, and so does
        every group when the read runs out of time, and a group whose read
        meets a method choice or a source to discover again, since the run
        meets those as it does any plan and refuses a newest year before the
        stated one (`harness.pipeline.execution.run.Run._check_anchor_held`). Otherwise the
        restated plan and translation (`restated_to_the_data`) are compiled
        again. A read that stops otherwise answers `run_would_stop`, and a
        restatement a plan rule refuses, or one that does not compile,
        answers `not_compiled` with `ROLLING_ANCHOR_BEHIND` issues.

        The read lists the surface itself and refuses tools changed since
        `result` was compiled (`harness.pipeline.execution.run.Run._surface_as_compiled`). A
        group whose retrievals and
        requirements are those of a group the session's previous read
        resolved stands on that read (`held_anchor_reads`), so a revision
        that leaves a rolling root unchanged reads it once. The run reads it
        again (`harness.pipeline.execution.run.Run.execute`).
        """
        workflow = result.workflow
        assert workflow is not None
        if not anchor_groups(workflow):
            return plan, translation, result
        answered = await anchor_read(
            workflow,
            plan,
            surface=surface,
            held=held_anchor_reads(state),
        )
        if isinstance(answered, tuple):
            save_anchor_reads(state, answered)
        read = _groups_read(answered)
        if isinstance(read, Refused):
            return run_would_stop(read, workflow=workflow, translation=translation)
        if not any(group.behind for group in read):
            return plan, translation, result
        restated = restated_to_the_data(plan, translation, workflow, read)
        if isinstance(restated, CompileResult):
            return not_compiled(restated, translation, state)
        moved_plan, moved_translation = restated
        recompiled = compiled(moved_plan, moved_translation)
        if recompiled.workflow is None:
            return not_compiled(
                restatement_not_compiled(recompiled, moved_translation, workflow, read),
                moved_translation,
                state,
            )
        return moved_plan, moved_translation, recompiled

    async def propose_operations(  # noqa: PLR0911 -- one return per stage that can refuse
        translation: Translation,
        state: SessionState,
        schemas: Sequence[ToolSchema] | None = None,
    ) -> dict[str, object]:
        """Compile `translation` against the recorded draft, the sources discovery
        recorded and the live tool surface, and record it on the plan if it
        compiles, its rolling years stated from the newest year the data
        holds (`stated_from_the_data`). Answers `ok` with the plan's new
        status, version, revision, sources and steps, and under `restated`
        each requirement whose years moved (`harness.plan.model.plan.restatements`), or
        the problem that stopped it, carrying every compile issue and, when
        known, the action that moves past it; the plan is then left
        untouched, and a decline the closing issue earns
        (`repairs._earned_decline`) is recorded as optional, for the rest of the
        planner entry. `schemas` are the surface's tools as the caller
        listed them (`harness.pipeline.translation.mechanical._propose_until_settled`), or,
        when `None`, as this call lists them."""
        plan = _translatable_draft(state)
        if isinstance(plan, dict):
            return plan
        if schemas is None:
            try:
                schemas = await surface.list_tools()
            except ToolSurfaceUnavailableError as exc:
                return surface_unlisted(exc)

        requirement_keys, pinned, across = dataset_keys(plan)

        def settled(log: DiscoveryLog) -> dict[str, SelectedSource]:
            """The sources `log` settles for this plan."""
            return log.selectable(
                requirement_keys=requirement_keys,
                pinned=pinned,
                across=across,
            )

        # The log read that decides what to describe takes `discovery_lock`,
        # the same discipline `discover_source`'s own body follows; the
        # `describe` round trip `fetch_definitions` runs does not, so the
        # lock is released for it and re-taken only to apply what it found.
        async with discovery_lock(state):
            log = load_log(state)
            discovered = settled(log)
            definite_ids = log.definite_source_ids(requirement_keys=requirement_keys, pinned=pinned)
            definite_sources = {
                requirement_id: source
                for requirement_id, source in discovered.items()
                if requirement_id in definite_ids
            }
        if definite_sources:
            pairs = await fetch_definitions(
                surface,
                log,
                revision=plan_revision(plan),
                requirement_keys=requirement_keys,
                sources=definite_sources,
            )
            log = await apply_definitions(state, pairs)
            discovered = settled(log)
        datasets = [r for r in plan.evidence_requirements if isinstance(r, DatasetRequirement)]
        resolved = await resolve_entity_refs(
            log,
            resolve_entities=resolve_entities,
            revision=plan_revision(plan),
            requirements=datasets,
            requirement_keys=requirement_keys,
            sources=discovered,
        )
        if resolved:
            log = await apply_definitions(state, resolved)
            discovered = settled(log)
        named = await resolve_left_out(
            resolve_entities=resolve_entities,
            describe_nodes=describe_nodes,
            revision=plan_revision(plan),
            left_out=members_beneath(plan.evidence_requirements),
            requirement_keys=requirement_keys,
            sources=discovered,
        )
        if named:
            log = await apply_definitions(state, named)
            discovered = settled(log)
        # A resolve door that did not answer is transient, so a name it leaves without a
        # ref is not refused as one the graph lacks.
        if unnamed := [record for record, _ in named if record.transport_failed]:
            return problem(
                ProblemCode.SURFACE_UNAVAILABLE,
                f"the members named over requirement {unnamed[0].requirement_id!r} could not "
                f"be resolved: {unnamed[0].detail}",
                outcome=Outcome.REFUSED,
            )
        if unsettled := [r for record, _ in named for r in record.ambiguous_entities]:
            return left_out_ambiguous(plan, unsettled)
        climbed = await fetch_code_paths(
            revision=plan_revision(plan),
            requirements=datasets,
            requirement_keys=requirement_keys,
            sources=discovered,
            left_out=left_out_beneath(plan.evidence_requirements),
            describe_nodes=describe_nodes,
        )
        if climbed:
            log = await apply_definitions(state, climbed)
            discovered = settled(log)
        # A node door that did not answer is transient, so the breakdown it
        # leaves without a level is not refused as a source that cannot serve.
        if unread := [record for record, _ in climbed if record.transport_failed]:
            return problem(
                ProblemCode.SURFACE_UNAVAILABLE,
                f"the code hierarchy for requirement {unread[0].requirement_id!r} could not "
                f"be read: {unread[0].detail}",
                outcome=Outcome.REFUSED,
            )
        by_name = {schema.name: schema for schema in schemas}
        drafted, proposed, settled_sources = plan, translation, discovered
        # Pricing reads each part's decision before the compile. A second
        # `propose_plan` in the same planner response, on the same state, may
        # record a decision on a part while this one compiles, so a plan
        # priced on a decision no longer held is priced once more.
        for _ in range(2):
            priced = await price_plan_reads(
                state,
                plan=drafted,
                translation=proposed,
                discovered=settled_sources,
                surface=surface,
            )
            if isinstance(priced, UnitNotServed):
                return unit_not_served(priced)
            plan, translation, discovered = priced.plan, priced.translation, priced.discovered

            def compiled(
                plan: Plan,
                translation: Translation,
                discovered: Mapping[str, SelectedSource] = discovered,
            ) -> CompileResult:
                return compile_plan(
                    plan=plan, translation=translation, schemas=by_name, discovered=discovered
                )

            result = compiled(plan, translation)
            if result.workflow is None:
                return not_compiled(result, translation, state)
            stated = await stated_from_the_data(
                plan,
                translation,
                result,
                compiled=compiled,
                state=state,
            )
            if isinstance(stated, dict):
                return stated
            # Nothing awaits between this comparison and the record.
            if not (moved := priced.moved(state)):
                break
        else:
            return unit_not_served(
                UnitNotServed(
                    moved[0],
                    "the conversation decided the unit of the data this plan reads while the "
                    "plan was translated, twice; propose it again",
                    retryable=True,
                )
            )
        restated = restatements(plan, stated[0])
        plan, translation, result = stated
        assert result.workflow is not None
        warnings = [warning.model_dump(mode="json") for warning in result.warnings]

        plan = plan.with_translation(translation=translation, workflow=result.workflow)
        priced.keep(state, plan)
        save_plan(state, plan)
        return ok(
            **_restated_answer(restated),
            status=plan.status.value,
            version=plan.version,
            revision=plan_revision(plan),
            # Each dataset once, with every spec_id it is retrieved under and
            # the phrase each was searched as: the workflow is the record of
            # what was approved.
            sources=described_sources(result.workflow.sources),
            steps=[
                {"id": step.id, "tool": f"{step.tool.server}.{step.tool.name}"}
                for step in result.workflow.steps
            ],
            warnings=warnings,
        )

    def return_to_planner(
        kind: ReferralKind,
        reason: str,
        state: SessionState,
        requirement_id: str | None = None,
        constraint: str | None = None,
        repair: str | None = None,
        reference: str | None = None,
        repeated: bool = False,
        budget_spent: bool = False,
        not_issued: bool = False,
        source_mismatch: bool = False,
        stop_code: str | None = None,
        partners: Sequence[str] = (),
    ) -> dict[str, object]:
        """Save a referral of the draft back to the planner and answer with it.

        The referral is saved to session state for the stall watchdog and
        `declare_ready`'s gate, and the plan is left untouched. A
        referral that may carry candidates takes them from the discovery
        log; `no_data`'s are the nearest real sources found, with
        the reason code, and a `requirement_unmeetable` one carries the
        sources a pin may be taken from only when marked `source_mismatch`.
        An `internal_failure` is logged at error level under a fresh reference, unless it
        restates one already logged under `reference`. A plan that is not a draft, an unknown
        `requirement_id`, or a referral that does not validate answers the
        problem instead.
        """
        # A raw string arrives here from a `discover_source` or compile
        # action's arguments. `kind` is coerced on the way into `Referral`
        # below, but the checks here run first, so a kind the vocabulary does
        # not hold is left as it came and refused by `Referral`, which says so
        # better than anything written here.
        with suppress(ValueError):
            kind = ReferralKind(kind)
        # A draft, not any plan: a plan a successful compile already moved to
        # PENDING_APPROVAL cannot have a referral written over it.
        plan = current_draft(state)
        if isinstance(plan, dict):
            return plan
        requirement: DatasetRequirement | None = None
        left_out: tuple[LeftOut, ...] = ()
        if requirement_id is not None:
            try:
                found = plan.requirement(requirement_id)
            except KeyError:
                known = [requirement.id for requirement in plan.evidence_requirements]
                return problem(
                    ProblemCode.REQUIREMENT_UNKNOWN,
                    f"This plan records no requirement {requirement_id!r}.",
                    outcome=Outcome.INVALID_INPUT,
                    detail={"known": known},
                )
            requirement = found if isinstance(found, DatasetRequirement) else None
            if members_named(found):
                left_out = tuple(
                    one for each in plan.evidence_requirements for one in members_named(each)
                )
        candidates: tuple[SelectedSource, ...] = ()
        stale_pins: tuple[StalePin, ...] = ()
        withheld: tuple[WithheldSource, ...] = ()
        scope_repair: str | None = None
        no_data_reason: str | None = None
        if kind in MAY_CARRY_CANDIDATES and requirement_id is not None and requirement is not None:
            key = requirement_revision(requirement)
            log = load_log(state)
            if kind is ReferralKind.NO_DATA:
                candidates = log.nearest_for(key, requirement_id)
                no_data_reason = log.no_data_reason(key, requirement_id)
            elif kind is ReferralKind.PINNED_SOURCE_NOT_FOUND:
                candidates, withheld, scope_repair = log.scope_kept(
                    plan, requirement, log.pinnable_for(key, requirement_id)
                )
                stale_pins = other_stale_pins(plan, log, requirement_id)
            elif kind is ReferralKind.REQUIREMENT_UNMEETABLE:
                # One of the sources found can meet a stated source they do not
                # name. None can meet a period or coverage they miss.
                if source_mismatch:
                    candidates = log.pinnable_for(key, requirement_id)
            else:
                candidates = log.candidates_for(key, requirement_id)
                if kind is ReferralKind.SOURCE_AMBIGUOUS and len(candidates) < 2:
                    return problem(
                        ProblemCode.NO_CANDIDATES_RECORDED,
                        f"Discovery recorded no candidate sources for {requirement_id!r} in this "
                        "revision; a source is ambiguous only when `discover_source` answered "
                        "with candidates for it.",
                        outcome=Outcome.INVALID_INPUT,
                    )
            # `pinned_source_not_found`, `no_data` and a `source_mismatch`
            # `requirement_unmeetable` each carry whatever the log holds, even
            # none: the latest search found no source a pin may be taken
            # from, or the nearest-series relaxation found nothing, and a
            # referral naming no candidates there reports exactly that.
        ambiguous_sources = ()
        ambiguous_entities = ()
        if (
            kind in {ReferralKind.SOURCE_NAME_AMBIGUOUS, ReferralKind.ENTITY_NAME_AMBIGUOUS}
            and requirement is not None
        ):
            key = requirement_revision(requirement)
            log = load_log(state)
            matching = [
                record
                for record in log.records
                if record.requirement_id == requirement.id and record.requirement_key == key
            ]
            if matching and kind is ReferralKind.SOURCE_NAME_AMBIGUOUS:
                ambiguous_sources = matching[-1].ambiguous_sources
            elif matching:
                ambiguous_entities = matching[-1].ambiguous_entities
        elif kind is ReferralKind.ENTITY_NAME_AMBIGUOUS and left_out:
            # A sum's left-out names are resolved under the reads it adds up. The referral
            # holds those of every sum, so the user is asked about them all at once.
            revision = plan_revision(plan)
            names = {EntityKey(name=one.name, role=one.role) for one in left_out}
            kept = {
                EntityKey(name=one.name, role=one.role)
                for step in plan.evidence_requirements
                if isinstance(step, FilterRequirement)
                for one in members_named(step)
            }
            ambiguous_entities = tuple(
                {
                    reading.entity: reading if reading.entity in kept else reading.with_all()
                    for record in load_log(state).records
                    if record.revision == revision and record.tool == "left_out"
                    for reading in record.ambiguous_entities
                    if reading.entity in names
                }.values()
            )
        try:
            referral = Referral(
                kind=kind,
                reason=reason,
                requirement_id=requirement_id,
                candidates=candidates,
                ambiguous_sources=ambiguous_sources,
                ambiguous_entities=ambiguous_entities,
                no_data_reason=no_data_reason,
                constraint=constraint,
                repair=REPAIR_OF.get(kind) or repair or scope_repair,
                reference=(
                    reference or _logged_reference(reason)
                    if kind is ReferralKind.INTERNAL_FAILURE
                    else reference
                ),
                repeated=repeated,
                budget_spent=budget_spent,
                not_issued=not_issued,
                source_mismatch=source_mismatch,
                stop_code=stop_code,
                stale_pins=stale_pins,
                withheld=withheld,
                partners=tuple(partners),
            )
        except ValidationError as exc:
            return problem(
                ProblemCode.INVALID_REFERRAL,
                f"This referral does not have the shape a referral needs: {exc}",
                outcome=Outcome.INVALID_INPUT,
            )
        save_referral(state, referral)
        return referred(referral_payload(referral))

    return TranslatorCore(
        discover_source=build_discover_source(surface=surface),
        propose_operations=propose_operations,
        return_to_planner=return_to_planner,
        list_tools=surface.list_tools,
    )
