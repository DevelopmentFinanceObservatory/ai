"""The translator core `build_translator_core` builds, and the anchor reads a session keeps."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import suppress
from typing import Any, Final

from common.mcp.search_gap import Gap
from common.telemetry.tracing import record_event
from pydantic import ValidationError

from harness.agents.planner.translate.asked_prices import prices_not_as_asked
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
    UnitRefused,
    WithheldSource,
    load_referral,
    save_referral,
)
from harness.plan.model.plan import Plan, plan_revision, restatements
from harness.plan.model.requirements import (
    DatasetRequirement,
    left_out_beneath,
    members_beneath,
    members_named,
)
from harness.plan.model.text import Restatement, authored_words
from harness.plan.state.held_plan import save_plan
from harness.plan.state.plan_slots import PRICES_MOVED_SLOT, discovery_time_left
from harness.plan.state.slot import SessionState, Slot, valid_entries
from harness.plan.terms.operations import Translation
from harness.plan.terms.records import EntityKey, LeftOut
from harness.plan.terms.workflow import SelectedSource, Workflow
from harness.turn.price_gate import UnitNotServed, price_plan_reads

logger = logging.getLogger(__name__)

# The result is `None` when the read was skipped.
type AnchorReader = Callable[
    ...,
    Awaitable[tuple[AnchorRead, ...] | MethodChoiceNeeded | Refused | RediscoveryNeeded | None],
]

# The next translation's read uses these groups instead of running their retrievals again.
ANCHOR_READS_STATE_KEY = "translator:anchor_reads"
ANCHOR_READS_SLOT: Final[Slot[object, Mapping[str, Any]]] = Slot(ANCHOR_READS_STATE_KEY)


def held_anchor_reads(state: SessionState) -> tuple[HeldAnchor, ...]:
    """The groups `save_anchor_reads` kept, less any stored in a shape `HeldAnchor` rejects."""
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
    ANCHOR_READS_SLOT.write(
        state,
        {
            group.held.key: group.held.model_dump(mode="json")
            for group in read
            if group.held is not None
        },
    )


def _translatable_draft(state: SessionState) -> Plan | dict[str, object]:
    """A pending referral gets no action, since no translator tool settles one."""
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
    """`read_anchors` over `workflow`, or `None` when the planner entry has no time for it."""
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
    """The groups `read` resolved, or the refusal that answers the translation. A read skipped, or
    stopped on a method choice or a source to discover again, resolves none, and the run meets
    those itself.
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
    """Apart from `build_translate`, so that a test can drive the three functions."""

    async def stated_from_the_data(
        plan: Plan,
        translation: Translation,
        result: CompileResult,
        *,
        compiled: Callable[[Plan, Translation], CompileResult],
        state: SessionState,
    ) -> tuple[Plan, Translation, CompileResult] | dict[str, object]:
        """State each group's rolling years from the newest year the data has, before the user
        approves.

        A group on or after its stated year keeps its years. So does every group when the read runs
        out of time, and one whose read meets a method choice or a source to discover again, since
        the run meets those itself and refuses a newest year before the stated one.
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
        """A failure leaves the plan untouched, and a decline its closing issue earns is recorded as
        optional for the rest of the planner entry.
        """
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
            return log.selectable(
                requirement_keys=requirement_keys,
                pinned=pinned,
                across=across,
            )

        async with discovery_lock(state):
            log = load_log(state)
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
        # A door that did not answer is transient, so the name is not refused as one the graph
        # lacks.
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
        # A door that did not answer is transient, so the source is not refused as one that cannot
        # serve.
        if unread := [record for record, _ in climbed if record.transport_failed]:
            return problem(
                ProblemCode.SURFACE_UNAVAILABLE,
                f"the code hierarchy for requirement {unread[0].requirement_id!r} could not "
                f"be read: {unread[0].detail}",
                outcome=Outcome.REFUSED,
            )
        by_name = {schema.name: schema for schema in schemas}
        drafted, proposed, settled_sources = plan, translation, discovered
        # A second `propose_plan` in the same planner response may record a decision on a part while
        # this one compiles, so a plan priced on a replaced decision is priced once more.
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
            # The state has the plan unpriced, so a share's copies are named by the requirements
            # they copy.
            of_share = {copy.copy_id: copy.origin_id for copy in plan.share_copies}
            if result.workflow is None:
                return authored_words(not_compiled(result, translation, state), of_share)
            stated = await stated_from_the_data(
                plan,
                translation,
                result,
                compiled=compiled,
                state=state,
            )
            if isinstance(stated, dict):
                return authored_words(stated, of_share)
            # No `await` may come between this comparison and the record.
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
        if apart := prices_not_as_asked(state, plan):
            PRICES_MOVED_SLOT.write(state, [*PRICES_MOVED_SLOT.read(state), *apart])
        save_plan(state, plan)
        return ok(
            **_restated_answer(restated),
            status=plan.status.value,
            version=plan.version,
            revision=plan_revision(plan),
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
        unreconciled: str | None = None,
        unit_refused: Mapping[str, str] | None = None,
    ) -> dict[str, object]:
        """Save a referral of the draft back to the planner, leaving the plan untouched.

        `no_data` takes as candidates the nearest real sources found. `requirement_unmeetable` has
        the sources a pin may be taken from only when marked `source_mismatch`. An
        `internal_failure` already logged under `reference` is not logged again.
        """
        # A `kind` the vocabulary lacks is left as it came, since `Referral` refuses it with a
        # better message.
        with suppress(ValueError):
            kind = ReferralKind(kind)
        # Only a draft: a plan already moved to PENDING_APPROVAL cannot have a referral written over
        # it.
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
        gap: Gap | None = None
        if kind in MAY_CARRY_CANDIDATES and requirement_id is not None and requirement is not None:
            key = requirement_revision(requirement)
            log = load_log(state)
            if kind is ReferralKind.NO_DATA:
                candidates = log.nearest_for(key, requirement_id)
                no_data_reason = log.no_data_reason(key, requirement_id)
                gap = log.no_data_gap(key, requirement_id)
            elif kind is ReferralKind.PINNED_SOURCE_NOT_FOUND:
                candidates, withheld, scope_repair = log.scope_kept(
                    plan, requirement, log.pinnable_for(key, requirement_id)
                )
                stale_pins = other_stale_pins(plan, log, requirement_id)
            elif kind is ReferralKind.REQUIREMENT_UNMEETABLE:
                # One of the sources found can meet a stated source they do not name. None can meet
                # a period or coverage they miss.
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
            # These kinds pass on whatever the log has: a referral naming no candidates reports none
            # was found.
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
            # The referral has the names of every step, so the user is asked about them all at once.
            revision = plan_revision(plan)
            names = {EntityKey(name=one.name, role=one.role) for one in left_out}
            ambiguous_entities = tuple(
                {
                    reading.entity: reading.with_all()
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
                gap=gap,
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
                unreconciled=unreconciled,
                unit_refused=(
                    UnitRefused.model_validate(unit_refused) if unit_refused is not None else None
                ),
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
