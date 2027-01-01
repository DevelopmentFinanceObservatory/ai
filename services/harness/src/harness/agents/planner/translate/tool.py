"""The translation admission runs on every plan it records, in code with no model call.

Nothing here waits for confirmation, since nothing runs the compiled workflow before the user
approves it. A workflow's newest years are read first, so that the years the user approves are the
years the run reads.

An unreadable surface comes back as a typed problem, since a raise ends the planner entry.
`DuplicateToolNameError` propagates, since retrying cannot resolve a misconfiguration.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, cast

from harness.agents.planner.authored import authored_answer
from harness.pipeline.results import Outcome, ok
from harness.pipeline.surface.tool_surface import ToolSurface
from harness.pipeline.translation.discovery.definitions import (
    DescribeNodes,
    ResolveEntities,
    graph_describe,
    graph_resolve,
)
from harness.pipeline.translation.discovery.discover_source import (
    StoredCopyUnaskedError,
    move_stored_copies,
)
from harness.pipeline.translation.discovery.groups import NamedGroup, name_pinned_groups
from harness.pipeline.translation.discovery.resolution import resolving_once
from harness.pipeline.translation.mechanical import run_translate
from harness.pipeline.translation.referral import ReferralKind
from harness.plan.model.plan import split_of
from harness.plan.model.requirements import UnsupportedOperation
from harness.plan.state.held_plan import load_plan
from harness.plan.state.plan_slots import record_unsupported

if TYPE_CHECKING:
    from harness.agents.planner.call import PlannerCall
from harness.agents.planner.translate.core import (
    AnchorReader,
    build_translator_core,
    read_within_entry,
)

type Translate = Callable[[PlannerCall], Awaitable[dict[str, object]]]


def _planner_answer(result: dict[str, object]) -> dict[str, object]:
    if result.get("outcome") == Outcome.OK.value:
        return ok(**({"restated": result["restated"]} if "restated" in result else {}))
    if result.get("outcome") == Outcome.REFERRED.value:
        return cast("dict[str, object]", result["referral"])
    return result


def build_translate(
    *,
    surface: ToolSurface,
    resolve_entities: ResolveEntities = graph_resolve,
    anchor_read: AnchorReader = read_within_entry,
    describe_nodes: DescribeNodes = graph_describe,
) -> Translate:
    core = build_translator_core(
        surface=surface,
        resolve_entities=resolve_entities,
        anchor_read=anchor_read,
        describe_nodes=describe_nodes,
    )

    async def translate(call: PlannerCall) -> dict[str, object]:
        """Find the data the recorded plan needs and compile the workflow the user approves.

        A retryable refusal Search answers is kept for the rest of the translation, so it is asked
        once. A raised failure (a timeout, a transport error) is asked again.

        `named_in_place_of_across` lists each group named in place of an `across`, with a null
        entity where the pin reads that side as its total over every member.
        """
        state = call.state
        with resolving_once(state, keep_retryable=True):
            try:
                await move_stored_copies(state, surface=surface)
            except StoredCopyUnaskedError as exc:
                named: tuple[NamedGroup, ...] = ()
                answer = _planner_answer(
                    core.return_to_planner(
                        state=state,
                        kind=ReferralKind.DISCOVERY_UNAVAILABLE,
                        reason=str(exc),
                        requirement_id=exc.requirement_id,
                        not_issued=exc.not_issued,
                    )
                )
            else:
                named = await name_pinned_groups(state, surface=surface)
                answer = _planner_answer(await run_translate(state, core=core))
        if answer.get("outcome") == Outcome.UNSUPPORTED.value:
            # Every kind `OUTCOME_OF` maps to `unsupported` is an `UnsupportedOperation`, so the
            # plan has to decline it.
            record_unsupported(state, UnsupportedOperation(answer["kind"]))
        if named:
            answer = answer | {
                "named_in_place_of_across": [
                    {
                        "requirement_id": group.requirement_id,
                        "entity": (
                            group.entity.model_dump(mode="json")
                            if group.entity is not None
                            else None
                        ),
                        "across": group.across,
                    }
                    for group in named
                ]
            }
        plan = load_plan(state)
        return answer if plan is None else authored_answer(answer, split_of(plan))

    return translate
