"""The translation `propose_plan` runs, and the translator core it drives.

The translator finds the data each dataset requirement needs (see
`harness.pipeline.translation.discovery`), proposes the operations that carry the plan's
requirements out, and hands both to `harness.pipeline.compilation.compile.compile_plan`, which
writes the workflow and checks it. None of this needs a model:
`harness.pipeline.translation.mechanical.run_translate` drives it as code, and `build_translate`
wraps it in the function admission (`propose_plan`) calls on every plan it
records, reading that plan back from session state. The planner's model never
calls translation itself, so it spends no generation on it.

Translation answers with one verdict from a closed set, which `propose_plan`
returns under `translation`: `ok` once the plan compiled, or the `Referral`
the run stopped on, flattened so its own `outcome`
(`harness.pipeline.translation.referral.OUTCOME_OF`) is the verdict's: `choice_required` with
the candidate sources, `invalid_input` for a requirement the planner repairs,
`unsupported`, `transient` or `internal`. The referral is also saved in
session state, for the planner adapter's stall watchdog and `declare_ready`'s
gate. A plan that is not a translatable draft answers with the typed problem
that says so.

Several candidate sources for one requirement close on a `source_ambiguous`
referral carrying them. The planner records the choice as a decision or puts
it to the user.

None of the translator's work is confirmation-gated. Discovery reads
metadata, and compiling writes a workflow that nothing runs before the user
approves it. The one read of observations is a workflow's newest years. A
workflow with a rolling step has them read through its own steps up to the ones
that count them, as its run reads them (`harness.pipeline.execution.entry.read_anchors`), so the
years the user approves are the years the run reads. That read shows the user
nothing and records nothing. The approval gate is the harness workflow's
`approve` node.

An unreadable surface comes back as a typed problem the planner can act on.
These run inside planner tool calls, where a raise ends the planner entry on a
final `planner_tool_failed` refusal, set in `harness.agents.host.adapter`.
`DuplicateToolNameError` propagates, since a tool name served twice is a
misconfiguration retrying cannot resolve.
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

# What `build_translate` builds: the planner's call in, the verdict
# `propose_plan` answers under `translation` out.
type Translate = Callable[[PlannerCall], Awaitable[dict[str, object]]]


def _planner_answer(result: dict[str, object]) -> dict[str, object]:
    """Return the verdict the planner reads, given `run_translate`'s `result`.

    A compiled plan answers `ok`, with the requirements whose rolling years
    translation restated under `restated` when it moved any.
    `declare_ready` reads the version, revision and warnings off the plan's
    record, and the user reads the sources and steps on the approval card. A
    referral answers as the referral itself, its `outcome` one of
    `OUTCOME_OF`'s. A problem answers unchanged.
    """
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
    """Build the translation `propose_plan` runs on every plan it records, closing over `surface`.

    The function takes the planner's tool context and reads the plan
    `propose_plan` just recorded from session state, so the model never calls
    it and spends no generation on it. `resolve_entities`, `anchor_read` and
    `describe_nodes` are as `build_translator_core` takes them.
    """
    core = build_translator_core(
        surface=surface,
        resolve_entities=resolve_entities,
        anchor_read=anchor_read,
        describe_nodes=describe_nodes,
    )

    async def translate(call: PlannerCall) -> dict[str, object]:
        """Find the data the recorded plan needs and compile the workflow the user approves.

        First pins each requirement pinned to a copy a conversation stored before
        route 5 copied windows to route 5's copy
        (`harness.pipeline.translation.discovery.discover_source.move_stored_copies`), then
        names, on the recorded draft, each group a pin holds a
        requirement's `across` side to, in place of that `across`
        (`harness.pipeline.translation.discovery.groups.name_pinned_groups`). Each identity is
        resolved at most once in the turn
        (`harness.pipeline.translation.discovery.resolution.resolving_once`), so a switch or an
        amendment that leaves a pin unchanged asks Search nothing for it. A retryable
        refusal Search answers one identity with is kept for the rest of the
        translation, so the group rewrite and discovery ask for it once. A
        raised failure (a timeout, a transport error,
        `ToolSurfaceUnavailableError`) is kept for nothing and is asked again.

        Returns:
            `{"outcome": "ok"}` once the plan compiled, with `restated` when
            its rolling years were stated from the data, or the referral the
            plan goes back on, whose `outcome` says what it asks of the
            planner. Either carries `named_in_place_of_across` when a group
            was named, each entry the requirement, the entity named and the
            `across` dropped; the entity is `None` where the pin reads that side
            as its total over every member. Each names a requirement by the id the model
            wrote (`authored_answer`).

        A translation that reaches a compile lists the surface once, however
        many rounds it proposes (`harness.pipeline.translation.mechanical._propose_until_settled`).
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
            # Every kind `OUTCOME_OF` maps to `unsupported` is an
            # `UnsupportedOperation`, so the plan has to decline it.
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
