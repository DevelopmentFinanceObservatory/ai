"""The `seed` node: opens the turn with one read of the user's words, the
runs an earlier turn left unfinished, carried on, and the datasets the user
brought from Search or the chip the user clicked."""

from __future__ import annotations

import asyncio
import copy
import logging
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

from pydantic import ValidationError

from harness.agents.host.events import GraphEvent, SeedWritten
from harness.graph.nodes.orchestrate import AgentHandBack
from harness.graph.nodes.resume import ResumeRuns
from harness.graph.nodes.switch import apply_stored_choice
from harness.graph.seeds import (
    SEED_DROPPED,
    SEED_DUPLICATE,
    DroppedSeed,
    StaleSeedError,
    answered_source,
    refuse_seed,
    refuse_seed_reference,
    resolve_seed,
    seeds_hand_back,
    seeds_received,
    take_seeds,
)
from harness.pipeline.answer_digest import recorded_answer_digest
from harness.pipeline.stated_scope import StatedScopeReader, start_stated_scope_read
from harness.pipeline.surface.tool_surface import ToolSurface
from harness.pipeline.translation.discovery.deadline import DefinitionNotResolvedError
from harness.tools.arguments import raised_answer
from harness.tools.call import OrchestratorCall
from harness.turn.executor import Executor
from harness.turn.node import Next, Node, NodeCtx
from harness.turn.slots.asks import TurnInput
from harness.turn.slots.budgets import turn_budgets
from harness.turn.slots.keys import APPLY_CHOICE_SLOT
from harness.turn.slots.searches import store_search
from harness.turn.slots.units import held_part_records

logger = logging.getLogger(__name__)


def _seed_hand_back(hand_back: dict[str, str]) -> dict[str, Any]:
    """`hand_back`, `{"status", "text"}`, as the `AgentHandBack` that answers
    none of the agent's calls."""
    return AgentHandBack(
        answers=None, status=hand_back["status"], text=hand_back["text"]
    ).model_dump(mode="json")


# The orchestrator's `fetch` tool, called with its arguments and the call
# (`harness.tools.build.build_orchestrator_tools`).
type Fetch = Callable[..., Awaitable[dict[str, Any]]]


def chip_fetch(tools: list[Any]) -> Fetch | None:
    """The `fetch` tool among the orchestrator's `tools`, answering a raise
    as the agent's own call is answered (`raised_answer`); `None` without
    one."""
    fetch = next((tool for tool in tools if tool.__name__ == "fetch"), None)
    if fetch is None:
        return None

    async def answered(*, call: OrchestratorCall, **args: Any) -> dict[str, Any]:
        try:
            return await fetch(call=call, **args)
        except Exception as error:
            logger.error(
                "the chip's fetch raised %s turn_id=%s",
                type(error).__name__,
                call.turn_id,
                exc_info=error,
            )
            return raised_answer("fetch", error)

    return answered


def _emit_written(ctx: NodeCtx[GraphEvent], before: Mapping[str, Any]) -> None:
    """Emit `SeedWritten` with a deep copy of each key of `ctx.state` whose
    value is not the one `before`, the state as the node started, held; none
    when the node wrote nothing. Every writer assigns a new value to a key
    (`harness.plan.state.slot.view_of`), so identity finds each write,
    those made through the raw state by a chip's fetch or a seed's
    `store_search` included. The copy holds the values as the node ended,
    whatever the turn writes after."""
    written = {
        key: copy.deepcopy(value)
        for key, value in ctx.state.items()
        if key not in before or before[key] is not value
    }
    if written:
        ctx.emit(SeedWritten(state=written))


def seed_node(
    *,
    executor: Executor,
    definition_surface: ToolSurface,
    resume: ResumeRuns | None = None,
    fetch: Fetch | None = None,
    stated_scope: StatedScopeReader | None = None,
) -> Node[GraphEvent]:
    """The `seed` node, reading the turn's words through `stated_scope`,
    carrying on unfinished runs through `resume`, resolving seeds and applying
    a chip through `definition_surface`, fetching a chip's data with `fetch`,
    the orchestrator's `fetch` tool (`chip_fetch`), and recording its steps
    through `executor`."""

    async def receive_seeds(ctx: NodeCtx[GraphEvent], node_input: Any) -> Next:
        """Start the one read of the turn's words
        (`harness.pipeline.stated_scope.start_stated_scope_read`), which
        updates the conversation's licence to read partly reported and
        projected years, and go on without waiting: the first read of the
        turn's licence or reading awaits it, and so does a pause or the turn's
        end (`harness.graph.workflow.turn_graph`). A read that fails is
        recorded for the turn and licenses nothing, and one that raises is
        logged, records nothing and licenses nothing. Then carry on the runs
        an earlier turn left unfinished (`resume`,
        `harness.graph.nodes.resume`), then hand the agent the datasets the
        user brought from Search, or the data of the chip the user clicked
        (`APPLY_CHOICE_STATE_KEY`,
        `harness.graph.nodes.switch.apply_stored_choice`). The hand-back names
        the runs first, then the seeds or the chip, each as its own paragraph.
        It answers none of the agent's calls (`AgentHandBack`), so the agent
        reads it after the user's message
        (`harness.agents.orchestrator.run.Opening.seeded`). Once the turn's
        cursor holds it, the runs it delivers are acknowledged
        (`harness.graph.nodes.resume.Resumed.acknowledge`, run after the
        commit).

        The node's output is that hand-back, or None when there is none of
        these. Before it ends, the node emits a copy of each state key it
        wrote (`SeedWritten`, `_emit_written`), so the cards the agent draws
        on a seed's or a chip's dataset read its block whatever the agent's
        first response does. The node runs once per turn, as its first. A
        rerun after a crash before its boundary does it all again.

        Raises:
            RuntimeError: If the turn applies a chip and the node has no `fetch`.
        """
        del node_input
        before = dict(ctx.state)
        if stated_scope is not None:
            start_stated_scope_read(ctx.state, stated_scope)
        raw = TurnInput.model_validate(ctx.inputs).seeds
        resumed = await resume(ctx) if resume is not None else None
        seeded = await take(ctx, [] if raw is None else raw)
        pick = APPLY_CHOICE_SLOT.read(ctx.state)
        if seeded is None and pick is not None:
            if fetch is None:
                raise RuntimeError("the seed node applies a chip only with a fetch tool")
            seeded = await apply_stored_choice(
                ctx,
                choice_id=str(pick["choice_id"]),
                option_id=str(pick["option_id"]),
                spec_id=str(pick["spec_id"]),
                surface=definition_surface,
                fetch=fetch,
                record_step=getattr(executor, "record_step", None),
            )
        _emit_written(ctx, before)
        if resumed is None:
            return Next("next", _seed_hand_back(seeded) if seeded is not None else None)
        ctx.after_commit(resumed.acknowledge)
        runs = resumed.hand_back
        return Next(
            "next",
            _seed_hand_back(
                runs
                if seeded is None
                else {"status": seeded["status"], "text": f"{runs['text']}\n\n{seeded['text']}"}
            ),
        )

    async def take(ctx: NodeCtx[GraphEvent], raw: Any) -> dict[str, str] | None:
        """Hand the agent the datasets the user brought from Search, as
        definite search results.

        The seeds slot (`TurnInput.seeds`) holds them as `seeds_slot` kept
        them. Each seed is taken once (`take_seeds`), and each one taken is
        described by its dataset id, all at once: route 4's part through
        `definition_surface` and the definition route 6 stores for it
        (`resolve_seed`), held as a pin's source (`answered_source`). So every
        fact the turn reads of it is dfo-apis' current answer. A version 1 seed, an
        older Search page's spec block, is described as the `/v2` dataset route 5
        imports its identity to, so it keeps the series the user saw; a second seed
        reading a dataset a kept one reads fails as `SEED_DUPLICATE`.

        The seeds kept are stored as `search` stores the definite parts of a
        `/v2` answer (`store_search` of their `recorded_answer_digest`, which reads the
        currencies dfo-apis converts each to and no definition again, with origin
        `seed`), so `fetch`, `plan` and later turns' ledgers read them as they
        read a search. The output is the
        hand-back `orchestrate` gives the agent (`seeds_hand_back`): the kept seeds as
        `search` returns its parts, with their operations, and each seed
        left out with why.

        A seed data-mcp or Search could not be reached for fails its own
        step as `service_unavailable`; one Search does not resolve to the
        dataset the user brought fails as `SEED_DROPPED`. Either is left
        out, and the turn goes on from the other seeds, or from the question
        when none is kept. The `SEEDS_STEP_ID` step counts the seeds kept, or
        fails `service_unavailable` when none was kept and one could not be
        reached. A slot holding one `{spec_id, content_version}` reference
        fails that step as `SEED_REFERENCE_UNUSED`.

        `None` when no seed was taken: the turn starts from the question.
        """
        record_step = getattr(executor, "record_step", None)
        if isinstance(raw, dict):
            refuse_seed_reference(record_step)
        taken = take_seeds(raw, record_step=record_step)
        if not taken:
            if isinstance(raw, list) and raw:
                seeds_received(record_step, posted=len(raw), taken=0, kept=0)
            return None
        answers = await asyncio.gather(
            *(resolve_seed(definition_surface, item) for item in taken),
            return_exceptions=True,
        )
        parts: list[dict[str, Any]] = []
        definitions: dict[str, dict[str, Any]] = {}
        operations: list[list[dict[str, Any]]] = []
        unreachable: list[DefinitionNotResolvedError] = []
        drops: list[DroppedSeed] = []
        # The seed each kept dataset came from: a version 1 seed imports to a dataset
        # another seed may name.
        kept_at: dict[str, int] = {}
        for item, answer in zip(taken, answers, strict=True):
            # Named by the seed's position: Search gave no name the turn can trust.
            name = f"dataset {item.index + 1} from Search"
            if isinstance(answer, DefinitionNotResolvedError) and answer.retryable:
                logger.warning("data-mcp could not resolve seed %d", item.index, exc_info=answer)
                unreachable.append(answer)
                refuse_seed(
                    record_step,
                    item.index,
                    code="service_unavailable",
                    retry_mode="retry_after_delay",
                    detail=f"data-mcp could not resolve seed {item.index}: {answer}",
                )
                drops.append(DroppedSeed(name=name, reason="it could not be read just now"))
                continue
            if isinstance(answer, DefinitionNotResolvedError):
                reason = str(answer)
            elif isinstance(answer, BaseException):
                raise answer
            elif answer.dataset_id in kept_at:
                refuse_seed(
                    record_step,
                    item.index,
                    code=SEED_DUPLICATE,
                    detail=(
                        f"seed {item.index} reads the dataset seed {kept_at[answer.dataset_id]} "
                        f"reads ({answer.dataset_id}); a dataset is handed over once, and the "
                        "first stands"
                    ),
                )
                continue
            else:
                try:
                    source = answered_source(answer)
                except StaleSeedError as exc:
                    reason = str(exc)
                except ValidationError as exc:
                    logger.warning(
                        "Search's answer for seed %d cannot be read", item.index, exc_info=True
                    )
                    reason = f"Search's answer for it cannot be read ({exc.error_count()} errors)"
                else:
                    assert source.answer is not None
                    kept_at[answer.dataset_id] = item.index
                    parts.append(source.answer)
                    if source.definition is not None:
                        definitions[answer.dataset_id] = source.definition
                    operations.append(
                        [
                            operation.model_dump(mode="json", exclude_none=True)
                            for operation in item.seed.operations
                        ]
                    )
                    continue
            reason = reason.rstrip(".")
            refuse_seed(
                record_step,
                item.index,
                code=SEED_DROPPED,
                detail=f"seed {item.index} is left out: {reason}. Search for it again to add it.",
            )
            drops.append(DroppedSeed(name=name, reason=reason))
        seeds_received(
            record_step,
            posted=len(raw),
            taken=len(taken),
            kept=len(parts),
            unreachable=unreachable,
        )
        readings = (
            store_search(
                ctx.state,
                await recorded_answer_digest(
                    {"status": "definite", "parts": parts},
                    skill_descriptions={},
                    held=held_part_records(ctx.state).model_copy(
                        update={"definitions": definitions}
                    ),
                ),
                origin="seed",
            )
            if parts
            else []
        )
        return {
            "status": "Reading the datasets you brought from Search",
            "text": seeds_hand_back(
                # No question named a seed, so its part has no variable.
                [
                    {
                        **{key: value for key, value in reading.items() if key != "variable"},
                        "operations": asked,
                    }
                    for reading, asked in zip(readings, operations, strict=True)
                ],
                drops,
                budgets=turn_budgets(ctx.state),
            ),
        }

    return Node(run=receive_seeds)
