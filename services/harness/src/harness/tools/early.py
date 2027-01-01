"""The early load, the `fetch` of the one dataset a search settles, started before the model asks.

When `search` returns one part, `definite` and with a spec_id, `early_load` starts the
orchestrator's own `fetch` of that spec_id, with no other argument, on a copy of the
turn's state. `fetch` settles the window, the family reading and the prices as it does
for the model, so it makes the calls a plain `fetch` by the model makes. They go through
`EarlyFetch.executor` and `EarlyFetch.definition_surface`, which keep each answer for
that `fetch` to take (`harness.studio.clients.early_load`). The copy and the result are
dropped, the decision on the part's prices included.

A spec_id whose data the turn holds (`harness.tools.fetch.fetched_spec_ids`) starts
nothing, and neither does a fault while starting. Nor does a guest's search: a version
dfo-apis has yet to build would take one of the guest's few builds for data the model may
never ask for, which the builds of an approved card then lack.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from common.apis.versions import VERSIONS_ROUTE
from common.service.caller import signed_in

from harness.pipeline.surface.tool_surface import ToolSurface
from harness.tools.call import OrchestratorCall
from harness.tools.fetch import build_fetch, fetched_spec_ids
from harness.turn.executor import Executor

if TYPE_CHECKING:
    from harness.tools.build import ToolContext

logger = logging.getLogger(__name__)

# Given the `search` call and the parts it returns, starts an early load or nothing.
type StartEarlyLoad = Callable[[OrchestratorCall, Sequence[Mapping[str, Any]]], None]


@dataclass(frozen=True, kw_only=True)
class EarlyFetch:
    """Where an early load runs: `start` runs a fetch, named by its spec_id, as a task of
    its own and returns at once, and `executor` and `definition_surface` make that
    fetch's calls and keep their answers."""

    start: Callable[[str, Callable[[], Awaitable[Mapping[str, Any]]]], None]
    executor: Executor
    definition_surface: ToolSurface


def _settled_spec(parts: Sequence[Mapping[str, Any]]) -> str | None:
    """The spec_id of the one part of `parts` when it is `definite`, else `None`."""
    if len(parts) != 1 or parts[0].get("status") != "definite":
        return None
    return parts[0].get("spec_id")


def early_load(ctx: ToolContext, early: EarlyFetch) -> StartEarlyLoad:
    """What `search` calls with the parts it returns. It returns at once and never raises."""
    fetch = build_fetch(
        replace(
            ctx,
            executor=early.executor,
            surface=None,
            definition_surface=early.definition_surface,
            stated_scope=None,
            deciding={},
        )
    )

    def start(call: OrchestratorCall, parts: Sequence[Mapping[str, Any]]) -> None:
        try:
            if not signed_in(VERSIONS_ROUTE):
                return
            spec_id = _settled_spec(parts)
            if spec_id is None or spec_id in fetched_spec_ids(call.state):
                return
            # Every change to a value of the state is a write of its key
            # (`harness.plan.state.slot.view_of`), so a shallow copy keeps the two apart.
            copied = OrchestratorCall(state=call.state.copy(), turn_id=call.turn_id)
            early.start(spec_id, lambda: fetch(spec_id, copied))
        except Exception as exc:
            # The type alone: a message can quote the question or the data.
            logger.warning("early load: not started (%s)", type(exc).__name__)

    return start


__all__ = ["EarlyFetch", "StartEarlyLoad", "early_load"]
