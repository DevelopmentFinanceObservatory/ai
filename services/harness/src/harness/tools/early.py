"""The early load: the `fetch` of the one dataset a search settles, started before the model asks.

It runs the orchestrator's `fetch` on a copy of the turn's state, so it makes the calls a plain
`fetch` by the model makes, and only their answers are kept. A guest's search starts none: a version
dfo-apis has yet to build would take one of the guest's few builds for data the model may never ask
for, which an approved card's builds then lack.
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

type StartEarlyLoad = Callable[[OrchestratorCall, Sequence[Mapping[str, Any]]], None]


@dataclass(frozen=True, kw_only=True)
class EarlyFetch:
    """Where an early load runs. `start` must return at once, and `executor` and
    `definition_surface` keep the answers of that fetch's calls.
    """

    start: Callable[[str, Callable[[], Awaitable[Mapping[str, Any]]]], None]
    executor: Executor
    definition_surface: ToolSurface


def _settled_spec(parts: Sequence[Mapping[str, Any]]) -> str | None:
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
            # Every change to a value of the state is a write of its key, so a shallow copy keeps
            # the two apart.
            copied = OrchestratorCall(state=call.state.copy(), turn_id=call.turn_id)
            early.start(spec_id, lambda: fetch(spec_id, copied))
        except Exception as exc:
            # The type alone: a message can quote the question or the data.
            logger.warning("early load: not started (%s)", type(exc).__name__)

    return start


__all__ = ["EarlyFetch", "StartEarlyLoad", "early_load"]
