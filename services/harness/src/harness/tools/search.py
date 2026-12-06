"""The resolver the orchestrator's `search` calls and the search context it passes."""

from __future__ import annotations

from typing import Any, Protocol

from data_mcp.search.tool import SearchContext

from harness.graph.state import conversation_readings
from harness.pipeline.surface.context import current_user_message
from harness.plan.search.scope_choices import PartScope, carried_entries
from harness.plan.state.plan_slots import SessionState

# Skills a search result names, as shown to the model, as data-mcp's search
# digest shows them; the rest are counted.
_SKILLS_SHOWN = 5


class Resolver(Protocol):
    """Stands in for data-mcp `search`: the question and its search parts ->
    the search digest (`harness.tool_contracts.resolver_digest`).

    A parsed search sends its parts, with `question` the user's words sent
    beside them, which Search echoes and does not read, or `None`. A raw-text
    search (`raw_text=True`) sends the words Search reads as `question` and no
    parts. `context` is the conversation a parsed search is made in
    (`_search_context`); a raw-text search is sent none.
    """

    async def __call__(
        self,
        *,
        question: str | None,
        parts: list[dict[str, Any]],
        raw_text: bool = False,
        context: SearchContext | None = None,
    ) -> dict[str, Any]: ...


def _search_context(state: SessionState) -> SearchContext:
    """The conversation a parsed search is made in: the user's message for the
    turn (`current_user_message`) and the entries carried from the scope
    choices of every earlier search, the earlier turns' readings
    (`ORCHESTRATOR_PRIOR_LEDGER_KEY`) and then this turn's
    (`ORCHESTRATOR_SEARCHES_KEY`), oldest first (`carried_entries`), less
    the axes the planner's own words settled on a reading (`planner_axes`).
    """
    scoped = [reading for reading in conversation_readings(state) if reading.get("scope")]
    scopes = [PartScope.model_validate(reading["scope"]) for reading in scoped]
    planner = {
        scope.compiled.spec_id: reading["planner_axes"]
        for scope, reading in zip(scopes, scoped, strict=True)
        if reading.get("planner_axes")
    }
    return SearchContext(
        user_message=current_user_message.get() or None,
        carried_entries=[
            entry.model_dump(mode="json", exclude_none=True)
            for entry in carried_entries(scopes, planner=planner)
        ],
    )
