"""The orchestrator's `fetch` over an id the model read from before the conversation's
conversion to `/v2` datasets (`harness.turn.slots.keys.CONVERSATION_IDS_SLOT`).

An aliased id fetches the `/v2` dataset it became; an id dfo-apis refused to import is
refused `definition_not_held` before any read.
"""

from __future__ import annotations

from typing import Any, Final

from harness.tools.build import build_orchestrator_tools
from harness.tools.call import OrchestratorCall
from harness.turn.slots.keys import CONVERSATION_IDS_SLOT, ORCHESTRATOR_UNAVAILABLE_SLOT

_V1: Final = "spec_" + "1" * 32
_V2: Final = "spec_" + "2" * 32
_GONE: Final = "spec_" + "9" * 32


class _Unread:
    """A resolver and an executor no call of these tests reaches."""

    def __getattr__(self, name: str) -> Any:
        raise AssertionError(f"fetch read {name}")


def _fetch(state: dict[str, Any]) -> tuple[Any, OrchestratorCall]:
    tools = build_orchestrator_tools(resolver=_Unread(), executor=_Unread())
    fetch = next(tool for tool in tools if tool.__name__ == "fetch")
    CONVERSATION_IDS_SLOT.write(
        state, {"aliases": {_V1: _V2}, "history_only": {_GONE: "no_family"}}
    )
    return fetch, OrchestratorCall(state=state, turn_id="turn-1")


async def test_an_aliased_id_fetches_the_dataset_it_became() -> None:
    # The `/v2` dataset was refused earlier this turn, which `fetch` answers first.
    fetch, call = _fetch({ORCHESTRATOR_UNAVAILABLE_SLOT.key: {_V2: "Search refused it."}})

    result = await fetch(_V1, call)

    assert result["spec_id"] == _V2
    assert result["code"] == "capability_unavailable"


async def test_a_history_only_id_is_refused_before_any_read() -> None:
    fetch, call = _fetch({})

    result = await fetch(_GONE, call)

    assert result["spec_id"] == _GONE
    assert result["code"] == "definition_not_held"
