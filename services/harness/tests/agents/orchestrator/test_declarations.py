"""The orchestrator's `ask_user` and `get_skill` declarations, against the
planner's.

`tests/fixtures/agents/orchestrator_requests/shared_tool_declarations.json` pins both
declarations byte for byte, as `tool_declaration` builds them, and a text
`harness.tools.shared` states reaches the orchestrator's and the planner's
alike.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from harness.agents.orchestrator.declarations import described_declaration, tool_declaration
from harness.plan.texts import (
    ASK_USER_DESCRIPTION,
    ASK_USER_NAME,
    ASK_USER_PARAM_DESCRIPTIONS,
    GET_SKILL_DESCRIPTION,
    GET_SKILL_NAME,
    GET_SKILL_PARAM_DESCRIPTIONS,
)
from harness.tools.build import TOOL_NAMES, build_orchestrator_tools
from harness.tools.shared import ask_user_fields, get_skill_fields

_RECORDED = Path(__file__).parents[2] / "fixtures" / "agents" / "orchestrator_requests"


async def _unused(**kwargs: Any) -> Any:
    raise AssertionError("no call expected")


def _bytes(value: Any) -> str:
    """JSON in key order, so a reordered schema is a difference."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _shared_declarations() -> dict[str, dict[str, Any]]:
    tools = build_orchestrator_tools(resolver=_unused, executor=_unused)
    return {
        tool.__name__: tool_declaration(tool).model_dump(mode="json", exclude_none=True)
        for tool in tools
        if tool.__name__ in {ASK_USER_NAME, GET_SKILL_NAME}
    }


def test_ask_user_and_get_skill_declarations_are_pinned() -> None:
    """`shared_tool_declarations.json` holds the declarations of `ask_user` and
    `get_skill`, byte for byte."""
    recorded = (_RECORDED / "shared_tool_declarations.json").read_text()

    assert _bytes(_shared_declarations()) == _bytes(json.loads(recorded))


def test_the_shared_tool_names_are_the_orchestrators() -> None:
    assert {ASK_USER_NAME, GET_SKILL_NAME} <= set(TOOL_NAMES)


def _planner_side(name: str) -> dict[str, Any]:
    """The declaration another agent builds from the shared object alone."""
    if name == ASK_USER_NAME:
        fields = ask_user_fields()
        description, texts = ASK_USER_DESCRIPTION, ASK_USER_PARAM_DESCRIPTIONS
    else:
        fields = get_skill_fields()
        description, texts = GET_SKILL_DESCRIPTION, GET_SKILL_PARAM_DESCRIPTIONS
    return described_declaration(
        name, description=description, fields=fields, texts=texts
    ).model_dump(mode="json", exclude_none=True)


@pytest.mark.parametrize(
    ("name", "texts", "path"),
    [
        (ASK_USER_NAME, ASK_USER_PARAM_DESCRIPTIONS, "questions.question"),
        (GET_SKILL_NAME, GET_SKILL_PARAM_DESCRIPTIONS, "skill_id"),
    ],
)
def test_a_changed_shared_text_moves_both_consumers(
    monkeypatch: pytest.MonkeyPatch, name: str, texts: dict[str, str], path: str
) -> None:
    orchestrator = _shared_declarations()[name]
    other = _planner_side(name)
    assert _bytes(orchestrator) == _bytes(other)

    monkeypatch.setitem(texts, path, "Changed text.")

    moved_orchestrator = _shared_declarations()[name]
    moved_other = _planner_side(name)
    assert "Changed text." in _canonical(moved_orchestrator)
    assert "Changed text." in _canonical(moved_other)
    assert _bytes(moved_orchestrator) == _bytes(moved_other)
