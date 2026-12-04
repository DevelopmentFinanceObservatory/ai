"""The orchestrator's nine declarations, built without ADK, against the bytes ADK sent.

`fixtures/orchestrator_requests/flash_declarations.json` holds each tool's
declaration as ADK's `FunctionTool` built it, recorded before the orchestrator
left ADK. `tool_declaration` must give the same JSON for every tool, and the
same bytes as the recorded requests carried them.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from harness.orchestrator_tools import TOOL_NAMES, build_orchestrator_tools
from harness.shared_tools import (
    ASK_USER_DESCRIPTION,
    ASK_USER_NAME,
    ASK_USER_PARAM_DESCRIPTIONS,
    GET_SKILL_DESCRIPTION,
    GET_SKILL_NAME,
    GET_SKILL_PARAM_DESCRIPTIONS,
    ask_user_fields,
    get_skill_fields,
)
from orchestrator.declarations import described_declaration, tool_declaration

# The recorded requests are Flash's bytes (`flash_studio`).
pytestmark = pytest.mark.usefixtures("flash_studio")

_RECORDED = Path(__file__).parent.parent / "fixtures" / "orchestrator_requests"


async def _unused(**kwargs: Any) -> Any:
    raise AssertionError("no call expected")


def _declarations() -> dict[str, dict[str, Any]]:
    tools = build_orchestrator_tools(resolver=_unused, executor=_unused)
    return {
        tool.__name__: tool_declaration(tool).model_dump(mode="json", exclude_none=True)
        for tool in tools
    }


def _bytes(value: Any) -> str:
    """JSON in key order, so a reordered schema is a difference."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


@pytest.mark.parametrize("name", TOOL_NAMES)
def test_each_declaration_is_the_one_adk_built(name: str) -> None:
    recorded = json.loads((_RECORDED / "flash_declarations.json").read_text())

    assert _canonical(_declarations()[name]) == _canonical(recorded[name])


@pytest.mark.parametrize("scenario", ["answer", "plan", "ask"])
def test_each_declaration_is_the_one_every_recorded_request_sent(scenario: str) -> None:
    requests = json.loads((_RECORDED / f"flash_{scenario}.json").read_text())
    built = _declarations()

    for request in requests:
        (tool,) = request["config"]["tools"]
        sent = tool["function_declarations"]
        assert [declaration["name"] for declaration in sent] == list(TOOL_NAMES)
        assert [_canonical(d) for d in sent] == [_canonical(built[n]) for n in TOOL_NAMES]


def test_a_changed_description_is_caught() -> None:
    """Control: the comparison sees a one-word change."""
    recorded = json.loads((_RECORDED / "flash_declarations.json").read_text())
    changed = {**_declarations()["fetch"]}
    changed["description"] += " Changed."

    assert _canonical(changed) != _canonical(recorded["fetch"])


def _shared_declarations() -> dict[str, dict[str, Any]]:
    tools = build_orchestrator_tools(resolver=_unused, executor=_unused)
    return {
        f"{variant}/{descriptions}/{tool.__name__}": tool_declaration(
            tool, variant=variant, descriptions=descriptions
        ).model_dump(mode="json", exclude_none=True)
        for variant in ("flash", "hydrogen")
        for descriptions in ("full", "minimal")
        for tool in tools
        if tool.__name__ in {ASK_USER_NAME, GET_SKILL_NAME}
    }


def test_ask_user_and_get_skill_declarations_are_pinned_in_every_surface() -> None:
    """`shared_tool_declarations.json` holds the Flash and Hydrogen, full and
    minimal declarations of `ask_user` and `get_skill`, byte for byte."""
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
    orchestrator = _shared_declarations()[f"flash/minimal/{name}"]
    other = _planner_side(name)
    assert _bytes(orchestrator) == _bytes(other)

    monkeypatch.setitem(texts, path, "Changed text.")

    moved_orchestrator = _shared_declarations()[f"flash/minimal/{name}"]
    moved_other = _planner_side(name)
    assert "Changed text." in _canonical(moved_orchestrator)
    assert "Changed text." in _canonical(moved_other)
    assert _bytes(moved_orchestrator) == _bytes(moved_other)
