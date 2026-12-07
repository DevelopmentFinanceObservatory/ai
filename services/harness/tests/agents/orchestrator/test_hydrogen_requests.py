"""The Gemini requests the orchestrator sends, against recorded ones.

`fixtures/agents/orchestrator_requests/hydrogen_*.json` pin them: each scenario of
`pai_runs.SCENARIOS` replayed with its model replies, search results and
hand-back, the refused plan's next step worded as `plan_done` words it, and
each tool's declaration.

A request is stored without its HTTP options, which configure the client and
are not sent to the model. Rewrite the files after a change that moves what the
orchestrator sends on Hydrogen, then run the tests again without the variable:

    ORCHESTRATOR_REQUESTS=write \\
        uv run --package harness pytest services/harness/tests/agents/orchestrator/test_hydrogen_requests.py

A write run fails each test whose file it changed.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest
from harness.agents.orchestrator.declarations import tool_declaration
from harness.graph.nodes.plan_done import _refusal_step
from harness.tools.build import TOOL_NAMES, build_orchestrator_tools

from ...support.agents.pai_runs import RECORDED, SCENARIOS, hand_back_of, run_scenario

pytestmark = pytest.mark.usefixtures("hydrogen_studio")

_WRITING = os.environ.get("ORCHESTRATOR_REQUESTS") == "write"


def _dump(request: Any) -> dict[str, Any]:
    config = request.generate_config.model_dump(mode="json", exclude_none=True)
    config.pop("http_options", None)
    return {
        "model": request.model,
        "contents": [c.model_dump(mode="json", exclude_none=True) for c in request.content_list],
        "config": config,
    }


async def _unused(**kwargs: Any) -> Any:
    raise AssertionError("no call expected")


def _declarations() -> dict[str, dict[str, Any]]:
    tools = build_orchestrator_tools(resolver=_unused, executor=_unused)
    return {
        tool.__name__: tool_declaration(tool).model_dump(mode="json", exclude_none=True)
        for tool in tools
    }


def diff(left: Any, right: Any, path: str = "") -> list[tuple[str, Any, Any]]:
    """Field-level differences between two JSON values, the recorded on the left."""
    if isinstance(left, dict) and isinstance(right, dict):
        found = []
        for key in sorted(set(left) | set(right), key=str):
            where = f"{path}.{key}" if path else str(key)
            found += diff(left.get(key, "<absent>"), right.get(key, "<absent>"), where)
        return found
    if isinstance(left, list) and isinstance(right, list) and len(left) == len(right):
        return [
            h
            for i, (a, b) in enumerate(zip(left, right, strict=True))
            for h in diff(a, b, f"{path}[{i}]")
        ]
    return [] if left == right else [(path, left, right)]


def _check(path: Path, produced: Any) -> None:
    """Hold `produced` against `path`, or write it there on a write run."""
    stored = json.loads(path.read_text()) if path.exists() else None
    if _WRITING and stored != produced:
        path.write_text(json.dumps(produced, indent=2, ensure_ascii=False) + "\n")
        pytest.fail(f"wrote {path.name}")
    assert stored is not None, f"{path.name} is missing; record it with ORCHESTRATOR_REQUESTS=write"
    assert diff(stored, produced) == []


@pytest.mark.parametrize("scenario", list(SCENARIOS))
async def test_every_request_is_the_recorded_one(scenario: str) -> None:
    scripted, _, _ = await run_scenario(scenario, SCENARIOS[scenario])

    _check(RECORDED / f"hydrogen_{scenario}.json", [_dump(r) for r in scripted.requests])


def test_each_declaration_is_the_recorded_one() -> None:
    built = _declarations()

    assert list(built) == list(TOOL_NAMES)
    _check(RECORDED / "hydrogen_declarations.json", built)


@pytest.mark.parametrize("scenario", list(SCENARIOS))
def test_every_recorded_request_sends_the_recorded_declarations(scenario: str) -> None:
    declarations = json.loads((RECORDED / "hydrogen_declarations.json").read_text())

    for request in json.loads((RECORDED / f"hydrogen_{scenario}.json").read_text()):
        (tool,) = request["config"]["tools"]
        assert tool["function_declarations"] == [declarations[n] for n in TOOL_NAMES]


def test_the_recorded_plan_hand_back_holds_plan_dones_refusal_step() -> None:
    """The `plan` scenario's hand-back, which its replay reads back, words the
    refused plan's next step as `plan_done` words it now."""
    hand_back = hand_back_of("plan")

    assert hand_back is not None
    assert hand_back.result["result"].count(_refusal_step()) == 1
