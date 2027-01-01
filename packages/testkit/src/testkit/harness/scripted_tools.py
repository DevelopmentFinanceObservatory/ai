"""The real orchestrator agent on its real tools, bound to stand-ins, and the function call parts a
scripted model reply sends.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

from google.genai import types
from harness.agents.orchestrator.agent import Orchestrator, orchestrator_agent
from harness.pipeline.answer_digest import recorded_answer_digest
from harness.pipeline.contracts import ResolverError
from harness.pipeline.surface.tool_surface import ToolSurface
from harness.tools.build import build_orchestrator_tools
from harness.tools.search import Resolver
from harness.turn.executor import Executor

from testkit.harness.scripted import SCRIPTED_SPEC
from testkit.harness.scripted_genai import call_part
from testkit.v2_contract import search_answer


async def no_resolver(**kwargs: Any) -> dict[str, Any]:
    raise AssertionError(f"no search expected, got {kwargs}")


async def no_executor(*, tool: str, args: dict[str, Any], on_progress: Any = None) -> Any:
    raise AssertionError(f"no tool call expected, got {tool}")


def definite_envelope(
    *, spec_id: str = SCRIPTED_SPEC, sentence: str = "Life expectancy in Kenya"
) -> dict[str, Any]:
    part = {
        "index": 0,
        "status": "definite",
        "dataset": {"id": spec_id, "href": f"/v2/datasets/{spec_id}"},
        "sentence": sentence,
        "coverage": {"kind": "exact", "from": 1960, "to": 2023, "rows": 64},
        "members": {"count": 1, "exact": True, "served": 1},
        "names": [
            {
                "about": "where:",
                "kind": "place",
                "label": "Kenya",
                "node": "country/KEN",
                "origin": "asked",
            }
        ],
        "alternatives": [],
        "warnings": [],
    }
    return search_answer(part)


async def canned_digest(
    answer: Mapping[str, Any], *, parts: Sequence[Mapping[str, Any]] | None
) -> dict[str, Any]:
    """`answer`, a route 4 answer to a search for `parts`, digested as `McpResolver` digests it.
    Raises `ResolverError` if the digest cannot read it.
    """
    try:
        return await recorded_answer_digest(answer, skill_descriptions={}, request_parts=parts)
    except ValueError as exc:
        raise ResolverError(f"search answered unreadably: {exc}") from exc


class CannedSearch:
    """A resolver answering each search with the next answer. A search past the last one raises
    `ResolverError`.
    """

    def __init__(self, *answers: Mapping[str, Any]) -> None:
        self._answers = [dict(answer) for answer in answers]
        self.calls: list[dict[str, Any]] = []

    async def __call__(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        if not self._answers:
            raise ResolverError("no further search result was scripted")
        return await canned_digest(self._answers.pop(0), parts=kwargs.get("parts"))


def scripted_orchestrator(
    *,
    resolver: Resolver = no_resolver,
    executor: Executor = no_executor,
    surface: ToolSurface | None = None,
    definition_surface: ToolSurface | None = None,
    recall_part: Callable[..., Awaitable[dict[str, Any]]] | None = None,
) -> Orchestrator:
    tools = build_orchestrator_tools(
        resolver=resolver,
        executor=executor,
        surface=surface,
        definition_surface=definition_surface,
        recall_part=recall_part,
    )
    return orchestrator_agent(tools)


def search_call(*variables: str) -> types.Part:
    return call_part("search", {"parts": [{"variable": variable} for variable in variables]})


def fetch_call(spec_id: str = SCRIPTED_SPEC, **args: Any) -> types.Part:
    return call_part("fetch", {"spec_id": spec_id, **args})


def chart(
    frame: str,
    *,
    type_: str = "line_chart",
    title: str = "Life expectancy in Kenya",
    select: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if select is None:
        select = {"stat_var": "dcid:LifeExpectancy_Person"}
    return {"frame": frame, "type": type_, "title": title, "select_json": json.dumps(select)}


def make_charts_call(*charts: Mapping[str, Any]) -> types.Part:
    return call_part("make_charts", {"charts": list(charts)})


def plan_call(brief: str, *asks: str) -> types.Part:
    """With no `asks`, `brief` is listed as the one output asked for, since the `plan` tool refuses
    a call that lists none.
    """
    return call_part("plan", {"brief": brief, "asks": list(asks or (brief,)), "left_out": []})


def ask_user_call(question: str, *options: str) -> types.Part:
    return call_part(
        "ask_user",
        {"questions": [{"question": question, "options": [{"label": o} for o in options]}]},
    )
