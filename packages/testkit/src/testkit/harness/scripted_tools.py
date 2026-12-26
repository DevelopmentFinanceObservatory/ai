"""The orchestrator's tools over a scripted surface, and the model calls that use them.

`scripted_orchestrator` builds the real orchestrator agent
(`harness.agents.orchestrator.agent.orchestrator_agent`) on the real tools
(`harness.tools.build.build_orchestrator_tools`), bound to stand-ins:
`CannedSearch` answers `search` from dfo-apis' route 4 answers, such as the one
`definite_envelope` builds, and `no_resolver` and `no_executor` fail the test on any call they
receive. Pass `testkit.harness.scripted.ScriptedExecutor()` as the executor for a
turn that fetches or draws.

`search_call`, `fetch_call`, `make_charts_call` with `chart`, `plan_call` and
`ask_user_call` build the function call parts a scripted model reply sends
(`testkit.harness.scripted_genai.reply`).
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
    """A resolver for a turn that must not search."""
    raise AssertionError(f"no search expected, got {kwargs}")


async def no_executor(*, tool: str, args: dict[str, Any], on_progress: Any = None) -> Any:
    """An executor for a turn that must not call one."""
    raise AssertionError(f"no tool call expected, got {tool}")


def definite_envelope(
    *, spec_id: str = SCRIPTED_SPEC, sentence: str = "Life expectancy in Kenya"
) -> dict[str, Any]:
    """dfo-apis' route 4 answer with one definite part describing the dataset `spec_id`
    with `sentence`: Kenya, asked, over 1960 to 2023."""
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
    """`answer`, a route 4 answer to a search for `parts`, digested as
    `harness.studio.clients.resolver.McpResolver` digests it
    (`harness.pipeline.answer_digest.recorded_answer_digest`): with the definition and
    currencies the dfo-apis client the process holds stores for each definite part's
    dataset, none where it holds no client.

    Raises:
        ResolverError: If the digest cannot read `answer` for `parts`.
    """
    try:
        return await recorded_answer_digest(answer, skill_descriptions={}, request_parts=parts)
    except ValueError as exc:
        raise ResolverError(f"search answered unreadably: {exc}") from exc


class CannedSearch:
    """A resolver answering each search with the next route 4 answer, digested as
    `harness.studio.clients.resolver.McpResolver` digests it (`canned_digest`).
    `calls` records each call's arguments. A search past the last answer raises
    `ResolverError`, as does an answer the digest cannot read for the parts asked."""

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
    """The orchestrator agent on its real tools, bound to `resolver` (search),
    `executor` (fetch, describe, draw), `surface` (an approved plan's steps),
    `definition_surface` (a definition on record) and `recall_part`."""
    tools = build_orchestrator_tools(
        resolver=resolver,
        executor=executor,
        surface=surface,
        definition_surface=definition_surface,
        recall_part=recall_part,
    )
    return orchestrator_agent(tools)


def search_call(*variables: str) -> types.Part:
    """A `search` call with one part per variable."""
    return call_part("search", {"parts": [{"variable": variable} for variable in variables]})


def fetch_call(spec_id: str = SCRIPTED_SPEC, **args: Any) -> types.Part:
    """A `fetch` call; `args` are its `scope`, `stat_vars` or `breakdown`."""
    return call_part("fetch", {"spec_id": spec_id, **args})


def chart(
    frame: str,
    *,
    type_: str = "line_chart",
    title: str = "Life expectancy in Kenya",
    select: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """One `make_charts` chart on `frame`, its `select` sent as `select_json`.
    Left unset, the select names the one series of a scripted frame
    (`testkit.harness.scripted.ScriptedExecutor`)."""
    if select is None:
        select = {"stat_var": "dcid:LifeExpectancy_Person"}
    return {"frame": frame, "type": type_, "title": title, "select_json": json.dumps(select)}


def make_charts_call(*charts: Mapping[str, Any]) -> types.Part:
    """A `make_charts` call drawing `charts`, each built with `chart`."""
    return call_part("make_charts", {"charts": list(charts)})


def plan_call(brief: str, *asks: str) -> types.Part:
    """A `plan` call handing `brief` and its `asks` to the planner. Given no
    asks, it lists `brief` as the one output asked for, since the `plan` tool
    refuses a call that lists none. It says no part of the question is left out."""
    return call_part("plan", {"brief": brief, "asks": list(asks or (brief,)), "left_out": []})


def ask_user_call(question: str, *options: str) -> types.Part:
    """An `ask_user` call putting `question` to the user with `options`."""
    return call_part(
        "ask_user",
        {"questions": [{"question": question, "options": [{"label": o} for o in options]}]},
    )
