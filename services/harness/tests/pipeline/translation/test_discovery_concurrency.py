"""Discovery under concurrent tool calls, which share one session state.

`search` runs with `discovery_lock` released. The budget must stay exact and no sibling's record be
lost.
"""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Callable
from typing import Any

import pytest
from fastmcp import FastMCP
from fastmcp.tools import ToolResult
from harness.agents.host.surface import child_executor
from harness.pipeline.surface.parent import ParentSurface
from harness.pipeline.surface.tool_surface import ProgressCallback, ToolCallResult
from harness.pipeline.translation.discovery.deadline import SEARCH
from harness.pipeline.translation.discovery.describe import requirement_revision
from harness.pipeline.translation.discovery.discover_source import (
    DISCOVERY_CALL_BUDGET,
    DISCOVERY_CALL_BUDGET_PER_REQUIREMENT,
    build_discover_source,
)
from harness.pipeline.translation.discovery.log import load_log
from harness.plan.model.decisions import Decision, PlanStatus, ResolvedBy
from harness.plan.model.plan import Plan, plan_revision
from harness.plan.model.requirements import (
    DatasetRequirement,
    Entity,
    EvidenceRequirement,
    Unit,
)
from harness.plan.terms.records import GroupBy, Period

from ...support.plan.requirement_builders import aggregate_of
from ...support.search_results import search_result_parts
from .conftest import answer, answer_part

SPEC = "spec_" + "a" * 32

ContextHolding = Callable[[Plan], Any]

# More than `DISCOVERY_CALL_BUDGET` (8).
N_CONCURRENT = 12


def _answer() -> dict[str, Any]:
    return answer(answer_part(SPEC, "debt service paid by Kenya"))


def _slow_server(*, calls: list[dict[str, Any]], concurrency: list[int]) -> FastMCP:
    """`search` sleeps, so every concurrent call is in flight before any of them returns."""
    server = FastMCP(name="data-mcp")
    in_flight = 0

    @server.tool(name="search")
    async def search(parts: list[dict[str, Any]]) -> ToolResult:
        nonlocal in_flight
        calls.append({"parts": parts})
        in_flight += 1
        concurrency.append(in_flight)
        await asyncio.sleep(0.02)
        in_flight -= 1
        return ToolResult(content="digest", **search_result_parts(_answer()))

    return server


def _plan(requirement_ids: list[str]) -> Plan:
    decision = Decision(
        slot="measure",
        description="What to measure Kenya's dependence by.",
        options=["annual debt service", "total debt stock"],
        chosen="annual debt service",
        resolved_by=ResolvedBy.PLANNER_DEFAULT,
        rationale="Debt service is the standard measure for near-term dependence.",
    )
    requirements: list[EvidenceRequirement] = []
    for requirement_id in requirement_ids:
        requirements.append(
            DatasetRequirement(
                id=requirement_id,
                decision_ids=["measure"],
                measure="external debt service paid",
                entities=[Entity(name="Kenya", role="debtor")],
                period=Period(start=2015, end=2024),
                unit=Unit(currency="USD", prices="current"),
            )
        )
        requirements.append(aggregate_of(f"{requirement_id}_total", requirement_id, GroupBy.PERIOD))
    return Plan(
        question="How much does Kenya pay to service its debt each year?",
        decisions=[decision],
        evidence_requirements=requirements,
        status=PlanStatus.DRAFT,
    )


def _discover_source(surface: ParentSurface) -> Any:
    return build_discover_source(surface=surface)


def _never_answers_server() -> FastMCP:
    """`search` never returns, so only the surface's deadline ends the call."""
    server = FastMCP(name="data-mcp")

    @server.tool(name="search")
    async def search(parts: list[dict[str, Any]]) -> ToolResult:
        await asyncio.sleep(3600)
        raise AssertionError("never reached: the deadline should have cut this off first")

    return server


# Three concurrent calls each, none reaching its per-requirement ceiling, so the revision's total
# budget is what caps successes.
_FOUR_REQUIREMENTS = [f"requirement_{i}" for i in range(4)]


async def test_concurrent_discovery_keeps_the_budget(context_holding: ContextHolding) -> None:
    calls: list[dict[str, Any]] = []
    concurrency: list[int] = []
    surface = ParentSurface(
        servers=(_slow_server(calls=calls, concurrency=concurrency),), executor=child_executor
    )
    discover_source = _discover_source(surface)
    context = context_holding(_plan(_FOUR_REQUIREMENTS))

    results = await asyncio.gather(
        *[
            discover_source(
                requirement_id=_FOUR_REQUIREMENTS[i % len(_FOUR_REQUIREMENTS)], state=context.state
            )
            for i in range(N_CONCURRENT)
        ]
    )

    ok_count = sum(1 for r in results if r["outcome"] == "ok")
    budget_exhausted_count = sum(1 for r in results if r.get("code") == "budget_exhausted")

    assert len(calls) == DISCOVERY_CALL_BUDGET
    assert ok_count == DISCOVERY_CALL_BUDGET
    assert budget_exhausted_count == N_CONCURRENT - DISCOVERY_CALL_BUDGET


async def test_concurrent_discovery_keeps_every_record(context_holding: ContextHolding) -> None:
    calls: list[dict[str, Any]] = []
    concurrency: list[int] = []
    surface = ParentSurface(
        servers=(_slow_server(calls=calls, concurrency=concurrency),), executor=child_executor
    )
    discover_source = _discover_source(surface)
    plan = _plan(_FOUR_REQUIREMENTS)
    context = context_holding(plan)

    await asyncio.gather(
        *[
            discover_source(
                requirement_id=_FOUR_REQUIREMENTS[i % len(_FOUR_REQUIREMENTS)], state=context.state
            )
            for i in range(N_CONCURRENT)
        ]
    )

    revision = plan_revision(plan)
    log = load_log(context.state)
    assert log.calls(revision) == DISCOVERY_CALL_BUDGET
    assert len(log.records) == DISCOVERY_CALL_BUDGET


async def test_concurrent_discovery_across_distinct_requirements_all_land(
    context_holding: ContextHolding,
) -> None:
    calls: list[dict[str, Any]] = []
    concurrency: list[int] = []
    surface = ParentSurface(
        servers=(_slow_server(calls=calls, concurrency=concurrency),), executor=child_executor
    )
    discover_source = _discover_source(surface)
    requirement_ids = [f"requirement_{i}" for i in range(5)]  # within DISCOVERY_CALL_BUDGET
    plan = _plan(requirement_ids)
    context = context_holding(plan)

    await asyncio.gather(
        *[
            discover_source(requirement_id=requirement_id, state=context.state)
            for requirement_id in requirement_ids
        ]
    )

    revision = plan_revision(plan)
    log = load_log(context.state)
    assert set(log.sources) == set(requirement_ids)
    assert log.calls(revision) == len(requirement_ids)


async def test_concurrent_searches_overlap_within_the_budget(
    context_holding: ContextHolding,
) -> None:
    # `max(concurrency)` is 1 here if `discovery_lock` is taken across `discover_source`'s whole
    # body.
    calls: list[dict[str, Any]] = []
    concurrency: list[int] = []
    surface = ParentSurface(
        servers=(_slow_server(calls=calls, concurrency=concurrency),), executor=child_executor
    )
    discover_source = _discover_source(surface)
    context = context_holding(_plan(_FOUR_REQUIREMENTS))

    await asyncio.gather(
        *[
            discover_source(
                requirement_id=_FOUR_REQUIREMENTS[i % len(_FOUR_REQUIREMENTS)], state=context.state
            )
            for i in range(N_CONCURRENT)
        ]
    )

    assert len(calls) == DISCOVERY_CALL_BUDGET
    assert max(concurrency) > 1


class _RaisesNTimesThenAnswers:
    """The first `n` calls raise an exception `discover_source` does not catch and record."""

    def __init__(self, n: int) -> None:
        self._n = n
        self.calls = 0

    async def call_tool(
        self,
        *,
        op: Any,
        arguments: dict[str, object],
        on_progress: ProgressCallback | None = None,
    ) -> ToolCallResult:
        del op, arguments
        self.calls += 1
        if self.calls <= self._n:
            raise RuntimeError("boom")
        return ToolCallResult(is_error=False, **search_result_parts(_answer()))


async def test_a_reservation_is_released_when_the_search_raises(
    context_holding: ContextHolding,
) -> None:
    # If a raise did not release its reservation, these alone would exhaust the requirement's share.
    surface = _RaisesNTimesThenAnswers(DISCOVERY_CALL_BUDGET_PER_REQUIREMENT)
    discover_source = _discover_source(surface)
    context = context_holding(_plan(["annual_debt_service"]))

    for _ in range(DISCOVERY_CALL_BUDGET_PER_REQUIREMENT):
        with pytest.raises(RuntimeError, match="boom"):
            await discover_source(requirement_id="annual_debt_service", state=context.state)

    assert load_log(context.state).records == ()

    result = await discover_source(requirement_id="annual_debt_service", state=context.state)

    assert result["outcome"] == "ok"


def test_discovery_lock_is_synchronous() -> None:
    # An `await` inside `discovery_lock` would let two concurrent callers each take a different
    # lock.
    from harness.pipeline.translation.discovery.log import discovery_lock  # noqa: PLC0415

    assert inspect.iscoroutinefunction(discovery_lock) is False


class _State:
    """A `dict` does not satisfy `SessionState` under `ty`: its `__setitem__` is positional-only."""

    def __init__(self, data: dict[str, Any] | None = None) -> None:
        self._data: dict[str, Any] = dict(data) if data else {}

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)

    def __setitem__(self, key: str, value: Any) -> None:
        self._data[key] = value


def test_one_session_takes_one_lock() -> None:
    from harness.pipeline.translation.discovery.log import discovery_lock  # noqa: PLC0415

    state = _State()

    assert discovery_lock(state) is discovery_lock(state)


async def test_a_timed_out_search_is_counted_against_the_budget(
    context_holding: ContextHolding,
) -> None:
    # Every call targets one requirement, so its share of the budget runs out before the revision's.
    surface = ParentSurface(
        servers=(_never_answers_server(),),
        executor=child_executor,
        call_timeouts={SEARCH: 0.02},
    )
    discover_source = _discover_source(surface)
    plan = _plan(["annual_debt_service"])
    context = context_holding(plan)
    revision = plan_revision(plan)
    requirement = plan.requirement("annual_debt_service")
    assert isinstance(requirement, DatasetRequirement)
    key = requirement_revision(requirement)

    results = [
        await discover_source(requirement_id="annual_debt_service", state=context.state)
        for _ in range(DISCOVERY_CALL_BUDGET_PER_REQUIREMENT + 2)
    ]

    codes = [r.get("code") for r in results]
    budget = DISCOVERY_CALL_BUDGET_PER_REQUIREMENT
    assert codes[:budget] == ["surface_unavailable"] * budget
    assert codes[budget:] == ["budget_exhausted"] * 2

    log = load_log(context.state)
    assert log.calls(revision) == DISCOVERY_CALL_BUDGET_PER_REQUIREMENT
    assert (
        log.requirement_calls(revision, "annual_debt_service")
        == DISCOVERY_CALL_BUDGET_PER_REQUIREMENT
    )
    assert log.selectable(requirement_keys={"annual_debt_service": key}, pinned={}) == {}
    assert log.sources == {}


async def test_a_sibling_check_between_release_and_commit_cannot_overspend_the_budget(
    context_holding: ContextHolding, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The patched `_record_search` runs an extra `discover_source` call in any gap between the two."""
    import harness.pipeline.translation.discovery.discover_source as discovery_module  # noqa: PLC0415

    calls: list[dict[str, Any]] = []
    concurrency: list[int] = []
    surface = ParentSurface(
        servers=(_slow_server(calls=calls, concurrency=concurrency),), executor=child_executor
    )
    discover_source = _discover_source(surface)
    context = context_holding(_plan(_FOUR_REQUIREMENTS))

    original = discovery_module._record_search
    fired = {"done": False}

    async def _record_search_with_sibling_first(
        state: Any, record: Any, sources: Any = (), **kwargs: Any
    ) -> Any:
        if not fired["done"]:
            fired["done"] = True
            await discover_source(requirement_id=_FOUR_REQUIREMENTS[0], state=state)
        return await original(state, record, sources, **kwargs)

    monkeypatch.setattr(discovery_module, "_record_search", _record_search_with_sibling_first)

    await asyncio.gather(
        *[
            discover_source(
                requirement_id=_FOUR_REQUIREMENTS[i % len(_FOUR_REQUIREMENTS)], state=context.state
            )
            for i in range(DISCOVERY_CALL_BUDGET)
        ]
    )

    assert len(calls) == DISCOVERY_CALL_BUDGET
