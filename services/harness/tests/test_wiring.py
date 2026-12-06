"""Tests for `harness.wiring`: which implementation stands behind the planner.

`build_planner` is a thin assembly function; its own behaviour worth pinning
is what it does with `surface` -- pass it straight to `PlannerAdapter` so the
planner's translator compiles against the one set of schemas
`harness.server.create_app` already built for the `execute` node, rather
than fetching its own copy through a surface of its own.
"""

from __future__ import annotations

from typing import Any

import pytest
from harness.pipeline.stated_scope import ApisStatedScopeReader, apis_stated_scope_reader
from harness.pipeline.surface.tool_surface import FixtureSurface
from harness.settings import Settings
from harness.wiring import build_planner, build_stated_scope_reader


def test_threads_the_given_surface_into_the_planner_adapter(monkeypatch: Any) -> None:
    """The stub stands in for `PlannerAdapter`, so no planner is built."""
    captured: dict[str, Any] = {}

    class _RecordingAdapter:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)

    monkeypatch.setattr("harness.wiring.PlannerAdapter", _RecordingAdapter)
    surface = FixtureSurface(schemas=[])

    build_planner(settings=Settings(), surface=surface)

    assert captured["surface"] is surface


async def test_the_stated_scope_reader_is_built_only_while_the_setting_is_on() -> None:
    assert build_stated_scope_reader(Settings(planner_stated_scope=False)) is None
    reader = build_stated_scope_reader(Settings(planner_stated_scope=True))
    assert reader is not None
    await reader.aclose()


async def test_the_stated_scope_reader_needs_no_presentation_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`PRESENTATION_PUBLIC_URL` is presentation-mcp's, and a process that builds only
    the planner (the planner eval) does not set it."""
    monkeypatch.delenv("PRESENTATION_PUBLIC_URL", raising=False)
    monkeypatch.setenv("DFO_APIS_URL", "http://apis.example.test:9123")
    built: list[str] = []

    def _record(*, base_url: str) -> ApisStatedScopeReader:
        built.append(base_url)
        return apis_stated_scope_reader(base_url=base_url)

    monkeypatch.setattr("harness.wiring.apis_stated_scope_reader", _record)

    reader = build_stated_scope_reader(Settings(planner_stated_scope=True))

    assert reader is not None
    await reader.aclose()
    assert built == ["http://apis.example.test:9123"]


async def test_closing_the_stated_scope_reader_closes_its_client() -> None:
    """The reader holds the connection pool the app closes at shutdown."""
    closed: list[bool] = []

    class _Client:
        async def aclose(self) -> None:
            closed.append(True)

    await ApisStatedScopeReader(_Client()).aclose()  # ty: ignore[invalid-argument-type] -- a stub client

    assert closed == [True]
