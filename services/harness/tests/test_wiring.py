"""Tests for `harness.wiring`: which implementation stands behind the planner.

`build_planner` is a thin assembly function; its own behaviour worth pinning
is what it does with `surface` -- pass it straight to `MinimalPlannerAdapter` so the
planner's translator compiles against the one set of schemas
`harness.server.create_app` already built for the `execute` node, rather
than fetching its own copy through a separate `McpSurface`.
"""

from __future__ import annotations

from typing import Any, override

import pytest
from compiler.surface import FixtureSurface
from google.genai import Client, types
from harness import planner_adapter
from harness.prefix_cache import PrefixCache
from harness.settings import Settings
from harness.wiring import build_planner, build_stated_scope_reader
from planner.stated_scope import ApisStatedScopeReader, apis_stated_scope_reader

from .planner_host import PlannerHarness
from .scripted_genai import ScriptedGenai, reply, text_part


def test_threads_the_given_surface_into_the_planner_adapter(monkeypatch: Any) -> None:
    """The stub stands in for `PlannerAdapter`, so no planner is built."""
    captured: dict[str, Any] = {}

    class _RecordingAdapter:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)

    monkeypatch.setattr("harness.wiring.MinimalPlannerAdapter", _RecordingAdapter)
    surface = FixtureSurface(schemas=[])

    build_planner(settings=Settings(), surface=surface)

    assert captured["surface"] is surface


class _LookupSpy(PrefixCache):
    """A prefix cache that records each lookup and finds no cache, so the call
    goes out uncached."""

    def __init__(self) -> None:
        super().__init__()
        self.lookups: list[tuple[Client, str, types.GenerateContentConfig]] = []

    @override
    async def lookup(
        self, *, client: Client, model: str, config: types.GenerateContentConfig
    ) -> tuple[str, str] | None:
        self.lookups.append((client, model, config))
        return None


async def test_the_planner_looks_up_each_request_in_the_prefix_cache_it_is_given(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The served planner sends each model call through the process's one prefix
    cache."""
    # The planner is told once to call a tool, so it calls the model twice.
    scripted = ScriptedGenai([reply(text_part("No plan.")), reply(text_part("No plan."))])
    # The adapter builds its google-genai client from the environment.
    monkeypatch.setattr(planner_adapter, "Client", lambda: scripted.client)
    prefix_cache = _LookupSpy()

    planner = build_planner(
        settings=Settings(), surface=FixtureSurface(schemas=[]), prefix_cache=prefix_cache
    )
    await PlannerHarness().run(planner, question="kenya debt", readings=[])

    assert len(scripted.requests) == 2
    assert prefix_cache.lookups == [
        (scripted.client, request.model, request.config) for request in scripted.requests
    ]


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
