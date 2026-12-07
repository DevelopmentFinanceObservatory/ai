"""`harness.pipeline.surface.context.shared_work_context`: work several requests join
holds nothing of the request that started it."""

from __future__ import annotations

import contextvars
import importlib
import pkgutil
from typing import Any

from common.service.caller import STUDIO_SURFACE, current_shared_surface, in_shared_work
from fastmcp.server.dependencies import fastmcp_request_ctx
from harness.pipeline.surface.context import shared_work_context
from opentelemetry import trace

_SENTINEL = object()
_ABSENT = object()


def _module_context_vars() -> dict[str, contextvars.ContextVar[Any]]:
    """Every module-level ContextVar of the workspace's source packages, by its
    defining module and name, with fastmcp's request context beside them."""
    found: dict[int, tuple[str, contextvars.ContextVar[Any]]] = {}
    for root in ("common", "harness", "data_mcp", "analysis_mcp"):
        package = importlib.import_module(root)
        for info in pkgutil.walk_packages(package.__path__, prefix=f"{root}."):
            module = importlib.import_module(info.name)
            for name, value in vars(module).items():
                if isinstance(value, contextvars.ContextVar):
                    found.setdefault(id(value), (f"{info.name}.{name}", value))
    found.setdefault(id(fastmcp_request_ctx), ("fastmcp_request_ctx", fastmcp_request_ctx))
    return dict(found.values())


def _read(context: contextvars.Context, variable: contextvars.ContextVar[Any]) -> Any:
    """What `variable` reads in `context`: its value, else its own default, else `_ABSENT`."""
    try:
        return context.run(variable.get)
    except LookupError:
        return _ABSENT


def test_shared_work_holds_nothing_of_its_starter() -> None:
    """With every ContextVar set by the starter, each one reads inside shared work what
    it reads in a fresh context, except the shared-work mark and the surface, which
    the context sets itself. No span of the starter is current there."""
    variables = _module_context_vars()
    # A floor, so a walk that found nothing cannot pass.
    assert len(variables) >= 40, len(variables)

    def start() -> tuple[contextvars.Context, Any]:
        for variable in variables.values():
            variable.set(_SENTINEL)
        with trace.get_tracer(__name__).start_as_current_span("starter") as span:
            return shared_work_context(surface=STUDIO_SURFACE), span.get_span_context()

    shared, starter = contextvars.copy_context().run(start)
    fresh = contextvars.Context()
    owned = {"common.service.caller._shared_work", "common.service.caller._shared_surface"}

    carried = sorted(
        name
        for name, variable in variables.items()
        if name not in owned and _read(shared, variable) is not _read(fresh, variable)
    )
    assert carried == [], f"{len(carried)} of {len(variables)} carried: {carried}"
    assert shared.run(lambda: (in_shared_work(), current_shared_surface())) == (
        True,
        STUDIO_SURFACE,
    )
    current = shared.run(trace.get_current_span).get_span_context()
    assert starter.is_valid
    assert not current.is_valid
