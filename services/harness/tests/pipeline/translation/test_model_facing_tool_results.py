"""The boundary where an upstream envelope stops and a typed tool result starts.

The planner and the translator do not expose data-mcp or analysis-mcp to a
model. Their tools call `harness.pipeline.surface.tool_surface.ToolSurface` from Python and answer
the model with one of `harness.pipeline.results`' shapes (`ok`, `problem`,
`referred`): a flat `outcome` plus named fields.

`harness.pipeline.translation.discovery.discover_source` is where an upstream envelope actually
arrives and is read by code: `outcome_from_answer` over the route 4 answer in
`answer.meta` turns a `search` answer into a `DiscoveryOutcome`, and the tool
answers the model with `compact_source`'s own field set, one entry per source,
and with a typed `problem` on a refusal.

What holds the boundary is that the models' tools are declared from
Python functions. A tool built from an MCP tool, whose dumped `CallToolResult` would carry
`structuredContent` into a prompt, is built nowhere in this repo.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from harness.pipeline.results import Outcome, ProblemCode, ToolProblem, ok, problem, referred
from harness.pipeline.surface.parent import ParentSurface
from harness.pipeline.surface.tool_surface import FixtureSurface, ToolSurface
from harness.pipeline.translation.discovery.discover_source import build_discover_source
from harness.plan.model.plan import Plan
from harness.plan.model.requirements import DatasetRequirement

from ...support.pipeline.tool_result_keys import ENVELOPE_KEYS, flat_keys

ContextHolding = Callable[[Plan], Any]
DraftFactory = Callable[..., Plan]
RequirementFactory = Callable[..., DatasetRequirement]

REQUIREMENT_ID = "annual_debt_service"
SPEC_KENYA = "spec_" + "a" * 32

# `compact_source`'s fields: what a model may see of a source.
_SOURCE_FIELDS = frozenset(
    {
        "spec_id",
        "sentence",
        "searched_as",
        "confidence",
        "has_data",
        "measure",
        "measure_count",
        "entities",
        "open_entity_axes",
        "unit",
        "coverage_window",
        "definition",
    }
)


async def _discover(
    surface: ToolSurface, context: Any, requirement_id: str = REQUIREMENT_ID
) -> dict[str, Any]:
    return await build_discover_source(surface=surface)(
        requirement_id=requirement_id, state=context.state
    )


async def test_a_search_envelope_reaches_the_model_only_as_the_typed_shape(
    surface: ParentSurface,
    draft: DraftFactory,
    context_holding: ContextHolding,
) -> None:
    context = context_holding(draft())
    result = await _discover(surface, context)

    assert result["outcome"] == Outcome.OK.value
    leaked = flat_keys(result) & ENVELOPE_KEYS
    assert leaked == set(), f"an upstream key reached the model-facing result: {sorted(leaked)}"
    assert isinstance(result["sources"], list) and result["sources"]
    for source in result["sources"]:
        assert set(source) <= _SOURCE_FIELDS, (
            f"a source reached the model with fields `compact_source` never names: "
            f"{sorted(set(source) - _SOURCE_FIELDS)}"
        )


async def test_a_refused_search_reaches_the_model_as_a_typed_problem(
    surface: ParentSurface,
    draft: DraftFactory,
    context_holding: ContextHolding,
    requirement: RequirementFactory,
    derived_requirement: Callable[..., Any],
) -> None:
    # The canned `search` refuses whenever the requirement's own measure is
    # the literal "refuse" (`services/harness/tests/pipeline/translation/conftest.py`). The derived
    # requirement keeps the plan valid, since it reads the dataset one.
    plan = draft(evidence_requirements=[requirement(measure="refuse"), derived_requirement()])
    context = context_holding(plan)

    result = await _discover(surface, context)

    assert result["outcome"] == Outcome.REFUSED.value
    assert set(result) <= set(ToolProblem.model_fields) | {"outcome"}
    # The refusal body is nested in `detail` as data, not merged into the
    # top-level shape, so the model still reads one typed problem.
    assert "structured_content" not in flat_keys(result)


async def test_a_unavailable_surface_reaches_the_model_as_a_typed_problem(
    draft: DraftFactory,
    context_holding: ContextHolding,
) -> None:
    # A `FixtureSurface` with no canned answers treats every tool as a server
    # that cannot be reached.
    context = context_holding(draft())

    result = await _discover(FixtureSurface(schemas=[]), context)

    assert result["outcome"] == Outcome.REFUSED.value
    assert result["code"] == ProblemCode.SURFACE_UNAVAILABLE.value
    assert flat_keys(result) & ENVELOPE_KEYS == set()


def test_the_three_typed_shapes_carry_only_named_fields() -> None:
    """`ok`, `problem` and `referred` set `outcome` themselves and pass nothing through."""
    assert set(ok(a=1, b=2)) == {"outcome", "a", "b"}
    assert set(problem(ProblemCode.SURFACE_UNAVAILABLE, "x", outcome=Outcome.REFUSED)) == {
        "outcome",
        "code",
        "message",
    }
    assert set(referred({"kind": "no_data"})) == {"outcome", "referral"}
