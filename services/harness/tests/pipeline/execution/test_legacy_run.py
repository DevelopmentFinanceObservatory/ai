"""Coverage that exercises the rollback readers."""

from __future__ import annotations

from harness.cards.plan_card.sentences import failure_sentence
from harness.graph.nodes.plan_done import (
    _user_sentence,
)
from harness.pipeline.execution.outcomes import (
    Accepted,
    Refused,
    failed_step,
)
from harness.pipeline.surface.tool_surface import (
    ToolSchema,
)

from .conftest import (
    RESULT_FRAME,
    ok,
)
from .test_legacy_classify import runner_refused
from .test_run import (
    ManifestFactory,
    PlanFactory,
    _assert_rediscovery_stops,
    _run,
    _Sleeps,
    _surface,
)


async def test_a_runner_upstream_version_change_on_an_analysis_step_is_posted_once_more(
    approved_plan: PlanFactory, manifest: ManifestFactory, real_schemas: list[ToolSchema]
) -> None:
    """The runner answers `upstream_version_changed` when a root read at its newest
    version met an upstream refresh mid-load. No `EvidenceBinding` names the aggregate
    step, so there is nothing to rediscover; the same tree posted again reads the
    refreshed version, so the step is called once more, at once."""
    refused = await runner_refused(
        status=503, code="upstream_version_changed", title="Upstream Version Changed"
    )
    surface = _surface(real_schemas, manifest(), aggregate=[refused, ok(RESULT_FRAME)])
    sleeps = _Sleeps()

    outcome = await _run(approved_plan(), surface=surface, sleep=sleeps)

    assert isinstance(outcome, Accepted), outcome
    first, second = [arguments for tool, arguments in surface.calls if tool == "aggregate"]
    assert first == second
    assert sleeps.delays == [0.0]


async def test_an_unmigrated_recipe_stops_at_its_first_refusal_and_says_why(
    approved_plan: PlanFactory, manifest: ManifestFactory, real_schemas: list[ToolSchema]
) -> None:
    """dfo-apis answers `recipe_not_migrated` as `retry_after_delay` with an hour's
    Retry-After, which only an operator's step outlasts, so no wait comes first."""
    refused = await runner_refused(
        status=503, code="recipe_not_migrated", title="Recipe Not Migrated", retry_after=3600
    )
    assert (refused.structured_content or {})["retry_after_s"] == 3600
    surface = _surface(real_schemas, manifest(), aggregate=[refused])
    sleeps = _Sleeps()

    outcome = await _run(approved_plan(), surface=surface, sleep=sleeps)

    assert isinstance(outcome, Refused), outcome
    assert [tool for tool, _ in surface.calls] == ["get_data", "aggregate"]
    assert sleeps.delays == []
    assert _user_sentence(failed_step(outcome)) == failure_sentence(
        "recipe_not_migrated", "retry_after_delay"
    )


async def test_a_repeated_runner_version_change_stops_with_the_refusals_message(
    approved_plan: PlanFactory, manifest: ManifestFactory, real_schemas: list[ToolSchema]
) -> None:
    refused = await runner_refused(
        status=503, code="upstream_version_changed", title="Upstream Version Changed"
    )
    await _assert_rediscovery_stops(approved_plan, manifest, real_schemas, refused, 2)
