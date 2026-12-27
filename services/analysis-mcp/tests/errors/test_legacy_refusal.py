"""Refusals specific to the rollback runner and anchor tool."""

from analysis_mcp.errors.codes import ToolErrorCode
from analysis_mcp.errors.refusal import ToolRefusal
from analysis_mcp.runner.legacy.client import RUNNER_CODES
from testkit.v2_contract import contract, problem_codes

from .test_refusal import _FIX_SAMPLES, _assert_fix_matches_tool


def test_every_factory_has_a_fix_sample_and_every_code_a_source() -> None:
    """Every code is built by a factory, or arrives from the analysis runner or from `/v2`, as
    a problem's code or as the cause of a step it refuses."""
    factories = {
        name for name, member in vars(ToolRefusal).items() if isinstance(member, classmethod)
    }
    assert set(_FIX_SAMPLES) == factories
    built = {
        getattr(ToolRefusal, name)(**kwargs).code for name, (_, kwargs) in _FIX_SAMPLES.items()
    }
    causes = contract()["x-problem-registry"]["derive_step_invalid"]["causes"]
    arriving = RUNNER_CODES | set(problem_codes()) | set(causes)
    assert {code for code in ToolErrorCode if code not in built} <= arriving


async def test_the_anchor_refusals_fix_matches_the_tool() -> None:
    await _assert_fix_matches_tool("derived_dataset_unavailable")
