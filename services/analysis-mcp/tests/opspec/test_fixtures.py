"""The worked fixtures: a fully expanded op-spec and the trace it produces,
cross-checked against the identity functions rather than trusted verbatim, and
the recorded runner replies, held to the dfo-apis and spec-kit commits the
package pins.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from analysis_mcp.frames.trace import Trace
from analysis_mcp.opspec.identity import (
    canonicalize_op_spec,
    mint_toolkit_content_version,
    op_spec_hash_for,
    recompute_op_spec_hash,
)

from ..support.op_spec_adapter import OpSpecAdapter
from ..support.runner_replay import engine_pin, recorded_with, spec_kit_pins

_FIXTURES = Path(__file__).parent.parent / "fixtures"
_SERVICES = Path(__file__).resolve().parents[3]


def _load(name: str) -> dict[str, object]:
    return json.loads((_FIXTURES / name).read_text())


def test_op_spec_fixture_parses() -> None:
    op_spec = OpSpecAdapter.validate_python(_load("op_spec.json"))
    assert op_spec.verb == "aggregate"


def test_trace_fixture_parses() -> None:
    trace = Trace.model_validate(_load("trace.json"))
    assert trace.execution_record.kind == "op_spec_canonical"


def test_trace_fixture_op_spec_hash_matches_the_op_spec_fixture() -> None:
    op_spec = OpSpecAdapter.validate_python(_load("op_spec.json"))
    trace = Trace.model_validate(_load("trace.json"))
    assert trace.op_spec_hash == op_spec_hash_for(op_spec)


def test_trace_fixture_execution_record_content_matches_the_canonical_op_spec_bytes() -> None:
    op_spec = OpSpecAdapter.validate_python(_load("op_spec.json"))
    trace = Trace.model_validate(_load("trace.json"))
    assert trace.execution_record.content.encode() == canonicalize_op_spec(op_spec)


def test_trace_fixture_execution_record_recomputes_the_op_spec_hash() -> None:
    trace = Trace.model_validate(_load("trace.json"))
    canonical_bytes = trace.execution_record.content.encode()
    assert recompute_op_spec_hash(canonical_bytes) == trace.op_spec_hash


def test_trace_fixture_recomputes_the_content_version() -> None:
    """The other identity half this module's own docstring promises: not
    just `op_spec_hash` (above), `content_version` too, from the trace's own
    stored `op_spec_hash`, `execution_identity`, and the op-spec fixture's
    own `frame_ref.content_version` as the sole input content_version --
    this is a single-input `aggregate` call, so there is exactly one."""
    op_spec = OpSpecAdapter.validate_python(_load("op_spec.json"))
    trace = Trace.model_validate(_load("trace.json"))
    recomputed = mint_toolkit_content_version(
        op_spec_hash=trace.op_spec_hash,
        input_content_versions=[op_spec.frame_ref.content_version],
        execution_identity=trace.execution_identity,
    )
    assert recomputed == trace.content_version


_HARNESS_RECORD = (
    " --package harness --fixture services/harness/tests/fixtures/runner_replies.json"
    " services/harness/tests"
)


@pytest.mark.parametrize(
    ("package", "suite", "suite_args"),
    [("analysis_mcp", "analysis-mcp", ""), ("harness", "harness", _HARNESS_RECORD)],
)
def test_runner_replies_are_recorded_at_the_engine_pin(
    package: str, suite: str, suite_args: str
) -> None:
    replies = _SERVICES / suite / "tests" / "fixtures" / "runner_replies.json"
    pyproject = _SERVICES / suite / "pyproject.toml"
    engine, spec_kit = engine_pin(pyproject), spec_kit_pins(pyproject)
    recorded = recorded_with(replies)
    # Every spec-kit source in the pyproject names one commit, the one the replies name.
    assert (recorded.get("dfo_apis"), {recorded.get("dfo_spec_kit")}) == (engine, spec_kit), (
        f"services/{suite}/tests/fixtures/runner_replies.json holds replies from {recorded}, "
        f"and services/{suite}/pyproject.toml pins dfo-analysis-engine at {engine} and "
        f"spec-kit at {sorted(spec_kit)}. Pin spec-kit at the commit that dfo-apis commit "
        f"locks, and re-record the replies from a clean dfo-apis checkout at {engine}, "
        "synced as services/analysis-mcp/tests/runner_record/record.py "
        f"says: uv run --package {package} python "
        "services/analysis-mcp/tests/runner_record/record.py "
        f"<dfo-apis checkout> <scratch dir>{suite_args}"
    )
