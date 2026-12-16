"""The worked fixtures: a fully expanded op-spec and the trace it produces,
cross-checked against the identity functions rather than trusted verbatim, and
the recorded runner replies, held to the single dfo-apis commit the
package pins.
"""

from __future__ import annotations

import json
import os
from importlib.metadata import distribution
from pathlib import Path

import pytest
from analysis_mcp.frames.trace import Trace
from analysis_mcp.opspec.identity import (
    canonicalize_op_spec,
    mint_toolkit_content_version,
    op_spec_hash_for,
    recompute_op_spec_hash,
)

from ..runner_record.pins import API_PACKAGES, API_REPO, apis_pins, check_lock, engine_pin
from ..support.op_spec_adapter import OpSpecAdapter
from ..support.runner_replay import recorded_replies, recorded_with

_FIXTURES = Path(__file__).parent.parent / "fixtures"
_SERVICES = Path(__file__).resolve().parents[3]


def _load(name: str) -> dict[str, object]:
    return json.loads((_FIXTURES / name).read_text())


def test_trace_fixture_op_spec_hash_matches_the_op_spec_fixture() -> None:
    op_spec = OpSpecAdapter.validate_python(_load("op_spec.json"))
    trace = Trace.model_validate(_load("trace.json"))
    assert op_spec.verb == "aggregate"
    assert trace.execution_record.kind == "op_spec_canonical"
    assert trace.op_spec_hash == op_spec_hash_for(op_spec)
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
    recording = os.getenv("RUNNER_RECORD_PACKAGE")
    if recording == package:
        replies = Path(os.environ["RUNNER_STAGED_REPLIES"])
    elif recording is not None:
        # A recording round writes one package's replies; the other's are
        # recorded by their own run, in either order.
        pytest.skip(f"recording {recording}'s replies")
    engine = engine_pin()
    recorded = recorded_with(replies)
    assert recorded_replies(replies)
    assert recorded == {"dfo_apis": engine, "sum_selected_codes": False}, (
        f"{suite} recorded {recorded}, expected {engine} and selected-code sums off. "
        "Sync as services/analysis-mcp/tests/runner_record/record.py "
        f"says: uv run --package {package} python "
        "services/analysis-mcp/tests/runner_record/record.py "
        f"<dfo-apis checkout> <scratch dir>{suite_args}"
    )


@pytest.mark.parametrize("repository", ["DevelopmentFinanceObservatory/spec-kit", "fork/apis"])
def test_runner_pin_rejects_another_repository(tmp_path: Path, repository: str) -> None:
    project = tmp_path / "pyproject.toml"
    src = (_SERVICES / "analysis-mcp/pyproject.toml").read_text()
    project.write_text(src.replace("DevelopmentFinanceObservatory/apis", repository))
    with pytest.raises(ValueError, match="must come from"):
        apis_pins(project)


@pytest.mark.parametrize("filename", ["digest_engine_facts.json", "bounded_summaries.json"])
def test_summary_fixture_revision(filename: str) -> None:
    assert recorded_with(_FIXTURES / filename) == {"dfo_apis": engine_pin()}


def test_package_aliases_and_extras_do_not_bypass_the_source_check(tmp_path: Path) -> None:
    project = tmp_path / "pyproject.toml"
    src = (_SERVICES / "analysis-mcp/pyproject.toml").read_text()
    src = src.replace("dfo-spec-kit-frame-grammar", "dfo_spec_kit_frame_grammar")
    src = src.replace('"dfo_spec_kit_frame_grammar"', '"dfo_spec_kit_frame_grammar[arrow]"')
    project.write_text(src)
    assert apis_pins(project) == {engine_pin()}
    project.write_text(src.replace("packages/frame-grammar", "packages/spec-kit"))
    with pytest.raises(ValueError, match="dfo-spec-kit-frame-grammar"):
        apis_pins(project)


@pytest.mark.parametrize("part", ["origin", "subdirectory", "rev", "commit"])
def test_frozen_install_matches_the_manifest(tmp_path: Path, part: str) -> None:
    revision = engine_pin()
    before = {
        "origin": "DevelopmentFinanceObservatory/apis.git",
        "subdirectory": "packages%2Fframe-grammar",
        "rev": f"rev={revision}",
        "commit": f"#{revision}",
    }[part]
    lock = tmp_path / "uv.lock"
    lock.write_text((_SERVICES.parent / "uv.lock").read_text().replace(before, "other"))
    with pytest.raises(ValueError, match="expected dfo-"):
        check_lock(lock, revision)


def test_installed_api_packages_match_the_workspace_lock() -> None:
    revision = engine_pin()
    for package, subdirectory in API_PACKAGES.items():
        metadata = distribution(package).read_text("direct_url.json")
        assert metadata, package
        source = json.loads(metadata)
        assert source["url"] == API_REPO, package
        assert source["subdirectory"] == subdirectory, package
        assert source["vcs_info"]["commit_id"] == revision, package
