"""The refusal grammar: every code has exactly one retry mode, every factory
builds a well-shaped `ToolRefusal`, and `to_tool_result` renders it correctly.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any

import jsonschema
import pytest
from analysis_mcp import server
from analysis_mcp.errors.codes import ToolErrorCode
from analysis_mcp.errors.refusal import ToolRefusal, to_tool_result
from common.mcp.meta_keys import REFUSAL_META_KEY
from common.mcp.refusal import RetryMode, internal_error_message
from testkit.stored_runner import STORED_RUNNER_CODES
from testkit.v2_contract import contract, problem_codes


def test_every_code_has_exactly_one_retry_mode() -> None:
    for code in ToolErrorCode:
        refusal = ToolRefusal(code=code, message="x", fix={})
        assert isinstance(refusal.retry_mode, RetryMode)


def test_internal_error_is_do_not_retry() -> None:
    refusal = ToolRefusal.internal_error(tool="aggregate")
    assert refusal.retry_mode == RetryMode.DO_NOT_RETRY


def test_frame_integrity_failed_is_do_not_retry() -> None:
    """Names a corrupted or tampered stored object, not a bad argument --
    retrying the identical frame_ref reaches the identical corrupted bytes."""
    refusal = ToolRefusal.frame_integrity_failed(
        spec_id="spec_" + "a" * 32, content_version="cv_" + "b" * 32, reason="sha256 mismatch"
    )
    assert refusal.retry_mode == RetryMode.DO_NOT_RETRY


def test_a_refusal_without_a_wait_carries_no_retry_after_s() -> None:
    result = to_tool_result(ToolRefusal.op_spec_invalid(detail="bad"))

    assert result.structured_content is not None
    assert "retry_after_s" not in result.structured_content
    assert "retry_after_s" not in result.content[0].text


def test_every_other_code_is_correct_and_retry() -> None:
    _not_correct_and_retry = {
        ToolErrorCode.NON_FINITE_RESULT,
        ToolErrorCode.INTERNAL_ERROR,
        ToolErrorCode.DERIVED_INPUT_UNRECOVERABLE,
        ToolErrorCode.MIXED_TIME_GRAIN,
        ToolErrorCode.FRAME_INTEGRITY_FAILED,
        ToolErrorCode.ROLLING_GRAIN_UNSUPPORTED,
        ToolErrorCode.SERVICE_UNAVAILABLE,
        ToolErrorCode.ALLOWANCE_EXHAUSTED,
        ToolErrorCode.UPSTREAM_ERROR,
    }
    for code in ToolErrorCode:
        if code in _not_correct_and_retry:
            continue
        refusal = ToolRefusal(code=code, message="x", fix={})
        assert refusal.retry_mode == RetryMode.CORRECT_AND_RETRY


def test_a_frame_read_from_a_revoked_version_is_fetched_again_and_never_rebuilt() -> None:
    """The fix names get_data, so the mode says to correct the call; the code is no
    lost-frame code, so a public call does not rebuild the frame by asking again."""
    refusal = ToolRefusal.frame_revoked(spec_id=_SPEC, content_version=_CV)

    assert refusal.retry_mode == RetryMode.CORRECT_AND_RETRY
    assert refusal.fix["tool"] == "get_data"
    assert refusal.lost_frames == ()


def test_op_spec_invalid_carries_the_detail_in_fix() -> None:
    refusal = ToolRefusal.op_spec_invalid(detail="missing field 'aggregation'")
    assert refusal.code == ToolErrorCode.OP_SPEC_INVALID
    assert refusal.fix["detail"] == "missing field 'aggregation'"


@pytest.mark.parametrize("whole_class", ["official", None], ids=["class", "no-class"])
def test_place_levels_mixed_beside_a_whole_total_counts_the_members_and_names_examples(
    whole_class: str | None,
) -> None:
    refusal = ToolRefusal.place_levels_mixed(
        column="financingProvider_party_kind",
        types=["party", "total"],
        whole_total="DACOfficialDonors",
        whole_class=whole_class,
        member_count=30,
        members=["country/AUT", "country/BEL", "country/DEU"],
    )

    assert refusal.fix == {
        "column": "financingProvider_party_kind",
        "types": ["party", "total"],
        "whole_total": "DACOfficialDonors",
        "whole_class": whole_class,
        "member_count": 30,
        "example_members": ["country/AUT", "country/BEL", "country/DEU"],
        "filters": [
            {"column": "financingProvider_party_whole", "values": ["true"]},
            {"column": "financingProvider_party_kind", "values": ["party", "residual"]},
        ],
    }
    # The count, not the three examples, is how many members the model is told of.
    assert "30 members" in refusal.message


def test_internal_error_names_the_tool_alone() -> None:
    refusal = ToolRefusal.internal_error(tool="aggregate")
    assert refusal.code == ToolErrorCode.INTERNAL_ERROR
    assert refusal.fix == {"tool": "aggregate"}
    assert refusal.message == internal_error_message(subject="aggregate")


def test_to_tool_result_is_an_error_result_with_the_code_and_retry_mode() -> None:
    refusal = ToolRefusal.frame_not_held(
        spec_id="spec_" + "a" * 32, content_version="cv_" + "b" * 32
    )
    result = to_tool_result(refusal)
    assert result.is_error is True
    assert result.structured_content["code"] == "frame_not_held"
    assert result.structured_content["retry_mode"] == "correct_and_retry"
    assert result.structured_content["fix"] == {
        "spec_id": "spec_" + "a" * 32,
        "content_version": "cv_" + "b" * 32,
    }


def test_to_tool_result_preamble_prefixes_content_but_not_structured_content() -> None:
    refusal = ToolRefusal.frame_not_held(
        spec_id="spec_" + "a" * 32, content_version="cv_" + "b" * 32
    )
    result = to_tool_result(refusal, preamble="Partial success: 2 of 3 resolved.")
    assert result.content[0].text.startswith("Partial success: 2 of 3 resolved.\n\n")
    assert result.structured_content["fix"] == {
        "spec_id": "spec_" + "a" * 32,
        "content_version": "cv_" + "b" * 32,
    }


# A refusal's text is its message in prose; the envelope rides in `_meta`. -------------


def test_to_tool_result_text_is_the_message_and_the_envelope_rides_in_meta() -> None:
    """This module carries no `retry_after_s` at all (see the module docstring), so the
    envelope never includes one. data-mcp's equivalent does."""
    refusal = ToolRefusal.frame_not_held(
        spec_id="spec_" + "a" * 32, content_version="cv_" + "b" * 32
    )

    result = to_tool_result(refusal, preamble="Partial success: 2 of 3 resolved.")

    assert [block.text for block in result.content] == [  # type: ignore[union-attr]
        f"Partial success: 2 of 3 resolved.\n\n{refusal.message}"
    ]
    assert result.meta is not None
    assert result.meta[REFUSAL_META_KEY] == {
        "code": "frame_not_held",
        "retry_mode": "correct_and_retry",
        "fix": refusal.fix,
    }


@pytest.mark.parametrize(
    "refusal",
    [
        ToolRefusal.internal_error(tool="aggregate"),
        ToolRefusal.frame_not_held(spec_id="spec_" + "a" * 32, content_version="cv_" + "b" * 32),
    ],
    ids=["internal_error", "frame_not_held"],
)
def test_the_envelope_never_carries_a_retry_after_s_key(refusal: ToolRefusal) -> None:
    """This module carries no `retry_after_s` at all (see the module docstring), so the
    envelope never includes one, whatever the code. data-mcp's equivalent does."""
    result = to_tool_result(refusal)

    assert result.meta is not None
    assert "retry_after_s" not in result.meta[REFUSAL_META_KEY]


# The fix contract: a fix names only arguments, and values, its tool accepts -------

_SPEC = "spec_" + "1" * 32
_CV = "cv_" + "2" * 32
_PAIR = {"spec_id": _SPEC, "content_version": _CV}

# One refusal of each factory, and a registered tool that refuses with it.
_FIX_SAMPLES: dict[str, tuple[str, dict[str, Any]]] = {
    "op_spec_invalid": ("rank", {"detail": "the op spec is malformed"}),
    "place_level_side_unnamed": (
        "aggregate",
        {"columns": ["observationAbout_type"], "available": ["financingRecipient_type"]},
    ),
    "frame_not_held": ("aggregate", {"spec_id": _SPEC, "content_version": _CV}),
    "frame_expired": ("aggregate", {"spec_id": _SPEC, "content_version": _CV}),
    "frame_file_gone": ("aggregate", {"spec_id": _SPEC, "content_version": _CV}),
    "frame_revoked": ("aggregate", {"spec_id": _SPEC, "content_version": _CV}),
    "frames_lost": ("compare", {"frame_refs": [_PAIR, _PAIR], "expired": False}),
    "frames_revoked": ("compare", {"frame_refs": [_PAIR, _PAIR]}),
    "bare_frames_lost": ("compare", {"spec_ids": ["spec_" + "1" * 32], "expired": False}),
    "frame_ref_incomplete": (
        "compare",
        {"argument": "right_frame_ref", "spec_id": "ops_" + "1" * 32},
    ),
    "frame_integrity_failed": (
        "aggregate",
        {"spec_id": _SPEC, "content_version": _CV, "reason": "digest mismatch"},
    ),
    "share_units_differ": (
        "share_of",
        {"numerator_unit": "dcid:USDollar", "denominator_unit": "dcid:Person"},
    ),
    "paired_no_key_matched": (
        "sum_of",
        {
            "code": ToolErrorCode.SUM_OF_NO_KEY_MATCHED,
            "fix": {
                "left_keys": [{"donor": "France"}],
                "right_keys": [{"provider": "Japan"}],
                "left_key_count": 1,
                "right_key_count": 1,
            },
        },
    ),
    "derived_input_root_lost": (
        "growth",
        {"frame_refs": [_PAIR], "root": _PAIR, "upstream_code": "snapshot_not_found"},
    ),
    "place_levels_mixed": (
        "rank",
        {"column": "observationAbout_type", "types": ["Country", "Place"]},
    ),
    "rolling_anchor_unresolved": (
        "growth",
        {
            "detail": "anchor_record_missing",
            "reason": "digest mismatch",
            "context": {"anchor_key": "rak_" + "1" * 32},
        },
    ),
    "latest_year_unresolved": ("growth", {"fix": {"detail": "no_qualifying_period"}}),
    "rolling_reanchor_unavailable": ("compare", {"frame_refs": [_PAIR]}),
    "frame_store_unavailable": (
        "aggregate",
        {"spec_id": _SPEC, "content_version": _CV, "retry_after_s": 5.0},
    ),
    "calculation_too_long": ("filter", {"detail": "too long", "reason": "too_many_steps"}),
    "allowance_exhausted": ("aggregate", {"allowance": "build", "wait_s": 76_523.0}),
    "analysis_pending": ("aggregate", {"retry_after_s": 2.0, "operations": ["op_1"]}),
    "rendering_not_recorded": (
        "aggregate",
        {"spec_id": _SPEC, "content_version": _CV, "options": ["currency"]},
    ),
    "derived_dataset_unavailable": (
        "resolve_anchor",
        {"spec_id": _SPEC, "content_version": _CV},
    ),
    "frames_of_two_kinds": ("compare", {"spec_id": _SPEC, "bare": False}),
    "upstream_error": (
        "aggregate",
        {
            "upstream_code": "x_failed",
            "detail": "the upstream detail",
            "retry_after_s": None,
            "service_failure": True,
        },
    ),
    "internal_error": ("aggregate", {"tool": "aggregate"}),
}

# The fix keys whose value names an argument of the tool.
_NAMING_KEYS = ("parameter", "argument")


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
    arriving = STORED_RUNNER_CODES | set(problem_codes()) | set(causes)
    assert {code for code in ToolErrorCode if code not in built} <= arriving


@pytest.mark.parametrize("factory", _FIX_SAMPLES)
async def test_a_fix_names_only_arguments_and_values_its_tool_accepts(factory: str) -> None:
    """A fix key that is an argument of any registered tool is one of this tool's,
    with a value its schema accepts, and a key that names an argument names one of
    this tool's."""
    schemas = {tool.name: tool.parameters for tool in await server.mcp.list_tools()}
    arguments = set().union(*(schema["properties"] for schema in schemas.values()))
    tool, kwargs = _FIX_SAMPLES[factory]
    refusal = getattr(ToolRefusal, factory)(**kwargs)
    if tool == "resolve_anchor":
        assert tool not in schemas
        assert refusal.envelope().fix == refusal.fix
        return
    properties = schemas[tool]["properties"]

    for key, value in refusal.fix.items():
        if key in arguments:
            assert key in properties, (factory, tool, key)
            jsonschema.validate(value, properties[key])
        if key in _NAMING_KEYS:
            assert value in properties, (factory, tool, key, value)


# The fix keys whose values a model never sends: classifications, the tool's own
# name, and internal ids a message counts and leaves unnamed.
_UNSENT_FIX_KEYS = frozenset(
    {"kind", "next_step", "tool", "service", "retryable", "accepted", "operations"}
)
# The refusals whose fix carries the engine's own account, kept for diagnosis, which
# the message words for its reader instead: a rolling anchor's failed record names
# the key a fresh `resolve_anchor` call replaces.
_DIAGNOSTIC_KEYS = {
    "calculation_too_long": frozenset({"reason"}),
    "rolling_anchor_unresolved": frozenset({"detail", "anchor_key"}),
}


def _fix_leaves(node: Any, key: str | None = None) -> Iterator[tuple[str | None, str]]:
    """Each string or number in `node`, a fix, with the key it sits under, but under
    `_UNSENT_FIX_KEYS`."""
    if key in _UNSENT_FIX_KEYS:
        return
    if isinstance(node, Mapping):
        for name, value in node.items():
            yield from _fix_leaves(value, name)
    elif isinstance(node, list):
        for value in node:
            yield from _fix_leaves(value, key)
    elif isinstance(node, (str, int, float)) and not isinstance(node, bool):
        yield key, str(node)


@pytest.mark.parametrize("factory", _FIX_SAMPLES)
def test_a_refusal_message_states_every_value_its_fix_holds(factory: str) -> None:
    """A model that reads only a refusal's text still has every id and value its fix
    gives to copy into the next call."""
    _, kwargs = _FIX_SAMPLES[factory]
    refusal = getattr(ToolRefusal, factory)(**kwargs)
    diagnostic = _DIAGNOSTIC_KEYS.get(factory, frozenset())
    fix = {key: value for key, value in refusal.fix.items() if key not in diagnostic}
    text = refusal.message.casefold()

    missing = [
        (key, leaf) for key, leaf in _fix_leaves(fix) if leaf.rstrip(".").casefold() not in text
    ]

    assert missing == [], refusal.message


def test_to_tool_result_passes_the_refusal_fields_to_the_envelope() -> None:
    result = to_tool_result(
        ToolRefusal(
            code=ToolErrorCode.SERVICE_UNAVAILABLE,
            message="m é",
            fix={"k": 1},
            retry_after_s=2.5,
            upstream_code="u_1",
        ),
        preamble="Resolved two of three.",
    )

    assert result.is_error is True
    assert result.content[0].text == "Resolved two of three.\n\nm é"
    assert result.structured_content == {
        "code": "service_unavailable",
        "retry_mode": "retry_after_delay",
        "message": "m é",
        "fix": {"k": 1},
        "retry_after_s": 2.5,
        "upstream_code": "u_1",
    }
    assert result.meta == {
        REFUSAL_META_KEY: {
            "code": "service_unavailable",
            "upstream_code": "u_1",
            "retry_mode": "retry_after_delay",
            "fix": {"k": 1},
            "retry_after_s": 2.5,
        }
    }
