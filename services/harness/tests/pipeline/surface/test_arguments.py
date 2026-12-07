"""Tests for `harness.pipeline.surface.arguments`: does a set of arguments fit a tool's own
schema?"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from analysis_mcp.runner import verbs
from harness.pipeline.surface.arguments import (
    literal_argument_errors,
    op_spec_errors,
    step_verb,
    undeclared_parameters,
    unusable_schema_reason,
)
from harness.pipeline.surface.tool_surface import ToolSchema

Schemas = dict[str, ToolSchema]


def test_a_usable_schema_has_no_reason_to_refuse(schemas: Schemas) -> None:
    assert unusable_schema_reason(schemas["aggregate"].parameters) is None


def test_an_unusable_schema_is_reported_rather_than_raised() -> None:
    # A tool schema is untrusted input from another service; one jsonschema
    # itself rejects would otherwise raise part way through a check.
    reason = unusable_schema_reason({"type": "object", "properties": "nonsense"})

    assert reason is not None
    assert "nonsense" in reason


def test_undeclared_parameters_are_named_and_sorted(schemas: Schemas) -> None:
    assert undeclared_parameters(
        ["spec_id", "per_capita", "frame_ref"], schemas["get_data"].parameters
    ) == [
        "frame_ref",
        "per_capita",
    ]


def test_a_schema_declaring_no_arguments_declares_nothing() -> None:
    assert undeclared_parameters(["frame_ref"], {}) == ["frame_ref"]


def test_complete_literal_arguments_pass(schemas: Schemas) -> None:
    assert (
        literal_argument_errors(
            arguments={"spec_id": "spec-abc"}, schema=schemas["get_data"].parameters
        )
        == []
    )


def test_a_bound_argument_is_not_reported_as_a_missing_required_one(schemas: Schemas) -> None:
    # `frame_ref` is required by the schema and supplied by a binding at run
    # time. Validating it as a literal would fail every real plan, so it has
    # to be held out of `required` as well as out of the payload.
    errors = literal_argument_errors(
        arguments={"aggregation": "sum"},
        schema=schemas["aggregate"].parameters,
        bound=["frame_ref"],
    )

    assert errors == []


def test_a_missing_required_argument_is_reported(schemas: Schemas) -> None:
    errors = literal_argument_errors(
        arguments={}, schema=schemas["aggregate"].parameters, bound=["frame_ref"]
    )

    assert errors == ["'aggregation' is a required property"]


def test_a_wrongly_typed_argument_is_reported_at_its_location(schemas: Schemas) -> None:
    errors = literal_argument_errors(
        arguments={"spec_id": 12345}, schema=schemas["get_data"].parameters
    )

    assert errors == ["spec_id: 12345 is not of type 'string'"]


def test_an_invented_argument_is_reported(schemas: Schemas) -> None:
    # The real schemas carry `additionalProperties: false`, which is what
    # turns a plausible-sounding but undeclared argument into a failure.
    errors = literal_argument_errors(
        arguments={"spec_id": "spec-abc", "per_capita": True}, schema=schemas["get_data"].parameters
    )

    assert errors == ["Additional properties are not allowed ('per_capita' was unexpected)"]


def test_several_errors_report_in_a_stable_order(schemas: Schemas) -> None:
    # jsonschema's own error order is unspecified, and these messages are
    # what a retry gets handed. Sorted by location so a second run reports
    # the same sequence.
    errors = literal_argument_errors(
        arguments={"frame_ref": {"spec_id": "s"}, "aggregation": 123, "per_capita": True},
        schema=schemas["aggregate"].parameters,
    )

    assert errors == [
        "Additional properties are not allowed ('per_capita' was unexpected)",
        "aggregation: 123 is not of type 'string'",
    ]


_FRAME = {"spec_id": "spec_" + "a" * 32, "content_version": "cv_" + "b" * 32}


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [
        ("compare", {}),
        ("compare", {"operation": "difference"}),
        ("compare", {"operation": "sum"}),
        ("sum_of", {}),
    ],
    ids=["compare", "compare-difference", "compare-sum", "sum_of"],
)
async def test_an_on_pairing_two_columns_with_one_is_refused_as_the_tool_refuses_it(
    tool: str, arguments: dict[str, str]
) -> None:
    """Both tools take `on` from the left side to the right, so the compiler's issue
    names the tool's sides, as the tool's own refusal does."""
    on = {"financingRecipient": "observationAbout", "financingProvider": "observationAbout"}
    written = {"frame_ref": _FRAME, "on": on, **arguments}

    errors = op_spec_errors(tool=tool, arguments=written)
    refused = await getattr(verbs, tool)(**written)

    (error,) = errors
    assert error.startswith("on: ")
    assert error.index("left-side") < error.index("right-side")
    assert refused.structured_content is not None
    assert refused.structured_content["code"] == "op_spec_invalid"
    assert refused.structured_content["fix"]["detail"].startswith(error)


async def test_a_frame_named_by_another_id_alone_is_refused_as_the_tool_refuses_it() -> None:
    """A frame argument naming an id other than a `spec_` id without its
    `content_version` is refused before any op-spec is built, in the tool's words."""
    written = {"frame_ref": {"spec_id": "ops_" + "c" * 32}, "predicates": []}

    errors = op_spec_errors(tool="filter", arguments=written)
    refused = await verbs.filter_verb(**written)

    assert refused.structured_content is not None
    assert refused.structured_content["code"] == "frame_ref_incomplete"
    assert errors == [refused.structured_content["message"]]


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [
        ("compare", {"on": {"financingRecipient": "observationAbout"}, "operation": "difference"}),
        ("compare", {"on": {"financingRecipient": "observationAbout"}, "operation": "sum"}),
        ("share_of", {"denominator_frame_ref": _FRAME, "operation": "share"}),
        ("share_of", {"denominator_frame_ref": _FRAME, "operation": "quotient"}),
    ],
    ids=["compare-difference", "compare-sum", "share_of-share", "share_of-quotient"],
)
def test_a_two_sided_call_written_with_its_operation_is_one_the_tool_accepts(
    tool: str, arguments: dict[str, object]
) -> None:
    assert op_spec_errors(tool=tool, arguments={"frame_ref": _FRAME, **arguments}) == []


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [("compare", {"operation": "difference"}), ("compare", {"operation": "sum"}), ("sum_of", {})],
    ids=["compare-difference", "compare-sum", "sum_of"],
)
def test_a_null_on_means_no_on(tool: str, arguments: dict[str, str]) -> None:
    assert op_spec_errors(tool=tool, arguments={"frame_ref": _FRAME, "on": None, **arguments}) == []


@pytest.mark.parametrize(
    ("op", "arguments", "bound", "verb"),
    [
        ("compare", {"operation": "difference"}, ("frame_ref", "right_frame_ref"), "compare"),
        ("compare", {"operation": "sum"}, ("frame_ref", "right_frame_ref"), "sum_of"),
        ("share_of", {"operation": "share"}, ("frame_ref", "denominator_frame_ref"), "share_of"),
        (
            "share_of",
            {"operation": "quotient"},
            ("frame_ref", "denominator_frame_ref"),
            "quotient_of",
        ),
        (
            "compare",
            {"frame_ref": _FRAME, "right_frame_ref": _FRAME, "operation": "sum"},
            (),
            "sum_of",
        ),
        ("get_data", {"spec_id": "spec_" + "a" * 32}, (), "get_data"),
        ("compare", {"operation": "sum", "invented": 1}, ("frame_ref",), "compare"),
        ("compare", {"frame_ref": {"spec_id": "spec_x"}, "operation": "sum"}, (), "compare"),
    ],
    ids=[
        "compare-difference",
        "compare-sum",
        "share_of-share",
        "share_of-quotient",
        "literal-frames",
        "no-verb",
        "unbindable",
        "invalid-op-spec",
    ],
)
def test_a_step_computes_the_verb_its_op_spec_names_and_its_op_when_none_is_built(
    op: str, arguments: dict[str, object], bound: tuple[str, ...], verb: str
) -> None:
    assert step_verb(op, arguments, bound=bound) == verb


_REFUSALS = (
    Path(__file__).parent.parent.parent / "fixtures" / "pipeline" / "op_spec_error_messages.json"
)


def test_each_argument_set_on_record_is_refused_in_the_words_on_record() -> None:
    """The messages reach the planner as repair text. The record holds the argument
    sets this file's and `test_rolling.py`'s compiles check, and a set refused at each
    depth of an op-spec: a field, a nested field, a tagged union member, a model rule
    and the identity step."""
    recorded = json.loads(_REFUSALS.read_text())

    assert [
        op_spec_errors(tool=entry["tool"], arguments=entry["arguments"], bound=entry["bound"])
        for entry in recorded
    ] == [entry["errors"] for entry in recorded]
