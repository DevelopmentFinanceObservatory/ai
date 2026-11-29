"""`refusal_code` reads the code from the refusal envelope."""

from __future__ import annotations

import logging
import re
from typing import Annotated, Any, Literal

import pytest
from common import refusal as refusal_module
from common.refusal import (
    _INPUT_FREE_ERROR_TYPES,
    REFUSAL_META_KEY,
    RetryMode,
    detail_sentence,
    internal_error_message,
    log_unexpected_error,
    refusal_code,
    render_validation_errors_without_input,
)
from common.refusal_result import refusal_result
from pydantic import (
    AliasChoices,
    BaseModel,
    Field,
    RootModel,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_core import PydanticCustomError, PydanticKnownError


@pytest.mark.parametrize(
    ("structured", "code"),
    [
        ({"code": "not_found", "retry_mode": "do_not_retry"}, "not_found"),
        ({"error": "write_refused", "retry": "do_not_retry"}, None),
        ({"type": "Column", "children": []}, None),
        ({"code": ""}, None),
        ({}, None),
        (None, None),
    ],
    ids=["code", "error-field", "no-code", "empty-code", "empty", "none"],
)
def test_refusal_code_reads_the_code_field(
    structured: dict[str, Any] | None, code: str | None
) -> None:
    assert refusal_code(structured) == code


def test_an_unexpected_error_is_logged_with_the_trace_id_and_the_reply_text_has_none(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    trace_id = "0af7651916cd43dd8448eb211c80319c"
    monkeypatch.setattr(refusal_module, "current_trace_id", lambda: trace_id)
    logger = logging.getLogger("test_refusal")

    with caplog.at_level(logging.ERROR, logger=logger.name):
        try:
            raise RuntimeError("secret")
        except RuntimeError:
            log_unexpected_error(logger, "a tool")

    [record] = [r for r in caplog.records if r.name == logger.name]
    assert f"trace_id={trace_id}" in record.getMessage()
    assert record.exc_info is not None
    reply = internal_error_message(subject="a tool")
    assert reply.startswith("a tool failed on the server")
    assert "trace" not in reply.lower()


@pytest.mark.parametrize(
    ("detail", "sentence"),
    [
        ("the frame was not found", "The frame was not found."),
        (
            "frame_ref names ops_1 without its content_version",
            "frame_ref names ops_1 without its content_version.",
        ),
        ("frame_ref.spec_id must be a valid id.", "frame_ref.spec_id must be a valid id."),
        ("  unknown role  ", "Unknown role."),
        ("Already a sentence!", "Already a sentence!"),
        ("", ""),
    ],
    ids=["fragment", "argument-name", "dotted-argument", "padded", "sentence", "empty"],
)
def test_detail_sentence_capitalises_all_but_an_identifier(detail: str, sentence: str) -> None:
    assert detail_sentence(detail) == sentence


def test_refusal_result_carries_the_envelope_in_both_forms_and_the_code_in_meta() -> None:
    result = refusal_result(
        code="op_spec_invalid",
        retry_mode=RetryMode.CORRECT_AND_RETRY,
        message="m",
        fix={"k": 1},
    )

    assert result.is_error is True
    assert result.content[0].text == (
        'm\n\n{"code":"op_spec_invalid","retry_mode":"correct_and_retry","fix":{"k":1}}'
    )
    assert result.structured_content == {
        "code": "op_spec_invalid",
        "retry_mode": "correct_and_retry",
        "message": "m",
        "fix": {"k": 1},
    }
    assert result.meta == {REFUSAL_META_KEY: {"code": "op_spec_invalid"}}


def test_refusal_result_adds_the_wait_the_upstream_code_and_the_preamble_from_its_arguments() -> (
    None
):
    result = refusal_result(
        code="upstream_error",
        retry_mode=RetryMode.RETRY_AFTER_DELAY,
        message="m",
        fix={},
        retry_after_s=2.5,
        upstream_code="u_1",
        preamble="Resolved two of three.",
        structured_extra={"capability_version": "v2"},
    )

    assert result.content[0].text.startswith("Resolved two of three.\n\nm\n\n")
    assert result.content[0].text.endswith('"fix":{},"retry_after_s":2.5}')
    assert list(result.structured_content) == [
        "code",
        "retry_mode",
        "message",
        "fix",
        "retry_after_s",
        "upstream_code",
        "capability_version",
    ]
    assert result.structured_content["retry_after_s"] == 2.5
    assert result.structured_content["upstream_code"] == "u_1"
    assert result.meta == {REFUSAL_META_KEY: {"code": "upstream_error", "upstream_code": "u_1"}}


def test_refusal_result_adds_meta_extra_to_the_refusal_entry() -> None:
    result = refusal_result(
        code="over_ceiling",
        retry_mode=RetryMode.DO_NOT_RETRY,
        message="m",
        fix={},
        upstream_code="u_1",
        meta_extra={"detail": "d", "limit_name": "MAX"},
    )

    assert result.meta == {
        REFUSAL_META_KEY: {
            "code": "over_ceiling",
            "upstream_code": "u_1",
            "detail": "d",
            "limit_name": "MAX",
        }
    }


def test_refusal_result_structured_content_replaces_the_envelope_but_not_the_text() -> None:
    view = {"kind": "view", "n": 1}

    result = refusal_result(
        code="over_ceiling",
        retry_mode=RetryMode.RETRY_AFTER_DELAY,
        message="m",
        fix={},
        retry_after_s=4.0,
        structured_content=view,
    )

    assert result.structured_content == view
    assert result.content[0].text.endswith('"fix":{},"retry_after_s":4.0}')


def test_refusal_result_refuses_both_structured_content_and_structured_extra() -> None:
    with pytest.raises(ValueError, match="structured_content or structured_extra"):
        refusal_result(
            code="c",
            retry_mode=RetryMode.DO_NOT_RETRY,
            message="m",
            fix={},
            structured_content={},
            structured_extra={},
        )


class _Circle(BaseModel):
    kind: Literal["circle"]
    radius: float
    labels: dict[str, int] = {}


class _Square(BaseModel):
    kind: Literal["square"]
    side: float


class _Entry(BaseModel):
    name: str
    count: int
    flag: bool
    ratio: float
    tags: list[int]
    nested: dict[str, int]
    by_number: dict[int, str] = {}
    pair: tuple[int, _Circle] = (0, _Circle(kind="circle", radius=1))
    shape: Annotated[_Circle | _Square, Field(discriminator="kind")] = _Circle(
        kind="circle", radius=1
    )


_LINK = "https://example.org/secret-link"
_VALID = {
    "name": "n",
    "count": 1,
    "flag": True,
    "ratio": 1.0,
    "tags": [1],
    "nested": {"a": 1},
}


def _pairs(payload: dict[str, Any]) -> list[tuple[str, str]]:
    with pytest.raises(ValidationError) as exc_info:
        _Entry.model_validate(payload)
    rendered = render_validation_errors_without_input(exc_info.value, _Entry)
    assert _LINK not in rendered
    assert "errors.pydantic.dev" not in rendered
    return [tuple(pair.split(": ", 1)) for pair in rendered.split("; ")]  # type: ignore[misc]


def _locations(payload: dict[str, Any]) -> list[str]:
    return [location for location, _ in _pairs(payload)]


def test_render_validation_errors_names_the_failing_field() -> None:
    assert _locations({**_VALID, "count": _LINK, "unknown": _LINK}) == ["count"]


@pytest.mark.parametrize(
    ("override", "location"),
    [
        pytest.param({"nested": {_LINK: "x"}}, "nested.<key>", id="str-key"),
        pytest.param({"by_number": {1234: 5}}, "by_number.<key>", id="int-key"),
        pytest.param({"nested": {"[" + _LINK: "x"}}, "nested.<key>", id="bracket-key"),
        pytest.param({"by_number": {_LINK: "x"}}, "by_number.<key>.[key]", id="key-marker"),
        pytest.param({"tags": [1, _LINK]}, "tags.1", id="list-index"),
        pytest.param(
            {"pair": [1, {"kind": "circle", "radius": _LINK}]}, "pair.1.radius", id="tuple"
        ),
        pytest.param(
            {"shape": {"kind": "circle", "radius": 1, "labels": {_LINK: "x"}}},
            "shape.circle.labels.<key>",
            id="union-member-key",
        ),
        pytest.param({"shape": {"kind": "square", "side": _LINK}}, "shape.square.side", id="tag"),
    ],
)
def test_render_validation_errors_renders_a_location_by_the_model_and_no_key(
    override: dict[str, Any], location: str
) -> None:
    assert location in _locations({**_VALID, **override})


def test_render_validation_errors_names_no_tag_of_a_discriminated_union() -> None:
    pairs = _pairs({**_VALID, "shape": {"kind": _LINK}})

    assert pairs == [("shape", pairs[0][1])]
    assert pairs[0][1].startswith("union_tag_invalid")


def test_render_validation_errors_names_the_type_of_a_validator_error_not_its_text() -> None:
    class _Checked(BaseModel):
        link: str

        @field_validator("link")
        @classmethod
        def check(cls, value: str) -> str:
            raise ValueError(f"bad link {value}")

    with pytest.raises(ValidationError) as exc_info:
        _Checked.model_validate({"link": _LINK})

    rendered = render_validation_errors_without_input(exc_info.value, _Checked)

    assert rendered == "link: value_error"


def _template(kind: str) -> str:
    """The message template of error type `kind`, built with a ctx whose values take the
    type each key asks for."""
    ctx: dict[str, Any] = {}
    for _ in range(8):
        try:
            return PydanticKnownError(kind, ctx or None).message_template
        except TypeError as exc:
            key = re.search(r"'(\w+)' ", str(exc))
            assert key, (kind, str(exc))
            ctx[key.group(1)] = "x" if "must be a String" in str(exc) else 1
    raise AssertionError(f"no template built for {kind}")


def test_every_input_free_error_type_has_only_schema_placeholders() -> None:
    placeholders = {
        "actual_length", "class", "class_name", "decimal_places", "expected", "expected_plural",
        "expected_schemes", "expected_version", "field_type", "ge", "gt", "le", "lt", "max_digits",
        "max_length", "min_length", "multiple_of", "pattern", "whole_digits",
    }  # fmt: skip
    for kind in sorted(_INPUT_FREE_ERROR_TYPES):
        assert set(re.findall(r"\{(\w+)\}", _template(kind))) <= placeholders, kind


def test_a_custom_error_that_reuses_a_known_type_name_puts_none_of_its_text_in() -> None:
    class _Checked(BaseModel):
        link: str

        @field_validator("link")
        @classmethod
        def check(cls, value: str) -> str:
            raise PydanticCustomError("string_too_long", "leak {x}", {"x": value})

    with pytest.raises(ValidationError) as exc_info:
        _Checked.model_validate({"link": _LINK})

    assert render_validation_errors_without_input(exc_info.value, _Checked) == (
        "link: string_too_long"
    )


class _A(BaseModel):
    x: int


class _Probe(BaseModel):
    p: int | str
    q: list[int] | dict[str, int]
    rooted: RootModel[list[_A]] | None = None
    renamed: int = Field(validation_alias="other")
    choice: int = Field(validation_alias=AliasChoices("first", "second"))


@pytest.mark.parametrize(
    ("payload", "location"),
    [
        pytest.param({"p": None}, "p.int", id="union-type"),
        pytest.param({"q": ["x"]}, "q.list[int].0", id="union-list"),
        pytest.param({"q": {_LINK: "x"}}, "q.dict[str,int].<key>", id="union-dict-key"),
        pytest.param({"rooted": [{"x": "a"}]}, "rooted.0.x", id="root-model"),
        pytest.param({"other": "a"}, "other", id="validation-alias"),
        pytest.param({"second": "a"}, "second", id="alias-choice"),
    ],
)
def test_render_validation_errors_follows_union_types_root_models_and_aliases(
    payload: dict[str, Any], location: str
) -> None:
    valid = {"p": 1, "q": [1], "other": 1}
    with pytest.raises(ValidationError) as exc_info:
        _Probe.model_validate({**valid, **payload})

    rendered = render_validation_errors_without_input(exc_info.value, _Probe)

    assert _LINK not in rendered
    assert location in [pair.split(": ")[0] for pair in rendered.split("; ")]


def test_an_error_with_no_location_renders_without_a_prefix() -> None:
    class _Whole(BaseModel):
        x: int = 0

        @model_validator(mode="after")
        def check(self) -> _Whole:
            raise ValueError(_LINK)

    with pytest.raises(ValidationError) as exc_info:
        _Whole.model_validate({})

    assert render_validation_errors_without_input(exc_info.value, _Whole) == "value_error"


def test_render_validation_errors_caps_and_counts_omitted_errors() -> None:
    # `_Entry` has 6 required fields; an empty dict fails all of them, one past
    # the cap of 5.
    with pytest.raises(ValidationError) as exc_info:
        _Entry.model_validate({})

    rendered = render_validation_errors_without_input(exc_info.value, _Entry)

    assert rendered.count("; ") == 5
    assert rendered.endswith("... and 1 more")


@pytest.mark.parametrize("key", ["retry_after_s", "upstream_code", "message"])
def test_refusal_result_refuses_a_structured_extra_that_overwrites_the_envelope(key: str) -> None:
    with pytest.raises(ValueError, match="structured_extra"):
        refusal_result(
            code="c",
            retry_mode=RetryMode.DO_NOT_RETRY,
            message="m",
            fix={},
            structured_extra={key: "other"},
        )


@pytest.mark.parametrize("key", ["code", "upstream_code"])
def test_refusal_result_refuses_a_meta_extra_that_overwrites_the_code(key: str) -> None:
    with pytest.raises(ValueError, match="meta_extra"):
        refusal_result(
            code="c",
            retry_mode=RetryMode.DO_NOT_RETRY,
            message="m",
            fix={},
            meta_extra={key: "other"},
        )
