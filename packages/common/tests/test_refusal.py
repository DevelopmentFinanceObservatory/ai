"""`refusal_code` reads the code from the refusal envelope."""

from __future__ import annotations

import logging
from typing import Any

import pytest
from common import refusal as refusal_module
from common.refusal import (
    REFUSAL_META_KEY,
    RetryMode,
    detail_sentence,
    internal_error_message,
    log_unexpected_error,
    refusal_code,
    render_validation_errors_without_input,
)
from common.refusal_result import refusal_result
from pydantic import BaseModel, ValidationError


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


class _Entry(BaseModel):
    name: str
    count: int
    flag: bool
    ratio: float
    tags: list[int]
    nested: dict[str, int]


def test_render_validation_errors_suppresses_the_raw_input_value() -> None:
    malformed = {"name": 1, "url": "/links/should-not-leak-into-a-refusal-message"}

    with pytest.raises(ValidationError) as exc_info:
        _Entry.model_validate(malformed)

    rendered = render_validation_errors_without_input(exc_info.value, _Entry)

    assert "/links/should-not-leak-into-a-refusal-message" not in rendered
    assert "errors.pydantic.dev" not in rendered
    assert "count: Field required" in rendered.split("; ")


def test_render_validation_errors_names_no_key_of_a_mapping_field() -> None:
    link = "https://example.org/secret-link"
    payload = {
        "name": "n",
        "count": 1,
        "flag": True,
        "ratio": 1.0,
        "tags": [1, "x"],
        "nested": {link: "x"},
    }

    with pytest.raises(ValidationError) as exc_info:
        _Entry.model_validate(payload)

    rendered = render_validation_errors_without_input(exc_info.value, _Entry)

    assert link not in rendered
    assert rendered.split("; ")[0].startswith("tags.1: ")
    assert any(pair.startswith("nested.<key>: ") for pair in rendered.split("; "))


def test_render_validation_errors_caps_and_counts_omitted_errors() -> None:
    # `_Entry` has 6 required fields; an empty dict fails all of them, one past
    # the cap of 5.
    with pytest.raises(ValidationError) as exc_info:
        _Entry.model_validate({})

    rendered = render_validation_errors_without_input(exc_info.value, _Entry)

    assert rendered.count("; ") == 5
    assert rendered.endswith("... and 1 more")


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
