"""`build_op_spec_or_refusal`: a `pydantic.ValidationError` from a verb's own
op-spec constructor reaches the caller as a plain, per-error detail --
never pydantic's own class-name header or its `errors.pydantic.dev` link.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from analysis_mcp.opspec.models import AggregateOpSpec
from analysis_mcp.runner import pipeline
from analysis_mcp.runner.pipeline import build_op_spec_or_refusal
from common.service.call_limit import CallDeadline, use_call_deadline

_OVERLONG_CONTENT_VERSION = "cv_" + "0" * 33


def _build_with_overlong_content_version() -> AggregateOpSpec:
    return AggregateOpSpec(
        frame_ref={"spec_id": "spec_" + "a" * 32, "content_version": _OVERLONG_CONTENT_VERSION},
        group_by=(),
        aggregation="sum",
    )


def test_op_spec_invalid_detail_names_the_field_without_the_pydantic_class_or_link() -> None:
    result = build_op_spec_or_refusal(_build_with_overlong_content_version)

    assert result.is_error is True
    detail = result.structured_content["fix"]["detail"]
    assert "frame_ref.content_version" in detail
    assert "pattern" in detail
    assert "AggregateOpSpec" not in detail
    assert "errors.pydantic.dev" not in detail
    assert _OVERLONG_CONTENT_VERSION in detail


_PURPOSE = "CRSPurposeCode15220"


async def test_a_code_label_that_answered_survives_a_place_batch_the_calls_deadline_cuts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The label read ends just inside the call's own deadline, so the batch that hangs
    costs its own labels alone."""

    async def read(dcids: list[str]) -> list[dict[str, Any]]:
        if dcids != [_PURPOSE]:
            await asyncio.Event().wait()
        code = {"code": "15220", "property": "crsPurpose"}
        return [{"ref": _PURPOSE, "kind": "code", "label": "peace-building", "code": code}]

    monkeypatch.setattr(pipeline, "read_graph_nodes", read)
    purpose, place = ("stat_var_crsPurpose", _PURPOSE), ("financingRecipient", "country/UKR")
    with use_call_deadline(CallDeadline.after(0.5)):
        labels = await pipeline._read_labels([purpose, place])

    assert (labels.label(*purpose), labels.label(*place)) == ("peace-building", None)
    assert labels.unread_batches == 1
