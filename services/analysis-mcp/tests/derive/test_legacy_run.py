"""Rollback coverage for the analysis runner."""

from __future__ import annotations

from analysis_mcp.runner import verbs
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from testkit.derives import RecordedDerives

from .test_run import (
    _AID,
    _AID_FRAME,
    _SHARE,
    _refused,
)
from .test_run import (
    apis as apis,  # noqa: PLC0414 -- register the shared pytest fixture
)
from .test_run import (
    store as store,  # noqa: PLC0414 -- register the shared pytest fixture
)


async def test_an_anchor_over_a_v2_frame_is_refused_for_relative_years(
    apis: RecordedDerives, store: InMemoryMaterialisationStore
) -> None:
    refusal = _refused(
        await verbs.resolve_anchor(
            populations=[{"spec_id": _AID, "bindings": {}}], roots=[_AID_FRAME]
        )
    )

    assert refusal["code"] == "derived_dataset_unavailable"
    assert '{"anchor": "latest", "offset": 0}' in refusal["message"]


async def test_a_frame_of_each_kind_is_refused(
    apis: RecordedDerives, store: InMemoryMaterialisationStore
) -> None:
    older = {"spec_id": "ops_" + "1" * 32, "content_version": "ocv_" + "1" * 32}

    refusal = _refused(await verbs.share_of(**{**_SHARE, "denominator_frame_ref": older}))

    assert (refusal["code"], refusal["retry_mode"]) == (
        "derived_dataset_unavailable",
        "correct_and_retry",
    )
    assert refusal["fix"] == {"spec_id": older["spec_id"]}
    assert apis.calls == []
