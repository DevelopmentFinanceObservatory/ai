"""Mint-record lookup with the legacy renderings reader enabled."""

import logging
from collections.abc import Callable

import httpx2
import pytest
from common.apis.client import LiveApisClient
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.mint_record import DEFAULT_MINT_OPTIONS, MintRecord
from common.materialisation.records.record_lookup import (
    FrameNotNamed,
    reset_record_lookup,
    set_record_lookup,
)
from common.materialisation.stores.holder import frame_mint_record, set_store
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.materialisation.trace import MaterialisationTrace
from testkit.stub_transport import StubTransport

from .test_materialisation_holder import (
    _FRAME_CV,
    _RECORD,
    _RENDERINGS,
    _SPEC,
    _V2_VERSION,
    _held_trace,
    _naming_own_pair,
    _serving,
    _unreachable,
)


@pytest.mark.parametrize(
    ("trace", "recorded", "lookup", "expected", "paths"),
    [
        pytest.param(_held_trace(), True, _unreachable, _RECORD, [], id="current-v1-frame"),
        pytest.param(
            _held_trace(),
            False,
            _naming_own_pair,
            MintRecord(
                frame=FrameRef(spec_id=_SPEC, content_version=_FRAME_CV),
                dataset=FrameRef(spec_id=_SPEC, content_version=_FRAME_CV),
                options=dict(DEFAULT_MINT_OPTIONS),
            ),
            [_RENDERINGS],
            id="current-v1-frame-unrecorded",
        ),
        pytest.param(
            _held_trace(v2=True),
            False,
            _unreachable,
            FrameNotNamed(version=FrameRef(spec_id=_SPEC, content_version=_FRAME_CV)),
            [],
            id="current-v2-frame",
        ),
        pytest.param(
            _held_trace(legacy=True), True, _unreachable, _RECORD, [], id="legacy-frame-recorded"
        ),
        pytest.param(None, True, _unreachable, _RECORD, [], id="unheld-pair-recorded"),
        pytest.param(
            _held_trace(legacy=True),
            False,
            _serving,
            FrameNotNamed(version=FrameRef(spec_id=_SPEC, content_version=_FRAME_CV)),
            [_V2_VERSION],
            id="legacy-frame-unrecorded",
        ),
    ],
)
async def test_a_current_trace_says_whether_its_frame_is_a_v2_version_without_dfo_apis(
    monkeypatch: pytest.MonkeyPatch,
    trace: MaterialisationTrace | None,
    recorded: bool,
    lookup: Callable[[httpx2.Request], httpx2.Response],
    expected: object,
    paths: list[str],
) -> None:
    """A stored mint record names a v1 pair and decides, whether or not the frame is
    held, with dfo-apis unreachable and asked nothing. Without one, a current-format
    trace is a `/v2` version or not by its mark alone, and a legacy-format trace cannot
    say, so dfo-apis' version route is asked. A current v1 frame with no record, as a
    failed record write leaves it, is named on the renderings route alone."""
    store = InMemoryMaterialisationStore()
    if recorded:
        await store.put_mint_record(_RECORD)

    async def get_trace(ref: FrameRef) -> MaterialisationTrace | None:
        return trace

    monkeypatch.setattr(store, "get_trace", get_trace)
    asked: list[str] = []

    def route(request: httpx2.Request) -> httpx2.Response:
        asked.append(request.url.path)
        return lookup(request)

    set_store(store)
    set_record_lookup(
        LiveApisClient(
            base_url="http://apis.test",
            transport=StubTransport(route, apis="http://apis.test"),
            max_attempts=1,
        )
    )
    try:
        read = await frame_mint_record(
            _SPEC, _FRAME_CV, logger=logging.getLogger(__name__), v2_enabled=False
        )
    finally:
        await reset_record_lookup()
        set_store(None)

    assert (read, asked) == (expected, paths)
