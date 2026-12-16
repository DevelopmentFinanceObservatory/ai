"""`read_as_stored` reads a `get_data` over a window from route 5's copy of the dataset
over it, and refuses where dfo-apis stores no readable copy under the code that says
why (`harness.pipeline.window_copy`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx2
import pytest
from common.apis.client import LiveApisClient
from common.materialisation.records.record_lookup import reset_record_lookup, set_record_lookup
from harness.pipeline.window_copy import read_as_stored

_SPEC = f"spec_{'a' * 32}"
_COPY = f"spec_{'c' * 32}"
_DEFINITION = {
    "identity_version": 2,
    "roles": {"destination": ["country/KEN"]},
    "open_roles": [],
    "window": {"kind": "range", "from": 2010, "to": 2022},
}
_ASKED = {
    "spec_id": _SPEC,
    "scope": {"window": {"kind": "range", "start_year": 2015, "end_year": 2020}},
}
_UNAVAILABLE = {"status": 503, "code": "upstream_unavailable", "action": "retry"}


def _copy_part() -> dict[str, Any]:
    """The recorded route 4 part answering health aid, naming `_COPY` as its dataset."""
    answer = json.loads(
        (
            Path(__file__).parents[1]
            / "fixtures/answers_v2/answer-definite-fetch.exchanges_0_response_json.json"
        ).read_text()
    )
    (part,) = answer["parts"]
    return {**part, "dataset": {**part["dataset"], "id": _COPY}}


class _Apis:
    """dfo-apis storing `_COPY` for any route 5 edit, or answering `edit_refused` (a
    `/v2` problem), describing it on route 4, and serving its definition on route 6, or
    answering `definition_refused`."""

    def __init__(
        self,
        *,
        edit_refused: dict[str, Any] | None = None,
        definition_refused: dict[str, Any] | None = None,
    ) -> None:
        self.edit_refused = edit_refused
        self.definition_refused = definition_refused

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/v2/datasets":
            if self.edit_refused is not None:
                return httpx2.Response(self.edit_refused["status"], json=self.edit_refused)
            return httpx2.Response(201, json={"id": _COPY, "definition": _DEFINITION})
        if request.method == "GET":
            if self.definition_refused is not None:
                refused = self.definition_refused
                return httpx2.Response(refused["status"], json=refused)
            return httpx2.Response(200, json={"id": _COPY, "definition": _DEFINITION})
        return httpx2.Response(200, json={"release": "r", "parts": [_copy_part()]})


async def _read(apis: _Apis | None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """`read_as_stored`'s answer to `_ASKED` against `apis`, `None` for no client, and
    each call it made of `get_data`."""
    reads: list[dict[str, Any]] = []

    async def get_data(sent: dict[str, Any]) -> dict[str, Any]:
        reads.append(sent)
        return {"outcome": "ok"}

    if apis is not None:
        set_record_lookup(
            LiveApisClient(
                base_url="http://apis.test", transport=httpx2.MockTransport(apis), max_attempts=1
            )
        )
    try:
        answer, _ = await read_as_stored(_ASKED, get_data, definition=_DEFINITION)
    finally:
        await reset_record_lookup()
    return answer, reads


@pytest.mark.parametrize(
    ("apis", "code", "retry_mode", "logged"),
    [
        (_Apis(edit_refused=_UNAVAILABLE), "transient_unavailable", "retry_after_delay", False),
        (
            _Apis(definition_refused=_UNAVAILABLE),
            "transient_unavailable",
            "retry_after_delay",
            False,
        ),
        (
            _Apis(edit_refused={"status": 404, "code": "not_found", "action": "stop"}),
            "tool_not_configured",
            "do_not_retry",
            True,
        ),
        (None, "tool_not_configured", "do_not_retry", True),
        (
            _Apis(
                edit_refused={
                    "status": 400,
                    "code": "request_invalid",
                    "action": "fix",
                    "pointer": "/set/window",
                }
            ),
            "request_invalid",
            "correct_and_retry",
            False,
        ),
        (
            _Apis(edit_refused={"status": 404, "code": "dataset_unknown", "action": "stop"}),
            "dataset_unknown",
            "do_not_retry",
            False,
        ),
    ],
    ids=[
        "edit-unavailable",
        "definition-unavailable",
        "route-group-absent",
        "no-client",
        "window-refused",
        "dataset-unknown",
    ],
)
async def test_a_window_dfo_apis_did_not_copy_is_refused_under_the_code_that_says_why(
    apis: _Apis | None,
    code: str,
    retry_mode: str,
    logged: bool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Health aid to Kenya, stored over 2010 to 2022, fetched over 2015 to 2020: where
    dfo-apis stores no readable copy, `get_data` is not called and the refusal states
    a transient fault as retryable, the deployment's fault as `tool_not_configured`
    (logged as an error), and any other refusal under route 5's own code."""
    answer, reads = await _read(apis)

    assert reads == []
    refusal = answer["refusal"]
    assert (refusal["code"], refusal["retry_mode"]) == (code, retry_mode)
    errors = [record for record in caplog.records if record.levelname == "ERROR"]
    assert bool(errors) == logged


async def test_a_window_dfo_apis_copied_is_read_from_the_copy() -> None:
    """The control: route 5 stores the copy, and `get_data` reads it with no scope."""
    answer, reads = await _read(_Apis())

    assert answer == {"outcome": "ok"}
    assert reads == [{"spec_id": _COPY}]
