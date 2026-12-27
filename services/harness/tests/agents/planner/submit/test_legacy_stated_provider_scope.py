"""Planner admission when the rollback API predates stated scope."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import httpx2
import pytest
from common.apis.client import LiveApisClient
from common.service.settings import Readers
from common.service.settings import readers as service_readers
from testkit.stub_transport import StubTransport

from .test_stated_provider_scope import (
    _G7,
    _READINGS,
    STATED_SCOPE_STATE_KEY,
    ApisStatedScopeReader,
    Outcome,
    ProblemCode,
    StatedScopeReader,
    _block,
    _Context,
    _dataset,
    _pins,
    _propose,
    _Search,
    _show,
    _spec,
    call_planner_tool,
    current_user_message,
    load_plan,
    planner_tools,
)


@pytest.fixture(autouse=True)
def _rollback_scope() -> None:
    service_readers.set(Readers(native=False))


class _Reader:
    """Search's reader as dfo-apis' route answers it for the recorded texts
    (`_READINGS`), through `LiveApisClient`, recording each call's texts in `calls`.
    With `failing`, the route answers 503 to every call, and with `refusing` the status
    and body given, which is no retry's cure when the body says `retryable: false`.
    Search's capabilities document lists `doors` as live, answers a bare 404, as a
    wrong address does, where `doors` is `None`, and 503 with `capabilities_down`; each
    read is counted in `capability_reads`. `readings` answers texts the recording does
    not hold."""

    def __init__(
        self,
        *,
        failing: bool = False,
        refusing: tuple[int, dict[str, Any]] | None = None,
        doors: Sequence[str] | None = ("options", "stated_scope"),
        capabilities_down: bool = False,
        readings: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        self.calls: list[list[str]] = []
        self.readings = {**_READINGS, **(readings or {})}
        self.capabilities_down = capabilities_down
        self.failing = failing
        self.refusing = refusing
        self.doors = doors
        self.capability_reads = 0

    def handler(self, request: httpx2.Request) -> httpx2.Response:
        if (request.method, request.url.path) == ("GET", "/api/search/capabilities"):
            self.capability_reads += 1
            if self.capabilities_down:
                return httpx2.Response(503, json={"code": "unavailable", "retryable": True})
            if self.doors is None:
                return httpx2.Response(404, text="<html>Not Found</html>")
            doors = [{"name": door, "live": True} for door in self.doors]
            return httpx2.Response(200, json={"doors": doors})
        assert (request.method, request.url.path) == ("POST", "/api/search/stated-scope")
        texts = json.loads(request.content)["texts"]
        self.calls.append(texts)
        if self.refusing is not None:
            return httpx2.Response(self.refusing[0], json=self.refusing[1])
        if self.failing:
            return httpx2.Response(503, json={"code": "unavailable", "retryable": True})
        return httpx2.Response(200, json={"readings": [self.readings[text] for text in texts]})

    def reader(self, *, clock: Callable[[], float] | None = None) -> StatedScopeReader:
        async def no_sleep(_: float) -> None:
            return None

        return ApisStatedScopeReader(
            LiveApisClient(
                base_url="http://apis.test",
                transport=StubTransport(self.handler, apis="http://apis.test"),
                max_attempts=1,
                sleep=no_sleep,
            ),
            **({"clock": clock} if clock is not None else {}),
        )


_NOT_FOUND = (404, {"code": "not_found", "status": 404, "retryable": False})
_HTML_404 = (404, {"detail": "not found"})


@pytest.mark.parametrize("refusing", [_NOT_FOUND, _HTML_404], ids=["apis-not-found", "bare-404"])
async def test_an_apis_listing_no_stated_scope_door_admits_the_plan_with_no_stated_scope(
    refusing: tuple[int, dict[str, Any]], caplog: pytest.LogCaptureFixture
) -> None:
    """An apis deployed before the stated-scope route, or rolled back past it, answers
    the route 404 and lists no `stated_scope` door in Search's capabilities document.
    That reads as no reading held: each turn's plan is admitted as a turn with no words
    of the user's is, on the pin the planner chose. The process's reader reads the
    document once while its answer holds, and warns once."""
    reader = _Reader(refusing=refusing, doors=("options",))
    tools = planner_tools(surface=_Search(), stated_scope=reader.reader())
    turns = [_Context(), _Context()]
    token = current_user_message.set(_G7)
    try:
        results = []
        for ctx in turns:
            _show(ctx, _block("africa_bilateral"))
            results.append(
                await call_planner_tool(
                    tools["propose_plan"],
                    question=_G7,
                    answer_mode="series",
                    decisions=[],
                    evidence_requirements=[
                        _dataset("aid", _spec("africa_bilateral"), "net ODA", recipient="Africa")
                    ],
                    tool_context=ctx,
                )
            )
    finally:
        current_user_message.reset(token)

    assert [result["outcome"] for result in results] == [Outcome.OK.value] * 2, results
    for ctx in turns:
        assert _pins(ctx) == {"aid": _spec("africa_bilateral")}
        assert ctx.state[STATED_SCOPE_STATE_KEY] is None
    assert len(reader.calls) == 2
    assert reader.capability_reads == 1
    warned = [
        r
        for r in caplog.records
        if r.name == "harness.pipeline.stated_scope" and r.levelno == logging.WARNING
    ]
    assert len(warned) == 1


@pytest.mark.parametrize(
    ("refusing", "doors", "down", "code"),
    [
        pytest.param(
            _HTML_404, None, False, ProblemCode.STATED_SCOPE_UNREADABLE, id="wrong-address"
        ),
        pytest.param(
            _NOT_FOUND,
            ("options", "stated_scope"),
            False,
            ProblemCode.STATED_SCOPE_UNREADABLE,
            id="door-listed",
        ),
        pytest.param(
            _NOT_FOUND,
            ("options",),
            True,
            ProblemCode.STATED_SCOPE_UNAVAILABLE,
            id="capabilities-unavailable",
        ),
    ],
)
async def test_a_404_the_capabilities_document_does_not_explain_ends_the_entry(
    refusing: tuple[int, dict[str, Any]],
    doors: Sequence[str] | None,
    down: bool,
    code: ProblemCode,
) -> None:
    """A 404 reads as the route not served only on Search's own word: where the
    capabilities document cannot be read, as at a wrong or retired address, or lists
    the door, the entry ends on `STATED_SCOPE_UNREADABLE`, and where the document's
    read fails in a way that can pass, on `STATED_SCOPE_UNAVAILABLE`. No plan ignores
    the scope the user stated."""
    ctx = _Context()
    _show(ctx, _block("africa_bilateral"))
    reader = _Reader(refusing=refusing, doors=doors, capabilities_down=down)

    result = await _propose(
        ctx,
        [_dataset("aid", _spec("africa_bilateral"), "net ODA", recipient="Africa")],
        words=_G7,
        reader=reader,
    )

    assert result["code"] == code.value, result
    assert result["detail"]["status"] == (503 if down else 404)
    assert reader.capability_reads >= 1 if down else reader.capability_reads == 1
    assert load_plan(ctx.state) is None
