"""Tests for the `get_data` tool's v1 mint door: a background call, the mint ledger and the
posts it joins, and a recorded root minted again (`mint_recorded_root`)."""

from __future__ import annotations

import asyncio
import contextlib
import copy
import functools
import hashlib
import io
import json
import logging
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, ClassVar, override

import httpx2
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from common.materialisation.frame_codec import (
    frame_to_parquet_bytes,
)
from common.materialisation.frame_name import KIND_COLUMNS
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.mint_record import DEFAULT_MINT_OPTIONS, MintRecord
from common.materialisation.rendering import record_bare_read
from common.materialisation.stores.holder import set_store as set_frame_store
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.service.call_limit import CallDeadline
from common.service.caller import conversation_caller, supplied_caller
from data_mcp.definitions.holder import set_store
from data_mcp.definitions.identity import canonicalize, spec_id_for
from data_mcp.definitions.protocol import StoredDefinition
from data_mcp.frames.fetch import FLOW_PARTY_ROLE_COLUMNS, kind_columns_refusal
from data_mcp.frames.register import MaterialisationOutcome
from data_mcp.frames.series_statistics import SeriesStatisticsSchemaError
from data_mcp.frames.stat_var_list import (
    STAT_VARS_OMITTED_KEY,
    with_stat_var_list,
)
from data_mcp.get_data import mint as get_data_mint
from data_mcp.get_data import tool as get_data_tool
from data_mcp.get_data.admission import (
    BACKGROUND_OUTCOME_KEY,
    Admission,
    background_outcome,
)
from data_mcp.get_data.ledger import HeldMint
from data_mcp.get_data.manifest import Manifest, SeriesStatisticsModel, strip_manifest
from data_mcp.get_data.mint import RootMint
from data_mcp.refusals.refusal import ToolRefusal
from data_mcp.server import _lifespan as data_mcp_lifespan
from data_mcp.server import mcp
from data_mcp.settings import Settings
from data_mcp.upstream import holder as client_holder
from data_mcp.upstream.client import UpstreamClient
from data_mcp.upstream.deadline import (
    DEADLINE_RETRY_AFTER_S,
    DIRECT_CALL_BUDGET,
    EXTERNAL_CALL_BUDGET,
    CallBudget,
    use_call_budget,
)
from data_mcp.upstream.errors import UpstreamError
from data_mcp.upstream.operations import QueuedOperation, ResolvedOperation
from dfo_analysis_engine.vocabulary.place_type import PARTY_KINDS
from dfo_frame_grammar import Frame
from fastmcp import Client
from fastmcp.client.client import CallToolResult
from fastmcp.exceptions import ResourceError
from fastmcp.tools import ToolResult
from testkit.clock import FakeClock
from testkit.net import no_network  # noqa: F401 -- imported for its autouse fixture

from ..support.artifacts import content_version_of, digest_of
from ..support.get_data_tool import (
    _BACKGROUND_META,
    NODES_PATH,
    Handler,
    _as_the_harness,
    _call_get_data,
    _manifest_response,
    _stored_definition,
    _StubStore,
    answering_nodes,
    mint_pair,
    not_held_nodes,
    stub_materialise_and_register,  # noqa: F401 -- imported for its autouse fixture
)
from ..support.upstream_client import _client, _problem_body, _settings

# Store doubles


# Fixtures: a real identity document that reproduces its own spec_id


def _apis_rendering(options: dict[str, Any], dimensions: list[dict[str, Any]]) -> dict[str, Any]:
    """The `rendering` apis records for the mint `options` of a frame whose coverage counts
    `dimensions`: an `enrichment: "default"` request as the columns apis resolves it to
    (dfo-apis `datasets_api.default_enrichment`), the requested ones, the type column of
    each typed role and the party cells when a party role is present, sorted."""
    if options.get("enrichment") != "default":
        return options
    roles = {dimension["label"] for dimension in dimensions} - {"years"}
    typed = roles & {"observationAbout", "financingProvider", "financingRecipient"}
    kinds = KIND_COLUMNS if roles & {"financingProvider", "financingRecipient"} else ()
    columns = sorted({*(options.get("columns") or ()), *(f"{r}_type" for r in typed), *kinds})
    rendering = {
        key: value for key, value in options.items() if key not in ("enrichment", "columns")
    }
    return rendering | ({"columns": columns} if columns else {})


def _manifest_response_with_statistics(
    *, spec_id: str, content_version: str = "cv_1", series_count: int = 1
) -> dict[str, Any]:
    """`_manifest_response`, plus `series_count` and a matching statistics artifact entry."""
    response = _manifest_response(spec_id=spec_id, content_version=content_version)
    response["series_count"] = series_count
    response["artifacts"].append(
        {
            "artifact_digest": "sha256:" + "5" * 64,
            "rendering": {"statistics": "series"},
            "bytes": 200,
            "media_type": "application/vnd.apache.parquet",
            "created_at": "2026-08-11T00:00:00+00:00",
            "tier": "working",
            "url": "/links/should-not-leak-stats",
        }
    )
    return response


# Successful mint


# A mint that crosses apis' own sync budget: 202, then polled to completion

# Shaped like apis' own `op_` + sha256-hex ids (`OperationEnvelope.operation_id`'s
# own pattern constraint) so these tests exercise the real validated shape rather than
# a placeholder a stricter pattern would itself reject.
_OPERATION_ID = "op_" + hashlib.sha256(b"test-operation").hexdigest()
_OPERATION_POLL_PATH = f"/api/datasets/operations/{_OPERATION_ID}"


_HARNESS_CALLER = conversation_caller("principal/conversation")


class _ApisStillMinting(httpx2.AsyncBaseTransport):
    """apis receiving the mint POST, as httpcore reports a written request body to
    the request's trace extension, then answering only once `answer` is set: 200,
    or `declined` apis' 503 decline of a background mint."""

    def __init__(self, spec_id: str, *, declined: bool = False) -> None:
        self.spec_id = spec_id
        self.declined = declined
        self.answer = asyncio.Event()
        self.posts = 0
        self.answered = False

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        if request.url.path == NODES_PATH:
            return not_held_nodes(request)
        assert request.url.path == "/api/datasets", request.url.path
        self.posts += 1
        await _body_written(request)
        await self.answer.wait()
        self.answered = True
        if self.declined:
            return httpx2.Response(
                503,
                content=_problem_body(
                    code="service_unavailable",
                    retryable=True,
                    constraint_id="mint_background_declined",
                ),
                headers={"Retry-After": "1"},
            )
        return httpx2.Response(200, json=_manifest_response(spec_id=self.spec_id))


def _background_mints() -> list[asyncio.Task[Any]]:
    """The background mints running now (`get_data_mint.posted_in_background`)."""
    return [task for task in asyncio.all_tasks() if task.get_name().startswith("background mint")]


async def _background_call(apis: _ApisStillMinting, store: Any, *, answer: bool) -> CallToolResult:
    """One background `get_data` call from the harness against `apis`, answered by
    apis before the server shuts down when `answer`, and left unanswered at shutdown
    otherwise."""
    async with UpstreamClient(settings=_settings(), transport=apis) as upstream:
        client_holder.set_client(upstream)
        with supplied_caller(_HARNESS_CALLER), _as_the_harness():
            async with Client(mcp) as client:
                set_store(store)
                result = await asyncio.wait_for(
                    client.call_tool(
                        "get_data",
                        {"spec_id": apis.spec_id},
                        raise_on_error=False,
                        meta=_BACKGROUND_META,
                    ),
                    timeout=5,
                )
                assert not apis.answered
                (posting,) = _background_mints()
                assert not posting.done()
                if answer:
                    apis.answer.set()
                    await asyncio.wait_for(posting, timeout=5)
        if not answer:
            assert posting.cancelled()
    return result


async def test_a_background_call_answers_posted_once_its_post_is_out_and_keeps_it_open() -> None:
    """The call answers "posted" while apis is still minting; the POST stays open
    until apis answers it, sent once."""
    stored = _stored_definition()
    apis = _ApisStillMinting(stored.spec_id)

    result = await _background_call(apis, _StubStore(stored), answer=True)

    assert result.is_error is False
    assert (result.structured_content or {})[BACKGROUND_OUTCOME_KEY] == "posted"
    assert apis.answered
    assert apis.posts == 1
    assert not _background_mints()


async def test_apis_declining_a_posted_background_mint_is_logged_as_declined(
    caplog: pytest.LogCaptureFixture,
) -> None:
    stored = _stored_definition()
    apis = _ApisStillMinting(stored.spec_id, declined=True)

    with caplog.at_level(logging.INFO, logger="data_mcp.get_data.mint"):
        result = await _background_call(apis, _StubStore(stored), answer=True)

    assert (result.structured_content or {})[BACKGROUND_OUTCOME_KEY] == "posted"
    (line,) = [
        r.getMessage() for r in caplog.records if "background mint answered" in r.getMessage()
    ]
    assert f"spec_id={stored.spec_id}" in line
    assert "caller=" in line
    assert "outcome=declined" in line
    assert "elapsed_s=" in line


async def test_a_background_mint_holds_no_progress_reporter_past_its_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The background mint's task outlives the request, so it is given no `on_poll`,
    which would hold the request's `Context`."""
    given: list[object] = []
    attempt_mint = get_data_mint.attempt_mint

    async def recording(**kwargs: Any) -> ToolResult:
        given.append(kwargs["on_poll"])
        return await attempt_mint(**kwargs)

    monkeypatch.setattr(get_data_tool, "attempt_mint", recording)
    stored = _stored_definition()

    await _background_call(_ApisStillMinting(stored.spec_id), _StubStore(stored), answer=True)

    assert given == [None]


@pytest.mark.parametrize(
    ("structured", "word"),
    [
        ({"spec_id": "s", BACKGROUND_OUTCOME_KEY: "posted"}, "posted"),
        (
            {"code": "service_unavailable", "fix": {"constraint_id": "mint_background_declined"}},
            "declined",
        ),
        ({"code": "service_unavailable", "fix": {}}, "service_unavailable"),
        ({"spec_id": "s"}, "answered"),
        (None, "answered"),
    ],
    ids=["outcome", "declined", "refusal", "frame", "nothing"],
)
def test_a_background_calls_answer_reads_as_one_word(
    structured: dict[str, Any] | None, word: str
) -> None:
    assert background_outcome(structured) == word


class _ApisFirstPostOpen(httpx2.AsyncBaseTransport):
    """apis holding the first mint POST open until `answer` is set, then answering it
    `first`, and answering every later POST 200 after a short hold, long enough for
    every call waiting on it to wake before it ends. Each POST is reported written out
    to the request's trace extension on arrival, as httpcore reports it, except that a
    `first` exception fails the first POST's connection before its body is written."""

    def __init__(self, first: httpx2.Response | Exception) -> None:
        self.first = first
        self.answer = asyncio.Event()
        self.posts = 0

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        self.posts += 1
        first = self.posts == 1
        if not (first and isinstance(self.first, Exception)):
            await _body_written(request)
        if not first:
            await asyncio.sleep(0.05)
            return httpx2.Response(200, json={})
        await self.answer.wait()
        if isinstance(self.first, Exception):
            raise self.first
        return self.first


_REQUEST_BODY = {"input": {"spec_id": "spec"}}

# A deadline under which `DIRECT_CALL_BUDGET`, the default, sends a mint POST.
_DIRECT_DEADLINE_S = 120.0

# A budget whose deadline runs out long before apis answers the open POST.
_SHORT_BUDGET = CallBudget(
    deadline_s=None,
    pre_mint_reserve_s=0.2,
    mint_timeout_s=0.1,
    min_mint_timeout_s=0.1,
    post_mint_reserve_s=0.05,
)


async def _open_post(
    upstream: UpstreamClient, apis: _ApisFirstPostOpen, *, admission: Any = None
) -> asyncio.Task[httpx2.Response | ToolResult]:
    """A `_post_mint` of `_REQUEST_BODY` under the default budget, once apis has its POST."""
    task = asyncio.create_task(
        get_data_mint._post_mint(
            upstream,
            _REQUEST_BODY,
            spec_id="spec",
            settings=_settings(),
            deadline=CallDeadline.after(_DIRECT_DEADLINE_S),
            admission=admission,
        )
    )
    while apis.posts == 0 and not task.done():
        await asyncio.sleep(0.01)
    assert apis.posts == 1, await task
    return task


async def test_a_foreground_mint_out_of_time_on_an_open_post_refuses_without_posting() -> None:
    """A foreground call joined to an open POST of the same request waits up to its own
    deadline. When that runs out first it refuses `mint_rejoinable`, retryable, and
    sends nothing, so apis never runs the mint twice. The open POST answers its caller."""
    apis = _ApisFirstPostOpen(httpx2.Response(200, json={}))

    async with UpstreamClient(settings=_settings(), transport=apis) as upstream:
        async with asyncio.timeout(5):
            open_post = await _open_post(upstream, apis)
            with use_call_budget(_SHORT_BUDGET):
                joined = await get_data_mint._post_mint(
                    upstream,
                    _REQUEST_BODY,
                    spec_id="spec",
                    settings=_settings(),
                    deadline=CallDeadline.after(0.3),
                )
            assert apis.posts == 1
            apis.answer.set()
            answered = await open_post

    assert isinstance(joined, ToolResult)
    refusal = joined.structured_content or {}
    assert refusal["code"] == "service_unavailable"
    assert refusal["retry_mode"] == "retry_after_delay"
    assert refusal["fix"]["spec_id"] == "spec"
    assert refusal["fix"]["waited_s"] >= 0.0
    assert "elapsed_s" not in refusal["fix"]
    assert isinstance(answered, httpx2.Response)
    assert apis.posts == 1
    assert not get_data_mint._open_mint_posts


class _AnsweringApis(httpx2.AsyncBaseTransport):
    """apis answering 200 to the one POST it gets."""

    def __init__(self) -> None:
        self.posts = 0

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        self.posts += 1
        await _body_written(request)
        return httpx2.Response(200, json={})


async def test_a_mint_admitted_at_the_last_instant_of_its_wait_is_sent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The slot wait is sized to leave the POST its minimum. The slot frees at the
    wait's last instant and the scheduler overshoots it by 0.3 s, which the sizing's
    margin absorbs, so `_send_mint` sends the POST instead of refusing it as short."""
    clock = FakeClock()
    budget = EXTERNAL_CALL_BUDGET
    deadline = CallDeadline(expires_at=budget.deadline_s or 0.0, clock=clock)
    held = HeldMint(request_key="k", started_at=0.0, answer_by=100.0, expires_at=130.0)
    # Leave the call with only a little more than the minimum when the wait starts.
    clock.now = deadline.expires_at - budget.post_mint_reserve_s - budget.min_mint_timeout_s - 2.0

    async def admit_at_the_last_instant(**kwargs: Any) -> HeldMint:
        clock.now += kwargs["wait_s"] + 0.3
        return held

    monkeypatch.setattr(get_data_mint._mint_ledger, "admit_within", admit_at_the_last_instant)
    apis = _AnsweringApis()

    async with UpstreamClient(settings=_settings(), transport=apis) as upstream:
        with use_call_budget(budget):
            admitted = await get_data_mint._admit_external_mint(
                request_key="k",
                spec_id="spec",
                settings=_settings(),
                deadline=deadline,
                slot_wait_ends=clock.now + get_data_mint._MINT_SLOT_WAIT_S,
            )
            assert admitted is held
            sent = await get_data_mint._send_mint(
                upstream,
                _REQUEST_BODY,
                held=held,
                spec_id="spec",
                deadline=deadline,
                admission=None,
                written=get_data_mint._WrittenOut(on_sent=None, held=held, clock=clock),
            )

    assert isinstance(sent, httpx2.Response)
    assert apis.posts == 1


async def test_a_foreground_mint_joined_to_an_open_post_raises_its_failure() -> None:
    """A failure of the open POST reaches the call that joined it, which posts nothing."""
    apis = _ApisFirstPostOpen(
        httpx2.Response(404, content=_problem_body(code="spec_not_found", retryable=False))
    )

    async with UpstreamClient(settings=_settings(), transport=apis) as upstream:
        async with asyncio.timeout(5):
            open_post = await _open_post(upstream, apis)
            joined = asyncio.ensure_future(
                get_data_mint._post_mint(
                    upstream,
                    _REQUEST_BODY,
                    spec_id="spec",
                    settings=_settings(),
                    deadline=CallDeadline.after(_DIRECT_DEADLINE_S),
                )
            )
            await asyncio.sleep(0.05)
            apis.answer.set()
            with pytest.raises(UpstreamError) as from_open:
                await open_post
            with pytest.raises(UpstreamError) as from_joined:
                await joined

    assert from_joined.value.code == from_open.value.code == "spec_not_found"
    assert apis.posts == 1
    assert not get_data_mint._open_mint_posts


async def test_a_foreground_mint_joined_to_a_post_whose_caller_went_away_takes_its_answer() -> None:
    """The POST outlives the call that sent it while another call waits on it, so the
    joined call takes apis' answer and nothing is posted twice."""
    apis = _ApisFirstPostOpen(httpx2.Response(200, json={}))

    async with UpstreamClient(settings=_settings(), transport=apis) as upstream:
        async with asyncio.timeout(5):
            open_post = await _open_post(upstream, apis)
            joined = asyncio.ensure_future(
                get_data_mint._post_mint(
                    upstream,
                    _REQUEST_BODY,
                    spec_id="spec",
                    settings=_settings(),
                    deadline=CallDeadline.after(_DIRECT_DEADLINE_S),
                )
            )
            await asyncio.sleep(0.05)
            open_post.cancel()
            await asyncio.sleep(0.05)
            apis.answer.set()
            answered = await joined

    assert open_post.cancelled()
    assert isinstance(answered, httpx2.Response)
    assert answered.status_code == 200
    assert apis.posts == 1
    assert not get_data_mint._open_mint_posts


class _ApisAnswersAfter(httpx2.AsyncBaseTransport):
    """apis answering 200 to each mint POST `answer_s` after its body is written out,
    `write_after_s` after the POST opens, recording each POST closed before it
    answered."""

    def __init__(self, answer_s: float, *, write_after_s: float = 0.0) -> None:
        self.answer_s = answer_s
        self.write_after_s = write_after_s
        self.posts = 0
        self.closed = 0

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        self.posts += 1
        await asyncio.sleep(self.write_after_s)
        await _body_written(request)
        try:
            await asyncio.sleep(self.answer_s)
        except asyncio.CancelledError:
            self.closed += 1
            raise
        return httpx2.Response(200, json={})


# A budget whose POST may run 5 s, far past the 0.4 s a starter has left.
_LONG_POST_BUDGET = CallBudget(
    deadline_s=None,
    pre_mint_reserve_s=0.3,
    mint_timeout_s=5.0,
    min_mint_timeout_s=0.1,
    post_mint_reserve_s=0.1,
)


def _post_mint_within(
    upstream: UpstreamClient, seconds: float, *, body: Mapping[str, Any] = _REQUEST_BODY
) -> asyncio.Task[httpx2.Response | ToolResult]:
    """A `_post_mint` of `body` under `_LONG_POST_BUDGET` with `seconds` left."""
    with use_call_budget(_LONG_POST_BUDGET):
        return asyncio.create_task(
            get_data_mint._post_mint(
                upstream,
                body,
                spec_id="spec",
                settings=_settings(),
                deadline=CallDeadline.after(seconds),
            )
        )


@pytest.mark.parametrize("write", ["before_the_senders_deadline", "after_it"])
async def test_a_joined_mint_with_time_left_takes_the_answer_after_the_senders_deadline(
    write: str,
) -> None:
    """The call that sent the POST refuses at its own deadline, while the call that
    joined it, with time left, takes apis' answer that arrives after. The POST is still
    open when the sender leaves, whether or not its body was written yet, so the sender
    is told a short wait, and a repeat it sends at once joins the POST."""
    apis = _ApisAnswersAfter(
        0.6, write_after_s=0.0 if write == "before_the_senders_deadline" else 0.6
    )

    async with UpstreamClient(settings=_settings(), transport=apis) as upstream:
        async with asyncio.timeout(5):
            sender = _post_mint_within(upstream, 0.4)
            while apis.posts == 0:
                await asyncio.sleep(0.01)
            joined = _post_mint_within(upstream, 5.0)
            refused = await sender
            repeat = _post_mint_within(upstream, 5.0)
            answered, repeated = await asyncio.gather(joined, repeat)

    assert isinstance(refused, ToolResult)
    refusal = refused.structured_content or {}
    assert refusal["code"] == "service_unavailable"
    assert refusal["retry_after_s"] == DEADLINE_RETRY_AFTER_S
    assert "waited_s" in refusal["fix"]
    assert "elapsed_s" not in refusal["fix"]
    for response in (answered, repeated):
        assert isinstance(response, httpx2.Response), response
        assert response.status_code == 200
    assert apis.posts == 1
    assert apis.closed == 0
    assert not get_data_mint._open_mint_posts


async def test_a_joiner_that_closes_a_written_post_refuses_for_its_ledger_window() -> None:
    """The last call waiting on a written POST closes it when it stops waiting, and the
    ledger then holds the request for its window. That call is told the window, as a
    sender that closes its own POST is, and a repeat sent at once is refused for it."""
    apis = _ApisAnswersAfter(3.0)

    async with UpstreamClient(settings=_settings(), transport=apis) as upstream:
        async with asyncio.timeout(5):
            sender = _post_mint_within(upstream, 0.4)
            while apis.posts == 0:
                await asyncio.sleep(0.01)
            joined = _post_mint_within(upstream, 0.8)
            await sender
            closed = await joined
            repeat = await _post_mint_within(upstream, 5.0)

    assert isinstance(closed, ToolResult) and isinstance(repeat, ToolResult)
    refusal = closed.structured_content or {}
    repeated = repeat.structured_content or {}
    assert refusal["code"] == repeated["code"] == "service_unavailable"
    assert "elapsed_s" in refusal["fix"]
    assert abs(refusal["retry_after_s"] - repeated["retry_after_s"]) < 1.0
    assert apis.closed == 1


class _ApisAnswersOnRelease(httpx2.AsyncBaseTransport):
    """apis answering 200 to the mint POST once `release` is set, after its body is
    written out."""

    def __init__(self) -> None:
        self.release = asyncio.Event()
        self.posts = 0

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        self.posts += 1
        await _body_written(request)
        await self.release.wait()
        return httpx2.Response(200, json={})


async def test_a_joiner_takes_the_answer_of_a_post_that_ended_before_its_done_callback_ran(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A joiner that stops waiting once the POST's task has ended, before the task's
    done callback (`_post_ended`) has run, takes apis' answer, as the sender does. The
    test holds the callback until both calls have returned, so the joiner always meets
    that order."""
    held_callbacks: list[Callable[[], None]] = []
    post_ended = get_data_mint._post_ended

    def hold(task: asyncio.Task[Any], **kwargs: Any) -> None:
        held_callbacks.append(functools.partial(post_ended, task, **kwargs))

    monkeypatch.setattr(get_data_mint, "_post_ended", hold)
    apis = _ApisAnswersOnRelease()

    async with UpstreamClient(settings=_settings(), transport=apis) as upstream:
        async with asyncio.timeout(5):
            sender = _post_mint_within(upstream, 0.6)
            while apis.posts == 0:
                await asyncio.sleep(0.01)
            joined = _post_mint_within(upstream, 0.6)
            while not any(post.waiting == 2 for post in get_data_mint._open_mint_posts.values()):
                await asyncio.sleep(0.01)
            apis.release.set()
            results = await asyncio.gather(sender, joined)
            assert len(held_callbacks) == 1
            held_callbacks[0]()

    for result in results:
        assert isinstance(result, httpx2.Response), result
        assert result.status_code == 200
    assert apis.posts == 1
    assert not get_data_mint._open_mint_posts


class _ApisCutAfterTheWrite(httpx2.AsyncBaseTransport):
    """apis whose connection breaks once the mint POST's body is written out."""

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        await _body_written(request)
        raise httpx2.ReadError("connection broke before the answer")


@pytest.mark.parametrize("how", ["left", "cut"])
async def test_an_unanswered_post_past_its_ledger_window_is_told_the_short_wait(
    how: str,
) -> None:
    """A call that leaves a written POST (`left`), or whose written POST broke (`cut`),
    after its ledger slot's window ended is told `DEADLINE_RETRY_AFTER_S`, the least
    wait any unanswered mint names, since the ledger's window for the request has ended."""
    clock = FakeClock()
    deadline = CallDeadline(expires_at=60.0, clock=clock)
    held = HeldMint(request_key="k", started_at=0.0, answer_by=50.0, expires_at=-30.0)
    written = get_data_mint._WrittenOut(on_sent=None, held=held, clock=clock)
    if how == "left":
        written.mark()
        closed = asyncio.create_task(asyncio.sleep(60, httpx2.Response(200)))
        closed.cancel()
        await asyncio.wait({closed})
        post = get_data_mint._OpenPost(
            task=closed,
            written=written,
            held=held,
            started_at=0.0,
            waits_out_sync_mint=False,
        )
        refusal = post.left_unanswered(spec_id="spec", waited_s=1.0, now=clock.now)
    else:
        async with UpstreamClient(
            settings=_settings(), transport=_ApisCutAfterTheWrite()
        ) as upstream:
            refusal = await get_data_mint._send_mint(
                upstream,
                _REQUEST_BODY,
                held=held,
                spec_id="spec",
                deadline=deadline,
                admission=None,
                written=written,
            )

    assert isinstance(refusal, ToolRefusal)
    assert "elapsed_s" in (refusal.fix or {})
    assert refusal.retry_after_s == DEADLINE_RETRY_AFTER_S


async def test_the_shutdown_closes_every_open_post_before_the_client_closes() -> None:
    """At shutdown data-mcp's lifespan closes a background POST a foreground call
    joined, which kept it open past its background caller, so no POST is left running
    when the upstream client closes. The foreground call refuses, retryable."""
    apis = _ApisAnswersAfter(5.0)

    async with UpstreamClient(settings=_settings(), transport=apis) as upstream:

        async def background(on_sent: Callable[[], None]) -> ToolResult:
            result = await get_data_mint._post_mint(
                upstream,
                _REQUEST_BODY,
                spec_id="spec",
                settings=_settings(),
                deadline=CallDeadline.after(60.0),
                admission="background",
                on_sent=on_sent,
            )
            assert isinstance(result, ToolResult)
            return result

        async with asyncio.timeout(5):
            async with data_mcp_lifespan(mcp):
                await get_data_mint.posted_in_background(background, spec_id="spec")
                foreground = asyncio.create_task(
                    get_data_mint._post_mint(
                        upstream,
                        _REQUEST_BODY,
                        spec_id="spec",
                        settings=_settings(),
                        deadline=CallDeadline.after(60.0),
                    )
                )
                while not any(
                    post.waiting == 2 for post in get_data_mint._open_mint_posts.values()
                ):
                    await asyncio.sleep(0.01)
            assert not get_data_mint._open_mint_posts
            closed_before_the_client = apis.closed
            refused = await foreground

    assert closed_before_the_client == 1
    assert isinstance(refused, ToolResult)
    assert (refused.structured_content or {})["code"] == "service_unavailable"


@pytest.mark.parametrize("waiting", ["joined", "queued"])
async def test_the_shutdown_leaves_no_call_to_post_after_it(waiting: str) -> None:
    """At shutdown data-mcp's lifespan closes a POST whose body was not yet written out,
    which frees its ledger slot. The calls it wakes send nothing after the drain: a
    call joined to that POST (`joined`) and one queued for the slot it held (`queued`)
    each refuse `mint_not_sent`, retryable, as its sender does."""
    apis = _ApisAnswersAfter(5.0, write_after_s=5.0)

    async with UpstreamClient(settings=_settings(), transport=apis) as upstream:
        async with asyncio.timeout(5):
            async with data_mcp_lifespan(mcp):
                sender = _post_mint_within(upstream, 5.0)
                while apis.posts == 0:
                    await asyncio.sleep(0.01)
                if waiting == "joined":
                    other = _post_mint_within(upstream, 5.0)
                    while not any(
                        post.waiting == 2 for post in get_data_mint._open_mint_posts.values()
                    ):
                        await asyncio.sleep(0.01)
                else:
                    other = _post_mint_within(upstream, 5.0, body={"input": {"spec_id": "other"}})
                    while not get_data_mint._mint_ledger._queue:
                        await asyncio.sleep(0.01)
            await asyncio.wait({sender, other}, timeout=0.5)
            posts_after_the_drain = apis.posts
            # A call that posted again waits on that POST: end it.
            other.cancel()
            ended = await asyncio.gather(sender, other, return_exceptions=True)

    assert posts_after_the_drain == 1
    for result in ended:
        assert isinstance(result, ToolResult), result
        refusal = result.structured_content or {}
        assert refusal["code"] == "service_unavailable"
        assert refusal["retry_mode"] == "retry_after_delay"
        assert "elapsed_s" not in refusal["fix"]
    assert not get_data_mint._open_mint_posts
    assert not get_data_mint._mint_ledger._held


async def test_a_call_after_the_shutdown_posts_nothing_until_the_lifespan_starts_again() -> None:
    """A call that reaches `_post_mint` after data-mcp's lifespan has shut down, before
    the next one starts, sends no POST, since the upstream client closes after the
    drain: it refuses `mint_not_sent`, retryable. Once the lifespan starts again, calls
    post."""
    apis = _ApisAnswersAfter(0.0)

    async with UpstreamClient(settings=_settings(), transport=apis) as upstream:
        async with asyncio.timeout(5):
            async with data_mcp_lifespan(mcp):
                pass
            refused = await _post_mint_within(upstream, 5.0)
            posts_after_the_drain = apis.posts
            async with data_mcp_lifespan(mcp):
                answered = await _post_mint_within(upstream, 5.0)

    assert posts_after_the_drain == 0
    assert isinstance(refused, ToolResult)
    refusal = refused.structured_content or {}
    assert refusal["code"] == "service_unavailable"
    assert refusal["retry_mode"] == "retry_after_delay"
    assert "elapsed_s" not in refusal["fix"]
    assert isinstance(answered, httpx2.Response)
    assert answered.status_code == 200
    assert apis.posts == 1


async def test_a_background_call_whose_mint_the_drain_closes_unwritten_refuses_not_sent() -> None:
    """data-mcp's lifespan cancels a background mint whose POST was not yet written out,
    while its caller waits in `posted_in_background` and nothing cancels the caller. The
    caller refuses `mint_not_sent`, retryable, as a call made after the drain does."""
    mint_started = asyncio.Event()

    async def unwritten(on_sent: Callable[[], None]) -> ToolResult:
        del on_sent
        mint_started.set()
        await asyncio.Event().wait()
        raise AssertionError("the drain cancels the mint before it answers")

    async with data_mcp_lifespan(mcp):
        caller = asyncio.create_task(get_data_mint.posted_in_background(unwritten, spec_id="spec"))
        await mint_started.wait()
    (ended,) = await asyncio.gather(caller, return_exceptions=True)

    assert isinstance(ended, ToolResult), ended
    refusal = ended.structured_content or {}
    assert refusal["code"] == "service_unavailable"
    assert refusal["retry_mode"] == "retry_after_delay"
    assert "elapsed_s" not in refusal["fix"]


class _ApisUnwindsWhenClosed(httpx2.AsyncBaseTransport):
    """apis holding each mint POST open before its body is written out. A POST closed
    under it sets `unwinding` and ends only once `unwind` is set, however often it is
    cancelled meanwhile."""

    def __init__(self) -> None:
        self.posts = 0
        self.posted = asyncio.Event()
        self.unwinding = asyncio.Event()
        self.unwind = asyncio.Event()

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        del request
        self.posts += 1
        self.posted.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.unwinding.set()
            while not self.unwind.is_set():
                with contextlib.suppress(asyncio.CancelledError):
                    await self.unwind.wait()
            raise
        raise AssertionError("the POST is held until it is closed")


@pytest.mark.parametrize("late", ["background", "foreground"])
async def test_a_call_made_while_the_shutdown_unwinds_a_post_neither_joins_it_nor_posts(
    monkeypatch: pytest.MonkeyPatch, late: str
) -> None:
    """data-mcp's shutdown closes a background mint whose POST is not yet written out,
    and the POST takes a while to unwind. A call of the same request made meanwhile
    refuses `mint_not_sent`, retryable, at once: a background call does not answer
    `joined` and a foreground call does not wait on the closing POST, and neither
    posts."""
    apis = _ApisUnwindsWhenClosed()
    joined = asyncio.Event()
    joined_outcome = get_data_mint._joined_outcome

    async def joining(*args: Any, **kwargs: Any) -> Any:
        joined.set()
        apis.unwind.set()
        return await joined_outcome(*args, **kwargs)

    monkeypatch.setattr(get_data_mint, "_joined_outcome", joining)
    answered: list[tuple[ToolResult | httpx2.Response, bool]] = []

    async with UpstreamClient(settings=_settings(), transport=apis) as upstream:

        def call(*, admission: Admission, on_sent: Callable[[], None] | None = None) -> Any:
            return get_data_mint._post_mint(
                upstream,
                _REQUEST_BODY,
                spec_id="spec",
                settings=_settings(),
                deadline=CallDeadline.after(_DIRECT_DEADLINE_S),
                admission=admission,
                on_sent=on_sent,
            )

        def background(on_sent: Callable[[], None]) -> Any:
            return call(admission="background", on_sent=on_sent)

        async def made_while_unwinding() -> None:
            await apis.unwinding.wait()
            if late == "background":
                answer = await get_data_mint.posted_in_background(background, spec_id="spec")
            else:
                answer = await call(admission=None)
            answered.append((answer, apis.unwind.is_set()))
            apis.unwind.set()

        async with data_mcp_lifespan(mcp):
            first = asyncio.create_task(
                get_data_mint.posted_in_background(background, spec_id="spec")
            )
            await apis.posted.wait()
            second = asyncio.create_task(made_while_unwinding())
        await asyncio.gather(first, second)

    ((answer, unwound_before),) = answered
    assert isinstance(answer, ToolResult), answer
    refusal = answer.structured_content or {}
    assert refusal.get("code") == "service_unavailable", refusal
    assert refusal["retry_mode"] == "retry_after_delay"
    assert "elapsed_s" not in refusal["fix"]
    assert (joined.is_set(), unwound_before) == (False, False)
    assert apis.posts == 1


@pytest.mark.parametrize("how", ["deadline", "cancelled"])
async def test_a_post_no_call_waits_on_is_closed_when_its_sender_stops_waiting(how: str) -> None:
    """A POST outlives its sender only while another call waits on it. Alone, it is
    closed at the sender's deadline or cancellation, long before its own bound."""
    apis = _ApisAnswersAfter(_LONG_POST_BUDGET.mint_timeout_s)

    async with UpstreamClient(settings=_settings(), transport=apis) as upstream:
        async with asyncio.timeout(2):
            sender = _post_mint_within(upstream, 0.4 if how == "deadline" else 5.0)
            while apis.posts == 0:
                await asyncio.sleep(0.01)
            if how == "cancelled":
                sender.cancel()
            ended = await asyncio.gather(sender, return_exceptions=True)
            closed_when_sender_ended = apis.closed

    if how == "deadline":
        assert isinstance(ended[0], ToolResult)
        assert (ended[0].structured_content or {})["code"] == "service_unavailable"
    else:
        assert isinstance(ended[0], asyncio.CancelledError)
    assert closed_when_sender_ended == 1
    assert not get_data_mint._open_mint_posts


@pytest.mark.parametrize("joiners", [1, 3])
async def test_foreground_mints_joined_to_a_background_post_never_written_out_post_once(
    joiners: int,
) -> None:
    """A background POST whose connection failed before its body went out started
    nothing in apis. The foreground calls that joined it wake together, and exactly one
    posts its own request: the others join that POST and take apis' answer to it."""
    apis = _ApisFirstPostOpen(httpx2.ConnectError("refused"))

    async with UpstreamClient(settings=_settings(), transport=apis) as upstream:
        async with asyncio.timeout(5):
            open_post = await _open_post(upstream, apis, admission="background")
            foreground = [
                asyncio.ensure_future(
                    get_data_mint._post_mint(
                        upstream,
                        _REQUEST_BODY,
                        spec_id="spec",
                        settings=_settings(),
                        deadline=CallDeadline.after(_DIRECT_DEADLINE_S),
                    )
                )
                for _ in range(joiners)
            ]
            await asyncio.sleep(0.05)
            assert apis.posts == 1
            apis.answer.set()
            unsent = await open_post
            posted = await asyncio.gather(*foreground)

    assert isinstance(unsent, ToolResult)
    assert (unsent.structured_content or {})["code"] == "service_unavailable"
    assert len(posted) == joiners
    assert all(isinstance(each, httpx2.Response) and each.status_code == 200 for each in posted)
    assert apis.posts == 2
    assert not get_data_mint._open_mint_posts


async def test_a_foreground_mint_joined_to_a_declined_background_post_posts_its_own() -> None:
    """apis ran nothing for a background POST it declined, so the foreground call that
    joined it posts its own request once that POST has ended."""
    apis = _ApisFirstPostOpen(
        httpx2.Response(
            503,
            content=_problem_body(
                code="service_unavailable",
                retryable=True,
                constraint_id="mint_background_declined",
            ),
            headers={"Retry-After": "1"},
        )
    )

    async with UpstreamClient(settings=_settings(), transport=apis) as upstream:
        async with asyncio.timeout(5):
            open_post = await _open_post(upstream, apis, admission="background")
            joined = asyncio.ensure_future(
                get_data_mint._post_mint(
                    upstream,
                    _REQUEST_BODY,
                    spec_id="spec",
                    settings=_settings(),
                    deadline=CallDeadline.after(_DIRECT_DEADLINE_S),
                )
            )
            await asyncio.sleep(0.05)
            assert apis.posts == 1
            apis.answer.set()
            with pytest.raises(UpstreamError):
                await open_post
            posted = await joined

    assert isinstance(posted, httpx2.Response)
    assert posted.status_code == 200
    assert apis.posts == 2
    assert not get_data_mint._open_mint_posts


def _post_mint_as(
    upstream: UpstreamClient, *, outside: bool, admission: Admission = None
) -> asyncio.Task[httpx2.Response | ToolResult]:
    """A `_post_mint` of `_REQUEST_BODY` from an outside caller, under
    `EXTERNAL_CALL_BUDGET`, or from the harness, under the default budget, in the
    foreground or with `admission`."""
    budget = EXTERNAL_CALL_BUDGET if outside else DIRECT_CALL_BUDGET
    with use_call_budget(budget):
        return asyncio.create_task(
            get_data_mint._post_mint(
                upstream,
                _REQUEST_BODY,
                spec_id="spec",
                settings=_settings(),
                deadline=CallDeadline.after(budget.deadline_s or _DIRECT_DEADLINE_S),
                admission=admission,
            )
        )


@pytest.mark.parametrize(
    ("open_outside", "joiner", "joins"),
    [
        (True, "harness", False),
        (True, "background", True),
        (True, "outside", True),
        (False, "harness", True),
        (False, "background", True),
        (False, "outside", True),
    ],
    ids=[
        "harness_beside_outside",
        "background_beside_outside",
        "outside_beside_outside",
        "harness_beside_harness",
        "background_beside_harness",
        "outside_beside_harness",
    ],
)
async def test_a_mint_joins_an_open_post_of_its_request_unless_a_harness_call_meets_an_outside_post(
    open_outside: bool, joiner: str, joins: bool
) -> None:
    """A foreground harness call for the request an outside POST is minting sends its
    own POST, so it never takes the 503 the outside POST ends in. Two calls of one class
    share one POST, an outside call joins a harness POST, and a background harness call
    joins either and answers `joined`."""
    apis = _ApisFirstPostOpen(
        httpx2.Response(503, content=_problem_body(code="service_unavailable", retryable=True))
    )

    async with UpstreamClient(settings=_settings(), transport=apis) as upstream:
        async with asyncio.timeout(5):
            open_post = _post_mint_as(upstream, outside=open_outside)
            while apis.posts == 0:
                await asyncio.sleep(0.01)
            joining = _post_mint_as(
                upstream,
                outside=joiner == "outside",
                admission="background" if joiner == "background" else None,
            )
            await asyncio.sleep(0.05)
            posts_while_open = apis.posts
            apis.answer.set()
            ended = await asyncio.gather(open_post, joining, return_exceptions=True)

    assert isinstance(ended[0], UpstreamError)
    assert ended[0].status == 503
    assert posts_while_open == (1 if joins else 2)
    if joiner == "background":
        assert isinstance(ended[1], ToolResult)
        assert (ended[1].structured_content or {})[BACKGROUND_OUTCOME_KEY] == "joined"
    elif joins:
        assert isinstance(ended[1], UpstreamError)
        assert ended[1].status == 503
    else:
        assert isinstance(ended[1], httpx2.Response)
        assert ended[1].status_code == 200
    assert not get_data_mint._open_mint_posts


async def test_shutdown_closes_a_background_post_apis_has_not_answered() -> None:
    stored = _stored_definition()
    apis = _ApisStillMinting(stored.spec_id)

    await _background_call(apis, _StubStore(stored), answer=False)

    assert not apis.answered
    assert not _background_mints()


async def test_a_202_hands_the_poll_the_calls_own_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The poll reads the same deadline the mint POST ran under, so a POST that ran
    long leaves the poll correspondingly less, never a fresh budget."""
    captured: dict[str, object] = {}

    async def _fake_resolve_operation_response(
        *,
        client: object,
        submit_payload: object,
        deadline: CallDeadline,
        poll_interval_s: float,
        on_poll: object = None,
        raise_upstream_error: bool = False,
    ) -> object:
        captured["deadline"] = deadline
        return ResolvedOperation(
            manifest_payload={"content_version": "cv_1", "definition": {"spec_id": "spec_x"}},
            operation_id=_OPERATION_ID,
            poll_attempts=0,
            elapsed_s=0.0,
        )

    monkeypatch.setattr(
        get_data_mint, "resolve_operation_response", _fake_resolve_operation_response
    )
    response = httpx2.Response(
        202,
        json={"operation": {"operation_id": _OPERATION_ID, "status": "pending"}},
    )
    deadline = CallDeadline.after(40.0)

    result = await get_data_mint._mint_payload_or_refusal(
        response, client=object(), settings=Settings(), deadline=deadline
    )

    assert not isinstance(result, ToolResult)
    assert captured["deadline"] is deadline


# Definition store refusals


# Registry fallback on a store miss


# Mint upstream failure


async def _body_written(request: httpx2.Request) -> None:
    """Report `request`'s body written out to its trace extension, as httpcore does
    before a read can time out or break."""
    await _body_write_events(request, "started", "complete")


async def _body_write_events(request: httpx2.Request, *stages: str) -> None:
    """Report each of `stages` of `request`'s body write (`started`, `complete`) to its
    trace extension, as httpcore does."""
    trace = request.extensions.get("trace")
    if trace is not None:
        for stage in stages:
            await trace(f"http11.send_request_body.{stage}", {"request": request})


async def test_mint_transport_failure_becomes_a_refusal() -> None:
    stored = _stored_definition()

    def handler(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("boom", request=request)

    result = await _call_get_data(handler, _StubStore(stored), {"spec_id": stored.spec_id})

    assert result.is_error is True
    assert result.structured_content is not None
    assert result.structured_content["retry_mode"] == "retry_after_delay"


# Resolve upstream failure -- `resolve_entities` deliberately lets `UpstreamError`
# propagate uncaught (see its own docstring); these prove `get_data` itself catches it
# rather than letting it escape as a bare exception with none of this module's refusal
# fields.


# Entity resolution outcomes, each with role present


# Partial region membership


# dcid passthrough: how a caller answers this tool's own `entity_ambiguous` refusal


# Duplicate dcid dedup


# Dropped-role notes


# Re-mint identity


# Re-mint persistence: the new definition has to be readable by a later `get_data` call


def _stat_var_entries(count: int) -> list[dict[str, Any]]:
    """`count` `trace.resolved_stat_vars` entries shaped as apis writes them."""
    prefix = "dcid:Amount_FinancialFlow_Gross_Disbursement_CRSTypeOfFlow10_CRSPurposeCode"
    return [
        {
            "ref": f"{prefix}{index:05d}_Nominal",
            "roles": ["financingProvider", "financingRecipient"],
            "observation_count": index % 2,
        }
        for index in range(count)
    ]


async def test_a_snapshot_listing_other_stat_vars_than_the_result_left_out_is_refused() -> None:
    result = {
        "definition": {"spec_id": "spec_" + "a" * 32},
        "content_version": "cv_1",
        "trace": {},
        STAT_VARS_OMITTED_KEY: 300,
    }

    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json={"trace": {"resolved_stat_vars": _stat_var_entries(299)}})

    async with _client(answering_nodes(handler)) as upstream:
        client_holder.set_client(upstream)
        with pytest.raises(ResourceError):
            await with_stat_var_list(result)


# Content blocks on a successful mint


# No artifact URL leaks


# Unusable mint responses


# Region resolved with no confirmed members


# Local argument validation: every input cap


@pytest.mark.parametrize("spec_id", ["not-a-spec-id", "spec_short"])
async def test_a_malformed_spec_id_is_rejected_locally(spec_id: str) -> None:
    async with Client(mcp) as client:
        result = await client.call_tool("get_data", {"spec_id": spec_id}, raise_on_error=False)

    assert result.is_error is True


# The mint input: the spec_id and its stored definition.


def _described_identity_doc(
    *,
    entities: dict[str, list[str]] | None = None,
    window: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "identity_version": "spec1",
        "shape": {
            "kind": "statvar_schema",
            "population_type": "Person",
            "measured_property": "count",
            "stat_type": "measuredValue",
        },
        "entities": entities if entities is not None else {"observationAbout": ["country/GTM"]},
        "requested_window": window if window is not None else {"kind": "range", "start_year": 2010},
        "slots": [{"property": "gender", "binding": {"state": "unbound"}}],
    }


def _described_stored_definition(**identity_kwargs: Any) -> StoredDefinition:
    canonical_bytes = canonicalize(_described_identity_doc(**identity_kwargs))
    return StoredDefinition(
        spec_id=spec_id_for(canonical_bytes), schema_version=1, canonical_bytes=canonical_bytes
    )


async def test_a_member_list_is_refused_before_any_call() -> None:
    """apis resolves a family's members itself and takes no list."""

    def handler(request: httpx2.Request) -> httpx2.Response:
        raise AssertionError("a refused argument must not reach dfo-apis")

    result = await _call_get_data(
        handler,
        _StubStore(_described_stored_definition()),
        {
            "spec_id": "spec_" + "a" * 32,
            "resolved_stat_var_dcids": ["Count_Person"],
        },
    )

    assert result.is_error is True


# End-to-end materialisation: a real `get_data` call, through the real
# `materialise_and_register`, registers a real frame in the shared store.


def _serve_canonical_frames(
    monkeypatch: pytest.MonkeyPatch, bytes_by_cv: Mapping[str, bytes]
) -> None:
    """Answer the canonical-frame lookup of each `content_version` in `bytes_by_cv`
    as the snapshot route would list those bytes."""

    async def locate(ref: FrameRef, **_: Any) -> tuple[str, str]:
        data = bytes_by_cv[ref.content_version]
        return digest_of(data), f"https://apis.test/{ref.content_version}"

    monkeypatch.setattr("data_mcp.frames.register._locate_canonical_frame", locate)


# Per-series statistics: fetched, rendered, and degraded


class _DumpFails:
    """A node whose dump raises, standing for a fault in get_data's own code."""

    def model_dump(self, **_kwargs: Any) -> dict[str, Any]:
        raise ValueError("a bug outside parsing")


async def _invalid_answer(_dcids: Any) -> Any:
    raise ValueError("the nodes route answered 'x' for a request for 'country/KEN'")


async def _dump_fails(_dcids: Any) -> Any:
    return {"country/KEN": _DumpFails()}


@pytest.mark.parametrize(
    ("describe", "levels"),
    [
        pytest.param(_invalid_answer, [logging.WARNING], id="invalid answer"),
        pytest.param(_dump_fails, [logging.ERROR, logging.WARNING], id="bug outside parsing"),
    ],
)
async def test_a_label_read_fault_is_a_warning_only_when_the_answer_was_invalid(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    describe: Any,
    levels: list[int],
) -> None:
    """An answer the nodes route got wrong reads as an upstream failure, one warning. A
    `ValueError` from get_data's own code is a bug, logged as an error with its traceback.
    Either way the cell keeps its value."""
    monkeypatch.setattr(get_data_mint.node_lookup, "describe_nodes", describe)
    point = {"value": 1000.0, "period": "2015"}
    series = SeriesStatisticsModel.model_validate(
        {
            "stat_var": "dcid:MalariaGrantDisbursements",
            "entities": [{"role": "recipient", "ref": "country/KEN"}],
            "facet": {"unit": "USD"},
            "observations": 1,
            **dict.fromkeys(("first", "latest", "minimum", "maximum"), point),
        }
    )

    with caplog.at_level(logging.WARNING, logger="common.reading.breakdown_labels"):
        labels = await get_data_mint._fetch_cell_labels([series], deadline=CallDeadline.after(10.0))

    assert labels.labels == {}
    assert [record.levelno for record in caplog.records] == levels


# The call deadline: every step takes its bound from what remains of one deadline


# The external call budget


_SPARE_SLOT_KEY = "spare-slot-"


@pytest.fixture(params=[1, 2], ids=["one_slot", "two_slots"])
def mint_slots(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> int:
    """Outside mint slots per process. With two, one slot is held for good by a mint
    that no answer or window end will free, so a test sees the one slot the first
    call to use it competes for, and the ledger counts both."""
    slots: int = request.param
    monkeypatch.setenv("EXTERNAL_MINT_CONCURRENCY", str(slots))
    get_data_mint._mint_ledger._held.extend(
        HeldMint(
            request_key=f"{_SPARE_SLOT_KEY}{index}",
            started_at=0.0,
            answer_by=0.0,
            expires_at=1e12,
            post_ended=True,
        )
        for index in range(slots - 1)
    )
    return slots


def _real_holds() -> list[HeldMint]:
    """The ledger's holds, less the `mint_slots` fixture's spare slots."""
    return [
        mint
        for mint in get_data_mint._mint_ledger._held
        if not mint.request_key.startswith(_SPARE_SLOT_KEY)
    ]


@pytest.mark.parametrize(
    ("stages", "sent"),
    [((), False), (("started",), True), (("started", "complete"), True)],
    ids=["before_send", "write_started", "after_send"],
)
async def test_a_mint_post_cancelled_frees_its_slot_only_when_nothing_was_sent(
    mint_slots: int, stages: tuple[str, ...], sent: bool
) -> None:
    """A call cancelled while its POST waits frees the slot when the body's write never
    began, and keeps it, marked ended, once apis may have started the mint, which it
    may have from the moment the write began, before it reports complete."""
    entered, never = asyncio.Event(), asyncio.Event()

    async def handler(request: httpx2.Request) -> httpx2.Response:
        await _body_write_events(request, *stages)
        entered.set()
        await never.wait()
        raise AssertionError("the POST is cancelled first")

    with use_call_budget(EXTERNAL_CALL_BUDGET):
        async with _client(answering_nodes(handler)) as upstream:
            posting = asyncio.create_task(
                get_data_mint._post_mint(
                    upstream,
                    {"input": {"kind": "spec_id", "spec_id": "spec_" + "a" * 32}},
                    spec_id="spec_" + "a" * 32,
                    settings=Settings(),
                    deadline=CallDeadline.after(EXTERNAL_CALL_BUDGET.deadline_s or 42.0),
                )
            )
            await entered.wait()
            posting.cancel()
            with pytest.raises(asyncio.CancelledError):
                await posting

    held = _real_holds()
    assert [mint.post_ended for mint in held] == ([True] if sent else [])


@pytest.mark.parametrize(
    ("stages", "failure", "sent"),
    [
        ((), httpx2.ConnectError, False),
        (("started",), httpx2.WriteTimeout, True),
    ],
    ids=["connect_failed", "write_timed_out"],
)
async def test_a_mint_post_that_fails_frees_its_slot_only_when_its_write_never_began(
    mint_slots: int, stages: tuple[str, ...], failure: type[httpx2.TransportError], sent: bool
) -> None:
    """A connection that fails before the body's write begins reached nothing in apis,
    so the slot frees and the call refuses `mint_not_sent` with the short wait. A write
    that times out once begun may have handed apis the whole body, so the slot stays
    held for the window and the call refuses `mint_unanswered` with what is left of it."""
    spec_id = "spec_" + "a" * 32

    async def handler(request: httpx2.Request) -> httpx2.Response:
        await _body_write_events(request, *stages)
        raise failure("failed", request=request)

    with use_call_budget(EXTERNAL_CALL_BUDGET):
        async with _client(answering_nodes(handler)) as upstream:
            refused = await get_data_mint._post_mint(
                upstream,
                {"input": {"kind": "spec_id", "spec_id": spec_id}},
                spec_id=spec_id,
                settings=Settings(),
                deadline=CallDeadline.after(EXTERNAL_CALL_BUDGET.deadline_s or 42.0),
            )

    assert isinstance(refused, ToolResult)
    refusal = refused.structured_content or {}
    assert refusal["code"] == "service_unavailable"
    assert [mint.post_ended for mint in _real_holds()] == ([True] if sent else [])
    if sent:
        assert refusal["retry_after_s"] > 60.0
        assert set(refusal["fix"]) == {"service", "spec_id", "elapsed_s"}
    else:
        assert refusal["retry_after_s"] == DEADLINE_RETRY_AFTER_S
        assert refusal["fix"] == {"service": "dfo-apis", "spec_id": spec_id}


async def test_a_call_waiting_for_a_slot_joins_a_post_of_its_request_that_opens_meanwhile(
    monkeypatch: pytest.MonkeyPatch,
    mint_slots: int,
) -> None:
    """An outside call waits for a slot behind a held mint while a direct call, which
    takes no slot, opens a POST of the same request. The waiting call joins it at once
    and takes its answer, well inside its wait, and apis gets one POST of the request."""
    holder_body = {"input": {"kind": "spec_id", "spec_id": "spec_" + "a" * 32}}
    wanted_body = {"input": {"kind": "spec_id", "spec_id": "spec_" + "b" * 32}}
    holder_posted, wanted_posted = asyncio.Event(), asyncio.Event()
    release_holder, answer_wanted = asyncio.Event(), asyncio.Event()
    posted: list[str] = []

    async def handler(request: httpx2.Request) -> httpx2.Response:
        await _body_written(request)
        spec_id = json.loads(request.content)["input"]["spec_id"]
        posted.append(spec_id)
        if spec_id == holder_body["input"]["spec_id"]:
            holder_posted.set()
            await release_holder.wait()
        else:
            wanted_posted.set()
            await answer_wanted.wait()
        return httpx2.Response(200, json={})

    def post(upstream: UpstreamClient, body: dict[str, Any]) -> asyncio.Task[Any]:
        return asyncio.create_task(
            get_data_mint._post_mint(
                upstream,
                body,
                spec_id=body["input"]["spec_id"],
                settings=Settings(),
                deadline=CallDeadline.after(120.0),
            )
        )

    async with _client(answering_nodes(handler)) as upstream:
        async with asyncio.timeout(4.0):
            with use_call_budget(EXTERNAL_CALL_BUDGET):
                holding = post(upstream, holder_body)
                await holder_posted.wait()
                waiting = post(upstream, wanted_body)
                await asyncio.sleep(0.05)
            direct = post(upstream, wanted_body)
            await wanted_posted.wait()
            await asyncio.sleep(0.05)
            answer_wanted.set()
            joined = await asyncio.wait_for(waiting, timeout=1.0)
            release_holder.set()
            results = await asyncio.gather(holding, direct)

    assert isinstance(joined, httpx2.Response)
    assert all(isinstance(result, httpx2.Response) for result in results)
    assert posted == [holder_body["input"]["spec_id"], wanted_body["input"]["spec_id"]]
    assert _real_holds() == []


async def test_a_call_that_joined_a_post_never_sent_waits_only_what_is_left_of_its_slot_wait(
    mint_slots: int,
) -> None:
    """An outside call waits for a slot behind an open POST, joins a direct POST of its
    request that opens meanwhile, and that POST fails 4.8 s in on the call's clock
    before its body's write began. The call waits for a slot again only for the 0.2 s
    left of its one 5 s wait, and refuses once that has run out."""
    clock = FakeClock()
    wanted_body = {"input": {"kind": "spec_id", "spec_id": "spec_" + "b" * 32}}
    get_data_mint._mint_ledger._held.append(
        HeldMint(request_key="holder", started_at=0.0, answer_by=1e12, expires_at=1e12)
    )

    async def handler(request: httpx2.Request) -> httpx2.Response:
        await asyncio.sleep(0.05)
        clock.now += 4.8
        raise httpx2.ConnectError("refused", request=request)

    async with _client(answering_nodes(handler)) as upstream:
        with use_call_budget(EXTERNAL_CALL_BUDGET):
            waiting = asyncio.create_task(
                get_data_mint._post_mint(
                    upstream,
                    wanted_body,
                    spec_id=wanted_body["input"]["spec_id"],
                    settings=Settings(),
                    deadline=CallDeadline(
                        expires_at=EXTERNAL_CALL_BUDGET.deadline_s or 42.0, clock=clock
                    ),
                )
            )
        await asyncio.sleep(0.05)
        direct = await get_data_mint._post_mint(
            upstream,
            wanted_body,
            spec_id=wanted_body["input"]["spec_id"],
            settings=Settings(),
            deadline=CallDeadline.after(_DIRECT_DEADLINE_S),
        )
        started = asyncio.get_running_loop().time()
        async with asyncio.timeout(2.0):
            refused = await waiting
        waited_again_s = asyncio.get_running_loop().time() - started

    assert isinstance(direct, ToolResult)
    assert (direct.structured_content or {})["fix"]["spec_id"] == wanted_body["input"]["spec_id"]
    assert isinstance(refused, ToolResult)
    refusal = refused.structured_content or {}
    assert refusal["code"] == "service_unavailable"
    assert refusal["fix"]["post_open"] is True
    assert 0.15 <= waited_again_s < 1.0


def _statistics_manifest() -> Manifest:
    return strip_manifest(_manifest_response_with_statistics(spec_id="spec_" + "a" * 32))


async def test_statistics_below_the_floor_are_skipped_and_degraded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[object] = []

    async def fetch_statistics(**kwargs: Any) -> list[SeriesStatisticsModel]:
        calls.append(kwargs)
        return []

    monkeypatch.setattr(get_data_mint, "fetch_series_statistics", fetch_statistics)
    clock = FakeClock()

    result = await get_data_mint._fetch_statistics_for_digest(
        _statistics_manifest(), deadline=CallDeadline.after(7.9, clock=clock)
    )

    assert result == (None, True)
    assert calls == []


async def test_statistics_run_with_the_reserve_held_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_remaining: list[float] = []

    async def fetch_statistics(*, deadline: CallDeadline, **_: Any) -> list[SeriesStatisticsModel]:
        seen_remaining.append(deadline.remaining())
        return []

    monkeypatch.setattr(get_data_mint, "fetch_series_statistics", fetch_statistics)
    clock = FakeClock()

    result = await get_data_mint._fetch_statistics_for_digest(
        _statistics_manifest(), deadline=CallDeadline.after(8.0, clock=clock)
    )

    assert result == ([], False)
    assert seen_remaining == [5.0]


async def test_a_statistics_fetch_that_outruns_its_deadline_degrades(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fetch_statistics(**_: Any) -> list[SeriesStatisticsModel]:
        raise TimeoutError

    monkeypatch.setattr(get_data_mint, "fetch_series_statistics", fetch_statistics)

    result = await get_data_mint._fetch_statistics_for_digest(
        _statistics_manifest(), deadline=CallDeadline.after(60.0)
    )

    assert result == (None, True)


@pytest.mark.parametrize(
    ("continuations", "continuing"),
    [
        pytest.param([], None, id="nothing-continued"),
        pytest.param(
            [{"axis": "measurementMethod", "method": "Estimated", "periods": ["2025", "2026"]}],
            "Estimated",
            id="continued",
        ),
    ],
)
async def test_statistics_fetch_passes_the_manifests_series_count_and_continuation(
    monkeypatch: pytest.MonkeyPatch, continuations: list[dict[str, Any]], continuing: str | None
) -> None:
    seen: list[tuple[int, str | None]] = []

    async def fetch_statistics(
        *, expected_series: int, continuing: str | None, **_: Any
    ) -> list[SeriesStatisticsModel]:
        seen.append((expected_series, continuing))
        return []

    monkeypatch.setattr(get_data_mint, "fetch_series_statistics", fetch_statistics)
    manifest = _statistics_manifest()
    manifest = manifest.model_copy(
        update={"trace": {**manifest.trace, "continuations": continuations}}
    )

    result = await get_data_mint._fetch_statistics_for_digest(
        manifest, deadline=CallDeadline.after(60.0)
    )

    assert result == ([], False)
    assert seen == [(manifest.series_count, continuing)]


async def test_a_row_count_mismatch_degrades_the_statistics_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fetch_statistics(**_: Any) -> list[SeriesStatisticsModel]:
        raise SeriesStatisticsSchemaError("decoded 0 row(s), but the manifest named 1")

    monkeypatch.setattr(get_data_mint, "fetch_series_statistics", fetch_statistics)

    result = await get_data_mint._fetch_statistics_for_digest(
        _statistics_manifest(), deadline=CallDeadline.after(60.0)
    )

    assert result == (None, True)


# Summed retrieval: `stat_vars="sum"` forwards a groupby, and the summed frame keys apart


# Breakdown rolls a code axis up to one level, gated on the capabilities document


# Place types: a spec that names no place asks for each place's types.


async def test_place_types_names_every_party_kind_a_flow_frame_can_hold() -> None:
    """A kind the description leaves out is one an outside model meets as a bare token."""
    async with Client(mcp) as client:
        (tool,) = [tool for tool in await client.list_tools() if tool.name == "get_data"]

    description = tool.input_schema["properties"]["place_types"]["description"]
    assert {kind for kind in PARTY_KINDS if kind not in description} == set()


def _column_unknown(*, served: list[str], truncated: bool = False) -> httpx2.Response:
    """apis' 422 for an `options.columns` token the table lacks, listing what it serves."""
    return httpx2.Response(
        422,
        json={
            "type": "/codes/column_unknown",
            "title": "Column Unknown",
            "status": 422,
            "detail": "column 'financingRecipient_type' is not present on this table",
            "code": "column_unknown",
            "pointer": "/options/columns",
            "alternatives": [{"ref": ref, "label": ref} for ref in served],
            "truncated": truncated,
            "retryable": False,
        },
    )


def _failed_operation_column_unknown(
    *,
    served: list[str],
    pointer: str = "/options/columns",
    truncated: bool = False,
) -> httpx2.Response:
    """An operation failure that records apis' column refusal as its cause."""
    return httpx2.Response(
        500,
        json={
            "type": "/codes/operation_failed",
            "status": 500,
            "code": "operation_failed",
            "pointer": pointer,
            "alternatives": [{"ref": ref, "label": ref} for ref in served],
            "truncated": truncated,
            "retryable": False,
            "cause": {"code": "column_unknown"},
        },
    )


@pytest.mark.parametrize(
    "served",
    [
        ["stat_var", "financingProvider", "financingProvider_type", "value"],
        ["stat_var", "observationAbout_type", "value"],
    ],
    ids=["party-types-only", "place-type-only"],
)
async def test_place_types_a_flow_table_serving_no_kind_is_refused(served: list[str]) -> None:
    # A server without kinds answers `kind` with 422 `column_unknown`. A flow frame
    # without kinds would let a sum count party totals beside their parties.
    stored = _stored_definition(entities={"origin": ["country/FRA"]})
    calls: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        calls.append(request)
        return _column_unknown(served=served)

    result = await _call_get_data(
        handler, _StubStore(stored), {"spec_id": stored.spec_id, "place_types": True}
    )

    assert result.is_error is True
    assert len(calls) == 1


@pytest.mark.parametrize(
    "served",
    [
        ["financingProvider_party_kind"],
        ["financingProvider_type"],
    ],
    ids=["present-role-without-type", "missing-qualified-kind"],
)
async def test_incomplete_remaining_flow_metadata_is_relayed_without_a_retry(
    served: list[str],
) -> None:
    stored = _stored_definition(entities={"origin": ["country/FRA"]})
    calls: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        calls.append(request)
        return _column_unknown(served=served)

    result = await _call_get_data(
        handler, _StubStore(stored), {"spec_id": stored.spec_id, "place_types": True}
    )

    assert result.is_error is True
    assert len(calls) == 1


async def test_a_column_unknown_with_malformed_alternatives_is_relayed_without_a_retry() -> None:
    stored = _stored_definition(entities={"origin": ["country/FRA"]})
    calls: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        calls.append(request)
        return httpx2.Response(
            422,
            json={
                "type": "/codes/column_unknown",
                "status": 422,
                "code": "column_unknown",
                "pointer": "/options/columns",
                "alternatives": [{"label": "financingProvider_type"}],
                "truncated": False,
            },
        )

    result = await _call_get_data(
        handler, _StubStore(stored), {"spec_id": stored.spec_id, "place_types": True}
    )

    assert result.is_error is True
    assert len(calls) == 1


async def test_a_column_unknown_listing_a_truncated_set_is_refused_without_a_retry() -> None:
    stored = _stored_definition(entities={"origin": ["country/FRA"]})
    calls: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        calls.append(request)
        return _column_unknown(served=["financingProvider_type"], truncated=True)

    result = await _call_get_data(
        handler, _StubStore(stored), {"spec_id": stored.spec_id, "place_types": True}
    )

    assert result.is_error is True
    assert len(calls) == 1


class _PlainAndTypedMint:
    """apis for one place-subject spec: the default columns, or the place-type
    column added when `options.enrichment` asks for the default enrichment, both under
    one `content_version` (apis keeps it across renderings), each its own artifact. A
    plain mint's manifest lists both renderings, the one not requested first; an
    enrichment's lists the rendering it resolved to alone, as apis' mint and done
    operation list only the requested rendering beside the statistics. Records every
    artifact fetch as `(content_version, artifact_digest)`."""

    def __init__(self, *, spec_id: str) -> None:
        self.spec_id = spec_id
        places = ["Earth", "country/USA", "geoId/06"]
        plain = {
            "stat_var": pa.array(["dcid:Test"] * 3, type=pa.string()),
            "observationAbout": pa.array(places, type=pa.string()),
            "time_period": pa.array(["2023"] * 3, type=pa.string()),
            "value": pa.array([105.0, 27.0, 3.9], type=pa.float64()),
        }
        typed = plain | {
            "observationAbout_type": pa.array(
                ["Place", "Country", "AdministrativeArea1,State"], type=pa.string()
            )
        }
        self.bytes_by_digest: dict[str, bytes] = {}
        self.digest_by_rendering: dict[bool, str] = {}
        for is_typed, columns in ((False, plain), (True, typed)):
            buf = io.BytesIO()
            pq.write_table(pa.table(columns), buf)
            digest = f"sha256:{hashlib.sha256(buf.getvalue()).hexdigest()}"
            self.bytes_by_digest[digest] = buf.getvalue()
            self.digest_by_rendering[is_typed] = digest
        # The version's canonical frame: the plain rows in the canonical layout.
        self.canonical = frame_to_parquet_bytes(
            Frame.build(
                role_keys=["observationAbout"],
                rows=[
                    {
                        "stat_var": "dcid:Test",
                        "observationAbout": place,
                        "time_period": "2023",
                        "value": value,
                    }
                    for place, value in zip(places, [105.0, 27.0, 3.9], strict=True)
                ],
            )
        )
        self.bytes_by_digest[digest_of(self.canonical)] = self.canonical
        self.content_version = content_version_of(self.canonical)
        self.fetched: list[tuple[str, str]] = []

    def handler(self, request: httpx2.Request) -> httpx2.Response:
        assert request.url.path == "/api/datasets"
        is_typed = "enrichment" in json.loads(request.content)["options"]
        response = _manifest_response(spec_id=self.spec_id, content_version=self.content_version)
        response["coverage"]["dimensions"] = [{"count": 3, "label": "observationAbout"}]
        plain = response["artifacts"][0]
        renderings = {
            False: plain["rendering"],
            True: plain["rendering"] | {"columns": ["observationAbout_type"]},
        }
        response["artifacts"] = [
            plain
            | {"artifact_digest": self.digest_by_rendering[typed], "rendering": renderings[typed]}
            for typed in ((True,) if is_typed else (True, False))
        ]
        return httpx2.Response(200, json=response)

    async def fetch(self, *, content_version: str, artifact_digest: str, **_: Any) -> bytes:
        self.fetched.append((content_version, artifact_digest))
        return self.bytes_by_digest[artifact_digest]


async def _mint_recorded_root(
    handler: Handler, stored: StoredDefinition, record: MintRecord
) -> RootMint | QueuedOperation | ToolResult:
    """`mint_recorded_root` for `record` against `handler` as apis."""
    async with _client(answering_nodes(handler)) as upstream:
        client_holder.set_client(upstream)
        set_store(_StubStore(stored))
        return await get_data_mint.mint_recorded_root(record, deadline=CallDeadline.after(165.0))


async def test_the_record_of_a_bare_read_is_minted_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stored = _stored_definition()
    frame_store = InMemoryMaterialisationStore()
    set_frame_store(frame_store)

    async def degraded(*, manifest: Manifest, **_: Any):
        return MaterialisationOutcome(
            status="degraded", attempts=1, degraded_reason="fetch", frame_ref=mint_pair(manifest)
        )

    monkeypatch.setattr(get_data_mint, "materialise_and_register", degraded)
    sent: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        sent.append(json.loads(request.content)["options"])
        return httpx2.Response(200, json=_manifest_response(spec_id=stored.spec_id))

    read = FrameRef(spec_id=stored.spec_id, content_version="cv_" + "1" * 32)
    await record_bare_read(read.spec_id, read.content_version, logger=logging.getLogger("caller"))
    record = await frame_store.get_mint_record(read)
    assert record is not None

    await _mint_recorded_root(handler, stored, record)

    assert sent == [dict(DEFAULT_MINT_OPTIONS)]


async def test_a_queued_root_mint_returns_at_once_and_a_repeat_rejoins_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.undo()  # the real `materialise_and_register`
    stored = _stored_definition()
    upstream = _PlainAndTypedMint(spec_id=stored.spec_id)
    monkeypatch.setattr("data_mcp.frames.register.fetch_artifact_bytes", upstream.fetch)
    _serve_canonical_frames(monkeypatch, {upstream.content_version: upstream.canonical})
    set_frame_store(InMemoryMaterialisationStore())
    submitted: list[bytes] = []
    answers = [
        httpx2.Response(
            202,
            json={
                "operation": {
                    "operation_id": _OPERATION_ID,
                    "status": "pending",
                    "retry_after_ms": 1500,
                }
            },
        )
    ]

    def handler(request: httpx2.Request) -> httpx2.Response:
        # A poll of the operation would be a wait, and is refused here.
        assert request.url.path == "/api/datasets"
        submitted.append(request.content)
        return answers.pop(0) if answers else upstream.handler(request)

    root = FrameRef(spec_id=stored.spec_id, content_version="cv_" + "1" * 32)
    record = MintRecord(
        frame=root,
        dataset=root,
        options={"format": "parquet", "bundle": False, "layout": "frame"},
    )

    queued = await _mint_recorded_root(handler, stored, record)
    again = await _mint_recorded_root(handler, stored, record)

    assert queued == QueuedOperation(
        operation_id=_OPERATION_ID, status="pending", retry_after_s=1.5
    )
    assert isinstance(again, RootMint)
    # The repeat is the same request, which apis answers from the operation it holds.
    assert submitted[0] == submitted[1]
    assert len(submitted) == 2


@pytest.mark.parametrize(
    ("entities", "recorded"),
    [
        (
            {"origin": ["country/FRA"]},
            {"format": "parquet", "columns": ["financingProvider_type", "financingRecipient_type"]},
        ),
        ({"origin": ["country/FRA"]}, {"format": "parquet", "columns": ["party_kind"]}),
        ({"origin": ["country/FRA"]}, {"format": "parquet"}),
        (
            {"origin": ["country/FRA"]},
            {"format": "parquet", "groupby": {"by": ["time_period", "stat_var"], "op": "sum"}},
        ),
        ({"recipient": ["country/KEN"]}, {"format": "parquet"}),
    ],
    ids=[
        "flow-party-types",
        "flow-kind-without-class-and-whole",
        "flow-no-columns",
        "flow-groupby-by-unsorted",
        "place-no-columns",
    ],
)
async def test_a_recorded_root_is_minted_again_with_its_options_as_recorded(
    monkeypatch: pytest.MonkeyPatch,
    entities: dict[str, list[str]],
    recorded: dict[str, Any],
) -> None:
    """A replay reproduces the recipe it was given: the runner reads the root with
    the rendering its recipe records, so the replayed recipe's normal form, which
    names each root's options, is the stored one."""
    stored = _stored_definition(entities=entities)
    registered: list[Mapping[str, Any]] = []

    async def degraded(*, manifest: Manifest, options: Mapping[str, Any], **_: Any):
        registered.append(options)
        return MaterialisationOutcome(
            status="degraded", attempts=1, degraded_reason="fetch", frame_ref=mint_pair(manifest)
        )

    monkeypatch.setattr(get_data_mint, "materialise_and_register", degraded)
    sent: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        sent.append(json.loads(request.content)["options"])
        return httpx2.Response(200, json=_manifest_response(spec_id=stored.spec_id))

    root = FrameRef(spec_id=stored.spec_id, content_version="cv_" + "1" * 32)

    await _mint_recorded_root(
        handler, stored, MintRecord(frame=root, dataset=root, options=recorded)
    )

    assert sent == [recorded]
    assert registered == [recorded]


async def test_a_root_recorded_with_columns_in_another_order_is_minted_with_them_sorted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """dfo-apis reads a root's frame-layout file under its columns sorted, so a record
    minted before get_data sorted them replays the sorted file its root reads."""
    stored = _stored_definition(entities={"origin": ["country/FRA"]})
    registered: list[Mapping[str, Any]] = []

    async def degraded(*, manifest: Manifest, options: Mapping[str, Any], **_: Any):
        registered.append(options)
        return MaterialisationOutcome(
            status="degraded", attempts=1, degraded_reason="fetch", frame_ref=mint_pair(manifest)
        )

    monkeypatch.setattr(get_data_mint, "materialise_and_register", degraded)
    sent: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        sent.append(json.loads(request.content)["options"])
        return httpx2.Response(200, json=_manifest_response(spec_id=stored.spec_id))

    recorded = {
        "format": "parquet",
        "layout": "frame",
        "columns": ["party_kind", "party_class", "party_whole", "party_kind"],
    }
    sorted_options = recorded | {"columns": ["party_class", "party_kind", "party_whole"]}
    root = FrameRef(spec_id=stored.spec_id, content_version="cv_" + "1" * 32)

    await _mint_recorded_root(
        handler, stored, MintRecord(frame=root, dataset=root, options=recorded)
    )

    assert sent == [sorted_options]
    assert registered == [sorted_options]


async def test_a_recorded_unsorted_groupby_reads_the_artifact_apis_rendered_for_that_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """apis renders a mint under its options as sent, `groupby.by` in the order given
    (dfo-apis `render.artifact_rendering`), so a pair lists one artifact for each `by`
    order a caller sent. A root recorded with an unsorted `by` is sent with that order
    and reads the artifact rendered for it, not the sorted one beside it."""
    stored = _stored_definition(entities={"origin": ["country/FRA"]})
    unsorted = {"by": ["time_period", "stat_var"], "op": "sum"}
    recorded = {"bundle": False, "format": "parquet", "layout": "frame", "groupby": unsorted}
    read: list[list[str]] = []

    async def degraded(*, manifest: Manifest, options: Mapping[str, Any], **_: Any):
        read.append([artifact.artifact_digest for artifact in manifest.artifacts])
        return MaterialisationOutcome(
            status="degraded", attempts=1, degraded_reason="fetch", frame_ref=mint_pair(manifest)
        )

    monkeypatch.setattr(get_data_mint, "materialise_and_register", degraded)
    sent: list[dict[str, Any]] = []
    as_sent, as_sorted = "sha256:" + "3" * 64, "sha256:" + "4" * 64

    def handler(request: httpx2.Request) -> httpx2.Response:
        options = json.loads(request.content)["options"]
        sent.append(options)
        response = _manifest_response(spec_id=stored.spec_id)
        (artifact,) = response["artifacts"]
        response["artifacts"] = [
            {
                **artifact,
                "artifact_digest": as_sorted,
                "rendering": options | {"groupby": {**unsorted, "by": sorted(unsorted["by"])}},
            },
            {**artifact, "artifact_digest": as_sent, "rendering": options},
        ]
        return httpx2.Response(200, json=response)

    root = FrameRef(spec_id=stored.spec_id, content_version="cv_" + "1" * 32)

    await _mint_recorded_root(
        handler, stored, MintRecord(frame=root, dataset=root, options=recorded)
    )

    assert sent == [recorded]
    assert read == [[as_sent]]


@pytest.mark.parametrize(
    ("entities", "columns"),
    [
        ({"recipient": ["country/KEN"]}, ["observationAbout_type"]),
        ({"origin": ["country/FRA"]}, ["kind"]),
    ],
    ids=["place-type", "retired-kind-token"],
)
@pytest.mark.parametrize("queued", [False, True], ids=["direct", "terminal-operation"])
async def test_a_recorded_column_apis_refuses_is_sent_as_recorded_and_refused_under_its_code(
    queued: bool, entities: dict[str, list[str]], columns: list[str]
) -> None:
    """A recorded token apis no longer reads, such as the retired `kind`, is sent as
    recorded once and refused under apis' `column_unknown`."""
    stored = _stored_definition(entities=entities)
    root = FrameRef(spec_id=stored.spec_id, content_version="cv_" + "1" * 32)
    posts: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/datasets":
            posts.append(json.loads(request.content)["options"])
            if not queued:
                return _column_unknown(served=["stat_var", "entity", "value"])
            return httpx2.Response(
                202,
                json={
                    "operation": {
                        "operation_id": _OPERATION_ID,
                        "status": "failed",
                        "poll": _OPERATION_POLL_PATH,
                    }
                },
            )
        assert request.url.path == _OPERATION_POLL_PATH
        return _failed_operation_column_unknown(served=["stat_var", "entity", "value"])

    result = await _mint_recorded_root(
        handler,
        stored,
        MintRecord(
            frame=root,
            dataset=root,
            options={"format": "parquet", "columns": columns},
        ),
    )

    assert isinstance(result, ToolResult)
    assert result.structured_content["upstream_code"] == "column_unknown"
    assert posts == [{"format": "parquet", "columns": columns}]


async def test_a_root_whose_frame_could_not_be_fetched_refuses_with_a_wait(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stored = _stored_definition()

    async def degraded(*, manifest: Manifest, **_: Any) -> MaterialisationOutcome:
        return MaterialisationOutcome(
            status="degraded",
            attempts=3,
            degraded_reason="fetch",
            frame_ref=mint_pair(manifest),
        )

    monkeypatch.setattr(get_data_mint, "materialise_and_register", degraded)
    root = FrameRef(spec_id=stored.spec_id, content_version="cv_" + "1" * 32)
    record = MintRecord(frame=root, dataset=root, options={"format": "parquet"})

    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=_manifest_response(spec_id=stored.spec_id))

    refused = await _mint_recorded_root(handler, stored, record)

    assert isinstance(refused, ToolResult)
    assert refused.structured_content is not None
    assert refused.structured_content["code"] == "service_unavailable"
    assert refused.structured_content["retry_mode"] == "retry_after_delay"


# `GET /api/datasets/{id}/options` as apis answered it for the DAC2a spec "official
# development assistance to Kenya from every provider, 2015-2022": the definition, coverage
# and trace `_RegistryFlowMint`'s manifests carry.
_REGISTRY_OPTIONS = json.loads(
    (
        Path(__file__).parent.parent
        / "fixtures"
        / "get_data"
        / "options_dac2a_kenya_open_provider.json"
    ).read_text()
)


class _RegistryFlowMint:
    """apis' mint for the spec `_REGISTRY_OPTIONS` records, which the definition store does
    not hold: a flow table that refuses a place type column and serves the artifact of the
    rendering that asks for party kinds, cut of the providers of kind `total` under a version
    of its own (`CUT_VERSION`) when the mint asks for `without_party_totals`. Every manifest
    carries the recorded definition, coverage and trace. Records each request."""

    CUT_VERSION = "cv_" + "d" * 32

    PROVIDERS: ClassVar[list[tuple[str, str | None]]] = [
        ("country/FRA", "party"),
        ("DACWorldBank", "total"),
        ("WorldBankGroup", "total"),
        ("AfricanDevelopmentBankGroup", "total"),
        ("country/XYZ", None),
    ]

    def __init__(self) -> None:
        self.requests: list[tuple[str, dict[str, Any] | None]] = []
        self.artifacts = {cut: self._artifact(cut=cut) for cut in (False, True)}
        self.fetched: list[str] = []
        # Set to serve a coverage that counts the years alone, though the frame holds both
        # party roles.
        self.coverage_without_roles = False

    def _artifact(self, *, cut: bool) -> bytes:
        """The frame of the rendering that asks for party kinds, less the providers of kind
        `total` when `cut`."""
        providers = [(name, kind) for name, kind in self.PROVIDERS if not (cut and kind == "total")]
        count = len(providers)
        buf = io.BytesIO()
        pq.write_table(
            pa.table(
                {
                    "stat_var": pa.array(["dcid:Test"] * count),
                    "financingProvider": pa.array([name for name, _ in providers]),
                    "financingRecipient": pa.array(["country/KEN"] * count),
                    "time_period": pa.array(["2021"] * count),
                    "value": pa.array([float(index + 1) for index in range(count)]),
                    "financingProvider_party_kind": pa.array(
                        [kind for _, kind in providers], pa.string()
                    ),
                    "financingRecipient_party_kind": pa.array(["party"] * count),
                }
            ),
            buf,
        )
        return buf.getvalue()

    def handler(self, request: httpx2.Request) -> httpx2.Response:
        assert request.url.path == "/api/datasets", request.url.path
        body = json.loads(request.content)
        self.requests.append((request.url.path, body))
        columns = body["options"].get("columns")
        if columns == ["observationAbout_type"]:
            return _column_unknown(served=["financingProvider_type", "financingRecipient_type"])
        cut = body["options"].get("without_party_totals") is True
        response = _manifest_response(
            spec_id=body["input"]["spec_id"],
            content_version=self.CUT_VERSION if cut else _REGISTRY_OPTIONS["content_version"],
        )
        response["definition"] = _REGISTRY_OPTIONS["definition"]
        response["coverage"] = _REGISTRY_OPTIONS["coverage"]
        response["trace"] = _REGISTRY_OPTIONS["trace"]
        if cut:
            response["trace"] = response["trace"] | {
                "party_totals_left_out": [
                    {
                        "role": "financingProvider",
                        "entities": sorted(
                            name for name, kind in self.PROVIDERS if kind == "total"
                        ),
                    }
                ]
            }
        response["artifacts"][0] |= {
            "artifact_digest": digest_of(self.artifacts[cut]),
            "rendering": _apis_rendering(body["options"], response["coverage"]["dimensions"]),
        }
        if self.coverage_without_roles:
            dimensions = response["coverage"]["dimensions"]
            response["coverage"] = response["coverage"] | {
                "dimensions": [d for d in dimensions if d["label"] == "years"]
            }
        return httpx2.Response(200, json=response)

    async def fetch(self, *, artifact_digest: str, **_: Any) -> bytes:
        self.fetched.append(artifact_digest)
        return next(data for data in self.artifacts.values() if digest_of(data) == artifact_digest)


@pytest.mark.parametrize(
    ("renamed", "dropped"),
    [
        ({}, "financingRecipient_party_kind"),
        ({"financingProvider": "creditor"}, "financingProvider_party_kind"),
    ],
    ids=["recipient-kinds-missing", "creditor-kinds-missing"],
)
async def test_a_replayed_kinds_root_whose_frame_lacks_a_sides_kinds_is_refused(
    monkeypatch: pytest.MonkeyPatch, renamed: dict[str, str], dropped: str
) -> None:
    # A recorded `without_party_totals` root is minted again with `KIND_COLUMNS`, and the
    # frame apis serves lacks one side's kind column: the recipient's, or a provider side
    # spelt `creditor` whose kind column is missing. Nothing is stored.
    monkeypatch.undo()  # the real `materialise_and_register`
    recorded = _EVERY_PARTY_MINTS["kinds"]
    manifest = recorded["manifest"]
    stored = StoredDefinition(
        spec_id=manifest["definition"]["spec_id"],
        schema_version=1,
        canonical_bytes=canonicalize(manifest["definition"]["identity"]),
    )
    table = pq.read_table(io.BytesIO(_EVERY_PARTY_KINDS_ARTIFACT)).drop_columns([dropped])
    table = table.rename_columns([renamed.get(name, name) for name in table.column_names])
    buf = io.BytesIO()
    pq.write_table(table, buf)
    artifact = buf.getvalue()

    async def fetch(*, artifact_digest: str, **_: Any) -> bytes:
        assert artifact_digest == digest_of(artifact)
        return artifact

    monkeypatch.setattr("data_mcp.frames.register.fetch_artifact_bytes", fetch)
    frame_store = _RecordsKept()
    set_frame_store(frame_store)
    sent: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        options = json.loads(request.content)["options"]
        sent.append(options)
        response = _recorded_every_party_mint(options)
        response["artifacts"][0]["artifact_digest"] = digest_of(artifact)
        return httpx2.Response(200, json=response)

    pair = FrameRef(spec_id=stored.spec_id, content_version=manifest["content_version"])
    record = MintRecord(frame=pair, dataset=pair, options=recorded["options"], scope={})

    refused = await _mint_recorded_root(handler, stored, record)

    # The recording sent the kinds unsorted; a replay sends them sorted.
    assert sent == [recorded["options"] | {"columns": sorted(recorded["options"]["columns"])}]
    assert isinstance(refused, ToolResult)
    assert refused.structured_content is not None
    assert refused.structured_content["code"] == "upstream_error"
    assert await frame_store.list_frames() == []
    assert frame_store.records == []


@pytest.mark.parametrize("role", sorted(FLOW_PARTY_ROLE_COLUMNS))
def test_a_frame_holding_a_flow_party_role_without_its_kind_column_is_refused(
    role: str,
) -> None:
    refusal = kind_columns_refusal([role, "value"], frame="the frame")

    assert refusal is not None
    assert refusal.code == "upstream_error"
    assert kind_columns_refusal([role, f"{role}_party_kind"], frame="the frame") is None


class _RecordsKept(InMemoryMaterialisationStore):
    """An in-memory frame store that keeps every mint record put to it, in order."""

    def __init__(self) -> None:
        super().__init__()
        self.records: list[MintRecord] = []

    @override
    async def put_mint_record(self, record: MintRecord) -> None:
        self.records.append(record)
        await super().put_mint_record(record)


# Two mints dfo-apis dev served for the CRS health spec a "total across every provider and
# recipient" source compiles to: an identity that binds no entity and names no open role.
# `plain` is the mint sent without kinds, `kinds` the one sent with `KIND_COLUMNS` and the
# cut. Each trace's `resolved_stat_vars` is cut to its first two entries.
# `mint_crs_health_every_party_kinds.parquet` is the artifact dev served for `kinds`: 45
# rows, every provider and recipient with both sides' party cells.
_EVERY_PARTY_MINTS = json.loads(
    (
        Path(__file__).parent.parent / "fixtures" / "get_data" / "mint_crs_health_every_party.json"
    ).read_text()
)
_EVERY_PARTY_KINDS_ARTIFACT = (
    Path(__file__).parent.parent
    / "fixtures"
    / "get_data"
    / "mint_crs_health_every_party_kinds.parquet"
).read_bytes()


def _recorded_every_party_mint(options: Mapping[str, Any]) -> dict[str, Any]:
    """The recorded manifest of the mint whose options equal `options`, as dev answered it,
    `columns` compared as a set: the recording sent the kinds in another order."""

    def keyed(sent: Mapping[str, Any]) -> dict[str, Any]:
        return {**sent, "columns": sorted(sent.get("columns") or ())}

    served = next(
        mint for mint in _EVERY_PARTY_MINTS.values() if keyed(mint["options"]) == keyed(options)
    )
    return copy.deepcopy(served["manifest"])


def test_a_refusal_names_a_place_by_its_label_and_only_counts_one_without() -> None:
    """A model repeats a refusal's message to the user, so a place get_data holds no
    label for (one the spec's identity binds) is counted, never shown as its dcid."""
    labels = {"country/KEN": "Kenya"}
    assert get_data_mint._places_named(["country/KEN"], labels) == "Kenya"
    assert (
        get_data_mint._places_named(["country/KEN", "country/GHA"], labels)
        == "Kenya and 1 more place"
    )
    assert get_data_mint._places_named(["country/GHA", "country/NGA"], labels) == "2 places"


# Warning refs: every warning's refs labelled by one node lookup
