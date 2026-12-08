"""Every entry to shared work answers closed once the process lifecycle's gate has
shut, before it reads any cache, map or in-flight work, and calls no client.

One row per entry. Each builds the entry's owner with work in flight under a key, and
a kept answer where the entry would serve one, wraps every lookup structure the owner
holds in a mapping that records each read, shuts the gate, and calls the entry. It
asserts the entry's closed answer, an empty record, and no call to a client.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, cast

import httpx2
import pyarrow as pa
import pytest
from analysis_mcp.runner.derived import runner_holder
from common.service.call_limit import CallDeadline
from common.service.flight import FlightClosedError, SingleFlight
from common.service.lifecycle import LIFECYCLE
from data_mcp.frames import series_statistics
from data_mcp.frames.series_statistics import _TableKey, fetch_series_statistics_table
from data_mcp.get_data import mint
from data_mcp.get_data.ledger import HeldMint, MintLedger
from data_mcp.get_data.manifest import ArtifactEntry
from data_mcp.settings import Settings as DataMcpSettings
from data_mcp.upstream.deadline import EXTERNAL_CALL_BUDGET, use_call_budget
from fastmcp.tools import ToolResult
from harness.cards.rolling import cards as rolling_cards
from harness.cards.rolling.cards import CardWithheld, RollingCards, WindowUnread
from harness.cards.units.place_options import ApisPlaceOptions, PlacesUnavailableError
from harness.pipeline import early_mint
from harness.pipeline.contracts import HarnessCode
from harness.pipeline.early_mint import EarlyMints
from harness.public_mcp.ops.executor import OpResult
from harness.public_mcp.tools.steps import labels as steps_labels
from harness.public_mcp.tools.steps.labels import LabelResolver
from harness.studio.refresh import RESUME_RETRY_AFTER_S, LiveRefresh


class _Recording(OrderedDict[Any, Any]):
    """A mapping that notes every read and write made through it in `log`."""

    log: list[str] | None = None

    def _note(self, op: str) -> None:
        if self.log is not None:
            self.log.append(op)

    def get(self, key: Any, default: Any = None) -> Any:
        self._note("get")
        return super().get(key, default)

    def __getitem__(self, key: Any) -> Any:
        self._note("getitem")
        return super().__getitem__(key)

    def __setitem__(self, key: Any, value: Any) -> None:
        self._note("setitem")
        super().__setitem__(key, value)

    def __delitem__(self, key: Any) -> None:
        self._note("delitem")
        super().__delitem__(key)

    def __contains__(self, key: object) -> bool:
        self._note("contains")
        return super().__contains__(key)

    def __iter__(self) -> Iterator[Any]:
        self._note("iter")
        return super().__iter__()

    def __len__(self) -> int:
        self._note("len")
        return super().__len__()

    def keys(self) -> Any:
        self._note("keys")
        return super().keys()

    def values(self) -> Any:
        self._note("values")
        return super().values()

    def items(self) -> Any:
        self._note("items")
        return super().items()

    def pop(self, key: Any, *default: Any) -> Any:  # ty: ignore[incompatible-method-override] -- dict.pop's overloads, passed through
        self._note("pop")
        return super().pop(key, *default)

    def popitem(self, last: bool = True) -> Any:
        self._note("popitem")
        return super().popitem(last)

    def setdefault(self, key: Any, default: Any = None) -> Any:
        self._note("setdefault")
        return super().setdefault(key, default)

    def move_to_end(self, key: Any, last: bool = True) -> None:
        self._note("move_to_end")
        super().move_to_end(key, last)


class _NoCalls:
    """A client, or any dependency the entry must not reach: each use is noted in
    `calls` and fails."""

    def __init__(self, calls: list[str], name: str) -> None:
        self._calls = calls
        self._name = name

    def __getattr__(self, attr: str) -> Any:
        self._calls.append(f"{self._name}.{attr}")
        raise AssertionError(f"{self._name}.{attr} was used after the gate shut")

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        self._calls.append(self._name)
        raise AssertionError(f"{self._name} was called after the gate shut")


@dataclass
class _Scene:
    log: list[str]
    calls: list[str]
    monkeypatch: pytest.MonkeyPatch
    caplog: pytest.LogCaptureFixture

    def recording(self, items: Any) -> _Recording:
        recording = _Recording(items)
        recording.log = self.log
        return recording

    def record(self, owner: object) -> None:
        """Wrap every mapping `owner` holds, and the map of every flight it holds."""
        for name, value in list(vars(owner).items()):
            if isinstance(value, SingleFlight):
                self.monkeypatch.setattr(value, "_tasks", self.recording(value._tasks))
            elif isinstance(value, dict):
                self.monkeypatch.setattr(owner, name, self.recording(value))

    def no_calls(self, name: str) -> Any:
        return _NoCalls(self.calls, name)

    def shut(self) -> None:
        LIFECYCLE.shut()
        self.log.clear()


async def _parked() -> Any:
    await asyncio.Event().wait()


def _kept_parked() -> asyncio.Task[Any]:
    return LIFECYCLE.keep(asyncio.create_task(_parked()))


async def _place_read(scene: _Scene) -> None:
    reader = ApisPlaceOptions(base_url="http://apis.test", client=scene.no_calls("apis"))
    identity = {"spec_id": "spec_a"}
    key = (json.dumps(identity, sort_keys=True, default=str), "destination")
    reader._kept[key] = (time.monotonic() + 600, ((("country/UGA", "Uganda"),), False))
    reader._running.start(key, _parked)
    scene.record(reader)
    scene.shut()

    with pytest.raises(PlacesUnavailableError) as raised:
        await reader(identity=identity, role="destination")

    assert type(raised.value) is PlacesUnavailableError


_DERIVED_REF = {"spec_id": "ops_" + "a" * 32, "content_version": "ocv_" + "b" * 32}


def _rolling_cards(scene: _Scene) -> RollingCards:
    cards = RollingCards(replay=scene.no_calls("replay"), mint_root=scene.no_calls("mint_root"))
    cards._running.start(("ops_a", "ocv_a", b""), _parked)
    scene.record(cards)
    scene.shut()
    return cards


def _assert_closed_withheld(withheld: CardWithheld) -> None:
    assert withheld.refusal["code"] == HarnessCode.ROLLING_REPLAY_PENDING
    assert withheld.held_for_s == rolling_cards.CALLER_WAIT_RETRY_S


async def _card_write(scene: _Scene) -> None:
    """A revise, whose path reads the stored card before any frame: `frame` holds a
    gate of its own."""
    cards = _rolling_cards(scene)
    intent = {"type": "bar_chart", "frame_ref": _DERIVED_REF, "select": {}, "title": "t"}

    with pytest.raises(CardWithheld) as withheld:
        await cards.admit(
            {"intent": intent, "component_id": "card_a"},
            read_view=scene.no_calls("describe_frame"),
            read_stored=scene.no_calls("describe_component"),
        )

    _assert_closed_withheld(withheld.value)


async def _rolling_check(scene: _Scene) -> None:
    cards = _rolling_cards(scene)

    with pytest.raises(CardWithheld) as withheld:
        await cards.frame(_DERIVED_REF)

    _assert_closed_withheld(withheld.value)


async def _kept_window(scene: _Scene) -> None:
    cards = _rolling_cards(scene)
    key = (_DERIVED_REF["spec_id"], _DERIVED_REF["content_version"])
    dict.__setitem__(cards._windows, key, (time.monotonic() + 600, {"kind": "all"}))

    with pytest.raises(WindowUnread) as unread:
        await cards.kept_window(_DERIVED_REF, scene.no_calls("window read"))

    assert unread.value.code == "service_unavailable"


async def _live_refresh(scene: _Scene) -> None:
    refresh = LiveRefresh(
        apis=scene.no_calls("apis"),
        call_tool=scene.no_calls("call_tool"),
        deadline_s=30.0,
        requests_per_s=100.0,
        burst=100,
        max_in_flight=100,
        replay=scene.no_calls("replay"),
    )
    refresh._runs.start(("card_a", 1), _parked)
    refresh._bucket = scene.no_calls("rate bucket")
    scene.record(refresh)
    scene.shut()

    answer = await refresh.answer(component_id="card_a", revision=1)

    assert (answer.status, answer.body, answer.outcome) == (
        200,
        {"status": "pending", "retry_after_s": RESUME_RETRY_AFTER_S},
        "pending:closed",
    )


async def _statistics_read(scene: _Scene) -> None:
    digest = "sha256:" + "3" * 64
    table = pa.table({"stat_var": ["dcid:VarA"]})
    tables = series_statistics._TABLES
    scene.monkeypatch.setattr(
        tables,
        "_tables",
        OrderedDict({_TableKey(digest, 1, None): (table, table.get_total_buffer_size())}),
    )
    tables._flights.start(cast("Any", "in flight"), _parked)
    scene.record(tables)
    scene.shut()

    def no_get(_request: httpx2.Request) -> httpx2.Response:
        scene.calls.append("statistics GET")
        raise AssertionError("the statistics GET was sent after the gate shut")

    with pytest.raises(TimeoutError):
        await fetch_series_statistics_table(
            subject_id="spec_a",
            content_version="ocv_a",
            artifact=ArtifactEntry.model_construct(artifact_digest=digest, bytes=10),
            expected_series=1,
            continuing=None,
            transport=httpx2.MockTransport(no_get),
        )


_MINT_BODY = {"input": {"spec_id": "spec_a"}}
_MINT_KEY = json.dumps(_MINT_BODY, sort_keys=True)


def _open_post() -> mint._OpenPost:
    return mint._OpenPost(
        task=_kept_parked(),
        written=mint._WrittenOut(on_sent=None, held=None, clock=time.monotonic),
        held=None,
        started_at=time.monotonic(),
        waits_out_sync_mint=True,
    )


def _posts(scene: _Scene, post: mint._OpenPost) -> _Recording:
    posts = scene.recording({(True, _MINT_KEY): post, (False, _MINT_KEY): post})
    scene.monkeypatch.setattr(mint, "_open_mint_posts", posts)
    return posts


def _post_mint(scene: _Scene) -> Awaitable[Any]:
    return mint._post_mint(
        scene.no_calls("upstream"),
        _MINT_BODY,
        spec_id="spec_a",
        settings=scene.no_calls("settings"),
        deadline=CallDeadline.after(60.0),
    )


def _assert_not_sent(result: object) -> None:
    assert isinstance(result, ToolResult), result
    refusal = result.structured_content or {}
    assert refusal["code"] == "service_unavailable"
    assert refusal["retry_mode"] == "retry_after_delay"
    assert "elapsed_s" not in refusal["fix"]


async def _mint_post(scene: _Scene) -> None:
    held = _open_post()
    _posts(scene, held)
    scene.shut()

    call = LIFECYCLE.keep(asyncio.ensure_future(_post_mint(scene)))
    while not (call.done() or held.waiting):
        await asyncio.sleep(0)

    assert held.waiting == 0
    _assert_not_sent(await call)


async def _mint_post_second_pass(scene: _Scene) -> None:
    """A call joined to a POST that ends unwritten under the drain, while another POST
    of the request stays open, joins neither again."""
    joined, other = _open_post(), _open_post()
    posts = _posts(scene, joined)
    call = LIFECYCLE.keep(asyncio.ensure_future(_post_mint(scene)))
    while joined.waiting == 0:
        await asyncio.sleep(0)
    posts.update({(True, _MINT_KEY): other, (False, _MINT_KEY): other})
    scene.shut()

    joined.task.cancel()
    while not (call.done() or other.waiting):
        await asyncio.sleep(0)

    assert other.waiting == 0
    _assert_not_sent(await call)


async def _mint_post_after_slot(scene: _Scene) -> None:
    """An outside call queued for the ledger's only slot, whose gate shuts while it
    waits, stops waiting when the slot frees, takes no slot and registers no POST."""
    ledger = MintLedger()
    holder = HeldMint(request_key="holder", started_at=0.0, answer_by=1e12, expires_at=1e12)
    ledger._held.append(holder)
    scene.monkeypatch.setattr(mint, "_mint_ledger", ledger)
    scene.monkeypatch.setattr(mint, "_open_mint_posts", scene.recording({}))
    with use_call_budget(EXTERNAL_CALL_BUDGET):
        call = LIFECYCLE.keep(
            asyncio.ensure_future(
                mint._post_mint(
                    scene.no_calls("upstream"),
                    _MINT_BODY,
                    spec_id="spec_a",
                    settings=DataMcpSettings(),
                    deadline=CallDeadline.after(42.0),
                )
            )
        )
    while not ledger._queue:
        await asyncio.sleep(0)
    scene.shut()

    ledger.release(holder)

    _assert_not_sent(await call)
    assert ledger._held == []


async def _background_mint(scene: _Scene) -> None:
    scene.shut()

    result = await mint.posted_in_background(scene.no_calls("mint"), spec_id="spec_a")

    _assert_not_sent(result)


async def _early_mint_offer(scene: _Scene) -> None:
    early = EarlyMints(send=scene.no_calls("get_data"), max_concurrent=4, settle_s=3.0)
    scene.record(early)
    scene.shut()

    with scene.caplog.at_level(logging.WARNING, logger=early_mint.__name__):
        early.offer(cast("Any", SimpleNamespace(workflow=object())))

    assert [r.getMessage() for r in scene.caplog.records if r.name == early_mint.__name__] == [
        "early mint: an offer after shutdown started nothing"
    ]


async def _label_read(scene: _Scene) -> None:
    """A step naming a value by label, whose column's values are held, with its labels
    kept and a read of them in flight."""
    read_labels = scene.no_calls("graph labels")
    resolver = LabelResolver("compare", scene.no_calls("describe_frame"), read_labels)
    resolver.hold(_DERIVED_REF, "donor", ("country/GBR",))
    runner = runner_holder.get() if runner_holder.is_set() else None
    cached = (
        read_labels,
        runner,
        (_DERIVED_REF["spec_id"], _DERIVED_REF["content_version"], "donor"),
    )
    scene.monkeypatch.setattr(
        steps_labels,
        "_LABELS_CACHE",
        scene.recording({cached: {"country/GBR": "United Kingdom"}}),
    )
    flight = steps_labels._LABEL_READS
    scene.monkeypatch.setattr(flight, "_tasks", {})
    flight.start(cached, _parked)
    scene.monkeypatch.setattr(flight, "_tasks", scene.recording(flight._tasks))
    scene.shut()

    answer = await resolver.value(_DERIVED_REF, "donor", "United Kingdom")

    assert isinstance(answer, OpResult)
    assert answer.code == "service_unavailable"


async def _flight(scene: _Scene) -> None:
    flight: SingleFlight[str, Any] = SingleFlight(on_failure=None)
    flight.start("key", _parked)
    scene.monkeypatch.setattr(flight, "_tasks", scene.recording(flight._tasks))
    scene.shut()

    with pytest.raises(FlightClosedError):
        flight.start("key", scene.no_calls("work"))


@pytest.mark.parametrize(
    "entry",
    [
        _place_read,
        _card_write,
        _rolling_check,
        _kept_window,
        _live_refresh,
        _statistics_read,
        _mint_post,
        _mint_post_second_pass,
        _mint_post_after_slot,
        _background_mint,
        _early_mint_offer,
        _label_read,
        _flight,
    ],
    ids=lambda entry: entry.__name__.strip("_"),
)
async def test_a_shut_gate_answers_closed_before_any_lookup(
    entry: Callable[[_Scene], Awaitable[None]],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    scene = _Scene(log=[], calls=[], monkeypatch=monkeypatch, caplog=caplog)
    try:
        await entry(scene)

        assert (scene.log, scene.calls) == ([], [])
    finally:
        await LIFECYCLE.close()
