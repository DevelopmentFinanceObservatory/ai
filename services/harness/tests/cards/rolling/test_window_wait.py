"""How long a card with a relative period waits for the window its dataset was fetched with."""

from __future__ import annotations

import asyncio

import httpx2
import pytest
from common.apis.client import LiveApisClient
from common.materialisation.records.record_lookup import reset_record_lookup, set_record_lookup
from harness.cards.rolling import cards as rolling_cards
from harness.cards.rolling.cards import RollingCards, WindowUnread
from harness.studio.clients.resolver import WINDOW_PENDING_MESSAGE, WINDOW_UNKNOWN_MESSAGE
from harness.studio.clients.summaries import card_withheld_words
from testkit.derives import recording
from testkit.stub_transport import StubTransport
from testkit.v2_contract import dataset, problem_response

from ...support.cards.rolling_cards import REPORTERS, Platform

pytestmark = pytest.mark.usefixtures("native_readers")

_SPEC = "spec_" + "a" * 32
_APIS = "http://apis.test"
_INTENT = {
    "type": "line_chart",
    "frame_ref": {"spec_id": _SPEC},
    "select": {"reporter": list(REPORTERS)},
    "title": "Growth by reporter",
    "window": {
        "start": {"anchor": "latest", "offset": -2},
        "end": {"anchor": "latest", "offset": 0},
    },
}


async def test_a_window_read_that_runs_long_is_refused_and_answers_the_repeat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The card is withheld to be asked for again, in Studio's words for a window not read
    yet. The read goes on, so the repeat is written with no second read."""
    monkeypatch.setattr(rolling_cards, "WINDOW_WAIT_S", 0.05)
    answer = asyncio.Event()
    asked: list[str] = []
    recorded = recording("sources").exchanges[0]["reply"]["body"]["definition"]
    definition = {**recorded, "window": {"kind": "range", "from": 2018}}

    async def reply(request: httpx2.Request) -> httpx2.Response:
        asked.append(request.url.path)
        await answer.wait()
        return httpx2.Response(200, json=dataset(_SPEC, definition=definition))

    set_record_lookup(
        LiveApisClient(base_url=_APIS, transport=StubTransport(reply, apis=_APIS), max_attempts=1)
    )
    cards, platform = RollingCards(), Platform()

    async def admit() -> dict[str, object]:
        admitted = await cards.admit(
            {"intent": _INTENT}, read_view=platform.view, read_stored=platform.stored
        )
        return admitted.args["intent"]

    try:
        async with asyncio.timeout(10):
            with pytest.raises(WindowUnread) as withheld:
                await admit()
            answer.set()
            repeated = await admit()
    finally:
        await reset_record_lookup()

    assert withheld.value.code == "service_unavailable"
    assert card_withheld_words(withheld.value)["message"] == WINDOW_PENDING_MESSAGE, (
        WINDOW_UNKNOWN_MESSAGE
    )
    assert repeated == _INTENT
    assert asked == [f"/v2/datasets/{_SPEC}"]


async def test_a_dataset_dfo_apis_refuses_to_describe_leaves_its_window_unknown() -> None:
    """The same read is refused each time, so Studio says to name the periods outright."""
    set_record_lookup(
        LiveApisClient(
            base_url=_APIS,
            transport=StubTransport(lambda _: problem_response("identity_quarantined"), apis=_APIS),
            max_attempts=1,
        )
    )
    platform = Platform()
    try:
        with pytest.raises(WindowUnread) as withheld:
            await RollingCards().admit(
                {"intent": _INTENT}, read_view=platform.view, read_stored=platform.stored
            )
    finally:
        await reset_record_lookup()

    assert withheld.value.code == "frame_unavailable"
    assert card_withheld_words(withheld.value)["message"] == WINDOW_UNKNOWN_MESSAGE


@pytest.mark.parametrize(
    "args",
    [
        pytest.param({}, id="no-intent"),
        pytest.param(
            {"intent": {**_INTENT, "frame_ref": {"spec_id": "life", "content_version": "1"}}},
            id="malformed-pair",
        ),
        pytest.param(
            {"intent": {**_INTENT, "frame_ref": {"spec_id": "life"}}}, id="malformed-dataset"
        ),
    ],
)
async def test_a_write_naming_no_frame_it_can_read_is_left_for_the_platform_to_judge(
    args: dict[str, object],
) -> None:
    platform = Platform()

    admitted = await RollingCards().admit(
        args, read_view=platform.view, read_stored=platform.stored
    )

    assert admitted.args == args
