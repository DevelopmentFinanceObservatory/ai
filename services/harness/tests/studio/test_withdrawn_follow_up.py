"""A follow-up on data dfo-apis withdrew since an earlier turn used it
(`harness.turn.conversation.withdrawals`), over the Studio routes."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from typing import Any

import httpx2
import pytest
from common.apis.client import LiveApisClient
from common.apis.errors import LiveApisError
from harness.settings import HistorySettings
from harness.turn.conversation.digest import DRAWN_CARD
from harness.turn.conversation.state import ConversationState, next_manifest
from harness.turn.conversation.store.store import StudioStore
from harness.turn.conversation.withdrawals import (
    ANSWER_WITHHELD,
    CARD_WITHHELD,
    ApisWithdrawals,
    CitedVersion,
    withdrawn_since,
)
from harness.wire.cards import CompositionActor, CompositionBlock
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine
from testkit.harness.scripted import SCRIPTED_CV, SCRIPTED_SPEC
from testkit.harness.scripted_genai import Reply, Request, call_part, text_part, usage_metadata
from testkit.harness.scripted_tools import (
    CannedSearch,
    chart,
    definite_envelope,
    fetch_call,
    make_charts_call,
    search_call,
)
from testkit.harness.studio_routes import (
    frame_for,
    orchestrator_app,
    stream,
    studio_client,
    turn_body,
)
from testkit.harness.turn_driver import CONVERSATION

_CARD = "cmp_scripted0002"
_READ = {"spec_id": SCRIPTED_SPEC, "content_version": SCRIPTED_CV}


class _Apis:
    """dfo-apis, which withdrew the versions `gone` holds."""

    def __init__(self) -> None:
        self.gone: set[str] = set()
        self.asked: list[tuple[str, str]] = []

    async def __call__(self, dataset_id: str, content_version: str) -> bool:
        self.asked.append((dataset_id, content_version))
        return content_version in self.gone


def _answer(words: str) -> Reply:
    return Reply(chunks=[[text_part(words)]], usage=usage_metadata(prompt=500, candidates=10))


def _sent(request: Request) -> str:
    return json.dumps([c.model_dump(mode="json", exclude_none=True) for c in request.content_list])


async def _card_lineage(engine: AsyncEngine, *, retrieval: str) -> None:
    """The lineage of `_CARD`, a calculation on `retrieval`."""
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO conversation_card_lineage "
                "(conversation, component_id, spec_id, content_version, members) "
                "SELECT id, :card, CAST(:spec AS text), 'cv_calculated', "
                "json_build_array(json_build_object("
                "'spec_id', :spec, 'content_version', CAST(:cv AS text))) FROM conversations"
            ),
            {"card": _CARD, "spec": SCRIPTED_SPEC, "cv": retrieval},
        )


@pytest.mark.parametrize("arm", ["digest", "full"])
async def test_a_follow_up_reads_no_figure_of_data_withdrawn_since(
    pg_engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch, arm: str
) -> None:
    """The second turn used no data of its own and may repeat the first's figure, so both
    answers go. The turn that learnt of the withdrawal is read by the one after it."""
    monkeypatch.setenv("STUDIO_HISTORY", arm)
    apis = _Apis()
    app, model = orchestrator_app(
        search_call("life expectancy"),
        fetch_call(),
        make_charts_call(chart(frame_for(), title="Kenya reached 63.6")),
        _answer("It was 63.6 years."),
        _answer("As I said, 63.6 years."),
        Reply(chunks=[[call_part("recall", {"part": "canvas"})]]),
        Reply(chunks=[[call_part("recall", {"part": "canvas", "component_id": _CARD})]]),
        Reply(chunks=[[call_part("remove_cards", {"component_ids": [_CARD]})]]),
        _answer("That data was withdrawn."),
        _answer("Yes."),
        resolver=CannedSearch(definite_envelope()),
        engine=pg_engine,
        history=HistorySettings(),
        is_withdrawn=apis,
    )
    async with studio_client(app) as client:

        async def ask(message: str) -> list[str]:
            before = len(model.requests)
            await stream(client, "/api/studio/turn", turn_body(message))
            return [_sent(request) for request in model.requests[before:]]

        await ask("Life expectancy in Kenya?")
        await _card_lineage(pg_engine, retrieval=SCRIPTED_CV)
        (kept,) = await ask("Say it again")
        assert "63.6" in kept

        apis.gone = {SCRIPTED_CV}
        learnt = await ask("And once more?")
        assert len(learnt) == 4
        assert not [request for request in learnt if "63.6" in request]
        assert "Life expectancy in Kenya?" in learnt[0]
        assert learnt[0].count(ANSWER_WITHHELD) == 2
        assert learnt[-1].count(CARD_WITHHELD) == 2

        apis.asked.clear()
        (later,) = await ask("Is it gone?")
        assert "63.6" not in later
        assert "That data was withdrawn." in later
        assert apis.asked == [(SCRIPTED_SPEC, "cv_calculated")]

    async with pg_engine.connect() as conn:
        chains = (
            await conn.execute(
                text(
                    "SELECT record -> 'usage' ->> 'history_chain' FROM conversation_turns "
                    "ORDER BY 1"
                )
            )
        ).scalars()
        assert ("reset:data_withdrawn" in set(chains)) == (arm == "full")


async def test_the_stored_answer_stays_and_a_reload_still_withholds_it(
    pg_engine: AsyncEngine,
) -> None:
    apis = _Apis()
    first, _ = orchestrator_app(
        search_call("life expectancy"),
        fetch_call(),
        _answer("It was 63.6 years."),
        _answer("It is gone."),
        resolver=CannedSearch(definite_envelope()),
        engine=pg_engine,
        is_withdrawn=apis,
    )
    async with studio_client(first) as client:
        await stream(client, "/api/studio/turn", turn_body("Life expectancy in Kenya?"))
        apis.gone = {SCRIPTED_CV}
        await stream(client, "/api/studio/turn", turn_body("Again?"))
    second, model = orchestrator_app(
        _answer("Yes."), store=StudioStore(pg_engine), is_withdrawn=_Apis()
    )
    async with studio_client(second) as client:
        await stream(client, "/api/studio/turn", turn_body("Really?"))
    assert "63.6" not in _sent(model.requests[0])
    async with pg_engine.connect() as conn:
        stored = (
            await conn.execute(text("SELECT CAST(record AS text) FROM conversation_turns"))
        ).scalars()
        assert any("It was 63.6 years." in record for record in stored)


async def _never(_dataset_id: str, _version: str) -> bool:
    await asyncio.Event().wait()
    return True


async def _refused(_dataset_id: str, _version: str) -> bool:
    raise LiveApisError(status=503, code="unavailable", retryable=True)


@pytest.mark.parametrize("silent", [_never, _refused])
async def test_a_version_no_answer_comes_for_is_left_as_it_is(
    silent: Callable[[str, str], Awaitable[bool]],
) -> None:
    async def is_withdrawn(dataset_id: str, version: str) -> bool:
        return True if version == "cv_gone" else await silent(dataset_id, version)

    gone = CitedVersion("ds_a", "cv_gone", turn=1)
    found = await withdrawn_since(
        [gone, CitedVersion("ds_a", "cv_silent", turn=1)],
        is_withdrawn,
        known={},
        budget_s=0.05,
    )
    assert found == {gone.key: [gone]}


@pytest.mark.parametrize(
    ("status", "code", "withdrawn"),
    [
        (410, "version_withdrawn", True),
        (410, "version_replaced", True),
        (410, "version_expired", False),
        (404, "version_unknown", False),
    ],
)
async def test_only_a_withdrawal_counts_as_one(status: int, code: str, withdrawn: bool) -> None:
    def answer(_request: httpx2.Request) -> httpx2.Response:
        body: dict[str, Any] = {
            "type": f"https://developmentfinance.org/problems/{code}",
            "title": code,
            "status": status,
            "detail": code,
            "code": code,
            "action": "stop",
        }
        return httpx2.Response(
            status, json=body, headers={"content-type": "application/problem+json"}
        )

    client = LiveApisClient(
        base_url="http://apis.test", transport=httpx2.MockTransport(answer), max_attempts=1
    )
    asks = ApisWithdrawals(base_url="http://apis.test", client=client)
    cited = [CitedVersion("ds_a", "cv_a", turn=1)]
    assert bool(await withdrawn_since(cited, asks, known={})) is withdrawn
    await asks.aclose()


def _state() -> ConversationState:
    """Turn 1 drew a card, turn 2 changed its years into another card, and turn 3 learnt that
    the first card's data was withdrawn."""
    titled = {"title": "Kenya reached 63.6"}
    state = ConversationState(
        conversation_id="c",
        turn_index=3,
        turns=[
            {"user": "Kenya?", "assistant": "63.6.", "cards": [{"component_id": "a", **titled}]},
            {
                "user": "Changed Kenya reached 63.6 to 2010.",
                "assistant": "Done.",
                "card_change": {"component_id": "a", "kind": "window"},
                "cards": [{"component_id": "b", **titled}],
            },
        ],
        components={
            cid: {"type": "line_chart", DRAWN_CARD: {"revision": 1}, **titled} for cid in "ab"
        },
    )
    blocks = [
        CompositionBlock.model_validate(
            {"component_id": cid, "type": "line_chart", "revision": 1, "pinned": False, **titled}
        )
        for cid in "ab"
    ]
    state.composition = next_manifest(None, blocks, actor=CompositionActor.MODEL)
    return state


def test_no_view_names_a_withheld_card_and_none_reads_its_figures_back() -> None:
    state = _state()
    assert [card["component_id"] for card in state.canvas_cards()] == ["a", "b"]
    state.note_withdrawn(
        "ds/cv", [CitedVersion("ds", "cv", component_id=component_id) for component_id in "ab"]
    )
    assert state.canvas_cards() == []
    views = [state.conversation_digest_state(), state.canvas_summary_state(focus="a")]
    assert "63.6" not in json.dumps(views)
    # A change of the card made after the withdrawal was known is read, but for its title.
    state.turns.append(state.turns[1])
    digest = state.conversation_digest_state()
    assert digest is not None
    assert digest["turns"][-1]["assistant"] == "Done."
    assert "63.6" not in json.dumps(digest)


async def test_a_plan_s_reads_are_cited_by_the_turn_that_ran_it(pg_engine: AsyncEngine) -> None:
    app, _ = orchestrator_app(_answer("It was 63.6."), engine=pg_engine)
    async with studio_client(app) as client:
        await stream(client, "/api/studio/turn", turn_body("Life expectancy in Kenya?"))
    async with pg_engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO runs (conversation, run_id, record) SELECT id, 'run_1', "
                "CAST(:record AS jsonb) FROM conversations"
            ),
            {"record": json.dumps({"manifest": {"entries": [_READ]}})},
        )
        await conn.execute(
            text(
                "UPDATE conversation_turns SET record = record || "
                '\'{"plans": [{}, {"run_id": "run_1"}]}\''
            )
        )
    store = StudioStore(pg_engine)
    (principal,) = {key[0] for key in app.state.studio.store._runtime}
    await store.load(principal, CONVERSATION)
    assert await store.cited_versions(principal, CONVERSATION) == [
        CitedVersion(SCRIPTED_SPEC, SCRIPTED_CV, turn=1)
    ]
