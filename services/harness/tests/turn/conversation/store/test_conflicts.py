"""Writers that touch different parts of a conversation commit side by side.

Each instance is a `StudioStore` over an engine of its own (its own pool of
two connections, as a deployed instance has), all on one Postgres schema
(the `pg_engine` fixture's). A heartbeat renewal, a fenced card write, a
canvas edit, a cancel and run-ledger writes on one conversation all commit, and
none retries or is refused. Two claims on one turn state still conflict.
"""

from __future__ import annotations

import asyncio
import dataclasses
import weakref
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta

import pytest
from harness.pipeline.execution.ledger import (
    PlanApproval,
    SourcePolicy,
    Start,
    idempotency_key,
    new_run,
)
from harness.pipeline.surface.context import current_conversation_key
from harness.turn.conversation.state import ConversationState, next_manifest
from harness.turn.conversation.store import store as conversation_store
from harness.turn.conversation.store.serialize import assign_changed, shallow_copy
from harness.turn.conversation.store.standing import ConversationStale, Renewal
from harness.turn.conversation.store.store import StudioStore
from harness.turn.conversation.usage import TurnUsage
from harness.turn.ledger import StudioRunLedger
from harness.wire.cards import (
    ComponentType,
    CompositionActor,
    CompositionBlock,
    CompositionManifest,
)
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from ....support.studio.store_clock import StoreClock
from ....support.turn.turn_ledger import (
    another_engine,
)

PRINCIPAL = "principal"
CONVERSATION = "conv_01conflict0"
ROUNDS = 40


@pytest.fixture
async def engines(pg_engine: AsyncEngine) -> AsyncIterator[list[AsyncEngine]]:
    """Three instances' engines on one database schema."""
    others = [await another_engine(pg_engine) for _ in range(2)]
    try:
        yield [pg_engine, *others]
    finally:
        for engine in others:
            await engine.dispose()


def _store(engine: AsyncEngine, *, clock: StoreClock | None = None) -> StudioStore:
    return StudioStore(
        engine,
        **(clock.store_kwargs if clock is not None else {}),
    )


def _block(component_id: str) -> CompositionBlock:
    return CompositionBlock(
        component_id=component_id, revision=1, type=ComponentType.LINE_CHART, title=component_id
    )


def _adding(component_id: str):
    def mutate(manifest: CompositionManifest | None, _components: object) -> CompositionManifest:
        blocks = [*(manifest.blocks if manifest else []), _block(component_id)]
        return next_manifest(manifest, blocks, actor=CompositionActor.USER)

    return mutate


def _final_text(text: str):
    def change(conversation: ConversationState) -> bool:
        conversation.turn.final_text = text
        return True

    return change


def _candidate(task: str):
    at = datetime.now(UTC)
    return new_run(
        idempotency_key=idempotency_key(caller=PRINCIPAL, conversation_id=CONVERSATION, task=task),
        submission_digest="d" * 64,
        authorisation=PlanApproval(
            source_policy=SourcePolicy(sources=("spec_" + "a" * 32,)),
            expires_at=at + timedelta(hours=1),
            plan_version=1,
            approved_revision="r" * 64,
            approver=PRINCIPAL,
            at=at,
        ),
        now=at,
    )


async def test_heartbeat_canvas_cancel_and_runs_commit_side_by_side(
    engines: list[AsyncEngine],
) -> None:
    """Instance A streams: it renews its lease, writes runs and makes the
    turn's fenced card write (`change_canvas`). Instance B edits the canvas
    and instance C presses Stop, over and over, at the same time. Every
    write lands; nothing raises."""
    owner, editor, stopper = (_store(engine) for engine in engines)
    state = await owner.create(PRINCIPAL, CONVERSATION)
    segment_id = owner.claim_segment(PRINCIPAL, CONVERSATION)
    state.begin_turn()
    await owner.save(PRINCIPAL, CONVERSATION)
    await editor.load(PRINCIPAL, CONVERSATION)
    ledger = StudioRunLedger(owner)

    async def heartbeat() -> list[Renewal]:
        return [await owner.renew(PRINCIPAL, CONVERSATION, segment_id) for _ in range(ROUNDS)]

    async def stream() -> None:
        token = current_conversation_key.set((PRINCIPAL, CONVERSATION))
        try:
            for index in range(ROUNDS):
                await owner.change_canvas(PRINCIPAL, CONVERSATION, _final_text(f"round {index}"))
                run = await ledger.admit(_candidate(f"t{index}"), submission={})
                await ledger.record(run.run.run_id, Start())
        finally:
            current_conversation_key.reset(token)

    async def edits() -> None:
        for index in range(ROUNDS):
            await editor.mutate_composition(PRINCIPAL, CONVERSATION, _adding(f"cmp_{index:03d}"))

    async def stops() -> list[bool]:
        return [await stopper.request_cancel(PRINCIPAL, CONVERSATION) for _ in range(ROUNDS)]

    renewals, _, _, cancels = await asyncio.wait_for(
        asyncio.gather(heartbeat(), stream(), edits(), stops()), timeout=60
    )

    assert all(renewal.held for renewal in renewals)
    assert any(renewal.stop_id is not None for renewal in renewals)
    assert all(cancels)
    reloaded = await _store(engines[0]).load(PRINCIPAL, CONVERSATION)
    assert reloaded is not None
    assert [block.component_id for block in reloaded.composition.blocks] == [
        f"cmp_{index:03d}" for index in range(ROUNDS)
    ]
    assert reloaded.turn.final_text == f"round {ROUNDS - 1}"
    assert reloaded.segment is not None and reloaded.segment.id == segment_id
    async with engines[0].connect() as conn:
        stop_id = (await conn.execute(text("SELECT stop_id FROM conversations"))).scalar_one()
    assert stop_id is not None
    token = current_conversation_key.set((PRINCIPAL, CONVERSATION))
    try:
        assert len(await ledger.unfinished()) == ROUNDS
    finally:
        current_conversation_key.reset(token)


async def test_a_turn_claim_after_another_instances_canvas_edit_is_not_refused(
    engines: list[AsyncEngine],
) -> None:
    """The case behind the `/turn` 409s. Instance A loads a conversation, B
    edits its canvas, then A claims a turn and saves. The claim lands, and
    B's edit is kept beside A's own card."""
    first, other, _ = (_store(engine) for engine in engines)
    state = await first.create(PRINCIPAL, CONVERSATION)
    await first.save(PRINCIPAL, CONVERSATION)
    await other.load(PRINCIPAL, CONVERSATION)
    await other.mutate_composition(PRINCIPAL, CONVERSATION, _adding("cmp_user"))

    first.claim_segment(PRINCIPAL, CONVERSATION)
    state.begin_turn()
    await first.save(PRINCIPAL, CONVERSATION)

    reloaded = await _store(engines[2]).load(PRINCIPAL, CONVERSATION)
    assert reloaded is not None and reloaded.turn_index == 1
    assert [block.component_id for block in reloaded.composition.blocks] == ["cmp_user"]


async def test_two_claims_on_one_turn_state_still_conflict(engines: list[AsyncEngine]) -> None:
    """Two instances load the same conversation and both claim a turn. The
    second save is refused, since its turn state is stale."""
    first, second, _ = (_store(engine) for engine in engines)
    await first.create(PRINCIPAL, CONVERSATION)
    await first.save(PRINCIPAL, CONVERSATION)
    await second.load(PRINCIPAL, CONVERSATION)

    first.claim_segment(PRINCIPAL, CONVERSATION)
    first.current(PRINCIPAL, CONVERSATION).begin_turn()
    second.claim_segment(PRINCIPAL, CONVERSATION)
    second.current(PRINCIPAL, CONVERSATION).begin_turn()
    await first.save(PRINCIPAL, CONVERSATION)

    with pytest.raises(ConversationStale):
        await second.save(PRINCIPAL, CONVERSATION)


async def test_a_claim_racing_a_live_owners_renewal_is_refused(
    engines: list[AsyncEngine],
) -> None:
    """B loaded the conversation after A's lease had expired and claimed it in
    memory, but A's heartbeat renewed the lease before B's claim committed.
    B's claim is refused, so two instances never both hold the lease."""
    clock = await StoreClock.start(engines[0])
    owner = _store(engines[0], clock=clock)
    taker = _store(engines[1], clock=clock)
    await owner.create(PRINCIPAL, CONVERSATION)
    segment_id = owner.claim_segment(PRINCIPAL, CONVERSATION)
    await owner.save(PRINCIPAL, CONVERSATION)

    await clock.advance(50)  # past the 45 s TTL
    await taker.load(PRINCIPAL, CONVERSATION)
    taker.claim_segment(PRINCIPAL, CONVERSATION)
    assert (await owner.renew(PRINCIPAL, CONVERSATION, segment_id)).held

    with pytest.raises(ConversationStale):
        await taker.save(PRINCIPAL, CONVERSATION)


def test_a_canvas_write_keeps_the_spec_uses_its_turn_noted_meanwhile() -> None:
    """A canvas write commits its copy's turn usage. A spec use the live state
    noted while the copy was out is kept beside the copy's own."""
    live = ConversationState(conversation_id="conv-usage")
    live.turn.usage = TurnUsage(trace_id="tr_1", fetched_specs=["spec_a"])
    work, base = shallow_copy(live), shallow_copy(live)
    live.note_spec_use("fetched", "spec_b")
    live.note_spec_use("drawn", "spec_c")
    work.note_spec_use("fetched", "spec_d")
    work.turn.usage = dataclasses.replace(work.turn.usage, carried_tokens=7)

    assign_changed(live, work, base)

    assert live.turn.usage.carried_tokens == 7
    assert live.turn.usage.fetched_specs == ["spec_a", "spec_d", "spec_b"]
    assert live.turn.usage.drawn_specs == ["spec_c"]


def test_a_canvas_write_keeps_the_chain_reset_its_turn_noted_meanwhile() -> None:
    """A canvas write whose copy was taken before the turn's orchestrator
    reset the chain (`CarriedHistory.reset`) keeps the reset, so the turn's
    line names the opening its request sent."""
    live = ConversationState(conversation_id="conv-reset")
    live.turn.usage = TurnUsage(trace_id="tr_1", history_chain="extended", carried_tokens=9040)
    work, base = shallow_copy(live), shallow_copy(live)
    live.turn.usage.history_chain = "reset:model_changed"
    live.turn.usage.carried_tokens = None
    work.note_spec_use("fetched", "spec_a")

    assign_changed(live, work, base)

    assert live.turn.usage.fetched_specs == ["spec_a"]
    assert (live.turn.usage.history_chain, live.turn.usage.carried_tokens) == (
        "reset:model_changed",
        None,
    )


async def test_an_instance_keeps_few_idle_conversations_and_each_one_in_use(
    pg_engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A conversation a request holds or awaits keeps its lock and live state however many
    others are opened meanwhile. Each idle one past the limit is freed and loads again."""
    monkeypatch.setattr(conversation_store, "IDLE_CONVERSATIONS_KEPT", 2)
    store = _store(pg_engine)

    held = store.lock_for(PRINCIPAL, "conv_held")
    await held.acquire()
    live = await store.create(PRINCIPAL, "conv_held")
    waiting = asyncio.create_task(store.lock_for(PRINCIPAL, "conv_held").acquire())
    await asyncio.sleep(0)

    idle = []
    for number in range(5):
        async with store.lock_for(PRINCIPAL, f"conv_idle{number}"):
            idle.append(weakref.ref(await store.create(PRINCIPAL, f"conv_idle{number}")))

    assert sum(state() is not None for state in idle) <= 2
    assert store.current(PRINCIPAL, "conv_held") is live
    held.release()
    await waiting
    assert store.lock_for(PRINCIPAL, "conv_held") is held
    held.release()
    assert store.current(PRINCIPAL, "conv_idle0") is None
    assert await store.load(PRINCIPAL, "conv_idle0") is not None
