"""`harness.db.plan_rewrite` over conversations the harness's own writers stored.

Each conversation holds a corpus plan approved and run: its `run_plans` row, its
run, submission and key (`harness.run_ledger.admit_on`), the approved plan as the
`approve` node stores it in a turn's state (an escaped JSON string), and a planner
record naming the plan by its 12-character prefix. `_MOVED` is a target form that
changes one step's argument, so the plan's revision moves.
"""

from __future__ import annotations

import copy
import io
import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from executor.ledger import (
    RequestAuthorisation,
    SourcePolicy,
    idempotency_key,
    stored_run,
    submission_content,
    submission_digest,
)
from executor.run import ApprovedWork, Submission, approved_work, run_candidate
from harness.conversation import ledger_conversation_id
from harness.db import plan_rewrite
from harness.db.plan_rewrite import BACKUP_TABLE, TABLES, Mode, Targets
from harness.run_ledger import admit_on, store_plan_on
from harness.studio_store import SEGMENT_TTL_S, SegmentLost, StudioStore
from planner.legacy_steps import legacy_revision
from planner.plan import Plan, plan_revision
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from ..store_clock import StoreClock

_CORPUS = json.loads(
    (Path(__file__).parents[1] / "fixtures" / "legacy_compiled_plans.json").read_text()
)
_PRINCIPAL = "user-1"
_APPROVED_AT = datetime(2026, 11, 30, tzinfo=UTC)
_ADMITTED_AT = datetime(2026, 11, 30, 1, tzinfo=UTC)
_SPEC = "spec_" + "0" * 32


def _entry_naming(tool: str) -> dict[str, Any]:
    return next(
        entry
        for entry in _CORPUS
        if any(step["tool"]["name"] == tool for step in entry["plan"]["workflow"]["steps"])
    )


def _first_get_data(value: dict[str, Any]) -> dict[str, Any]:
    """`value`, a plan or a submission, with its first `get_data` step reading `_SPEC`."""
    moved = copy.deepcopy(value)
    step = next(s for s in moved["workflow"]["steps"] if s["tool"]["name"] == "get_data")
    step["args"]["spec_id"] = _SPEC
    return moved


_MOVED = Targets(plan=_first_get_data, submission=_first_get_data)


@dataclass(frozen=True)
class Seeded:
    pk: int
    conversation_id: str
    revision: str
    run_id: str
    segment_id: str
    store: StudioStore


async def _seed(
    engine: AsyncEngine,
    clock: StoreClock,
    conversation_id: str,
    *,
    tool: str = "sum_of",
    request: bool = False,
    note: str = "",
) -> Seeded:
    """A conversation holding one approved corpus plan, its run and its turn, with
    its lease lapsed. `request` admits the run under a request authorisation.
    `note` is prefixed to the revision in a field of the turn's state."""
    approved = Plan.model_validate(_entry_naming(tool)["plan"]).approve(at=_APPROVED_AT)
    revision = plan_revision(approved)
    ledger_id = ledger_conversation_id(_PRINCIPAL, conversation_id)
    work = approved_work(approved, approver=_PRINCIPAL, conversation_id=ledger_id)
    assert isinstance(work, ApprovedWork)
    record = run_candidate(
        work.submission,
        authorisation=work.authorisation,
        idempotency_key=work.idempotency_key,
        now=_ADMITTED_AT,
    )
    if request:
        digest = record.submission_digest
        record = record.model_copy(
            update={
                "authorisation": RequestAuthorisation(
                    source_policy=SourcePolicy.model_validate(
                        record.authorisation.source_policy.model_dump(mode="json")
                    ),
                    expires_at=_ADMITTED_AT + timedelta(minutes=10),
                    task="Total aid to Ethiopia",
                    recipe_id="total_of_two",
                    recipe_revision="r3",
                    graph_digest=digest,
                    limits={"steps": 8, "concurrent_steps": 2},
                    parameter_origins={},
                    at=_ADMITTED_AT,
                ),
                "idempotency_key": idempotency_key(
                    caller=_PRINCIPAL,
                    conversation_id=ledger_id,
                    task=f"direct:total_of_two:r3:{digest}",
                ),
            }
        )

    store = StudioStore(engine, **clock.store_kwargs)
    await store.create(_PRINCIPAL, conversation_id)
    segment_id = store.claim_segment(_PRINCIPAL, conversation_id)
    await store.save(_PRINCIPAL, conversation_id)
    async with store.fenced(_PRINCIPAL, conversation_id, segment_id) as (conn, pk):
        await admit_on(
            conn,
            pk,
            record,
            submission=json.loads(json.dumps(submission_content(work.submission))),
            now=_ADMITTED_AT,
        )
        await store_plan_on(conn, pk, revision, json.loads(approved.model_dump_json()))
        state = {"plan": approved.model_dump_json(), "note": f"{note}{revision}"}
        turn = (
            await conn.execute(
                text(
                    "INSERT INTO turn_cursors (conversation, turn_index, node, status, "
                    "inputs, state) VALUES (:pk, 0, 'end', 'done', CAST('{}' AS json), "
                    "CAST(:state AS json)) RETURNING id"
                ),
                {"pk": pk, "state": json.dumps(state)},
            )
        ).scalar_one()
        body = {"text": f"Plan {revision[:12]} (approved), status approved"}
        await conn.execute(
            text(
                "INSERT INTO agent_records (turn, seq, agent, kind, body) "
                "VALUES (:turn, 0, 'planner', 'digest', CAST(:body AS json))"
            ),
            {"turn": turn, "body": json.dumps(body)},
        )
    await clock.advance(SEGMENT_TTL_S + 1)
    return Seeded(pk, conversation_id, revision, record.run_id, segment_id, store)


async def _snapshot(engine: AsyncEngine) -> dict[str, list[str]]:
    """Every row of every table the tool reads, as JSON text, versions left out."""
    snapshot: dict[str, list[str]] = {}
    async with engine.connect() as conn:
        for table in TABLES:
            rows = await conn.execute(
                text(f"SELECT row_to_json(t)::text FROM {table.name} t ORDER BY 1")
            )
            snapshot[table.name] = [
                json.dumps(
                    {
                        key: value
                        for key, value in json.loads(row[0]).items()
                        if key not in ("version", "updated_at")
                    }
                )
                for row in rows
            ]
    return snapshot


async def _run(
    engine: AsyncEngine, mode: Mode, *, targets: Targets = plan_rewrite.CURRENT_TARGETS, **kw: Any
) -> tuple[int, dict[str, Any], list[dict[str, Any]]]:
    out = io.StringIO()
    status = await plan_rewrite.run(
        engine, mode=mode, targets=targets, time_sql=StoreClock.SQL, out=out, **kw
    )
    lines = [json.loads(line) for line in out.getvalue().splitlines()]
    return status, lines[-1], lines[:-1]


async def _all_text(engine: AsyncEngine) -> str:
    return json.dumps(await _snapshot(engine))


@pytest.fixture
async def clock(pg_engine: AsyncEngine) -> StoreClock:
    return await StoreClock.start(pg_engine)


async def test_a_moved_revision_is_rewritten_everywhere_and_its_run_rekeyed(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    seeded = await _seed(pg_engine, clock, "conversation-1")
    before = await _snapshot(pg_engine)

    status, summary, lines = await _run(pg_engine, Mode.DRY_RUN, targets=_MOVED)
    assert (status, summary["revisions_moving"], lines[0]["outcome"]) == (0, 1, "would_rewrite")
    assert await _snapshot(pg_engine) == before

    status, summary, _ = await _run(pg_engine, Mode.APPLY, targets=_MOVED)
    assert (status, summary["rewritten"], summary["runs_rekeyed"]) == (0, 1, 1)
    assert summary["digests_recomputed"] == 1
    everything = await _all_text(pg_engine)
    assert seeded.revision not in everything
    assert seeded.revision[:12] not in everything

    async with pg_engine.connect() as conn:
        revision, plan = (await conn.execute(text("SELECT revision, plan FROM run_plans"))).one()
        record, submission = (await conn.execute(text("SELECT record, submission FROM runs"))).one()
        keys = (await conn.execute(text("SELECT idempotency_key, run_id FROM run_keys"))).all()
        state, body = (
            await conn.execute(
                text(
                    "SELECT c.state::text, a.body::text FROM turn_cursors c "
                    "JOIN agent_records a ON a.turn = c.id"
                )
            )
        ).one()
        lease = (await conn.execute(text("SELECT lease_segment_id FROM conversations"))).scalar()
    moved = _first_get_data(json.loads(json.dumps(plan)))
    assert revision == legacy_revision(plan) == plan_revision(Plan.model_validate(plan))
    assert plan == moved
    assert revision != seeded.revision
    assert Plan.model_validate_json(json.loads(state)["plan"]).approved_revision == revision
    assert f"Plan {revision[:12]} " in json.loads(body)["text"]
    run = stored_run(record)
    assert run.submission_digest == submission_digest(
        submission=Submission.model_validate(submission),
        source_policy=run.authorisation.source_policy,
    )
    ledger_id = ledger_conversation_id(_PRINCIPAL, seeded.conversation_id)
    key = idempotency_key(caller=_PRINCIPAL, conversation_id=ledger_id, task=f"plan:{revision}")
    assert (run.idempotency_key, keys) == (key, [(key, seeded.run_id)])
    assert lease is None

    after = await _snapshot(pg_engine)
    status, summary, _ = await _run(pg_engine, Mode.APPLY, targets=_MOVED)
    assert (status, summary["revisions_moving"], summary["rewritten"]) == (0, 0, 0)
    assert await _snapshot(pg_engine) == after


async def test_at_this_release_nothing_moves_and_every_byte_stays(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    for index, tool in enumerate(("sum_of", "quotient_of", "share_of", "growth", "rank")):
        await _seed(pg_engine, clock, f"conversation-{index}", tool=tool)
    before = await _snapshot(pg_engine)

    for mode in (Mode.COUNT, Mode.DRY_RUN, Mode.APPLY):
        status, summary, lines = await _run(pg_engine, mode)
        assert (status, summary["revisions_moving"], summary["model_drift"]) == (0, 0, 0)
        assert (summary["conversations"], summary["idle"], lines) == (5, 5, [])
        assert summary["plans_read"] == 5
        assert summary["legacy_shapes"]["run_plans.plan"] > 0
    assert await _snapshot(pg_engine) == before


async def test_a_plan_the_live_model_hashes_otherwise_is_drift_and_left_whole(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    seeded = await _seed(pg_engine, clock, "conversation-1")
    entry = _entry_naming("compare")
    accepting = copy.deepcopy(entry["plan"])
    requirement = next(
        r for r in accepting["evidence_requirements"] if r.get("kind") == "comparison"
    )
    requirement["accept_provider_difference"] = True
    async with pg_engine.begin() as conn:
        await store_plan_on(conn, seeded.pk, legacy_revision(accepting), accepting)
    before = await _snapshot(pg_engine)

    for mode in (Mode.COUNT, Mode.APPLY):
        status, summary, lines = await _run(pg_engine, mode, targets=_MOVED)
        assert (status, summary["model_drift"], summary["rewritten"]) == (1, 1, 0)
        assert summary["remainder"] == {"model_drift": [seeded.pk]}
        assert lines[0]["reason"] == "model_drift"
    assert await _snapshot(pg_engine) == before


async def test_a_run_whose_digest_does_not_recompute_is_left_whole(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    seeded = await _seed(pg_engine, clock, "conversation-1")
    async with pg_engine.begin() as conn:
        await conn.execute(
            text(
                "UPDATE runs SET record = jsonb_set(record, '{submission_digest}', "
                "to_jsonb(repeat('0', 64)))"
            )
        )
    before = await _snapshot(pg_engine)

    status, summary, _ = await _run(pg_engine, Mode.APPLY, targets=_MOVED)

    assert (status, summary["verify_failed"]) == (1, 1)
    assert summary["remainder"] == {"verify_failed": [seeded.pk]}
    assert await _snapshot(pg_engine) == before


async def test_a_live_lease_is_busy_and_a_lapsed_one_is_cleared_from_its_holder(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    lapsed = await _seed(pg_engine, clock, "conversation-1")
    live = StudioStore(pg_engine, **clock.store_kwargs)
    await live.create(_PRINCIPAL, "conversation-2")
    live.claim_segment(_PRINCIPAL, "conversation-2")
    await live.save(_PRINCIPAL, "conversation-2")

    status, summary, _ = await _run(pg_engine, Mode.APPLY, targets=_MOVED)

    busy = (await _pk(pg_engine, "conversation-2"),)
    assert (status, summary["busy"], summary["rewritten"]) == (3, 1, 1)
    assert summary["remainder"] == {"busy": list(busy)}
    renewal = await lapsed.store.renew(_PRINCIPAL, lapsed.conversation_id, lapsed.segment_id)
    assert renewal.held is False
    with pytest.raises(SegmentLost):
        async with lapsed.store.fenced(_PRINCIPAL, lapsed.conversation_id, lapsed.segment_id):
            pass


async def _pk(engine: AsyncEngine, conversation_id: str) -> int:
    async with engine.connect() as conn:
        return (
            await conn.execute(
                text("SELECT id FROM conversations WHERE conversation_id = :c"),
                {"c": conversation_id},
            )
        ).scalar_one()


async def test_a_request_runs_key_moves_with_its_digest(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    seeded = await _seed(pg_engine, clock, "conversation-1", request=True)

    status, summary, _ = await _run(pg_engine, Mode.APPLY, targets=_MOVED)

    assert (status, summary["request_runs"], summary["runs_rekeyed"]) == (0, 1, 1)
    async with pg_engine.connect() as conn:
        record = (await conn.execute(text("SELECT record FROM runs"))).scalar_one()
        keys = (await conn.execute(text("SELECT idempotency_key FROM run_keys"))).scalars().all()
    ledger_id = ledger_conversation_id(_PRINCIPAL, seeded.conversation_id)
    key = idempotency_key(
        caller=_PRINCIPAL,
        conversation_id=ledger_id,
        task=f"direct:total_of_two:r3:{record['submission_digest']}",
    )
    assert (record["idempotency_key"], keys) == (key, [key])


async def test_a_revision_inside_an_escaped_run_of_hex_is_refused(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    # `json.dumps` writes the "é" as `é`, so the revision sits in a longer run
    # of hex digits that the text pass cannot bound.
    seeded = await _seed(pg_engine, clock, "conversation-1", note="é")
    before = await _snapshot(pg_engine)

    status, summary, _ = await _run(pg_engine, Mode.APPLY, targets=_MOVED)

    assert (status, summary["token_mismatch"]) == (1, 1)
    assert summary["remainder"] == {"token_mismatch": [seeded.pk]}
    assert await _snapshot(pg_engine) == before


async def test_a_restore_brings_back_every_byte_and_drop_backup_removes_the_images(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    await _seed(pg_engine, clock, "conversation-1")
    before = await _snapshot(pg_engine)
    _, applied, _ = await _run(pg_engine, Mode.APPLY, targets=_MOVED)
    assert await _snapshot(pg_engine) != before

    status, summary, _ = await _run(pg_engine, Mode.RESTORE, restore_id=applied["rewrite_id"])
    assert (status, summary["rewritten"]) == (0, 1)
    restored = await _snapshot(pg_engine)
    assert _without_lease(restored) == _without_lease(before)

    status, summary, lines = await _run(pg_engine, Mode.RESTORE, restore_id=applied["rewrite_id"])
    assert (status, lines[0]["reason"]) == (1, "moved_since")
    assert await _snapshot(pg_engine) == restored

    assert (await _run(pg_engine, Mode.DROP_BACKUP))[0] == 0
    async with pg_engine.connect() as conn:
        held = (
            await conn.execute(text("SELECT to_regclass(:name)"), {"name": BACKUP_TABLE})
        ).scalar()
    assert held is None


def _without_lease(snapshot: Mapping[str, list[str]]) -> dict[str, list[str]]:
    """`snapshot` with the conversations' lease columns left out, which an apply
    clears and a restore leaves cleared."""
    lease = ("lease_segment_id", "lease_owner", "lease_expires_at")
    return {
        **snapshot,
        "conversations": [
            json.dumps({k: v for k, v in json.loads(row).items() if k not in lease})
            for row in snapshot["conversations"]
        ],
    }
