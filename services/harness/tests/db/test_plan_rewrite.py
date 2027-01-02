"""`harness.db.plan_rewrite` over conversations the harness's own writers stored.

Each conversation holds a corpus plan approved and run, written as the harness
writes it: the turn record, approval, approved-plan frame and paused plan
interrupt `StudioStore.save` stores, the `run_plans` row, run, submission and key
(`store_plan_on`, `admit_on`), a turn whose state holds the plan under the keys
`approve` and the planner store it by (escaped JSON strings), the `plan_done`
hand-back naming the plan by its 12-character prefix, and the user's opening
message. `_MOVED` is a target form that changes one step's argument, so the
plan's revision moves; `_RECORD` reshapes a run record and moves no revision.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import logging
from collections.abc import Callable
from typing import Any, Final, Literal
from unittest.mock import ANY

import pydantic
import pytest
import rfc8785
from dfo_analysis_engine.spec.hashed_fields import revision_content
from harness.db import plan_rewrite
from harness.db.jsonb import to_json_param
from harness.db.legacy_request_runs import legacy_graph_digest
from harness.db.legacy_steps import UnreadableCode, UnreadablePlanError, legacy_revision
from harness.db.plan_rewrite import (
    BACKUP_TABLE,
    CONVERSATIONS_TABLE,
    MAP_TABLE,
    Mode,
    Targets,
)
from harness.db.version_1 import scope_names
from harness.graph.nodes.execute import REAPPROVE_NOTE, _not_run
from harness.pipeline.execution.ledger import (
    idempotency_key,
    stored_run,
    submission_digest,
)
from harness.pipeline.execution.records import Submission
from harness.pipeline.surface.context import ledger_conversation_id
from harness.plan.card import PLAN_CARD_KEYS, plan_card
from harness.plan.model.plan import Plan, plan_revision
from harness.plan.state.plan_slots import PLAN_STATE_KEY
from harness.plan.terms.workflow import Workflow
from harness.studio.translate.questions import plan_from_payload
from harness.turn.conversation.store.serialize import KEY_CONVERTED
from harness.turn.conversation.store.standing import ConversationStale
from harness.turn.conversation.store.store import StudioStore
from harness.turn.node import NodeCtx, StopScope, TurnKey
from harness.turn.run_tables import store_plan_on
from harness.turn.segment import SegmentLost
from harness.turn.slots.asks import TurnInput
from harness.turn.transcript import Transcript
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from ..support.db.plan_rewrite import (
    APPROVED_AT,
    CORPUS,
    MOVED,
    PRINCIPAL,
    SPEC,
    SPEC_BLOCK,
    Json,
    entry_naming,
    first_spec,
    plan_snapshot,
    reading_rewrite,
    run_of,
    run_rewrite,
    seed,
)
from ..support.studio.store_clock import StoreClock


def _resumes(was: int, becomes: int) -> Callable[[Json], Json]:
    """A target setting a run record's `resumes` to `becomes` where it is `was`,
    which moves no revision, digest or key."""

    def rewrite(record: Json) -> Json:
        return {**record, "resumes": becomes} if record.get("resumes") == was else record

    return rewrite


_RECORD = Targets(name="test-record", record=_resumes(0, 7))


async def _one(engine: AsyncEngine, sql: str, **params: Any) -> Any:
    async with engine.connect() as conn:
        return (await conn.execute(text(sql), params)).one()


async def _all(engine: AsyncEngine, sql: str) -> list[Any]:
    async with engine.connect() as conn:
        return list((await conn.execute(text(sql))).all())


# --- the rewrite --------------------------------------------------------------------


async def test_a_moved_revision_is_rewritten_everywhere_and_its_run_rekeyed(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    seeded = await seed(pg_engine, clock, "conversation-1")
    before = await plan_snapshot(pg_engine)
    (seeded_version,) = await _one(pg_engine, "SELECT version FROM turn_cursors")

    status, summary, lines = await run_rewrite(pg_engine, Mode.COUNT, targets=MOVED)
    assert (status, summary["revisions_moving"], summary["rewrite_id"]) == (0, 1, None)
    status, summary, lines = await run_rewrite(pg_engine, Mode.DRY_RUN, targets=MOVED)
    assert (status, summary["revisions_moving"], lines[0]["outcome"]) == (0, 1, "would_rewrite")
    assert await plan_snapshot(pg_engine) == before

    status, summary, lines = await run_rewrite(pg_engine, Mode.APPLY, targets=MOVED)
    assert (status, summary["rewritten"], summary["runs_rekeyed"]) == (0, 1, 1)
    assert lines[0]["outcome"] == "rewritten"
    assert seeded.revision[:12] not in json.dumps(await plan_snapshot(pg_engine))

    revision, plan = await _one(pg_engine, "SELECT revision, plan FROM run_plans")
    record, submission = await _one(pg_engine, "SELECT record, submission FROM runs")
    keys = await _all(pg_engine, "SELECT idempotency_key, run_id FROM run_keys")
    state, node_input, cursor_version = await _one(
        pg_engine, "SELECT state::text, node_input::text, version FROM turn_cursors"
    )
    (lease,) = await _one(pg_engine, "SELECT lease_segment_id FROM conversations")
    # `run_plans.plan` is the jsonb column whose writers store a plan as a JSON
    # string; its `approved_revision` sits inside that string.
    stored = json.loads(plan)
    assert revision == legacy_revision(stored) == plan_revision(Plan.model_validate(stored))
    assert stored["approved_revision"] == revision
    assert (revision != seeded.revision, first_spec(stored)) == (True, SPEC)
    for key in ("plan", PLAN_STATE_KEY):
        assert Plan.model_validate_json(json.loads(state)[key]).approved_revision == revision
    assert f"Plan {revision[:12]} " in json.loads(node_input)["body"]["plan_record"]
    run = stored_run(record)
    assert run.submission_digest == submission_digest(
        submission=Submission.model_validate(submission),
        source_policy=run.authorisation.source_policy,
    )
    ledger_id = ledger_conversation_id(PRINCIPAL, seeded.conversation_id)
    key = idempotency_key(caller=PRINCIPAL, conversation_id=ledger_id, task=f"plan:{revision}")
    assert (run.idempotency_key, keys) == (key, [(key, seeded.run_id)])
    assert (lease, cursor_version) == (None, seeded_version + 1)
    block, digest = await _one(pg_engine, "SELECT block::text, digest FROM turn_specs")
    assert (json.loads(block), digest) == (SPEC_BLOCK, hashlib.sha256(block.encode()).hexdigest())

    loaded = await StudioStore(pg_engine, **clock.store_kwargs).load(
        PRINCIPAL, seeded.conversation_id
    )
    assert loaded is not None
    assert loaded.pending["int_1"].plan_revision == revision
    assert [approval.revision for approval in loaded.approvals] == [revision]
    assert loaded.turns[0]["plans"][0]["revision"] == revision

    after = await plan_snapshot(pg_engine)
    status, summary, _ = await run_rewrite(pg_engine, Mode.APPLY, targets=MOVED)
    assert (status, summary["revisions_moving"], summary["rewritten"]) == (0, 0, 0)
    assert await plan_snapshot(pg_engine) == after


async def test_at_this_release_nothing_moves_and_every_byte_stays(
    pg_engine: AsyncEngine, clock: StoreClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    for index, tool in enumerate(("sum_of", "quotient_of", "share_of", "growth", "rank")):
        await seed(pg_engine, clock, f"conversation-{index}", tool=tool)
    await seed(pg_engine, clock, "conversation-request", request=True)
    await seed(pg_engine, clock, "conversation-imported", imported=True)
    before = await plan_snapshot(pg_engine)
    # A conversation the rewrite leaves as it is needs no check after it.
    monkeypatch.setattr(plan_rewrite, "_check_after", None)

    for mode in (Mode.COUNT, Mode.DRY_RUN, Mode.APPLY):
        status, summary, lines = await run_rewrite(pg_engine, mode)
        assert (status, summary["revisions_moving"], summary["model_drift"]) == (0, 0, 0)
        assert (summary["conversations"], summary["idle"], lines) == (7, 7, [])
        assert (summary["request_runs"], summary["run_plans_mismatch"]) == (1, 0)
        assert summary["runs_without_submission"] == 1
        assert summary["legacy_shapes"]["run_plans.plan"] > 0
    assert await plan_snapshot(pg_engine) == before


async def test_a_plan_naming_the_version_1_scope_axis_is_read_and_left_as_stored(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    seeded = await seed(pg_engine, clock, "conversation-1")
    stored = [entry["plan"] for entry in CORPUS if scope_names(entry["plan"]) != entry["plan"]]
    assert stored
    async with pg_engine.begin() as conn:
        for plan in stored:
            await store_plan_on(conn, seeded.pk, legacy_revision(plan), json.dumps(plan))
        record = (await conn.execute(text("SELECT record FROM runs"))).scalar_one()
    before = await plan_snapshot(pg_engine)

    status, summary, _ = await run_rewrite(pg_engine, Mode.APPLY)

    counts = ("unreadable", "model_drift", "revisions_moving")
    assert (status, *(summary[name] for name in counts)) == (0, 0, 0, 0)
    assert await plan_snapshot(pg_engine) == before
    for plan in stored:
        submission = {
            "revision": legacy_revision(plan),
            "workflow": plan["workflow"],
            "requirements": [r for r in plan["evidence_requirements"] if r["kind"] == "dataset"],
        }
        found = plan_rewrite.Analysis()
        read = plan_rewrite.read_run(found, (1,), record, submission, request=False)
        assert read is not None, found.details
        _, (stored_digest, live_digest), _ = read
        assert stored_digest == live_digest


async def test_a_plan_the_live_model_hashes_otherwise_is_drift_and_left_whole(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    seeded = await seed(pg_engine, clock, "conversation-1")
    accepting = copy.deepcopy(entry_naming("compare")["plan"])
    requirement = next(
        r for r in accepting["evidence_requirements"] if r.get("kind") == "comparison"
    )
    requirement["accept_provider_difference"] = True
    async with pg_engine.begin() as conn:
        await store_plan_on(conn, seeded.pk, legacy_revision(accepting), json.dumps(accepting))
    before = await plan_snapshot(pg_engine)

    target = MOVED.plan(accepting)
    drift = {
        "reason": "model_drift",
        "table": "run_plans",
        "key": [seeded.pk, legacy_revision(accepting)],
        "column": "plan",
        "hash": "plan_revision",
        "stored": legacy_revision(target)[:12],
        "live": plan_revision(Plan.model_validate(target))[:12],
        "fields": ["evidence_requirements"],
        "found_at": "text>plan",
    }

    for mode in (Mode.COUNT, Mode.APPLY):
        status, summary, lines = await run_rewrite(pg_engine, mode, targets=MOVED)
        assert (status, summary["model_drift"], summary["rewritten"]) == (1, 1, 0)
        assert summary["remainder"] == {"model_drift": 1 if mode is Mode.COUNT else [seeded.pk]}
        assert lines[0]["reason"] == "model_drift"
        assert (lines[0]["details"], lines[0]["details_omitted"]) == ([drift], 0)
    assert await plan_snapshot(pg_engine) == before


async def _perturb_run_digest(engine: AsyncEngine) -> None:
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "UPDATE runs SET record = jsonb_set(record, '{submission_digest}', "
                "to_jsonb(repeat('0', 64)))"
            )
        )


async def _perturb_spec_digest(engine: AsyncEngine) -> None:
    async with engine.begin() as conn:
        await conn.execute(text("UPDATE turn_specs SET digest = repeat('0', 64)"))


async def _perturb_approval(engine: AsyncEngine) -> None:
    (state,) = await _one(engine, "SELECT state::text FROM turn_cursors")
    held = json.loads(state)
    plan = json.loads(held["plan"])
    plan["approved_revision"] = "0" * 64
    held["plan"] = json.dumps(plan, separators=(",", ":"), ensure_ascii=False)
    async with engine.begin() as conn:
        await conn.execute(
            text("UPDATE turn_cursors SET state = CAST(:state AS json)"),
            {"state": to_json_param(held)},
        )


@pytest.mark.parametrize(
    ("perturb", "where"),
    [
        (_perturb_run_digest, ("runs", "record")),
        (_perturb_spec_digest, ("turn_specs", "block")),
        (_perturb_approval, ("turn_cursors", "state")),
    ],
    ids=["run digest", "spec digest", "approved revision"],
)
async def test_a_stored_hash_that_does_not_recompute_leaves_the_conversation_whole(
    pg_engine: AsyncEngine,
    clock: StoreClock,
    perturb: Callable[[AsyncEngine], Any],
    where: tuple[str, str],
) -> None:
    seeded = await seed(pg_engine, clock, "conversation-1")
    await perturb(pg_engine)
    before = await plan_snapshot(pg_engine)

    status, summary, lines = await run_rewrite(pg_engine, Mode.APPLY, targets=MOVED)

    assert (status, summary["remainder"]) == (1, {"verify_failed": [seeded.pk]})
    assert [
        (detail["reason"], detail["table"], detail["column"]) for detail in lines[0]["details"]
    ] == [("verify_failed", *where)]
    assert await plan_snapshot(pg_engine) == before


async def test_two_plans_landing_on_one_revision_are_a_collision(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    seeded = await seed(pg_engine, clock, "conversation-1")
    other = Plan.model_validate(entry_naming("rank")["plan"])
    async with pg_engine.begin() as conn:
        await store_plan_on(conn, seeded.pk, plan_revision(other), other.model_dump_json())
    # A form no stored row names yet, so only the map itself collides.
    one_form = reading_rewrite(None, SPEC)(other.model_dump(mode="json"))
    before = await plan_snapshot(pg_engine)

    status, summary, lines = await run_rewrite(
        pg_engine,
        Mode.APPLY,
        targets=Targets(name="test-collide", plan=lambda plan: copy.deepcopy(one_form)),
    )

    assert (status, summary["remainder"]) == (1, {"collision": [seeded.pk]})
    assert (summary["collision"], summary["revisions_moving"]) == (1, 0)
    assert "revisions_moving" not in lines[0]
    assert await plan_snapshot(pg_engine) == before


async def test_a_rewrite_that_moves_a_plan_the_map_does_not_name_is_refused(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    # A stays-put plan whose question names the moving plan's prefix: the
    # substitution changes its hashed text, so its revision moves unmapped.
    seeded = await seed(pg_engine, clock, "conversation-1")
    moving = entry_naming("sum_of")["plan"]
    staying = copy.deepcopy(entry_naming("rank")["plan"])
    assert first_spec(staying) != first_spec(moving)
    staying["question"] += f" (revises plan {seeded.revision[:12]})"
    other = Plan.model_validate(staying)
    async with pg_engine.begin() as conn:
        await store_plan_on(conn, seeded.pk, plan_revision(other), other.model_dump_json())
    before = await plan_snapshot(pg_engine)
    reading = reading_rewrite(first_spec(moving), SPEC)

    status, summary, lines = await run_rewrite(
        pg_engine,
        Mode.APPLY,
        targets=Targets(name="test-named", plan=reading, submission=reading),
    )

    assert (status, summary["remainder"]) == (1, {"revision_mismatch": [seeded.pk]})
    assert [line["outcome"] for line in lines] == ["skipped"]
    # The rewritten rows fail where the staying plan's own revision moved.
    assert lines[0]["details"] == [
        {
            "reason": "revision_mismatch",
            "found_after": [
                {
                    "reason": "run_plans_mismatch",
                    "table": "run_plans",
                    "key": [seeded.pk, plan_revision(other)],
                    "column": "plan",
                }
            ],
        }
    ]
    assert await plan_snapshot(pg_engine) == before


async def test_an_unreadable_target_skips_its_conversation_and_the_run_goes_on(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    first = await seed(pg_engine, clock, "conversation-1")
    second = await seed(pg_engine, clock, "conversation-2")
    before = await plan_snapshot(pg_engine)

    def unreadable(record: Json) -> Json:
        raise UnreadablePlanError("authorisation", UnreadableCode.NOT_OBJECT, "not an object")

    status, summary, lines = await run_rewrite(
        pg_engine,
        Mode.APPLY,
        targets=Targets(name="test-unreadable", plan=MOVED.plan, record=unreadable),
    )

    assert (status, summary["conversations"]) == (1, 2)
    assert summary["remainder"] == {"unreadable": [first.pk, second.pk]}
    assert [line["details"] for line in lines] == [
        [
            {
                "reason": "unreadable",
                "table": "runs",
                "key": [one.pk, one.run_id],
                "column": "record",
                "code": "not_object",
                "path": "authorisation",
            }
        ]
        for one in (first, second)
    ]
    assert await plan_snapshot(pg_engine) == before


async def test_a_live_lease_is_busy_and_a_lapsed_one_is_cleared_from_its_holder(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    lapsed = await seed(pg_engine, clock, "conversation-1")
    live = StudioStore(pg_engine, **clock.store_kwargs)
    await live.create(PRINCIPAL, "conversation-2")
    live.claim_segment(PRINCIPAL, "conversation-2")
    await live.save(PRINCIPAL, "conversation-2")
    (busy,) = await _one(
        pg_engine, "SELECT id FROM conversations WHERE conversation_id = 'conversation-2'"
    )

    status, summary, lines = await run_rewrite(pg_engine, Mode.APPLY, targets=MOVED)

    assert (status, summary["busy"], summary["rewritten"]) == (3, 1, 1)
    assert summary["remainder"] == {"busy": [busy]}
    assert [(line["conversation"], line["outcome"]) for line in lines] == [
        (lapsed.pk, "rewritten"),
        (busy, "skipped"),
    ]
    renewal = await lapsed.store.renew(PRINCIPAL, lapsed.conversation_id, lapsed.segment_id)
    assert renewal.held is False
    with pytest.raises(SegmentLost):
        async with lapsed.store.fenced(PRINCIPAL, lapsed.conversation_id, lapsed.segment_id):
            pass


async def test_a_turn_that_starts_during_a_rewrite_waits_and_then_reads_it(
    pg_engine: AsyncEngine, clock: StoreClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    seeded = await seed(pg_engine, clock, "conversation-1")
    turn = StudioStore(pg_engine, **clock.store_kwargs)
    await turn.load(PRINCIPAL, seeded.conversation_id)
    written, release = asyncio.Event(), asyncio.Event()
    write = plan_rewrite._write

    async def held_write(*args: Any, **kwargs: Any) -> None:
        await write(*args, **kwargs)
        written.set()
        await release.wait()

    monkeypatch.setattr(plan_rewrite, "_write", held_write)
    rewrite = asyncio.create_task(run_rewrite(pg_engine, Mode.APPLY, targets=MOVED))
    await written.wait()

    async def claim() -> None:
        turn.claim_segment(PRINCIPAL, seeded.conversation_id)
        await turn.save(PRINCIPAL, seeded.conversation_id)

    claiming = asyncio.create_task(claim())
    await asyncio.sleep(0.3)
    assert not claiming.done()
    release.set()
    assert (await rewrite)[0] == 0
    with pytest.raises(ConversationStale):
        await claiming

    fresh = await StudioStore(pg_engine, **clock.store_kwargs).load(
        PRINCIPAL, seeded.conversation_id
    )
    assert fresh is not None
    (revision,) = await _one(pg_engine, "SELECT revision FROM run_plans")
    assert fresh.pending["int_1"].plan_revision == revision != seeded.revision


async def test_a_request_run_keyed_by_its_workflow_moves_with_its_workflow(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    seeded = await seed(pg_engine, clock, "conversation-1", request=True)

    status, summary, _ = await run_rewrite(pg_engine, Mode.APPLY, targets=MOVED)

    assert (status, summary["request_runs"], summary["runs_rekeyed"]) == (0, 1, 1)
    revision, plan = await _one(pg_engine, "SELECT revision, plan FROM run_plans")
    record, submission = await _one(pg_engine, "SELECT record, submission FROM runs")
    keys = await _all(pg_engine, "SELECT idempotency_key FROM run_keys")
    stored = json.loads(plan)
    assert first_spec(stored) == SPEC
    assert revision == legacy_graph_digest(stored["workflow"]) == submission["revision"]
    assert revision == record["authorisation"]["graph_digest"]
    ledger_id = ledger_conversation_id(PRINCIPAL, seeded.conversation_id)
    key = idempotency_key(
        caller=PRINCIPAL,
        conversation_id=ledger_id,
        task=f"direct:total_of_two:r3:{record['submission_digest']}",
    )
    assert (record["idempotency_key"], keys) == (key, [(key,)])


async def test_an_imported_run_with_no_submission_keeps_its_digest_and_moves_its_key(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    seeded = await seed(pg_engine, clock, "conversation-1", imported=True)
    (stored_digest,) = await _one(pg_engine, "SELECT record->>'submission_digest' FROM runs")

    status, summary, _ = await run_rewrite(pg_engine, Mode.APPLY, targets=MOVED)

    assert (status, summary["runs_without_submission"], summary["runs_rekeyed"]) == (0, 1, 1)
    (revision,) = await _one(pg_engine, "SELECT revision FROM run_plans")
    record, submission = await _one(pg_engine, "SELECT record, submission FROM runs")
    keys = await _all(pg_engine, "SELECT idempotency_key FROM run_keys")
    ledger_id = ledger_conversation_id(PRINCIPAL, seeded.conversation_id)
    key = idempotency_key(caller=PRINCIPAL, conversation_id=ledger_id, task=f"plan:{revision}")
    assert revision != seeded.revision
    assert (submission, record["submission_digest"]) == (None, stored_digest)
    assert record["authorisation"]["approved_revision"] == revision
    assert (record["idempotency_key"], keys) == (key, [(key,)])


async def test_a_prefix_beside_an_escaped_character_is_rewritten_byte_for_byte(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    plan = Plan.model_validate(entry_naming("sum_of")["plan"]).approve(at=APPROVED_AT)
    prefix = plan_revision(plan)[:12]
    await seed(pg_engine, clock, "conversation-1", user_text=f"Is plan “{prefix}” right?")
    (body,) = await _one(pg_engine, "SELECT body::text FROM agent_records")
    assert f"\\u201c{prefix}\\u201d" in body

    status, _, _ = await run_rewrite(pg_engine, Mode.APPLY, targets=MOVED)

    assert status == 0
    (revision,) = await _one(pg_engine, "SELECT revision FROM run_plans")
    (rewritten,) = await _one(pg_engine, "SELECT body::text FROM agent_records")
    assert rewritten == body.replace(prefix, revision[:12])


async def test_a_cursor_whose_child_rows_alone_change_is_bumped(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    plan = Plan.model_validate(entry_naming("sum_of")["plan"]).approve(at=APPROVED_AT)
    await seed(
        pg_engine, clock, "conversation-1", user_text=f"Is {plan_revision(plan)[:12]} right?"
    )
    async with pg_engine.begin() as conn:
        await conn.execute(
            text("UPDATE turn_cursors SET state = CAST('{}' AS json), node_input = NULL")
        )
    (version,) = await _one(pg_engine, "SELECT version FROM turn_cursors")

    assert (await run_rewrite(pg_engine, Mode.APPLY, targets=MOVED))[0] == 0

    assert (await _one(pg_engine, "SELECT version FROM turn_cursors"))[0] == version + 1
    imaged = await _all(pg_engine, f"SELECT table_name, row FROM {plan_rewrite.BACKUP_TABLE}")
    assert {table: row["version"] for table, row in imaged if table == "turn_cursors"} == {
        "turn_cursors": version
    }
    assert "conversations" in {table for table, _ in imaged}


async def test_an_exception_from_a_target_is_an_error_and_the_sweep_goes_on(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    first = await seed(pg_engine, clock, "conversation-1")
    second = await seed(pg_engine, clock, "conversation-2")
    before = await plan_snapshot(pg_engine)

    def broken(record: Json) -> Json:
        return {**record, "missing": record["no such field"]}

    status, summary, lines = await run_rewrite(
        pg_engine, Mode.APPLY, targets=Targets(name="test-broken", record=broken)
    )

    assert (status, summary["conversations"]) == (1, 2)
    assert summary["remainder"] == {"error": [first.pk, second.pk]}
    assert [(line["reason"], line["error"]) for line in lines] == [("error", "KeyError")] * 2
    assert await plan_snapshot(pg_engine) == before


async def _refuse(conn: Any, engine: AsyncEngine) -> None:
    await conn.execute("SELECT 1 / 0")


async def _time_out(conn: Any, engine: AsyncEngine) -> None:
    await conn.execute("SELECT pg_sleep(5)", timeout=0.05)


async def _lock_waited_out(conn: Any, engine: AsyncEngine) -> None:
    await conn.execute("DO $$ BEGIN RAISE EXCEPTION USING ERRCODE = 'lock_not_available'; END $$")


async def _drop_in_write(conn: Any, engine: AsyncEngine) -> None:
    await conn.execute("SELECT pg_terminate_backend(pg_backend_pid())")


async def _drop_before_commit(conn: Any, engine: AsyncEngine) -> None:
    async with engine.connect() as other:
        await other.execute(
            text("SELECT pg_terminate_backend(:pid)"), {"pid": conn.get_server_pid()}
        )


@pytest.mark.parametrize(
    ("fault", "status", "outcomes"),
    [
        pytest.param(_refuse, 1, [("error", "DivisionByZeroError")] * 2, id="refused"),
        pytest.param(_time_out, 1, [("error", "TimeoutError")] * 2, id="client timeout"),
        pytest.param(_lock_waited_out, 3, [("busy", None)] * 2, id="busy in the write"),
        pytest.param(
            _drop_in_write,
            1,
            [("error", ANY), ("not_reached", None)],
            id="lost in the write",
        ),
        pytest.param(
            _drop_before_commit,
            1,
            [("commit_unknown", ANY), ("not_reached", None)],
            id="lost at the commit",
        ),
    ],
)
async def test_a_database_fault_is_named_and_only_a_lost_connection_ends_the_sweep(
    pg_engine: AsyncEngine,
    clock: StoreClock,
    monkeypatch: pytest.MonkeyPatch,
    fault: Callable[[Any, AsyncEngine], Any],
    status: int,
    outcomes: list[tuple[str, Any]],
) -> None:
    # On a lost connection, the class asyncpg raises depends on when it sees the
    # socket close, so those rows match any class.
    seeded = [await seed(pg_engine, clock, f"conversation-{n}") for n in (1, 2)]
    before = await plan_snapshot(pg_engine)
    write = plan_rewrite._write

    async def faulty(conn: Any, **kw: Any) -> None:
        await write(conn, **kw)
        await fault(conn, pg_engine)

    monkeypatch.setattr(plan_rewrite, "_write", faulty)
    ran, summary, lines = await run_rewrite(pg_engine, Mode.APPLY, targets=MOVED)

    assert (ran, summary["rewritten"], summary["revisions_moving"]) == (status, 0, 0)
    assert (summary["runs_rekeyed"], summary["references"]) == (0, {})
    assert [(line["reason"], line.get("error")) for line in lines] == outcomes
    remainder: dict[str, list[int]] = {}
    for one, (reason, _) in zip(seeded, outcomes, strict=True):
        remainder.setdefault(reason, []).append(one.pk)
    assert summary["remainder"] == remainder
    for reason in ("error", "commit_unknown"):
        assert summary[reason] == len(remainder.get(reason, []))
    assert ("next" in lines[0]) == (outcomes[0][0] == "commit_unknown")
    assert await plan_snapshot(pg_engine) == before


async def test_a_failed_rollback_lists_its_conversation_once(
    pg_engine: AsyncEngine, clock: StoreClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = await seed(pg_engine, clock, "conversation-1")
    second = await seed(pg_engine, clock, "conversation-2")
    read = plan_rewrite.read_rows

    async def then_dropped(conn: Any, pk: int) -> list[plan_rewrite.Row]:
        rows = await read(conn, pk)
        await _drop_before_commit(conn, pg_engine)
        return rows

    def broken(record: Json) -> Json:
        return {**record, "missing": record["no such field"]}

    monkeypatch.setattr(plan_rewrite, "read_rows", then_dropped)
    status, summary, _ = await run_rewrite(
        pg_engine, Mode.APPLY, targets=Targets(name="test-broken", record=broken)
    )

    assert (status, summary["error"]) == (1, 1)
    assert summary["remainder"] == {"error": [first.pk], "not_reached": [second.pk]}


async def test_an_unlock_on_a_dead_connection_keeps_the_sweeps_status(
    pg_engine: AsyncEngine,
    clock: StoreClock,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    await seed(pg_engine, clock, "conversation-1")
    sweep = plan_rewrite._sweep

    async def then_dropped(conn: Any, *args: Any, **kw: Any) -> bool:
        usable = await sweep(conn, *args, **kw)
        await _drop_before_commit(conn, pg_engine)
        return usable

    monkeypatch.setattr(plan_rewrite, "_sweep", then_dropped)
    with caplog.at_level(logging.WARNING, logger=plan_rewrite.__name__):
        status, summary, _ = await run_rewrite(pg_engine, Mode.APPLY, targets=MOVED)

    assert (status, summary["rewritten"]) == (0, 1)
    # The sweep's own records: seeding logs through other modules' loggers.
    swept = [record for record in caplog.records if record.name == plan_rewrite.__name__]
    assert [record.levelno for record in swept] == [logging.WARNING]
    # The pool hands on a working connection.
    assert (await _one(pg_engine, "SELECT 1"))[0] == 1


async def test_a_release_target_is_applied_once_and_its_rows_pass_the_check(
    pg_engine: AsyncEngine, clock: StoreClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A target that moves its own output again, set as a release sets it.
    await seed(pg_engine, clock, "conversation-1")

    def asked(plan: Json) -> Json:
        return {**plan, "question": plan["question"] + " Again."}

    released = Targets(name="test-release", plan=asked)
    monkeypatch.setattr(plan_rewrite, "CURRENT_TARGETS", released)
    status, summary, _ = await run_rewrite(pg_engine, Mode.APPLY, targets=released)

    assert (status, summary["rewritten"], summary["revisions_moving"]) == (0, 1, 1)


async def test_a_carried_conversation_keeps_the_hash_its_turn_opens_on(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    seeded = await seed(pg_engine, clock, "conversation-1", carried=True)

    status, summary, _ = await run_rewrite(pg_engine, Mode.APPLY, targets=MOVED)

    assert (status, summary["carried_rehashed"]) == (0, 1)
    (turn_state,) = await _one(pg_engine, "SELECT turn_state FROM conversations")
    (inputs,) = await _one(pg_engine, "SELECT inputs FROM turn_cursors")
    (revision,) = await _one(pg_engine, "SELECT revision FROM run_plans")
    carried = turn_state["carried_history"]
    assert revision[:12] in carried["history"] and seeded.revision[:12] not in carried["history"]
    reference = TurnInput.model_validate(inputs).carried_from
    assert reference is not None
    assert reference.history_in(carried) == carried["history"]


def _reapprove_card(plan: Plan) -> Json:
    """The card `execute` offers `plan` again on (`_not_run`)."""
    ctx = NodeCtx(
        key=TurnKey(PRINCIPAL, "conversation-1", 0),
        inputs={},
        state={},
        transcript=Transcript(),
        emit=lambda event: None,
        stop=StopScope(),
    )
    routed = _not_run(ctx, plan)
    assert routed.label == "reapprove"
    return routed.output


@pytest.mark.parametrize(
    "targets", [plan_rewrite.CURRENT_TARGETS, MOVED], ids=["this release", "moved revision"]
)
async def test_a_plan_card_is_read_as_its_plan_and_moves_with_it(
    pg_engine: AsyncEngine, clock: StoreClock, targets: Targets
) -> None:
    seeded = await seed(pg_engine, clock, "conversation-1")
    (state,) = await _one(pg_engine, "SELECT state::text FROM turn_cursors")
    card = _reapprove_card(Plan.model_validate_json(json.loads(state)["plan"]))
    # As `approve` pauses on the card: its input and its pause's payload.
    async with pg_engine.begin() as conn:
        await conn.execute(
            text(
                "UPDATE turn_cursors SET node = 'approve', status = 'paused', "
                "round = round + 1, pause_kind = 'approve', interrupt_id = 'int_2', "
                "node_input = CAST(:card AS json), pause_payload = CAST(:card AS json)"
            ),
            {"card": to_json_param(card)},
        )
    before = await plan_snapshot(pg_engine)
    moving = int(targets is MOVED)

    for mode in (Mode.COUNT, Mode.DRY_RUN):
        status, summary, lines = await run_rewrite(pg_engine, mode, targets=targets)
        assert (status, summary["revisions_moving"], summary["remainder"]) == (0, moving, {})
        assert [line["outcome"] for line in lines] == ["would_rewrite"] * moving
        assert await plan_snapshot(pg_engine) == before
    status, summary, lines = await run_rewrite(pg_engine, Mode.APPLY, targets=targets)
    assert (status, summary["rewritten"], summary["remainder"]) == (0, moving, {})

    (revision,) = await _one(pg_engine, "SELECT revision FROM run_plans")
    node_input, payload = await _one(
        pg_engine, "SELECT node_input, pause_payload FROM turn_cursors"
    )
    assert node_input == payload
    assert (revision == seeded.revision, first_spec(payload) == SPEC) == (not moving, moving)
    assert {key: payload[key] for key in PLAN_CARD_KEYS & payload.keys()} == {
        "summary": REAPPROVE_NOTE,
        "revision": revision,
        "refusal_note": REAPPROVE_NOTE,
    }
    assert plan_revision(plan_from_payload(payload)) == revision


# --- what an apply records -------------------------------------------------------


@pytest.mark.parametrize(
    ("targets", "moving"), [(MOVED, 1), (_RECORD, 0)], ids=["moved revision", "record only"]
)
async def test_an_apply_records_every_conversation_it_writes(
    pg_engine: AsyncEngine, clock: StoreClock, targets: Targets, moving: int
) -> None:
    seeded = await seed(pg_engine, clock, "conversation-1")

    status, summary, _ = await run_rewrite(pg_engine, Mode.APPLY, targets=targets)

    assert (status, summary["rewritten"], summary["revisions_moving"]) == (0, 1, moving)
    rewrite_id = summary["rewrite_id"]
    written = await _all(
        pg_engine,
        f"SELECT conversation, targets FROM {CONVERSATIONS_TABLE} WHERE rewrite_id = '{rewrite_id}'",
    )
    assert written == [(seeded.pk, targets.name)]
    pairs = await _all(
        pg_engine, f"SELECT old_revision FROM {MAP_TABLE} WHERE rewrite_id = '{rewrite_id}'"
    )
    assert [old for (old,) in pairs] == ([seeded.revision] if moving else [])
    images = await _all(
        pg_engine,
        f"SELECT DISTINCT table_name FROM {BACKUP_TABLE} WHERE rewrite_id = '{rewrite_id}'",
    )
    assert ("runs",) in images


async def test_drop_backup_removes_the_tables_and_refuses_one_conversation(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    await seed(pg_engine, clock, "conversation-1")
    assert (await run_rewrite(pg_engine, Mode.APPLY, targets=MOVED))[0] == 0
    assert await plan_rewrite.run(pg_engine, mode=Mode.DROP_BACKUP, conversations=[1]) == 2
    assert plan_rewrite.main(["--drop-backup", "--conversation", "1"]) == 2

    assert (await run_rewrite(pg_engine, Mode.DROP_BACKUP))[0] == 0

    for name in (BACKUP_TABLE, MAP_TABLE, CONVERSATIONS_TABLE):
        assert (await _one(pg_engine, "SELECT to_regclass(:n)", n=name))[0] is None


async def test_drop_backup_refuses_while_a_conversation_is_not_converted(
    pg_engine: AsyncEngine,
) -> None:
    """A load converting a conversation records it in the tables `--drop-backup`
    drops, so they stay while any conversation lacks the conversion's stamp."""
    assert plan_rewrite.CONVERSION_STAMP == KEY_CONVERTED
    async with pg_engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO conversations (principal, conversation_id, turn_state) "
                "VALUES ('p', 'conv-v1', CAST(:state AS jsonb))"
            ),
            {"state": json.dumps({"turn_index": 1, "turn_recorded": True})},
        )

    assert (await run_rewrite(pg_engine, Mode.DROP_BACKUP))[0] == 1

    for name in (BACKUP_TABLE, MAP_TABLE, CONVERSATIONS_TABLE):
        assert (await _one(pg_engine, "SELECT to_regclass(:n)", n=name))[0] is not None


def test_a_moving_prefix_shared_with_another_stored_revision_is_a_collision() -> None:
    moving, shared_prefix = "a" * 64, "a" * 12 + "b" * 52
    for revisions, seen in (
        ({moving: "c" * 64, shared_prefix: "d" * 64}, {moving, shared_prefix}),
        ({moving: "c" * 64}, {moving, shared_prefix}),
        ({"c" * 64: shared_prefix[:12] + "d" * 52}, {"c" * 64, shared_prefix}),
    ):
        found = plan_rewrite.Analysis(revisions=dict(revisions))
        plan_rewrite._check_injective(found, seen)
        assert found.problems == {"collision": 1}


_GONE: Final = "f" * 64


@pytest.mark.parametrize(
    ("note", "problems"),
    [
        pytest.param(f"see {_GONE}", {"revision_mismatch": 1}, id="moved revision"),
        pytest.param(f"see {_GONE[:12]}", {"revision_mismatch": 1}, id="moved prefix"),
        # Written as `\u201c` and `\u201d`, which join the prefix into a longer
        # hex run in the raw text.
        pytest.param(f"\u201c{_GONE[:12]}\u201d", {"revision_mismatch": 1}, id="quoted prefix"),
        # Written as `\f`, whose `f` completes a moved prefix in the raw text.
        pytest.param("\x0c" + "f" * 11, {}, id="form feed"),
        pytest.param(None, {}, id="new prefix"),
    ],
)
def test_a_text_still_naming_a_moved_revision_fails_the_check_after(
    note: str | None, problems: dict[str, int]
) -> None:
    plan = entry_naming("sum_of")["plan"]
    moved = legacy_revision(plan)
    state = {"plans": [plan], "note": note or f"see {moved[:12]}"}
    texts = {"turn_state": json.dumps(state), "composition": None, "canvas_writes": "[]"}
    found = plan_rewrite.Analysis(revisions={_GONE: moved})

    plan_rewrite._check_after(
        found,
        [plan_rewrite.Row("conversations", (1,), texts, "")],
        {_GONE},
        principal="p",
        conversation_id="c",
    )

    assert found.problems == problems


class _Step(pydantic.BaseModel, extra="forbid"):
    value: int


class _Tagged(pydantic.BaseModel):
    kind: Literal["tagged"]
    value: int


class _Other(pydantic.BaseModel):
    kind: Literal["other"]


class _Held(pydantic.BaseModel):
    steps: list[_Step] = []
    counts: dict[str, int] = {}
    item: _Tagged | _Other | None = pydantic.Field(default=None, discriminator="kind")


def _plan_with(*path: str | int) -> Json:
    plan = copy.deepcopy(entry_naming("sum_of")["plan"])
    holder = plan
    for part in path:
        holder = holder[part]
    holder["Kenya_aid"] = 1
    return plan


@pytest.mark.parametrize(
    ("model", "value", "code", "path"),
    [
        pytest.param(Plan, _plan_with(), "extra_forbidden", "[key]", id="plan extra key"),
        pytest.param(
            Plan,
            _plan_with("workflow", "steps", 0),
            "extra_forbidden",
            "workflow.steps[0][key]",
            id="step extra key",
        ),
        pytest.param(
            _Held,
            {"steps": [{"value": 1, "Kenya_aid": 2}]},
            "extra_forbidden",
            "steps[0][key]",
            id="nested extra key",
        ),
        pytest.param(
            _Held, {"counts": {"Kenya": "x"}}, "int_parsing", "counts[key]", id="dict key"
        ),
        pytest.param(
            _Held,
            {"counts": {"total aid to my village": "x"}},
            "int_parsing",
            "counts[key]",
            id="dict key with spaces",
        ),
        pytest.param(
            _Held,
            {"item": {"kind": "tagged", "value": "x"}},
            "int_parsing",
            "item.value",
            id="union member field",
        ),
    ],
)
def test_a_validation_path_names_declared_fields_only(
    monkeypatch: pytest.MonkeyPatch,
    model: type[pydantic.BaseModel],
    value: Json,
    code: str,
    path: str,
) -> None:
    monkeypatch.setitem(plan_rewrite._VALIDATED, "_Held", _Held)
    with pytest.raises(pydantic.ValidationError) as raised:
        model.model_validate(value)

    detail = plan_rewrite._unreadable(raised.value)
    named = {key: detail.pop(key) for key in ("offending_key", "error_class") if key in detail}
    assert detail == {"code": f"validation.{code}", "path": path}
    assert named.get("offending_key", "<undeclared>") == "<undeclared>" or (
        plan_rewrite._SAFE_KEY.fullmatch(named["offending_key"]) is not None
    )


class _RefusedError(ValueError):
    pass


class _Guarded(pydantic.BaseModel, extra="forbid"):
    value: int = 0

    @pydantic.model_validator(mode="after")
    def _reject(self) -> _Guarded:
        raise _RefusedError("Kenya's aid is 12")


@pytest.mark.parametrize(
    ("model", "value", "extra"),
    [
        pytest.param(Plan, _plan_with(), {"offending_key": "<undeclared>"}, id="mixed case"),
        pytest.param(
            _Held,
            {"steps": [{"value": 1, "kenya_aid": 2}]},
            {"offending_key": "kenya_aid"},
            id="safe",
        ),
        pytest.param(
            _Held,
            {"steps": [{"value": 1, "a" * 65: 2}]},
            {"offending_key": "<undeclared>"},
            id="too long",
        ),
        pytest.param(
            _Held,
            {"steps": [{"value": 1, "a" * 64: 2}]},
            {"offending_key": "a" * 64},
            id="longest safe",
        ),
        pytest.param(
            _Held,
            {"steps": [{"value": 1, "aid to kenya": 2}]},
            {"offending_key": "<undeclared>"},
            id="spaces",
        ),
        pytest.param(_Guarded, {}, {"error_class": "_RefusedError"}, id="validator error class"),
    ],
)
def test_a_validation_detail_names_the_forbidden_key_or_the_validator_error_class(
    monkeypatch: pytest.MonkeyPatch,
    model: type[pydantic.BaseModel],
    value: Json,
    extra: dict[str, str],
) -> None:
    monkeypatch.setitem(plan_rewrite._VALIDATED, "_Held", _Held)
    monkeypatch.setitem(plan_rewrite._VALIDATED, "_Guarded", _Guarded)
    with pytest.raises(pydantic.ValidationError) as raised:
        model.model_validate(value)

    detail = plan_rewrite._unreadable(raised.value)

    assert {k: v for k, v in detail.items() if k not in ("code", "path")} == extra
    assert "Kenya" not in json.dumps(detail)


@pytest.mark.parametrize(
    ("nest", "route"),
    [
        pytest.param(lambda plan: plan, "plan", id="at the column"),
        pytest.param(lambda plan: {"held": [plan]}, "object>list>plan", id="in an object and list"),
        pytest.param(
            lambda plan: {"held": json.dumps(plan)}, "object>text>plan", id="in a JSON string"
        ),
    ],
)
def test_a_plan_problem_names_the_containers_its_plan_was_found_through(
    nest: Callable[[Json], Json], route: str
) -> None:
    bad = _plan_with()
    found = plan_rewrite.Analysis()

    plan_rewrite.map_plans(found, [], {("turn_cursors", (1,), "node_input"): nest(bad)}, MOVED)

    assert [(d["reason"], d["found_at"], d["offending_key"]) for d in found.details] == [
        ("unreadable", route, "<undeclared>")
    ]


def _sum_of_card() -> tuple[Json, Json]:
    """A corpus plan as stored, and the card `_not_run` offers it on."""
    plan = Plan.model_validate(entry_naming("sum_of")["plan"])
    return plan.model_dump(mode="json"), _reapprove_card(plan)


def test_a_plan_is_found_on_its_own_and_through_its_card() -> None:
    plan, card = _sum_of_card()
    found = plan_rewrite.Analysis()

    assert list(plan_rewrite.plans(plan)) == [("plan", plan, None)]
    assert list(plan_rewrite.plans({"held": card})) == [("object>card>plan", plan, card)]
    plan_rewrite.map_plans(found, [], {("turn_cursors", (1,), "node_input"): card}, MOVED)
    assert (found.details, found.plans_read, len(found.revisions)) == ([], 1, 1)


def test_a_card_adds_no_key_beside_its_plan_but_the_card_keys() -> None:
    plan = Plan.model_validate(entry_naming("sum_of")["plan"])
    card = plan_card(
        plan,
        summary="s",
        refusal_note="n",
        restarted=True,
        new_plan=True,
        moved=[],
        switch_failed={},
    )

    assert card.keys() - plan.model_dump(mode="json").keys() == PLAN_CARD_KEYS


@pytest.mark.parametrize(
    ("extra", "route", "offending"),
    [
        pytest.param({"Kenya_aid": 1}, "plan", "<undeclared>", id="a plan's keys"),
        pytest.param({"summary": "s"}, "plan", "summary", id="some of a card's keys"),
        pytest.param(
            {"summary": "s", "revision": "r", "Kenya_aid": 1},
            "card>plan",
            "<undeclared>",
            id="a card's keys",
        ),
    ],
)
def test_a_dict_holding_a_plans_keys_beside_foreign_ones_is_unreadable(
    extra: Json, route: str, offending: str
) -> None:
    plan, _ = _sum_of_card()
    found = plan_rewrite.Analysis()

    values = {("turn_cursors", (1,), "node_input"): {**plan, **extra}}
    plan_rewrite.map_plans(found, [], values, MOVED)

    assert [(d["reason"], d["found_at"], d["offending_key"]) for d in found.details] == [
        ("unreadable", route, offending)
    ]


@pytest.mark.parametrize("plan_first", [False, True], ids=["card first", "plan first"])
def test_a_card_naming_another_revision_than_its_plans_fails_verification(
    plan_first: bool,
) -> None:
    plan, card = _sum_of_card()
    found = plan_rewrite.Analysis()

    values: dict[Any, Any] = {("turn_cursors", (1,), "state"): plan} if plan_first else {}
    values[("turn_cursors", (1,), "node_input")] = {**card, "revision": "0" * 64}
    plan_rewrite.map_plans(found, [], values, MOVED)

    assert [(d["reason"], d["found_at"]) for d in found.details] == [("verify_failed", "card>plan")]


def test_a_plan_drift_names_the_fields_whose_hashed_form_differs() -> None:
    accepting = copy.deepcopy(entry_naming("compare")["plan"])
    next(r for r in accepting["evidence_requirements"] if r.get("kind") == "comparison")[
        "accept_provider_difference"
    ] = True
    target = MOVED.plan(accepting)
    live = Plan.model_validate(target)

    assert plan_rewrite._drifted_fields(target, live) == ["evidence_requirements"]


def test_a_validation_error_of_no_readable_shape_is_still_unreadable() -> None:
    for error in (
        pydantic.ValidationError.from_exception_data("_Held", []),
        ValueError("not a validation error"),
    ):
        assert plan_rewrite._unreadable(error) == {"code": "validation.unknown", "path": "[?]"}


@pytest.mark.parametrize(
    ("spoil", "column"),
    [
        pytest.param({"record": {}}, "record", id="record"),
        pytest.param({"submission": {}}, "submission", id="submission"),
    ],
)
def test_an_unreadable_run_names_the_column_it_failed_on(
    spoil: dict[str, Json], column: str
) -> None:
    approved = Plan.model_validate(entry_naming("sum_of")["plan"]).approve(at=APPROVED_AT)
    run, submission, _ = run_of(approved, approved, ledger_id="ledger", request=False)
    held = {"record": run.model_dump(mode="json"), "submission": submission, **spoil}
    found = plan_rewrite.Analysis()

    read = plan_rewrite.read_run(
        found, (1, "run_1"), held["record"], held["submission"], request=False
    )

    assert read is None
    assert [(d["reason"], d["column"], d["code"]) for d in found.details] == [
        ("unreadable", column, "validation.missing")
    ]


def test_a_revision_mapped_two_ways_is_a_collision_at_its_row() -> None:
    found = plan_rewrite.Analysis()
    at = ("run_plans", (1, "a" * 64), "plan")
    plan_rewrite._move(found, "a" * 64, "b" * 64, at)
    plan_rewrite._move(found, "a" * 64, "c" * 64, at)

    assert found.details == [
        {"reason": "collision", "table": "run_plans", "key": [1, "a" * 64], "column": "plan"}
    ]


def test_a_conversation_line_lists_twenty_problems_and_counts_the_rest() -> None:
    found = plan_rewrite.Analysis()
    for index in range(25):
        found.refuse(plan_rewrite.Reason.VERIFY_FAILED, ("runs", (1, f"run_{index}"), None))
    found.reason = plan_rewrite.Reason.VERIFY_FAILED

    line = json.loads(json.dumps(plan_rewrite._conversation_line(1, "skipped", found)))

    assert (line["problems"], line["details_omitted"]) == ({"verify_failed": 25}, 5)
    assert [detail["key"] for detail in line["details"]] == [[1, f"run_{i}"] for i in range(20)]


async def test_a_count_gives_each_named_conversations_public_id_to_its_ids_stream(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    named = await seed(pg_engine, clock, "conversation-1")
    await seed(pg_engine, clock, "conversation-2")

    status, _, lines = await run_rewrite(pg_engine, Mode.COUNT, conversations=[named.pk])

    assert status == 0
    assert [(line["conversation_id"], line["outcome"]) for line in lines] == [
        (named.conversation_id, "unchanged")
    ]


async def test_a_conversation_that_is_gone_is_reported(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    status, summary, lines = await run_rewrite(pg_engine, Mode.COUNT, conversations=[404, 404])
    assert (status, summary["conversations"], summary["remainder"]) == (1, 1, {"gone": 1})
    assert [(line["conversation"], line["conversation_id"]) for line in lines] == [(404, None)]


# --- substitution ----------------------------------------------------------------


_OLD, _NEW = "a" * 64, "b" * 64
_P, _Q = _OLD[:12], _NEW[:12]
_LOOKUP = {_OLD: _NEW, _P: _Q}


@pytest.mark.parametrize(
    ("value", "expected", "replaced"),
    [
        ({"revision": _OLD}, {"revision": _NEW}, 1),
        ({"text": f"“{_P}” and é{_OLD}"}, {"text": f"“{_Q}” and é{_NEW}"}, 2),
        (
            {"plan": json.dumps({"approved_revision": _OLD, "q": "é"})},
            {"plan": json.dumps({"approved_revision": _NEW, "q": "é"})},
            1,
        ),
        (
            {"plan": json.dumps({"q": f"é{_P}"}, ensure_ascii=False)},
            {"plan": json.dumps({"q": f"é{_Q}"}, ensure_ascii=False)},
            1,
        ),
        (
            {_OLD: [f"{_OLD}a", f"x{_OLD[:13]}"]},
            {_NEW: [f"{_OLD}a", f"x{_OLD[:13]}"]},
            1,
        ),
    ],
    ids=["plain", "beside escapes", "nested", "nested unescaped", "key and unbounded"],
)
def test_a_substitution_replaces_each_bounded_token_and_keeps_every_other_byte(
    value: Json, expected: Json, replaced: int
) -> None:
    def compact(v: Any) -> str:
        return json.dumps(v, separators=(",", ":"), ensure_ascii=False)

    for encode in (to_json_param, compact):
        assert plan_rewrite.substitute(encode(value), _LOOKUP) == (encode(expected), replaced)


def test_a_token_written_with_escapes_is_refused() -> None:
    escaped = '{"r": "\\u0061' + _OLD[1:] + '"}'
    assert json.loads(escaped) == {"r": _OLD}
    with pytest.raises(plan_rewrite.EscapedTokenError):
        plan_rewrite.substitute(escaped, _LOOKUP)


def test_the_frozen_workflow_digest_equals_the_live_models_over_the_corpus() -> None:
    # No fixture or test holds a digest the removed direct-recipe writer
    # stored, so this pins the frozen walk to the writer's formula over
    # today's `Workflow`.
    for entry in CORPUS:
        workflow = entry["plan"]["workflow"]
        written = hashlib.sha256(
            rfc8785.dumps(revision_content(Workflow.model_validate(workflow)))
        ).hexdigest()
        assert legacy_graph_digest(workflow) == written
