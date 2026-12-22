"""`harness.db.retire_legacy_plans` over conversations an earlier release stored.

Each conversation is `test_plan_rewrite`'s seeded one, written as the earlier
writers stored it (`tests.support.db.legacy_plans.store_legacy`): every plan in one legacy
form, keyed and hashed by its own revision, and, for the forms that reached
run submissions, each submission too.
"""

from __future__ import annotations

import asyncio
import copy
import io
import json
from collections.abc import Callable
from typing import Any, Final

import asyncpg
import pytest
from harness.db import plan_rewrite, retire_legacy_plans
from harness.db.jsonb import to_json_param
from harness.db.plan_rewrite import Mode
from harness.plan.card import plan_card
from harness.plan.model.plan import Plan, plan_revision
from harness.plan.state.plan_slots import PLAN_STATE_KEY
from harness.turn.run_tables import store_plan_on
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from ..support.db.legacy_plans import (
    accepting_provider_difference,
    bound_refs_as_a_map,
    rolling_past_the_data,
    store_legacy,
    whole_over_the_sector,
)
from ..support.db.plan_rewrite import (
    APPROVED_AT,
    MOVED,
    entry_naming,
    job_lines,
    plan_snapshot,
    seed,
)
from ..support.db.plan_rewrite import (
    run_rewrite as _rewrite,
)
from ..support.studio.store_clock import StoreClock

type _Json = dict[str, Any]

# Each legacy form, whether it reached run submissions, and the cause it is
# retired for.
_FORMS: Final = [
    pytest.param(bound_refs_as_a_map, True, "bound_refs_map", id="bound refs as a map"),
    pytest.param(whole_over_the_sector, True, "sector_whole", id="sector whole"),
    pytest.param(rolling_past_the_data, False, "rolling_past_data", id="rolling past the data"),
    pytest.param(accepting_provider_difference, False, "drift", id="drift"),
]


async def _retire(
    engine: AsyncEngine, mode: Mode, **kw: Any
) -> tuple[int, dict[str, Any], list[dict[str, Any]]]:
    """Run `mode`; returns its status, its summary line and its conversation lines."""
    out, ids = io.StringIO(), io.StringIO() if mode is Mode.COUNT else None
    status = await retire_legacy_plans.run(
        engine, mode=mode, time_sql=StoreClock.SQL, out=out, ids=ids, **kw
    )
    start, summary, lines = job_lines(out, ids)
    assert start["event"] == "retire_legacy_plans_start"
    assert summary["event"] == "retire_legacy_plans_summary"
    return status, summary, lines


async def _rows(engine: AsyncEngine) -> dict[str, dict[str, _Json]]:
    """Every row of every table the rewrite reads, keyed by its key, version and
    `updated_at` left out."""
    rows: dict[str, dict[str, _Json]] = {}
    async with engine.connect() as conn:
        for table in plan_rewrite.TABLES:
            held = await conn.execute(text(f"SELECT row_to_json(t)::text FROM {table.name} t"))
            rows[table.name] = {}
            for (whole,) in held:
                row = {
                    k: v for k, v in json.loads(whole).items() if k not in ("version", "updated_at")
                }
                rows[table.name][json.dumps([row[part] for part in table.key])] = row
    return rows


@pytest.mark.parametrize(("legacy", "submission", "cause"), _FORMS)
async def test_a_legacy_conversation_is_retired_and_every_other_byte_stays(
    pg_engine: AsyncEngine,
    clock: StoreClock,
    legacy: Callable[[_Json], _Json],
    submission: bool,
    cause: str,
) -> None:
    seeded = await seed(pg_engine, clock, "conversation-1")
    await store_legacy(pg_engine, legacy, submission=submission)
    assert (await _rewrite(pg_engine, Mode.COUNT))[0] == 1
    before = await _rows(pg_engine)
    retired = {"run_plans.plan": 1, "turn_cursors.state": 2} | (
        {"runs.submission": 1} if submission else {}
    )

    for mode in (Mode.COUNT, Mode.DRY_RUN):
        status, summary, lines = await _retire(pg_engine, mode)
        assert (status, summary["retiring"], summary["committed"]) == (0, 1, False)
        assert summary["causes"][cause] == 1
        assert sum(summary["causes"].values()) == 1
        assert [
            (line["conversation"], line.get("conversation_id"), line["outcome"]) for line in lines
        ] == [(seeded.pk, seeded.conversation_id if mode is Mode.COUNT else None, "would_retire")]
        assert (lines[0]["causes"], lines[0]["retired"]) == (
            {cause: sum(retired.values())},
            retired,
        )
    assert await _rows(pg_engine) == before

    status, summary, lines = await _retire(pg_engine, Mode.APPLY, expect={cause: 1})

    assert (status, summary["committed"], summary["expect_met"]) == (0, True, True)
    assert [line["outcome"] for line in lines] == ["retired"]
    after = await _rows(pg_engine)
    expected = json.loads(json.dumps(before))
    expected["run_plans"] = {}
    (run,) = expected["runs"].values()
    if submission:
        run["submission"] = None
    (cursor,) = expected["turn_cursors"].values()
    cursor["state"] = {**cursor["state"], "plan": None, PLAN_STATE_KEY: None}
    ((written_xid,),) = await _all(
        pg_engine, f"SELECT written_xid::text FROM {plan_rewrite.CONVERSATIONS_TABLE}"
    )
    (conversation,) = expected["conversations"].values()
    conversation.update(
        lease_segment_id=None,
        lease_owner=None,
        lease_expires_at=None,
        last_write_xid=written_xid,
    )
    assert after == expected
    backed_up = await _all(
        pg_engine,
        f"SELECT table_name, rewrite_id FROM {plan_rewrite.BACKUP_TABLE} ORDER BY table_name",
    )
    assert backed_up == sorted(
        (table, summary["rewrite_id"])
        for table in ["conversations", "run_plans", "turn_cursors"]
        + (["runs"] if submission else [])
    )
    assert await _all(
        pg_engine, f"SELECT conversation, targets FROM {plan_rewrite.CONVERSATIONS_TABLE}"
    ) == [(seeded.pk, "retire_legacy_plans")]


async def _all(engine: AsyncEngine, sql: str) -> list[tuple[Any, ...]]:
    async with engine.connect() as conn:
        return [tuple(row) for row in (await conn.execute(text(sql))).all()]


@pytest.mark.parametrize(("legacy", "submission", "cause"), _FORMS)
async def test_a_mixed_conversation_passes_the_rewrite_once_its_legacy_plans_are_retired(
    pg_engine: AsyncEngine,
    clock: StoreClock,
    legacy: Callable[[_Json], _Json],
    submission: bool,
    cause: str,
) -> None:
    # The conversation holds a plan a later turn stored in this release's form
    # beside its legacy ones.
    seeded = await seed(pg_engine, clock, "conversation-1")
    await store_legacy(pg_engine, legacy, submission=submission)
    readable = Plan.model_validate(entry_naming("rank")["plan"])
    async with pg_engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO run_plans (conversation, revision, plan) "
                "VALUES (:pk, :revision, CAST(:plan AS jsonb))"
            ),
            {
                "pk": seeded.pk,
                "revision": plan_revision(readable),
                "plan": to_json_param(readable.model_dump_json()),
            },
        )
    for targets in (plan_rewrite.CURRENT_TARGETS, MOVED):
        assert (await _rewrite(pg_engine, Mode.COUNT, targets=targets))[0] == 1

    status, summary, _ = await _retire(pg_engine, Mode.APPLY, expect={cause: 1})
    assert (status, summary["committed"]) == (0, True)

    status, summary, lines = await _rewrite(pg_engine, Mode.APPLY)
    assert (status, summary["rewritten"], lines) == (0, 0, [])
    status, summary, lines = await _rewrite(pg_engine, Mode.APPLY, targets=MOVED)
    assert (status, summary["rewritten"], summary["revisions_moving"]) == (0, 1, 1)
    assert [line["outcome"] for line in lines] == ["rewritten"]


async def _spoil_a_spec_digest(engine: AsyncEngine, pk: int) -> None:
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "UPDATE turn_specs SET digest = repeat('0', 64) "
                "WHERE turn IN (SELECT id FROM turn_cursors WHERE conversation = :pk)"
            ),
            {"pk": pk},
        )


async def _pause_on_its_card(engine: AsyncEngine, pk: int) -> None:
    """Store the turn paused on the approved plan's card, offered again."""
    plan = Plan.model_validate(entry_naming("sum_of")["plan"]).approve(at=APPROVED_AT)
    card = to_json_param(plan_card(plan, summary="Total aid"))
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "UPDATE turn_cursors SET node = 'approve', node_input = CAST(:card AS json), "
                "status = 'paused', pause_kind = 'plan', interrupt_id = 'int_2', "
                "pause_payload = CAST(:card AS json) WHERE conversation = :pk"
            ),
            {"card": card, "pk": pk},
        )


async def _keep_another_copy(engine: AsyncEngine, pk: int) -> None:
    """Keep the turn's plan under a state key the retire does not clear."""
    async with engine.begin() as conn:
        cursors = await conn.execute(
            text("SELECT id, state::text FROM turn_cursors WHERE conversation = :pk"), {"pk": pk}
        )
        for cursor, state in cursors.all():
            held = json.loads(state)
            await conn.execute(
                text("UPDATE turn_cursors SET state = CAST(:state AS json) WHERE id = :id"),
                {"state": to_json_param({**held, "kept": held["plan"]}), "id": cursor},
            )


async def _name_the_readable_plan(engine: AsyncEngine, pk: int) -> None:
    """Store two plans in this release's form, the second's question naming the
    first's revision prefix. No current target moves either, and any target that
    moves the first changes the second's hashed text without its map."""
    named = Plan.model_validate(entry_naming("rank")["plan"])
    naming = copy.deepcopy(entry_naming("compare")["plan"])
    naming["question"] += f" (revises plan {plan_revision(named)[:12]})"
    async with engine.begin() as conn:
        for plan in (named, Plan.model_validate(naming)):
            await store_plan_on(conn, pk, plan_revision(plan), plan.model_dump_json())


def _bound_refs_as_text(value: _Json) -> _Json:
    """`value` with each source's `bound_refs` one string, which `Plan` refuses
    where `bound_refs_as_a_map` is refused, in a shape no release stored."""
    legacy = bound_refs_as_a_map(value)
    for source in legacy["workflow"]["sources"]:
        if isinstance(refs := source.get("bound_refs"), dict):
            source["bound_refs"] = "; ".join(ref for held in refs.values() for ref in held)
    return legacy


async def _close_beside_a_readable_plan(engine: AsyncEngine, pk: int) -> None:
    """Close each turn while its node input held its legacy plan beside a plan in
    this release's form."""
    readable = Plan.model_validate(entry_naming("rank")["plan"]).model_dump(mode="json")
    async with engine.begin() as conn:
        cursors = await conn.execute(
            text("SELECT id, state::text FROM turn_cursors WHERE conversation = :pk"), {"pk": pk}
        )
        for cursor, state in cursors.all():
            legacy = plan_rewrite.json_object(json.loads(state)["plan"])
            held = {"plan": legacy, "answer": {"text": "Use 2022 instead"}, "prior": readable}
            await conn.execute(
                text(
                    "UPDATE turn_cursors SET node_input = CAST(:held AS json), "
                    "status = 'cancelled' WHERE id = :id"
                ),
                {"held": to_json_param(held), "id": cursor},
            )


async def _no_change(engine: AsyncEngine, pk: int) -> None:
    pass


async def _compact_the_state(engine: AsyncEngine, pk: int) -> None:
    """Store each turn's state compact, as no writer of the column writes it."""
    async with engine.begin() as conn:
        cursors = await conn.execute(
            text("SELECT id, state::text FROM turn_cursors WHERE conversation = :pk"), {"pk": pk}
        )
        for cursor, state in cursors.all():
            compact = json.dumps(json.loads(state), separators=(",", ":"))
            await conn.execute(
                text("UPDATE turn_cursors SET state = CAST(:state AS json) WHERE id = :id"),
                {"state": compact, "id": cursor},
            )


@pytest.mark.parametrize(
    ("legacy", "spoil", "before_legacy", "left", "found"),
    [
        pytest.param(
            bound_refs_as_a_map,
            _spoil_a_spec_digest,
            False,
            "off_list",
            "verify_failed",
            id="off the list",
        ),
        pytest.param(
            _bound_refs_as_text, _no_change, False, "unshaped", "unreadable", id="unshaped"
        ),
        pytest.param(
            bound_refs_as_a_map,
            _pause_on_its_card,
            True,
            "in_card",
            "in_card",
            id="in a paused card",
        ),
        pytest.param(
            bound_refs_as_a_map,
            _compact_the_state,
            False,
            "not_round_trip",
            "not_round_trip",
            id="state not round-tripping",
        ),
        pytest.param(
            bound_refs_as_a_map,
            _keep_another_copy,
            False,
            "left_over",
            "unreadable",
            id="left over",
        ),
        pytest.param(
            bound_refs_as_a_map,
            _close_beside_a_readable_plan,
            False,
            "left_over",
            "unreadable",
            id="closed beside a plan it keeps",
        ),
        pytest.param(
            bound_refs_as_a_map,
            _name_the_readable_plan,
            False,
            "left_over",
            "revision_mismatch",
            id="blocks a move",
        ),
    ],
)
async def test_a_conversation_the_retire_refuses_is_left_whole(
    pg_engine: AsyncEngine,
    clock: StoreClock,
    legacy: Callable[[_Json], _Json],
    spoil: Callable[[AsyncEngine, int], Any],
    before_legacy: bool,
    left: str,
    found: str,
) -> None:
    # The second conversation could be retired, but the first one left stops
    # the run before it writes anything.
    seeded = await seed(pg_engine, clock, "conversation-1")
    retired = await seed(pg_engine, clock, "conversation-2")
    if before_legacy:
        await spoil(pg_engine, seeded.pk)
    await store_legacy(pg_engine, legacy, submission=True, conversation=seeded.pk)
    await store_legacy(pg_engine, bound_refs_as_a_map, submission=True, conversation=retired.pk)
    if not before_legacy:
        await spoil(pg_engine, seeded.pk)
    before = await _rows(pg_engine)

    status, summary, lines = await _retire(pg_engine, Mode.APPLY, expect={"bound_refs_map": 1})

    assert (status, summary["committed"], summary["remainder"]) == (1, False, {left: [seeded.pk]})
    assert [(line["conversation"], line["outcome"], line["reason"]) for line in lines] == [
        (seeded.pk, "skipped", left),
        (retired.pk, "would_retire", None),
    ]
    assert found in {detail["reason"] for detail in lines[0]["details"]}
    assert await _rows(pg_engine) == before


def _card(plan: Plan) -> _Json:
    return plan_card(plan, summary="Total aid")


def _amend_with_answer(plan: Plan) -> _Json:
    """`approve`'s input to `amend` for an answer that approves nothing."""
    return {"plan": plan.model_dump(mode="json"), "answer": {"text": "Use 2022 instead"}}


def _amend_with_pick(plan: Plan) -> _Json:
    """`approve`'s input to `amend` for a switch of a planner decision."""
    switch = {"choice_id": "choice_1", "option_id": "option_2"}
    return {"plan": plan.model_dump(mode="json"), "pick": switch, "switch": switch}


@pytest.mark.parametrize(
    ("node_input", "status"),
    [
        pytest.param(_card, "done", id="card"),
        pytest.param(_amend_with_answer, "cancelled", id="amend with an answer"),
        pytest.param(_amend_with_pick, "failed", id="amend with a pick"),
    ],
)
async def test_a_legacy_plan_left_on_a_closed_turn_is_retired(
    pg_engine: AsyncEngine,
    clock: StoreClock,
    node_input: Callable[[Plan], _Json],
    status: str,
) -> None:
    # The turn closed while its node input held the approved plan.
    seeded = await seed(pg_engine, clock, "conversation-1")
    plan = Plan.model_validate(entry_naming("sum_of")["plan"]).approve(at=APPROVED_AT)
    async with pg_engine.begin() as conn:
        await conn.execute(
            text(
                "UPDATE turn_cursors SET node_input = CAST(:held AS json), status = :status, "
                "error = CASE WHEN :status = 'failed' "
                'THEN CAST(\'{"type": "RuntimeError"}\' AS json) END '
                "WHERE conversation = :pk"
            ),
            {"held": to_json_param(node_input(plan)), "status": status, "pk": seeded.pk},
        )
    await store_legacy(pg_engine, bound_refs_as_a_map, submission=True)
    before = await _rows(pg_engine)

    status_, summary, lines = await _retire(pg_engine, Mode.APPLY, expect={"bound_refs_map": 1})

    assert (status_, summary["committed"]) == (0, True)
    assert lines[0]["retired"]["turn_cursors.node_input"] == 1
    (cursor,) = (await _rows(pg_engine))["turn_cursors"].values()
    (held,) = before["turn_cursors"].values()
    assert (cursor["node_input"], held["node_input"]) == (None, held["node_input"])
    assert held["node_input"] is not None
    images = await _all(
        pg_engine,
        f"SELECT row::jsonb ->> 'node_input' FROM {plan_rewrite.BACKUP_TABLE} "
        "WHERE table_name = 'turn_cursors'",
    )
    assert [json.loads(image) for (image,) in images] == [held["node_input"]]
    for targets in (plan_rewrite.CURRENT_TARGETS, MOVED):
        assert (await _rewrite(pg_engine, Mode.COUNT, targets=targets))[0] == 0


async def test_a_run_scoped_past_a_paused_card_retires_the_rest(
    pg_engine: AsyncEngine,
    clock: StoreClock,
) -> None:
    paused = await seed(pg_engine, clock, "conversation-1")
    first = await seed(pg_engine, clock, "conversation-2")
    second = await seed(pg_engine, clock, "conversation-3")
    await _pause_on_its_card(pg_engine, paused.pk)
    await store_legacy(pg_engine, bound_refs_as_a_map, submission=True)
    before = await _rows(pg_engine)

    status, summary, lines = await _retire(pg_engine, Mode.COUNT)

    assert (status, summary["retiring"], summary["remainder"]) == (1, 2, {"in_card": 1})
    assert "candidates" not in summary
    assert summary["blocking"] == [{"reason": "in_card", "paused": True, "conversations": 1}]
    (left,) = [line for line in lines if line["outcome"] == "skipped"]
    assert {(d["column"], d["status"]) for d in left["details"]} == {
        ("node_input", "paused"),
        ("pause_payload", "paused"),
    }

    status, summary, _ = await _retire(pg_engine, Mode.APPLY, expect={"bound_refs_map": 2})
    assert (status, summary["committed"]) == (1, False)
    assert summary["candidates"] == [first.pk, second.pk]
    assert summary["blocking"] == [{"conversation": paused.pk, "reason": "in_card", "paused": True}]
    assert await _rows(pg_engine) == before

    arguments = retire_legacy_plans._arguments(
        ["--conversation", str(first.pk), "--conversation", str(second.pk)]
    )
    status, summary, lines = await _retire(
        pg_engine,
        Mode.APPLY,
        expect={"bound_refs_map": 2},
        conversations=arguments.conversation,
    )

    assert (status, summary["committed"], summary["blocking"]) == (0, True, [])
    assert [(line["conversation"], line["outcome"]) for line in lines] == [
        (first.pk, "retired"),
        (second.pk, "retired"),
    ]
    after = await _rows(pg_engine)
    assert (
        after["conversations"][json.dumps([paused.pk])]
        == (before["conversations"][json.dumps([paused.pk])])
    )
    assert [json.loads(key)[0] for key in after["run_plans"]] == [paused.pk]


@pytest.mark.parametrize(
    ("failing", "failure", "unread"),
    [
        pytest.param(
            "rows", asyncpg.QueryCanceledError("conversation-2"), False, id="read refused"
        ),
        pytest.param("select", ValueError("broken"), False, id="selection raised"),
        pytest.param("rows", asyncpg.InterfaceError("conversation-2"), True, id="connection lost"),
    ],
)
async def test_a_survey_lists_each_conversation_it_failed_to_read(
    pg_engine: AsyncEngine,
    clock: StoreClock,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    failing: str,
    failure: Exception,
    unread: bool,
) -> None:
    first = await seed(pg_engine, clock, "conversation-1")
    failed = await seed(pg_engine, clock, "conversation-2")
    last = await seed(pg_engine, clock, "conversation-3")
    await store_legacy(pg_engine, bound_refs_as_a_map, submission=True)
    read_rows, select = plan_rewrite.read_rows, retire_legacy_plans.select

    async def rows_failing(conn: Any, pk: int) -> Any:
        if pk == failed.pk:
            raise failure
        return await read_rows(conn, pk)

    def select_failing(rows: Any, *, principal: str, conversation_id: str) -> Any:
        if conversation_id == "conversation-2":
            raise failure
        return select(rows, principal=principal, conversation_id=conversation_id)

    if failing == "rows":
        monkeypatch.setattr(plan_rewrite, "read_rows", rows_failing)
    else:
        monkeypatch.setattr(retire_legacy_plans, "select", select_failing)

    status, summary, _ = await _retire(pg_engine, Mode.DRY_RUN)

    errors = [failed.pk, last.pk] if unread else [failed.pk]
    assert status == 1
    assert summary["candidates"] == ([first.pk] if unread else [first.pk, last.pk])
    assert summary["blocking"] == [
        {"conversation": pk, "reason": "error", "paused": None} for pk in errors
    ]
    err = capsys.readouterr().err
    assert ("InterfaceError" in err) is unread
    assert "conversation-" not in err


async def _clear_the_legacy_rows(engine: AsyncEngine, pk: int) -> None:
    """Clear every legacy value of conversation `pk`, as the retire would."""
    async with engine.begin() as conn:
        await conn.execute(text("DELETE FROM run_plans WHERE conversation = :pk"), {"pk": pk})
        await conn.execute(
            text("UPDATE runs SET submission = NULL WHERE conversation = :pk"), {"pk": pk}
        )
        cursors = await conn.execute(
            text("SELECT id, state::text FROM turn_cursors WHERE conversation = :pk"), {"pk": pk}
        )
        for cursor, state in cursors.all():
            cleared = {**json.loads(state), "plan": None, PLAN_STATE_KEY: None}
            await conn.execute(
                text("UPDATE turn_cursors SET state = CAST(:state AS json) WHERE id = :id"),
                {"state": to_json_param(cleared), "id": cursor},
            )


async def _lease_it(engine: AsyncEngine, pk: int) -> None:
    """Give conversation `pk` a live lease."""
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "UPDATE conversations SET lease_segment_id = 'seg_live', lease_owner = 'other', "
                "lease_expires_at = 'infinity' WHERE id = :pk"
            ),
            {"pk": pk},
        )


async def _delete_it(engine: AsyncEngine, pk: int) -> None:
    async with engine.begin() as conn:
        await conn.execute(text("DELETE FROM conversations WHERE id = :pk"), {"pk": pk})


@pytest.mark.parametrize(
    ("change", "left", "status"),
    [
        pytest.param(_clear_the_legacy_rows, "changed", 1, id="nothing left to retire"),
        pytest.param(_spoil_a_spec_digest, "off_list", 1, id="refused"),
        pytest.param(_delete_it, "gone", 1, id="gone"),
        pytest.param(_lease_it, "busy", 3, id="leased"),
    ],
)
async def test_a_conversation_that_changes_before_its_lock_stops_the_apply(
    pg_engine: AsyncEngine,
    clock: StoreClock,
    monkeypatch: pytest.MonkeyPatch,
    change: Callable[[AsyncEngine, int], Any],
    left: str,
    status: int,
) -> None:
    changed = await seed(pg_engine, clock, "conversation-1")
    other = await seed(pg_engine, clock, "conversation-2")
    await store_legacy(pg_engine, bound_refs_as_a_map, submission=True)
    retire_all = retire_legacy_plans._retire_all
    before: dict[str, Any] = {}

    async def changing(*args: Any, **kwargs: Any) -> bool:
        await change(pg_engine, changed.pk)
        before["rows"] = await _rows(pg_engine)
        return await retire_all(*args, **kwargs)

    monkeypatch.setattr(retire_legacy_plans, "_retire_all", changing)

    ran, summary, lines = await _retire(pg_engine, Mode.APPLY, expect={"bound_refs_map": 2})

    assert (ran, summary["committed"], summary["remainder"]) == (
        status,
        False,
        {left: [changed.pk]},
    )
    assert [(line["conversation"], line["outcome"]) for line in lines] == [
        (changed.pk, "skipped"),
        (other.pk, "would_retire"),
    ]
    assert await _rows(pg_engine) == before["rows"]


@pytest.mark.parametrize(
    ("lease", "status", "committed"),
    [
        pytest.param(_lease_it, 3, False, id="live"),
        pytest.param(_no_change, 0, True, id="lapsed"),
    ],
)
async def test_a_live_lease_stops_the_run_and_a_lapsed_one_is_cleared(
    pg_engine: AsyncEngine,
    clock: StoreClock,
    lease: Callable[[AsyncEngine, int], Any],
    status: int,
    committed: bool,
) -> None:
    leased = await seed(pg_engine, clock, "conversation-1")
    await seed(pg_engine, clock, "conversation-2")
    await store_legacy(pg_engine, bound_refs_as_a_map, submission=True)
    await lease(pg_engine, leased.pk)
    before = await _rows(pg_engine)

    ran, summary, _ = await _retire(pg_engine, Mode.APPLY, expect={"bound_refs_map": 2})

    assert (ran, summary["committed"]) == (status, committed)
    after = await _rows(pg_engine)
    if committed:
        held = after["conversations"][json.dumps([leased.pk])]
        assert held["lease_segment_id"] is None
        assert before["conversations"][json.dumps([leased.pk])]["lease_segment_id"] is not None
    else:
        assert summary["remainder"] == {"busy": [leased.pk]}
        assert after == before


async def test_a_retire_past_its_time_limit_is_rolled_back(
    pg_engine: AsyncEngine,
    clock: StoreClock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seeded = await seed(pg_engine, clock, "conversation-1")
    await store_legacy(pg_engine, bound_refs_as_a_map, submission=True)
    before = await _rows(pg_engine)
    write = retire_legacy_plans._write

    async def slow(*args: Any, **kwargs: Any) -> None:
        await write(*args, **kwargs)
        await asyncio.sleep(1)

    monkeypatch.setattr(retire_legacy_plans, "_write", slow)

    status, summary, lines = await _retire(
        pg_engine, Mode.APPLY, expect={"bound_refs_map": 1}, time_limit=0.2
    )

    assert (status, summary["committed"]) == (1, False)
    assert summary["remainder"] == {"timed_out": [seeded.pk]}
    assert lines[0]["reason"] == "timed_out"
    assert await _rows(pg_engine) == before


@pytest.mark.parametrize(
    ("failure", "ended", "left"),
    [
        pytest.param(asyncpg.SerializationError("refused"), True, "error", id="refused"),
        pytest.param(ConnectionResetError("lost"), False, "commit_unknown", id="lost"),
    ],
)
async def test_a_failed_commit_names_whether_it_may_have_landed(
    pg_engine: AsyncEngine,
    clock: StoreClock,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    failure: Exception,
    ended: bool,
    left: str,
) -> None:
    seeded = await seed(pg_engine, clock, "conversation-1")
    await store_legacy(pg_engine, bound_refs_as_a_map, submission=True)
    before = await _rows(pg_engine)
    execute = asyncpg.connection.Connection.execute
    write = retire_legacy_plans._write
    wrote: list[int] = []

    async def writing(*args: Any, **kwargs: Any) -> None:
        await write(*args, **kwargs)
        wrote.append(1)

    async def failing(self: Any, query: str, *args: Any, **kwargs: Any) -> Any:
        # Only the commit of the retire's writes fails: the survey's read-only
        # transactions commit before it.
        if query != "COMMIT;" or not wrote:
            return await execute(self, query, *args, **kwargs)
        if ended:
            # The server ends a transaction whose COMMIT it refuses.
            await execute(self, "ROLLBACK;")
        raise failure

    with monkeypatch.context() as patched:
        patched.setattr(retire_legacy_plans, "_write", writing)
        patched.setattr(asyncpg.connection.Connection, "execute", failing)
        status, summary, _ = await _retire(pg_engine, Mode.APPLY, expect={"bound_refs_map": 1})

    assert (status, summary["committed"], summary["remainder"]) == (1, False, {left: [seeded.pk]})
    assert "rollback failed" not in caplog.text
    assert await _rows(pg_engine) == before


async def test_a_failed_unlock_after_a_commit_keeps_the_runs_status(
    pg_engine: AsyncEngine,
    clock: StoreClock,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    await seed(pg_engine, clock, "conversation-1")
    await store_legacy(pg_engine, bound_refs_as_a_map, submission=True)
    execute = asyncpg.connection.Connection.execute

    async def unlock_fails(self: Any, query: str, *args: Any, **kwargs: Any) -> Any:
        if query.startswith("SELECT pg_advisory_unlock"):
            raise asyncpg.InterfaceError("conversation-1")
        return await execute(self, query, *args, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr(asyncpg.connection.Connection, "execute", unlock_fails)
        status, summary, _ = await _retire(pg_engine, Mode.APPLY, expect={"bound_refs_map": 1})

    assert (status, summary["committed"]) == (0, True)
    (logged,) = [r for r in caplog.records if r.name == retire_legacy_plans.__name__]
    assert "InterfaceError" in logged.getMessage()
    assert "conversation-" not in logged.getMessage()


@pytest.mark.parametrize(
    ("expect", "mismatch"),
    [
        pytest.param({"bound_refs_map": 2}, {"bound_refs_map": (2, 1)}, id="more"),
        pytest.param({}, {"bound_refs_map": (0, 1)}, id="none stated"),
        pytest.param({"bound_refs_map": 1, "drift": 1}, {"drift": (1, 0)}, id="another cause"),
    ],
)
async def test_counts_other_than_those_expected_write_nothing(
    pg_engine: AsyncEngine,
    clock: StoreClock,
    expect: dict[str, int],
    mismatch: dict[str, tuple[int, int]],
) -> None:
    await seed(pg_engine, clock, "conversation-1")
    await store_legacy(pg_engine, bound_refs_as_a_map, submission=True)
    before = await plan_snapshot(pg_engine)

    for mode in (Mode.COUNT, Mode.DRY_RUN, Mode.APPLY):
        status, summary, lines = await _retire(pg_engine, mode, expect=expect)
        assert (status, summary["expect_met"], summary["committed"]) == (1, False, False)
        assert summary["causes"]["bound_refs_map"] == 1
        assert summary["mismatch"] == {
            cause: {"expected": expected, "counted": counted}
            for cause, (expected, counted) in mismatch.items()
        }
        assert [line["outcome"] for line in lines] == ["would_retire"]
    assert await plan_snapshot(pg_engine) == before


async def test_an_apply_without_expected_counts_is_a_usage_error(
    pg_engine: AsyncEngine,
) -> None:
    assert await retire_legacy_plans.run(pg_engine, mode=Mode.APPLY, out=io.StringIO()) == 2
    assert retire_legacy_plans.main(["--apply"]) == 2


async def test_a_conversation_in_this_releases_form_is_not_touched(
    pg_engine: AsyncEngine,
    clock: StoreClock,
) -> None:
    await seed(pg_engine, clock, "conversation-1")
    before = await plan_snapshot(pg_engine)

    status, summary, lines = await _retire(pg_engine, Mode.APPLY, expect={})

    assert (status, summary["retiring"], summary["committed"], lines) == (0, 0, False, [])
    assert await plan_snapshot(pg_engine) == before
