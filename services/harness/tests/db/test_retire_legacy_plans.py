"""`harness.db.retire_legacy_plans` over conversations an earlier release stored.

Each conversation is `test_plan_rewrite`'s seeded one, written as the earlier
writers stored it (`tests.legacy_plans.store_legacy`): every plan in one legacy
form, keyed and hashed by its own revision, and, for the forms that reached
run submissions, each submission too.
"""

from __future__ import annotations

import copy
import io
import json
from collections.abc import Callable
from typing import Any, Final

import pytest
from harness.db import plan_rewrite, retire_legacy_plans
from harness.db.jsonb import to_json_param
from harness.db.plan_rewrite import Mode
from harness.plan_card import plan_card
from harness.run_ledger import store_plan_on
from planner.plan import PLAN_STATE_KEY, Plan, plan_revision
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from ..legacy_plans import (
    accepting_provider_difference,
    bound_refs_as_a_map,
    rolling_past_the_data,
    store_legacy,
    whole_over_the_sector,
)
from ..store_clock import StoreClock
from .test_plan_rewrite import (
    _APPROVED_AT,
    _MOVED,
    _entry_naming,
    _seed,
    _snapshot,
    clock,  # noqa: F401  # the fixture `_seed`'s callers take
)
from .test_plan_rewrite import _run as _rewrite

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
    out = io.StringIO()
    status = await retire_legacy_plans.run(
        engine, mode=mode, time_sql=StoreClock.SQL, out=out, **kw
    )
    lines = [json.loads(line) for line in out.getvalue().splitlines()]
    assert lines[0]["event"] == "retire_legacy_plans_start"
    assert lines[-1]["event"] == "retire_legacy_plans_summary"
    return status, lines[-1], lines[1:-1]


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
    clock: StoreClock,  # noqa: F811
    legacy: Callable[[_Json], _Json],
    submission: bool,
    cause: str,
) -> None:
    seeded = await _seed(pg_engine, clock, "conversation-1")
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
        assert [(line["conversation_id"], line["outcome"]) for line in lines] == [
            (seeded.conversation_id, "would_retire")
        ]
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
    (conversation,) = expected["conversations"].values()
    conversation.update(lease_segment_id=None, lease_owner=None, lease_expires_at=None)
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
    clock: StoreClock,  # noqa: F811
    legacy: Callable[[_Json], _Json],
    submission: bool,
    cause: str,
) -> None:
    # The conversation holds a plan a later turn stored in this release's form
    # beside its legacy ones.
    seeded = await _seed(pg_engine, clock, "conversation-1")
    await store_legacy(pg_engine, legacy, submission=submission)
    readable = Plan.model_validate(_entry_naming("rank")["plan"])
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
    for targets in (plan_rewrite.CURRENT_TARGETS, _MOVED):
        assert (await _rewrite(pg_engine, Mode.COUNT, targets=targets))[0] == 1

    status, summary, _ = await _retire(pg_engine, Mode.APPLY, expect={cause: 1})
    assert (status, summary["committed"]) == (0, True)

    status, summary, lines = await _rewrite(pg_engine, Mode.APPLY)
    assert (status, summary["rewritten"], lines) == (0, 0, [])
    status, summary, lines = await _rewrite(pg_engine, Mode.APPLY, targets=_MOVED)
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
    plan = Plan.model_validate(_entry_naming("sum_of")["plan"]).approve(at=_APPROVED_AT)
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
    named = Plan.model_validate(_entry_naming("rank")["plan"])
    naming = copy.deepcopy(_entry_naming("compare")["plan"])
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


async def _no_change(engine: AsyncEngine, pk: int) -> None:
    pass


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
            bound_refs_as_a_map, _pause_on_its_card, True, "in_card", "in_card", id="in a card"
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
    clock: StoreClock,  # noqa: F811
    legacy: Callable[[_Json], _Json],
    spoil: Callable[[AsyncEngine, int], Any],
    before_legacy: bool,
    left: str,
    found: str,
) -> None:
    # The run retires the second conversation and leaves the first.
    seeded = await _seed(pg_engine, clock, "conversation-1")
    retired = await _seed(pg_engine, clock, "conversation-2")
    if before_legacy:
        await spoil(pg_engine, seeded.pk)
    await store_legacy(pg_engine, legacy, submission=True, conversation=seeded.pk)
    await store_legacy(pg_engine, bound_refs_as_a_map, submission=True, conversation=retired.pk)
    if not before_legacy:
        await spoil(pg_engine, seeded.pk)
    before = await _rows(pg_engine)

    status, summary, lines = await _retire(pg_engine, Mode.APPLY, expect={"bound_refs_map": 1})

    assert (status, summary["committed"], summary["remainder"]) == (1, True, {left: [seeded.pk]})
    assert [(line["conversation"], line["outcome"], line["reason"]) for line in lines] == [
        (seeded.pk, "skipped", left),
        (retired.pk, "retired", None),
    ]
    assert found in {detail["reason"] for detail in lines[0]["details"]}
    after = await _rows(pg_engine)
    for table, held in before.items():
        assert _of(after[table], seeded.pk) == _of(held, seeded.pk), table


def _of(rows: dict[str, _Json], pk: int) -> dict[str, _Json]:
    """The rows of conversation row `pk`, a turn's by its cursor."""
    return {key: row for key, row in rows.items() if pk in (row.get("conversation"), row.get("id"))}


@pytest.mark.parametrize(
    "expect",
    [
        pytest.param({"bound_refs_map": 2}, id="more"),
        pytest.param({}, id="none stated"),
        pytest.param({"bound_refs_map": 1, "drift": 1}, id="another cause"),
    ],
)
async def test_counts_other_than_those_expected_write_nothing(
    pg_engine: AsyncEngine,
    clock: StoreClock,  # noqa: F811
    expect: dict[str, int],
) -> None:
    await _seed(pg_engine, clock, "conversation-1")
    await store_legacy(pg_engine, bound_refs_as_a_map, submission=True)
    before = await _snapshot(pg_engine)

    for mode in (Mode.COUNT, Mode.DRY_RUN, Mode.APPLY):
        status, summary, lines = await _retire(pg_engine, mode, expect=expect)
        assert (status, summary["expect_met"], summary["committed"]) == (1, False, False)
        assert summary["causes"]["bound_refs_map"] == 1
        assert [line["outcome"] for line in lines] == ["would_retire"]
    assert await _snapshot(pg_engine) == before


async def test_an_apply_without_expected_counts_is_a_usage_error(
    pg_engine: AsyncEngine,
) -> None:
    assert await retire_legacy_plans.run(pg_engine, mode=Mode.APPLY, out=io.StringIO()) == 2
    assert retire_legacy_plans.main(["--apply"]) == 2


async def test_a_conversation_in_this_releases_form_is_not_touched(
    pg_engine: AsyncEngine,
    clock: StoreClock,  # noqa: F811
) -> None:
    await _seed(pg_engine, clock, "conversation-1")
    before = await _snapshot(pg_engine)

    status, summary, lines = await _retire(pg_engine, Mode.APPLY, expect={})

    assert (status, summary["retiring"], summary["committed"], lines) == (0, 0, False, [])
    assert await _snapshot(pg_engine) == before
