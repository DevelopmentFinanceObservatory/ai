"""`harness.db.conversion_restore`: a converted conversation goes back to its
before-images, a conversation born on `/v2` or written since its conversion is left
as it is, and a restored conversation loads and converts again once `/v2` returns.
A write since the conversion is any write of a row the restore puts back, whatever
makes it (`0008_conversation_last_write_xid.sql`)."""

from __future__ import annotations

import ast
import asyncio
import dataclasses
import io
import json
import re
from argparse import Namespace
from collections.abc import Awaitable, Callable, Iterator
from datetime import timedelta
from functools import partial
from pathlib import Path
from types import ModuleType
from typing import Any, Final

import harness
import pytest
from harness.db import conversion_restore, plan_rewrite, price_key_rewrite, retire_legacy_plans
from harness.db.conversion import Conversion, ConversionOutcome, StoredValues
from harness.db.conversion_restore import _TRIGGER_TABLES, Mode, TriggerVerb
from harness.db.migrate import apply_pending
from harness.db.price_key_rewrite import CONVERSION_TARGETS, TARGETS_NAME
from harness.db.price_key_rewrite import Mode as RewriteMode
from harness.graph.seeds import seeds_slot
from harness.turn.conversation.store.convert import HISTORY_STUBS_KEY
from harness.turn.conversation.store.serialize import COMPONENT_ITEM_PREFIX, TURN_ITEM_PREFIX
from harness.turn.conversation.store.store import StudioStore
from harness.turn.conversation.store.writes import _delta_write, insert_card_lineage, write_delta
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine
from testkit.harness.data_mcp_definitions import SearchStub, serving_apis

from ..support.db import seed_reader_500
from ..support.studio.store_clock import StoreClock
from .test_price_key_rewrite import _DAC2A, _DEFAULT, _OLD_V1, _V1, _new, _run, _seed

type _Json = dict[str, Any]

_LINEAGE = "card_1"


async def _restore(engine: AsyncEngine, mode: Mode = Mode.APPLY) -> tuple[int, list[_Json]]:
    out = io.StringIO()
    status = await conversion_restore.run(engine, mode=mode, time_sql=StoreClock.SQL, out=out)
    lines = [json.loads(line) for line in out.getvalue().splitlines()]
    assert lines[0]["event"] == "conversion_restore_start"
    return status, lines[1:-1]


async def _rows(engine: AsyncEngine, pk: int | None = None) -> dict[str, list[Any]]:
    """Every row a conversion or a restore writes, of conversation `pk` alone when
    given, less the versions they bump."""
    async with engine.connect() as conn:
        return {
            table: [tuple(row) for row in await conn.execute(text(query), {"pk": pk})]
            for table, query in (
                (
                    "conversations",
                    "SELECT id, turn_state::text FROM conversations "
                    "WHERE CAST(:pk AS bigint) IS NULL OR id = :pk ORDER BY 1",
                ),
                (
                    "conversation_turns",
                    "SELECT conversation, position, record::text FROM conversation_turns "
                    "WHERE CAST(:pk AS bigint) IS NULL OR conversation = :pk ORDER BY 1, 2",
                ),
                (
                    "turn_cursors",
                    "SELECT id, state::text FROM turn_cursors "
                    "WHERE CAST(:pk AS bigint) IS NULL OR conversation = :pk ORDER BY 1",
                ),
                (
                    "conversation_card_lineage",
                    "SELECT conversation, component_id, spec_id, members::text "
                    "FROM conversation_card_lineage "
                    "WHERE CAST(:pk AS bigint) IS NULL OR conversation = :pk ORDER BY 1, 2",
                ),
            )
        }


async def _with_lineage(engine: AsyncEngine, pk: int) -> None:
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO conversation_card_lineage (conversation, component_id, spec_id, "
                "content_version, requested_spec_id, requested_content_version, members) "
                "VALUES (:pk, :card, :spec, 'cv_1', :spec, 'cv_1', CAST('[]' AS json))"
            ),
            {"pk": pk, "card": _LINEAGE, "spec": _V1},
        )


async def _adds_a_turn_and_drops_the_lineage(values: StoredValues) -> Conversion:
    """A conversion that closes the open turn `abandoned`, adding its record, and
    deletes the card lineage, as a conversion of a refused dataset does."""
    return Conversion(
        ConversionOutcome.CONVERTED,
        StoredValues(
            turn_state={**values.turn_state, "v2_converted": True},
            turns=(*values.turns, {"user": "And now?", "error": "abandoned"}),
            components=values.components,
            open_turn=values.open_turn,
            lineages={},
        ),
    )


async def test_a_restore_puts_every_row_back_and_a_rerun_changes_nothing(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    pk = await _seed(pg_engine, "conv-restore")
    await _with_lineage(pg_engine, pk)
    before = await _rows(pg_engine)
    status, _, _ = await _run(
        pg_engine, RewriteMode.APPLY, new_key=_new, convert=_adds_a_turn_and_drops_the_lineage
    )
    assert status == 0
    converted = await _rows(pg_engine)
    assert len(converted["conversation_turns"]) == 2
    assert converted["conversation_card_lineage"] == []

    status, (line,) = await _restore(pg_engine, Mode.DRY_RUN)
    assert (status, line["outcome"]) == (0, "would_restore")
    assert await _rows(pg_engine) == converted

    status, (line,) = await _restore(pg_engine)

    assert (status, line["outcome"]) == (0, "restored")
    assert await _rows(pg_engine) == before
    status, lines = await _restore(pg_engine)
    assert (status, lines) == (0, [])
    assert await _rows(pg_engine) == before


async def test_a_converted_conversation_restored_loads_and_converts_again(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    """Convert on load, restore, and load again: the restored rows are the version 1
    rows, unstamped, and the next load of a `/v2` release converts them again."""
    await _seed(pg_engine, "conv-reload")
    before = await _rows(pg_engine)
    store = StudioStore(pg_engine, **clock.store_kwargs)
    async with serving_apis(SearchStub()):
        first = await store.load("user-1", "conv-reload")
    assert first is not None
    (new_id,) = first.aliases.values()

    status, (line,) = await _restore(pg_engine)

    assert (status, line["outcome"]) == (0, "restored")
    assert await _rows(pg_engine) == before
    async with serving_apis(SearchStub()):
        again = await StudioStore(pg_engine, **clock.store_kwargs).load("user-1", "conv-reload")
    assert again is not None
    assert again.aliases == {_V1: new_id}
    assert set(again.turns[0]["specs"]) == {new_id}


async def _running_inputs(engine: AsyncEngine, pk: int) -> _Json:
    async with engine.connect() as conn:
        return json.loads(
            (
                await conn.execute(
                    text(
                        "SELECT inputs::text FROM turn_cursors "
                        "WHERE conversation = :pk AND status = 'running'"
                    ),
                    {"pk": pk},
                )
            ).scalar_one()
        )


async def _open_with_seeds(engine: AsyncEngine, pk: int, seeds: list[Any]) -> None:
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "UPDATE turn_cursors SET inputs = CAST(:inputs AS json) "
                "WHERE conversation = :pk AND status = 'running'"
            ),
            {"pk": pk, "inputs": json.dumps({"message": "Aid to Kenya?", "seeds": seeds})},
        )


@pytest.mark.parametrize(
    "posted",
    [{"spec": _DAC2A}, {"dataset": {"id": "spec_" + "2" * 32}, "steps": []}],
    ids=["version-1-seed", "v2-seed"],
)
async def test_the_previous_releases_seed_reader_refuses_a_seed_a_converted_turn_holds(
    pg_engine: AsyncEngine, clock: StoreClock, posted: _Json
) -> None:
    """A turn opened on a converted conversation holds its seeds as this release's
    `seeds_slot` keeps them, which the release before `/v2` Studio refuses
    `seed_invalid` instead of reading as a seed of its own form."""
    pk = await _seed(pg_engine, "conv-seeded-v2")
    async with serving_apis(SearchStub()):
        loaded = await StudioStore(pg_engine, **clock.store_kwargs).load("user-1", "conv-seeded-v2")
    assert loaded is not None
    await _open_with_seeds(pg_engine, pk, seeds_slot([posted]))

    (entry,) = (await _running_inputs(pg_engine, pk))["seeds"]
    read = seed_reader_500.slot_seed(0, entry)

    assert isinstance(read, seed_reader_500.SeedRefusal)
    assert read.code == "seed_invalid"


async def test_a_conversation_born_on_v2_or_written_since_its_conversion_is_left(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    born = await _seed(pg_engine, "conv-born")
    written = await _seed(pg_engine, "conv-written")
    async with pg_engine.begin() as conn:
        await conn.execute(
            text(
                "UPDATE conversations SET turn_state = turn_state || '{\"v2_converted\": true}' "
                "WHERE id = :pk"
            ),
            {"pk": born},
        )
    status, _, _ = await _run(
        pg_engine,
        RewriteMode.APPLY,
        new_key=_new,
        convert=_adds_a_turn_and_drops_the_lineage,
        conversations=[written],
    )
    assert status == 0
    async with pg_engine.begin() as conn:
        await conn.execute(
            text(
                "UPDATE conversations SET turn_state = turn_state || '{\"turn_index\": 2}' WHERE id = :pk"
            ),
            {"pk": written},
        )
    held = await _rows(pg_engine)

    status, lines = await _restore(pg_engine)

    assert status == 0
    assert {line["conversation"]: line["outcome"] for line in lines} == {
        born: "v2_born",
        written: "written_since",
    }
    assert await _rows(pg_engine) == held


async def _stamp(engine: AsyncEngine, pk: int) -> None:
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "UPDATE conversations SET turn_state = turn_state || '{\"v2_converted\": true}' "
                "WHERE id = :pk"
            ),
            {"pk": pk},
        )


async def test_a_key_move_after_the_stamp_is_no_conversion_to_restore(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    """A key move of a stamped conversation records a stamped before-image. Restore
    goes past it to the conversion's own: a conversation born on `/v2` and only ever
    rekeyed is `v2_born`, and one converted and then rekeyed is `written_since`, so
    neither is put back to a stamped state."""
    born = await _seed(pg_engine, "conv-born-rekeyed")
    converted = await _seed(pg_engine, "conv-converted-rekeyed")
    await _stamp(pg_engine, born)
    status, _, _ = await _run(
        pg_engine,
        RewriteMode.APPLY,
        new_key=_new,
        convert=_adds_a_turn_and_drops_the_lineage,
        conversations=[converted],
    )
    assert status == 0
    # A decision under an old key again, as a later release's key change leaves one.
    async with pg_engine.begin() as conn:
        await conn.execute(
            text(
                "UPDATE conversations SET turn_state = jsonb_set(turn_state, "
                "'{turn_price_decisions}', CAST(:moved AS jsonb)) WHERE id = :pk"
            ),
            {"pk": converted, "moved": json.dumps({_OLD_V1: _DEFAULT})},
        )
    status, _, rekeyed = await _run(pg_engine, RewriteMode.APPLY, new_key=_new)
    assert status == 0
    assert {line["conversation"] for line in rekeyed} == {born, converted}
    held = await _rows(pg_engine)

    status, lines = await _restore(pg_engine)

    assert status == 0
    assert {line["conversation"]: line["outcome"] for line in lines} == {
        born: "v2_born",
        converted: "written_since",
    }
    assert await _rows(pg_engine) == held


async def test_a_key_only_record_of_an_unstamped_image_is_no_conversion(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    """A restore knows a conversion by its `v2_conversion` record. A
    `price_key_rewrite` record, as a key move with no conversion writes, is none,
    whatever its before-image holds, so the stamped conversation is `v2_born`."""
    pk = await _seed(pg_engine, "conv-key-only")
    status, _, _ = await _run(
        pg_engine, RewriteMode.APPLY, new_key=_new, convert=_adds_a_turn_and_drops_the_lineage
    )
    assert status == 0
    async with pg_engine.begin() as conn:
        relabelled = await conn.execute(
            text(
                f"UPDATE {plan_rewrite.CONVERSATIONS_TABLE} SET targets = :key_only "
                "WHERE conversation = :pk AND targets = :conversion"
            ),
            {"pk": pk, "key_only": TARGETS_NAME, "conversion": CONVERSION_TARGETS},
        )
    assert relabelled.rowcount == 1
    held = await _rows(pg_engine)

    status, (line,) = await _restore(pg_engine)

    assert (status, line["outcome"]) == (0, "v2_born")
    assert await _rows(pg_engine) == held


async def test_a_conversion_record_with_no_written_xid_is_no_conversion(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    """A record whose `written_xid` is NULL, as one from before 0008 or one a
    recreated table took, cannot say whether anything wrote since, so the
    conversation is `v2_born` and its rows stay as they are."""
    pk = await _seed(pg_engine, "conv-no-xid")
    status, _, _ = await _run(
        pg_engine, RewriteMode.APPLY, new_key=_new, convert=_adds_a_turn_and_drops_the_lineage
    )
    assert status == 0
    async with pg_engine.begin() as conn:
        nulled = await conn.execute(
            text(
                f"UPDATE {plan_rewrite.CONVERSATIONS_TABLE} SET written_xid = NULL WHERE conversation = :pk"
            ),
            {"pk": pk},
        )
    assert nulled.rowcount >= 1
    held = await _rows(pg_engine)

    status, (line,) = await _restore(pg_engine)

    assert (status, line["outcome"]) == (0, "v2_born")
    assert await _rows(pg_engine) == held


@pytest.mark.parametrize("dropped", [False, True], ids=["held", "dropped"])
async def test_a_conversation_no_conversion_recorded_is_named_for_its_stamp(
    pg_engine: AsyncEngine, clock: StoreClock, dropped: bool
) -> None:
    """With no record, an unstamped conversation was never converted, and a stamped
    one is born on `/v2`, or has no before-images once `--drop-backup` dropped them.
    A dry run then commits nothing, the record tables included, so the `--apply` run
    after it names the conversation `no_backup` too."""
    unconverted = await _seed(pg_engine, "conv-never")
    stamped = await _seed(pg_engine, "conv-stamped")
    status, _, _ = await _run(
        pg_engine,
        RewriteMode.APPLY,
        new_key=_new,
        convert=_adds_a_turn_and_drops_the_lineage,
        conversations=[stamped],
    )
    assert status == 0
    if dropped:
        async with pg_engine.begin() as conn:
            for table in (
                plan_rewrite.BACKUP_TABLE,
                plan_rewrite.CONVERSATIONS_TABLE,
                plan_rewrite.MAP_TABLE,
            ):
                await conn.execute(text(f"DROP TABLE {table}"))
    else:
        async with pg_engine.begin() as conn:
            for table in (plan_rewrite.BACKUP_TABLE, plan_rewrite.CONVERSATIONS_TABLE):
                await conn.execute(text(f"DELETE FROM {table}"))

    for mode in (Mode.DRY_RUN, Mode.APPLY):
        status, lines = await _restore(pg_engine, mode)

        assert status == 0
        assert {line["conversation"]: line["outcome"] for line in lines} == {
            unconverted: "not_converted",
            stamped: "no_backup" if dropped else "v2_born",
        }
        async with pg_engine.connect() as conn:
            held = await conn.scalar(
                text("SELECT to_regclass(:table)"), {"table": plan_rewrite.BACKUP_TABLE}
            )
        assert (held is None) is dropped


async def _drop_backup(engine: AsyncEngine) -> tuple[int, list[_Json]]:
    out = io.StringIO()
    status = await plan_rewrite.run(
        engine, mode=plan_rewrite.Mode.DROP_BACKUP, time_sql=StoreClock.SQL, out=out
    )
    lines = [json.loads(line) for line in out.getvalue().splitlines()]
    assert lines[0]["event"] == "plan_rewrite_start"
    return status, lines[1:]


async def _by_main(
    engine: AsyncEngine, job: ModuleType, *arguments: str
) -> tuple[int, list[_Json]]:
    """`job`'s command line run on `engine`: its status and its lines after the start's."""
    out = io.StringIO()
    work: list[Callable[[AsyncEngine], Awaitable[int]]] = []

    def run_job(_: str, given: Callable[[AsyncEngine], Awaitable[int]]) -> int:
        work.append(given)
        return 0

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(job, "run_job", run_job)
        patch.setattr(job, "run", partial(job.run, out=out))
        job.main(arguments)
        status = await work[0](engine)
    return status, [json.loads(line) for line in out.getvalue().splitlines()][1:]


async def _converted_days_ago(engine: AsyncEngine, pk: int, days: float) -> str:
    """Date conversation `pk`'s before-images `days` back; the time they become
    droppable, seven days on, as `--drop-backup` prints it."""
    async with engine.begin() as conn:
        taken = await conn.scalar(
            text(
                f"UPDATE {plan_rewrite.BACKUP_TABLE} "
                "SET taken_at = now() - make_interval(secs => :secs) "
                "WHERE conversation = :pk RETURNING taken_at"
            ),
            {"pk": pk, "secs": days * 86400},
        )
    return (taken + timedelta(days=7)).isoformat()


async def _imaged(engine: AsyncEngine) -> set[int]:
    async with engine.connect() as conn:
        held = await conn.scalar(
            text("SELECT to_regclass(:table)"), {"table": plan_rewrite.BACKUP_TABLE}
        )
        if held is None:
            return set()
        rows = await conn.execute(
            text(f"SELECT DISTINCT conversation FROM {plan_rewrite.BACKUP_TABLE}")
        )
        return {pk for (pk,) in rows}


@pytest.mark.parametrize(
    ("ages", "kept"),
    [((8, 6), {1}), ((6, 6), {0, 1}), ((8, 8), set()), ((7, 6), {1})],
    ids=["one-inside", "all-inside", "all-outside", "seven-days-is-outside"],
)
async def test_drop_backup_keeps_each_conversion_younger_than_seven_days(
    pg_engine: AsyncEngine, clock: StoreClock, ages: tuple[int, int], kept: set[int]
) -> None:
    """`--drop-backup` keeps every before-image of a conversation converted within
    seven days, prints when it can be dropped and exits 1; it drops the rest, which
    a restore then names `no_backup`, and drops the tables when it keeps none."""
    pks = [await _seed(pg_engine, f"conv-aged-{index}") for index in range(2)]
    status, _, _ = await _run(
        pg_engine, RewriteMode.APPLY, new_key=_new, convert=_adds_a_turn_and_drops_the_lineage
    )
    assert status == 0
    droppable = [
        await _converted_days_ago(pg_engine, pk, days) for pk, days in zip(pks, ages, strict=True)
    ]

    status, lines = await _drop_backup(pg_engine)

    *held, summary = lines
    assert status == (1 if kept else 0)
    assert [(line["conversation"], line["reason"], line["droppable_at"]) for line in held] == [
        (pks[index], "rollback_window", droppable[index]) for index in sorted(kept)
    ]
    assert summary["remainder"] == (
        {"rollback_window": [pks[index] for index in sorted(kept)]} if kept else {}
    )
    assert await _imaged(pg_engine) == {pks[index] for index in kept}

    status, lines = await _restore(pg_engine)
    assert status == 0
    assert {line["conversation"]: line["outcome"] for line in lines} == {
        pk: "restored" if index in kept else "no_backup" for index, pk in enumerate(pks)
    }


async def _refuses_a_dataset(values: StoredValues) -> Conversion:
    """A conversion in which dfo-apis refused the version 1 dataset."""
    conversion = await _adds_a_turn_and_drops_the_lineage(values)
    return dataclasses.replace(conversion, refused={_V1: "no_family"})


async def test_a_conversion_with_refusals_keeps_its_before_image_at_any_age(
    pg_engine: AsyncEngine, clock: StoreClock, capsys: pytest.CaptureFixture[str]
) -> None:
    """A conversation whose conversion refused a dataset holds that dataset's blocks
    in its before-image alone: the run, dry or applied, names it on a line of its own
    and exits 0, `--drop-backup` keeps it however old, and a restore still puts it
    back."""
    refused = await _seed(pg_engine, "conv-refused")
    clean = await _seed(pg_engine, "conv-clean")
    before = await _rows(pg_engine, refused)
    for mode in (RewriteMode.DRY_RUN, RewriteMode.APPLY):
        status, summary, lines = await _run(
            pg_engine, mode, new_key=_new, convert=_refuses_a_dataset, conversations=[refused]
        )
        assert (status, summary["converted"], summary["converted_with_refusals"]) == (0, 1, 1)
        assert lines[-1] == {
            "event": "price_key_rewrite_refusals",
            "mode": mode.value,
            "converted_with_refusals": 1,
            "conversations": [refused],
        }
    status, summary, _ = await _run(
        pg_engine,
        RewriteMode.APPLY,
        new_key=_new,
        convert=_adds_a_turn_and_drops_the_lineage,
        conversations=[clean],
    )
    assert (status, summary["converted_with_refusals"]) == (0, 0)
    for pk in (refused, clean):
        await _converted_days_ago(pg_engine, pk, 30)

    capsys.readouterr()
    status, (line, summary) = await _drop_backup(pg_engine)

    assert status == 1
    assert "kept with no end date" in capsys.readouterr().err
    assert (line["conversation"], line["reason"], line["droppable_at"]) == (
        refused,
        "conversion_refusals",
        None,
    )
    assert summary["remainder"] == {"conversion_refusals": [refused]}
    assert await _imaged(pg_engine) == {refused}
    status, lines = await _restore(pg_engine)
    assert status == 0
    assert {line["conversation"]: line["outcome"] for line in lines} == {
        refused: "restored",
        clean: "no_backup",
    }
    assert await _rows(pg_engine, refused) == before


async def _release(engine: AsyncEngine, pk: int, *flags: str) -> tuple[int, _Json]:
    """`--release-backup`'s status and its conversation's line."""
    status, (line, summary) = await _by_main(
        engine, plan_rewrite, "--release-backup", str(pk), *flags
    )
    assert summary["event"] == "plan_rewrite_summary"
    return status, line


async def test_a_refusal_inside_its_window_is_counted_and_its_release_waits(
    pg_engine: AsyncEngine, clock: StoreClock, capsys: pytest.CaptureFixture[str]
) -> None:
    """A conversation converted with a refusal minutes ago is inside its seven days:
    its line gives the window's end and the stderr count includes it, and
    `--release-backup` refuses until the window has passed, then deletes that
    conversation's before-images alone, which a restore names `no_backup`."""
    pk = await _seed(pg_engine, "conv-fresh-refusal")
    other = await _seed(pg_engine, "conv-other-refusal")
    status, _, _ = await _run(
        pg_engine, RewriteMode.APPLY, new_key=_new, convert=_refuses_a_dataset
    )
    assert status == 0
    async with pg_engine.connect() as conn:
        taken = await conn.scalar(
            text(f"SELECT max(taken_at) FROM {plan_rewrite.BACKUP_TABLE} WHERE conversation = :pk"),
            {"pk": pk},
        )

    capsys.readouterr()
    status, (line, _, _) = await _drop_backup(pg_engine)

    assert status == 1
    window_ends_at = (taken + timedelta(days=7)).isoformat()
    assert (line["reason"], line["in_window"], line["window_ends_at"], line["droppable_at"]) == (
        "conversion_refusals",
        True,
        window_ends_at,
        None,
    )
    assert "2 converted within 7 days" in capsys.readouterr().err
    status, line = await _release(pg_engine, pk, "--apply")
    assert (status, line["outcome"], line["window_ends_at"]) == (1, "backup_kept", window_ends_at)
    an_hour = 1 / 24
    await _converted_days_ago(pg_engine, pk, 7 - an_hour)
    assert (await _release(pg_engine, pk, "--apply"))[0] == 1
    assert await _imaged(pg_engine) == {pk, other}

    await _converted_days_ago(pg_engine, pk, 7 + an_hour)
    # A later key move's fresh before-image of the conversation, which
    # `window_ends_at` leaves out and the release's age must too.
    async with pg_engine.begin() as conn:
        for statement in (_LATE_RECORD, _LATE_IMAGE):
            await conn.execute(
                text(statement.replace("'v2_conversion'", f"'{TARGETS_NAME}'")), {"pk": pk}
            )
        images = await conn.scalar(
            text(f"SELECT count(*) FROM {plan_rewrite.BACKUP_TABLE} WHERE conversation = :pk"),
            {"pk": pk},
        )
        await conn.execute(
            text(f"INSERT INTO {plan_rewrite.MAP_TABLE} VALUES ('late', :pk, 'old', 'new')"),
            {"pk": pk},
        )
    deleted = {plan_rewrite.MAP_TABLE: 1, plan_rewrite.BACKUP_TABLE: images}
    status, line = await _release(pg_engine, pk)
    assert (status, line["outcome"], line["deleted"]) == (0, "would_release", deleted)
    assert await _imaged(pg_engine) == {pk, other}
    status, line = await _release(pg_engine, pk, "--apply")
    assert (status, line["outcome"], line["deleted"]) == (0, "backup_released", deleted)
    assert await _imaged(pg_engine) == {other}
    status, line = await _release(pg_engine, pk, "--apply")
    assert (status, line["outcome"]) == (1, "not_held")
    _, lines = await _restore(pg_engine)
    assert {line["conversation"]: line["outcome"] for line in lines} == {
        pk: "no_backup",
        other: "restored",
    }


async def test_a_release_takes_the_record_tables_in_the_writers_order(
    pg_engine: AsyncEngine, clock: StoreClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With a conversion between its record and its before-image, the release waits at
    the first table and holds none the conversion still needs: the conversion
    finishes, and the release exits 3 past `DROP_LOCK_TIMEOUT_S` with nothing changed."""
    pk = await _seed(pg_engine, "conv-release-racing")
    status, _, _ = await _run(
        pg_engine, RewriteMode.APPLY, new_key=_new, convert=_refuses_a_dataset
    )
    assert status == 0
    await _converted_days_ago(pg_engine, pk, 30)
    monkeypatch.setattr(plan_rewrite, "DROP_LOCK_TIMEOUT_S", 0.5)

    async with pg_engine.connect() as writer:
        await writer.execute(text(_LATE_RECORD), {"pk": pk})
        out = io.StringIO()
        release = asyncio.create_task(
            plan_rewrite.run(pg_engine, mode=plan_rewrite.Mode.APPLY, release=pk, out=out)
        )
        await asyncio.sleep(0.2)
        await asyncio.wait_for(writer.execute(text(_LATE_IMAGE), {"pk": pk}), timeout=0.2)
        assert await asyncio.wait_for(release, timeout=10) == 3
        await writer.commit()
    assert await _imaged(pg_engine) == {pk}
    assert (await _release(pg_engine, pk, "--apply"))[0] == 1


@pytest.mark.parametrize("table", [plan_rewrite.MAP_TABLE, plan_rewrite.CONVERSATIONS_TABLE])
async def test_drop_backup_refuses_when_a_record_table_is_missing(
    pg_engine: AsyncEngine, clock: StoreClock, table: str
) -> None:
    """With before-images held and another record table gone, `--drop-backup` cannot
    read the holds: it exits 1, creates nothing and keeps every before-image. So does
    `--release-backup`, and `--drop-triggers`, which cannot read what could be
    restored without `plan_rewrite_conversations` and counts it without the maps.
    `--create-triggers` makes the triggers again and no table."""
    pk = await _seed(pg_engine, "conv-missing-table")
    status, _, _ = await _run(
        pg_engine, RewriteMode.APPLY, new_key=_new, convert=_refuses_a_dataset
    )
    assert status == 0
    await _converted_days_ago(pg_engine, pk, 30)
    async with pg_engine.begin() as conn:
        await conn.execute(text(f"DROP TABLE {table}"))

    made = await _triggers(pg_engine)
    status, line = await _change_triggers(pg_engine, TriggerVerb.DROP)
    unread = table == plan_rewrite.CONVERSATIONS_TABLE
    assert (status, line["outcome"]) == (1, "refused")
    assert line.get("missing_records") == ([table] if unread else None)
    assert line.get("restorable") == (None if unread else [pk])
    async with pg_engine.begin() as conn:
        await conn.execute(text("DROP TRIGGER turn_cursors_updated ON turn_cursors"))
    status, line = await _change_triggers(pg_engine, TriggerVerb.CREATE)
    assert (status, line["outcome"]) == (0, "created")
    assert await _triggers(pg_engine) == made
    status, line = await _release(pg_engine, pk, "--apply")
    assert (status, line["outcome"]) == (1, "not_held")

    status, lines = await _drop_backup(pg_engine)

    assert (status, len(lines), lines[-1]["remainder"]) == (1, 1, {})
    assert await _imaged(pg_engine) == {pk}
    async with pg_engine.connect() as conn:
        assert await conn.scalar(text("SELECT to_regclass(:t)"), {"t": table}) is None


async def _stubs_a_reading(values: StoredValues) -> Conversion:
    """A conversion recorded under the plain target whose added turn record holds a
    history stub, as a refusing conversion recorded before the refusals' own targets
    existed leaves it."""
    conversion = await _adds_a_turn_and_drops_the_lineage(values)
    *turns, added = conversion.values.turns
    stub = {"sentence": "The reading", "spec_id": _V1, "refused": "no_family"}
    stubbed = {**added, HISTORY_STUBS_KEY: [stub]}
    return dataclasses.replace(
        conversion, values=dataclasses.replace(conversion.values, turns=(*turns, stubbed))
    )


@pytest.mark.parametrize("path", ["load", "stub"])
async def test_a_refusal_by_the_load_or_on_record_holds_the_before_image(
    pg_engine: AsyncEngine, clock: StoreClock, path: str
) -> None:
    """A load's conversion with refusals is recorded under the refusals' targets as
    the sweep's is, and a plain conversion record whose turn records hold a history
    stub is held as a refusal too: either way `--drop-backup` keeps it however old."""
    pk = await _seed(pg_engine, f"conv-{path}")
    if path == "load":
        rewritten = await price_key_rewrite.convert_conversation(
            pg_engine, pk, convert=_refuses_a_dataset, deadline_s=30, time_sql=StoreClock.SQL
        )
        assert rewritten.outcome is price_key_rewrite.Outcome.REWRITTEN
    else:
        status, _, _ = await _run(
            pg_engine, RewriteMode.APPLY, new_key=_new, convert=_stubs_a_reading
        )
        assert status == 0
    async with pg_engine.connect() as conn:
        targets = await conn.scalar(
            text(
                f"SELECT targets FROM {plan_rewrite.CONVERSATIONS_TABLE} WHERE conversation = :pk"
            ),
            {"pk": pk},
        )
    assert targets == ("v2_conversion_with_refusals" if path == "load" else "v2_conversion")
    await _converted_days_ago(pg_engine, pk, 30)

    status, (line, _) = await _drop_backup(pg_engine)

    assert (status, line["conversation"], line["reason"]) == (1, pk, "conversion_refusals")
    assert await _imaged(pg_engine) == {pk}
    assert plan_rewrite.HISTORY_STUBS == HISTORY_STUBS_KEY


_LATE_RECORD: Final = (
    f"INSERT INTO {plan_rewrite.CONVERSATIONS_TABLE} (rewrite_id, conversation, targets) "
    "VALUES ('late', :pk, 'v2_conversion')"
)
_LATE_IMAGE: Final = (
    f"INSERT INTO {plan_rewrite.BACKUP_TABLE} (rewrite_id, conversation, table_name, row) "
    "VALUES ('late', :pk, 'conversations', CAST('{}' AS json))"
)


@pytest.mark.parametrize("case", ["waits", "times-out", "between-inserts", "deadlock"])
async def test_drop_backup_holds_a_conversion_that_commits_while_it_decides(
    pg_engine: AsyncEngine, clock: StoreClock, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """A conversion writing the record tables while `--drop-backup` runs holds them.
    The drop waits, and once the conversion commits it reads it and keeps the
    before-images, also when it starts between the conversion's record and its
    before-image, since it locks the tables in the writers' order. Past
    `DROP_LOCK_TIMEOUT_S`, or chosen as a deadlock's victim by a writer taking them
    out of order, it changes nothing and exits 3."""
    pk = await _seed(pg_engine, "conv-racing")
    status, _, _ = await _run(
        pg_engine, RewriteMode.APPLY, new_key=_new, convert=_adds_a_turn_and_drops_the_lineage
    )
    assert status == 0
    await _converted_days_ago(pg_engine, pk, 30)
    if case == "times-out":
        monkeypatch.setattr(plan_rewrite, "DROP_LOCK_TIMEOUT_S", 0.2)

    async with pg_engine.connect() as writer:
        # A conversion of the same conversation, its before-image fresh, not yet
        # committed. The deadlock's writer takes the tables out of order and waits
        # longer than the drop before it checks for a deadlock, so the drop is the
        # victim.
        first, second = (
            (_LATE_IMAGE, _LATE_RECORD)
            if case == "deadlock"
            else (
                _LATE_RECORD,
                _LATE_IMAGE,
            )
        )
        if case == "deadlock":
            await writer.execute(text("SET deadlock_timeout = '10s'"))
        await writer.execute(text(first), {"pk": pk})
        if case in {"waits", "times-out"}:
            await writer.execute(text(second), {"pk": pk})
        drop = asyncio.create_task(_drop_backup(pg_engine))
        await asyncio.sleep(0.5 if case != "times-out" else 1.0)
        if case in {"between-inserts", "deadlock"}:
            await asyncio.wait_for(writer.execute(text(second), {"pk": pk}), timeout=15)
        if case != "times-out":
            assert case == "deadlock" or not drop.done()
            await writer.commit()
        status, lines = await asyncio.wait_for(drop, timeout=15)
        if case == "times-out":
            await writer.rollback()

    if case in {"waits", "between-inserts"}:
        line, summary = lines
        assert (status, line["conversation"], line["reason"]) == (1, pk, "rollback_window")
        assert summary["remainder"] == {"rollback_window": [pk]}
    else:
        assert (status, lines[-1]["remainder"]) == (3, {})
    assert await _imaged(pg_engine) == {pk}


type _Write = Callable[[AsyncEngine, int], Awaitable[None]]


async def _first_cursor(engine: AsyncEngine, pk: int) -> tuple[int, str]:
    async with engine.connect() as conn:
        row = (
            await conn.execute(
                text(
                    "SELECT id, state::text FROM turn_cursors WHERE conversation = :pk "
                    "ORDER BY id LIMIT 1"
                ),
                {"pk": pk},
            )
        ).one()
    return row.id, row.state


async def _by_delta_write(engine: AsyncEngine, pk: int) -> None:
    async with engine.begin() as conn:
        await write_delta(conn, pk, {f"{COMPONENT_ITEM_PREFIX}c9": {}})


async def _by_lineage_alone(engine: AsyncEngine, pk: int) -> None:
    """`change_canvas`'s lineage insert, with no delta write beside it."""
    row = {
        "component_id": "card_9",
        "spec_id": _V1,
        "content_version": "cv_9",
        "requested_spec_id": None,
        "requested_content_version": None,
        "members": "[]",
        "stat_var_count": None,
        "warnings": "[]",
    }
    async with engine.begin() as conn:
        await insert_card_lineage(conn, pk, row)


async def _by_plan_rewrite(engine: AsyncEngine, pk: int) -> None:
    cursor, state = await _first_cursor(engine, pk)
    found = plan_rewrite.Analysis(updates={("turn_cursors", (cursor,)): {"state": state}})
    async with engine.connect() as sa_conn:
        conn = (await sa_conn.get_raw_connection()).driver_connection
        assert conn is not None
        async with conn.transaction():
            await plan_rewrite._write(
                conn,
                pk=pk,
                lease_lapsed=False,
                rows=[],
                found=found,
                rewrite_id="plan-rewrite-run",
                targets="plan_rewrite_targets",
            )


async def _by_price_key_rewrite(engine: AsyncEngine, pk: int) -> None:
    """A later key move: a decision under an old key again, as a later release's key
    change leaves one, with the conversation's own write of it set aside, then the
    job."""
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "UPDATE conversations SET turn_state = jsonb_set(turn_state, "
                "'{turn_price_decisions}', CAST(:moved AS jsonb)) WHERE id = :pk"
            ),
            {"pk": pk, "moved": json.dumps({_OLD_V1: _DEFAULT})},
        )
    await _as_converted(engine, pk)
    status, _, lines = await _run(engine, RewriteMode.APPLY, new_key=_new)
    assert (status, [line["conversation"] for line in lines]) == (0, [pk])


async def _by_retire_legacy_plans(engine: AsyncEngine, pk: int) -> None:
    cursor, state = await _first_cursor(engine, pk)
    read = retire_legacy_plans._Read(
        row={"lease_segment_id": None},
        rows=[],
        selection=retire_legacy_plans.Selection(cursors={(cursor,): {"state": state}}),
    )
    # `_write` reads the pass's run id alone.
    shared: Any = Namespace(rewrite_id="retire-run")
    async with engine.connect() as sa_conn:
        conn = (await sa_conn.get_raw_connection()).driver_connection
        assert conn is not None
        async with conn.transaction():
            await retire_legacy_plans._write(conn, shared, pk, read)


async def _by_raw_sql(engine: AsyncEngine, pk: int) -> None:
    async with engine.begin() as conn:
        await conn.execute(
            text("UPDATE turn_cursors SET node = node WHERE conversation = :pk"), {"pk": pk}
        )


async def _xids(engine: AsyncEngine, pk: int) -> tuple[str | None, str]:
    """The conversation's `last_write_xid` and its conversion record's `written_xid`."""
    async with engine.connect() as conn:
        row = (
            await conn.execute(
                text(
                    "SELECT c.last_write_xid::text AS last, r.written_xid::text AS conversion "
                    f"FROM conversations c JOIN {plan_rewrite.CONVERSATIONS_TABLE} r "
                    "ON r.conversation = c.id AND r.targets = :conversion WHERE c.id = :pk"
                ),
                {"pk": pk, "conversion": CONVERSION_TARGETS},
            )
        ).one()
    return row.last, row.conversion


async def _as_converted(engine: AsyncEngine, pk: int) -> None:
    """Set `last_write_xid` back to the conversion's, as if nothing wrote since."""
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "UPDATE conversations c SET last_write_xid = r.written_xid "
                f"FROM {plan_rewrite.CONVERSATIONS_TABLE} r "
                "WHERE r.conversation = c.id AND r.targets = :conversion AND c.id = :pk"
            ),
            {"pk": pk, "conversion": CONVERSION_TARGETS},
        )


@pytest.mark.parametrize(
    "write",
    [
        _by_delta_write,
        _by_lineage_alone,
        _by_plan_rewrite,
        _by_price_key_rewrite,
        _by_retire_legacy_plans,
        _by_raw_sql,
    ],
    ids=["delta", "lineage_alone", "plan_rewrite", "price_key_rewrite", "retire", "raw_sql"],
)
async def test_a_write_by_any_path_after_the_conversion_is_written_since(
    pg_engine: AsyncEngine, clock: StoreClock, write: _Write
) -> None:
    """Whatever writes a row the restore puts back sets `last_write_xid` past the
    conversion's transaction, a writer that bumps no version included, and the
    restore leaves the conversation."""
    pk = await _seed(pg_engine, "conv-written-by")
    status, _, _ = await _run(
        pg_engine, RewriteMode.APPLY, new_key=_new, convert=_adds_a_turn_and_drops_the_lineage
    )
    assert status == 0
    last, conversion = await _xids(pg_engine, pk)
    assert last == conversion is not None

    await write(pg_engine, pk)

    last, conversion = await _xids(pg_engine, pk)
    assert last != conversion
    held = await _rows(pg_engine)
    status, (line,) = await _restore(pg_engine)
    assert (status, line["outcome"]) == (0, "written_since")
    assert await _rows(pg_engine) == held


@pytest.mark.parametrize(
    "assignment",
    [
        "lease_segment_id = 'seg_2', lease_owner = 'instance-2', lease_expires_at = 0",
        "lease_expires_at = 1",
        "stop_id = 'stop_1', stop_turn = 1, lease_cancel = true",
        "composition = CAST('{}' AS jsonb)",
        "canvas_writes = CAST('[\"w1\"]' AS jsonb)",
        "seq_reserved = 9",
        "version = version + 1, turn_state = turn_state",
    ],
    ids=["claim", "renew", "stop", "composition", "canvas_writes", "seq_reserved", "version"],
)
async def test_an_update_of_columns_a_restore_leaves_is_no_write_since(
    pg_engine: AsyncEngine, clock: StoreClock, assignment: str
) -> None:
    """A lease, Stop, renewal, composition or version update writes no row the
    restore puts back: `last_write_xid` stays the conversion's, and the restore runs."""
    pk = await _seed(pg_engine, "conv-leased")
    status, _, _ = await _run(
        pg_engine, RewriteMode.APPLY, new_key=_new, convert=_adds_a_turn_and_drops_the_lineage
    )
    assert status == 0
    async with pg_engine.begin() as conn:
        # A lease lapsed on the store's clock, so the restore does not find the
        # conversation busy.
        await conn.execute(
            text(
                "UPDATE conversations SET lease_segment_id = 'seg_1', "
                "lease_owner = 'instance-1', lease_expires_at = 0 WHERE id = :pk"
            ),
            {"pk": pk},
        )
    async with pg_engine.begin() as conn:
        await conn.execute(
            text(f"UPDATE conversations SET {assignment} WHERE id = :pk"), {"pk": pk}
        )

    last, conversion = await _xids(pg_engine, pk)
    assert last == conversion is not None
    status, (line,) = await _restore(pg_engine)
    assert (status, line["outcome"]) == (0, "restored")


async def _change_triggers(
    engine: AsyncEngine, verb: TriggerVerb, mode: Mode = Mode.APPLY
) -> tuple[int, _Json]:
    """The verb's status and its one line."""
    flags = ["--drop-triggers" if verb is TriggerVerb.DROP else "--create-triggers"]
    if mode is Mode.APPLY:
        flags.append("--apply")
    status, (line,) = await _by_main(engine, conversion_restore, *flags)
    assert (line["event"], line["verb"], line["mode"]) == (
        "conversion_restore_triggers",
        verb.value,
        mode.value,
    )
    return status, line


async def _until_a_verb_waits_for(conn: AsyncConnection, table: str) -> None:
    waiting = text(
        "SELECT count(*) FROM pg_locks WHERE NOT granted "
        "AND relation = to_regclass(:table) AND mode = 'AccessExclusiveLock'"
    )
    async with asyncio.timeout(10):
        while not await conn.scalar(waiting, {"table": table}):
            await asyncio.sleep(0.005)


async def _triggers(engine: AsyncEngine) -> dict[str, str]:
    """The definition of every trigger and trigger function in the test's schema."""
    async with engine.connect() as conn:
        rows = await conn.execute(
            text(
                "SELECT t.tgname, pg_get_triggerdef(t.oid) FROM pg_trigger t "
                "JOIN pg_class c ON c.oid = t.tgrelid "
                "WHERE NOT t.tgisinternal AND c.relnamespace = current_schema()::regnamespace "
                "UNION ALL SELECT proname, pg_get_functiondef(oid) FROM pg_proc "
                "WHERE pronamespace = current_schema()::regnamespace "
                "AND prorettype = 'trigger'::regtype"
            )
        )
        return dict(rows.tuples().all())


async def test_the_triggers_are_dropped_once_nothing_can_be_restored_and_put_back(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    """`--drop-triggers` refuses while a converted conversation could be restored, one
    written since its conversion aside. After the restore it drops every trigger and
    function the migration made, and the restore refuses. `--create-triggers` puts the
    same ones back, twice alike, and a write after a later conversion is seen again.
    Every dry run and refusal changes nothing."""
    pk = await _seed(pg_engine, "conv-triggers")
    written = await _seed(pg_engine, "conv-triggers-written")
    status, _, _ = await _run(
        pg_engine, RewriteMode.APPLY, new_key=_new, convert=_adds_a_turn_and_drops_the_lineage
    )
    assert status == 0
    await _by_raw_sql(pg_engine, written)
    made = await _triggers(pg_engine)
    assert len(made) == 15
    converted = await _rows(pg_engine)

    for mode in (Mode.DRY_RUN, Mode.APPLY):
        status, line = await _change_triggers(pg_engine, TriggerVerb.DROP, mode)
        assert (status, line["outcome"], line["restorable"]) == (1, "refused", [pk])
        assert not line["committed"]
        assert (await _triggers(pg_engine), await _rows(pg_engine)) == (made, converted)

    assert (await _restore(pg_engine))[0] == 0
    restored = await _rows(pg_engine)
    status, line = await _change_triggers(pg_engine, TriggerVerb.DROP, Mode.DRY_RUN)
    assert (status, line["outcome"], line["committed"]) == (0, "dropped", False)
    assert await _triggers(pg_engine) == made
    status, line = await _change_triggers(pg_engine, TriggerVerb.DROP)
    assert (status, line["outcome"], line["committed"]) == (0, "dropped", True)
    assert await _triggers(pg_engine) == {}
    assert (await _change_triggers(pg_engine, TriggerVerb.DROP))[1]["outcome"] == "nothing_to_do"

    for mode in (Mode.DRY_RUN, Mode.APPLY):
        assert await _restore(pg_engine, mode) == (1, [])
    assert await _rows(pg_engine) == restored

    status, line = await _change_triggers(pg_engine, TriggerVerb.CREATE, Mode.DRY_RUN)
    assert (status, line["outcome"], line["committed"]) == (0, "created", False)
    assert await _triggers(pg_engine) == {}
    for outcome in ("created", "nothing_to_do"):
        status, line = await _change_triggers(pg_engine, TriggerVerb.CREATE)
        assert (status, line["outcome"]) == (0, outcome)
        assert await _triggers(pg_engine) == made

    status, _, _ = await _run(
        pg_engine,
        RewriteMode.APPLY,
        new_key=_new,
        convert=_adds_a_turn_and_drops_the_lineage,
        conversations=[pk],
    )
    assert status == 0
    assert (await _change_triggers(pg_engine, TriggerVerb.DROP))[1]["restorable"] == [pk]
    await _by_raw_sql(pg_engine, pk)
    _, lines = await _restore(pg_engine)
    assert {line["conversation"]: line["outcome"] for line in lines} == {
        pk: "written_since",
        written: "written_since",
    }


@pytest.mark.parametrize(
    "change", ["DROP TRIGGER {0} ON {1}", "ALTER TABLE {1} DISABLE TRIGGER {0}"]
)
async def test_a_write_one_missing_trigger_let_by_is_not_restored_over(
    pg_engine: AsyncEngine, clock: StoreClock, change: str
) -> None:
    """With one trigger missing or disabled, a write leaves `last_write_xid` at the
    conversion's and the restore refuses. Putting the triggers back marks the
    conversation written, so the restore still leaves the write alone."""
    pk = await _seed(pg_engine, "conv-one-missing")
    status, _, _ = await _run(
        pg_engine, RewriteMode.APPLY, new_key=_new, convert=_adds_a_turn_and_drops_the_lineage
    )
    assert status == 0
    async with pg_engine.begin() as conn:
        await conn.execute(text(change.format("turn_cursors_updated", "turn_cursors")))
    await _by_raw_sql(pg_engine, pk)
    last, conversion = await _xids(pg_engine, pk)
    assert last == conversion is not None
    held = await _rows(pg_engine)

    for mode in (Mode.DRY_RUN, Mode.APPLY):
        assert await _restore(pg_engine, mode) == (1, [])

    status, line = await _change_triggers(pg_engine, TriggerVerb.CREATE)
    assert (status, line["triggers"], line["marked_written"]) == (0, ["turn_cursors_updated"], [pk])
    status, (line,) = await _restore(pg_engine)
    assert (status, line["outcome"]) == (0, "written_since")
    assert await _rows(pg_engine) == held


async def test_create_triggers_refuses_where_the_migration_is_not_recorded(
    pg_engine: AsyncEngine,
) -> None:
    """A start of this image applies an unrecorded migration, whose `CREATE TRIGGER`
    would fail on triggers made before it."""
    assert (await _change_triggers(pg_engine, TriggerVerb.DROP))[0] == 0
    async with pg_engine.begin() as conn:
        await conn.execute(text("DELETE FROM harness_schema_migrations WHERE version LIKE '0008%'"))

    status, line = await _change_triggers(pg_engine, TriggerVerb.CREATE)

    assert (status, line["outcome"]) == (1, "refused")
    assert await _triggers(pg_engine) == {}
    assert len(await apply_pending(pg_engine)) == 1


@pytest.mark.parametrize("commits", [True, False], ids=["waits", "times-out"])
async def test_drop_triggers_counts_a_conversion_that_commits_while_it_waits(
    pg_engine: AsyncEngine, clock: StoreClock, monkeypatch: pytest.MonkeyPatch, commits: bool
) -> None:
    """The drop locks the tables before it counts, so a transaction that makes a
    conversation restorable commits first and is counted. One that stays open past the
    last attempt is exit 3. Neither drops a trigger."""
    pk = await _seed(pg_engine, "conv-drop-racing")
    status, _, _ = await _run(
        pg_engine, RewriteMode.APPLY, new_key=_new, convert=_adds_a_turn_and_drops_the_lineage
    )
    assert status == 0
    await _by_raw_sql(pg_engine, pk)
    made = await _triggers(pg_engine)
    if not commits:
        monkeypatch.setattr(conversion_restore, "_VERB_ATTEMPTS", 2)

    async with pg_engine.connect() as writer:
        await writer.execute(
            text(
                "UPDATE conversations c SET last_write_xid = r.written_xid "
                f"FROM {plan_rewrite.CONVERSATIONS_TABLE} r WHERE r.conversation = c.id"
            )
        )
        drop = asyncio.create_task(_change_triggers(pg_engine, TriggerVerb.DROP))
        if commits:
            # Commits inside the verb's wait, not between two attempts.
            await _until_a_verb_waits_for(writer, "conversations")
            await writer.commit()
        status, line = await asyncio.wait_for(drop, timeout=15)

    assert (status, line["outcome"]) == ((1, "refused") if commits else (3, "busy"))
    assert await _triggers(pg_engine) == made


@pytest.mark.parametrize("mode", list(Mode))
async def test_a_live_transaction_in_the_other_lock_order_wins_over_a_verb(
    pg_engine: AsyncEngine, clock: StoreClock, mode: Mode
) -> None:
    """A turn's read takes `turn_cursors` and then `conversations`, which the verb takes
    the other way round. The verb lets go before the live side's deadlock check, set
    here below the verb's own, and finishes once the live transaction has ended. Its
    waits for all its tables together stay under PostgreSQL's default check, 1 s."""
    assert len(_TRIGGER_TABLES) * conversion_restore._VERB_LOCK_TIMEOUT_S < 0.8
    await _seed(pg_engine, "conv-live-order")
    async with pg_engine.connect() as live:
        await live.execute(text("SET deadlock_timeout = '800ms'"))
        await live.execute(text("SELECT id FROM turn_cursors"))
        verb = asyncio.create_task(_change_triggers(pg_engine, TriggerVerb.DROP, mode))
        await _until_a_verb_waits_for(live, "turn_cursors")
        await live.execute(text("SELECT id FROM conversations"))
        assert not verb.done()
        await live.commit()
        status, line = await asyncio.wait_for(verb, timeout=15)

    assert (status, line["outcome"], line["committed"]) == (0, "dropped", mode is Mode.APPLY)


@pytest.mark.parametrize("column", [True, False], ids=["column", "default"])
async def test_create_triggers_sets_written_xid_with_the_triggers_in_place(
    pg_engine: AsyncEngine, clock: StoreClock, column: bool
) -> None:
    """`--drop-triggers` refuses while before-images are held and `written_xid` is
    missing. `--create-triggers` puts the column and its default back though every
    trigger is in place, and marks no conversation, since every write was recorded."""
    await _seed(pg_engine, "conv-no-column")
    status, _, _ = await _run(
        pg_engine, RewriteMode.APPLY, new_key=_new, convert=_adds_a_turn_and_drops_the_lineage
    )
    assert status == 0
    made = await _triggers(pg_engine)
    async with pg_engine.begin() as conn:
        await conn.execute(
            text(
                f"ALTER TABLE {plan_rewrite.CONVERSATIONS_TABLE} "
                + ("DROP COLUMN written_xid" if column else "ALTER COLUMN written_xid DROP DEFAULT")
            )
        )
    if column:
        status, line = await _change_triggers(pg_engine, TriggerVerb.DROP)
        assert (status, line["missing_records"]) == (1, ["written_xid"])

    status, line = await _change_triggers(pg_engine, TriggerVerb.CREATE)

    assert (status, line["outcome"], line["written_xid_set"]) == (0, "created", True)
    assert (line["triggers"], line["marked_written"]) == ([], [])
    assert await _triggers(pg_engine) == made
    async with pg_engine.begin() as conn:
        assert await conn.scalar(
            text(_LATE_RECORD + " RETURNING written_xid = pg_current_xact_id()"), {"pk": 1}
        )
    assert (await _change_triggers(pg_engine, TriggerVerb.CREATE))[1]["outcome"] == "nothing_to_do"


async def test_a_verb_prints_its_line_when_the_run_or_the_database_refuses(
    pg_engine: AsyncEngine,
) -> None:
    async with pg_engine.connect() as other:
        await other.execute(
            text("SELECT pg_advisory_lock(:key)"), {"key": plan_rewrite.RUN_LOCK_KEY}
        )
        for verb in TriggerVerb:
            status, line = await _change_triggers(pg_engine, verb)
            assert (status, line["outcome"]) == (1, "run_locked")
        await other.execute(
            text("SELECT pg_advisory_unlock(:key)"), {"key": plan_rewrite.RUN_LOCK_KEY}
        )
    async with pg_engine.begin() as conn:
        await conn.execute(text("DROP TABLE conversation_card_lineage"))
    status, line = await _change_triggers(pg_engine, TriggerVerb.DROP)
    assert (status, line["outcome"], line["error"]) == (1, "error", "UndefinedTableError")


async def test_drop_triggers_runs_where_0008_was_never_applied(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    """With neither column of 0008, held before-images refuse the drop, and none leave
    it nothing to do. Either prints its line."""
    await _seed(pg_engine, "conv-before-0008")
    status, _, _ = await _run(
        pg_engine, RewriteMode.APPLY, new_key=_new, convert=_adds_a_turn_and_drops_the_lineage
    )
    assert status == 0
    async with pg_engine.begin() as conn:
        for name, table in conversion_restore._TRIGGERS:
            await conn.execute(text(f"DROP TRIGGER {name} ON {table}"))
        await conn.execute(text("ALTER TABLE conversations DROP COLUMN last_write_xid"))
        await conn.execute(
            text(f"ALTER TABLE {plan_rewrite.CONVERSATIONS_TABLE} DROP COLUMN written_xid")
        )
    status, line = await _change_triggers(pg_engine, TriggerVerb.DROP)
    assert (status, line["outcome"]) == (1, "refused")
    async with pg_engine.begin() as conn:
        await conn.execute(text(f"DROP TABLE {plan_rewrite.BACKUP_TABLE}"))
    status, line = await _change_triggers(pg_engine, TriggerVerb.DROP)
    assert (status, line["outcome"]) == (0, "nothing_to_do")


@pytest.mark.parametrize("table", [plan_rewrite.MAP_TABLE, plan_rewrite.CONVERSATIONS_TABLE])
async def test_a_restore_leaves_a_held_before_image_safe_from_the_backup_drop(
    pg_engine: AsyncEngine, clock: StoreClock, table: str
) -> None:
    """A restore with a record table missing never lets `--drop-backup` delete a
    refusal's before-image: it commits no empty `plan_rewrite_conversations`, the one
    table the holds are read from."""
    pk = await _seed(pg_engine, "conv-restore-missing-table")
    status, _, _ = await _run(
        pg_engine, RewriteMode.APPLY, new_key=_new, convert=_refuses_a_dataset
    )
    assert status == 0
    await _converted_days_ago(pg_engine, pk, 30)
    async with pg_engine.begin() as conn:
        await conn.execute(text(f"DROP TABLE {table}"))

    assert (await _restore(pg_engine))[0] == 0
    await _stamp(pg_engine, pk)

    assert (await _drop_backup(pg_engine))[0] == 1
    assert await _imaged(pg_engine) == {pk}


@pytest.mark.parametrize(
    ("job", "arguments"),
    [
        (conversion_restore, ["--drop-triggers", "--create-triggers"]),
        (conversion_restore, ["--drop-triggers", "--conversation", "1"]),
        (plan_rewrite, ["--release-backup", "1", "--count"]),
        (plan_rewrite, ["--release-backup", "1", "--drop-backup"]),
        (plan_rewrite, ["--release-backup", "1", "--conversation", "1"]),
    ],
)
def test_a_verb_beside_a_flag_it_does_not_take_is_a_usage_error(
    job: ModuleType, arguments: list[str]
) -> None:
    with pytest.raises(SystemExit) as refused:
        job.main(arguments)
    assert refused.value.code == 2


async def test_a_save_after_a_save_passes_the_version_check(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    """The triggers leave `version`, so the version a delta write returns is the one
    the next save compares, and two saves in a row both commit. A stale version
    would raise `ConversationStale`."""
    store = StudioStore(pg_engine, **clock.store_kwargs)
    state = await store.create("user-1", "conv-saves")
    store.claim_segment("user-1", "conv-saves")
    state.begin_turn()
    await store.save("user-1", "conv-saves")
    state.turn.final_text = "first"
    await store.save("user-1", "conv-saves")
    state.turn.final_text = "second"
    await store.save("user-1", "conv-saves")

    reloaded = await StudioStore(pg_engine, **clock.store_kwargs).load("user-1", "conv-saves")
    assert reloaded is not None
    assert reloaded.turn.final_text == "second"


async def test_a_conversation_whose_restore_raises_is_reported_and_the_run_goes_on(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    """A before-image whose key its column refuses raises `asyncpg.DataError` after
    the conversation's own row was put back. The conversation's rows stay as they
    were, it is reported `error`, and the next conversation is restored."""
    bad = await _seed(pg_engine, "conv-bad")
    good = await _seed(pg_engine, "conv-good")
    status, _, _ = await _run(
        pg_engine, RewriteMode.APPLY, new_key=_new, convert=_adds_a_turn_and_drops_the_lineage
    )
    assert status == 0
    async with pg_engine.begin() as conn:
        # Taken after the conversion's images, so it is put back last.
        await conn.execute(
            text(
                f"INSERT INTO {plan_rewrite.BACKUP_TABLE} (rewrite_id, conversation, table_name, "
                "row, taken_at) SELECT rewrite_id, conversation, 'conversation_turns', "
                "json_build_object('conversation', conversation, 'position', 'first'), "
                "taken_at + interval '1 second' "
                f"FROM {plan_rewrite.BACKUP_TABLE} "
                "WHERE conversation = :pk AND table_name = 'conversations'"
            ),
            {"pk": bad},
        )
    held = await _rows(pg_engine, bad)

    status, lines = await _restore(pg_engine)

    assert status == 1
    outcomes = {line["conversation"]: line for line in lines}
    assert outcomes[good]["outcome"] == "restored"
    assert outcomes[bad]["outcome"] == "error"
    assert outcomes[bad]["error"] == "DataError"
    assert "'first'" not in json.dumps(outcomes[bad])
    assert await _rows(pg_engine, bad) == held


# A statement writing a table a restore puts back rows of, and an assignment of
# `turn_state`.
_WRITE: Final = re.compile(
    r"\b(?:INSERT INTO|UPDATE|DELETE FROM)\s+(conversation_turns|conversation_components"
    r"|conversation_card_lineage|turn_cursors)\b|\bturn_state\s*=",
    re.IGNORECASE,
)
_BUMP: Final = re.compile(r"\bversion\s*=\s*version\s*\+\s*1\b")
# The writes that bump no version of their own, each with what bumps beside it.
_BUMPED_BESIDE: Final = {
    # The lineage of the card a canvas write lands, beside the card's delta write.
    ("turn/conversation/store/writes.py", "_INSERT_CARD_LINEAGE", "conversation_card_lineage"),
    # The delta write's `turn_state` assignment, set beside its version bump.
    ("turn/conversation/store/writes.py", "_delta_write", "turn_state"),
    # A new turn's cursor, opened in the claim's save beside the delta write of its turn.
    ("turn/store.py", "open_turn_on", "turn_cursors"),
}


def _strings_and_calls(path: Path) -> Iterator[tuple[str, str, str]]:
    """Each string in `path`, an f-string's fields as `{}`, and the attribute name of
    each method call, as `("string", owner, text)` and `("call", owner, name)`, with
    the function, method or module constant each belongs to."""

    def walk(node: ast.AST, owner: str) -> Iterator[tuple[str, str, str]]:
        for child in ast.iter_child_nodes(node):
            named = owner
            if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                named = f"{owner}.{child.name}" if owner else child.name
            elif isinstance(child, ast.Assign) and not owner:
                (target, *_) = child.targets
                named = target.id if isinstance(target, ast.Name) else owner
            if isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute):
                yield "call", named, child.func.attr
            if isinstance(child, ast.Constant) and isinstance(child.value, str):
                yield "string", named, child.value
            elif isinstance(child, ast.JoinedStr):
                yield (
                    "string",
                    named,
                    "".join(
                        str(part.value) if isinstance(part, ast.Constant) else "{}"
                        for part in child.values
                    ),
                )
                continue
            yield from walk(child, named)

    yield from walk(ast.parse(path.read_text()), "")


def test_every_write_a_restore_puts_back_bumps_a_version() -> None:
    """`written_since` holds only while each write of a row a restore puts back bumps
    `conversations.version` or the cursor's `version`
    (`harness.turn.conversation.store.writes.write_delta`). Each such statement in the
    harness bumps one, or is one of `_BUMPED_BESIDE`, and the turn records and
    component entries are upserted only by the delta write, which always bumps."""
    root = Path(harness.__file__).parent
    unbumped: set[tuple[str, str, str]] = set()
    upserts: set[tuple[str, str]] = set()
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root).as_posix()
        for kind, owner, value in _strings_and_calls(path):
            if kind == "call":
                if value == "upsert":
                    upserts.add((relative, owner))
                continue
            for match in _WRITE.finditer(value):
                if not _BUMP.search(value):
                    unbumped.add((relative, owner, match.group(1) or "turn_state"))

    assert unbumped == _BUMPED_BESIDE
    assert upserts == {("turn/conversation/store/writes.py", "_run_delta_write")}
    for delta in (
        {f"{TURN_ITEM_PREFIX}0": {}},
        {f"{COMPONENT_ITEM_PREFIX}c1": {}},
        {"turn_index": 1},
    ):
        assert "version = version + 1" in _delta_write(delta).sets
