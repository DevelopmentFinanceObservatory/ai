"""No one-off job of the harness prints a stored value when it fails, nor, however it ends,
a conversation's public id, which opens a guest's conversation."""

from __future__ import annotations

import ast
import importlib
import io
import re
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO

import asyncpg
import harness
import httpx2
import pytest
from common.service.job import JOB_NAME, job
from harness import cited_frames_export, identity_references_export, langfuse_export
from harness.db import (
    adk_archive,
    conversion_restore,
    plan_rewrite,
    price_key_rewrite,
    retire_legacy_plans,
)
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncEngine

from .test_langfuse_export import TABLE_ID, FakeBigQuery, reader_for, recorded_langfuse

MARKER = "why_did_alices_clinic_close"
SOURCE = Path(harness.__file__).parent
README = Path(__file__).parents[3] / "deploy" / "README.md"
# The web service, which is no job.
SERVICE = {"harness.server"}
# Jobs the notes run from an earlier release's image, which this one does not hold.
RETIRED = {"harness.adk_import", "harness.recipe_backfill"}


def _runs_as_a_program(path: Path) -> bool:
    return any(
        isinstance(node, ast.If) and ast.unparse(node.test) == "__name__ == '__main__'"
        for node in ast.parse(path.read_text()).body
    )


PROGRAMS = {
    ".".join(("harness", *path.relative_to(SOURCE).with_suffix("").parts))
    for path in SOURCE.rglob("*.py")
    if _runs_as_a_program(path)
}
JOBS = sorted(PROGRAMS - SERVICE)


def test_every_job_the_deploy_notes_run_is_listed() -> None:
    named = set(re.findall(r"-m[ ,](harness(?:\.\w+)+)", README.read_text()))

    assert named - RETIRED == set(JOBS)


@pytest.mark.parametrize("name", JOBS)
def test_a_job_that_fails_prints_no_message(
    name: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    module: Any = importlib.import_module(name)

    def fails(argv: Sequence[str] | None) -> None:
        raise ValueError(MARKER)

    monkeypatch.setattr(module, "_arguments", fails)

    assert getattr(module.main, JOB_NAME, None), f"{name}.main does not run under `job`"
    assert module.main([]) == 1
    printed = "".join(capsys.readouterr())
    assert "failed: ValueError" in printed
    assert MARKER not in printed


_TABLE = (
    "CREATE TABLE kept (id int PRIMARY KEY, email text CONSTRAINT kept_email UNIQUE, "
    "note text NOT NULL CONSTRAINT kept_note CHECK (length(note) < 99), "
    "parent int CONSTRAINT kept_parent REFERENCES kept)"
)


@pytest.mark.parametrize("through", ["asyncpg", "sqlalchemy"])
@pytest.mark.parametrize(
    ("statement", "named"),
    [
        pytest.param(
            f"INSERT INTO kept VALUES (2, 'b', repeat('{MARKER}', 9))",
            ("SQLSTATE 23514", "table kept", "constraint kept_note"),
            id="check",
        ),
        pytest.param(
            f"INSERT INTO kept VALUES (2, '{MARKER}', 'n')",
            ("SQLSTATE 23505", "table kept", "constraint kept_email"),
            id="unique",
        ),
        pytest.param(
            f"INSERT INTO kept VALUES (2, '{MARKER}x', NULL)",
            ("SQLSTATE 23502", "table kept", "column note"),
            id="not null",
        ),
        pytest.param(f"SELECT '{MARKER}'::json", ("SQLSTATE 22P02",), id="json"),
        pytest.param(
            f"DO $$ BEGIN RAISE EXCEPTION 'held' USING DETAIL = '{MARKER}', HINT = '{MARKER}'; "
            "END $$",
            ("SQLSTATE P0001",),
            id="raised detail",
        ),
    ],
)
async def test_a_database_error_prints_its_names_and_no_row(
    pg_empty_engine: AsyncEngine,
    capsys: pytest.CaptureFixture[str],
    through: str,
    statement: str,
    named: tuple[str, ...],
) -> None:
    async with pg_empty_engine.begin() as conn:
        await conn.execute(text(_TABLE))
        await conn.execute(text(f"INSERT INTO kept VALUES (1, '{MARKER}', 'n')"))
    async with pg_empty_engine.connect() as conn:
        with pytest.raises((asyncpg.PostgresError, DBAPIError)) as raised:
            if through == "asyncpg":
                driver: Any = (await conn.get_raw_connection()).driver_connection
                await driver.execute(statement)
            else:
                await conn.exec_driver_sql(statement)
    assert MARKER in str(raised.value)

    @job("some_job")
    def main(argv: Sequence[str] | None = None) -> int:
        raise raised.value

    assert main(None) == 1
    printed = "".join(capsys.readouterr())
    assert all(name in printed for name in named), printed
    assert MARKER not in printed


async def _unused(*args: object, **kwargs: object) -> Any:
    raise AssertionError("no conversation is read")


@pytest.mark.parametrize(
    "run",
    [
        pytest.param(
            lambda engine: plan_rewrite.run(engine, mode=plan_rewrite.Mode.DRY_RUN),
            id="plan_rewrite",
        ),
        pytest.param(
            lambda engine: price_key_rewrite.run(
                engine,
                mode=price_key_rewrite.Mode.DRY_RUN,
                new_key=lambda *_: None,
                convert=_unused,
            ),
            id="price_key_rewrite",
        ),
        pytest.param(
            lambda engine: retire_legacy_plans.run(engine, mode=retire_legacy_plans.Mode.COUNT),
            id="retire_legacy_plans",
        ),
        pytest.param(
            lambda engine: conversion_restore.run(engine, mode=conversion_restore.Mode.DRY_RUN),
            id="conversion_restore",
        ),
        pytest.param(
            lambda engine: adk_archive.run(engine, verb="drop-adk", apply=False),
            id="adk_archive",
        ),
    ],
)
async def test_a_job_the_database_refuses_prints_the_sqlstate_and_no_row(
    pg_empty_engine: AsyncEngine,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    run: Callable[[AsyncEngine], Awaitable[int]],
) -> None:
    """Each job reports a database error itself, before `job` sees it."""

    async def none_missing(conn: object) -> list[str]:
        return []

    monkeypatch.setattr(conversion_restore, "missing_triggers", none_missing)
    async with pg_empty_engine.begin() as conn:
        await conn.execute(text("CREATE TABLE stored (value text)"))
        await conn.execute(text(f"INSERT INTO stored VALUES ('{MARKER}')"))
        await conn.execute(
            text(
                "CREATE VIEW conversations AS "
                "SELECT value::bigint AS id, value AS conversation_id FROM stored"
            )
        )
        await conn.execute(
            text(
                "CREATE VIEW sessions AS SELECT value::bigint::text AS app_name, 'u' AS user_id, "
                "'i' AS id, 's' AS state, now() AS create_time, now() AS update_time FROM stored"
            )
        )

    assert await run(pg_empty_engine) == 1

    printed = "".join(capsys.readouterr())
    assert "refused" in printed
    assert "SQLSTATE 22P02" in printed
    assert MARKER not in printed


# A public id as the website makes one.
PUBLIC_ID = "3b0e5c1e-7d52-4b60-9f6b-6a1f0c9d2e47"
_NOW = datetime(2026, 10, 21, 12, 0, tzinfo=UTC)


async def _stamped(*args: object, **kwargs: object) -> Any:
    raise AssertionError("a busy conversation is not converted")


async def _archive(engine: AsyncEngine, tmp_path: Path, out: TextIO) -> object:
    """Refuses with DFA07, over a turn left open on ADK."""
    async with engine.begin() as conn:
        for table in (
            "CREATE TABLE sessions (app_name text, user_id text, id text, state jsonb, "
            "create_time timestamp, update_time timestamp)",
            f"INSERT INTO sessions VALUES ('dfo_analyst_graph', 'p', '{PUBLIC_ID}#t1', '{{}}', "
            "now(), now())",
        ):
            await conn.exec_driver_sql(table)
    return await adk_archive.run(engine, verb="archive", apply=False)


async def _export_langfuse(engine: AsyncEngine, tmp_path: Path, out: TextIO) -> object:
    """Loads observations whose session is the conversation."""
    recorded = recorded_langfuse([])

    def handle(request: httpx2.Request) -> httpx2.Response:
        answer = recorded.handle_request(request).json()
        for observation in answer["data"]:
            observation["sessionId"] = PUBLIC_ID
        return httpx2.Response(200, json=answer)

    bq: Any = FakeBigQuery(latest=_NOW.date())
    outcomes = langfuse_export.run_export(
        reader=reader_for(httpx2.MockTransport(handle)),
        bq=bq,
        table_id=TABLE_ID,
        today=_NOW.date(),
    )
    assert PUBLIC_ID in str(bq.loads)
    return outcomes


async def _export_references(engine: AsyncEngine, tmp_path: Path, out: TextIO) -> object:
    return await identity_references_export.run(
        engine, release="release", out=str(tmp_path / "part"), stdout=out, stderr=out
    )


# The jobs' default streams are the ones `sys` held at import, which `capsys` does not see.
# Each job run over a database holding a conversation, and whether it prints a line about it.
_RUNS: dict[str, tuple[Callable[[AsyncEngine, Path, TextIO], Awaitable[object]], bool]] = {
    "harness.db.plan_rewrite": (
        lambda engine, _, out: plan_rewrite.run(engine, mode=plan_rewrite.Mode.DRY_RUN, out=out),
        True,
    ),
    "harness.db.retire_legacy_plans": (
        lambda engine, _, out: retire_legacy_plans.run(
            engine, mode=retire_legacy_plans.Mode.DRY_RUN, out=out
        ),
        True,
    ),
    "harness.db.price_key_rewrite": (
        lambda engine, _, out: price_key_rewrite.run(
            engine,
            mode=price_key_rewrite.Mode.DRY_RUN,
            new_key=lambda *_: None,
            convert=_stamped,
            out=out,
        ),
        True,
    ),
    "harness.db.conversion_restore": (
        lambda engine, _, out: conversion_restore.run(
            engine, mode=conversion_restore.Mode.DRY_RUN, out=out
        ),
        True,
    ),
    "harness.db.adk_archive": (_archive, False),
    "harness.cited_frames_export": (
        lambda engine, _, out: cited_frames_export.run(
            engine, bucket=_NoBucket(), now=_NOW, out=out, err=out
        ),
        True,
    ),
    "harness.identity_references_export": (_export_references, False),
    "harness.langfuse_export": (_export_langfuse, False),
}


class _NoBucket:
    name = "bucket"

    def blob(self, name: str) -> Any:
        raise AssertionError("a refused export writes nothing")


@pytest.mark.parametrize("name", JOBS)
async def test_no_job_prints_a_public_id(
    name: str,
    pg_engine: AsyncEngine,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The conversation is busy, holds an open turn, and has a card lineage that does not
    decode, so each job that names conversations names it."""
    run, names_it = _RUNS[name]
    async with pg_engine.begin() as conn:
        pk = (
            await conn.execute(
                text(
                    "INSERT INTO conversations (principal, conversation_id, turn_state, "
                    "lease_segment_id, lease_owner, lease_expires_at) VALUES ('p', :id, "
                    "CAST(:state AS jsonb), 'segment', 'owner', 1e12) RETURNING id"
                ),
                {"id": PUBLIC_ID, "state": '{"turn_index": 1}'},
            )
        ).scalar_one()
        await conn.execute(
            text(
                "INSERT INTO conversation_card_lineage (conversation, component_id, members, "
                "created_at) VALUES (:pk, 'card', '\"none\"', now())"
            ),
            {"pk": pk},
        )

    out = io.StringIO()
    await run(pg_engine, tmp_path, out)

    printed = out.getvalue() + "".join(capsys.readouterr()) + caplog.text
    assert printed
    assert not names_it or re.search(rf"conversation\W+{pk}\b", printed), printed
    assert PUBLIC_ID not in printed
