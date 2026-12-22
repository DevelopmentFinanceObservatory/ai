"""No one-off job of the harness prints a stored value when it fails."""

from __future__ import annotations

import ast
import importlib
import re
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any

import asyncpg
import harness
import pytest
from common.service.job import JOB_NAME, job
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
