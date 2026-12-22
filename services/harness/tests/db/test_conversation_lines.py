"""`harness.db.conversation_lines`: where `--count` and `--ids-to` put a conversation's line."""

from __future__ import annotations

import io
import stat
from pathlib import Path
from types import ModuleType
from typing import Any, TextIO

import asyncpg
import pytest
from harness.db import conversation_lines, plan_rewrite, retire_legacy_plans
from harness.db.conversation_lines import with_ids
from harness.db.plan_rewrite import Mode
from sqlalchemy.ext.asyncio import AsyncEngine

from ..support.db.plan_rewrite import seed
from ..support.studio.store_clock import StoreClock

_JOBS = pytest.mark.parametrize("job", [plan_rewrite, retire_legacy_plans])


async def _found(ids: TextIO | None) -> int:
    assert ids is not None
    ids.write("line\n")
    return 3


async def test_ids_go_to_a_new_file_only_its_owner_reads(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "ids"
    assert await with_ids("job", str(path), _found) == 3
    assert path.read_text() == "line\n"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert capsys.readouterr().out == ""
    assert await with_ids("job", str(tmp_path / "missing" / "ids"), _found) == 1


async def test_ids_leave_no_part_of_a_file_that_could_not_be_written(tmp_path: Path) -> None:
    async def unwritable(ids: TextIO | None) -> int:
        assert ids is not None
        ids.write("p/c1 \ud800\n")  # No encoding holds a lone surrogate.
        return 0

    path = tmp_path / "ids"
    assert await with_ids("job", str(path), unwritable) == 1
    assert not path.exists()


@pytest.mark.parametrize("ids_to", ["/dev/stdout", "/dev/stderr", "gs://bucket", "gs:///name"])
async def test_ids_to_refuses_a_stream_and_no_object_before_the_run(ids_to: str) -> None:
    async def never(ids: TextIO | None) -> int:
        raise AssertionError("the job ran")

    assert await with_ids("job", ids_to, never) == 2


async def test_ids_go_to_an_object_that_must_be_new(monkeypatch: pytest.MonkeyPatch) -> None:
    stored: list[tuple[str, str, str, int]] = []

    class Client:
        def bucket(self, name: str) -> Client:
            self.of = name
            return self

        def blob(self, name: str) -> Client:
            self.name = name
            return self

        def upload_from_string(self, text: str, **kw: Any) -> None:
            stored.append((self.of, self.name, text, kw["if_generation_match"]))

    monkeypatch.setattr(conversation_lines.storage, "Client", Client)
    assert await with_ids("job", "gs://bucket/a/name", _found) == 3
    assert stored == [("bucket", "a/name", "line\n", 0)]


@_JOBS
@pytest.mark.parametrize("mode", [[], ["--apply"]])
def test_ids_to_goes_with_count_alone(job: ModuleType, mode: list[str]) -> None:
    with pytest.raises(SystemExit) as refused:
        job.main([*mode, "--ids-to", "ids"])
    assert refused.value.code == 2


@_JOBS
async def test_a_count_that_ends_on_an_error_names_no_conversation(
    pg_engine: AsyncEngine,
    clock: StoreClock,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    job: ModuleType,
) -> None:
    await seed(pg_engine, clock, "conversation-1")

    async def lost(conn: Any, pk: int) -> Any:
        raise asyncpg.InterfaceError(f"conversation-1 {pk=}")

    monkeypatch.setattr(plan_rewrite, "read_rows", lost)
    out = io.StringIO()
    assert await job.run(pg_engine, mode=Mode.COUNT, time_sql=StoreClock.SQL, out=out) == 1

    assert len(out.getvalue().splitlines()) == 2
    err = capsys.readouterr().err
    assert "InterfaceError" in err
    for printed in (out.getvalue(), err):
        assert "conversation-" not in printed
        assert "pk=" not in printed
