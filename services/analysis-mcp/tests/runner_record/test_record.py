"""A broken or empty recording leaves the previous replies available."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

from .record import _round, _Suite


@pytest.mark.parametrize("exit_code", range(6))
def test_no_new_requests_cannot_replace_a_fixture_with_an_empty_recording(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exit_code: int
) -> None:
    fixture = tmp_path / "old.json"
    fixture.write_text("original")
    suite = _Suite(package="analysis_mcp", fixture=fixture, tests=(), workers=0)
    result = subprocess.CompletedProcess(["pytest"], exit_code, b"captured output", b"")
    runner = Mock(return_value=result)
    monkeypatch.setattr(subprocess, "run", runner)
    with pytest.raises(SystemExit, match="Keeping the previous fixture"):
        _round(tmp_path, tmp_path, suite, {})
    assert fixture.read_text() == "original"
    runner.assert_called_once()


def test_only_the_complete_staged_replies_can_replace_the_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = tmp_path / "old.json"
    fixture.write_text("original")
    suite = _Suite(package="analysis_mcp", fixture=fixture, tests=(), workers=0)
    result = subprocess.CompletedProcess(["pytest"], 0, b"", b"")
    monkeypatch.setattr(subprocess, "run", Mock(return_value=result))
    (tmp_path / "requests.json").write_text('{"one":{"round":1}}')
    replies = tmp_path / "replies.json"
    replies.write_text('{"recorded_with":{}}')
    with pytest.raises(SystemExit, match="Incomplete runner replies"):
        _round(tmp_path, tmp_path, suite, {})
    assert fixture.read_text() == "original"
    replies.write_text('{"recorded_with":{}, "one":{"status":200}}')
    assert _round(tmp_path, tmp_path, suite, {}) == 0
    assert json.loads(fixture.read_text()) == json.loads(replies.read_text())
