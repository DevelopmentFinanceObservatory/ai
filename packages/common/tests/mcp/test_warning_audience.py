"""Tests for `common.mcp.warning_audience`: which warnings a model reads."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import pytest
from common.mcp import warning_audience
from common.mcp.warning_audience import for_model, shows_to_model, withheld_codes


@dataclass(frozen=True)
class _Coded:
    code: str | None


@pytest.fixture(autouse=True)
def _fresh_unknown_log(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(warning_audience, "_LOGGED_UNKNOWN", set())


@pytest.mark.parametrize(
    ("code", "refused", "shows"),
    [
        pytest.param("time_window_defaulted", False, True, id="model"),
        pytest.param("retrieval_score_weak", False, False, id="harness"),
        pytest.param("role_text_not_recognised", True, True, id="model-on-refusal"),
        pytest.param("time_window_defaulted", True, False, id="model-off-refusal"),
        pytest.param("retrieval_score_weak", True, False, id="harness-on-refusal"),
        pytest.param("a_code_dfo_apis_added", False, True, id="unknown"),
        pytest.param("a_code_dfo_apis_added", True, True, id="unknown-on-refusal"),
        pytest.param(None, False, True, id="no-code"),
    ],
)
def test_shows_to_model(code: str | None, refused: bool, shows: bool) -> None:
    assert shows_to_model(code, refused=refused) is shows


@pytest.mark.parametrize("code", ["a_code_dfo_apis_added", None])
def test_an_unknown_or_missing_code_logs_once(
    code: str | None, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger=warning_audience.__name__):
        shows_to_model(code)
        shows_to_model(code)

    assert [record.args for record in caplog.records] == [(code,)]


def test_for_model_reads_mappings_and_attributes_in_order() -> None:
    warnings = [
        {"code": "slot_defaulted"},
        _Coded("retrieval_score_weak"),
        _Coded("reporters_summed"),
        {"code": "facet_default_selected"},
        {"message": "a warning with no code"},
    ]

    assert for_model(warnings) == [warnings[0], warnings[2], warnings[4]]
    assert withheld_codes(warnings) == ["retrieval_score_weak", "facet_default_selected"]
