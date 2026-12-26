"""`deploy/release_pair_check.py`'s figure matcher over digest texts recorded from the
analysis tools: each verb's result lines in either wording the matcher accepts (raw
numbers or scaled money), and the series line and count a long frame must carry."""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import httpx2
import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "deploy" / "release_pair_check.py"
_spec = importlib.util.spec_from_file_location("release_pair_check", _SCRIPT)
assert _spec is not None and _spec.loader is not None
pair_check = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = pair_check
_spec.loader.exec_module(pair_check)

_APIS_COMMIT = "abc123" + "0" * 34


@pytest.mark.parametrize(
    ("v2_presentation", "status", "headers", "expected_commit", "error"),
    [
        (False, 200, {"x-dfo-commit": _APIS_COMMIT}, "abc", "the control failed"),
        (True, 200, {"x-dfo-commit": _APIS_COMMIT}, "abc", "the control failed"),
        (True, 200, {"x-dfo-commit": _APIS_COMMIT}, "def", "the expected apis def"),
        (True, 200, {}, None, "missing x-dfo-commit"),
        (False, 200, {"x-dfo-commit": "unknown"}, None, "invalid x-dfo-commit"),
        (False, 200, {"x-dfo-commit": "abc123"}, "abc", "invalid x-dfo-commit"),
        (False, 200, {"x-dfo-commit": "z" * 40}, None, "invalid x-dfo-commit"),
        (True, 503, {"x-dfo-commit": _APIS_COMMIT}, None, "HTTP 503"),
        (True, 308, {"Location": "/api/presentation/release"}, None, "HTTP 308"),
    ],
    ids=[
        "legacy",
        "v2",
        "wrong-commit",
        "missing-commit",
        "unknown-commit",
        "truncated-commit",
        "non-hex-commit",
        "unavailable",
        "redirect-to-legacy",
    ],
)
def test_dev_control_checks_the_selected_probe_build(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    v2_presentation: bool,
    status: int,
    headers: dict[str, str],
    expected_commit: str | None,
    error: str,
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("MCP_API_TOKEN=test\n")
    apis_url = "http://dev-apis.invalid"
    expected_probe = "/v2" if v2_presentation else "/api/presentation/release"
    requests: list[str] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        requests.append(str(request.url))
        return httpx2.Response(status, headers=headers)

    def start_proxy(*_args: object, probe_path: str) -> tuple[None, str]:
        assert probe_path == expected_probe
        return None, apis_url

    async def run_control(label: str, url: str, _token: str, *, transcript: Path) -> object:
        return pair_check.FlowResult(label, url)

    monkeypatch.setattr(pair_check, "_main_checkout", lambda: tmp_path)
    monkeypatch.setattr(pair_check, "resolve_ai_under_test", lambda _ref: "ai123")
    monkeypatch.setattr(pair_check, "resolve_commit", lambda ref: ref)
    monkeypatch.setattr(pair_check, "start_apis_proxy", start_proxy)
    monkeypatch.setattr(pair_check, "_control_url", lambda: "https://dev-ai.invalid/mcp/")
    monkeypatch.setattr(pair_check, "run_flow", run_control)
    arguments = argparse.Namespace(
        env_file=env_file,
        ai_ref=None,
        v2_presentation=v2_presentation,
        expect_apis=expected_commit,
    )

    with httpx2.Client(transport=httpx2.MockTransport(respond)) as client:
        monkeypatch.setattr(pair_check.httpx2, "get", client.get)
        with pytest.raises(pair_check.SetupError, match=error):
            pair_check.check(arguments)
    assert requests == [f"{apis_url}{expected_probe}"]


# (verb, digest text, figure lines the digest states). The text is the digest as the
# 7-tool surface returned it, trimmed to the lines the matcher reads and their neighbours.
_DIGESTS = {
    "filter-old": (
        "filter",
        "filter: 1 predicate(s) applied, 12/12 row(s) kept (0 dropped)\n\n12 kept row(s):\n"
        "  stat_var=dcid:Amount_FinancialFlow_Gross_Disbursement_DAC1AidType1010_Nominal, "
        "financingProvider=Germany (country/DEU), time_period=2019: 26900500000 [CurrencyUSD]\n"
        "  stat_var=dcid:Amount_FinancialFlow_Gross_Disbursement_DAC1AidType1010_Nominal, "
        "financingProvider=Germany (country/DEU), time_period=2020: 32470040000 [CurrencyUSD]\n",
        2,
    ),
    "filter-new": (
        "filter",
        "Kept 12 of 12 rows where the value is above US$0:\n"
        "  Germany, 2019: US$26.9 billion\n  Germany, 2020: US$32.5 billion\n"
        "  France, 2019: US$14.5 billion\n",
        3,
    ),
    "aggregate-old": (
        "aggregate",
        "aggregate: sum grouped by time_period\n\n4 group(s):\n"
        "  time_period=2019 [2019, 3 rows]: 60367070000\n"
        "  time_period=2020 [2020, 3 rows]: 71390950000\n\nunit: CurrencyUSD\n",
        2,
    ),
    "aggregate-new": (
        "aggregate",
        "Sum by period, 2019 to 2022: first US$60.4 billion (2019), latest US$82.7 billion "
        "(2022), lowest US$60.4 billion (2019), highest US$82.7 billion (2022); change "
        "+US$22.3 billion (+36.9%).\nThe 4 sums:\n  2019: US$60.4 billion\n"
        "  2020: US$71.4 billion\n  2021: US$77.5 billion\n  2022: US$82.7 billion\n",
        5,
    ),
    "rank-old": (
        "rank",
        "3 ranked entit(y/ies):\n"
        "  #1 financingProvider=Germany (country/DEU): 135701510000 [4 rows, coverage=100%]\n"
        "  #2 financingProvider=Japan (country/JPN): 83442620000 [4 rows, coverage=100%]\n",
        2,
    ),
    "rank-new": (
        "rank",
        "3 providers in rank order, summed over 2019 to 2022:\n"
        "  1. Germany: US$135.7 billion (46.5%)\n  2. Japan: US$83.4 billion (28.6%)\n"
        "  These 3 total US$292.0 billion.\n",
        2,
    ),
    "top_n-new": (
        "top_n",
        "Top 2 of 3 providers, 2022:\n  1. Germany: US$40.2 billion (48.6%)\n"
        "  2. Japan: US$22.3 billion (27.0%)\n"
        "  These 2 total US$62.4 billion, 75.5% of the US$82.7 billion total.\n",
        2,
    ),
    "share_of-old": (
        "share_of",
        "4 period share(s):\n  2019: 14543970000 / 60367070000 = 24.093%\n"
        "  2020: 18616880000 / 71390950000 = 26.077%\n",
        2,
    ),
    "share_of-new": (
        "share_of",
        "France's share of the total across all 3 providers:\n"
        "  2019: 24.0%, US$14.5 billion of US$60.4 billion\n"
        "  2020: 26.1%, US$18.6 billion of US$71.4 billion\n",
        2,
    ),
    "share_of_total-new": (
        "share_of_total",
        "  2019: 24.0%, US$14.5 billion of US$60.4 billion\n",
        1,
    ),
    "compare-old": (
        "compare",
        "4 compared period(s):\n  2019: 14543970000 -> 26900500000 (delta 12356530000)\n"
        "  2020: 18616880000 -> 32470040000 (delta 13853160000)\n",
        2,
    ),
    "compare-new": (
        "compare",
        "Germany minus France (right minus left), 2019 to 2022:\n"
        "  first US$12.4 billion in 2019 (Germany US$26.9 billion, France US$14.5 billion)\n"
        "  latest US$19.9 billion in 2022 (Germany US$40.2 billion, France US$20.3 billion)\n"
        "  lowest US$12.4 billion in 2019, highest US$19.9 billion in 2022; change +US$7.5 "
        "billion\n",
        2,
    ),
    "growth-old": (
        "growth",
        "3 entit(y/ies):\n"
        "  financingProvider=Germany (country/DEU): +49.3% (value 0.4933) (26900500000 -> "
        "40171950000)\n",
        1,
    ),
    "growth-new": (
        "growth",
        "Relative change from 2019 to 2022, by provider:\n"
        "  Germany: +49.4% (+14.3% a year compounded), from US$26.9 billion to US$40.2 billion\n"
        "  France: +39.6% (+11.8% a year compounded), from US$14.54 billion to US$20.30 billion\n"
        "Rates are held as fractions, so +49.4% is 0.494.\n",
        2,
    ),
    "compare-cut": (
        "compare",
        "Germany minus France (right minus left), 1990 to 2019:\n"
        "  first US$313 (1990), latest US$640 (2019), lowest -US$88.0 (2006), highest "
        "US$1,177 (1999); change +US$327\n",
        1,
    ),
    "share-cut": (
        "share_of",
        "France's share of the total across all 3 providers:\n"
        "  first 43.196% (1990), latest 43.200% (2029), lowest 43.182% (2003), highest "
        "43.207% (2004); change +0.004 percentage points\n",
        1,
    ),
    "total-by-cut": (
        "total_by",
        "Sum by period, 1990 to 2022: first US$7.16 million (1990), latest US$55.29 million "
        "(2022), lowest US$6.57 million (2000), highest US$322.86 million (2006); change "
        "+US$48.13 million (+672%).\n"
        "33 sums, by period. top_n ranks them and chart draws them.\n",
        1,
    ),
}


@pytest.mark.parametrize(("verb", "text", "count"), _DIGESTS.values(), ids=_DIGESTS)
def test_a_digest_states_its_figures_in_either_wording(verb: str, text: str, count: int) -> None:
    assert len(pair_check._figure_lines(verb, text)) == count


@pytest.mark.parametrize(
    ("verb", "text"),
    [
        *(
            (verb, "[s1]\nrows: 0\nFrame: spec_id=ops_0, content_version=ocv_0\nNext: total_by\n")
            for verb in ["aggregate", "rank", "share_of", "compare", "filter"]
        ),
        ("filter", "  Periods 2019 to 2022: 0 rows kept\n"),
    ],
)
def test_an_echo_without_a_figure_states_none(verb: str, text: str) -> None:
    assert pair_check._figure_lines(verb, text) == []


_SERIES_LINE = (
    "Sum by period, 1990 to 2022: first US$3.3 billion (1990), latest US$14.2 billion (2022), "
    "lowest US$3.3 billion (1990), highest US$15.1 billion (2019); change +US$10.9 billion "
    "(+330.3%).\n33 sums, by period.\n"
)


_SHORT_SERIES = (
    "Sum by period, 2003 to 2022: first US$3.3 billion (2003), latest US$14.2 billion (2022), "
    "lowest US$3.3 billion (2003), highest US$15.1 billion (2019); change +US$10.9 billion "
    "(+330.3%).\nThe 20 sums:\n  2003: US$3.3 billion\n"
)


@pytest.mark.parametrize(
    ("text", "faulty"),
    [(_SERIES_LINE, False), (_SHORT_SERIES, True), (_SERIES_LINE.replace("33 sums", "33"), True)],
    ids=["cut-33-sums", "whole-20-sums", "no-count"],
)
def test_a_long_series_needs_more_than_20_sums(text: str, faulty: bool) -> None:
    assert (pair_check.long_series_fault(text) is not None) == faulty


@pytest.mark.parametrize(
    ("text", "missing"),
    [
        (_SERIES_LINE, []),
        (
            "first US$12.4 billion in 2019, latest US$19.9 billion in 2022, "
            "lowest US$12.4 billion in 2019, highest US$19.9 billion in 2022",
            [],
        ),
        ("first 12.4% (2019), latest 19.9% (2022), lowest 12.4% (2019), highest 19.9% (2022)", []),
        (_SERIES_LINE.replace("lowest US$3.3 billion (1990), ", ""), ["lowest"]),
        (
            _SERIES_LINE.replace("highest US$15.1 billion (2019)", "highest US$15.1 billion"),
            ["highest"],
        ),
        (_SERIES_LINE.replace("first US$3.3 billion (1990)", "first (1990)"), ["first"]),
        (
            "Sum by period, 1990 to 2022:\n33 sums, by period (20 shown).\n",
            list(pair_check.SERIES_POINTS),
        ),
    ],
    ids=[
        "current",
        "in-year wording",
        "per cent",
        "no lowest",
        "no year",
        "no value",
        "count only",
    ],
)
def test_a_long_series_line_needs_all_four_points(text: str, missing: list[str]) -> None:
    assert pair_check.missing_series_points(text) == missing
