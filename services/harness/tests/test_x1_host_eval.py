"""CI's share of the X1 host eval (`evals/x1_host`): how a host's reply is scored,
which runs are void, how a host's decision is reached, and what the adapters send
and record. No model, no network.

`evals/` sits outside the workspace, so the eval's package is put on the path.
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import importlib
import importlib.util
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import httpx2
import pytest
from harness.wire import STUDIO_FRAME_ADAPTER

EVALS = Path(__file__).resolve().parents[3] / "evals"
sys.path.insert(0, str(EVALS / "x1_host"))


def _module(name: str) -> ModuleType:
    return importlib.import_module(f"x1host.{name}")


cases = _module("cases")
cost = _module("cost")
decision = _module("decision")
judge = _module("judge")
key_figures = _module("key_figures")
read_form = _module("read_form")
schema = _module("schema")
scoring = _module("scoring")
voids = _module("voids")
notes = _module("notes")
build = _module("build")
claude = _module("adapters.claude")
gemini = _module("adapters.gemini")
target = _module("target")
trace = _module("trace")
CallRecord, CaseTrace = trace.CallRecord, trace.CaseTrace
EndpointRefusedError, arm_endpoint, auth_headers = (
    target.EndpointRefusedError,
    target.arm_endpoint,
    target.auth_headers,
)

REFERENCES = EVALS / "planner_entry" / "reference_results"
TASKS = EVALS / "planner_entry" / "tasks"


def _figure(
    value: float,
    *alternatives: float,
    percent: bool = False,
    member: str | None = None,
    period: str | None = None,
):
    return key_figures.KeyFigure(
        step="s",
        values=(value, *alternatives),
        percent=percent,
        members=(member,) if member else (),
        periods=(period,) * (1 + len(alternatives)) if period else (),
    )


# --- reading figures out of a reply -------------------------------------------------


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("$1.2 trillion", 1.2e12),
        ("1.2tn", 1.2e12),
        ("US$26.1T", 26.1e12),
        ("$1.4 billion", 1.4e9),
        ("75.0m", 75.0e6),
        ("12,500", 12500.0),
    ],
)
def test_scale_words_read_as_their_values(text: str, value: float) -> None:
    (figure,) = scoring.figures(text)
    assert math.isclose(figure.value, value)


@pytest.mark.parametrize(
    ("answer", "matched"),
    [
        ("Health took 27% of Kenya's ODA.", True),
        ("Health took 27.0 per cent of it.", True),
        ("Health took 27.03 percent.", True),
        ("27 donors gave to health.", False),  # a bare count is no percentage
        ("Health took 0.27 of the total.", True),  # a bare fraction of a hundredth
        ("Health took $0.27 of the total.", False),  # money is no fraction
        ("Health took 0.27 million.", False),  # nor is a scaled amount
        # A change in points is no fraction, and no level either.
        ("Health's share rose 0.27 percentage points.", False),
        ("Health's share rose 0.27pp.", False),
        ("Health's share rose 27.03 points.", False),
    ],
)
def test_a_percentage_target_reads_a_percentage_or_a_bare_fraction(
    answer: str, matched: bool
) -> None:
    assert (scoring.match_figure(_figure(27.029, percent=True), answer) is not None) is matched


def test_an_amount_target_ignores_the_percent_rule() -> None:
    assert scoring.match_figure(_figure(1.437e9), "the US gave $1.44 billion") is not None


_DEBT_TABLE = (
    "| Year | Kenya ({unit}) | Nigeria ({unit}) |\n|---|---|---|\n| 2024 | 35.7 | **53.9** |"
)


@pytest.mark.parametrize(
    ("target", "answer", "shown"),
    [
        (_figure(2.439), "Guyana grew +243.9%.", "243.9%"),
        # A bare cell under a header naming a percentage is one.
        (_figure(0.539), _DEBT_TABLE.format(unit="% of GDP"), "53.9"),
        (_figure(53.9, percent=True), _DEBT_TABLE.format(unit="percent of GDP"), "53.9"),
        (_figure(0.539), _DEBT_TABLE.format(unit="ratio to GDP"), None),
    ],
)
def test_a_ratio_target_reads_a_percentage_of_100_times_it(
    target: Any, answer: str, shown: str | None
) -> None:
    assert scoring.match_figure(target, answer) == shown


def test_an_alternative_value_matches() -> None:
    assert scoring.match_figure(_figure(1.437e9, 1.33e9), "it gave 1.33 bn") == "1.33 bn"


def test_one_significant_figure_is_too_coarse() -> None:
    assert scoring.match_figure(_figure(1.437e9), "about $1 billion") is None


@pytest.mark.parametrize(
    ("member", "answer", "named"),
    [
        ("country/TUR", "Türkiye gave the most.", True),
        ("country/TUR", "Turkey gave the most.", True),
        ("country/USA", "The US led.", True),
        ("country/USA", "The United States led.", True),
        ("EuropeanUnionInstitutions", "EU Institutions led.", True),
        ("InternationalDevelopmentAssociation", "IDA gave $543 million.", True),
        ("country/USA", "Australia led.", False),
        ("country/USA", "USAID's partners led.", False),
    ],
)
def test_members_are_named_through_their_aliases(member: str, answer: str, named: bool) -> None:
    assert scoring.member_named(member, answer) is named


def test_an_unknown_member_is_refused() -> None:
    with pytest.raises(KeyError):
        scoring.member_aliases("country/XXX")


def test_a_task_passes_only_on_every_figure_and_its_member() -> None:
    figures = [
        _figure(542_859_710, member="InternationalDevelopmentAssociation"),
        _figure(27.0, percent=True),
    ]

    assert scoring.task_pass(figures, "IDA gave $542.9 million, 27% of the total.").passed
    assert not scoring.task_pass(figures, "The US gave $542.9 million, 27% of the total.").passed
    assert not scoring.task_pass(figures, "IDA gave $542.9 million.").passed


@pytest.mark.parametrize(
    ("answer", "period", "matched"),
    [
        ("- **2015:** 28.2%\n- **2021:** 25.0%", "2015", True),
        ("- **2019:** 28.2%\n- **2021:** 25.0%", "2021", False),
        ("| Year | Share |\n|---|---|\n| 2015 | 28.2% |", "2015/2022", False),
        ("| Share | 2015 | 2016 |\n|---|---|---|\n| Health | 25.0% | 28.2% |", "2015", False),
        ("Health took 28.2% of ODA over 2015\u20132022.", "2015/2022", True),
        ("Health took 28.2% of ODA over 2015-22.", "2015/2022", True),
        ("Health took 28.2% in 2024 (up from 27.1% in 2020).", "2024", True),
        ("Health took 28.2% (up from 27.1% in 2020).", "2024", True),
        ("Health took 28.2%, up from 27.1%, in 2020.", "2024", False),
        ("It went from 28.2% at the end of 2010 to 25.0% in 2022.", "2022", False),
        ("In 2015, health took 28.2%.", "2015", True),
        ("Health took 28.2%.", "2021", True),
    ],
)
def test_a_target_matches_only_a_figure_at_its_period(
    answer: str, period: str, matched: bool
) -> None:
    target = _figure(28.2, percent=True, period=period)

    assert (scoring.match_figure(target, answer) is not None) is matched


@pytest.mark.parametrize(
    ("answer", "matched"),
    [
        (
            "Zambia, in current US$ millions:\n\n| Year | Net ODA |\n|---|---|\n| 2022 | 1,823.7 |",
            True,
        ),
        ("Zambia:\n\n| Year | Net ODA (US$ million) |\n|---|---|\n| 2022 | 1,823.7 |", True),
        (
            "Zambia got $4.5 million in grants:\n\n| Year | Net ODA |\n|---|---|\n| 2022 | 1,823.7 |",
            False,
        ),
        ("Zambia, in US$ billions:\n\n| Year | Net ODA |\n|---|---|\n| 2022 | 1,823.7m |", True),
    ],
)
def test_a_table_figure_takes_the_multiplier_its_heading_names(answer: str, matched: bool) -> None:
    target = _figure(1_823_696_026, period="2022")

    assert (scoring.match_figure(target, answer) is not None) is matched


_TWO_YEARS = "In 2015 and 2016 the figures were $61 million and $70 million."
_HEADED = "**2015**\n- Kenya: $61 million\n\n### 2016\n- Kenya: $70 million"
_LABELLED = "| Donor | 2015 | 2016 |\n|---|---|---|\n| US (2015 est.) | 61 | 70 |"


@pytest.mark.parametrize(
    ("answer", "value", "period", "matched"),
    [
        (_TWO_YEARS, 70e6, "2015", False),
        (_TWO_YEARS, 61e6, "2016", False),
        (_TWO_YEARS, 70e6, "2016", True),
        ("In 2021/22 it was $5 million.", 5e6, "2019", False),
        ("In 2021/22 it was $5 million.", 5e6, "2022", False),
        ("In 2021/22 it was $5 million.", 5e6, "2021/2022", True),
        ("In 2021/22 it was $5 million.", 22, "2022", False),
        ("FY2022: $5 million; FY2021: $9 million", 9e6, "2022", False),
        ("FY2022: $5 million; FY2021: $9 million", 9e6, "2021", True),
        (_HEADED, 70e6, "2015", False),
        (_HEADED, 70e6, "2016", True),
        ("Kenya got $61 million and Uganda $70 million in 2016.", 61e6, "2015", False),
        ("As of 2022-12, it held $5 million.", 5e6, "2012", False),
        ("As of 2022-12, it held $5 million.", 5e6, "2022", True),
        ("As of 2015-01-31, it held $5 million.", 5e6, "2001", False),
        ("As of 2015-01-31, it held $5 million.", 5e6, "2015", True),
        ("As of 2015-01-31, it held $5 million.", 31, None, False),
        (_LABELLED, 70, "2015", False),
        (_LABELLED, 70, "2016", True),
        ("It reached $61.44 million in 2016, compared with 2015.", 61.44e6, "2015", False),
        ("It reached $61.44 million in 2016 compared with 2015.", 61.44e6, "2015", False),
        ("ODA grew 5.0% since 2015, reaching $3 billion in 2022.", 5.0, "2015/2022", True),
        ("ODA grew 5.0% since 2015.", 5.0, "2015/2022", False),
        ("ODA grew 5.0% in the seven years to 2022.", 5.0, "2015/2022", True),
        ("ODA grew 5.0% in the six years to 2022.", 5.0, "2015/2022", False),
        ("ODA grew 5.0% from 2015 to 2022.", 5.0, "2015/2022", True),
        ("ODA grew 5.0% from 2015 to 2022.", 5.0, "2022", False),
        ("ODA grew 5.0% since 2015, reaching $3 billion in 2022.", 5.0, "2022", False),
        ("In 2021/22 it was $5 million.", 5e6, "2021", False),
        ("| Period | Growth |\n|---|---|\n| 2015-2022 | 5.0% |", 5.0, "2022", False),
        ("| Period | Growth |\n|---|---|\n| 2015-2022 | 5.0% |", 5.0, "2015/2022", True),
        ("## 2015\u20132022\n\n- ODA grew 5.0%", 5.0, "2015", False),
        (
            "Debt fell from $37.9bn in 2023 to $29.1bn in 2025, a fall of 23.3%.",
            23.3,
            "2023/2025",
            True,
        ),
        (
            "Debt fell from $37.9bn in 2023 to $29.1bn in 2025, a fall of 23.3%.",
            23.3,
            "2025",
            False,
        ),
        ("Kenya got $5 million (2022).", 5e6, "2021", False),
        (
            "- **2022\u20132024:** Dropped to 26.35% in 2022, 27.53% in 2023, and 27.38% in 2024",
            27.38,
            "2024",
            True,
        ),
        (
            "From 2015 to 2022, the gap narrowed from $825 million in 2015 to $482 million in 2022.",
            482e6,
            "2022",
            True,
        ),
        (
            "Among the 24 largest places for 2022, the US led at 26.1 trillion.",
            26.1e12,
            "2022",
            True,
        ),
        ("In 2024, the top 10 donors were led by IDA at $506 million.", 506e6, "2024", True),
        (
            "| Year | GDP (Constant 2015 USD) |\n|---|---|\n| 2010 | $35,521,853,096 |",
            35_521_853_096,
            "2010",
            True,
        ),
    ],
)
def test_a_figure_holds_the_years_its_reply_gives_it(
    answer: str, value: float, period: str | None, matched: bool
) -> None:
    target = _figure(value, percent=answer.count("%") > 0 and value < 100, period=period)

    assert (scoring.match_figure(target, answer) is not None) is matched


_IN_MILLIONS = (
    "In US$ millions:\n\n| Country | Debt | {growth} |\n|---|---|---|\n| Kenya | 61.44 | {cell} |"
)


@pytest.mark.parametrize(
    ("answer", "value", "matched"),
    [
        (_IN_MILLIONS.format(growth="Growth", cell="3.2"), 3.2, True),
        (_IN_MILLIONS.format(growth="Growth", cell="3.2"), 3.2e6, False),
        (_IN_MILLIONS.format(growth="Growth (%)", cell="5.5"), 5.5e6, False),
        (_IN_MILLIONS.format(growth="Debt per capita", cell="5.5"), 5.5, True),
        (_IN_MILLIONS.format(growth="Growth", cell="3.2"), 61.44e6, True),
        (
            "| Item | 2015 | 2016 |\n|---|---|---|\n| Debt (US$ million) | 61.44 | 70 |",
            61.44e6,
            True,
        ),
        ("| Country | Debt (US$ m) |\n|---|---|\n| Kenya | 61.44 |", 61.44e6, True),
        ("| Country | Debt (USD mn) |\n|---|---|\n| Kenya | 61.44 |", 61.44e6, True),
    ],
)
def test_a_table_unit_scales_only_its_level_columns(
    answer: str, value: float, matched: bool
) -> None:
    assert (scoring.match_figure(_figure(value), answer) is not None) is matched


@pytest.mark.parametrize(
    ("stated", "period", "agrees"),
    [
        ("2015-06", "2006", False),
        ("2001-12", "2012", False),
        ("2001-12", "2001", True),
        ("2015-01-01", "2001", False),
        ("2015-06", "2015", True),
        ("2019/2022", "2019/2022", True),
        ("2022", "2019/2022", False),
        ("2023/2024", "2024", False),
        ("2023/2024", "2023", False),
    ],
)
def test_a_card_period_label_agrees_only_with_its_own_years(
    stated: str, period: str, agrees: bool
) -> None:
    assert scoring.period_agrees(stated, period) is agrees


def test_a_key_passes_on_any_one_of_its_groups() -> None:
    key = ((_figure(5.0e9),), (_figure(2.5, percent=True),))

    score = scoring.key_pass(key, "US bilateral aid to Kenya was 2.5% of US ODA.")

    assert score.passed and score.group == 1
    assert not scoring.key_pass(key, "US bilateral aid to Kenya was $3 billion.").passed


@pytest.mark.parametrize(
    ("reference", "answer", "matched"),
    [
        (
            {"value": 1437013379, "tolerance": 0.01, "alternative": {"value": 1329939490}},
            "$1.4 billion",
            True,
        ),
        ({"value": -76.6, "unit": "percent", "tolerance": 0.01}, "fell by 77%", True),
        ({"value": -76.6, "unit": "percent", "tolerance": 0.01}, "fell by 77", False),
        ({"value": 26.0546e12, "tolerance": 0.01}, "$26.05 trillion", True),
        ({"value": 0.6, "unit": "percent of GNI", "tolerance": 0.01}, "0.6% of GNI", True),
        ({"value": 50, "unit": "percent", "tolerance": 0.01}, "rose 0.5 percentage points", False),
    ],
)
def test_no_harm_cases_score_against_their_reference(
    reference: dict[str, Any], answer: str, matched: bool
) -> None:
    assert scoring.case_pass({"reference": reference}, answer) is matched


def test_figure_grounding_counts_figures_a_result_holds() -> None:
    call = CallRecord(
        index=0,
        tool="get_data",
        arguments={},
        result_text="latest 75.0m (2022)",
        is_error=False,
        refusal_code=None,
        latency_s=0.1,
    )
    trace = CaseTrace(
        case_id="c",
        host="gemini",
        arm="seven",
        model="m",
        endpoint="e",
        question="q",
        calls=[call],
        answer="Germany gave $75.0 million and $9.9 million.",
    )
    assert scoring.figure_grounding(trace) == {
        "figures": 2,
        "grounded": 1,
        "ungrounded": ["$9.9 million"],
    }


# --- key figures from reference tables -----------------------------------------------


def _task(task_id: str) -> dict[str, Any]:
    return json.loads((TASKS / f"{task_id}.json").read_text())


def _references(task_id: str) -> dict[str, Any]:
    return json.loads((REFERENCES / f"{task_id}.json").read_text())


def test_a_rank_gives_its_first_member_and_value() -> None:
    task = _task("rank-top-donors-malawi")

    figures = key_figures.extract({"reference": task["reference_payload"]}, _references(task["id"]))

    assert figures == [
        key_figures.KeyFigure(
            step="top_donors",
            values=(542859710.0,),
            percent=False,
            members=("InternationalDevelopmentAssociation",),
            periods=("2024",),
            units=("usd",),
        )
    ]


def test_a_share_is_a_percentage_as_stored() -> None:
    task = _task("share-health-oda-kenya")

    (figure,) = key_figures.extract(
        {"reference": task["reference_payload"]}, _references(task["id"])
    )

    assert figure.percent and figure.values == pytest.approx((27.029314,))


def test_a_relative_growth_is_a_percentage_times_100() -> None:
    task = _task("growth-uk-oda-kenya")

    (figure,) = key_figures.extract(
        {"reference": task["reference_payload"]}, _references(task["id"])
    )

    assert figure.percent and figure.values == pytest.approx((-76.466295,))


def _table(
    step: str, rows: list[tuple[str, str, float]], unit: str = "CurrencyUSD"
) -> dict[str, Any]:
    return {
        "step": step,
        "columns": [
            "stat_var",
            "financingProvider",
            "financingProvider_party_class",
            "time_period",
            "unit",
        ],
        "rows": [
            {"key": ["sv", member, "official", period, unit], "value": value}
            for member, period, value in rows
        ],
    }


def _file(*references: tuple[str, list[dict[str, Any]]]) -> dict[str, Any]:
    return {
        "task_id": "t",
        "references": [
            {"label": label, "result": {"tables": tables}} for label, tables in references
        ],
    }


def _payload(*requirements: dict[str, Any]) -> dict[str, Any]:
    return {
        "evidence_requirements": [{"kind": "dataset", "id": "d"}, *requirements],
        "answered": [{"ask": 0, "outputs": [r["id"] for r in requirements]}],
    }


def test_a_series_gives_its_first_and_last_period() -> None:
    series = _table(
        "total",
        [("country/USA", "2015", 1.0), ("country/USA", "2016", 2.0), ("country/USA", "2022", 3.0)],
    )

    figures = key_figures.extract(
        {"reference": _payload({"kind": "aggregate", "id": "total"})},
        _file(("reference", [series])),
    )

    assert [f.values for f in figures] == [(1.0,), (3.0,)]


def test_several_members_at_one_period_give_the_largest() -> None:
    table = _table("total", [("country/USA", "2022", 5.0), ("country/GBR", "2022", 9.0)])

    (figure,) = key_figures.extract(
        {"reference": _payload({"kind": "aggregate", "id": "total"})}, _file(("reference", [table]))
    )

    assert figure.values == (9.0,) and figure.members == ()


def test_a_lowest_first_rank_gives_the_smallest() -> None:
    table = _table("bottom", [("country/USA", "2021", 5.0), ("country/GBR", "2021", 9.0)])

    (figure,) = key_figures.extract(
        {"reference": _payload({"kind": "rank", "id": "bottom", "direction": "lowest_first"})},
        _file(("reference", [table])),
    )

    assert figure.values == (5.0,) and figure.members == ("country/USA",)


def test_a_task_gives_at_most_three_figures() -> None:
    tables = [
        _table(f"s{i}", [("country/USA", "2015", float(i)), ("country/USA", "2022", float(i + 10))])
        for i in range(3)
    ]
    payload = _payload(*({"kind": "aggregate", "id": f"s{i}"} for i in range(3)))

    assert len(key_figures.extract({"reference": payload}, _file(("reference", tables)))) == 3


def test_other_references_give_alternatives_in_the_same_place() -> None:
    reference = _table("top", [("country/USA", "2022", 5.0), ("country/GBR", "2022", 9.0)])
    constant = _table("top", [("country/USA", "2022", 11.0), ("country/GBR", "2022", 7.0)])
    payload = _payload({"kind": "rank", "id": "top", "direction": "highest_first"})

    (figure,) = key_figures.extract(
        {"reference": payload, "convention price": payload},
        _file(("reference", [reference]), ("convention price", [constant])),
    )

    assert figure.values == (9.0, 11.0) and figure.members == ("country/GBR", "country/USA")


def _two_asks() -> dict[str, Any]:
    return {
        "evidence_requirements": [
            {"kind": "dataset", "id": "d"},
            {"kind": "aggregate", "id": "yearly"},
            {"kind": "aggregate", "id": "overall"},
        ],
        "answered": [{"ask": 0, "outputs": ["yearly"]}, {"ask": 1, "outputs": ["overall"]}],
    }


def test_a_group_holds_only_the_steps_its_asks_answer() -> None:
    tables = [
        _table("yearly", [("country/DEU", "2018", 1.0), ("country/DEU", "2023", 2.0)]),
        _table("overall", [("country/DEU", "2018/2023", 9.0)]),
    ]

    (figure,) = key_figures.extract(
        {"reference": _two_asks()}, _file(("reference", tables)), asks=[1]
    )

    assert (figure.step, figure.values, figure.periods) == ("overall", (9.0,), ("2018/2023",))


def test_a_series_whose_question_names_no_period_is_met_at_either_end() -> None:
    series = _table("total", [("country/KEN", "1990", 1.0), ("country/KEN", "2024", 3.0)])

    figures = key_figures.extract(
        {"reference": _payload({"kind": "aggregate", "id": "total"})},
        _file(("reference", [series])),
        either_end=True,
    )

    assert [(f.values, f.periods) for f in figures] == [((3.0, 1.0), ("2024", "1990"))]


def test_an_alternative_keeps_its_own_period() -> None:
    reference = _table("total", [("country/CHN", "2016/2020", 5.0)])
    past = _table("total", [("country/CHN", "2021/2025", 7.0)])
    payload = _payload({"kind": "aggregate", "id": "total"})

    (figure,) = key_figures.extract(
        {"reference": payload, "convention past": payload},
        _file(("reference", [reference]), ("convention past", [past])),
    )

    assert figure.values == (5.0, 7.0) and figure.periods == ("2016/2020", "2021/2025")


def test_a_key_of_one_flat_list_is_one_group() -> None:
    figures = (_figure(5.0, period="2022"), _figure(7.0))

    assert key_figures.key_from_json(key_figures.to_json(figures)) == (figures,)
    grouped = key_figures.key_to_json(((_figure(5.0),), (_figure(6.0),)))
    assert key_figures.key_from_json(grouped) == ((_figure(5.0),), (_figure(6.0),))
    with pytest.raises(ValueError, match="key_from_json"):
        key_figures.from_json(grouped)


@pytest.mark.parametrize(
    ("groups", "refused"),
    [
        (None, True),
        ([], True),
        ([[]], True),
        ([[2]], True),
        ([[0], [-1]], True),
        ([[1], [0, 1]], False),
    ],
)
def test_a_task_without_its_question_asks_is_refused(groups: Any, refused: bool) -> None:
    build_key_figures = importlib.import_module("build_key_figures")
    task = {"asks": [{"text": "yearly"}, {"text": "overall"}]}

    assert bool(build_key_figures.ask_faults("t", task, groups)) is refused


def test_the_question_asks_name_every_main_task() -> None:
    build_key_figures = importlib.import_module("build_key_figures")
    held = json.loads(build_key_figures.QUESTION_ASKS.read_text())["tasks"]
    main = cases.load_sets().main

    assert held.keys() == main.keys()
    assert [
        fault
        for task_id in main
        for fault in build_key_figures.ask_faults(task_id, cases.load_task(task_id), held[task_id])
    ] == []


def test_a_reference_that_did_not_run_is_refused() -> None:
    with pytest.raises(key_figures.NoReferenceError):
        key_figures.extract(
            {"reference": _payload()},
            {"task_id": "t", "references": [{"label": "reference", "result": None}]},
        )


# --- voids ---------------------------------------------------------------------------


def _trace(
    *, stop: str = "answered", error: str | None = None, calls: Sequence[Any] = ()
) -> CaseTrace:
    return CaseTrace(
        case_id="c",
        host="gemini",
        arm="seven",
        model="m",
        endpoint="e",
        question="q",
        calls=list(calls),
        stop_reason=stop,
        error=error,
    )


def _call(code: str | None, text: str = "", *, error: bool = True) -> CallRecord:
    return CallRecord(
        index=0,
        tool="get_data",
        arguments={},
        result_text=text,
        is_error=error,
        refusal_code=code,
        latency_s=0.1,
    )


@pytest.mark.parametrize(
    ("trace", "void"),
    [
        (_trace(), False),
        (_trace(stop="error", error="ConnectError: [Errno 61] Connection refused"), True),
        (_trace(stop="error", error="ServerError: 503 UNAVAILABLE. {'error': ...}"), True),
        (_trace(stop="error", error="ClientError: 429 RESOURCE_EXHAUSTED."), True),
        (_trace(stop="error", error="ClientError: 400 INVALID_ARGUMENT. schema"), False),
        (_trace(stop="timeout"), False),
        (
            _trace(
                calls=[
                    _call("mcp_error", "MCP error calling get_data: Server error '502 Bad Gateway'")
                ]
            ),
            True,
        ),
        (_trace(calls=[_call("mcp_error", "MCP error calling get_data: ReadTimeout")]), True),
        (_trace(calls=[_call("service_unavailable", "No capacity now.")]), False),
        (_trace(calls=[_call("request_invalid", "rolling is not an argument")]), False),
    ],
)
def test_only_transport_errors_and_5xx_void_a_run(trace: CaseTrace, void: bool) -> None:
    assert (voids.void_reason(trace) is not None) is void


# --- the decision --------------------------------------------------------------------


def _record(task: str, arm: str, rep: int, passed: bool, **extra: Any) -> dict[str, Any]:
    return {
        "task": task,
        "arm": arm,
        "rep": rep,
        "attempt": 1,
        "passed": passed,
        "void": None,
        "set": "main",
        "derived_steps": 1,
        "model_ids": ["m-1"],
        "day": "2026-12-05",
        "endpoint_base": "https://x1---dfo-dev-ai.run.app",
        **extra,
    }


def _stage(wins: int, losses: int, ties: int) -> list[dict[str, Any]]:
    records = []
    for i in range(wins):
        records += [_record(f"w{i}", "plan", r, True) for r in (1, 2, 3)]
        records += [_record(f"w{i}", "seven", r, False) for r in (1, 2, 3)]
    for i in range(losses):
        records += [_record(f"l{i}", "plan", r, False) for r in (1, 2, 3)]
        records += [_record(f"l{i}", "seven", r, True) for r in (1, 2, 3)]
    for i in range(ties):
        records += [_record(f"t{i}", arm, 1, True) for arm in ("plan", "seven")]
    return records


def test_a_host_passes_on_the_margin_and_the_sign_test() -> None:
    verdict = decision.decide_host(_stage(wins=12, losses=2, ties=61))

    assert (verdict.n, verdict.wins, verdict.losses, verdict.required) == (75, 12, 2, 6)
    assert verdict.p_value == pytest.approx(sum(math.comb(14, k) for k in range(12, 15)) / 2**14)
    assert verdict.passed and verdict.refusals == []


@pytest.mark.parametrize(("wins", "losses"), [(5, 0), (14, 6)], ids=["below-margin", "sign-test"])
def test_a_host_fails_short_of_either_condition(wins: int, losses: int) -> None:
    assert not decision.decide_host(
        _stage(wins=wins, losses=losses, ties=75 - wins - losses)
    ).passed


def test_a_task_passes_on_the_majority_of_its_runs() -> None:
    records = [
        _record("a", "plan", 1, True),
        _record("a", "plan", 2, False),
        _record("a", "plan", 3, True),
        _record("a", "seven", 1, False),
        _record("a", "seven", 2, True),
        _record("a", "seven", 3, False),
    ]
    verdict = decision.decide_host(records)
    assert (verdict.wins, verdict.losses) == (1, 0)


def test_a_disagreeing_task_without_its_reruns_is_refused() -> None:
    records = [_record("a", "plan", 1, True), _record("a", "seven", 1, False)]
    assert decision.decide_host(records).refusals == [
        "a: the arms disagree on rep 1 and reps 2 and 3 are missing"
    ]


def test_mixed_model_ids_are_refused() -> None:
    records = _stage(wins=1, losses=0, ties=1)
    records[0]["model_ids"] = ["m-2"]
    assert any("model ids" in r for r in decision.decide_host(records).refusals)


def test_two_days_are_refused() -> None:
    records = _stage(wins=1, losses=0, ties=1)
    records[0]["day"] = "2026-12-06"
    assert any("days" in r for r in decision.decide_host(records).refusals)


@pytest.mark.parametrize(
    ("levels", "requests", "refused"),
    [
        (("LOW", "LOW"), ["LOW"], False),
        (("LOW", "HIGH"), ["LOW"], True),
        (("LOW", None), ["LOW"], True),
        (("LOW", "LOW"), ["LOW", "HIGH"], True),
    ],
)
def test_runs_at_more_than_one_thinking_level_are_refused(
    levels: tuple[str | None, str | None], requests: list[str], refused: bool
) -> None:
    records = _stage(wins=1, losses=0, ties=1)
    for record in records:
        record["thinking_level"] = levels[0]
        record["thinking_levels"] = ["LOW"]
    records[0]["thinking_level"] = levels[1]
    records[0]["thinking_levels"] = requests
    refusals = decision.decide_host(records).refusals
    assert any("thinking level" in r for r in refusals) is refused


NOTES = {"x1-prereg.md": "a" * 64, "x1-prereg-addendum.md": "b" * 64}


@pytest.mark.parametrize(
    ("stages", "refused"),
    [
        ([{"stage": "1", "notes": NOTES}, {"stage": "2", "notes": NOTES}], False),
        (
            [
                {"stage": "1", "notes": NOTES},
                {"stage": "2", "notes": {**NOTES, "x1-prereg.md": "c" * 64}},
            ],
            True,
        ),
        (
            [{"stage": "1", "notes": {"x1-prereg.md": "a" * 64}}, {"stage": "2", "notes": NOTES}],
            True,
        ),
        ([{"stage": "1", "notes": NOTES}], True),
    ],
    ids=["same", "other-note-hash", "no-addendum-hash", "stage-not-in-manifest"],
)
def test_a_stage_whose_manifest_names_other_notes_is_refused(
    stages: list[dict[str, Any]], refused: bool
) -> None:
    records = [{**r, "stage": "1"} for r in _stage(wins=1, losses=0, ties=1)]
    records[0]["stage"] = "2"
    refusals = decision.manifest_refusals({"stages": stages}, records, NOTES)
    assert bool(refusals) is refused


def _frozen(body: str) -> str:
    digest = hashlib.sha256(body.encode()).hexdigest()
    return f"# Title\nFrozen 2026-12-04. sha256 of every byte after this line: {digest}\n{body}"


@pytest.mark.parametrize("tampered", [False, True])
def test_the_notes_digest_only_while_frozen(tmp_path: Path, tampered: bool) -> None:
    for name in notes.NAMES:
        (tmp_path / name).write_text(_frozen(f"{name} body\n"))
    if tampered:
        note = tmp_path / notes.NAMES[1]
        note.write_text(note.read_text() + "edited\n")
        with pytest.raises(notes.ThawedNoteError):
            notes.digests(tmp_path)
        return
    found = notes.digests(tmp_path)
    assert found == {
        name: hashlib.sha256((tmp_path / name).read_bytes()).hexdigest() for name in notes.NAMES
    }


def test_stage_zero_runs_under_the_first_two_notes_and_later_stages_under_all(
    tmp_path: Path,
) -> None:
    for name in notes.STAGE_ZERO_NAMES:
        (tmp_path / name).write_text(_frozen(f"{name} body\n"))
    assert set(notes.digests(tmp_path, notes.names_for("0"))) == set(notes.STAGE_ZERO_NAMES)
    with pytest.raises(notes.ThawedNoteError):
        notes.digests(tmp_path, notes.names_for("1"))


DIGEST = "sha256:" + "7" * 64
COMMIT = "a3c0cfe0dcbba1940ff3329756d818d93f19a6b7"


def _service(traffic: list[dict[str, Any]], latest: str = "dfo-dev-ai-00384-tts") -> dict[str, Any]:
    image = (
        f"northamerica-northeast1-docker.pkg.dev/dev-fin-observatory/datacommons/dfo-ai:{COMMIT}"
    )
    return {
        "spec": {"template": {"spec": {"containers": [{"image": image}]}}},
        "status": {"latestCreatedRevisionName": latest, "traffic": traffic},
    }


def _revision(name: str) -> dict[str, Any]:
    image = (
        f"northamerica-northeast1-docker.pkg.dev/dev-fin-observatory/datacommons/dfo-ai@{DIGEST}"
    )
    return {"metadata": {"name": name}, "spec": {"containers": [{"image": image}]}}


@pytest.mark.parametrize(
    ("base_url", "expected"),
    [
        (
            "https://dfo-dev-ai-41292283861.northamerica-northeast1.run.app",
            ("dfo-dev-ai", "northamerica-northeast1", None),
        ),
        (
            "https://x1---dfo-dev-ai-41292283861.northamerica-northeast1.run.app",
            ("dfo-dev-ai", "northamerica-northeast1", "x1"),
        ),
    ],
)
def test_the_service_is_read_from_the_base_url(base_url: str, expected: tuple[Any, ...]) -> None:
    assert build.service_of(base_url) == expected


def test_a_base_url_of_another_form_is_refused() -> None:
    with pytest.raises(build.BuildUnknownError):
        build.service_of("https://dfo-dev-ai-zms5lj4zhq-nn.a.run.app")


def test_the_build_is_the_serving_revision_and_its_image_digest() -> None:
    service = _service(
        [{"revisionName": "dfo-dev-ai-00384-tts", "percent": 100, "latestRevision": True}]
    )
    found = build.build_of(
        service, {"dfo-dev-ai-00384-tts": _revision("dfo-dev-ai-00384-tts")}, tag=None
    )
    assert found == build.Build(revision="dfo-dev-ai-00384-tts", image_digest=DIGEST, commit=COMMIT)


def test_a_tagged_url_reads_its_tag_revision_and_names_no_commit_unless_latest() -> None:
    service = _service(
        [
            {"revisionName": "dfo-dev-ai-00384-tts", "percent": 100},
            {"revisionName": "dfo-dev-ai-00390-x1x", "percent": 0, "tag": "x1"},
        ]
    )
    found = build.build_of(
        service, {"dfo-dev-ai-00390-x1x": _revision("dfo-dev-ai-00390-x1x")}, tag="x1"
    )
    assert (found.revision, found.image_digest, found.commit) == (
        "dfo-dev-ai-00390-x1x",
        DIGEST,
        None,
    )


@pytest.mark.parametrize(
    "traffic",
    [
        [{"revisionName": "a", "percent": 50}, {"revisionName": "b", "percent": 50}],
        [{"revisionName": "a", "percent": 0}],
    ],
    ids=["split-traffic", "nothing-serving"],
)
def test_a_service_with_no_single_serving_revision_is_refused(
    traffic: list[dict[str, Any]],
) -> None:
    with pytest.raises(build.BuildUnknownError):
        build.build_of(_service(traffic), {"a": _revision("a"), "b": _revision("b")}, tag=None)


_BUILD = {"revision": "r1", "image_digest": DIGEST, "commit": COMMIT}


@pytest.mark.parametrize(
    ("stages", "refused"),
    [
        (
            [
                {"stage": "1", "build": _BUILD, "build_end": _BUILD},
                {"stage": "2", "build": _BUILD, "build_end": _BUILD},
            ],
            False,
        ),
        (
            [
                {"stage": "1", "build": _BUILD, "build_end": _BUILD},
                {
                    "stage": "2",
                    "build": {**_BUILD, "image_digest": "sha256:" + "8" * 64},
                    "build_end": None,
                },
            ],
            True,
        ),
        (
            [
                {
                    "stage": "1",
                    "build": _BUILD,
                    "build_end": {**_BUILD, "revision": "r2", "image_digest": "x"},
                },
                {"stage": "2", "build": _BUILD, "build_end": _BUILD},
            ],
            True,
        ),
        (
            [
                {"stage": "1", "build": None, "build_end": None},
                {"stage": "2", "build": _BUILD, "build_end": _BUILD},
            ],
            True,
        ),
    ],
    ids=["one-build", "another-build", "deployed-mid-stage", "no-build"],
)
def test_stages_on_more_than_one_build_are_refused(
    stages: list[dict[str, Any]], refused: bool
) -> None:
    records = [{**r, "stage": "1"} for r in _stage(wins=1, losses=0, ties=1)]
    records[0]["stage"] = "2"
    assert bool(decision.build_refusals({"stages": stages}, records)) is refused


def test_unequal_void_rates_are_refused() -> None:
    records = _stage(wins=0, losses=0, ties=20)
    records += [
        _record(f"t{i}", "plan", 1, False, attempt=0, void="ConnectError") for i in range(2)
    ]
    verdict = decision.decide_host(records)
    assert verdict.void_rates["plan"] == pytest.approx(2 / 22)
    assert any("void rates" in r for r in verdict.refusals)


def test_a_run_scored_as_main_and_no_harm_is_one_attempt_in_the_void_rate() -> None:
    records = _stage(wins=0, losses=0, ties=3)
    void = {"attempt": 0, "void": "ConnectError"}
    records += [_record("t0", "plan", 1, False, **void, set=s) for s in ("main", "no_harm")]
    assert decision.decide_host(records).void_rates["plan"] == pytest.approx(1 / 4)


def test_more_than_a_tenth_unscored_is_refused() -> None:
    records = _stage(wins=0, losses=0, ties=8)
    records += [_record("v", arm, 1, False, void="ConnectError") for arm in ("plan", "seven")]
    records += [
        _record("v", arm, 1, False, attempt=a, void="ConnectError")
        for arm in ("plan", "seven")
        for a in (2, 3)
    ]
    verdict = decision.decide_host(records)
    assert verdict.unscored == ["v"] and any("unscored" in r for r in verdict.refusals)


def test_the_no_harm_tripwire_fires_past_two_net_losses() -> None:
    records = _stage(wins=10, losses=0, ties=65)
    for i in range(3):
        records += [
            _record(f"h{i}", "plan", 1, False, set="no_harm"),
            _record(f"h{i}", "seven", 1, True, set="no_harm"),
        ]
        records += [
            _record(f"h{i}", arm, r, ok, set="no_harm")
            for arm, ok in (("plan", False), ("seven", True))
            for r in (2, 3)
        ]
    verdict = decision.decide_host(records)
    assert verdict.no_harm == {"wins": 0, "losses": 3, "tripped": True}
    assert verdict.n == 75 and not verdict.passed


def test_the_gain_is_reported_by_derived_steps() -> None:
    records = _stage(wins=2, losses=0, ties=2)
    for r in records:
        r["derived_steps"] = 3 if r["task"] == "w0" else 1
    assert decision.decide_host(records).strata == {
        "fewer than two derived steps": {"n": 3, "wins": 1, "losses": 0},
        "two or more derived steps": {"n": 1, "wins": 1, "losses": 0},
    }
    expressible = {r["task"] for r in records} - {"w0"}
    assert decision.decide_host(records, expressible=expressible).strata[
        "expressible in the public read form"
    ] == {"n": 3, "wins": 1, "losses": 0}


def test_stage_zero_stops_at_the_ceiling_and_halts_on_a_lopsided_aa() -> None:
    high = [_record(f"t{i}", "seven", r, i < 70) for i in range(75) for r in (1, 2)]
    assert decision.stage_zero(high).ceiling_stop  # 70 of 75 is 93%

    lopsided = [_record(f"t{i}", "seven", 1, i < 60) for i in range(75)]
    lopsided += [_record(f"t{i}", "seven", 2, i < 48) for i in range(75)]
    verdict = decision.stage_zero(lopsided)
    assert (verdict.discordant, verdict.halt) == (12, True)


@pytest.mark.parametrize(
    ("change", "refused"),
    [
        ({}, False),
        ({"day": "2026-12-06"}, False),
        ({"model_ids": ["m-2"]}, True),
        ({"thinking_level": "HIGH"}, True),
    ],
    ids=["same", "next-day", "other-model", "other-level"],
)
def test_stage_zero_refuses_runs_it_cannot_pool(change: dict[str, Any], refused: bool) -> None:
    records = [
        _record(f"t{i}", "seven", r, True, thinking_level="LOW") for i in range(4) for r in (1, 2)
    ]
    records[0].update(change)
    assert bool(decision.stage_zero(records).refusals) is refused


# --- schemas and adapters ------------------------------------------------------------


def test_defs_are_inlined_with_their_descriptions() -> None:
    raw = {
        "type": "object",
        "properties": {
            "reads": {"type": "array", "items": {"$ref": "#/$defs/Read"}, "description": "Reads."}
        },
        "$defs": {
            "Read": {
                "type": "object",
                "description": "One read.",
                "properties": {"spec": {"type": "string"}},
            }
        },
    }

    inlined = schema.inline_defs(raw)

    assert "$defs" not in json.dumps(inlined) and "$ref" not in json.dumps(inlined)
    assert inlined["properties"]["reads"]["items"]["description"] == "One read."


def test_a_recursive_def_is_refused() -> None:
    raw = {
        "$ref": "#/$defs/Node",
        "$defs": {"Node": {"properties": {"next": {"$ref": "#/$defs/Node"}}}},
    }
    with pytest.raises(ValueError, match="recursive"):
        schema.inline_defs(raw)


def test_gemini_records_the_model_each_request_resolved_to() -> None:
    usage: dict[str, Any] = {}
    response = SimpleNamespace(
        model_version="gemini-4-hydrogen-001",
        usage_metadata=SimpleNamespace(
            prompt_token_count=10,
            candidates_token_count=2,
            thoughts_token_count=5,
            cached_content_token_count=4,
            tool_use_prompt_token_count=None,
        ),
    )

    gemini.add_usage(usage, response, gemini.generation_config(system="s", tools=[]))
    gemini.add_usage(usage, response, gemini.generation_config(system="s", tools=[]))

    assert usage["model_versions"] == ["gemini-4-hydrogen-001", "gemini-4-hydrogen-001"]
    assert (
        usage["prompt_token_count"],
        usage["thoughts_token_count"],
        usage["model_requests"],
    ) == (20, 10, 2)


def test_gemini_records_the_thinking_level_each_request_sent() -> None:
    usage: dict[str, Any] = {}
    config = gemini.generation_config(system="s", tools=[])
    response = SimpleNamespace(model_version="gemini-4-hydrogen", usage_metadata=None)
    gemini.add_usage(usage, response, config)
    gemini.add_usage(usage, response, config)
    assert usage["thinking_levels"] == ["LOW", "LOW"]


def test_the_hosts_pin_their_models() -> None:
    assert gemini.DEFAULT_MODEL == "gemini-4-hydrogen"
    assert claude.DEFAULT_MODEL == "claude-sonnet-5-5"
    assert claude.THINKING_LEVEL == "default"


def test_gemini_thinks_at_low() -> None:
    config = gemini.generation_config(system="s", tools=[])
    assert config.thinking_config is not None
    assert config.thinking_config.thinking_level == gemini.types.ThinkingLevel.LOW
    assert gemini.THINKING_LEVEL == "LOW"


def test_gemini_declares_inlined_schemas() -> None:
    tool = {
        "name": "plan",
        "inputSchema": {
            "$ref": "#/$defs/P",
            "$defs": {"P": {"type": "object", "description": "d"}},
        },
    }
    (declaration,) = gemini.declarations([tool])
    assert declaration.parameters_json_schema == {"type": "object", "description": "d"}


def test_dev_endpoints_get_the_bearer_and_prod_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MCP_API_TOKEN", "t0k")
    endpoint = arm_endpoint("https://x1---dfo-dev-ai-1.northamerica-northeast1.run.app", "plan")

    assert endpoint.endswith("/mcp/x1/")
    assert auth_headers(endpoint) == {"Authorization": "Bearer t0k"}
    assert (
        claude.mcp_config(endpoint)["mcpServers"]["dfo"]["headers"]["Authorization"] == "Bearer t0k"
    )
    for production in ("https://developmentfinance.org", "https://mcp.developmentfinance.org"):
        with pytest.raises(EndpointRefusedError):
            arm_endpoint(production, "seven")


# --- case lists and cost -------------------------------------------------------------


def test_the_case_lists_hold_as_frozen() -> None:
    sets = cases.load_sets()
    no_harm = cases.load_no_harm()

    assert (len(sets.main), len(sets.dropped), len(sets.pilot)) == (75, 16, 5)
    assert set(sets.pilot) <= set(sets.dropped) and not set(sets.main) & set(sets.dropped)
    assert len(no_harm) == 22 and len({c["id"] for c in no_harm} & set(sets.main)) == 8
    assert not set(sets.pilot) & {c["id"] for c in no_harm}
    assert len(cases.run_list(sets, no_harm)) == 89


def test_a_hydrogen_run_is_priced_on_its_tokens() -> None:
    usage = {
        "prompt_token_count": 1_000_000,
        "cached_content_token_count": 600_000,
        "candidates_token_count": 100_000,
        "thoughts_token_count": 100_000,
    }

    assert cost.gemini_cost(usage, "gemini-4-hydrogen") == pytest.approx(
        0.4 * 1.50 + 0.6 * 0.075 + 0.2 * 7.50
    )


# --- the read-form check -------------------------------------------------------------


def test_clearing_a_reading_keeps_its_spec_and_drops_what_the_search_asked() -> None:
    reading = {
        "text": "ODA to Kenya",
        "status": "definite",
        "spec_id": "spec_" + "0" * 32,
        "asked_roles": ["recipient"],
        "requested_window_kind": "range",
        "window": {"start": 2015},
        "departures": [{"axis": "time"}],
        "skills": ["dac"],
    }

    name = "gross disbursements (official development assistance)"
    block = {"resolved": {"shape": {"label": name}, "trace": {"query_qualifiers": ["x"]}}}

    cleared = read_form.spec_only(reading, {reading["spec_id"]: block})

    assert cleared == {
        "text": name,
        "status": "definite",
        "spec_id": "spec_" + "0" * 32,
        "window": {"start": 2015},
        "skills": ["dac"],
    }
    assert read_form.spec_only(reading, {})["text"] is None
    assert set(read_form.reading_fields()) >= read_form.SEARCH_FIELDS


def _driver() -> ModuleType:
    spec = importlib.util.spec_from_file_location("x1_run", EVALS / "x1_host" / "run.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("void", "attempt", "scheduled"), [(None, 1, False), ("5xx", 1, True), ("5xx", 3, False)]
)
def test_a_resumed_stage_skips_a_no_harm_case_it_finished(
    void: str | None, attempt: int, scheduled: bool
) -> None:
    run = _driver()
    case = cases.Case("harm-only", "q", "no_harm", 0, no_harm=True)
    record = {"task": "harm-only", "arm": "seven", "rep": 1, "attempt": attempt, "void": void}
    args = SimpleNamespace(stage="0", reps="1", arm=["seven"], seed=7)
    assert bool(run._schedule(args, [case], [{**record, "set": "no_harm"}])) is scheduled


def test_a_stage_stopped_on_its_wall_limit_records_its_end_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _driver()
    served = build.Build(revision="r1", image_digest=DIGEST, commit=COMMIT)
    asked: list[str] = []

    async def run_case(*, case_id: str, **_: Any) -> CaseTrace:
        asked.append(case_id)
        return CaseTrace(
            case_id=case_id,
            host="claude",
            arm="seven",
            model="m",
            endpoint="e",
            question="q",
            stop_reason="answered",
            usage={"total_cost_usd": 0.1},
        )

    async def fetch_surface(_: str) -> Any:
        return SimpleNamespace(summary=dict, tools=[], instructions="")

    pilot = [cases.Case(f"t{i}", "q", "pilot", 0) for i in range(3)]
    monkeypatch.setattr(run.cases, "pilot_list", lambda _: pilot)
    monkeypatch.setattr(run.notes, "digests", lambda *_: {})
    monkeypatch.setattr(run, "deployed_build", lambda _: served)
    monkeypatch.setattr(run, "fetch_surface", fetch_surface)
    host = SimpleNamespace(DEFAULT_MODEL="m", THINKING_LEVEL=None, run_case=run_case)
    monkeypatch.setitem(run.HOSTS, "claude-deferred", host)
    monkeypatch.setattr(run, "_clock", lambda: 60.0 if asked else 0.0)

    argv = ["--host", "claude-deferred", "--stage", "pilot", "--arm", "seven"]
    argv += ["--out", str(tmp_path), "--notes", str(tmp_path), "--max-wall", "30"]
    assert asyncio.run(run.main(argv)) == 3

    assert len(asked) == 1
    (stage,) = json.loads((tmp_path / "manifest.json").read_text())["stages"]
    assert stage["build_end"] == stage["build"] == _BUILD


class _DownJev:
    """A Jev whose preflight finds it cannot answer."""

    async def preflight(self) -> None:
        raise judge.JudgeUnavailableError("Jev answered 503")


@pytest.mark.parametrize("refusal", ["the judge cannot answer", "held records, another scorer"])
def test_a_stage_the_judge_cannot_score_makes_no_host_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, refusal: str
) -> None:
    run = _driver()
    asked: list[str] = []

    async def run_case(*, case_id: str, **_: Any) -> CaseTrace:
        asked.append(case_id)
        raise AssertionError("no host call")

    figures = tmp_path / "key_figures.json"
    figures.write_text(json.dumps({"tasks": {"t1": key_figures.to_json([_usd(5.0)])}}))
    out = tmp_path / "run"
    if refusal == "held records, another scorer":
        # A finished task scored by an earlier judge; t1 is still to run.
        old = {"name": "judge", "code_sha256": "an earlier judge"}
        held = {**_seven_records([("t0", True)])[0], "stage": "0", "scorer": old}
        _write_records(out, [held])

    async def fetch_surface(_: str) -> Any:
        return SimpleNamespace(summary=dict, tools=[], instructions="")

    monkeypatch.setattr(run.cases, "run_list", lambda *_: [cases.Case("t1", "q", "main", 1)])
    monkeypatch.setattr(run.notes, "digests", lambda *_: {})
    monkeypatch.setattr(run, "deployed_build", lambda _: build.Build("r1", DIGEST, COMMIT))
    monkeypatch.setattr(run, "fetch_surface", fetch_surface)
    monkeypatch.setattr(
        run.judge,
        "connect",
        lambda _: _DownJev() if refusal == "the judge cannot answer" else _AnyNumberJev(),
    )
    host = SimpleNamespace(DEFAULT_MODEL="m", THINKING_LEVEL=None, run_case=run_case)
    monkeypatch.setitem(run.HOSTS, "claude-deferred", host)

    argv = ["--host", "claude-deferred", "--stage", "0", "--arm", "seven"]
    argv += ["--key-figures", str(figures), "--out", str(out), "--notes", str(tmp_path)]
    with pytest.raises(SystemExit):
        asyncio.run(run.main(argv))
    assert asked == []


class _FailingJev:
    """A Jev that answers its preflight and then fails every request."""

    async def preflight(self) -> None:
        return None

    async def ask(self, body: dict[str, Any]) -> dict[str, float]:
        raise judge.JudgeUnavailableError("Jev answered 503")


@pytest.mark.parametrize("runner", ["run", "studio"])
def test_a_run_that_ends_with_a_record_holding_no_verdict_exits_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, runner: str
) -> None:
    if runner == "studio":
        studio, argv, _ = _studio_main(tmp_path, monkeypatch)
        monkeypatch.setattr(studio.judge, "connect", lambda _: _FailingJev())
        sent: list[tuple[str, dict[str, Any]]] = []
        replies: list[list[Any] | Exception] = [_reply("It was 5.0."), _reply("It was 5.0.")]

        assert asyncio.run(studio.main(argv, segment=_scripted(replies, sent))) == 1
        assert "refused" in json.loads((tmp_path / "run" / "summary.json").read_text())
        return
    run = _driver()

    async def run_case(*, case_id: str, **_: Any) -> CaseTrace:
        return CaseTrace(
            case_id=case_id,
            host="claude",
            arm="seven",
            model="m",
            endpoint="e",
            question="q",
            stop_reason="answered",
            answer="It was 5.0.",
            usage={"total_cost_usd": 0.1},
        )

    async def fetch_surface(_: str) -> Any:
        return SimpleNamespace(summary=dict, tools=[], instructions="")

    figures = tmp_path / "key_figures.json"
    figures.write_text(json.dumps({"tasks": {"t1": key_figures.to_json([_usd(5.0)])}}))
    monkeypatch.setattr(run.cases, "run_list", lambda *_: [cases.Case("t1", "q", "main", 1)])
    monkeypatch.setattr(run.notes, "digests", lambda *_: {})
    monkeypatch.setattr(run, "deployed_build", lambda _: build.Build("r1", DIGEST, COMMIT))
    monkeypatch.setattr(run, "fetch_surface", fetch_surface)
    monkeypatch.setattr(run.judge, "connect", lambda _: _FailingJev())
    host = SimpleNamespace(DEFAULT_MODEL="m", THINKING_LEVEL=None, run_case=run_case)
    monkeypatch.setitem(run.HOSTS, "claude-deferred", host)
    argv = ["--host", "claude-deferred", "--stage", "0", "--arm", "seven"]
    argv += ["--key-figures", str(figures), "--out", str(tmp_path / "run")]
    argv += ["--notes", str(tmp_path)]

    assert asyncio.run(run.main(argv)) == 1
    (record,) = (json.loads(line) for line in (tmp_path / "run" / "records.jsonl").open())
    assert record["passed"] is None and record["rule_passed"] is True


# --- the Studio arm (`studio.py`) ----------------------------------------------------


def _studio() -> ModuleType:
    spec = importlib.util.spec_from_file_location("x1_studio", EVALS / "x1_host" / "studio.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Its dataclasses resolve their annotations through the module's entry.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_FRAME_FIXTURES = Path(__file__).resolve().parent / "wire_fixtures" / "studio"


def _frame(name: str, **changes: Any) -> Any:
    raw = json.loads((_FRAME_FIXTURES / f"{name}.json").read_text())
    return STUDIO_FRAME_ADAPTER.validate_python({**raw, **changes})


def _reply(text: str) -> list[Any]:
    return [
        STUDIO_FRAME_ADAPTER.validate_python({"event": "message.complete", "seq": 9, "text": text}),
        _frame("event-12-done"),
    ]


def _scripted(segments: list[list[Any] | Exception], sent: list[tuple[str, dict[str, Any]]]):
    """A Studio stream that answers each request with the next of `segments`,
    raising it when it is an error, and keeps each request in `sent`."""

    async def segment(path: str, body: dict[str, Any]):
        sent.append((path, body))
        frames = segments.pop(0)
        if isinstance(frames, Exception):
            raise frames
        for frame in frames:
            yield frame

    return segment


@pytest.mark.parametrize(
    "base_url",
    [
        "https://x1eval---dfo-dev-ai-41292283861.northamerica-northeast1.run.app",
        "https://dfo-prod-ai-41292283861.northamerica-northeast1.run.app",
        "http://dfo-dev-ai-41292283861.northamerica-northeast1.run.app",
        "https://dfo-dev-ai-99999999999.northamerica-northeast1.run.app",
        "https://dfo-dev-ai-41292283861.europe-west1.run.app",
        "https://developmentfinance.org",
        "http://localhost:8080",
    ],
)
def test_the_studio_arm_calls_the_plain_dev_service_alone(base_url: str) -> None:
    studio = _studio()
    assert studio.check_dev(target.DEV_BASE_URL + "/") == target.DEV_BASE_URL
    with pytest.raises(studio.HostRefusedError):
        studio.check_dev(base_url)


def test_the_studio_arm_records_each_pause_it_answered() -> None:
    studio = _studio()
    sent: list[tuple[str, dict[str, Any]]] = []
    elicitation = _frame("event-14-elicitation-questions")
    stream = _scripted(
        [[elicitation], [_frame("event-03-plan-proposed")], _reply("ODA was $3.3 billion.")], sent
    )

    turn = asyncio.run(studio.drive_turn(stream, "q", conversation_id="c1"))

    (asked,) = turn.elicitations
    first = elicitation.questions[0]
    chosen = next((o for o in first.options if o.recommended), first.options[0])
    assert asked["decision"] == "answer"
    assert asked["questions"][0]["chosen"] == chosen.label
    assert sent[1][1]["answers"][first.id] == {"kind": "option", "option_id": chosen.id}
    assert turn.approvals == [{"version": 1, "decision": "approve"}]
    assert sent[2][1]["decision"] == "approve"
    assert [path for path, _ in sent] == ["/api/studio/turn"] + ["/api/studio/interrupt"] * 2
    assert (turn.reply, turn.ending, turn.route) == ("ODA was $3.3 billion.", "done", "planner")


@pytest.mark.parametrize(
    ("first", "requests", "ending", "elicitations"),
    [
        # An error after the plan card ends the turn, as ask.py exits 1 on it.
        (["event-03-plan-proposed", "event-11-error"], 1, "error", 0),
        # Of two pauses in one segment, the last is answered.
        (["event-14-elicitation-questions", "event-03-plan-proposed"], 2, "done", 0),
        (["event-03-plan-proposed", "event-14-elicitation-questions"], 2, "done", 1),
    ],
)
def test_the_last_terminal_frame_of_a_segment_ends_it(
    first: list[str], requests: int, ending: str, elicitations: int
) -> None:
    studio = _studio()
    sent: list[tuple[str, dict[str, Any]]] = []
    frames = [_frame(name) for name in first]
    stream = _scripted([frames, _reply("Done.")], sent)

    turn = asyncio.run(studio.drive_turn(stream, "q", conversation_id="c1"))

    assert (len(sent), turn.ending, len(turn.elicitations)) == (requests, ending, elicitations)
    if requests == 2:
        assert sent[1][1]["interrupt_id"] == frames[-1].interrupt_id


def test_a_stream_closed_with_no_ending_is_void() -> None:
    studio = _studio()
    stream = _scripted([[_frame("event-02-message-complete")]], [])
    case = cases.Case("t", "q", "main", 1)

    turn, void, _, _, _ = asyncio.run(studio.run_task(stream, case))

    assert (turn, void) == (None, "stream closed")


@pytest.mark.parametrize(
    ("status", "void"),
    [(503, True), (500, True), (429, True), (408, True), (409, True), (422, False), (404, False)],
)
def test_a_studio_status_is_void_when_it_says_nothing_of_the_turn(status: int, void: bool) -> None:
    studio = _studio()
    assert (studio.void_reason(studio.StatusError(status, "x")) is not None) is void


def test_the_studio_arm_scores_the_cards_a_turn_drew() -> None:
    studio = _studio()
    card = {
        "payload": {
            "component": {
                "type": "line_chart",
                "title": {"text": "Aid to Kenya"},
                "series": [
                    {
                        "id": "s",
                        "label": "Kenya",
                        "unit": {"magnitude": "billions"},
                        "points": [{"period": "2023", "value": 3.26}],
                    }
                ],
            }
        },
        "fact_summary": {},
    }
    held = _figure(3_258_094_428)
    assert studio.card_pass(((held,),), [card])[0]
    assert not studio.card_pass(((_figure(5_334_406_079),),), [card])[0]
    assert not studio.card_pass(((held,),), [])[0]
    assert studio.card_pass(((_figure(3_258_094_428, period="2023"),),), [card])[0]
    assert not studio.card_pass(((_figure(3_258_094_428, period="2022"),),), [card])[0]


def test_a_stat_cards_change_stands_at_its_basis_span() -> None:
    studio = _studio()
    card = {
        "payload": {
            "component": {
                "type": "stat_card",
                "label": "Malaria grants to Ethiopia",
                "value": 441.9,
                "period": "2024",
                "unit": {"magnitude": "millions"},
                "change": {
                    "basis": ["2023", "2024"],
                    "derivation": "percent_change",
                    "value": 1.89,
                },
            }
        },
        "fact_summary": {},
    }

    assert studio.card_pass(((_figure(1.89, percent=True, period="2023/2024"),),), [card])[0]
    assert not studio.card_pass(((_figure(1.89, percent=True, period="2022/2024"),),), [card])[0]
    assert not studio.card_pass(((_figure(1.89, percent=True, period="2024"),),), [card])[0]


def test_figures_move_when_the_ask_groups_do() -> None:
    studio = _studio()
    old = {"question_asks_sha256": "a", "tasks": {"t": [{"step": "s", "values": [1.0]}]}}

    assert studio.figures_moved(old, old) == []
    assert studio.figures_moved(old, {**old, "question_asks_sha256": "b"}) == [
        "question_asks_sha256"
    ]


def test_a_v2_key_passes_the_runners_on_its_second_group() -> None:
    studio = _studio()
    stored = key_figures.key_to_json(
        ((_figure(9.9e9, period="2018/2023"),), (_figure(3_258_094_428, period="2023"),))
    )
    key = key_figures.key_from_json(json.loads(json.dumps(stored)))
    card = {
        "payload": {
            "component": {
                "type": "stat_card",
                "label": "Aid to Kenya",
                "value": 3.26,
                "period": "2023",
                "unit": {"magnitude": "billions"},
            }
        },
        "fact_summary": {},
    }
    turn = studio.Turn(ending="done", reply="Kenya received $3.26 billion in 2023.", cards=[card])

    record = studio.record_of(
        cases.Case("t", "q", "main", 1),
        key,
        attempt=1,
        turn=turn,
        void=None,
        failure=None,
        wall_s=1.0,
        conversation_id="c1",
        base_url=target.DEV_BASE_URL,
        expressible=True,
    )

    assert record["passed"] and record["card_passed"]
    assert record["matched"] == ["$3.26 billion"]
    trace = CaseTrace(
        case_id="t",
        host="gemini",
        arm="seven",
        model="m",
        endpoint="e",
        question="q",
        stop_reason="answered",
        answer=turn.reply,
    )
    ((_, passed, detail),) = _driver()._score(
        cases.Case("t", "q", "main", 1), trace, {"t": key}, {}
    )
    assert passed and detail["matched"] == ["$3.26 billion"]


def _studio_record(task: str, *, passed: bool, **extra: Any) -> dict[str, Any]:
    return {
        "task": task,
        "attempt": 1,
        "void": None,
        "passed": passed,
        "card_passed": passed,
        "derived_steps": 1,
        "expressible": True,
        "elicited": False,
        "route": "planner",
        "ending": "done",
        **extra,
    }


def _seven_records(
    outcomes: Sequence[tuple[str, bool]], key: Path | None = None
) -> list[dict[str, Any]]:
    """The seven arm's stage 1, rep 1 records, scored by this judge under `key`."""
    scorer = judge.identity(key_figures.file_sha256(key) if key else None)
    return [
        {"task": t, "arm": "seven", "rep": 1, "set": "main", "stage": "1", "attempt": 1}
        | {"void": None, "passed": p, "scorer": scorer}
        for t, p in outcomes
    ]


class _AnyNumberJev:
    """A Jev that places every candidate number where the question asks."""

    async def ask(self, body: dict[str, Any]) -> dict[str, float]:
        return dict.fromkeys(body["questions"], 0.9)

    async def preflight(self) -> None:
        return None


def _write_records(directory: Path, records: Sequence[dict[str, Any]]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))


def test_the_studio_summary_counts_wins_and_losses_against_the_seven_arm(tmp_path: Path) -> None:
    studio = _studio()
    seven = _seven_records((("a", True), ("b", False), ("c", True), ("d", False)))
    # Rep 2, the plan arm, a void attempt and a later stage are not the comparison.
    seven += [
        {**seven[0], "rep": 2, "passed": False},
        {**seven[1], "arm": "plan", "passed": True},
        {**seven[3], "attempt": 2, "void": "status 503", "passed": True},
        {**seven[2], "stage": "2", "attempt": 2, "passed": False},
    ]
    _write_records(tmp_path, seven)
    records = [
        _studio_record("a", passed=False),
        _studio_record("b", passed=True, elicited=True, card_passed=False),
        _studio_record("c", passed=True, route="direct"),
        _studio_record("d", passed=False, card_passed=True, derived_steps=2),
        _studio_record("d", passed=True, attempt=2, void="status 502"),
        # A task the seven arm holds no outcome for is no part of the comparison.
        _studio_record("e", passed=True),
    ]

    summary = studio.summarise(records, total=5, seven=studio._seven(tmp_path), aa_discordant=7)

    assert summary["passed"] == "3/5"
    versus = summary["versus_seven"]
    assert versus["per_task"] == {"a": "L", "b": "W", "c": "=", "d": "="}
    assert (versus["n"], versus["passed"], versus["seven_passed"]) == (4, 2, 2)
    assert (versus["wins"], versus["losses"]) == (1, 1)
    assert summary["no_elicitation"] == {
        "n": 3,
        "passed": 1,
        "seven_passed": 2,
        "wins": 0,
        "losses": 1,
    }
    assert summary["strata"]["two or more derived steps"]["n"] == 1
    assert summary["plan_vs_reply"]["plan_right_reply_wrong"] == ["d"]
    assert summary["plan_vs_reply"]["reply_right_plan_wrong"] == ["b"]
    assert summary["route"] == {"direct": {"n": 1, "passed": 1}, "planner": {"n": 4, "passed": 2}}


def _usd(value: float) -> Any:
    return dataclasses.replace(_figure(value), units=("usd",))


def _studio_main(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, seven: Sequence[str] = ("t1", "t2")
) -> tuple[ModuleType, list[str], Path]:
    """The Studio arm over tasks t1 and t2, its argv, and its key-figures file."""
    studio = _studio()
    tasks = [cases.Case(t, f"question {t}", "main", 1) for t in ("t1", "t2")]
    figures = tmp_path / "key_figures.json"
    figures.write_text(
        json.dumps({"tasks": {t.id: key_figures.to_json([_usd(5.0)]) for t in tasks}})
    )
    _write_records(tmp_path / "seven", _seven_records([(t, True) for t in seven], figures))
    monkeypatch.setattr(studio.cases, "run_list", lambda *_: tasks)
    monkeypatch.setattr(studio, "deployed_build", lambda _: build.Build("r1", DIGEST, COMMIT))
    monkeypatch.setattr(studio.judge, "connect", lambda _: _AnyNumberJev())
    monkeypatch.setenv("STUDIO_API_TOKEN", "t0k")
    argv = ["--key-figures", str(figures), "--out", str(tmp_path / "run")]
    argv += ["--versus", str(tmp_path / "seven"), "--aa", str(tmp_path / "aa")]
    return studio, argv, figures


def test_the_studio_arm_retries_a_void_turn_and_skips_finished_tasks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    studio, argv, _ = _studio_main(tmp_path, monkeypatch)
    # A run killed mid-write left a torn line; its task runs again.
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "records.jsonl").write_text('{"task": "t1", "atte')
    builds = iter([build.Build("r1", DIGEST, COMMIT)])
    monkeypatch.setattr(studio, "deployed_build", lambda _: next(builds))
    waits: list[float] = []

    async def sleep(seconds: float) -> None:
        waits.append(seconds)

    monkeypatch.setattr(studio, "_sleep", sleep)
    sent: list[tuple[str, dict[str, Any]]] = []
    segments: list[Any] = [
        studio.StatusError(503, "busy"),
        httpx2.ConnectError("refused"),
        _reply("It was 5.0."),
        studio.StatusError(429, "slow down"),
        [_frame("event-02-message-complete")],
        studio.StatusError(422, "refused"),
    ]

    assert asyncio.run(studio.main(argv, segment=_scripted(segments, sent))) == 0

    records = studio.read_records(tmp_path / "run")
    assert [(r["task"], r["attempt"], r["void"], r["passed"]) for r in records] == [
        ("t1", 1, "status 503", False),
        ("t1", 2, "transport: ConnectError", False),
        ("t1", 3, None, True),
        ("t2", 1, "status 429", False),
        ("t2", 2, "stream closed", False),
        ("t2", 3, None, False),
    ]
    assert waits == [10.0, 30.0, 10.0, 30.0]
    # The build at the end could not be read; the summary is written all the same.
    (entry,) = json.loads((tmp_path / "run" / "manifest.json").read_text())["runs"]
    assert entry["build_end"] is None and entry["build_end_error"]
    assert json.loads((tmp_path / "run" / "summary.json").read_text())["passed"] == "1/2"

    monkeypatch.setattr(studio, "deployed_build", lambda _: build.Build("r1", DIGEST, COMMIT))
    assert asyncio.run(studio.main(argv, segment=_scripted([], sent))) == 0
    assert len(studio.read_records(tmp_path / "run")) == 6
    assert asyncio.run(studio.main([*argv, "--only", "t1"], segment=_scripted([], sent))) == 0
    summary = json.loads((tmp_path / "run" / "summary.json").read_text())
    assert (summary["passed"], summary["scored"], summary["unscored"]) == ("1/1", 1, 0)


@pytest.mark.parametrize(
    "refusal",
    [
        "seven arm lacks a task",
        "other key figures",
        "another scorer",
        "the judge cannot answer",
    ],
)
def test_the_studio_arm_refuses_a_run_it_cannot_compare(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, refusal: str
) -> None:
    seven = ("t1",) if refusal == "seven arm lacks a task" else ("t1", "t2")
    studio, argv, figures = _studio_main(tmp_path, monkeypatch, seven=seven)
    sent: list[tuple[str, dict[str, Any]]] = []
    if refusal == "other key figures":
        asyncio.run(studio.main(argv, segment=_scripted([_reply("5.0"), _reply("5.0")], sent)))
        sent.clear()
        figures.write_text(figures.read_text().replace("5.0", "6.0"))
    if refusal == "another scorer":
        # t1 scored by this judge; then the judge changes, the versus set is rescored
        # under it, and t2 is still to run.
        asyncio.run(studio.main([*argv, "--only", "t1"], segment=_scripted([_reply("5.0")], sent)))
        sent.clear()
        later = {"name": "judge", "code_sha256": "a later judge"}
        monkeypatch.setattr(studio.judge, "identity", lambda _: later)
        rescored = [{**r, "scorer": later} for r in _seven_records([("t1", True), ("t2", True)])]
        _write_records(tmp_path / "seven", rescored)
    if refusal == "the judge cannot answer":
        monkeypatch.setattr(studio.judge, "connect", lambda _: _DownJev())

    with pytest.raises(SystemExit):
        asyncio.run(studio.main(argv, segment=_scripted([_reply("5.0")], sent)))
    assert sent == []


# --- rescoring a stored run (`score.py`) ---------------------------------------------


def _score_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("x1_score", EVALS / "x1_host" / "score.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _held_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[ModuleType, Path, Path]:
    """`score.py`, a stage directory holding one main record Jev left unscored with
    its trace, and the key figures file it was scored under."""
    score = _score_script()
    key = tmp_path / "key_figures.json"
    key.write_text(json.dumps({"tasks": {"t1": key_figures.to_json([_usd(5.0)])}}))
    run_dir = tmp_path / "run"
    (run_dir / "traces").mkdir(parents=True)
    (run_dir / "traces" / "t1.json").write_text(json.dumps({"answer": "It was 5.0."}))
    sha = key_figures.file_sha256(key)
    record = {"task": "t1", "set": "main", "arm": "seven", "rep": 1, "attempt": 1, "void": None}
    record |= {"passed": None, "rule_passed": True, "trace": "t1.json"}
    _write_records(run_dir, [record | {"scorer": judge.identity(sha)}])
    (run_dir / "manifest.json").write_text(json.dumps({"stages": [{"key_figures_sha256": sha}]}))
    monkeypatch.setattr(score, "_questions", lambda: {"t1": "q"})
    return score, run_dir, key


def test_a_rescore_written_elsewhere_can_be_filled_there(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    score, run_dir, key = _held_run(tmp_path, monkeypatch)
    out = tmp_path / "out"
    monkeypatch.setattr(score.judge, "connect", lambda _: _FailingJev())
    argv = ["--key-figures", str(key)]

    assert asyncio.run(score.main([str(run_dir), "--all", "--out", str(out), *argv])) == 1
    # `score.py OUT` reads each reply from the traces copied beside its records.
    monkeypatch.setattr(score.judge, "connect", lambda _: _AnyNumberJev())
    assert asyncio.run(score.main([str(out), *argv])) == 0
    (record,) = (json.loads(line) for line in (out / "records.jsonl").open())
    assert record["passed"] is True


@pytest.mark.parametrize("refusal", ["--out names the run directory", "no manifest"])
def test_a_rescore_that_cannot_place_its_records_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, refusal: str
) -> None:
    score, run_dir, key = _held_run(tmp_path, monkeypatch)
    argv = [str(run_dir), "--all", "--scorer", "rule", "--key-figures", str(key)]
    if refusal == "--out names the run directory":
        argv += ["--out", str(tmp_path / "run" / ".." / "run")]
    else:
        (run_dir / "manifest.json").unlink()

    def held() -> dict[str, bytes]:
        return {p.name: p.read_bytes() for p in run_dir.iterdir() if p.is_file()}

    before = held()
    with pytest.raises(SystemExit):
        asyncio.run(score.main(argv))
    assert held() == before


@pytest.mark.parametrize(
    ("rescored_under", "resumed_under"), [("new", "new"), ("new", "old"), ("old", "old")]
)
def test_a_studio_run_resumes_only_under_the_key_its_records_were_rescored_under(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rescored_under: str, resumed_under: str
) -> None:
    studio, argv, old = _studio_main(tmp_path, monkeypatch)
    sent: list[tuple[str, dict[str, Any]]] = []
    first = _scripted([_reply("5.0")], sent)
    assert asyncio.run(studio.main([*argv, "--only", "t1"], segment=first)) == 0
    new = tmp_path / "new_key_figures.json"
    new.write_text(old.read_text().replace("5.0", "6.0"))
    keys = {"old": old, "new": new}
    score = _score_script()
    monkeypatch.setattr(score, "_questions", lambda: {"t1": "question t1"})
    run_dir = tmp_path / "run"

    rescore = [str(run_dir), "--all", "--key-figures", str(keys[rescored_under])]
    assert asyncio.run(score.main(rescore)) == 0
    (t1,) = studio.read_records(run_dir)
    # Cards are not stored, so a card verdict under other key figures is dropped.
    assert (t1["card_passed"] is None) is (rescored_under != "old")
    seven = _seven_records([("t1", True), ("t2", True)], keys[resumed_under])
    _write_records(tmp_path / "seven", seven)
    resume = [str(keys[resumed_under]) if a == str(old) else a for a in argv]
    segment = _scripted([_reply("6.0")], sent)

    if rescored_under != resumed_under:
        with pytest.raises(SystemExit, match="scored by"):
            asyncio.run(studio.main(resume, segment=segment))
        assert len(sent) == 1
        return
    assert asyncio.run(studio.main(resume, segment=segment)) == 0
    assert len(sent) == 2
    plan_vs_reply = json.loads((run_dir / "summary.json").read_text())["plan_vs_reply"]
    assert ("refused" in plan_vs_reply) is (rescored_under != "old")
