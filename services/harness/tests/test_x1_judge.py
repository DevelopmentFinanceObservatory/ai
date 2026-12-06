"""The X1 judge scorer (`evals/x1_host/x1host/judge.py`): its candidates, its
requests replayed against recorded Jev answers, its failures, and the record
loader that keeps unscored or mixed-scorer records out of every count. No live Jev
call: the replay fixtures under `fixtures/x1_judge` hold hand-labelled replies and
Jev's answers keyed by the SHA-256 of each request, built against the committed key
(`evals/x1_host/cases/key_figures.json`).
"""

from __future__ import annotations

import asyncio
import dataclasses
import importlib
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import httpx2
import pytest

EVALS = Path(__file__).resolve().parents[3] / "evals"
sys.path.insert(0, str(EVALS / "x1_host"))

judge = importlib.import_module("x1host.judge")
key_figures = importlib.import_module("x1host.key_figures")
stored = importlib.import_module("x1host.records")


def _script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"x1_{name}", EVALS / "x1_host" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


score = _script("score")

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "x1_judge"
RECORD = "uv run --package harness python evals/x1_host/score.py --record-fixtures"


def _figure(*values: float, percent: bool = False, unit: str | None = None, **fields: Any) -> Any:
    fields.setdefault("units", (unit or ("percent" if percent else "usd"),) * len(values))
    return key_figures.KeyFigure(step="s", values=values, percent=percent, **fields)


KEY = "a" * 64


def _answers() -> dict[str, dict[str, float]]:
    return json.loads((FIXTURES / "answers.json").read_text())["answers"]


# --- replay --------------------------------------------------------------------------


def test_every_judge_request_has_a_recorded_answer() -> None:
    answers = _answers()
    missing = [
        reply["id"]
        for reply, _, sent in score.fixture_requests(FIXTURES)
        if sent.body is not None and judge.digest(sent.body) not in answers
    ]

    assert missing == [], (
        f"the judge's requests moved for {missing}: a prompt, candidate, model or key "
        f"change needs Jev's answers again; run `{RECORD}` with DFO_JEV_API_KEY set"
    )


def test_judge_verdicts_match_the_hand_labels() -> None:
    answers = _answers()
    wrong, unanswered = [], []
    for reply, key, sent in score.fixture_requests(FIXTURES):
        got = answers.get(judge.digest(sent.body), {}) if sent.body is not None else {}
        if sent.slots.keys() - got.keys():
            unanswered.append(reply["id"])
        elif judge.verdict(key, sent, got).passed is not reply["passes"]:
            wrong.append(reply["id"])

    assert (wrong, unanswered) == ([], [])


def test_a_threshold_noul_fails_and_any_group_passes() -> None:
    key = ((_figure(5.0e9), _figure(7.0e9)), (_figure(5.0e9),))
    sent = judge.request(key, "q", "It gave $5.0 billion in 2020 and $7.0 billion in 2021.")
    at = dict.fromkeys(sent.slots, judge.PASS_AT)
    above = dict.fromkeys(sent.slots, judge.PASS_AT + 0.01)
    second_fails = {q: (0.1 if q.startswith("g0f1") else 0.9) for q in sent.slots}

    assert not judge.verdict(key, sent, at).passed
    assert judge.verdict(key, sent, above).group == 0
    assert (
        judge.verdict(key, sent, second_fails).passed,
        judge.verdict(key, sent, second_fails).group,
    ) == (True, 1)


# --- candidates ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("figure", "reply", "read_as"),
    [
        (_figure(4.8e9), "Aid was $4.8 billion.", ["$4.8 billion"]),
        (_figure(114.449e9), "| 2022 | 54,252,461 | 114.45 |", ["114.45 billion"]),
        (_figure(2.439), "Guyana grew 243.9%.", ["243.9% (= 2.439)"]),
        (_figure(27.03, percent=True), "Health took 0.2703 of it.", ["0.2703 (= 27.03%)"]),
        (_figure(27.03, percent=True), "Health took $0.2703 of it.", []),
        (_figure(1.437e9), "It rose 1.4% in 2022.", []),
        # One number counts once per line, value and showing.
        (_figure(5.0e9), "$5.0 billion, again $5.0 billion", ["$5.0 billion"]),
        # Every candidate is asked about: there is no cap.
        (
            _figure(5.0e9),
            "\n".join(f"{y}: $5.0 billion" for y in range(2010, 2018)),
            ["$5.0 billion"] * 8,
        ),
    ],
)
def test_candidates_are_the_numbers_within_tolerance(
    figure: Any, reply: str, read_as: list[str]
) -> None:
    assert [c.read_as for c in judge.candidates(reply, figure)] == read_as


def test_a_candidate_is_quoted_on_its_line_with_its_period_and_member_asked() -> None:
    figure = _figure(
        5.0e9, members=("country/USA",), periods=("2015/2022",), open_period=True, unit="usd"
    )
    sent = judge.request(((figure,),), "q", "Top donors:\nThe US gave $5.0 billion.")
    (question,) = sent.body["questions"].values()

    assert question["instructions"]["candidate"] == {
        "line": "The US gave «$5.0 billion».",
        "read_as": "$5.0 billion US dollars",
    }
    asked = question["instructions"]["question"]
    assert "(line 2)" in asked and "the span 2015 to 2022 as a whole" in asked
    assert "the question names no period" in asked and "attributes it to United States" in asked


@pytest.mark.parametrize(
    ("series_start", "noted"),
    [
        ((), [True, True]),  # an alternative at a later year keeps the note off neither
        ((1,), [True, False]),  # a series' first-period value needs its own year
    ],
)
def test_the_no_period_note_skips_only_a_series_start(
    series_start: tuple[int, ...], noted: list[bool]
) -> None:
    figure = _figure(
        5.0e9, 7.0e9, periods=("2024", "2015"), open_period=True, series_start=series_start
    )
    sent = judge.request(((figure,),), "q", "It gave $5.0 billion and $7.0 billion.")

    asked = [q["instructions"]["question"] for q in sent.body["questions"].values()]
    assert ["the question names no period" in q for q in asked] == noted


def test_a_relative_change_is_glossed_with_the_number_read() -> None:
    # Each value is glossed in its own row's unit: the one met here is the second.
    figure = _figure(-0.02046, -0.0087, units=("usd_ratio", "relative_change"))
    sent = judge.request(((figure,),), "q", "Aid fell 0.87% in 2025.")

    (question,) = sent.body["questions"].values()
    read_as = question["instructions"]["candidate"]["read_as"]
    assert "0.0087 means 0.87%" in read_as and "0.02046" not in read_as


@pytest.mark.parametrize(
    "line",
    [
        "Context. " * 60 + "Aid reached $5.0 billion. " + "More. " * 40,
        # The reply's own guillemets, far from the number, are not the mark.
        "Le rapport « Aid » dit: " + "x" * 420 + " $5.0 billion",
    ],
)
def test_a_quote_from_a_long_line_keeps_its_mark(line: str) -> None:
    (candidate,) = judge.candidates(line, _figure(5.0e9))

    assert len(candidate.quote) == judge.QUOTE_CHARS
    assert "«$5.0 billion»" in candidate.quote
    assert candidate.quote.count("«") == candidate.quote.count("»") == 1


def test_a_reply_with_no_candidate_asks_nothing() -> None:
    sent = judge.request(((_figure(5.0e9),),), "q", "No figures here.")
    score_ = judge.verdict(((_figure(5.0e9),),), sent, {})

    assert sent.body is None and score_.no_candidate and not score_.passed


# --- failures ------------------------------------------------------------------------


def _jev(*responses: httpx2.Response | Exception) -> Any:
    queue = list(responses)

    def handler(_: httpx2.Request) -> httpx2.Response:
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    return judge.Jev(httpx2.AsyncClient(transport=httpx2.MockTransport(handler)), "k")


def _ok(answers: dict[str, Any]) -> httpx2.Response:
    return httpx2.Response(200, json={"answers": answers})


BODY = {"model": judge.JUDGE_MODEL, "state": {}, "questions": {"q": {}}}


@pytest.mark.parametrize(
    ("responses", "error"),
    [
        ([httpx2.Response(500)] * 3, judge.JudgeUnavailableError),
        ([httpx2.ConnectError("refused")] * 3, judge.JudgeUnavailableError),
        ([httpx2.Response(401)], judge.JudgeUnavailableError),
        ([_ok({})], judge.JudgeAnswerError),
        ([_ok({"q": {"type": "choice", "choice": "a"}})], judge.JudgeAnswerError),
        ([_ok({"q": {"type": "noul", "noul": 1.3}})], judge.JudgeAnswerError),
        ([httpx2.Response(200, text="<html>")], judge.JudgeAnswerError),
        ([httpx2.Response(529), _ok({"q": {"type": "noul", "noul": 0.7}})], None),
    ],
)
def test_jev_failures_raise_their_class(
    monkeypatch: pytest.MonkeyPatch, responses: list[Any], error: type[Exception] | None
) -> None:
    async def no_wait(_: float) -> None:
        return None

    monkeypatch.setattr(judge, "_sleep", no_wait)
    ask = _jev(*responses).ask(BODY)
    if error is None:
        assert asyncio.run(ask) == {"q": 0.7}
    else:
        with pytest.raises(error):
            asyncio.run(ask)


def test_no_key_refuses_to_connect() -> None:
    with pytest.raises(judge.JudgeUnavailableError, match="DFO_JEV_API_KEY"):
        judge.connect(httpx2.AsyncClient())


def test_a_jev_failure_records_a_null_verdict_beside_the_rule() -> None:
    record = {"task": "t", "set": "main", "passed": True, "matched": ["$5.0 billion"]}

    out = asyncio.run(
        judge.overlay(
            record,
            ((_figure(5.0e9),),),
            "q",
            "$5.0 billion",
            jev=_jev(httpx2.Response(401)),
            key_figures_sha256=KEY,
        )
    )

    assert out["passed"] is None and out["rule_passed"] is True and out["scoring_error"]
    assert out["scorer"] == judge.identity(KEY)


# --- the record loader ---------------------------------------------------------------


def _record(
    task: str, passed: bool | None, scorer: dict[str, Any] | None = None, **extra: Any
) -> dict[str, Any]:
    return (
        {"task": task, "set": "main", "void": None, "passed": passed}
        | ({"scorer": scorer} if scorer else {})
        | extra
    )


JUDGE = judge.identity(KEY)
OTHER = {**JUDGE, "prompt_sha256": "0" * 64}


@pytest.mark.parametrize(
    ("records", "refused"),
    [
        ([_record("a", True), _record("b", False)], False),
        ([_record("a", True, JUDGE), _record("b", None, JUDGE)], True),
        ([_record("a", True, JUDGE), _record("b", True, OTHER)], True),
        ([_record("a", True, JUDGE), _record("b", True)], True),
        # The same judge under two key figures files.
        ([_record("a", True, JUDGE), _record("b", True, judge.identity("b" * 64))], True),
        # A no-harm record is scored by the rule beside judged main records.
        (
            [
                _record("a", True, JUDGE),
                _record("a", True, judge.rule_identity(KEY), set="no_harm"),
            ],
            False,
        ),
    ],
)
def test_the_loader_refuses_null_verdicts_and_mixed_scorers(
    records: list[dict[str, Any]], refused: bool
) -> None:
    assert bool(stored.refusals(records)) is refused


def test_sets_from_other_scorers_are_not_compared() -> None:
    mine = [_record("a", True, JUDGE)]

    stored.same_scorer(mine, [_record("a", False, JUDGE)], theirs_name="versus")
    with pytest.raises(stored.RecordsRefusedError, match="rescore"):
        stored.same_scorer(mine, [_record("a", False)], theirs_name="versus")


def test_stage_two_refuses_to_pick_tasks_from_an_unscored_rep_one() -> None:
    run = _script("run")
    records = [
        _record("t", None, JUDGE, arm="plan", rep=1, attempt=1),
        _record("t", True, JUDGE, arm="seven", rep=1, attempt=1),
    ]
    args = SimpleNamespace(stage="2", reps="1", arm=["seven", "plan"], seed=7)

    with pytest.raises(SystemExit, match="no verdict"):
        run._schedule(args, [], records)


def test_the_disagreement_report_counts_both_ways_and_no_candidate(tmp_path: Path) -> None:
    def judged(passed: bool, rule: bool, *, none: bool = False) -> dict[str, Any]:
        verdict = {"passed": passed, "group": 0, "no_candidate": none, "figures": []}
        return _record("t", passed, JUDGE, rule_passed=rule, judge=verdict, arm="seven", attempt=1)

    records = [
        judged(True, True),
        judged(True, False),
        judged(False, True),
        judged(False, False, none=True),
    ]
    records.append({**judged(True, False), "void": "status 503"})

    agreement = stored.write_disagreements(records, tmp_path)

    assert agreement == {
        "agree": 2,
        "of": 4,
        "judge_only_pass": 1,
        "rule_only_pass": 1,
        "no_candidate": 1,
    }
    assert len((tmp_path / stored.DISAGREEMENTS).read_text().splitlines()) == 2


def test_a_key_figure_keeps_its_unit_and_open_period_through_json() -> None:
    figure = dataclasses.replace(
        _figure(5.0, 6.0, periods=("2022", "2015")), open_period=True, series_start=(1,)
    )

    assert key_figures.from_json(key_figures.to_json([figure])) == [figure]


def test_a_figure_with_no_unit_is_refused_not_guessed() -> None:
    (unitless,) = key_figures.from_json([{"step": "s", "values": [5.0e9], "percent": False}])
    key = ((unitless,),)

    assert unitless.unit(0) is None
    usd = dataclasses.replace(unitless, units=("usd",))
    assert judge.unitless({"t": key, "u": ((usd,),)}) == ["t"]
    with pytest.raises(judge.JudgeKeyError):
        judge.request(key, "q", "It gave $5.0 billion.")


@pytest.mark.parametrize(("either_end", "unit"), [(True, "CurrencyUSD"), (False, "Percent")])
def test_a_key_figure_takes_its_tables_unit_and_whether_the_question_names_a_period(
    either_end: bool, unit: str
) -> None:
    rows = [("2015", 1.0), ("2022", 3.0)]
    table = {
        "step": "total",
        "columns": ["stat_var", "time_period", "unit"],
        "rows": [{"key": ["sv", period, unit], "value": value} for period, value in rows],
    }
    if either_end:
        # A first row in another unit: each value takes the unit of its own row.
        ratio = "ComposedUnit(numerator='CurrencyUSD', denominator='USDollar')"
        table["rows"].insert(0, {"key": ["sv", "2010", ratio], "value": 0.5})
    payload = {
        "evidence_requirements": [{"kind": "aggregate", "id": "total"}],
        "answered": [{"ask": 0, "outputs": ["total"]}],
    }
    reference = {
        "task_id": "t",
        "references": [{"label": "reference", "result": {"tables": [table]}}],
    }

    figures = key_figures.extract({"reference": payload}, reference, either_end=either_end)

    if either_end:
        (figure,) = figures
        assert figure.periods == ("2022", "2010") and figure.series_start == (1,)
        assert figure.units == ("usd", "usd_ratio") and figure.open_period
    else:
        assert [(f.units, f.open_period) for f in figures] == [(("percent",), False)] * 2
