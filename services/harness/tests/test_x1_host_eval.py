"""CI's share of the X1 host eval (`evals/x1_host`): how a host's reply is scored,
which runs are void, how a host's decision is reached, and what the adapters send
and record. No model, no network.

`evals/` sits outside the workspace, so the eval's package is put on the path.
"""

from __future__ import annotations

import asyncio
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

import pytest

EVALS = Path(__file__).resolve().parents[3] / "evals"
sys.path.insert(0, str(EVALS / "x1_host"))


def _module(name: str) -> ModuleType:
    return importlib.import_module(f"x1host.{name}")


cases = _module("cases")
cost = _module("cost")
decision = _module("decision")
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


def _figure(value: float, *alternatives: float, percent: bool = False, member: str | None = None):
    return key_figures.KeyFigure(
        step="s",
        values=(value, *alternatives),
        percent=percent,
        members=(member,) if member else (),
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
        ("Health took 0.27 of the total.", False),
    ],
)
def test_a_percentage_target_needs_a_percentage(answer: str, matched: bool) -> None:
    assert (scoring.match_figure(_figure(27.029, percent=True), answer) is not None) is matched


def test_an_amount_target_ignores_the_percent_rule() -> None:
    assert scoring.match_figure(_figure(1.437e9), "the US gave $1.44 billion") is not None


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
