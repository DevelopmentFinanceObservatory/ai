"""The X1 convention alternatives (`evals/x1_host/x1host/conventions.py`): how each
axis's other reading is derived from a task's reference payload and the reads its
run made, how an alternative is checked before and after it runs, and the gate
`build_key_figures.py` holds the labels to. Real task files and real spec blocks
from the planner_entry recordings; the flow compile is a stand-in. No network.
"""

from __future__ import annotations

import copy
import importlib
import json
import shutil
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from planner.plan import AggregateRequirement

EVALS = Path(__file__).resolve().parents[3] / "evals"
sys.path.insert(0, str(EVALS / "x1_host"))

rule = importlib.import_module("x1host.conventions")
cases = importlib.import_module("x1host.cases")
key_figures = importlib.import_module("x1host.key_figures")
build_key_figures = importlib.import_module("build_key_figures")

TASKS = EVALS / "planner_entry" / "tasks"
RECORDINGS = EVALS / "planner_entry" / "recordings"
REFERENCES = EVALS / "planner_entry" / "reference_results"
# Uganda's reference results on dev, cut to three donors.
KEY_REFERENCES = Path(__file__).parent / "fixtures" / "x1_key" / "reference_results"


def _payload(task_id: str) -> dict[str, Any]:
    return json.loads((TASKS / f"{task_id}.json").read_text())["reference_payload"]


def _block(task_id: str, call: int, part: int) -> dict[str, Any]:
    recording = json.loads((RECORDINGS / f"{task_id}.json").read_text())
    return recording["searches"][call]["envelope"]["parts"][part]["spec"]


def _read(requirement: str, block: dict[str, Any], **unit: Any) -> Any:
    spec_id = block.get("spec_id") or block["definition"]["spec_id"]
    scope = rule.scope_of(block)
    return rule.Read(
        requirement=requirement,
        spec_id=spec_id,
        block=block,
        base_spec_id=None if scope is None else scope.base.spec_id,
        options={} if scope is None else {c.axis: c.active for c in scope.choices},
        **unit,
    )


def _windows(payload: dict[str, Any]) -> dict[str, tuple[int | None, int | None]]:
    windows = {}
    for r in payload["evidence_requirements"]:
        if r.get("period"):
            windows[r["id"]] = (r["period"].get("start"), r["period"].get("end"))
        elif r.get("window_end") is not None:
            windows[r["id"]] = (r.get("window_start"), r["window_end"])
    return windows


# --- labels --------------------------------------------------------------------------


def test_the_reading_table_holds_the_years_tasks() -> None:
    years = {task for task, axes in cases.load_sets().main.items() if "years" in axes}
    assert set(rule.YEAR_READINGS) == years


def test_a_task_open_on_k_axes_gets_every_combination() -> None:
    for task_id, axes in cases.load_sets().main.items():
        labels = rule.expected_labels(task_id, axes)
        assert len(labels) == len(set(labels))
        assert all(label.startswith("convention ") for label in labels)
        if task_id != "rank-top-donors-guatemala-since-2020":
            assert len(labels) == 2 ** len(axes) - 1
    assert rule.expected_labels("aggregate-total-oda-kenya", ["price", "flow"]) == [
        "convention price",
        "convention flow",
        "convention price+flow",
    ]


def test_the_since_task_carries_since_end_and_both() -> None:
    assert rule.expected_labels("rank-top-donors-guatemala-since-2020", ["years"]) == [
        "convention years-since",
        "convention years-end",
        "convention years-since+years-end",
    ]


def test_more_than_four_values_is_refused() -> None:
    with pytest.raises(ValueError, match="more than 4"):
        rule.expected_labels("aggregate-total-oda-kenya", ["price", "flow", "years"])


# --- years ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("task_id", "label", "windows"),
    [
        ("aggregate-cumulative-debt-flows-china-kenya", "years", {"net_flows": (2021, 2025)}),
        (
            "aggregate-total-education-oda-kenya-all-providers",
            "years",
            {"education": (1990, 2025)},
        ),
        (
            "aggregate-total-education-oda-kenya-coverage-brief",
            "years",
            {"education": (1990, 2025)},
        ),
        (
            "quotient-external-debt-gdp-kenya-nigeria",
            "years",
            {"debt": (1970, 2025), "gdp": (1960, 2025)},
        ),
        (
            "quotient-gdp-per-person-guatemala",
            "years",
            {"gdp": (1960, 2025), "population": (1960, 2025)},
        ),
        (
            "rank-top-donors-guatemala-since-2020",
            "years-since",
            {"oda": (2021, 2024), "top_donors": (2021, 2024)},
        ),
        (
            "rank-top-donors-guatemala-since-2020",
            "years-end",
            {"oda": (2020, 2025), "top_donors": (2020, 2025)},
        ),
        (
            "rank-top-donors-guatemala-since-2020",
            "years-since+years-end",
            {"oda": (2021, 2025), "top_donors": (2021, 2025)},
        ),
        (
            "rank-top-donors-guatemala",
            "years",
            {"oda": (1960, 2025), "top_donors": (2025, 2025)},
        ),
        (
            "rank-top-donors-malawi-latest-year-and-series",
            "years",
            {"oda": (1960, 2025), "top_donors": (2025, 2025)},
        ),
        ("rank-top-donors-malawi", "years", {"oda": (1960, 2025), "top_donors": (2025, 2025)}),
        (
            "sum-bilateral-plus-imputed-france-guatemala",
            "years",
            {"bilateral": (2010, 2025), "imputed": (2010, 2025)},
        ),
    ],
)
def test_years_flip_to_the_newest_held_period(
    task_id: str, label: str, windows: dict[str, tuple[int, int]]
) -> None:
    payload = _payload(task_id)
    alt = rule.derive(
        f"convention {label}", payload, [], kind=rule.YEAR_READINGS[task_id], a=2024, n=2025
    )
    assert {k: v for k, v in _windows(alt.payload).items() if k in windows} == windows
    assert rule.owned_faults(payload, alt) == []


def test_a_year_decision_moves_to_the_option_naming_n() -> None:
    payload = _payload("rank-top-donors-malawi")
    alt = rule.derive("convention years", payload, [], kind=rule.YearKind.LATEST, a=2024, n=2025)
    (ranked,) = [d for d in alt.payload["decisions"] if d["slot"] == "ranked_year"]
    assert ranked["chosen"].startswith("2025,")
    assert alt.end == 2025


def test_data_ending_at_a_gives_no_end_flip_but_keeps_since() -> None:
    payload = _payload("rank-top-donors-guatemala-since-2020")
    for label in ("convention years-end", "convention years-since+years-end"):
        with pytest.raises(rule.NoAlternativeError, match="ends at 2024"):
            rule.derive(label, payload, [], kind=rule.YearKind.SINCE, a=2024, n=2024)
    since = rule.derive(
        "convention years-since", payload, [], kind=rule.YearKind.SINCE, a=2024, n=2024
    )
    assert _windows(since.payload)["oda"] == (2021, 2024)


def test_n_is_the_newest_period_every_block_holds() -> None:
    malawi = _block("rank-top-donors-malawi", 0, 0)
    since = _block("rank-top-donors-guatemala-since-2020", 0, 0)
    assert rule.newest_period([malawi]) == 2024
    later = copy.deepcopy(malawi)
    later["resolved"]["download"]["window"]["end_year"] = 2025
    assert rule.newest_period([later]) == 2025
    assert rule.newest_period([later, since]) == 2024
    assert rule.newest_period([{"resolved": {}}]) is None
    closed = copy.deepcopy(later)
    closed["definition"]["identity"]["requested_window"] = {
        "kind": "range",
        "start_year": 1960,
        "end_year": 2025,
    }
    assert rule.newest_period([closed]) is None


def test_a_is_the_last_period_of_the_answered_tables() -> None:
    stored = json.loads((REFERENCES / "rank-top-donors-malawi.json").read_text())
    result = stored["references"][0]["result"]
    payload = _payload("rank-top-donors-malawi")
    assert rule.last_period(payload, result) == 2024
    table = result["tables"][0]
    at = table["columns"].index("time_period")
    rows = [
        {**row, "key": [*row["key"][:at], "2020/2023", *row["key"][at + 1 :]]}
        for row in table["rows"]
    ]
    assert rule.last_period(payload, {"tables": [{**table, "rows": rows}]}) == 2023


# --- price ---------------------------------------------------------------------------


def test_a_constant_reference_flips_to_current_and_drops_its_unit_decision() -> None:
    payload = _payload("growth-dac-countries-cut-oda-2020-2024")
    block = _block("growth-dac-countries-cut-oda-2020-2024", 1, 0)
    read = _read("oda_constant", block, currency="USD", prices="constant", base_year=2024)
    alt = rule.derive("convention price", payload, [read])
    (oda,) = [r for r in alt.payload["evidence_requirements"] if r["id"] == "oda_constant"]
    assert oda["unit"] == {"currency": "USD", "prices": "current"}
    assert "decision_ids" not in oda
    assert alt.payload["decisions"] == []
    assert rule.owned_faults(payload, alt) == []


def test_a_current_unit_route_read_flips_to_constant_at_its_default_base_year() -> None:
    payload = _payload("rank-top-donors-malawi")
    read = _read("oda", _block("rank-top-donors-malawi", 0, 0), currency="USD", prices="current")
    alt = rule.derive("convention price", payload, [read])
    (oda,) = [r for r in alt.payload["evidence_requirements"] if r["id"] == "oda"]
    assert oda["unit"] == {"currency": "USD", "prices": "constant", "base_year": 2024}
    assert alt.unit == oda["unit"]


def test_a_population_read_is_left_alone() -> None:
    task = "quotient-oda-per-person-ethiopia"
    payload = _payload(task)
    oda = _read("oda", _block(task, 0, 0), currency="USD", prices="current")
    population = _read("population", _block(task, 0, 1))
    alt = rule.derive("convention price", payload, [oda, population])
    by_id = {r["id"]: r for r in alt.payload["evidence_requirements"]}
    assert by_id["population"] == next(
        r for r in payload["evidence_requirements"] if r["id"] == "population"
    )
    assert by_id["oda"]["unit"]["prices"] == "constant"


def test_money_reads_on_two_bases_have_no_price_alternative() -> None:
    task = "quotient-gdp-per-person-guatemala"
    block = _block(task, 0, 0)
    reads = [
        _read("gdp", block, currency="USD", prices="current"),
        _read("population", block, currency="USD", prices="constant", base_year=2015),
    ]
    with pytest.raises(rule.NoAlternativeError, match="hold prices"):
        rule.derive("convention price", _payload(task), reads)


# --- flow ----------------------------------------------------------------------------


def _compiled(switch: Any, block: dict[str, Any]) -> Any:
    """The stand-in compile: the block with its active option switched, under a new id."""
    switched = copy.deepcopy(block)
    for choice in switched["resolved"]["scope_choices"]["choices"]:
        if choice["axis"] == switch.axis:
            choice["active"] = switch.option
    return rule.Compiled(spec_id="spec_" + "f" * 32, block=switched)


def test_gross_switches_to_net_and_names_the_provider_left_out() -> None:
    task = "rank-dac-humanitarian-2023"
    read = _read("humanitarian_aid", _block(task, 0, 0))
    (switch,) = rule.flow_switches([read])
    assert (switch.axis, switch.option) == ("measure_basis", "measure_basis:net")
    assert switch.left_out == "provider:inclusive"
    payload = _payload(task)
    alt = rule.derive(
        "convention flow",
        payload,
        [read],
        switches=[switch],
        compiled={read.spec_id: _compiled(switch, read.block)},
    )
    (aid,) = [r for r in alt.payload["evidence_requirements"] if r["id"] == "humanitarian_aid"]
    assert aid["source_spec_id"] == "spec_" + "f" * 32
    assert "scope_options" not in aid
    assert rule.owned_faults(payload, alt) == []


def test_grant_equivalent_switches_to_net() -> None:
    read = _read("france", _block("share-france-of-dac-total-oda-2022", 0, 0))
    (switch,) = rule.flow_switches([read])
    assert (switch.option, switch.left_out) == ("measure_basis:net", "measure_basis:gross")


def test_a_read_with_its_basis_stated_switches_provider() -> None:
    task = "share-us-of-kenya-oda-scoped-pin"
    block = _block(task, 0, 0)
    for choice in block["resolved"]["scope_choices"]["choices"]:
        if choice["axis"] == "measure_basis":
            choice["provenance"] = "explicit"
    read = _read("united_states", block)
    (switch,) = rule.flow_switches([read])
    assert (switch.axis, switch.option) == ("provider", "provider:inclusive")
    payload = _payload(task)
    alt = rule.derive(
        "convention flow",
        payload,
        [read],
        switches=[switch],
        compiled={read.spec_id: _compiled(switch, block)},
    )
    (us,) = [r for r in alt.payload["evidence_requirements"] if r["id"] == "united_states"]
    assert us["scope_options"] == ["provider:inclusive"]
    assert rule.owned_faults(payload, alt) == []


def test_commitments_have_no_flow_alternative() -> None:
    block = _block("rank-dac-humanitarian-2023", 0, 0)
    for choice in block["resolved"]["scope_choices"]["choices"]:
        if choice["axis"] == "measure_basis":
            choice["active"] = "measure_basis:commitments"
    with pytest.raises(rule.NoAlternativeError, match="no other reading"):
        rule.flow_switches([_read("humanitarian_aid", block)])


def test_price_and_flow_combine_over_the_compiled_block() -> None:
    task = "rank-dac-humanitarian-2023"
    read = _read("humanitarian_aid", _block(task, 0, 0), currency="USD", prices="current")
    (switch,) = rule.flow_switches([read])
    payload = _payload(task)
    alt = rule.derive(
        "convention price+flow",
        payload,
        [read],
        switches=[switch],
        compiled={read.spec_id: _compiled(switch, read.block)},
    )
    (aid,) = [r for r in alt.payload["evidence_requirements"] if r["id"] == "humanitarian_aid"]
    assert aid["source_spec_id"] == "spec_" + "f" * 32
    assert aid["unit"]["prices"] == "constant"
    assert rule.owned_faults(payload, alt) == []
    assert rule.owned_faults(payload, replace(alt, label="convention price")) != []


# --- checks --------------------------------------------------------------------------


def test_an_alternative_moving_a_field_its_label_does_not_own_is_refused() -> None:
    payload = _payload("rank-top-donors-malawi")
    read = _read("oda", _block("rank-top-donors-malawi", 0, 0), currency="USD", prices="current")
    alt = rule.derive("convention price", payload, [read])
    alt.payload["evidence_requirements"][0]["period"]["end"] = 2025
    assert rule.owned_faults(payload, alt) == ["convention price: moves oda.period"]


def test_an_alternative_equal_to_the_reference_is_refused() -> None:
    payload = _payload("rank-top-donors-malawi")
    alt = rule.Alternative("convention price", copy.deepcopy(payload))
    assert rule.owned_faults(payload, alt) == ["convention price: identical to the reference"]


def _malawi_run() -> tuple[dict[str, Any], dict[str, Any]]:
    stored = json.loads((REFERENCES / "rank-top-donors-malawi.json").read_text())
    return _payload("rank-top-donors-malawi"), stored["references"][0]["result"]


def test_figures_that_move_place_fail_the_run() -> None:
    payload, result = _malawi_run()
    shape = rule.figure_shape(payload, result)
    assert shape == [("top_donors", False, True)]
    read = _read("oda", _block("rank-top-donors-malawi", 0, 0), currency="USD", prices="current")
    alt = rule.derive("convention years", payload, [], kind=rule.YearKind.LATEST, a=2024, n=2025)
    emptied = {**result, "tables": [{**result["tables"][0], "rows": []}]}
    faults = rule.run_faults(
        alt,
        {"oda": read},
        {"oda": read},
        reference_shape=shape,
        shape=rule.figure_shape(alt.payload, emptied),
        last=2025,
    )
    assert faults == ["convention years: figures sit at [], not [('top_donors', False, True)]"]
    assert (
        rule.run_faults(
            alt, {"oda": read}, {"oda": read}, reference_shape=shape, shape=shape, last=2025
        )
        == []
    )


def test_an_end_flip_short_of_n_fails_the_run() -> None:
    payload, result = _malawi_run()
    shape = rule.figure_shape(payload, result)
    alt = rule.derive("convention years", payload, [], kind=rule.YearKind.LATEST, a=2024, n=2025)
    faults = rule.run_faults(alt, {}, {}, reference_shape=shape, shape=shape, last=2024)
    assert faults == ["convention years: the answer ends at 2024, not 2025"]


def test_a_price_flip_must_reach_the_intended_unit_and_leave_the_options() -> None:
    block = _block("rank-dac-humanitarian-2023", 0, 0)
    ref = _read("humanitarian_aid", block, currency="USD", prices="current", measure_key="m")
    alt = rule.Alternative(
        "convention price", {}, unit={"currency": "USD", "prices": "constant", "base_year": 2024}
    )
    good = replace(ref, prices="constant", base_year=2024)
    assert (
        rule.run_faults(alt, {"a": ref}, {"a": good}, reference_shape=[], shape=[], last=None) == []
    )
    still_current = rule.run_faults(
        alt, {"a": ref}, {"a": ref}, reference_shape=[], shape=[], last=None
    )
    assert len(still_current) == 1 and "reads" in still_current[0]
    netted = replace(good, options={**ref.options, "measure_basis": "measure_basis:net"})
    moved = rule.run_faults(alt, {"a": ref}, {"a": netted}, reference_shape=[], shape=[], last=None)
    assert len(moved) == 1 and "holds" in moved[0]


# --- the gate ------------------------------------------------------------------------


def _set(tmp_path: Path, task_id: str, references: Path = REFERENCES) -> Path:
    (tmp_path / "reference_results").mkdir()
    shutil.copy(references / f"{task_id}.json", tmp_path / "reference_results")
    return tmp_path


def _convention(recordings: Path, task_id: str, label: str, factor: float) -> None:
    """Store `label` for `task_id` with the reference's result scaled by `factor`."""
    stored = json.loads((recordings / "reference_results" / f"{task_id}.json").read_text())
    reference = stored["references"][0]
    table = reference["result"]["tables"][0]
    rows = [{**row, "value": row["value"] * factor} for row in table["rows"]]
    result = {**reference["result"], "tables": [{**table, "rows": rows}]}
    conventions = recordings / "conventions"
    conventions.mkdir(exist_ok=True)
    path = conventions / f"{task_id}.json"
    held = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps({**held, label: _payload(task_id)}))
    results = recordings / "convention_results"
    results.mkdir(exist_ok=True)
    out = results / f"{task_id}.json"
    body = json.loads(out.read_text()) if out.exists() else {**stored, "references": []}
    body["references"].append({**reference, "label": label, "result": result})
    out.write_text(json.dumps(body))


def test_a_missing_label_faults_the_task_unless_waived(tmp_path: Path) -> None:
    task = "rank-top-donors-malawi"
    recordings = _set(tmp_path, task)
    _, faults = build_key_figures.task_figures(task, ["years"], recordings, {})
    assert faults == [f"{task}: no 'convention years'"]
    waived = {task: {"convention years": "dev holds no year past 2024"}}
    assert build_key_figures.task_figures(task, ["years"], recordings, waived)[1] == []
    blank = {task: {"convention years": " "}}
    assert build_key_figures.task_figures(task, ["years"], recordings, blank)[1] != []


def test_convention_results_give_alternative_values(tmp_path: Path) -> None:
    task = "rank-top-donors-malawi"
    recordings = _set(tmp_path, task)
    _convention(recordings, task, "convention years", 2.0)
    figures, faults = build_key_figures.task_figures(task, ["years"], recordings, {})
    assert faults == []
    assert figures is not None
    (figure,) = figures
    assert len(figure.values) == 2
    assert figure.values[1] == 2 * figure.values[0]


def test_a_figure_over_four_values_faults_the_task_unless_waived(tmp_path: Path) -> None:
    task = "rank-top-donors-malawi"
    recordings = _set(tmp_path, task)
    for factor in (2.0, 3.0, 4.0, 5.0):
        _convention(recordings, task, f"convention years {factor}", factor)
    _convention(recordings, task, "convention years", 6.0)
    _, faults = build_key_figures.task_figures(task, ["years"], recordings, {})
    assert faults == [f"{task}: figure 0 (top_donors) holds 6 values"]
    waived = {task: {rule.CAP_WAIVER: "the question reads two ways"}}
    assert build_key_figures.task_figures(task, ["years"], recordings, waived)[1] == []


def test_the_committed_waivers_let_uganda_s_two_readings_past_the_cap(tmp_path: Path) -> None:
    # The yearly share and its three conventions, and the combined share: five values.
    task = "share-each-donor-of-uganda-oda"
    recordings = _set(tmp_path, task, KEY_REFERENCES)
    for label, factor in (
        ("convention price", 1.01),
        ("convention flow", 0.93),
        ("convention price+flow", 0.94),
    ):
        _convention(recordings, task, label, factor)
    axes = ["price", "flow"]

    figures, faults = build_key_figures.task_figures(
        task, axes, recordings, build_key_figures.waivers(recordings)
    )
    _, unwaived = build_key_figures.task_figures(task, axes, recordings, {})

    assert faults == []
    assert figures is not None
    assert [len(figure.values) for figure in figures] == [5]
    assert unwaived == [f"{task}: figure 0 (donor_share) holds 5 values"]


def test_the_probe_reads_each_dataset_to_one_year_past_a() -> None:
    task = "sum-bilateral-plus-imputed-france-guatemala"
    payload = _payload(task)
    probe = rule.probe_payload(payload, end=2025)
    assert [r["id"] for r in probe["evidence_requirements"]] == ["bilateral", "imputed"]
    for read in probe["evidence_requirements"]:
        assert read["period"] == {"start": 2010, "end": 2025}
        assert "period_end_open" not in read
    assert probe["answer_mode"] == "series"
    assert [a["ask"] for a in probe["answered"]] == [a["ask"] for a in payload["answered"]]
    assert all(a["outputs"] == ["bilateral", "imputed"] for a in probe["answered"])


def test_the_probe_drops_year_decisions_and_those_no_read_cites() -> None:
    probe = rule.probe_payload(_payload("rank-top-donors-malawi"), end=2025)
    assert probe["decisions"] == []


def test_the_probe_answers_a_read_across_donors_with_its_total_by_year() -> None:
    payload = _payload("rank-top-donors-guatemala")
    probe = rule.probe_payload(payload, end=2025)
    assert [(r["kind"], r["id"]) for r in probe["evidence_requirements"]] == [
        ("dataset", "oda"),
        ("aggregate", "oda_years"),
    ]
    total = probe["evidence_requirements"][1]
    assert (total["input_id"], total["reduction"], total["group_by"]) == ("oda", "sum", ["period"])
    assert [a["outputs"] for a in probe["answered"]] == [["oda_years"]]
    AggregateRequirement.model_validate(total)


def test_n_from_the_probe_is_the_newest_period_every_read_answered() -> None:
    payload, result = _malawi_run()
    probe = rule.probe_payload(payload, end=2025)
    table = {**result["tables"][0], "step": "oda_years"}
    assert rule.probe_newest(probe, {"tables": [table]}) == 2024
    assert rule.probe_newest(probe, {"tables": [{**table, "step": "oda"}]}) is None


def test_n_from_the_probe_is_the_earliest_newest_across_reads() -> None:
    _, result = _malawi_run()
    table = result["tables"][0]
    at = table["columns"].index("time_period")

    def ending(step: str, *years: str) -> dict[str, Any]:
        row = table["rows"][0]
        rows = [{**row, "key": [*row["key"][:at], y, *row["key"][at + 1 :]]} for y in years]
        return {**table, "step": step, "rows": rows}

    payload = _payload("quotient-gdp-per-person-guatemala")
    probe = rule.probe_payload(payload, end=2025)
    both = [ending("gdp", "2024", "2025"), ending("population", "2023", "2024")]
    assert rule.probe_newest(probe, {"tables": both}) == 2024
    assert rule.probe_newest(probe, {"tables": both[:1]}) is None


def test_a_flow_label_with_no_switch_has_no_alternative() -> None:
    with pytest.raises(rule.NoAlternativeError, match="no read offers"):
        rule.derive("convention flow", _payload("filter-donors-above-10b-2021"), [])
