"""Text projection tests: one golden per catalogue member, the summary rules, the
bounds, and escaping.

Inputs are dfo-spec-kit's catalogue fixtures (`stub_assembler.resolved_revision`).
Each fixture's projection is pinned whole in `fixtures/projection/<fixture>.txt`,
a `.txt` so the Markdown formatter leaves it byte-exact. The bound tests
build the largest payloads the catalogue admits, with four-byte characters
and Markdown-active characters in every string, and hold the projection to
`MAX_PROJECTION_BYTES`.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
from common.mcp.frame_line import frame_line
from common.reading.figures import SERIES_LINE_CAP
from presentation_mcp.projection.card_facts import (
    card_facts,
    change_text,
    number_text,
    shared_unit,
    unit_text,
    value_reading,
)
from presentation_mcp.projection.projection import (
    MAX_LABEL_CHARS,
    MAX_PROJECTION_BYTES,
    PROJECTION_CUT_NOTICE,
    delta_projection,
    describe,
    drawn_text,
    text_projection,
    values_unchanged,
    warning_texts,
)

from ..support.stub_assembler import resolved_revision

MEMBERS = ("line_chart", "bar_chart", "table", "stat_card", "note_narration", "source_card")
# The catalogue's payloads whose unit is a quotient of two measures.
COMPOSED_UNIT_PAYLOADS = ("stat_card_composed_unit", "table_composed_unit")
# Cards that keep lineage alone in their provenance: two with a description,
# whose sources, freshness, caveats and citation it holds, and a narration
# note, which states none.
LINEAGE_ONLY_PAYLOADS = (
    "line_chart_description",
    "source_card_description",
    "note_narration_lineage",
)
ALL_PAYLOADS = (*MEMBERS, *COMPOSED_UNIT_PAYLOADS, *LINEAGE_ONLY_PAYLOADS)
_GOLDEN = Path(__file__).parents[1] / "fixtures" / "projection"

# Four bytes in UTF-8, so a clipped string is as large in bytes as it gets.
_WIDE = "\N{GLOBE WITH MERIDIANS}"


def _wide(length: int) -> str:
    return _WIDE * length


@pytest.mark.parametrize("member", ALL_PAYLOADS)
def test_each_member_projects_to_its_pinned_text(member: str) -> None:
    envelope = resolved_revision(member)

    projection = text_projection(envelope)

    assert projection == (_GOLDEN / f"{member}.txt").read_text(encoding="utf-8").rstrip("\n")


@pytest.mark.parametrize("member", ALL_PAYLOADS)
def test_no_projection_holds_a_table_a_clipped_word_or_the_models_title(member: str) -> None:
    envelope = resolved_revision(member)

    projection = text_projection(envelope)

    assert not any(line.startswith("|") for line in projection.splitlines())
    assert "…" not in projection
    assert "written by the model" not in projection


@pytest.mark.parametrize("member", MEMBERS)
def test_each_projection_is_stamped_and_cited(member: str) -> None:
    envelope = resolved_revision(member)

    first, *_, last = text_projection(envelope).splitlines()

    assert f"(`{envelope['component_id']}`, revision {envelope['revision']})" in first
    assert last == f"Source: {envelope['provenance']['citation'].rstrip('.')}."


@pytest.mark.parametrize("member", ["line_chart", "bar_chart"])
@pytest.mark.parametrize(
    ("start", "end", "span"),
    [
        ("2020", "2020", "2020"),
        ("2020", "2022", "2020 to 2022"),
        ("2020-01", "2020-06", "2020-01 to 2020-06"),
    ],
)
def test_a_charts_description_states_one_period_once(
    member: str, start: str, end: str, span: str
) -> None:
    component = resolved_revision(member)["component"]
    window = {"start": start, "end": end}
    if member == "line_chart":
        component["x_axis"]["window"] = window
    else:
        component["category_axis"] = {"mode": "period", "window": window}

    assert describe(component).endswith(f", {span}")


def test_every_warning_prints_whole() -> None:
    warnings = [{"kind": "no_data", "detail": f"Gap {i}. " + "word " * 60} for i in range(5)]
    facts = card_facts({"provenance": {"warnings": warnings}})

    assert warning_texts(facts) == [warning["detail"] for warning in warnings]


def test_narration_is_labelled_as_the_models_voice() -> None:
    envelope = resolved_revision("note_narration")

    projection = text_projection(envelope)

    assert f"Model narration: {envelope['component']['text']}" in projection


def test_an_unknown_member_projects_its_stamp_and_citation_only() -> None:
    envelope = resolved_revision("stat_card")
    envelope["component"] = {"type": "scatter_chart", "title": {"text": "Not drawn"}}

    projection = text_projection(envelope)

    assert projection == (
        f"Component (`{envelope['component_id']}`, revision {envelope['revision']}).\n"
        "Source: OECD DAC via ONE DFO, retrieved 12 June 2026."
    )


def test_markdown_active_characters_in_payload_text_are_escaped() -> None:
    envelope = resolved_revision("bar_chart")
    envelope["component"]["title"]["text"] = "**Aid** | [link](x)"
    envelope["component"]["series"][0]["label"] = "A|B"

    projection = text_projection(envelope)

    assert "A\\|B: US$441.9 million." in projection
    assert "Aid" not in projection


@pytest.mark.parametrize("member", ["stat_card", "bar_chart"])
def test_a_relative_growth_projects_in_per_cent(member: str) -> None:
    """A stat card's headline and a bar's value read a value in `RelativeChange` as a
    per cent through `common.reading.figures`, so 0.3158 reads "31.6%"."""
    envelope = resolved_revision(member)
    component = envelope["component"]
    if member == "stat_card":
        component |= {
            "value": 0.3158,
            "unit": "RelativeChange",
            "change": {"derivation": "difference", "basis": ["2020", "2022"], "value": 0.004},
        }
    else:
        for one in component["series"]:
            one["unit"] = "RelativeChange"
            one["points"][0]["value"] = 0.3158

    projection = text_projection(envelope)

    assert "31.6%" in projection
    assert "0.3158" not in projection
    if member == "stat_card":
        assert "Value: 31.6% in 2024, change +0.400 percentage points from 2020." in projection


def _step(step_id: str, op: str, unit: str, **fields: Any) -> dict[str, Any]:
    return {"id": step_id, "op": op, "unit": {"ref": unit, "label": unit}, **fields}


@pytest.mark.parametrize(
    ("unit", "value", "computed", "first", "unit_line", "change"),
    [
        pytest.param(
            "RelativeChange",
            0.4,
            _step("s2", "compare", "RelativeChange"),
            "40.0",
            "Values are in percentage points.",
            "; change 0.",
            id="gap-between-two-growth-rates",
        ),
        pytest.param(
            "RelativeChange",
            0.004,
            _step("s2", "compare", "RelativeChange"),
            "0.400",
            "Values are in percentage points.",
            "; change 0.",
            id="small-gap-between-two-growth-rates",
        ),
        pytest.param(
            "Percent",
            5.0,
            _step("s2", "growth", "Percent", input="s1", params={"change": "absolute"}),
            "5.00",
            "Values are in percentage points.",
            "; change 0.",
            id="change-in-a-share",
        ),
        pytest.param(
            "SDG_PERCENT",
            5.0,
            _step("s2", "compare", "SDG_PERCENT"),
            "5.00",
            "Values are in percentage points.",
            "; change 0.",
            id="gap-between-two-sdg-shares",
        ),
        pytest.param(
            "dcid:Percent",
            5.0,
            _step("s2", "growth", "dcid:Percent", input="s1", params={"change": "absolute"}),
            "5.00",
            "Values are in percentage points.",
            "; change 0.",
            id="change-in-a-share-by-its-dcid-ref",
        ),
        pytest.param(
            "RelativeChange",
            0.4,
            _step("s2", "growth", "RelativeChange", input="s1", params={"change": "relative"}),
            "40.0%",
            None,
            "; change 0 percentage points.",
            id="relative-growth",
        ),
    ],
)
def test_a_difference_of_per_cent_kind_values_projects_in_percentage_points(
    unit: str,
    value: float,
    computed: dict[str, Any],
    first: str,
    unit_line: str | None,
    change: str,
) -> None:
    """A described card's steps name the step that computed its values. A `compare` or
    an absolute `growth` of values in `RelativeChange` or a percent unit, `Percent` and
    `SDG_PERCENT` each with or without `dcid:`, is a difference, which reads in
    percentage points, named once; a relative growth reads in per cent."""
    envelope = resolved_revision("line_chart_description")
    component = envelope["component"]
    for one in component["series"]:
        one["unit"] = unit
        for point in one["points"]:
            point["value"] = value
    envelope["description"]["steps"] = [
        _step("s1", "retrieve", unit),
        computed,
        _step("s3", "filter", unit, input="s2"),
        _step("s4", "select", unit, input="s3"),
    ]

    lines = text_projection(envelope).splitlines()

    assert lines[1].startswith(f"Basic health care: first {first} (2010)")
    assert lines[1].endswith(change)
    if unit_line is None:
        assert "Values are in percentage points." not in lines
    else:
        assert unit_line in lines


def test_a_points_stat_names_percentage_points_beside_its_value() -> None:
    envelope = resolved_revision("stat_card")
    envelope["description"] = resolved_revision("line_chart_description")["description"]
    envelope["description"]["steps"] = [_step("s1", "compare", "RelativeChange")]
    envelope["component"] |= {"value": 0.4, "unit": "RelativeChange"}
    envelope["component"].pop("change", None)

    projection = text_projection(envelope)

    assert "Value: 40.0 percentage points in 2024." in projection


_CURRENT_USD = {"currency": "USD", "magnitude": "millions", "prices": "current"}
_CONSTANT_USD = {
    "currency": "USD",
    "magnitude": "millions",
    "prices": "constant",
    "base_year": 2020,
}


def _priced(member: str, unit: dict[str, Any]) -> dict[str, Any]:
    """`member`'s catalogue card with every value in `unit`."""
    envelope = resolved_revision(member)
    component = envelope["component"]
    if member == "stat_card":
        component["unit"] = unit
    for one in component.get("series") or ():
        one["unit"] = unit
    for row in component.get("rows") or ():
        row["unit"] = unit
    return envelope


@pytest.mark.parametrize(
    ("member", "current", "constant"),
    [
        (
            "line_chart",
            "Values are in current prices, US dollars.",
            "Values are in constant 2020 prices, US dollars.",
        ),
        (
            "bar_chart",
            "Values are in current prices, US dollars.",
            "Values are in constant 2020 prices, US dollars.",
        ),
        (
            "stat_card",
            "Value: US$441.9 million (current prices, US dollars) in 2024",
            "Value: US$441.9 million (constant 2020 prices, US dollars) in 2024",
        ),
        (
            "table",
            "Values are in current prices, US dollars.",
            "Values are in constant 2020 prices, US dollars.",
        ),
    ],
)
def test_a_money_summary_states_its_price_basis(member: str, current: str, constant: str) -> None:
    """The same card in current and in constant prices reads differently: each summary
    names the price basis and base year its figures print no words for."""
    at_current = text_projection(_priced(member, _CURRENT_USD))
    at_constant = text_projection(_priced(member, _CONSTANT_USD))

    assert current in at_current
    assert constant in at_constant
    assert "constant" not in at_current


def test_a_described_unit_ref_states_the_price_basis_its_description_holds() -> None:
    """A series whose unit is a ref with no basis of its own reads the basis and base
    year the description states beside the ref."""
    envelope = resolved_revision("line_chart_description")
    for one in envelope["component"]["series"]:
        one["unit"] = "US dollars"
    envelope["description"]["about"]["unit"] = {
        "ref": "CurrencyUSD",
        "label": "US dollars",
        "prices": "constant",
        "base_year": 2020,
    }

    lines = text_projection(envelope).splitlines()

    assert "Values are in constant 2020 prices, US dollars." in lines


def test_money_with_no_stated_basis_adds_no_unit_line() -> None:
    """A currency with no price basis prints its sign and nothing more."""
    envelope = _priced("bar_chart", {"currency": "USD", "magnitude": "millions"})
    envelope["component"]["series"][0]["unit"] = "USDollar"

    lines = text_projection(envelope).splitlines()

    assert not any(line.startswith("Values are in") for line in lines)


def test_bars_in_different_price_bases_name_each_basis_on_its_line() -> None:
    envelope = _priced("bar_chart", _CONSTANT_USD)
    envelope["component"]["series"][0]["unit"] = _CURRENT_USD

    lines = text_projection(envelope).splitlines()

    assert "Ethiopia: US$441.9 million; in current prices, US dollars." in lines
    assert "Kenya: US$305.6 million; in constant 2020 prices, US dollars." in lines
    assert not any(line.startswith("Values are in") for line in lines)


def test_a_table_points_to_download_data_with_the_frame_it_draws() -> None:
    """A table's summary says what it holds and names the frame download_data takes for
    its values; it gives no instruction a caller cannot follow."""
    envelope = resolved_revision("table")
    (frame,) = envelope["provenance"]["inputs"]

    lines = text_projection(envelope).splitlines()

    assert "Values are in constant 2023 prices, US dollars." in lines
    assert "For the values, call download_data with this frame as frame_ref." in lines
    assert frame_line(spec_id=frame["spec_id"], content_version=frame["content_version"]) in lines
    assert not any("describe" in line for line in lines[1:])


def test_a_table_over_a_computed_frame_names_no_download_data_call() -> None:
    """download_data holds no file of a computed (`ops_`) frame, so a table drawn on one
    names no call for its values; a dataset frame beside it is still named alone."""
    envelope = resolved_revision("table")
    (frame,) = envelope["provenance"]["inputs"]
    computed = {"spec_id": "ops_" + "1" * 32, "content_version": frame["content_version"]}
    envelope["provenance"]["inputs"] = [computed]

    lines = text_projection(envelope).splitlines()

    assert not any("download_data" in line or line.startswith("Frame:") for line in lines)

    envelope["provenance"]["inputs"] = [computed, frame]

    lines = text_projection(envelope).splitlines()

    assert "For the values, call download_data with this frame as frame_ref." in lines
    assert [line for line in lines if line.startswith("Frame:")] == [
        frame_line(spec_id=frame["spec_id"], content_version=frame["content_version"])
    ]


def test_a_table_with_one_value_in_every_dimension_column_is_by_period() -> None:
    """A column constant across the rows names the table's subject, so the rows are
    periods; its label, here an internal dimension name, stays out of the size."""
    envelope = resolved_revision("table")
    component = envelope["component"]
    component["columns"][0] = {"key": "variable", "label": "Variable"}
    for row in component["rows"]:
        row["dimensions"] = {"variable": "net_oda"}

    first = text_projection(envelope).splitlines()[0]

    assert "by period" in first
    assert "Variable" not in first


def test_a_table_counts_the_units_it_lists() -> None:
    """Two readings that share a label are one unit in the count and in the list."""
    envelope = _priced("table", _CURRENT_USD)
    rows = envelope["component"]["rows"]
    rows[0]["unit"] = _CURRENT_USD
    rows[1]["unit"] = {**_CURRENT_USD, "magnitude": "billions"}
    rows[2]["unit"] = _CONSTANT_USD

    lines = text_projection(envelope).splitlines()

    assert (
        "Values are in 2 units: constant 2020 prices, US dollars and current prices, US dollars."
        in lines
    )


def test_a_table_says_when_some_rows_carry_no_unit() -> None:
    envelope = _priced("table", _CURRENT_USD)
    envelope["component"]["rows"][0]["unit"] = None

    lines = text_projection(envelope).splitlines()

    assert "Values are in current prices, US dollars; some rows carry no unit." in lines


def test_a_table_with_no_whole_frame_pair_names_no_export() -> None:
    envelope = resolved_revision("table")
    envelope["provenance"]["inputs"] = [{"spec_id": "spec_9f2e41a7c03b58d2a4c1f6b2e8d35790"}]

    projection = text_projection(envelope)

    assert "download_data" not in projection
    assert "Frame:" not in projection


_PER_HEAD = {
    "numerator": "US Dollar",
    "denominator": {"stat_var": "dcid:Count_Person", "label": "Total population"},
}
_CONSTANT_EUR = {"currency": "EUR", "prices": "constant", "base_year": 2020}
_DONOR_EUR = {**_CONSTANT_EUR, "deflation_basis": "donor"}
_RECIPIENT_EUR = {**_CONSTANT_EUR, "deflation_basis": "recipient"}


@pytest.mark.parametrize(
    ("unit", "text"),
    [
        (None, ""),
        ("US Dollar", "US Dollar"),
        ("RelativeChange", "Relative change"),
        (
            "Metric tonnes of carbon dioxide\nequivalent",
            "Metric tonnes of carbon dioxide equivalent",
        ),
        (
            {"currency": "USD", "magnitude": "millions", "prices": "current"},
            "USD millions, current prices",
        ),
        (_DONOR_EUR, "EUR, constant 2020 prices, donor prices"),
        (_RECIPIENT_EUR, "EUR, constant 2020 prices, recipient prices"),
        (_CONSTANT_EUR, "EUR, constant 2020 prices"),
        (_PER_HEAD, "US Dollar per Total population"),
        (
            {"numerator": _CONSTANT_EUR, "denominator": "Square Kilometer"},
            "EUR, constant 2020 prices per Square Kilometer",
        ),
        (
            {"numerator": "Tonne", "denominator": _CONSTANT_EUR},
            "Tonne per EUR, constant 2020 prices",
        ),
    ],
    ids=[
        "none",
        "string",
        "relative-change",
        "long-string",
        "structured",
        "donor-basis",
        "recipient-basis",
        "no-basis",
        "per-stat-var",
        "structured-per",
        "per-structured",
    ],
)
def test_unit_text_words_every_unit_form_whole_on_one_line(unit: object, text: str) -> None:
    assert unit_text(unit) == text


@pytest.mark.parametrize(
    ("value", "text"),
    [
        (0.0034, "0.0034"),
        (0.0345, "0.0345"),
        (31.57894736842105, "31.57894736842105"),
        (2.0, "2"),
        (1234.5678, "1,234.5678"),
    ],
)
def test_number_text_keeps_every_digit_of_a_plain_value(value: float, text: str) -> None:
    """A value in a unit that is not read as a per cent keeps the digits the payload
    holds, so a small quotient or rate never reads as 0."""
    assert number_text(value) == text


@pytest.mark.parametrize(
    ("value", "unit", "points_of", "text"),
    [
        (0.3158, "RelativeChange", None, "+31.6%"),
        (0.31580000000000003, "RelativeChange", None, "+31.6%"),
        (0.3155, "RelativeChange", None, "+31.6%"),
        (0.0035, "RelativeChange", None, "+0.4%"),
        (-0.0035, "RelativeChange", None, "-0.4%"),
        (0.0004, "RelativeChange", None, "0%"),
        (-0.0004, "RelativeChange", None, "0%"),
        (7.105427357601002e-15, "RelativeChange", None, "0%"),
        (0.0, "RelativeChange", None, "0%"),
        (25.0, "RelativeChange", None, "+2,500%"),
        (0.4, "RelativeChange", "RelativeChange", "40 percentage points"),
        (0.004, "RelativeChange", "RelativeChange", "0.4 percentage points"),
        (0.12345, "RelativeChange", "RelativeChange", "12.3 percentage points"),
        (0.0004, "RelativeChange", "RelativeChange", "0 percentage points"),
        (-7e-15, "Percent", "Percent", "0 percentage points"),
        (5.25, "Percent", "Percent", "5.3 percentage points"),
        (0.3158, "Percent", None, "0.3158"),
        (0.3158, None, None, "0.3158"),
        (0.0034, "US Dollar", None, "0.0034"),
    ],
)
def test_a_value_reading_reads_per_cents_and_points_to_one_decimal(
    value: float, unit: object, points_of: str | None, text: str
) -> None:
    """A relative growth is a fraction, moved two places before rounding to one decimal,
    so 0.3158 reads "+31.6%"; points round alike; a value that rounds to zero reads "0"
    with no sign; a value in any other unit keeps its digits."""
    assert value_reading(unit, points_of).text(value) == text


@pytest.mark.parametrize(
    ("derivation", "value", "unit", "text"),
    [
        ("difference", 0.004, "RelativeChange", "+0.4 percentage points"),
        ("difference", -0.25, "RelativeChange", "-25 percentage points"),
        ("difference", 1.5, "Percent", "+1.5 percentage points"),
        ("difference", 0.37 - 0.33, "Percent", "+0.04 percentage points"),
        ("difference", -0.0451, "Percentage", "-0.05 percentage points"),
        ("difference", 0.37 - 0.33, "SDG_PERCENT", "+0.04 percentage points"),
        ("difference", 0.37 - 0.33, "dcid:Percent", "+0.04 percentage points"),
        ("difference", 0.00123, "dcid:RelativeChange", "+0.12 percentage points"),
        ("difference", 0.00123, "RelativeChange", "+0.12 percentage points"),
        ("difference", -45_678.0, "US Dollar", "-45,678"),
        ("difference", 0.0034, None, "+0.0034"),
        ("difference", 7e-15, "RelativeChange", "0 percentage points"),
        ("difference", -0.00004, "RelativeChange", "0 percentage points"),
        ("percent_change", 1.89, "US Dollar", "+1.9%"),
        ("percent_change", 12.345678, "RelativeChange", "+12.3%"),
        ("percent_change", 0.04, "US Dollar", "0%"),
        ("percent_change", -0.04, "US Dollar", "0%"),
        ("percent_change", -0.35, "US Dollar", "-0.4%"),
    ],
)
def test_change_text_reads_the_change_in_the_headlines_terms(
    derivation: str, value: float, unit: object, text: str
) -> None:
    """A difference of two values of a per-cent kind, by its ref with or without
    `dcid:` or by `SDG_PERCENT`'s label "Percentage", is in percentage points to two
    decimals, a fraction's moved two places, so a share moving from 0.33 to 0.37 reads
    "+0.04"; a percent change is in per cent already, to one decimal."""
    change = {"derivation": derivation, "value": value, "basis": ["2020", "2022"]}

    assert change_text(change, unit) == f"{text} ({derivation.replace('_', ' ')}, 2020 to 2022)"


@pytest.mark.parametrize(
    ("units", "shared"),
    [
        ([], None),
        ([_PER_HEAD, dict(_PER_HEAD)], "US Dollar per Total population"),
        ([_PER_HEAD, {**_PER_HEAD, "denominator": "Square Kilometer"}], None),
        (["x" * MAX_LABEL_CHARS + "a", "x" * MAX_LABEL_CHARS + "b"], None),
        ([{"currency": "USD", "magnitude": "units"}, {"currency": "USD"}], "USD"),
        ([_PER_HEAD, "US Dollar"], None),
        ([_DONOR_EUR, _RECIPIENT_EUR], None),
        ([_DONOR_EUR, _CONSTANT_EUR], None),
    ],
    ids=[
        "no-entry",
        "equal",
        "denominators-differ",
        "differ-past-a-cell",
        "read-alike",
        "composed-beside-a-ref",
        "bases-differ",
        "basis-beside-none",
    ],
)
def test_shared_unit_compares_units_by_their_words(units: list[object], shared: str | None) -> None:
    assert shared_unit(units) == shared


def test_warnings_and_a_partial_period_reach_the_summary() -> None:
    envelope = resolved_revision("line_chart")
    envelope["provenance"]["freshness"]["partial_period"] = True
    envelope["provenance"]["warnings"] = [
        {"kind": "coverage_gap", "detail": f"{year} is not reported."} for year in range(2015, 2020)
    ]

    lines = text_projection(envelope).splitlines()

    assert "The card includes partial data." in lines
    for year in range(2015, 2020):
        assert f"{year} is not reported." in lines


def test_a_warning_reaches_the_summary_only_where_its_code_shows_to_the_model() -> None:
    envelope = resolved_revision("line_chart")
    envelope["provenance"]["warnings"] = [
        {"kind": "provisional", "detail": "Harness only.", "code": "revision_unavailable"},
        {"kind": "coverage_gap", "detail": "Model reads.", "code": "date_coverage_partial"},
        {"kind": "coverage_gap", "detail": "No code."},
    ]

    lines = text_projection(envelope).splitlines()

    assert "Model reads." in lines
    assert "No code." in lines
    assert not any("Harness only." in line for line in lines)


def test_series_in_different_units_name_each_unit_that_prints_no_words() -> None:
    envelope = resolved_revision("line_chart")
    series = envelope["component"]["series"]
    series.append({**series[0], "id": "per_head", "label": "Per person", "unit": _PER_HEAD})

    lines = text_projection(envelope).splitlines()

    (per_person,) = [line for line in lines if line.startswith("Per person:")]
    assert per_person.endswith("; in US Dollar per Total population.")
    assert not any(line.startswith("Values are in") for line in lines)


def test_data_ending_before_the_drawn_window_says_where_it_ends() -> None:
    envelope = resolved_revision("line_chart_description")
    envelope["description"]["freshness"]["latest_period"] = "2023"

    assert "Data through 2023." in text_projection(envelope).splitlines()


@pytest.mark.parametrize(
    ("partial_periods", "note"),
    [
        (
            [{"source": "provenance/OECDCreditorReportingSystem", "period": "2025"}],
            "2025 is partial for OECD Creditor Reporting System (CRS).",
        ),
        (
            [
                {"source": "provenance/OECDCreditorReportingSystem", "period": "2025"},
                {"source": "provenance/Other", "period": "2024"},
            ],
            "2025 is partial for OECD Creditor Reporting System (CRS); "
            "2024 is partial for provenance/Other.",
        ),
        ([], None),
        (None, None),
    ],
)
def test_a_described_card_names_the_source_and_period_its_description_marks_partial(
    partial_periods: list[dict[str, str]] | None, note: str | None
) -> None:
    envelope = resolved_revision("line_chart_description")
    envelope["description"]["freshness"]["partial_periods"] = partial_periods

    lines = text_projection(envelope).splitlines()

    if note is None:
        assert not any("partial" in line or "Data through" in line for line in lines)
    else:
        assert note in lines


def test_a_non_https_source_url_is_left_out() -> None:
    envelope = resolved_revision("source_card")
    envelope["provenance"]["sources"][0]["url"] = "http://stats.oecd.org/"

    projection = text_projection(envelope)

    assert "- OECD DAC, licence CC BY 4.0, retrieved 2026-06-12\n" in projection
    assert "http://" not in projection


def _ranked_bar(*, limit: int, kept: int, order: str = "descending") -> dict[str, Any]:
    """The catalogue's bar chart of three recipients, described as a ranking."""
    envelope = resolved_revision("bar_chart")
    description = copy.deepcopy(resolved_revision("line_chart_description")["description"])
    description["title"] = "Net disbursements to Kenya for official development assistance, 2024"
    description["about"]["drawn"]["period"] = {"start": "2024", "end": "2024", "grain": "year"}
    description["steps"] = [
        _step("s1", "retrieve", "USD"),
        _step(
            "s2",
            "rank",
            "USD",
            input="s1",
            params={"limit": limit, "order": order, "rank_by": ["financingProvider"]},
            kept={"entities": kept},
        ),
    ]
    envelope["description"] = description
    return envelope


@pytest.mark.parametrize(
    ("limit", "kept", "order", "drawn"),
    [
        pytest.param(3, 3, "descending", " from the top 3 providers", id="top-n"),
        pytest.param(3, 3, "ascending", " from the bottom 3 providers", id="bottom-n"),
        pytest.param(10, 2, "descending", "", id="kept-differs-from-drawn"),
    ],
)
def test_a_ranked_card_names_the_ranking_it_draws_whole(
    limit: int, kept: int, order: str, drawn: str
) -> None:
    envelope = _ranked_bar(limit=limit, kept=kept, order=order)

    assert drawn_text(envelope) == (
        f"net disbursements to Kenya for official development assistance in 2024{drawn}"
    )


@pytest.mark.parametrize(
    ("title", "drawn"),
    [
        pytest.param("GDP growth in Kenya, 2015 to 2022", "GDP growth in Kenya, 2015 to 2022"),
        pytest.param("Kenya GDP growth, 2015 to 2022", "Kenya GDP growth, 2015 to 2022"),
        pytest.param("Gross disbursements, 2015 to 2022", "gross disbursements, 2015 to 2022"),
    ],
)
def test_a_title_starts_lowercase_unless_it_opens_with_a_name_or_an_acronym(
    title: str, drawn: str
) -> None:
    envelope = resolved_revision("line_chart_description")
    envelope["description"]["title"] = title
    envelope["description"]["about"]["fixed"] = [
        {"property": {"ref": "observationAbout"}, "value": {"ref": "country/KEN", "label": "Kenya"}}
    ]

    assert drawn_text(envelope) == drawn


@pytest.mark.parametrize(
    ("member", "axis", "label", "drawn"),
    [
        pytest.param(
            "line_chart",
            "y_axis",
            "Disbursements, 2015 to 2024",
            "disbursements, 2015 to 2024 for Ethiopia",
            id="line",
        ),
        pytest.param(
            "bar_chart",
            "value_axis",
            "Disbursements in 2024",
            "disbursements in 2024 for Ethiopia, Ghana and Kenya",
            id="bar",
        ),
        # A price base year is not the year the bars show.
        pytest.param(
            "bar_chart",
            "value_axis",
            "Disbursements (constant 2024 US$)",
            "disbursements (constant 2024 US$) for Ethiopia, Ghana and Kenya, 2024",
            id="bar-price-base-year",
        ),
    ],
)
def test_an_axis_label_that_states_its_years_takes_no_second_window(
    member: str, axis: str, label: str, drawn: str
) -> None:
    envelope = resolved_revision(member)
    envelope["component"][axis]["label"] = label

    assert drawn_text(envelope) == drawn


def _many_series(member: str, count: int) -> dict[str, Any]:
    envelope = resolved_revision(member)
    template = envelope["component"]["series"][0]
    envelope["component"]["series"] = [
        {
            **copy.deepcopy(template),
            "id": f"s{i}",
            "label": f"Provider {i}",
            "points": [{**point, "value": 100.0 + i} for point in template["points"]],
        }
        for i in range(count)
    ]
    return envelope


def test_more_series_than_the_cap_print_a_count_and_the_extremes() -> None:
    envelope = _many_series("line_chart_description", SERIES_LINE_CAP + 6)

    lines = text_projection(envelope).splitlines()

    assert lines[1] == (
        "14 sectors. Highest latest value: Provider 13, US$113.0 million. "
        "Lowest: Provider 0, US$100.0 million."
    )
    assert not any(line.startswith("Provider") for line in lines)


def test_bars_up_to_the_cap_each_print_largest_first() -> None:
    envelope = _many_series("bar_chart", SERIES_LINE_CAP)

    lines = text_projection(envelope).splitlines()

    bars = [line.split(":")[0] for line in lines if line.startswith("Provider ")]
    assert bars == [f"Provider {i}" for i in reversed(range(SERIES_LINE_CAP))]


def test_bars_in_one_unit_print_at_one_exponent() -> None:
    """Bars within ten times of the largest print at its scale word and the finest
    exponent among them, so 45.0 beside 9.87 reads 45.00."""
    envelope = _many_series("bar_chart", 2)
    for one, value in zip(envelope["component"]["series"], (45.0, 9.87), strict=True):
        one["points"] = [{**one["points"][0], "value": value}]

    lines = text_projection(envelope).splitlines()

    assert "Provider 0: US$45.00 million." in lines
    assert "Provider 1: US$9.87 million." in lines


def test_every_source_is_listed() -> None:
    envelope = resolved_revision("source_card")
    template = envelope["provenance"]["sources"][0]
    sources = [{**template, "id": f"src_{i}", "name": f"Source {i}"} for i in range(7)]
    envelope["provenance"]["sources"] = sources
    envelope["component"]["source_refs"] = [source["id"] for source in sources]

    projection = text_projection(envelope)

    for i in range(7):
        assert f"- Source {i}," in projection


def test_the_cap_still_gives_each_series_a_line() -> None:
    envelope = _many_series("line_chart_description", SERIES_LINE_CAP)

    lines = text_projection(envelope).splitlines()

    assert sum(line.startswith("Provider ") for line in lines) == SERIES_LINE_CAP


def test_an_undescribed_card_counts_what_it_draws_past_three() -> None:
    envelope = _many_series("bar_chart", 10)
    envelope["component"]["category_axis"]["category_dimension"] = "financingProvider"

    first = text_projection(envelope).splitlines()[0]

    assert first.endswith("showing disbursements for 10 providers, 2024.")


def test_a_delta_names_each_changed_field_and_is_stamped() -> None:
    envelope = resolved_revision("line_chart")
    changed = [
        {"field": "scale", "prior": "linear", "new": "log"},
        {"field": "title"},
        {"field": "subtitle", "prior": None, "new": "*Aid*"},
        {"field": "caption", "prior": "old", "new": None},
    ]

    delta = delta_projection(envelope, changed)

    assert delta == (
        "scale linear to log; title changed; subtitle set to \\*Aid\\*; caption cleared, "
        f"values unchanged (`{envelope['component_id']}`, revision {envelope['revision']})."
    )


def test_a_delta_for_a_revise_that_changed_nothing_says_so() -> None:
    envelope = resolved_revision("line_chart")

    assert delta_projection(envelope, []) == (
        f"Nothing changed (`{envelope['component_id']}`, revision {envelope['revision']})."
    )


@pytest.mark.parametrize(
    ("component_type", "fields", "unchanged"),
    [
        ("line_chart", ["title", "scale"], True),
        ("line_chart", ["window"], False),
        ("table", ["scale"], False),
        ("scatter_chart", ["title"], False),
    ],
)
def test_only_presentation_fields_leave_the_values_unchanged(
    component_type: str, fields: list[str], unchanged: bool
) -> None:
    changed = [{"field": field} for field in fields]

    assert values_unchanged(component_type, changed) is unchanged


# --- bounds -------------------------------------------------------------------


def _worst_series(member: str, *, series: int, points: int) -> dict[str, Any]:
    envelope = resolved_revision(member)
    template = envelope["component"]["series"][0]
    envelope["component"]["title"]["text"] = _wide(200)
    envelope["component"]["series"] = [
        {
            **copy.deepcopy(template),
            "id": f"s{i}",
            "label": f"{i}{_wide(199)}",
            "unit": _wide(200),
            "points": [
                {"period": f"{1500 + p}", "value": -123456789.123456} for p in range(points)
            ],
        }
        for i in range(series)
    ]
    return _worst_footer(envelope)


def _worst_footer(envelope: dict[str, Any]) -> dict[str, Any]:
    provenance = envelope["provenance"]
    provenance["citation"] = "*" * 2000
    provenance["warnings"] = [{"kind": "provisional", "detail": _wide(2000)}] * 50
    return envelope


@pytest.mark.parametrize("member", ["line_chart", "bar_chart"])
def test_the_largest_admissible_series_payload_is_bounded(member: str) -> None:
    envelope = _worst_series(member, series=50, points=500)
    if member == "bar_chart":
        envelope["component"]["category_axis"] = {
            "mode": "period",
            "window": {"start": "1500", "end": "1999"},
        }

    projection = text_projection(envelope)

    assert len(projection.encode()) <= MAX_PROJECTION_BYTES
    assert projection.splitlines()[1].startswith("50 ")


def test_the_largest_admissible_entity_bar_chart_is_bounded() -> None:
    envelope = _worst_series("bar_chart", series=50, points=1)

    projection = text_projection(envelope)

    assert len(projection.encode()) <= MAX_PROJECTION_BYTES
    assert projection.splitlines()[1].startswith(f"50 recipients. Highest value: 0{_wide(199)}")


def test_a_projection_past_the_bound_is_cut_at_a_whole_line_and_says_so() -> None:
    envelope = resolved_revision("line_chart")
    envelope["provenance"]["warnings"] = [{"kind": "provisional", "detail": _wide(5000)}]

    projection = text_projection(envelope)

    assert len(projection.encode()) <= MAX_PROJECTION_BYTES
    assert projection.endswith(f"\n\n{PROJECTION_CUT_NOTICE}")
    assert projection.startswith(text_projection(resolved_revision("line_chart")).split("\n")[0])


def test_the_largest_admissible_table_is_bounded_and_holds_no_rows() -> None:
    envelope = _worst_footer(resolved_revision("table"))
    component = envelope["component"]
    dimensions = [f"d{i}" for i in range(30)]
    component["title"]["text"] = _wide(200)
    component["columns"] = [
        *({"key": key, "label": _wide(200)} for key in dimensions),
        {"key": "period", "label": "Period"},
        {"key": "value", "label": "Value"},
    ]
    component["rows"] = [
        {
            "series_id": "s",
            "dimensions": dict.fromkeys(dimensions, _wide(200)),
            "period": "2024",
            "source_ref": "src_oecd_dac",
            "unit": f"{i % 2}{_wide(199)}",
            "value": -123456789.123456,
        }
        for i in range(2000)
    ]

    projection = text_projection(envelope)

    assert len(projection.encode()) <= MAX_PROJECTION_BYTES
    assert "showing 2,000 rows by" in projection.splitlines()[0]
    assert "123" not in projection


def test_the_longest_narration_is_kept_whole_and_bounded() -> None:
    envelope = _worst_footer(resolved_revision("note_narration"))
    envelope["component"]["text"] = _wide(2000)

    projection = text_projection(envelope)

    assert len(projection.encode()) <= MAX_PROJECTION_BYTES
    assert _wide(2000) in projection


def test_a_source_of_unknown_date_is_listed_without_one() -> None:
    envelope = resolved_revision("source_card")
    for source in envelope["provenance"]["sources"]:
        del source["retrieved"]

    projection = text_projection(envelope)

    name = envelope["provenance"]["sources"][0]["name"]
    listed = [line for line in projection.splitlines() if line.startswith(f"- {name}")]
    assert len(listed) == 1
    assert "retrieved" not in listed[0]


def test_the_largest_admissible_source_card_is_bounded() -> None:
    envelope = _worst_footer(resolved_revision("source_card"))
    sources = [
        {
            "id": f"src_{i}",
            "name": _wide(200),
            "url": "https://example.org/" + "a" * 2000,
            "licence": _wide(200),
            "retrieved": "2026-06-12",
        }
        for i in range(20)
    ]
    envelope["provenance"]["sources"] = sources
    envelope["component"]["source_refs"] = [source["id"] for source in sources]

    projection = text_projection(envelope)

    assert len(projection.encode()) <= MAX_PROJECTION_BYTES
    assert "more sources" not in projection
