"""Text projection tests, one per catalogue member, the bounds, and escaping.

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
from presentation_mcp.projection.card_facts import (
    card_facts,
    change_text,
    number_text,
    shared_unit,
    unit_text,
    value_text,
)
from presentation_mcp.projection.projection import (
    MAX_CELL_CHARS,
    MAX_PROJECTION_BYTES,
    MAX_ROWS,
    MAX_TEXT_CHARS,
    MAX_UNITS_BYTES,
    MAX_VALUE_COLUMNS,
    PROJECTION_CUT_NOTICE,
    ROWLESS_NOTICE,
    delta_projection,
    describe,
    text_projection,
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
_GOLDEN = Path(__file__).parents[1] / "fixtures" / "projection"

# Four bytes in UTF-8, so a clipped string is as large in bytes as it gets.
_WIDE = "\N{GLOBE WITH MERIDIANS}"


def _wide(length: int) -> str:
    return _WIDE * length


@pytest.mark.parametrize("member", [*MEMBERS, *COMPOSED_UNIT_PAYLOADS, *LINEAGE_ONLY_PAYLOADS])
def test_each_member_projects_to_its_pinned_markdown(member: str) -> None:
    envelope = resolved_revision(member)

    projection = text_projection(envelope)

    assert projection == (_GOLDEN / f"{member}.txt").read_text(encoding="utf-8").rstrip("\n")


@pytest.mark.parametrize("member", MEMBERS)
def test_each_projection_is_stamped_and_cited(member: str) -> None:
    envelope = resolved_revision(member)

    first, *_, last = text_projection(envelope).splitlines()

    assert f"`{envelope['component_id']}`, revision {envelope['revision']}" in first
    assert first.startswith(describe(envelope["component"]))
    assert last == f"Source: {envelope['provenance']['citation']}"


@pytest.mark.parametrize("member", ["line_chart", "bar_chart", "table"])
def test_a_rowless_projection_puts_the_notice_in_place_of_the_data_table(member: str) -> None:
    envelope = resolved_revision(member)
    blocks = text_projection(envelope).split("\n\n")

    rowless = text_projection(envelope, rowless_notice=ROWLESS_NOTICE)

    assert rowless == f"{blocks[0]}\n\n{ROWLESS_NOTICE}\n\n{blocks[-1]}"
    assert "| --- |" not in rowless


@pytest.mark.parametrize("member", ["stat_card", "note_narration", "source_card"])
def test_a_rowless_projection_keeps_every_other_body_whole(member: str) -> None:
    envelope = resolved_revision(member)

    assert text_projection(envelope, rowless_notice=ROWLESS_NOTICE) == text_projection(envelope)


def test_a_rowless_projection_of_a_cut_payload_drops_the_cut_line() -> None:
    envelope = _worst_series("line_chart", series=24, points=500)

    rowless = text_projection(envelope, rowless_notice=ROWLESS_NOTICE)

    assert ROWLESS_NOTICE in rowless
    assert "Showing" not in rowless
    assert len(rowless.encode()) <= MAX_PROJECTION_BYTES


def test_warning_texts_clip_each_detail_unless_the_limit_is_none() -> None:
    detail = "word " * 60
    facts = card_facts({"provenance": {"warnings": [{"kind": "facet_axis", "detail": detail}]}})

    (clipped,) = warning_texts(facts)
    (whole,) = warning_texts(facts, limit=None)
    (short,) = warning_texts(facts, limit=10)

    assert clipped == f"facet axis: {detail.strip()[: MAX_TEXT_CHARS - 1]}…"
    assert whole == f"facet axis: {detail}"
    assert short == "facet axis: word word…"


def test_warning_texts_count_the_rest_past_the_cap_unless_the_count_is_none() -> None:
    warnings = [{"kind": "no_data", "detail": f"Gap {i}."} for i in range(5)]
    facts = card_facts({"provenance": {"warnings": warnings}})

    capped = warning_texts(facts)
    every = warning_texts(facts, count=None)

    assert capped == ["no data: Gap 0.", "no data: Gap 1.", "no data: Gap 2.", "2 more warnings"]
    assert every == [f"no data: Gap {i}." for i in range(5)]


def test_every_line_chart_point_appears_in_its_period_row() -> None:
    envelope = resolved_revision("line_chart")
    projection = text_projection(envelope)

    for point in envelope["component"]["series"][0]["points"]:
        cell = point.get("status") or f"{point['value']:g}"
        assert f"| {point['period']} | {cell} |" in projection


def test_the_title_is_announced_as_the_models() -> None:
    projection = text_projection(resolved_revision("line_chart"))

    assert "Title, written by the model: Malaria grant disbursements to Ethiopia" in projection


def test_narration_is_labelled_as_the_models_voice() -> None:
    envelope = resolved_revision("note_narration")

    projection = text_projection(envelope)

    assert f"Model narration: {envelope['component']['text']}" in projection


def test_an_unknown_member_projects_its_description_and_footer_only() -> None:
    envelope = resolved_revision("stat_card")
    envelope["component"] = {"type": "scatter_chart", "title": {"text": "Not drawn"}}

    projection = text_projection(envelope)

    assert projection.splitlines()[0].startswith(
        "A scatter\\_chart component, a type this server does not draw"
    )
    assert "Not drawn" not in projection
    assert projection.endswith("Source: OECD DAC via ONE DFO, retrieved 12 June 2026")


def test_markdown_active_characters_in_payload_text_are_escaped() -> None:
    envelope = resolved_revision("bar_chart")
    envelope["component"]["title"]["text"] = "**Aid** | [link](x)"
    envelope["component"]["series"][0]["label"] = "A|B"

    projection = text_projection(envelope)

    assert "Title, written by the model: \\*\\*Aid\\*\\* \\| \\[link\\](x)" in projection
    assert "| A\\|B | 441.9 |" in projection


def test_units_that_differ_are_named_per_series() -> None:
    envelope = resolved_revision("bar_chart")
    envelope["component"]["series"][1]["unit"] = "percent"

    projection = text_projection(envelope)

    assert (
        "Units: Ethiopia: USD millions, constant 2023 prices; Ghana: percent; "
        "Kenya: USD millions, constant 2023 prices."
    ) in projection


@pytest.mark.parametrize("member", ["stat_card", "bar_chart", "table"])
def test_a_relative_growth_projects_in_per_cent_on_every_value_path(member: str) -> None:
    """A stat card's headline, a series point and a table row each read a value in
    `RelativeChange` through its reading, so 0.3158 projects as "+31.6%", the one
    decimal the analysis digest and the app view write."""
    envelope = resolved_revision(member)
    component = envelope["component"]
    if member == "stat_card":
        component |= {
            "value": 0.3158,
            "unit": "RelativeChange",
            "change": {"derivation": "difference", "basis": ["2020", "2022"], "value": 0.004},
        }
    elif member == "bar_chart":
        for one in component["series"]:
            one["unit"] = "RelativeChange"
            one["points"][0]["value"] = 0.3158
    else:
        component["rows"] = [
            row | {"value": 0.3158, "unit": "RelativeChange"} for row in component["rows"]
        ]

    projection = text_projection(envelope)

    assert "+31.6%" in projection
    assert "+31.58%" not in projection
    assert "Relative change" in projection
    assert "0.32" not in projection
    if member == "stat_card":
        assert "Change: +0.4 percentage points (difference, 2020 to 2022)." in projection


def _step(step_id: str, op: str, unit: str, **fields: Any) -> dict[str, Any]:
    return {"id": step_id, "op": op, "unit": {"ref": unit, "label": unit}, **fields}


@pytest.mark.parametrize(
    ("unit", "value", "computed", "text", "words"),
    [
        pytest.param(
            "RelativeChange",
            0.4,
            _step("s2", "compare", "RelativeChange"),
            "40",
            "percentage points",
            id="gap-between-two-growth-rates",
        ),
        pytest.param(
            "RelativeChange",
            0.004,
            _step("s2", "compare", "RelativeChange"),
            "0.4",
            "percentage points",
            id="small-gap-between-two-growth-rates",
        ),
        pytest.param(
            "Percent",
            5.0,
            _step("s2", "growth", "Percent", input="s1", params={"change": "absolute"}),
            "5",
            "percentage points",
            id="change-in-a-share",
        ),
        pytest.param(
            "SDG_PERCENT",
            5.0,
            _step("s2", "compare", "SDG_PERCENT"),
            "5",
            "percentage points",
            id="gap-between-two-sdg-shares",
        ),
        pytest.param(
            "dcid:Percent",
            5.0,
            _step("s2", "growth", "dcid:Percent", input="s1", params={"change": "absolute"}),
            "5",
            "percentage points",
            id="change-in-a-share-by-its-dcid-ref",
        ),
        pytest.param(
            "RelativeChange",
            0.4,
            _step("s2", "growth", "RelativeChange", input="s1", params={"change": "relative"}),
            "+40%",
            "Relative change",
            id="relative-growth",
        ),
        pytest.param(
            "US Dollar",
            5.0,
            _step("s2", "compare", "US Dollar"),
            "5",
            "US Dollar",
            id="gap-in-dollars",
        ),
    ],
)
def test_a_difference_of_per_cent_kind_values_projects_in_percentage_points(
    unit: str, value: float, computed: dict[str, Any], text: str, words: str
) -> None:
    """A described card's steps name the step that computed its values. A `compare` or
    an absolute `growth` of values in `RelativeChange` or a percent unit, `Percent` and
    `SDG_PERCENT` each with or without `dcid:`, is a difference, which reads in
    percentage points, named once in the unit line; a relative growth reads in per
    cent."""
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

    projection = text_projection(envelope)

    assert f"| {text} |" in projection
    assert f"Unit: {words}." in projection
    assert "percentage points Relative change" not in projection


def _points_card(member: str) -> dict[str, Any]:
    """`member`, described as a `compare` of two relative growths, its values 0.4."""
    envelope = resolved_revision(member)
    envelope["description"] = resolved_revision("line_chart_description")["description"]
    envelope["description"]["steps"] = [_step("s1", "compare", "RelativeChange")]
    component = envelope["component"]
    if member == "stat_card":
        component |= {"value": 0.4, "unit": "RelativeChange"}
        component.pop("change", None)
    else:
        component["rows"] = [
            row | {"value": 0.4, "unit": "RelativeChange"} for row in component["rows"]
        ]
    return envelope


def test_a_points_stat_and_table_name_percentage_points_as_their_unit() -> None:
    """The unit words beside a points value come from its reading, so a stat reads
    "**40** percentage points" and a table's unit line "percentage points", and in a
    table mixing units each row's unit cell names its own reading's words."""
    stat = text_projection(_points_card("stat_card"))
    assert "Value: **40** percentage points, " in stat
    assert "Relative change" not in stat

    table = _points_card("table")
    assert "Unit: percentage points." in text_projection(table)

    rows = table["component"]["rows"]
    table["component"]["rows"] = [rows[0], {**rows[0], "value": 441.9, "unit": "US Dollar"}]
    mixed = text_projection(table)
    assert "| 40 | percentage points |" in mixed
    assert "| 441.9 | US Dollar |" in mixed
    assert "Relative change" not in mixed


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
def test_value_text_reads_per_cents_and_points_to_one_decimal(
    value: float, unit: object, points_of: str | None, text: str
) -> None:
    """A relative growth is a fraction, moved two places before rounding to one decimal,
    so 0.3158 reads "+31.6%"; points round alike; a value that rounds to zero reads "0"
    with no sign; a value in any other unit keeps its digits."""
    assert value_text(value, unit, points_of=points_of) == text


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
        (["x" * MAX_CELL_CHARS + "a", "x" * MAX_CELL_CHARS + "b"], None),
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


def test_a_table_row_keeps_its_unit_whole_and_clips_its_other_cells() -> None:
    envelope = resolved_revision("table")
    rows = envelope["component"]["rows"]
    key = next(iter(rows[0]["dimensions"]))
    rows[0]["dimensions"][key] = "y" * (MAX_CELL_CHARS + 1)
    rows[0]["unit"] = {**_PER_HEAD, "numerator": _CONSTANT_EUR}

    projection = text_projection(envelope)

    assert "| EUR, constant 2020 prices per Total population |" in projection
    assert f"| {'y' * (MAX_CELL_CHARS - 1)}… |" in projection


def test_warnings_and_a_partial_period_reach_the_footer() -> None:
    envelope = resolved_revision("line_chart")
    envelope["provenance"]["freshness"]["partial_period"] = True
    envelope["provenance"]["warnings"] = [
        {"kind": "coverage_gap", "detail": "2018 is not reported."}
    ]

    projection = text_projection(envelope)

    assert (
        "Data through 2024; the card includes partial data; last refreshed 2026-06-12" in projection
    )
    assert "last period partial" not in projection
    assert "Warning, coverage gap: 2018 is not reported." in projection


@pytest.mark.parametrize(
    ("partial_periods", "footer"),
    [
        (
            [{"source": "provenance/OECDCreditorReportingSystem", "period": "2025"}],
            "Data through 2024; 2025 is partial for OECD Creditor Reporting System (CRS).",
        ),
        (
            [
                {"source": "provenance/OECDCreditorReportingSystem", "period": "2025"},
                {"source": "provenance/Other", "period": "2024"},
            ],
            "Data through 2024; 2025 is partial for OECD Creditor Reporting System (CRS); "
            "2024 is partial for provenance/Other.",
        ),
        ([], "Data through 2024."),
        (None, "Data through 2024."),
    ],
)
def test_a_described_card_names_the_source_and_period_its_description_marks_partial(
    partial_periods: list[dict[str, str]] | None, footer: str
) -> None:
    envelope = resolved_revision("line_chart_description")
    envelope["description"]["freshness"]["partial_periods"] = partial_periods

    projection = text_projection(envelope)

    assert footer in projection
    assert "last period partial" not in projection


def test_a_non_https_source_url_is_left_out() -> None:
    envelope = resolved_revision("source_card")
    envelope["provenance"]["sources"][0]["url"] = "http://stats.oecd.org/"

    projection = text_projection(envelope)

    assert "- OECD DAC, licence CC BY 4.0, retrieved 2026-06-12\n" in projection
    assert "http://" not in projection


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


def test_the_measured_worst_line_chart_is_bounded_and_says_what_it_cut() -> None:
    envelope = _worst_series("line_chart", series=24, points=500)

    projection = text_projection(envelope)

    assert len(projection.encode()) <= MAX_PROJECTION_BYTES
    assert f"and {MAX_VALUE_COLUMNS} of 24 series" in projection
    assert "the full data is in frame `spec_9f2e41a7c03b58d2a4c1f6b2e8d35790`" in projection
    # The latest periods are the ones kept.
    assert "| 1999 |" in projection
    assert "| 1500 |" not in projection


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
    assert f"and {MAX_VALUE_COLUMNS} of 50 series" in projection


def test_the_largest_admissible_entity_bar_chart_is_bounded() -> None:
    envelope = _worst_series("bar_chart", series=50, points=1)

    projection = text_projection(envelope)

    assert len(projection.encode()) <= MAX_PROJECTION_BYTES
    assert "of 50 bars" in projection


@pytest.mark.parametrize("series", [24, 50])
def test_an_entity_bar_chart_whose_bars_differ_in_unit_is_bounded(series: int) -> None:
    envelope = _worst_series("bar_chart", series=series, points=1)
    component = envelope["component"]
    component["value_axis"]["label"] = _wide(200)
    component["category_axis"]["category_dimension"] = _wide(200)
    for i, one in enumerate(component["series"]):
        one["unit"] = f"{i}{_wide(199)}"

    projection = text_projection(envelope)

    assert len(projection.encode()) <= MAX_PROJECTION_BYTES
    units = next(line for line in projection.splitlines() if line.startswith("Units: "))
    assert len(units.encode()) <= MAX_UNITS_BYTES
    assert units.endswith(f": 1{_wide(199)}.")
    assert f"{MAX_ROWS} of {series} bars and the units of 2 of {MAX_ROWS} bars" in projection
    assert projection.splitlines()[-1].startswith("Source: ")


def test_a_projection_past_the_bound_is_cut_at_a_whole_line_and_says_so() -> None:
    envelope = resolved_revision("line_chart")
    envelope["provenance"]["freshness"]["data_through"] = _wide(5000)

    projection = text_projection(envelope)

    assert len(projection.encode()) <= MAX_PROJECTION_BYTES
    assert projection.endswith(f"\n\n{PROJECTION_CUT_NOTICE}")
    assert projection.startswith(text_projection(resolved_revision("line_chart")).split("\n\n")[0])


def test_the_largest_admissible_table_is_bounded_and_says_what_it_cut() -> None:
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
    assert "of 2,000 rows" in projection
    assert f"and {MAX_VALUE_COLUMNS + 2} of 32 columns" in projection


def test_a_short_table_keeps_every_row_up_to_the_row_cap() -> None:
    envelope = resolved_revision("table")
    rows = envelope["component"]["rows"]
    envelope["component"]["rows"] = [
        {**rows[0], "period": f"{2000 + i}"} for i in range(MAX_ROWS + 5)
    ]

    projection = text_projection(envelope)

    assert f"Showing the first {MAX_ROWS} of {MAX_ROWS + 5} rows" in projection


def test_the_longest_narration_is_kept_whole_and_bounded() -> None:
    envelope = _worst_footer(resolved_revision("note_narration"))
    envelope["component"]["text"] = _wide(2000)

    projection = text_projection(envelope)

    assert len(projection.encode()) <= MAX_PROJECTION_BYTES
    assert _wide(2000) in projection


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
    assert "Showing 5 of 20 sources" in projection
