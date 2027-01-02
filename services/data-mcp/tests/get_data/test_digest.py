"""Tests for `data_mcp.get_data.digest`: rendering a stripped mint manifest."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
from common.reading.breakdown_labels import NO_LABELS, CellLabels
from common.reading.period_note import period_note
from data_mcp.frames.register import DegradedReason, MaterialisationOutcome
from data_mcp.get_data.digest import (
    DEGRADED_FRAME_NOTE,
    NOTE_CHAR_BUDGET,
    NOTE_ITEM_BUDGET,
    BreakdownLevel,
    SummedFamily,
    labelled_warnings,
)
from data_mcp.get_data.manifest import SeriesStatisticsModel, strip_manifest
from data_mcp.get_data.statistics_digest import (
    STATISTICS_UNFETCHED,
    compose_get_data_digest,
)
from data_mcp.upstream.version_description import DescribedSentence, VersionDescription

from ..support.get_data_digest import _manifest_payload, _series


def _digest(
    *,
    statistics: list[dict[str, Any]] | None = None,
    statistics_fetch_failed: bool = False,
    series_count: int | None = None,
    trace: dict[str, Any] | None = None,
    warning_labels: dict[str, str] | None = None,
    **overrides: Any,
) -> str:
    """Render a digest for a manifest payload built from `overrides`.

    `statistics` stands in for what `get_data/tool.py` would have already
    fetched off the manifest's own statistics artifact before calling
    `compose_get_data_digest`: `None` means `manifest.series_count` is `None`
    too (no statistics section at all, matching an old record or a mint that
    never resolved to any series); a list sets `series_count` to its length
    and, unless `statistics_fetch_failed`, feeds the parsed rows straight
    through as `series_stats`. `series_count` overrides that length, and
    `trace` the manifest's empty trace, and `warning_labels` labels the warnings' refs (`labelled_warnings`).
    """
    payload = _manifest_payload(**overrides)
    payload["series_count"] = (
        series_count
        if series_count is not None
        else None
        if statistics is None
        else len(statistics)
    )
    if trace is not None:
        payload["trace"] = trace
    manifest = strip_manifest(payload)
    if warning_labels is not None:
        manifest = manifest.model_copy(
            update={"warnings": labelled_warnings(manifest.warnings, warning_labels)}
        )
    series_stats = (
        None
        if statistics is None
        else [SeriesStatisticsModel.model_validate(s) for s in statistics]
    )
    return compose_get_data_digest(
        manifest=manifest,
        entity_labels={},
        dropped_roles=[],
        series_stats=series_stats,
        statistics_fetch_failed=statistics_fetch_failed,
    ).text


# Lead line


def _description(**about: Any) -> VersionDescription:
    """A served description holding `about`, titled "Net ODA to Kenya"."""
    return VersionDescription.model_validate(
        {
            "title": "Net ODA to Kenya",
            "freshness": {"latest_period": "2024"},
            "steps": [{"text": "The table is downloaded from the OECD."}],
            "caveats": [],
            "cite": {"text": "OECD DAC2A (2026), via the Development Finance Observatory"},
            "gaps": ["freshness.source_release"],
            "about": about,
        }
    )


def test_the_lead_names_the_data_by_its_title_and_leaves_out_fixed_entities() -> None:
    manifest = strip_manifest(_manifest_payload(entities={"destination": ["country/KEN"]}))
    description = _description(
        fixed=[
            {
                "property": {"ref": "financingRecipient", "label": "recipient"},
                "value": {"ref": "country/KEN", "label": "Kenya"},
            }
        ],
        unit={"ref": "CurrencyUSD", "label": "US dollars"},
    )

    digest = compose_get_data_digest(
        manifest=manifest,
        entity_labels={"country/KEN": "Kenya"},
        dropped_roles=[],
        description=description,
    ).text

    assert digest.split("\n\n")[0] == "Net ODA to Kenya, 2015 to 2024, in US dollars."


@pytest.mark.parametrize(
    ("title", "window", "lead"),
    [
        (
            "Net ODA to Kenya, 2015 to 2024",
            {"start_year": 2015, "end_year": 2024},
            "Net ODA to Kenya, 2015 to 2024",
        ),
        # A price base year is not the year served.
        (
            "GDP per capita (constant 2015 US$)",
            {"start_year": 2015, "end_year": 2015},
            "GDP per capita (constant 2015 US$) to Kenya, 2015",
        ),
    ],
    ids=["title-states-its-years", "price-base-year"],
)
def test_a_title_takes_the_window_unless_it_states_it(
    title: str, window: dict[str, Any], lead: str
) -> None:
    description = _description().model_copy(update={"title": title})

    digest = compose_get_data_digest(
        manifest=strip_manifest(_manifest_payload(window=window)),
        entity_labels={"country/KEN": "Kenya"},
        dropped_roles=[],
        description=description,
    ).text

    first = digest.split("\n\n")[0]
    served = lead.rsplit(", ", 1)[-1]
    assert first.startswith(lead)
    assert first.count(served) == lead.count(served)


def test_the_lead_names_the_measure_when_the_title_is_a_gap() -> None:
    description = _description(measure={"label": "net disbursements"}).model_copy(
        update={"gaps": ["title"]}
    )

    digest = compose_get_data_digest(
        manifest=strip_manifest(_manifest_payload()),
        entity_labels={"country/KEN": "Kenya"},
        dropped_roles=[],
        description=description,
    ).text

    assert digest.split("\n\n")[0] == "Net disbursements to Kenya, 2015 to 2024."


@pytest.mark.parametrize(
    ("dcids", "labels", "named"),
    [
        (["country/KEN"], {"country/KEN": "Kenya"}, "The data on flows to Kenya,"),
        (["country/KEN"], {}, "The data on flows to country/KEN,"),
        (
            ["country/KEN", "country/UGA"],
            {"country/KEN": "Kenya", "country/UGA": "Uganda"},
            "The data on flows to Kenya and Uganda,",
        ),
        ([], {}, "The data, 2015"),
    ],
    ids=["labelled", "unlabelled", "two", "none"],
)
def test_the_lead_names_each_bound_entity_by_its_label(
    dcids: list[str], labels: dict[str, str], named: str
) -> None:
    manifest = strip_manifest(_manifest_payload(entities={"recipient": dcids}))

    digest = compose_get_data_digest(manifest=manifest, entity_labels=labels, dropped_roles=[]).text

    assert named in digest.splitlines()[0]
    assert "observationAbout" not in digest


@pytest.mark.parametrize(
    ("dimension", "count"),
    [
        ({"count": 4, "label": "financingProvider", "axis": "origin"}, "from 4 providers"),
        (
            {
                "count": 4,
                "label": "creditor",
                "axis": "origin",
                "noun": {"singular": "creditor", "plural": "creditors"},
            },
            "from 4 creditors",
        ),
        ({"count": 54, "label": "observationAbout"}, "for 54 places"),
        ({"count": 1, "label": "financingProvider", "axis": "origin"}, None),
    ],
    ids=["provider", "stated-noun", "places", "one-member"],
)
def test_the_lead_counts_each_open_role_holding_several_members(
    dimension: dict[str, Any], count: str | None
) -> None:
    payload = _manifest_payload(
        entities={"destination": ["country/NGA"]},
        dimensions=[dimension, {"count": 1, "label": "recipient", "axis": "destination"}],
    )
    payload["definition"]["identity"]["open_roles"] = ["origin"]

    lead = compose_get_data_digest(
        manifest=strip_manifest(payload),
        entity_labels={"country/NGA": "Nigeria"},
        dropped_roles=[],
    ).text.splitlines()[0]

    if count is None:
        assert lead == "The data on flows to Nigeria, 2015 to 2024."
    else:
        assert lead == f"The data on flows to Nigeria, 2015 to 2024, {count}."


_FLOW_DIMENSIONS = [
    {"count": 1, "label": "financingProvider", "axis": "origin"},
    {"count": 1, "label": "financingRecipient", "axis": "destination"},
]
_DEBT_DIMENSIONS = [
    {
        "count": 1,
        "label": "creditor",
        "axis": "origin",
        "noun": {"singular": "creditor", "plural": "creditors"},
    },
    {
        "count": 1,
        "label": "debtor",
        "axis": "destination",
        "noun": {"singular": "debtor", "plural": "debtors"},
    },
]


_FROM_FRANCE_TO_KENYA = "The data on flows from France to Kenya, 2015 to 2024."


@pytest.mark.parametrize(
    ("entities", "dimensions", "lead"),
    [
        (
            {"financingProvider": ["country/FRA"], "financingRecipient": ["country/KEN"]},
            _FLOW_DIMENSIONS,
            _FROM_FRANCE_TO_KENYA,
        ),
        # Keyed by flow axis, the recipient first.
        (
            {"destination": ["country/KEN"], "origin": ["country/FRA"]},
            _FLOW_DIMENSIONS,
            _FROM_FRANCE_TO_KENYA,
        ),
        (
            {"debtor": ["country/KEN"], "creditor": ["country/FRA"]},
            _DEBT_DIMENSIONS,
            _FROM_FRANCE_TO_KENYA,
        ),
        (
            {"financingProvider": ["country/FRA"]},
            _FLOW_DIMENSIONS,
            "The data on flows from France, 2015 to 2024.",
        ),
        (
            {"observationAbout": ["country/KEN"]},
            [{"count": 1, "label": "observationAbout"}],
            "The data for Kenya, 2015 to 2024.",
        ),
    ],
    ids=["by-column", "by-axis", "debt", "provider-only", "no-flow"],
)
def test_a_bound_flow_reads_from_its_provider_to_its_recipient(
    entities: dict[str, list[str]], dimensions: list[dict[str, Any]], lead: str
) -> None:
    manifest = strip_manifest(_manifest_payload(entities=entities, dimensions=dimensions))

    digest = compose_get_data_digest(
        manifest=manifest,
        entity_labels={"country/FRA": "France", "country/KEN": "Kenya"},
        dropped_roles=[],
    ).text

    assert digest.split("\n\n")[0] == lead


@pytest.mark.parametrize(
    ("dimensions", "absent"),
    [(_FLOW_DIMENSIONS, "no provider stated"), (_DEBT_DIMENSIONS, "no creditor stated")],
    ids=["provider", "stated-noun"],
)
def test_series_that_differ_only_in_stating_a_provider_are_told_apart(
    dimensions: list[dict[str, Any]], absent: str
) -> None:
    provider, recipient = (dim["label"] for dim in dimensions)
    series = [
        _series(
            entities=[
                {"role": provider, "ref": "country/FRA"},
                {"role": recipient, "ref": "country/KEN"},
            ]
        ),
        _series(entities=[{"role": recipient, "ref": "country/KEN"}]),
    ]
    manifest = strip_manifest(
        _manifest_payload(entities={recipient: ["country/KEN"]}, dimensions=dimensions)
        | {"series_count": 2}
    )

    digest = compose_get_data_digest(
        manifest=manifest,
        entity_labels={"country/FRA": "France", "country/KEN": "Kenya"},
        dropped_roles=[],
        series_stats=[SeriesStatisticsModel.model_validate(s) for s in series],
    ).text

    lines = digest.split("\n\n")[1].splitlines()
    assert [line.split(": first ")[0] for line in lines] == ["from France", absent]


def test_series_whose_providers_and_recipients_both_vary_keep_each_direction() -> None:
    series = [
        _series(
            entities=[
                {"role": "financingProvider", "ref": f"country/{provider}"},
                {"role": "financingRecipient", "ref": f"country/{recipient}"},
            ]
        )
        for provider, recipient in (("FRA", "KEN"), ("KEN", "FRA"))
    ]
    manifest = strip_manifest(
        _manifest_payload(entities={}, dimensions=_FLOW_DIMENSIONS) | {"series_count": 2}
    )

    digest = compose_get_data_digest(
        manifest=manifest,
        entity_labels={"country/FRA": "France", "country/KEN": "Kenya"},
        dropped_roles=[],
        series_stats=[SeriesStatisticsModel.model_validate(s) for s in series],
    ).text

    lines = digest.split("\n\n")[1].splitlines()
    assert [line.split(": first ")[0] for line in lines] == [
        "from France, to Kenya",
        "from Kenya, to France",
    ]


@pytest.mark.parametrize(
    ("window", "requested", "span"),
    [
        ({"start_year": 2015, "end_year": 2024}, None, ", 2015 to 2024."),
        (
            {"start_year": 2015, "end_year": 2022},
            {"kind": "range", "start_year": 2015, "end_year": 2023},
            ", requested 2015 to 2023, but the source has 2015 to 2022.",
        ),
        (
            {"start_year": 2015, "end_year": 2022},
            {"kind": "range", "start_year": 2015, "end_year": 2022},
            ", 2015 to 2022.",
        ),
        ({"start_year": 2015, "end_year": 2022}, {"kind": "latest"}, ", 2015 to 2022."),
        ({"start_year": 2024, "end_year": 2024}, None, ", 2024."),
    ],
    ids=["served", "short-of-the-request", "as-requested", "latest", "one-year"],
)
def test_the_lead_states_the_years_served(
    window: dict[str, Any], requested: dict[str, Any] | None, span: str
) -> None:
    digest = _digest(window=window, requested_window=requested)

    assert digest.splitlines()[0].endswith(span)


def test_a_missing_window_leaves_the_years_out_of_the_lead() -> None:
    payload = _manifest_payload()
    payload["coverage"]["window"] = None

    digest = compose_get_data_digest(
        manifest=strip_manifest(payload), entity_labels={}, dropped_roles=[]
    ).text

    assert digest.splitlines()[0] == "The data on flows to country/KEN."


def test_no_section_reads_as_an_inventory_of_internals() -> None:
    """The coverage line, the description's steps and its gaps leave the digest; the
    lead and the source line say what the data covers."""
    digest = compose_get_data_digest(
        manifest=strip_manifest(_manifest_payload()),
        entity_labels={},
        dropped_roles=[],
        description=_description(),
        series_stats=None,
    ).text

    sections = digest.split("\n\n")
    for opening in ("Not known", "Steps:", "Coverage:", "Warning [", "Retrieved"):
        assert not any(section.startswith(opening) for section in sections)
    assert "Source: OECD DAC2A (2026), via the Development Finance Observatory." in sections
    assert "latest period" not in digest


# Group totals and the split of a wide frame

_PROVIDERS = {"count": 88, "label": "financingProvider", "axis": "origin"}


_KENYA_FIXED = {
    "property": {"ref": "financingRecipient", "label": "recipient"},
    "value": {"ref": "country/KEN", "label": "Kenya"},
}

# The providers entry of a Kenya ODA description, as dfo-apis serves it.
_PROVIDERS_VARY: dict[str, Any] = {
    "property": {"ref": "financingProvider", "label": "provider"},
    "count": 88,
    "top": [{"ref": "country/USA", "label": "United States"}],
    "more": 87,
}


def _kenya_oda(party_kinds: dict[str, Any] | None) -> list[str]:
    """The Kenya ODA digest, its description stating `party_kinds` for the providers,
    or stating none."""
    providers = (
        _PROVIDERS_VARY if party_kinds is None else {**_PROVIDERS_VARY, "party_kinds": party_kinds}
    )
    payload = _manifest_payload(
        entities={"destination": ["country/KEN"]},
        dimensions=[
            _PROVIDERS,
            {"count": 1, "label": "financingRecipient", "axis": "destination"},
            {"count": 1, "label": "years"},
        ],
        window={"kind": "range", "start_year": 2024, "end_year": 2024},
        rows=88,
    )
    payload["series_count"] = 88
    return compose_get_data_digest(
        manifest=strip_manifest(payload),
        entity_labels={"country/KEN": "Kenya"},
        dropped_roles=[],
        description=_description(fixed=[_KENYA_FIXED], varies=[providers]),
    ).text.split("\n\n")


_EXAMPLE_TOTAL = {"ref": "DACCountriesTotal", "label": "DAC countries", "at_mint": True}


def test_a_role_holding_group_totals_counts_its_providers_and_states_the_totals() -> None:
    sections = _kenya_oda(
        {"party": 70, "total": 14, "residual": 4, "example_total": _EXAMPLE_TOTAL}
    )

    assert sections[0] == "Net ODA to Kenya, 2024, from 70 providers and 4 unspecified providers."
    assert sections[1] == (
        'The data also has 14 group totals, such as "DAC countries", that add up providers'
        " already listed. top_n and total_by leave them out."
    )


def test_the_kenya_provider_shape_counts_parties_alone() -> None:
    sections = _kenya_oda(
        {"party": 74, "total": 14, "residual": 0, "example_total": _EXAMPLE_TOTAL}
    )

    assert sections[0] == "Net ODA to Kenya, 2024, from 74 providers."


def test_residuals_without_totals_are_counted_apart_from_the_parties() -> None:
    manifest = strip_manifest(
        _manifest_payload(
            entities={},
            dimensions=[
                {"count": 166, "label": "financingRecipient", "axis": "destination"},
                {"count": 1, "label": "years"},
            ],
            window={"kind": "range", "start_year": 2022, "end_year": 2022},
            rows=166,
        )
    )
    recipients = {
        "property": {"ref": "financingRecipient", "label": "recipient"},
        "count": 166,
        "party_kinds": {"party": 141, "total": 0, "residual": 25},
    }

    text = compose_get_data_digest(
        manifest=manifest,
        entity_labels={},
        dropped_roles=[],
        description=_description(fixed=[], varies=[recipients]),
    ).text

    assert "to 141 recipients and 25 unallocated amounts" in text
    assert "group total" not in text


def test_one_group_total_is_named_as_the_one() -> None:
    sections = _kenya_oda({"party": 87, "total": 1, "residual": 0, "example_total": _EXAMPLE_TOTAL})

    assert sections[0].endswith(", 2024, from 87 providers.")
    assert sections[1] == (
        'The data also has 1 group total, "DAC countries", that adds up providers already'
        " listed. top_n and total_by leave it out."
    )


@pytest.mark.parametrize(
    "party_kinds",
    [None, {"party": 88, "total": 0, "residual": 0}],
    ids=["not-stated", "no-totals"],
)
def test_a_role_without_stated_group_totals_reads_as_one_count(
    party_kinds: dict[str, Any] | None,
) -> None:
    sections = _kenya_oda(party_kinds)

    assert sections[0].endswith(", 2024, from 88 providers.")
    assert "group total" not in "\n\n".join(sections)


_SUMMED = SummedFamily(ref="dcid:spec_health", label=None, count=3)


@pytest.mark.parametrize(
    ("summed", "breakdown", "split"),
    [
        (
            None,
            None,
            "The data is split by 29 providers, 19 sectors, 9 modalities, and 2"
            " instruments, and 161 combinations have data.",
        ),
        # The description is the pre-roll-up version's; a summed frame kept none of the
        # measures it splits by, within a breakdown's codes or alone.
        (
            _SUMMED,
            BreakdownLevel(code_system="crsPurpose", level=0),
            "The data is split by 29 providers and 10 sectors, and 161 combinations have data.",
        ),
        (_SUMMED, None, "The data is split by 29 providers, and 161 combinations have data."),
    ],
    ids=["unsummed", "summed-within-a-breakdown", "summed"],
)
def test_a_frame_too_wide_to_list_states_what_it_is_split_by(
    summed: SummedFamily | None, breakdown: BreakdownLevel | None, split: str
) -> None:
    dimensions = [
        {"count": 29, "label": "financingProvider", "axis": "origin"},
        {"count": 1, "label": "financingRecipient", "axis": "destination"},
        {"count": 1, "label": "years"},
    ]
    if breakdown is not None:
        dimensions.append({"count": 10, "label": "stat_var_crsPurpose"})
    payload = _manifest_payload(
        entities={"destination": ["country/MWI"]},
        dimensions=dimensions,
        window={"start_year": 2022, "end_year": 2022},
    )
    payload["series_count"] = 161
    varies = [
        ("financingProvider", "provider", 29),
        ("crsCooperationModality", "modality", 9),
        ("crsPurpose", "sector", 19),
        ("crsTypeOfFinance", "instrument", 2),
    ]
    description = _description(
        varies=[
            {"property": {"ref": ref, "label": label}, "count": count}
            for ref, label, count in varies
        ]
    ).model_copy(update={"title": "Health ODA"})

    sections = compose_get_data_digest(
        manifest=strip_manifest(payload),
        entity_labels={"country/MWI": "Malawi"},
        dropped_roles=[],
        description=description,
        summed=summed,
        breakdown=breakdown,
    ).text.split("\n\n")

    assert "from 29 providers" in sections[0]
    assert [line for line in sections if line.startswith("The data is split")] == [split]


def test_a_varying_property_labelled_by_its_own_dcid_is_not_named() -> None:
    """apis labels a property it has no name for by its dcid; the split names only the
    axes it has words for."""
    payload = _manifest_payload(
        dimensions=[{"count": 29, "label": "financingProvider", "axis": "origin"}],
    )
    payload["series_count"] = 161
    description = _description(
        varies=[{"property": {"ref": "crsChannelCode", "label": "crsChannelCode"}, "count": 12}]
    )

    sections = compose_get_data_digest(
        manifest=strip_manifest(payload),
        entity_labels={},
        dropped_roles=[],
        description=description,
    ).text.split("\n\n")

    assert "The data is split by 29 providers, and 161 combinations have data." in sections


def test_a_wide_frame_of_several_measures_and_no_description_is_split_by_them() -> None:
    payload = _manifest_payload(
        dimensions=[{"count": 29, "label": "financingProvider", "axis": "origin"}],
    )
    payload["series_count"] = 87
    payload["trace"] = {
        "resolved_stat_vars": [{"ref": f"dcid:Var{i}", "observation_count": 10} for i in range(3)]
    }

    sections = compose_get_data_digest(
        manifest=strip_manifest(payload), entity_labels={}, dropped_roles=[]
    ).text.split("\n\n")

    assert sections[1] == (
        "The data is split by 29 providers and 3 measures, and 87 combinations have data."
    )


def test_a_frame_too_wide_to_list_and_without_a_description_is_split_by_its_measures() -> None:
    """With no description, the frame's own columns and measures make the split, and no
    series is listed."""
    series_list = [
        _series(stat_var=f"dcid:Var{i}", entities=[{"role": "recipient", "ref": f"country/C{i}"}])
        for i in range(9)
    ]

    digest = _digest(
        statistics=series_list,
        trace={
            "resolved_stat_vars": [
                {"ref": f"dcid:Var{i}", "observation_count": 10} for i in range(9)
            ]
        },
    )

    assert digest.split("\n\n") == [
        "The data on flows to country/KEN, 2015 to 2024.",
        "The data is split by 9 measures.",
        "Source: OECD DAC2a (OECD DAC2a).",
    ]


# Period note


_DONORS_IN_2024: dict[str, Any] = {
    "rows": 85,
    "dimensions": [
        {"count": 85, "label": "financingProvider", "axis": "origin"},
        {"count": 1, "label": "financingRecipient", "axis": "destination"},
        {"count": 1, "label": "years"},
    ],
    "window": {"kind": "latest", "start_year": 2024, "end_year": 2024},
}
_RECENT_YEARS = [
    {"year": 2025, "series": 9, "role_counts": {"financingProvider": 9, "financingRecipient": 1}},
    {"year": 2024, "series": 85, "role_counts": {"financingProvider": 85, "financingRecipient": 1}},
    {"year": 2023, "series": 80, "role_counts": {"financingProvider": 80, "financingRecipient": 1}},
]


def test_a_one_year_frame_states_its_period_note_after_the_lead() -> None:
    digest = _digest(**_DONORS_IN_2024, year_counts={"recent_years": _RECENT_YEARS})

    note, citation = digest.split("\n\n")[1:3]
    assert note == period_note({**_DONORS_IN_2024, "recent_years": _RECENT_YEARS})
    assert "2025" in note
    assert citation.startswith("Source:")


def test_a_frame_with_nothing_to_note_renders_no_period_note() -> None:
    digest = _digest(**_DONORS_IN_2024)

    assert digest.split("\n\n")[1].startswith("Source:")


# Partial and projected years

_PARTIAL_2025 = {
    "kind": "partial",
    "source": "dfo/crs",
    "source_name": "OECD CRS",
    "start_year": 2025,
    "end_year": 2025,
    "reported_share": {"basis": "value", "share": 0.001, "against": 2024},
}


def test_a_frame_states_the_partial_and_projected_years_it_holds_or_left_out() -> None:
    payload = _manifest_payload(
        window={"kind": "range", "start_year": 2020, "end_year": 2030},
        citation_sources=[{"ref": "dfo/ids", "label": "World Bank"}],
        year_counts={
            "held_back": [
                _PARTIAL_2025,
                {
                    "kind": "projected",
                    "served": True,
                    "source": "dfo/ids",
                    "source_name": "World Bank",
                    "start_year": 2026,
                    "end_year": 2030,
                },
            ]
        },
    )
    manifest = strip_manifest(payload)

    digest = compose_get_data_digest(
        manifest=manifest, entity_labels={}, dropped_roles=[], series_stats=None
    ).text

    citation, held = digest.split("\n\n")[1:3]
    assert citation.startswith("Source:")
    assert held == (
        "2025 is partly reported: 0.1% of 2024's value so far, and is left out. To include"
        ' it, set scope.window to a range ending 2025 and add "include": ["partial"].'
        " Figures for 2026 to 2030 are World Bank projections. The latest reported year is"
        " 2025."
    )
    assert "held:" not in digest


@pytest.mark.parametrize(
    ("requested", "stated"),
    [
        ({"kind": "range", "start_year": 2024, "end_year": 2024}, False),
        ({"kind": "range", "start_year": 2024, "end_year": 2025}, True),
        ({"kind": "latest"}, True),
        ({"kind": "all"}, True),
    ],
    ids=["range-ending-before", "range-reaching-it", "latest", "all"],
)
def test_a_left_out_year_is_stated_only_when_the_request_reaches_it(
    requested: dict[str, Any], stated: bool
) -> None:
    payload = _manifest_payload(
        window={"kind": "range", "start_year": 2024, "end_year": 2024},
        requested_window=requested,
        year_counts={"held_back": [_PARTIAL_2025]},
    )

    digest = compose_get_data_digest(
        manifest=strip_manifest(payload), entity_labels={}, dropped_roles=[]
    ).text

    assert ("2025 is partly reported" in digest) is stated


def test_a_frame_whose_window_stops_short_of_a_run_left_out_says_nothing_of_it() -> None:
    """dfo-apis states every run its source holds whatever the window, so a CRS
    read of 2005 to 2010 states the partly reported 2025. Its digest names
    neither the run nor the include that would serve it."""
    payload = _manifest_payload(
        window={"kind": "range", "start_year": 2005, "end_year": 2010},
        year_counts={"held_back": [{**_PARTIAL_2025, "reported_share": None}]},
    )
    manifest = strip_manifest(payload)

    digest = compose_get_data_digest(
        manifest=manifest,
        entity_labels={},
        dropped_roles=[],
        series_stats=None,
    ).text

    assert "partly reported" not in digest
    assert "include" not in digest


# Citation line


def test_citation_line_renders_text_and_source_labels() -> None:
    digest = _digest(
        citation_text="OECD DAC2a",
        citation_sources=[{"ref": "OECD_DAC2A", "label": "OECD DAC table 2a"}],
    )

    assert "OECD DAC2a" in digest
    assert "OECD DAC table 2a" in digest


@pytest.mark.parametrize(
    ("text", "sources", "line"),
    [
        ("OECD DAC2a", [], "Source: OECD DAC2a."),
        ("", [{"ref": "OECD_DAC2A", "label": "OECD DAC table 2a"}], "Source: OECD DAC table 2a."),
        ("", [], None),
    ],
    ids=["no-sources", "no-text", "empty-citation"],
)
def test_citation_line_omits_what_the_citation_lacks(
    text: str, sources: list[dict[str, Any]], line: str | None
) -> None:
    digest = _digest(citation_text=text, citation_sources=sources)

    if line is None:
        assert "Source:" not in digest
    else:
        assert line in digest


# Dropped-role notes


@pytest.mark.parametrize(
    ("dimensions", "role", "note"),
    [
        (
            None,
            "origin",
            "Note: this call's entities did not restate the providers the definition named,"
            " so the new definition covers every provider.",
        ),
        (
            [
                {
                    "count": 3,
                    "label": "financingProvider",
                    "axis": "origin",
                    "noun": {"singular": "creditor", "plural": "creditors"},
                }
            ],
            "origin",
            "Note: this call's entities did not restate the creditors the definition named,"
            " so the new definition covers every creditor.",
        ),
    ],
    ids=["by-axis", "by-the-nouns-apis-states"],
)
def test_dropped_role_note_names_the_role_by_its_members(
    dimensions: list[dict[str, Any]] | None, role: str, note: str
) -> None:
    manifest = strip_manifest(_manifest_payload(dimensions=dimensions))

    digest = compose_get_data_digest(manifest=manifest, entity_labels={}, dropped_roles=[role]).text

    assert note in digest.split("\n\n")
    assert role not in digest


def test_no_dropped_role_notes_when_the_list_is_empty() -> None:
    manifest = strip_manifest(_manifest_payload())

    digest = compose_get_data_digest(
        manifest=manifest,
        entity_labels={},
        dropped_roles=[],
    ).text

    assert not [line for line in digest.split("\n\n") if line.startswith("Note:")]


def test_multiple_dropped_roles_each_get_their_own_note() -> None:
    manifest = strip_manifest(_manifest_payload())

    digest = compose_get_data_digest(
        manifest=manifest,
        entity_labels={},
        dropped_roles=["origin", "destination"],
    ).text

    assert digest.count("did not restate the") == 2


# Party totals left out of the frame


def test_each_role_that_lost_totals_names_them_in_full_or_counts_them() -> None:
    provider_totals = [f"T{index:02d}" for index in range(13)]
    manifest = strip_manifest(
        _manifest_payload()
        | {
            "trace": {
                "party_totals_left_out": [
                    {"role": "financingProvider", "entities": provider_totals},
                    {"role": "financingRecipient", "entities": ["GroupOfSeven"]},
                ]
            }
        }
    )

    digest = compose_get_data_digest(
        manifest=manifest,
        entity_labels={"GroupOfSeven": "G7"},
        dropped_roles=[],
    ).text

    lines = {
        role: next(line for line in digest.split("\n\n") if f" among {noun}" in line)
        for role, noun in (("financingProvider", "providers"), ("financingRecipient", "recipients"))
    }
    # Past ten, the totals are counted and none is named, so no sample of them is shown.
    assert lines["financingProvider"].startswith(
        "Left out of the frame: 13 group totals among providers; the frame holds"
    )
    assert not any(name in lines["financingProvider"] for name in provider_totals)
    # A total this call resolved is named by its label.
    assert "(G7)" in lines["financingRecipient"]
    # Each line names only its own side's population for a search of the whole total.
    assert '("all donors")' in lines["financingProvider"]
    assert "all recipients" not in lines["financingProvider"]
    assert '("all recipients")' in lines["financingRecipient"]
    assert "all donors" not in lines["financingRecipient"]
    assert "GroupOfSeven" not in lines["financingRecipient"]


@pytest.mark.parametrize(
    ("entries", "expected"),
    [
        pytest.param(
            [
                {"role": "financingProvider", "provenance": "OECD_DAC2A", "entities": ["A"]},
                {"role": "financingProvider", "provenance": "OECD_CRS", "entities": ["B"]},
            ],
            [
                # The cited source's name, as the Source line prints it; a provenance no
                # source names reads as one of the frame's datasets.
                "1 group total among providers in OECD DAC2a (A);",
                "Left out of the frame: 1 group total among providers in one of the frame's"
                " datasets (B);",
            ],
            id="two provenances on one role",
        ),
        pytest.param(
            [{"role": "financingProvider", "provenance": None, "entities": ["A"]}],
            ["1 group total among providers in the rows that carry no dataset (A);"],
            id="null provenance",
        ),
        pytest.param(
            [{"role": "financingProvider", "entities": ["A"]}],
            ["1 group total among providers (A);"],
            id="trace recorded without a provenance key",
        ),
        pytest.param(
            [
                {"role": "financingProvider", "provenance": None, "entities": ["A"]},
                {"role": "financingProvider", "provenance": "OECD_CRS", "entities": ["B"]},
            ],
            [
                "1 group total among providers in the rows that carry no dataset (A);",
                "Left out of the frame: 1 group total among providers in one of the frame's"
                " datasets (B);",
            ],
            id="null and set provenance on one role",
        ),
    ],
)
def test_a_role_left_out_in_several_datasets_gets_a_line_for_each(
    entries: list[dict[str, object]], expected: list[str]
) -> None:
    manifest = strip_manifest(_manifest_payload() | {"trace": {"party_totals_left_out": entries}})

    digest = compose_get_data_digest(manifest=manifest, entity_labels={}, dropped_roles=[]).text

    lines = [line for line in digest.split("\n\n") if line.startswith("Left out of the frame")]
    assert len(lines) == len(expected)
    for line, text in zip(lines, expected, strict=True):
        assert text in line
    # The search advice for the whole side closes the role's last line, and appears once.
    assert digest.count("search again naming the population") == 1
    assert '("all donors")' in lines[-1]


def test_a_left_out_dataset_is_named_as_the_descriptions_source_line_names_it() -> None:
    entries = [
        {
            "role": "financingProvider",
            "provenance": "OECDCreditorReportingSystem",
            "entities": ["A"],
        }
    ]
    manifest = strip_manifest(_manifest_payload() | {"trace": {"party_totals_left_out": entries}})
    description = VersionDescription.model_validate(
        _description().model_dump()
        | {
            "sources": [
                {
                    "ref": "provenance/OECDCreditorReportingSystem",
                    "label": "OECD Creditor Reporting System (CRS)",
                }
            ]
        }
    )

    digest = compose_get_data_digest(
        manifest=manifest, entity_labels={}, dropped_roles=[], description=description
    ).text

    assert (
        "Left out of the frame: 1 group total among providers in OECD Creditor Reporting"
        " System (CRS) (A);"
    ) in digest


@pytest.mark.parametrize(
    ("others", "scope"),
    [
        ([], "in the frame's dataset"),
        (
            [{"ref": "provenance/ONEImputedMultilateralSectors", "label": "ONE imputed"}],
            "in one of the frame's datasets",
        ),
    ],
    ids=["one-dataset", "several-datasets"],
)
def test_a_source_labelled_by_its_own_dcid_names_no_dataset(
    others: list[dict[str, str]], scope: str
) -> None:
    """apis labels a source it has no name for by its dcid, as the recorded composite's
    citation does; that label is no name. A frame citing one source has one dataset."""
    ref = "provenance/OECDCreditorReportingSystem"
    entries = [{"role": "financingProvider", "provenance": ref, "entities": ["A"]}]
    manifest = strip_manifest(
        _manifest_payload(citation_sources=[{"ref": ref, "label": ref}, *others])
        | {"trace": {"party_totals_left_out": entries}}
    )

    digest = compose_get_data_digest(manifest=manifest, entity_labels={}, dropped_roles=[]).text

    assert f"Left out of the frame: 1 group total among providers {scope} (A);" in digest


def test_no_left_out_line_when_no_totals_were_left_out() -> None:
    manifest = strip_manifest(_manifest_payload())

    digest = compose_get_data_digest(manifest=manifest, entity_labels={}, dropped_roles=[]).text

    assert "Left out" not in digest


def test_a_trace_listing_left_out_totals_in_another_shape_is_refused() -> None:
    manifest = strip_manifest(
        _manifest_payload() | {"trace": {"party_totals_left_out": {"financingProvider": ["G7"]}}}
    )

    with pytest.raises(ValueError):
        compose_get_data_digest(manifest=manifest, entity_labels={}, dropped_roles=[])


# Series lines


def test_a_lone_series_reads_as_one_line_with_no_header() -> None:
    digest = _digest(
        statistics=[
            _series(
                stat_var="dcid:MalariaGrantDisbursements",
                entities=[
                    {"role": "provider", "ref": "country/FRA"},
                    {"role": "recipient", "ref": "country/TGO"},
                ],
            )
        ]
    )

    assert digest.split("\n\n")[1] == (
        "First US$12.40 million (2015), latest US$9.80 million (2024), lowest US$7.10 million"
        " (2020), highest US$14.20 million (2017); change -US$2.60 million (-21.0%)"
    )
    assert digest.splitlines()[0].endswith(", in US dollars.")
    assert "dcid:" not in digest
    assert "country/FRA" not in digest


@pytest.mark.parametrize(
    ("facet", "change"),
    [
        ({"unit": "Percent"}, "; change -0.108 percentage points"),
        ({}, "; change -0.108"),
    ],
    ids=["per-cent", "unknown-unit"],
)
def test_a_change_in_a_per_cent_or_an_unknown_unit_states_no_relative_change(
    facet: dict[str, Any], change: str
) -> None:
    digest = _digest(
        statistics=[
            _series(
                facet=facet,
                first=(4.968, "2015"),
                latest=(4.86, "2022"),
                minimum=(-0.273, "2020"),
                maximum=(7.59, "2021"),
            )
        ]
    )

    line = digest.split("\n\n")[1]
    assert line.endswith(change)
    assert "(%)" not in digest
    assert "-2." not in line


def test_a_single_observation_series_states_its_one_value() -> None:
    digest = _digest(
        statistics=[
            _series(
                observations=1,
                first=(133713.37, "2015"),
                latest=(133713.37, "2015"),
                minimum=(133713.37, "2015"),
                maximum=(133713.37, "2015"),
                change=None,
            )
        ]
    )

    assert digest.split("\n\n")[1] == "US$133,713 (2015)"


_IMF = {"unit": "Percent", "provenance": "provenance/IMFWorldEconomicOutlook"}
_ZAMBIA = [{"role": "observationAbout", "ref": "country/ZMB"}]
_ZAMBIA_REPORTED = _series(
    stat_var="dcid:Debt",
    entities=_ZAMBIA,
    facet=_IMF,
    observations=10,
    first=(35.0, "2015"),
    latest=(28.1, "2024"),
    minimum=(28.1, "2024"),
    maximum=(140.2, "2020"),
    change=(-6.9, -20.0),
)
_ZAMBIA_ESTIMATED = _series(
    stat_var="dcid:Debt",
    entities=_ZAMBIA,
    facet={**_IMF, "measurementMethod": "Estimated"},
    observations=2,
    first=(29.55, "2025"),
    latest=(34.82, "2026"),
    minimum=(29.55, "2025"),
    maximum=(34.82, "2026"),
    change=(5.27, 17.8),
)
_CONTINUED_TRACE = {
    "continuations": [
        {"axis": "measurementMethod", "method": "Estimated", "periods": ["2025", "2026"]}
    ]
}


@pytest.mark.parametrize(
    "statistics",
    [
        pytest.param([_ZAMBIA_REPORTED, _ZAMBIA_ESTIMATED], id="reported-row-first"),
        pytest.param([_ZAMBIA_ESTIMATED, _ZAMBIA_REPORTED], id="estimates-row-first"),
    ],
)
def test_a_continued_series_renders_as_one_line_naming_its_estimates_years(
    statistics: list[dict[str, Any]],
) -> None:
    """A frame Datasets continued with its source's estimates holds one series under two
    `measurementMethod` values; two lines would read as two series."""
    digest = _digest(statistics=statistics, series_count=1, trace=_CONTINUED_TRACE)

    assert digest.split("\n\n")[1] == (
        "First 35.0% (2015), latest 28.1% (2024), lowest 28.1% (2024), highest 140.2% (2020);"
        " change -6.9 percentage points\n"
        "Continued 2025 to 2026 by the source's Estimated values: first 29.6% (2025),"
        " latest 34.8% (2026)."
    )


def test_estimates_rows_without_a_continuation_render_as_their_own_series() -> None:
    digest = _digest(statistics=[_ZAMBIA_REPORTED, _ZAMBIA_ESTIMATED])

    lines = digest.split("\n\n")[1].splitlines()
    assert lines[0].startswith("First 35.0% (2015), ")
    assert lines[1].startswith("Estimated: first 29.55% (2025), ")
    assert "Continued" not in digest


def test_statistics_absent_manifest_omits_the_block_but_renders_everything_else() -> None:
    digest = _digest(statistics=None)

    assert "first" not in digest.lower()
    assert "Source:" in digest


def test_statistics_zero_series_omits_the_block_the_same_as_absent() -> None:
    assert _digest(statistics=[]) == _digest(statistics=None)


def test_a_failed_statistics_fetch_says_so_in_place_of_the_series() -> None:
    digest = _digest(statistics=[_series()], statistics_fetch_failed=True)

    assert digest.split("\n\n")[1] == STATISTICS_UNFETCHED
    assert "first " not in digest.lower()


def test_up_to_eight_series_each_get_a_line_headed_by_what_tells_them_apart() -> None:
    series_list = [
        _series(stat_var=f"dcid:Var{i}", entities=[{"role": "recipient", "ref": f"country/C{i}"}])
        for i in range(8)
    ]

    digest = compose_get_data_digest(
        manifest=strip_manifest(_manifest_payload() | {"series_count": 8}),
        entity_labels={"dcid:Var0": "Malaria grants", "country/C0": "Chad"},
        dropped_roles=[],
        series_stats=[SeriesStatisticsModel.model_validate(s) for s in series_list],
    ).text

    lines = digest.split("\n\n")[1].splitlines()
    assert len(lines) == 8
    assert lines[0].startswith("Malaria grants, to Chad: first US$12.40 million (2015), ")
    assert lines[1].startswith("Var1, to country/C1: first ")


def test_statistics_reads_the_manifests_own_entries_not_frame_dimensions() -> None:
    """Coverage claims 3 recipients worth of rows; only 2 statistics entries exist.

    A renderer that (incorrectly) derived series count from `coverage.dimensions`
    instead of reading the statistics rows directly would render 3 lines here.
    """
    digest = _digest(
        dimensions=[{"count": 3, "label": "recipient"}],
        statistics=[
            _series(stat_var="dcid:VarA", entities=[{"role": "recipient", "ref": "country/AAA"}]),
            _series(stat_var="dcid:VarB", entities=[{"role": "recipient", "ref": "country/BBB"}]),
        ],
    )

    assert digest.count(": first ") == 2
    assert "VarA, to country/AAA: " in digest
    assert "VarB, to country/BBB: " in digest


# Unit readings


@pytest.mark.parametrize(
    ("unit", "reading"),
    [
        ("SDG_CU_USD_M", "in current prices, US dollars."),
        ("SDG_CON_2015_EUR_K", "in constant 2015 prices, euros."),
        ("USD", "in US dollars."),
        ("ConstantEUR_2023", "in constant 2023 prices, euros."),
        (
            {
                "currency": "USD",
                "prices": "constant",
                "base_year": 2024,
                "deflation_basis": "donor",
            },
            "in constant 2024 prices, US dollars, donor prices.",
        ),
        ({"ref": "dcid:USDollar", "label": "US dollars"}, "in US dollars."),
        ("dcid:USDollar", "in US dollars."),
    ],
    ids=["sdg-millions", "sdg-constant", "usd", "constant-ref", "converted", "ref-label", "dcid"],
)
def test_the_lead_names_the_unit_every_series_shares(unit: object, reading: str) -> None:
    digest = _digest(statistics=[_series(facet={"unit": unit})])

    assert digest.splitlines()[0].endswith(reading)
    assert "unit " not in digest


def test_series_in_different_units_name_their_unit_and_the_lead_names_none() -> None:
    digest = _digest(
        statistics=[
            _series(stat_var="dcid:VarA", facet={"unit": "dcid:USDollar"}),
            _series(stat_var="dcid:VarB", facet={"unit": "EUR"}),
        ]
    )

    assert digest.splitlines()[0] == "The data on flows to country/KEN, 2015 to 2024."
    lines = digest.split("\n\n")[1].splitlines()
    assert lines[0].startswith("VarA, US dollars: ")
    assert lines[1].startswith("VarB, euros: ")


# Series line discipline: what varies with the frame, what doesn't


def test_statistics_block_is_unaffected_by_the_series_observation_count() -> None:
    """A line's size tracks the figures it names, not how many rows fed them."""
    few_rows = _series(observations=1)
    many_rows = _series(observations=10_000)

    assert _digest(statistics=[few_rows]) == _digest(statistics=[many_rows])


def test_statistics_block_never_renders_a_field_outside_the_named_five() -> None:
    """An entry carrying an extra numeric field must not leak it into the digest."""
    entry = _series()
    entry["raw_frame_total"] = 999999.99

    digest = _digest(statistics=[entry])

    assert "999999.99" not in digest
    assert "raw_frame_total" not in digest
    assert "First US$12.40 million (2015)" in digest


def test_statistics_block_never_renders_a_facet_value_besides_unit() -> None:
    entry = _series(facet={"unit": "dcid:USDollar", "provenance": "OECD_DAC2A"})

    digest = _digest(statistics=[entry])

    assert "OECD_DAC2A" not in digest


# Manifest warnings


def test_a_warning_reaches_the_digest_as_its_message_alone() -> None:
    digest = _digest(
        warnings=[
            {
                "code": "facet_fallback",
                "severity": "info",
                "message": "Fell back to the default provenance.",
            }
        ]
    )

    assert digest.split("\n\n")[-1] == "Fell back to the default provenance."
    assert "facet_fallback" not in digest


def test_every_warning_a_model_reads_is_printed() -> None:
    warnings = [{"code": f"code{i}", "severity": "info", "message": f"msg{i}"} for i in range(8)]

    digest = _digest(warnings=warnings)

    assert digest.split("\n\n")[-8:] == [f"msg{i}" for i in range(8)]


_COVERAGE_WARNING = {
    "code": "coverage_below_scope",
    "severity": "warn",
    "message": "The served coverage falls short of the requested scope.",
}
_OTHER_WARNING = {"code": "facet_fallback", "severity": "info", "message": "Fell back to default."}


def test_coverage_and_other_warnings_each_land_in_their_own_place() -> None:
    digest = _digest(statistics=[_series()], warnings=[_COVERAGE_WARNING, _OTHER_WARNING])

    sections = digest.split("\n\n")
    assert sections[1] == _COVERAGE_WARNING["message"]
    assert sections[2].startswith("First ")
    assert sections[3].startswith("Source:")
    assert sections[4] == _OTHER_WARNING["message"]


def test_coverage_warnings_follow_the_lead_and_the_rest_end_the_digest() -> None:
    coverage_warnings = [
        {"code": f"coverage_reason{i}", "severity": "warn", "message": f"covmsg{i}"}
        for i in range(5)
    ]
    other_warnings = [
        {"code": f"other_reason{i}", "severity": "info", "message": f"othermsg{i}"}
        for i in range(5)
    ]

    digest = _digest(warnings=coverage_warnings + other_warnings)

    sections = digest.split("\n\n")
    assert sections[1:6] == [f"covmsg{i}" for i in range(5)]
    assert sections[6].startswith("Source:")
    assert sections[7:] == [f"othermsg{i}" for i in range(5)]


def test_a_harness_only_warning_is_left_out() -> None:
    """dev's recorded `processing_level_undeclared` is for the harness alone
    (`common.mcp.warning_audience`), so it is left out and the rest print."""
    recorded = json.loads(
        (
            Path(__file__).parent.parent
            / "fixtures"
            / "get_data"
            / "mint_crs_health_every_party.json"
        ).read_text()
    )
    harness_only = recorded["plain"]["manifest"]["diagnostics"][0]
    assert harness_only["code"] == "processing_level_undeclared"
    shown = [
        {"code": "time_window_defaulted", "severity": "info", "message": f"shownmsg{i}"}
        for i in range(5)
    ]

    digest = _digest(warnings=[harness_only, *shown])

    assert harness_only["message"] not in digest
    assert digest.split("\n\n")[-5:] == [f"shownmsg{i}" for i in range(5)]


# Refs a warning names in its counted fields

_LABELS = {"dcid:country/KEN": "Kenya", "dcid:country/UGA": "Uganda"}


@pytest.mark.parametrize(
    ("code", "fields", "sentence"),
    [
        (
            "coverage_below_scope",
            {
                "member_count": 14,
                "off_cadence_members": {
                    "count": 2,
                    "refs": ["dcid:country/KEN", "dcid:country/UGA"],
                },
            },
            "Series at another frequency: Kenya and Uganda.",
        ),
        (
            "coverage_below_scope",
            {"out_of_window_members": {"count": 1, "refs": ["dcid:country/KEN"]}},
            "Series with no observation in the requested years: Kenya.",
        ),
        (
            "coverage_below_scope",
            {"unserved_entities": {"count": 1, "refs": ["dcid:country/UGA"]}},
            "Entities with no observation: Uganda.",
        ),
        (
            "currency_unmapped_omitted",
            {"omitted_entities": {"count": 2, "refs": ["dcid:country/KEN", "dcid:country/UGA"]}},
            "Entities left out: Kenya and Uganda.",
        ),
        (
            "deflator_missing_omitted",
            {
                "omitted_entity_years": {
                    "count": 2,
                    "entities": [
                        {"ref": "dcid:country/KEN", "years": ["1990-2001", "2004"]},
                        {"ref": "dcid:country/UGA", "years": ["2010"]},
                    ],
                }
            },
            "Entities left out: Kenya (1990-2001, 2004) and Uganda (2010).",
        ),
    ],
)
def test_a_warnings_counted_field_names_its_refs_by_label_after_the_message(
    code: str, fields: dict[str, Any], sentence: str
) -> None:
    warning = {"code": code, "severity": "warn", "message": "It left out 2 entities.", **fields}

    digest = _digest(warnings=[warning], warning_labels=_LABELS)

    assert f"It left out 2 entities. {sentence}" in digest.split("\n\n")


def test_a_ref_with_no_label_is_named_by_its_bare_dcid() -> None:
    warning = {
        "code": "coverage_below_scope",
        "severity": "warn",
        "message": "No observations were served for 2 requested entities.",
        "unserved_entities": {"count": 2, "refs": ["dcid:country/KEN", "dcid:country/TCD"]},
    }

    digest = _digest(warnings=[warning], warning_labels={"dcid:country/KEN": "Kenya"})

    assert "Entities with no observation: Kenya and country/TCD." in digest


@pytest.mark.parametrize(
    ("count", "refs"),
    [
        (7, ["dcid:country/KEN", "dcid:country/UGA"]),
        (12, [f"dcid:country/C{i:02d}" for i in range(12)]),
    ],
    ids=["names-fewer-than-it-counts", "past-the-cap"],
)
def test_a_counted_field_that_cannot_be_named_whole_names_none(count: int, refs: list[str]) -> None:
    """The message states the count; a sample of names would read as the whole set."""
    message = f"{count} of 14 series report at a different frequency."
    warning = {
        "code": "coverage_below_scope",
        "severity": "warn",
        "message": message,
        "off_cadence_members": {"count": count, "refs": refs},
    }

    digest = _digest(warnings=[warning], warning_labels=_LABELS)

    assert digest.split("\n\n")[1] == message


def test_a_warning_repeated_for_each_of_12_entities_prints_once() -> None:
    """apis can raise one code once per member, word for word; it is one fact."""
    warning = {
        "code": "time_window_defaulted",
        "severity": "info",
        "message": "No years were named; the latest year with data was used.",
    }

    digest = _digest(warnings=[dict(warning) for _ in range(12)])

    assert digest.split("\n\n")[1:] == ["Source: OECD DAC2a (OECD DAC2a).", warning["message"]]


def test_a_warning_with_no_counted_field_renders_its_message_alone() -> None:
    warning = {"code": "facet_fallback", "severity": "info", "message": "Fell back."}

    digest = _digest(warnings=[warning], warning_labels=_LABELS)

    assert digest.split("\n\n")[-1] == "Fell back."


# Warnings and caveats past the budget


def _coded_warnings(count: int, *, codes: tuple[str, ...], length: int = 0) -> list[dict[str, Any]]:
    """`count` distinct warnings taking `codes` in turn, each message padded to `length`."""
    return [
        {
            "code": codes[i % len(codes)],
            "severity": "warn",
            "message": f"Warning {i}.".ljust(length, "x"),
        }
        for i in range(count)
    ]


def test_hundreds_of_warnings_print_up_to_the_item_budget_and_count_the_rest() -> None:
    warnings = _coded_warnings(
        300, codes=("date_coverage_partial", "date_coverage_partial", "slot_defaulted")
    )

    sections = _digest(warnings=warnings).split("\n\n")

    shown = [section for section in sections if section.startswith("Warning ")]
    assert shown == [f"Warning {i}." for i in range(NOTE_ITEM_BUDGET)]
    assert sections[-1] == f"And {300 - NOTE_ITEM_BUDGET} more warnings."


def test_long_warnings_print_up_to_the_character_budget_and_count_the_rest() -> None:
    length = NOTE_CHAR_BUDGET // 3 + 1
    warnings = _coded_warnings(5, codes=("slot_defaulted",), length=length)

    sections = _digest(warnings=warnings).split("\n\n")

    shown = [section for section in sections if section.startswith("Warning ")]
    assert [len(section) for section in shown] == [length, length]
    assert sections[-1] == "And 3 more warnings."


def test_caveats_share_the_budget_and_are_counted_as_caveats_past_it() -> None:
    description = _description().model_copy(
        update={
            "caveats": [DescribedSentence(text=f"Caveat {i}.") for i in range(NOTE_ITEM_BUDGET + 2)]
        }
    )
    manifest = strip_manifest(
        _manifest_payload(warnings=_coded_warnings(3, codes=("slot_defaulted",)))
    )

    sections = compose_get_data_digest(
        manifest=manifest, entity_labels={}, dropped_roles=[], description=description
    ).text.split("\n\n")

    caveats = " ".join(f"Caveat {i}." for i in range(NOTE_ITEM_BUDGET))
    assert f"Caveats: {caveats}" in sections
    assert not any(section.startswith("Warning ") for section in sections)
    assert sections[-1] == "And 3 more warnings and 2 more caveats."


# List lines

# A series line as `series_summary` writes it, headed or not, or the estimates sentence
# continuing one.
_SERIES_LINE = re.compile(r"(^|: )[Ff]irst .+, latest .+|^Continued \d{4} to \d{4} by ")


@pytest.mark.parametrize(
    ("statistics", "trace", "warnings", "caveats", "runs"),
    [
        pytest.param(
            [
                _series(
                    stat_var=f"dcid:Var{i}",
                    entities=[{"role": "recipient", "ref": f"country/C{i}"}],
                )
                for i in range(8)
            ],
            None,
            _coded_warnings(6, codes=("date_coverage_partial", "slot_defaulted"), length=60),
            [f"Caveat {i} on how the source counts flows." for i in range(4)],
            [1] * 8,
            id="eight-series-warnings-and-caveats",
        ),
        pytest.param(
            [_ZAMBIA_REPORTED, _ZAMBIA_ESTIMATED],
            _CONTINUED_TRACE,
            _coded_warnings(300, codes=("date_coverage_partial", "slot_defaulted"), length=60),
            [],
            [2],
            id="continued-series-hundreds-of-warnings",
        ),
        pytest.param(
            None,
            None,
            _coded_warnings(5, codes=("slot_defaulted",), length=NOTE_CHAR_BUDGET // 3 + 1),
            [],
            [],
            id="long-warnings-no-series",
        ),
    ],
)
def test_the_list_lines_are_exactly_the_series_lines(
    statistics: list[dict[str, Any]] | None,
    trace: dict[str, Any] | None,
    warnings: list[dict[str, Any]],
    caveats: list[str],
    runs: list[int],
) -> None:
    """A reader cutting the digest drops the list lines run by run, so they hold every
    series line and its estimates sentence, one run per series, and nothing the lead,
    Source, caveat or warning lines say."""
    payload = _manifest_payload(warnings=warnings)
    payload["series_count"] = (
        None if statistics is None else len({s["stat_var"] for s in statistics})
    )
    if trace is not None:
        payload["trace"] = trace
    description = _description().model_copy(
        update={"caveats": [DescribedSentence(text=text) for text in caveats]}
    )

    digest = compose_get_data_digest(
        manifest=strip_manifest(payload),
        entity_labels={},
        dropped_roles=[],
        series_stats=(
            None
            if statistics is None
            else [SeriesStatisticsModel.model_validate(s) for s in statistics]
        ),
        description=description,
    )

    lines = digest.text.splitlines()
    listed = [i for start, end in digest.list_lines for i in range(start, end)]
    assert listed == [i for i, line in enumerate(lines) if _SERIES_LINE.search(line)]
    assert [end - start for start, end in digest.list_lines] == runs
    kept = [line for i, line in enumerate(lines) if i not in listed]
    assert any(line.startswith("Source:") for line in kept)
    assert any(line.startswith("Warning ") for line in kept)


# Summed StatVar family

_FAMILY_SPEC = "spec_" + "a" * 32

# `datasets_api.render`'s wire form of the warning.
_STAT_VARS_SUMMED_WARNING: dict[str, Any] = {
    "code": "stat_vars_summed",
    "severity": "info",
    "message": (
        "The series sums observations from more than one StatVar in the requested family. "
        f"3 StatVars were summed into dcid:{_FAMILY_SPEC}."
    ),
    "contributing_member_count": 3,
}


_FAMILY = SummedFamily(ref=f"dcid:{_FAMILY_SPEC}", label=None, count=3)
_RECIPIENT = {"label": "financingRecipient", "count": 1, "axis": "destination"}


def _family_digest(
    *,
    warnings: list[dict[str, Any]] | None = None,
    summed: SummedFamily | None = _FAMILY,
    entities: dict[str, list[str]] | None = None,
    dimensions: list[dict[str, Any]] | None = None,
    series_entities: list[list[dict[str, str]]] | None = None,
    citation_sources: list[dict[str, Any]] | None = None,
    breakdown: BreakdownLevel | None = None,
    cell_labels: CellLabels = NO_LABELS,
    entity_labels: dict[str, str] | None = None,
    description: VersionDescription | None = None,
) -> str:
    """A described family's digest, each series labelled `dcid:<spec_id>`, rendered as
    the sum `summed` describes."""
    payload = _manifest_payload(
        spec_id=_FAMILY_SPEC,
        warnings=warnings,
        entities=entities,
        dimensions=dimensions,
        citation_sources=citation_sources,
    )
    payload["definition"]["identity"]["shape"] = {"kind": "statvar_schema"}
    per_series = series_entities or [[{"role": "financingRecipient", "ref": "country/KEN"}]]
    payload["series_count"] = len(per_series)
    return compose_get_data_digest(
        manifest=strip_manifest(payload),
        entity_labels=entity_labels or {"country/KEN": "Kenya", "country/FRA": "France"},
        dropped_roles=[],
        series_stats=[
            SeriesStatisticsModel.model_validate(
                _series(stat_var=f"dcid:{_FAMILY_SPEC}", entities=series)
            )
            for series in per_series
        ],
        summed=summed,
        breakdown=breakdown,
        cell_labels=cell_labels,
        description=description,
    ).text


def test_a_summed_family_is_named_in_the_lead_with_what_it_summed() -> None:
    digest = _family_digest(warnings=[_STAT_VARS_SUMMED_WARNING], dimensions=[_RECIPIENT])

    sections = digest.split("\n\n")
    assert sections[0] == (
        "The OECD DAC2a family on flows to Kenya, 2015 to 2024, in US dollars, summed over its"
        " measures into one total per recipient."
    )
    assert sections[1].startswith("First US$12.40 million (2015), ")
    # A stored version's warning still renders its message.
    assert sections[-1] == _STAT_VARS_SUMMED_WARNING["message"]


def test_an_unlabelled_family_citing_no_source_is_never_named_by_its_ref() -> None:
    digest = _family_digest(citation_sources=[], dimensions=[_RECIPIENT])

    assert digest.startswith("The requested StatVar family on flows to Kenya, ")
    assert _FAMILY_SPEC not in digest


def test_a_summed_family_is_named_by_its_label() -> None:
    digest = _family_digest(
        summed=SummedFamily(ref=_FAMILY.ref, label="French education grants", count=3),
        dimensions=[_RECIPIENT],
    )

    assert digest.startswith("French education grants to Kenya, ")


@pytest.mark.parametrize(
    "german_label",
    [None, "dcid:country/DEU"],
    ids=["unlabelled", "labelled-under-the-dcid-marker"],
)
def test_a_summed_family_counts_a_role_the_question_left_open(german_label: str | None) -> None:
    labels = {"country/KEN": "Kenya", "country/FRA": "France"}
    if german_label is not None:
        # A warning ref written with the marker labels the party the series names bare.
        labels[german_label] = "Germany"
    # "Top donors for education aid to Kenya": search binds only the
    # recipient, keyed by its flow axis, and leaves the provider role out of
    # the identity. apis keeps every declared role column, so the frame
    # holds one summed series per provider.
    digest = _family_digest(
        warnings=[_STAT_VARS_SUMMED_WARNING],
        entities={"destination": ["country/KEN"]},
        dimensions=[
            {"label": "financingProvider", "count": 2, "axis": "origin"},
            _RECIPIENT,
            {"label": "years", "count": 10},
        ],
        series_entities=[
            [
                {"role": "financingProvider", "ref": donor},
                {"role": "financingRecipient", "ref": "country/KEN"},
            ]
            for donor in ("country/FRA", "country/DEU")
        ],
        entity_labels=labels,
    )

    sections = digest.split("\n\n")
    assert sections[0] == (
        "The OECD DAC2a family on flows to Kenya, 2015 to 2024, in US dollars, from 2 providers,"
        " summed over its measures into one total per provider and recipient."
    )
    lines = sections[1].splitlines()
    assert lines[0].startswith("from France: first ")
    germany = "country/DEU" if german_label is None else "Germany"
    assert lines[1].startswith(f"from {germany}: first ")


@pytest.mark.parametrize(
    ("described", "within", "pick"),
    [
        (
            True,
            "within each sector",
            "To pick sectors, filter on the column `stat_var_crsPurpose`, which holds each"
            " row's sector code.",
        ),
        (
            False,
            "within each code",
            "To pick codes, filter on the column `stat_var_crsPurpose`, which holds each"
            " row's code.",
        ),
    ],
    ids=["the-description-names-the-code-system", "no-description"],
)
def test_a_sector_breakdown_heads_each_series_by_its_code(
    described: bool, within: str, pick: str
) -> None:
    # A breakdown keeps the code axis, so the frame holds a series per sector for
    # each recipient; a code keeps its value beside its label, which a filter names.
    description = (
        _description(
            varies=[{"property": {"ref": "crsPurpose", "label": "sector"}, "count": 19}]
        ).model_copy(update={"title": "Education ODA"})
        if described
        else None
    )
    peace = "civilian peace-building, conflict prevention and resolution"
    digest = _family_digest(
        warnings=[_STAT_VARS_SUMMED_WARNING],
        dimensions=[
            _RECIPIENT,
            {"label": "stat_var_crsPurpose", "count": 2},
            {"label": "years", "count": 10},
        ],
        series_entities=[
            [
                {"role": "financingRecipient", "ref": "country/KEN"},
                {"role": "stat_var_crsPurpose", "ref": cell},
            ]
            for cell in ("CRSPurposeCode15220", "Humanitarian aid")
        ],
        breakdown=BreakdownLevel(code_system="crsPurpose", level=0),
        cell_labels=CellLabels({("stat_var_crsPurpose", "CRSPurposeCode15220"): peace}),
        description=description,
    )

    sections = digest.split("\n\n")
    assert sections[0].endswith(f", summed over its measures {within}.")
    assert sections[1] == pick
    lines = sections[2].splitlines()
    assert lines[0].startswith(f"{peace} (CRSPurposeCode15220): first ")
    assert lines[1].startswith("Humanitarian aid: first ")


def test_a_summed_family_with_no_role_column_reads_per_place() -> None:
    digest = _family_digest(entities={}, dimensions=[{"label": "years", "count": 10}])

    assert digest.splitlines()[0] == (
        "The OECD DAC2a family, 2015 to 2024, in US dollars, summed over its measures into"
        " one total per place."
    )


def test_the_summed_warning_shows_once_beside_the_other_warnings() -> None:
    # Only the warning says how many StatVars were summed.
    crowding = [
        {"code": f"coverage_reason{i}", "severity": "warn", "message": f"covmsg{i}"}
        for i in range(5)
    ] + [{"code": "other_reason", "severity": "info", "message": "othermsg"}]

    digest = _family_digest(warnings=[*crowding, _STAT_VARS_SUMMED_WARNING])

    sections = digest.split("\n\n")
    assert digest.count("3 StatVars were summed") == 1
    assert sections[-1] == "othermsg"
    assert [f"covmsg{i}" in sections for i in range(5)] == [True] * 5


def test_the_summed_warning_precedes_the_other_warnings() -> None:
    others = [
        {"code": f"other_reason{i}", "severity": "info", "message": f"othermsg{i}"}
        for i in range(5)
    ]

    digest = _family_digest(warnings=[_STAT_VARS_SUMMED_WARNING, *others])

    sections = digest.split("\n\n")
    assert "3 StatVars were summed" in sections[-6]
    assert sections[-5:] == [f"othermsg{i}" for i in range(5)]


def test_an_unsummed_digest_names_no_family() -> None:
    digest = _family_digest(summed=None, dimensions=[_RECIPIENT])

    assert digest.splitlines()[0] == "The data on flows to Kenya, 2015 to 2024, in US dollars."
    assert "summed" not in digest.lower()


# Degraded-frame note


def _degraded(*, attempts: int, reason: DegradedReason) -> MaterialisationOutcome:
    return MaterialisationOutcome(status="degraded", attempts=attempts, degraded_reason=reason)


@pytest.mark.parametrize(
    ("attempts", "reason"), [(3, "fetch"), (0, "fetch"), (2, "store_unchecked")]
)
def test_a_degraded_fetch_adds_the_unconfirmed_columns_note(
    attempts: int, reason: DegradedReason
) -> None:
    manifest = strip_manifest(_manifest_payload())

    digest = compose_get_data_digest(
        manifest=manifest,
        entity_labels={},
        dropped_roles=[],
        degraded_frame=_degraded(attempts=attempts, reason=reason),
    ).text

    assert DEGRADED_FRAME_NOTE in digest


def test_an_unconfirmed_store_write_renders_no_note() -> None:
    manifest = strip_manifest(_manifest_payload())

    digest = compose_get_data_digest(
        manifest=manifest,
        entity_labels={},
        dropped_roles=[],
        degraded_frame=_degraded(attempts=1, reason="store_write"),
    ).text

    assert DEGRADED_FRAME_NOTE not in digest


def test_no_degraded_frame_renders_no_note() -> None:
    manifest = strip_manifest(_manifest_payload())

    digest = compose_get_data_digest(
        manifest=manifest,
        entity_labels={},
        dropped_roles=[],
        degraded_frame=None,
    ).text

    assert DEGRADED_FRAME_NOTE not in digest


def test_ordinary_success_digest_is_unchanged_by_the_new_parameters() -> None:
    """The reference line and every other section render exactly as they do with no
    optional arguments supplied at all. Only an explicit `degraded_frame` adds
    anything.
    """
    manifest = strip_manifest(_manifest_payload())

    with_defaults = compose_get_data_digest(
        manifest=manifest,
        entity_labels={},
        dropped_roles=[],
    ).text
    with_explicit_none = compose_get_data_digest(
        manifest=manifest,
        entity_labels={},
        dropped_roles=[],
        remint_persist_failed=False,
        degraded_frame=None,
    ).text

    assert with_defaults == with_explicit_none


# Entity and source caps hold digest length steady against frame breadth


@pytest.mark.parametrize(
    ("count", "named"),
    [(8, "C0, C1, C2, C3, C4, C5, C6, and C7"), (54, "54 places")],
    ids=["named-in-full", "counted-past-the-cap"],
)
def test_the_lead_names_a_bound_role_in_full_or_counts_it(count: int, named: str) -> None:
    """A region resolved to its 54 members reads as their count, never a sample."""
    dcids = [f"country/C{i}" for i in range(count)]
    manifest = strip_manifest(_manifest_payload(entities={"observationAbout": dcids}))

    digest = compose_get_data_digest(
        manifest=manifest,
        entity_labels={dcid: dcid.removeprefix("country/") for dcid in dcids},
        dropped_roles=[],
    ).text

    assert digest.split("\n\n")[0] == f"The data for {named}, 2015 to 2024."


def test_citation_sources_past_the_cap_are_counted() -> None:
    sources = [{"ref": f"SRC{i}", "label": f"Source {i}"} for i in range(8)]

    digest = _digest(citation_sources=sources)

    assert "Source: OECD DAC2a (8 sources)." in digest.split("\n\n")


def test_digest_length_does_not_track_frame_breadth() -> None:
    """A frame ten times wider than another must not make the digest ten times longer.

    Both fixtures sit past the entity and source caps already, so growing the
    underlying frame tenfold only changes the counts that stand in for the names,
    not the digest's shape -- the same standard `test_digest_budget.py` holds
    `data_mcp.search.digest` to.
    """
    lean_manifest = strip_manifest(
        _manifest_payload(
            entities={"recipient": [f"country/C{i}" for i in range(9)]},
            citation_sources=[{"ref": f"SRC{i}", "label": f"Source {i}"} for i in range(6)],
        )
    )
    fat_manifest = strip_manifest(
        _manifest_payload(
            entities={"recipient": [f"country/C{i}" for i in range(90)]},
            citation_sources=[{"ref": f"SRC{i}", "label": f"Source {i}"} for i in range(60)],
        )
    )

    lean_digest = compose_get_data_digest(
        manifest=lean_manifest,
        entity_labels={},
        dropped_roles=[],
    ).text
    fat_digest = compose_get_data_digest(
        manifest=fat_manifest,
        entity_labels={},
        dropped_roles=[],
    ).text

    assert abs(len(fat_digest) - len(lean_digest)) <= 10


# Composite frames


_COMPOSITE_MANIFEST = (
    Path(__file__).parent.parent / "fixtures" / "get_data" / "mint_composite_kenya_education.json"
)


def _components_line(digest: str) -> str:
    """The digest's line stating a composite frame's components."""
    (line,) = [line for line in digest.split("\n\n") if line.startswith("Components:")]
    return line


def test_a_stacked_composite_states_each_component_s_rows_years_and_zero_rows() -> None:
    # Minted by dfo-apis' `tests/datasets_api/test_mint_composite.py` client: CRS bilateral
    # education aid from France to Kenya plus the imputed multilateral share, 2020-2021.
    manifest = strip_manifest(json.loads(_COMPOSITE_MANIFEST.read_text()))

    line = _components_line(
        compose_get_data_digest(manifest=manifest, entity_labels={}, dropped_roles=[]).text
    )

    assert "bilateral 4 rows, 2020-2021" in line
    assert "1 year left out (2019)" in line
    assert "imputed multilateral 32 rows, 2020-2021, 30 of them zeros" in line
    assert "between" not in line


def test_a_wide_composite_frame_with_no_description_is_split_by_its_members() -> None:
    """The recorded composite's trace lists no `resolved_stat_vars`; its components name
    the six StatVars its 18 series hold."""
    manifest = strip_manifest(json.loads(_COMPOSITE_MANIFEST.read_text()))

    digest = compose_get_data_digest(manifest=manifest, entity_labels={}, dropped_roles=[]).text

    assert "The data is split by 6 measures, and 18 combinations have data." in digest.split("\n\n")


def _component(role: str, first: int, last: int) -> dict[str, Any]:
    """A `trace.components` entry built to the dfo-apis manifest contract."""
    return {
        "role": role,
        "provenance": "provenance/OECDDAC1",
        "content_version": f"cv_{role}",
        "periods": [[first, last]],
        "dropped_years": [],
        "stat_vars": [f"dcid:{role}"],
        "rows": last - first + 1,
        "zero_rows": 0,
        "warnings": [],
    }


def test_a_frame_of_one_component_states_no_components() -> None:
    digest = _digest(trace={"components": [_component("bilateral", 2015, 2020)]})

    assert "Components" not in digest
    assert "bilateral" not in digest


def test_a_spliced_composite_states_the_break_between_its_components() -> None:
    # No recorded mint splices the OECD headline yet.
    component = _component
    digest = _digest(
        trace={
            "components": [
                component("headline_net", 2015, 2017),
                component("headline_ge", 2018, 2020),
            ]
        },
        window={"start_year": 2015, "end_year": 2020},
    )

    line = _components_line(digest)
    assert "net flows 3 rows, 2015-2017" in line
    assert "grant equivalents 3 rows, 2018-2020" in line
    assert "between 2017 and 2018" in line
