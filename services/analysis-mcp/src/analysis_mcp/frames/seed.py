"""Fixture frames with the development-finance shapes the verbs need.

`Frame.build` refuses a null value, so `sparse_coverage_frame` stands in for one with missing rows.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from common.materialisation.frame_ref import FrameRef
from common.materialisation.trace import MaterialisationTrace
from dfo_frame_grammar import Frame

if TYPE_CHECKING:
    from common.materialisation.store import MaterialisationStore

_UNIT_USD = "dcid:USDollar"
_UNIT_PERCENT = "dcid:Percent"

_STAT_VAR_ODA_DISBURSED = "dcid:OfficialDevelopmentAssistanceNet_Disbursement"
_STAT_VAR_ODA_RECEIVED = "dcid:OfficialDevelopmentAssistanceNet_Received"
_STAT_VAR_GNI = "dcid:GrossNationalIncome"
_STAT_VAR_ODA_BILATERAL = "dcid:OdaBilateralGrossDisbursement"
_STAT_VAR_ODA_IMPUTED_MULTILATERAL = "dcid:OdaImputedMultilateralGrossDisbursement"

# Plausible figures in USD, which answer no real question.
_ODA_DISBURSED_BY_DONOR_YEAR: dict[tuple[str, str], float] = {
    ("dcid:USA", "2021"): 47_805_000_000.0,
    ("dcid:USA", "2022"): 55_303_000_000.0,
    ("dcid:USA", "2023"): 63_575_000_000.0,
    ("dcid:GBR", "2021"): 15_688_000_000.0,
    ("dcid:GBR", "2022"): 15_694_000_000.0,
    ("dcid:GBR", "2023"): 19_073_000_000.0,
    ("dcid:FRA", "2021"): 15_476_000_000.0,
    ("dcid:FRA", "2022"): 15_942_000_000.0,
    ("dcid:FRA", "2023"): 15_366_000_000.0,
    ("dcid:DEU", "2021"): 33_269_000_000.0,
    ("dcid:DEU", "2022"): 35_037_000_000.0,
    ("dcid:DEU", "2023"): 36_680_000_000.0,
    ("dcid:JPN", "2021"): 17_631_000_000.0,
    ("dcid:JPN", "2022"): 17_463_000_000.0,
    ("dcid:JPN", "2023"): 19_640_000_000.0,
}

_ODA_SHARE_OF_GNI_BY_DONOR_YEAR: dict[tuple[str, str], float] = {
    ("dcid:USA", "2022"): 0.0022,
    ("dcid:USA", "2023"): 0.0024,
    ("dcid:GBR", "2022"): 0.0051,
    ("dcid:GBR", "2023"): 0.0058,
    ("dcid:FRA", "2022"): 0.0056,
    ("dcid:FRA", "2023"): 0.0050,
}

_ODA_RECEIVED_BY_RECIPIENT_YEAR: dict[tuple[str, str], float] = {
    ("dcid:KEN", "2021"): 3_115_000_000.0,
    ("dcid:KEN", "2022"): 2_939_000_000.0,
    ("dcid:KEN", "2023"): 3_302_000_000.0,
    ("dcid:ETH", "2021"): 5_223_000_000.0,
    ("dcid:ETH", "2023"): 4_871_000_000.0,
    ("dcid:BGD", "2022"): 3_886_000_000.0,
    ("dcid:BGD", "2023"): 4_015_000_000.0,
    ("dcid:HTI", "2021"): 1_207_000_000.0,
    ("dcid:HTI", "2022"): 1_344_000_000.0,
}

_GNI_BY_DONOR_YEAR: dict[tuple[str, str], float] = {
    ("dcid:USA", "2022"): 25_130_000_000_000.0,
    ("dcid:USA", "2023"): 26_486_000_000_000.0,
    ("dcid:GBR", "2022"): 3_076_000_000_000.0,
    ("dcid:GBR", "2023"): 3_290_000_000_000.0,
    ("dcid:FRA", "2022"): 2_846_000_000_000.0,
    ("dcid:FRA", "2023"): 3_030_000_000_000.0,
}

_ODA_SINGLE_REPORTER_TIME_SERIES: dict[str, float] = {
    "2017": 34_990_000_000.0,
    "2018": 34_728_000_000.0,
    "2019": 34_620_000_000.0,
    "2020": 35_575_000_000.0,
    # 2021 is absent: an interior gap `growth` computes across and reports.
    "2022": 55_303_000_000.0,
    "2023": 63_575_000_000.0,
    "2024": 65_000_000_000.0,
}


def plain_single_unit_frame() -> Frame:
    return Frame.build(
        role_keys=["reporter"],
        rows=[
            {
                "stat_var": _STAT_VAR_ODA_DISBURSED,
                "reporter": donor,
                "time_period": year,
                "value": value,
                "unit": _UNIT_USD,
            }
            for (donor, year), value in _ODA_DISBURSED_BY_DONOR_YEAR.items()
        ],
    )


def multi_unit_frame() -> Frame:
    """ODA in USD beside ODA as a share of GNI, so a verb has to refuse or pick a unit."""
    rows = [
        {
            "stat_var": _STAT_VAR_ODA_DISBURSED,
            "reporter": donor,
            "time_period": year,
            "value": value,
            "unit": _UNIT_USD,
        }
        for (donor, year), value in _ODA_DISBURSED_BY_DONOR_YEAR.items()
        if year in ("2022", "2023") and donor in ("dcid:USA", "dcid:GBR", "dcid:FRA")
    ]
    rows += [
        {
            "stat_var": _STAT_VAR_ODA_DISBURSED,
            "reporter": donor,
            "time_period": year,
            "value": value,
            "unit": _UNIT_PERCENT,
        }
        for (donor, year), value in _ODA_SHARE_OF_GNI_BY_DONOR_YEAR.items()
    ]
    return Frame.build(role_keys=["reporter"], rows=rows)


def sparse_coverage_frame() -> Frame:
    return Frame.build(
        role_keys=["recipient"],
        rows=[
            {
                "stat_var": _STAT_VAR_ODA_RECEIVED,
                "recipient": recipient,
                "time_period": year,
                "value": value,
                "unit": _UNIT_USD,
            }
            for (recipient, year), value in _ODA_RECEIVED_BY_RECIPIENT_YEAR.items()
        ],
    )


def join_compatible_frame_pair() -> tuple[Frame, Frame]:
    donors_years = tuple(_GNI_BY_DONOR_YEAR)
    oda = Frame.build(
        role_keys=["reporter"],
        rows=[
            {
                "stat_var": _STAT_VAR_ODA_DISBURSED,
                "reporter": donor,
                "time_period": year,
                "value": _ODA_DISBURSED_BY_DONOR_YEAR[donor, year],
                "unit": _UNIT_USD,
            }
            for donor, year in donors_years
        ],
    )
    gni = Frame.build(
        role_keys=["reporter"],
        rows=[
            {
                "stat_var": _STAT_VAR_GNI,
                "reporter": donor,
                "time_period": year,
                "value": value,
                "unit": _UNIT_USD,
            }
            for (donor, year), value in _GNI_BY_DONOR_YEAR.items()
        ],
    )
    return oda, gni


_ODA_BILATERAL_FRA_GTM_BY_YEAR: dict[str, float] = {
    str(year): 4_000_000.0 + 250_000.0 * (year - 2010) for year in range(2010, 2025)
}
_ODA_IMPUTED_MULTILATERAL_FRA_GTM_BY_YEAR: dict[str, float] = {
    str(year): 1_500_000.0 + 100_000.0 * (year - 2011) for year in range(2011, 2024)
}


def two_source_sum_frame_pair() -> tuple[Frame, Frame]:
    bilateral = Frame.build(
        role_keys=["donor", "recipient"],
        rows=[
            {
                "stat_var": _STAT_VAR_ODA_BILATERAL,
                "donor": "dcid:FRA",
                "recipient": "dcid:GTM",
                "time_period": year,
                "value": value,
                "unit": _UNIT_USD,
                "provenance": "dcid:OECD_CRS",
                "measurementMethod": "dcid:Reported",
            }
            for year, value in _ODA_BILATERAL_FRA_GTM_BY_YEAR.items()
        ],
    )
    imputed = Frame.build(
        role_keys=["donor", "recipient"],
        rows=[
            {
                "stat_var": _STAT_VAR_ODA_IMPUTED_MULTILATERAL,
                "donor": "dcid:FRA",
                "recipient": "dcid:GTM",
                "time_period": year,
                "value": value,
                "unit": _UNIT_USD,
                "provenance": "dcid:ONE_ImputedMultilateral",
                "measurementMethod": "dcid:Modelled",
            }
            for year, value in _ODA_IMPUTED_MULTILATERAL_FRA_GTM_BY_YEAR.items()
        ],
    )
    return bilateral, imputed


def time_series_with_gap_year_frame() -> Frame:
    return Frame.build(
        role_keys=["reporter"],
        rows=[
            {
                "stat_var": _STAT_VAR_ODA_DISBURSED,
                "reporter": "dcid:USA",
                "time_period": year,
                "value": value,
                "unit": _UNIT_USD,
            }
            for year, value in _ODA_SINGLE_REPORTER_TIME_SERIES.items()
        ],
    )


def _fixture_ref(name: str) -> FrameRef:
    """apis mints real ids, so this only satisfies `FrameRef`'s patterns."""
    digest = hashlib.sha256(name.encode()).hexdigest()[:32]
    return FrameRef(spec_id=f"spec_{digest}", content_version=f"cv_{digest}")


def _fixture_trace(name: str, frame: Frame) -> MaterialisationTrace:
    ref = _fixture_ref(name)
    source_revisions: tuple[Mapping[str, object], ...] = (
        {"source": "fixture_finance_ledger", "revision": "2026-08-01"},
    )
    facets: tuple[Mapping[str, object], ...] = (
        {"axis": "unit", "ref": _UNIT_USD, "basis": "declared_default"},
    )
    return MaterialisationTrace(
        upstream_trace={
            "applied_window": None,
            "graph_revision": "rev_fixture_2026_08_01",
            "source_revisions": list(source_revisions),
            "resolved_stat_vars": [
                {
                    "ref": _STAT_VAR_ODA_DISBURSED,
                    "roles": ["reporter"],
                    "observation_count": frame.num_rows,
                }
            ],
            "facets": list(facets),
            "normalisations": [],
            "conversion": None,
            "materialiser_build": "fixture@#36",
            "capability_version": "cap_fixture_1",
        },
        spec_id=ref.spec_id,
        content_version=ref.content_version,
    )


@dataclass(frozen=True, kw_only=True)
class SeededFixtures:
    plain_single_unit: dict[str, str]
    multi_unit: dict[str, str]
    sparse_coverage: dict[str, str]
    join_pair: tuple[dict[str, str], dict[str, str]]
    time_series_with_gap: dict[str, str]
    sum_pair: tuple[dict[str, str], dict[str, str]]


async def seed_fixture_store(store: MaterialisationStore) -> SeededFixtures:
    plain_frame = plain_single_unit_frame()
    multi_frame = multi_unit_frame()
    sparse_frame = sparse_coverage_frame()
    oda_frame, gni_frame = join_compatible_frame_pair()
    time_series_frame = time_series_with_gap_year_frame()
    bilateral_frame, imputed_frame = two_source_sum_frame_pair()

    plain_ref = _fixture_ref("plain_single_unit")
    await store.put(
        plain_ref,
        frame=plain_frame,
        trace=_fixture_trace("plain_single_unit", plain_frame),
        writer="fixtures",
    )

    multi_unit_ref = _fixture_ref("multi_unit")
    await store.put(
        multi_unit_ref,
        frame=multi_frame,
        trace=_fixture_trace("multi_unit", multi_frame),
        writer="fixtures",
    )

    sparse_ref = _fixture_ref("sparse_coverage")
    await store.put(
        sparse_ref,
        frame=sparse_frame,
        trace=_fixture_trace("sparse_coverage", sparse_frame),
        writer="fixtures",
    )

    oda_ref = _fixture_ref("join_pair_oda")
    await store.put(
        oda_ref,
        frame=oda_frame,
        trace=_fixture_trace("join_pair_oda", oda_frame),
        writer="fixtures",
    )
    gni_ref = _fixture_ref("join_pair_gni")
    await store.put(
        gni_ref,
        frame=gni_frame,
        trace=_fixture_trace("join_pair_gni", gni_frame),
        writer="fixtures",
    )

    time_series_ref = _fixture_ref("time_series_with_gap")
    await store.put(
        time_series_ref,
        frame=time_series_frame,
        trace=_fixture_trace("time_series_with_gap", time_series_frame),
        writer="fixtures",
    )

    bilateral_ref = _fixture_ref("sum_pair_bilateral")
    await store.put(
        bilateral_ref,
        frame=bilateral_frame,
        trace=_fixture_trace("sum_pair_bilateral", bilateral_frame),
        writer="fixtures",
    )
    imputed_ref = _fixture_ref("sum_pair_imputed")
    await store.put(
        imputed_ref,
        frame=imputed_frame,
        trace=_fixture_trace("sum_pair_imputed", imputed_frame),
        writer="fixtures",
    )

    return SeededFixtures(
        plain_single_unit={
            "spec_id": plain_ref.spec_id,
            "content_version": plain_ref.content_version,
        },
        multi_unit={
            "spec_id": multi_unit_ref.spec_id,
            "content_version": multi_unit_ref.content_version,
        },
        sparse_coverage={
            "spec_id": sparse_ref.spec_id,
            "content_version": sparse_ref.content_version,
        },
        join_pair=(
            {"spec_id": oda_ref.spec_id, "content_version": oda_ref.content_version},
            {"spec_id": gni_ref.spec_id, "content_version": gni_ref.content_version},
        ),
        time_series_with_gap={
            "spec_id": time_series_ref.spec_id,
            "content_version": time_series_ref.content_version,
        },
        sum_pair=(
            {"spec_id": bilateral_ref.spec_id, "content_version": bilateral_ref.content_version},
            {"spec_id": imputed_ref.spec_id, "content_version": imputed_ref.content_version},
        ),
    )
