"""Aid received keyed by `financingRecipient` and GDP keyed by `observationAbout`, for the
tests that pair two frames member by member with `on`, and the answers dfo-apis' runner
recorded for those calls (`runner_replay`).

`FEW` pairs Ethiopia in 2021 and 2022, with GDP alone in 2023; Kenya pairs but shares
no year; Ghana has no GDP row and Nigeria no aid row. `MANY` pairs 30 members in two
years, and leaves 7 members of each side without a partner, past every cap a digest
names its entries under. `WIDE` pairs 40 members in each of 12 years, 480 cells.
`DONORS` is one aid frame keyed by provider and recipient, which the United States
and the United Kingdom each give to Ethiopia and Kenya in 2021 and 2022. `FLOWS` are
two aid frames keyed by provider and recipient in which each column holds each
member once, so `on` pairs the frames in either direction. `paired_bodies` gives the
full and the bounded summary of a pairing of two of these frames, from the pinned
engine.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from dfo_frame_grammar import Frame

from .engine_summaries import bodies
from .runner_replay import recorded_replies

AID = "dcid:Amount_FinancialFlow_Received_Test"
GDP = "dcid:Amount_EconomicActivity_GrossDomesticProduction_Nominal"
RECIPIENT = "financingRecipient"
PROVIDER = "financingProvider"
PLACE = "observationAbout"
US = "country/USA"
UK = "country/GBR"
ON = {RECIPIENT: PLACE}

type Rows = Mapping[str, Mapping[str, float]]


def _country(index: int) -> str:
    return f"country/C{index:02d}"


FEW: tuple[Rows, Rows] = (
    {
        "country/ETH": {"2021": 4.0, "2022": 5.0},
        "country/KEN": {"2022": 3.0},
        "country/GHA": {"2021": 2.0},
    },
    {
        "country/ETH": {"2021": 100.0, "2022": 110.0, "2023": 120.0},
        "country/KEN": {"2020": 90.0},
        "country/NGA": {"2021": 400.0},
    },
)

MANY: tuple[Rows, Rows] = (
    {
        _country(i): {"2021": float(i + 1), "2022": float(2 * i + 1)}
        for i in (*range(30), *range(30, 37))
    },
    {_country(i): {"2021": 100.0 + i, "2022": 110.0 + i} for i in (*range(30), *range(40, 47))},
)


_YEARS = tuple(str(year) for year in range(2011, 2023))

WIDE: tuple[Rows, Rows] = (
    {_country(i): {year: float(i + int(year) - 2010) for year in _YEARS} for i in range(40)},
    {_country(i): {year: 100.0 + i + int(year) - 2010 for year in _YEARS} for i in range(40)},
)


_DONOR_GIFTS: Mapping[str, Mapping[str, float]] = {
    US: {"country/ETH": 10.0, "country/KEN": 6.0},
    UK: {"country/ETH": 4.0, "country/KEN": 3.0},
}


def donors(gifts: Mapping[str, Mapping[str, float]] = _DONOR_GIFTS) -> Frame:
    """`DONORS`: aid from the United States and the United Kingdom to Ethiopia and Kenya
    in 2021 and 2022, keyed by `PROVIDER` and `RECIPIENT`; or aid from each provider of
    `gifts` to each of its recipients, the 2022 value one more than the 2021 one."""
    return Frame.build(
        role_keys=[PROVIDER, RECIPIENT],
        rows=[
            {
                "stat_var": AID,
                PROVIDER: provider,
                RECIPIENT: recipient,
                "time_period": year,
                "value": value + offset,
                "unit": "USDollar",
            }
            for provider, recipients in gifts.items()
            for recipient, value in recipients.items()
            for offset, year in enumerate(("2021", "2022"))
        ],
    )


FLOWS: tuple[tuple[tuple[str, str, float], ...], tuple[tuple[str, str, float], ...]] = (
    (
        ("country/USA", "country/GBR", 1.0),
        ("country/GBR", "country/USA", 2.0),
        ("country/KEN", "country/ETH", 3.0),
    ),
    (
        ("country/GBR", "country/USA", 10.0),
        ("country/USA", "country/GBR", 20.0),
        ("country/ETH", "country/KEN", 30.0),
    ),
)


def flows(rows: tuple[tuple[str, str, float], ...]) -> Frame:
    """Aid in 2021 from each provider to each recipient of `rows`, keyed by both."""
    return Frame.build(
        role_keys=[PROVIDER, RECIPIENT],
        rows=[
            {
                "stat_var": AID,
                PROVIDER: provider,
                RECIPIENT: recipient,
                "time_period": "2021",
                "value": value,
                "unit": "USDollar",
            }
            for provider, recipient, value in rows
        ],
    )


def frame(stat_var: str, column: str, rows: Rows) -> Frame:
    """`stat_var` in US dollars for each member of `column` in each year of `rows`."""
    return Frame.build(
        role_keys=[column],
        rows=[
            {
                "stat_var": stat_var,
                column: member,
                "time_period": year,
                "value": value,
                "unit": "USDollar",
            }
            for member, years in rows.items()
            for year, value in years.items()
        ],
    )


def paired_bodies(verb: str, rows: tuple[Rows, Rows]) -> tuple[dict[str, Any], dict[str, Any]]:
    """The full and the bounded summary the pinned engine states for the paired `verb`
    over `rows` (`engine_summaries.bodies`): aid keyed by `RECIPIENT` paired by `ON` with
    GDP keyed by `PLACE`, aid on the right of a `compare` and on the left of a
    `sum_of`, as the recorded calls send them."""
    aid, gdp = frame(AID, RECIPIENT, rows[0]), frame(GDP, PLACE, rows[1])
    sides = (gdp, aid) if verb == "compare" else (aid, gdp)
    return bodies(verb, dict(zip(("frame_ref", "right_frame_ref"), sides, strict=True)), {"on": ON})


def donor_bodies(
    verb: str, gifts: Mapping[str, Mapping[str, float]] = _DONOR_GIFTS
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The full and the bounded summary the pinned engine states for the paired `verb`
    over `DONORS`, or `donors(gifts)`, the United States on the left and the United
    Kingdom on the right, paired by recipient: one StatVar on both sides of every
    cell."""
    return bodies(
        verb,
        {"frame_ref": donors(gifts)},
        {
            "on": {RECIPIENT: RECIPIENT},
            "left_entity": {PROVIDER: US},
            "right_entity": {PROVIDER: UK},
        },
    )


def _members_with_cells(summary: Mapping[str, Any]) -> int:
    """The members a bounded paired summary pairs in at least one shared period: every
    paired member less those sharing none."""
    bounded = summary["bounded"]
    return bounded["member_count"] - bounded["key_without_shared_period_count"]


def recorded_summary(verb: str, *, members: int) -> dict[str, Any]:
    """The bounded summary of the paired `verb` call dfo-apis' runner recorded whose
    result pairs `members` members in at least one shared period."""
    replies = recorded_replies()
    (summary,) = (
        reply["body"]["summary"]
        for key, reply in replies.items()
        if reply["status"] == 200
        and key.startswith("/api/datasets/analysis {")
        and reply["body"]["summary"]["verb"] == verb
        and reply["body"]["summary"]["parameters"].get("on")
        and _members_with_cells(reply["body"]["summary"]) == members
    )
    return summary
