"""DFO's counts of what it holds, read from the Search API's catalogue route.

A failed read gives no count, so every figure quoted comes from a live catalogue.
"""

from __future__ import annotations

from common.service.call_limit import CallDeadline
from pydantic import BaseModel, ConfigDict

from data_mcp.upstream.holder import get_client

_V2_CATALOGUE_ROUTE = "/internal/search/catalogue"

COUNTS_UNAVAILABLE = (
    "DFO's counts of what it holds (indicators, datasets, publishers, countries, aid donors, "
    "recipients and years) are unavailable on this deployment just now."
)


class _YearRange(BaseModel):
    model_config = ConfigDict(extra="ignore")

    first: int
    last: int


class _AidCounts(BaseModel):
    model_config = ConfigDict(extra="ignore")

    donors: int
    recipients: int
    years: _YearRange | None = None


class CatalogueCounts(BaseModel):
    """Global counts from the published catalogue."""

    model_config = ConfigDict(extra="ignore")

    indicators: int
    datasets: int
    publishers: int
    countries: int
    aid: _AidCounts


class _CatalogueBody(BaseModel):
    model_config = ConfigDict(extra="ignore")

    catalogue_version: str
    counts: CatalogueCounts


async def read_catalogue_counts(
    *, deadline: CallDeadline | None = None
) -> tuple[str, CatalogueCounts]:
    """The live catalogue's version and global counts.

    The read is not retried: a 503 means no catalogue is published, which a retry within the same
    call does not change.

    Raises:
        UpstreamError: The route refused, or never answered.
        ValueError: The body did not match the route's shape.
    """
    client = get_client()
    response = await client.request(
        "GET", _V2_CATALOGUE_ROUTE, route=_V2_CATALOGUE_ROUTE, retry=False, deadline=deadline
    )
    body = _CatalogueBody.model_validate(response.json())
    return body.catalogue_version, body.counts


def counts_sentence(counts: CatalogueCounts) -> str:
    aid = counts.aid
    years = f" from {aid.years.first} to {aid.years.last}" if aid.years is not None else ""
    return (
        f"DFO holds {counts.indicators:,} indicators in {counts.datasets:,} datasets from "
        f"{counts.publishers:,} publishers, with data for {counts.countries:,} countries. "
        f"Aid data covers {aid.donors:,} donors and {aid.recipients:,} recipients{years}."
    )


__all__ = [
    "COUNTS_UNAVAILABLE",
    "CatalogueCounts",
    "counts_sentence",
    "read_catalogue_counts",
]
