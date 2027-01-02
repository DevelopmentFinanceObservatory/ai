"""DFO's counts of what it holds, read from the Search API's catalogue route.

`GET /internal/search/catalogue` and `GET /api/search/catalogue` serve the published search catalogue's counts:
indicators, datasets, publishers, countries, and the donors, recipients and
years of aid data. It answers 503 while no catalogue is published. This
module is data-mcp's one reader of that route. The `sources` tool opens its
catalogue digest with `counts_sentence` and carries the counts in its structured
answer, so `describe("sources")` on `/mcp` quotes them. Studio's `explain_dfo`
(`harness.tools.reference.read_counts`) calls `read_catalogue_counts` and quotes the same
sentence.

A failed read gives no count. `COUNTS_UNAVAILABLE` says so in place of the
sentence, so every figure quoted comes from a live catalogue.
"""

from __future__ import annotations

from common.service.call_limit import CallDeadline
from pydantic import BaseModel, ConfigDict

from data_mcp.upstream.holder import get_client

_V2_CATALOGUE_ROUTE = "/internal/search/catalogue"

# What a model reads in place of the counts when the catalogue could not be read.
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
    """The live catalogue's version and global counts, in one read.

    The read is not retried: a 503 means no catalogue is published, which a
    retry within the same call does not change, and the callers give no
    count rather than wait. `deadline` bounds the read.

    Raises:
        UpstreamError: The route refused, or never answered.
        ValueError: The body did not match the route's shape.
    """
    client = get_client()
    if client.api_readers.native:
        response = await client.request(
            "GET", _V2_CATALOGUE_ROUTE, route=_V2_CATALOGUE_ROUTE, retry=False, deadline=deadline
        )
    else:
        from data_mcp.legacy.sources import read_counts  # noqa: PLC0415 -- load the rollback reader on its own path

        response = await read_counts(client, deadline=deadline)
    body = _CatalogueBody.model_validate(response.json())
    return body.catalogue_version, body.counts


def counts_sentence(counts: CatalogueCounts) -> str:
    """The counts as the sentences a model quotes."""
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
