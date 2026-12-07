"""A composite frame's components, as a `get_data` manifest's trace lists them, and the
years they serve.

dfo-apis mints a composite definition (bilateral plus imputed multilateral aid, say)
as one frame whose rows each belong to one component, and lists the components under
the manifest's `trace.components`. Readers use `manifest_components`, and state the
years a component serves through `year_spans` and `years_of`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

# The trace member a composite frame's components sit under; absent for one table.
COMPONENTS_KEY = "components"


class ManifestComponent(BaseModel):
    """One entry of the manifest's `trace.components`.

    A composite definition binds a declared composite provenance, which no graph node
    holds, and apis mints the frame from the tables its components name. Stacked
    components share years and each row is one component's; spliced ones
    serve disjoint years. `role` names what the component holds, `provenance` the
    table it was read from, `periods` the years it serves as closed spans,
    `dropped_years` the years left out of it, `stat_vars` its members, `rows` its rows
    in the frame and `zero_rows` how many are zeros written where a table reads
    absence as zero. A field apis adds later is dropped.
    """

    model_config = ConfigDict(extra="ignore")
    role: str
    provenance: str | None = None
    content_version: str | None = None
    periods: list[tuple[int, int]] = Field(default_factory=list)
    dropped_years: list[int] = Field(default_factory=list)
    stat_vars: list[str] = Field(default_factory=list)
    rows: int = 0
    zero_rows: int = 0
    warnings: list[str] = Field(default_factory=list)


_COMPONENTS = TypeAdapter(list[ManifestComponent])


def manifest_components(trace: Mapping[str, object]) -> list[ManifestComponent]:
    """The components a manifest's `trace` says its frame was minted from, in apis'
    order; none for a frame of one table.

    Raises:
        pydantic.ValidationError: When the trace lists them in another shape.
    """
    return _COMPONENTS.validate_python(trace.get(COMPONENTS_KEY) or [])


def years_of(periods: Iterable[tuple[int, int]]) -> set[int]:
    """Every year the closed spans `periods` hold."""
    return {year for first, last in periods for year in range(first, last + 1)}


def year_spans(years: Iterable[int]) -> list[tuple[int, int]]:
    """`years`, sorted and distinct, as closed runs of consecutive years."""
    spans: list[tuple[int, int]] = []
    for year in sorted(set(years)):
        if spans and year == spans[-1][1] + 1:
            spans[-1] = (spans[-1][0], year)
        else:
            spans.append((year, year))
    return spans
