"""The Graph API's two source doors as the `sources` tool reads them: the wire shapes of
the catalogue and of a dataset's documentation, their refusals, and the lines both
render from."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from datetime import UTC, date, datetime

from common.apis.dcid import DCID_MAX_LENGTH, has_dot_segment, is_dcid
from common.mcp.refusal import shape_mismatch_detail
from common.reading.sentences import first_sentence
from common.service.call_limit import CallDeadline
from fastmcp.tools import ToolResult
from pydantic import BaseModel, ConfigDict

from data_mcp.refusals.refusal import ToolRefusal, from_upstream_error, to_tool_result
from data_mcp.upstream.errors import UpstreamError
from data_mcp.upstream.graph_v2 import DETAIL
from data_mcp.upstream.holder import get_client

logger = logging.getLogger(__name__)


def _utc_today() -> date:
    return datetime.now(UTC).date()


# The clock that decides whether a next release is overdue. Tests replace it.
today: Callable[[], date] = _utc_today
_LEADING_DATE = re.compile(r"(?P<year>\d{4})-(?P<month>\d{2})(?:-(?P<day>\d{2}))?")

CATALOGUE_ROUTE = "/api/graph/sources"
_DOCUMENTATION_ROUTE = "/api/graph/documentation/{dcid}"

# One result, catalogue or documentation, stays under this many characters,
# the same bound `get_skill` puts on a skill body. A catalogue over it drops
# its description sentences first; anything still over is cut at a line break.
RESULT_CAP_CHARS = 32_000


class _Ref(BaseModel):
    model_config = ConfigDict(extra="ignore")

    ref: str
    label: str


class _DataCommons(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str
    label: str


class _Dataset(BaseModel):
    """One Dataset group of the catalogue, with the card facts the catalogue job computed."""

    model_config = ConfigDict(extra="ignore")

    ref: str
    label: str
    description: str | None = None
    license_type: str | None = None
    update_cadence: str | None = None
    years_covered: str | None = None
    source_url: str | None = None


class _Exclusion(BaseModel):
    model_config = ConfigDict(extra="ignore")

    ref: str
    reason: str


class CatalogueEntry(BaseModel):
    model_config = ConfigDict(extra="ignore")

    source: _Ref
    data_commons: _DataCommons
    datasets: list[_Dataset] = []
    exclusions: list[_Exclusion] = []


class _Details(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name_of_source: str | None = None
    publisher: str | None = None
    data_commons: _DataCommons | None = None
    description: str | None = None
    source_url: str | None = None
    source_data_url: str | None = None
    citation: str | None = None


class _License(BaseModel):
    model_config = ConfigDict(extra="ignore")

    type: str | None = None
    url: str | None = None
    update_cadence: str | None = None
    # The day DFO downloaded the data, an ISO 8601 date or timestamp.
    last_update: str | None = None
    # When the publisher's next release is expected, an ISO 8601 month or date.
    next_expected_update: str | None = None


class _ScopeAndUnits(BaseModel):
    model_config = ConfigDict(extra="ignore")

    countries: list[str] = []
    years_covered: str | None = None
    granularity: str | None = None
    currency: str | None = None


class _Methodology(BaseModel):
    model_config = ConfigDict(extra="ignore")

    description: str | None = None


class _Transformation(BaseModel):
    model_config = ConfigDict(extra="ignore")

    transformation: str
    description: str


class _Change(BaseModel):
    model_config = ConfigDict(extra="ignore")

    kind: str
    note: str


class _Release(BaseModel):
    model_config = ConfigDict(extra="ignore")

    date: str
    title: str
    changes: list[_Change] = []


class _DocumentError(BaseModel):
    """A member of the stored document the door holds but could not read."""

    model_config = ConfigDict(extra="ignore")

    member: str
    line: int | None = None
    reason: str


class _Documentation(BaseModel):
    """The fields of the documentation door's `SourceDocumentation` this tool reads."""

    model_config = ConfigDict(extra="ignore")

    details: _Details
    license: _License
    scope_and_units: _ScopeAndUnits = _ScopeAndUnits()
    methodology: _Methodology = _Methodology()
    data_notes: list[str] = []
    transformation_log: list[_Transformation] = []
    version_history: list[_Release] = []
    gaps: list[str] = []
    document_errors: list[_DocumentError] = []


def ref_refusal(ref: str) -> ToolResult | None:
    """A refusal for a ref the documentation door could never serve, or `None`."""
    if not is_dcid(ref) or has_dot_segment(ref):
        return to_tool_result(
            ToolRefusal.request_invalid(
                tool="sources",
                pointer="/ref",
                detail=(
                    f"{ref!r} is not a well-formed dataset ref; expected one or more "
                    "'/'-separated segments of letters, digits, '_', '.', or '-', in at "
                    f"most {DCID_MAX_LENGTH} characters, as the catalogue names them"
                ),
            )
        )
    return None


def refusal_from_upstream(exc: UpstreamError, ref: str | None) -> ToolResult:
    """Map a failed Graph source door read onto the refusal grammar.

    `node_not_held` is the door's answer for a dataset this deployment does
    not hold; `request_invalid` for a node that is not a source. A bare
    `not_found` comes from the platform's router, which answers it for every
    path under a surface this deployment does not mount.
    """
    if exc.code == "node_not_held" and ref is not None:
        refusal = ToolRefusal.node_not_held(
            dcids=[ref], trace_id=exc.trace_id, capability_version=exc.capability_version
        )
    elif exc.code == "request_invalid" and ref is not None:
        refusal = ToolRefusal.request_invalid(
            tool="sources",
            pointer="/ref",
            detail=exc.detail or f"{ref!r} is not a dataset the catalogue names",
            trace_id=exc.trace_id,
            capability_version=exc.capability_version,
        )
    elif exc.code == "not_found":
        refusal = ToolRefusal.capability_unavailable(
            detail="this deployment does not serve the Graph API's source doors",
            trace_id=exc.trace_id,
            capability_version=exc.capability_version,
        )
    else:
        refusal = from_upstream_error(exc, tool="sources")
    return to_tool_result(refusal)


def facts(*values: str | None) -> str:
    """The stated facts of `values`, joined; `""` when none is stated."""
    stated = [value for value in values if value]
    return "; ".join(stated)


def bounded(content: str, *, what: str, cap: int = RESULT_CAP_CHARS) -> str:
    """`content` cut at its last line break under `cap`, with a closing line
    counting the lines left out; `content` itself when it fits."""
    if len(content) <= cap:
        return content
    cut = content.rfind("\n", 0, cap - 200)
    if cut < 0:
        cut = cap - 200
    kept = content[:cut]
    # A cut inside a line leaves that line's rest out too, so it counts as one.
    left = content[cut:].count("\n") + (0 if content[cut] == "\n" else 1)
    return f"{kept}\n[Cut to fit one result: {left} more lines of {what} left out.]"


# The most words of a description's first sentence a line keeps, about 240 characters;
# a run-on sentence past it is cut at a word with " ...", so no dataset line trips `bounded`.
DESCRIPTION_WORDS = 40


def dataset_line(dataset: _Dataset, *, with_description: bool) -> str:
    """`- label [ref] (years; cadence; licence)`, and `with_description` the
    first sentence of its description."""
    stated = facts(dataset.years_covered, dataset.update_cadence, dataset.license_type)
    line = f"- {dataset.label} [{dataset.ref}]"
    if stated:
        line += f" ({stated})"
    if with_description and dataset.description:
        line += f" -- {first_sentence(dataset.description, cap=DESCRIPTION_WORDS)}"
    return line


def superseded_line(entry: CatalogueEntry) -> str | None:
    """The line counting an entry's datasets served through DFO's own version, or `None`."""
    superseded = [x for x in entry.exclusions if x.reason == "superseded_by_dfo"]
    if not superseded:
        return None
    count = len(superseded)
    held = (
        "1 dataset from this publisher is"
        if count == 1
        else f"{count:,} datasets from this publisher are"
    )
    return f"- {held} served through DFO's own version instead."


def release_dates(licence: _License, *, today: date) -> str:
    """The licence's dates, each labelled for what it is: the day DFO downloaded
    the data, and when the publisher's next release is expected. The expected
    date is marked overdue once it falls before `today`, by day for a
    `YYYY-MM-DD` value and by month for a `YYYY-MM` one. A date with no leading
    `YYYY-MM` is not marked. Returns `""` when neither date is stated."""
    downloaded = licence.last_update.split("T", 1)[0] if licence.last_update else None
    expected = licence.next_expected_update
    due = _LEADING_DATE.match(expected) if expected else None
    if due is not None:
        parts = tuple(int(part) for part in due.groups() if part is not None)
        if parts < (today.year, today.month, today.day)[: len(parts)]:
            expected = f"{expected} (overdue)"
    return facts(
        f"Downloaded by DFO {downloaded}" if downloaded else None,
        f"Next release expected {expected}" if expected else None,
    )


async def read_documentation(
    ref: str, *, deadline: CallDeadline | None
) -> _Documentation | ToolResult:
    """One dataset's documentation, or the refusal for a read that failed."""
    client = get_client()
    try:
        if client.v2_graph_enabled:
            response = await client.request(
                "GET", DETAIL, route=DETAIL, params={"id": ref}, deadline=deadline
            )
            body = response.json()
            if isinstance(body, dict) and body.get("id") == ref and body.get("kind") == "source":
                return _Documentation.model_validate(body.get("documentation"))
            return to_tool_result(
                ToolRefusal.request_invalid(
                    tool="sources",
                    pointer="/ref",
                    detail="The ref is not a dataset with documentation.",
                )
            )
        response = await client.request(
            "GET",
            f"/api/graph/documentation/{ref}",
            route=_DOCUMENTATION_ROUTE,
            deadline=deadline,
        )
        return _Documentation.model_validate(response.json())
    except UpstreamError as exc:
        if exc.action is not None and exc.code == "not_found":
            # A `/v2` problem. The routing 404 of a deployment that mounts no `/v2` route
            # carries no `action`.
            return to_tool_result(ToolRefusal.node_not_held(dcids=[ref], trace_id=exc.trace_id))
        return refusal_from_upstream(exc, ref)
    except ValueError as exc:
        return to_tool_result(
            ToolRefusal.upstream_response_unusable(
                detail=shape_mismatch_detail("source documentation", exc, _Documentation)
            )
        )
