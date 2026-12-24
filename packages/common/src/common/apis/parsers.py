from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast
from urllib.parse import quote

import httpx2

from common.apis.errors import RESPONSE_INVALID, LiveApisError
from common.apis.models import (
    DatasetVersion,
    FramePair,
    RenderingName,
    StatedScopeEntry,
    StatedScopeReading,
)
from common.apis.v2_problem import read_v2_problem
from common.http import parse_problem_json, stated_wait_s


def segment(value: str) -> str:
    """`value` as one URL path segment, so an id cannot alter the route."""
    return quote(value, safe="")


def text(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def dataset_ref_id(value: object) -> str | None:
    """The `id` of a `/v2` `DatasetRef` (`{"id", "href"}`), the `dataset` member of a
    version's facts, a job and a component's source; `None` for any other value."""
    return text(value.get("id")) if isinstance(value, Mapping) else None


# The statuses below 500 of a call that can pass later: a request timeout and rate limited.
TRANSIENT_STATUSES = frozenset({408, 429})


def transient_status(status: int) -> bool:
    """Whether a call answered `status` with no problem document can pass later, by the
    contract's rule: 408, 429 and every 5xx can, and any other 4xx stops."""
    return status >= 500 or status in TRANSIENT_STATUSES


def error_from(response: httpx2.Response) -> LiveApisError:
    """The error `response`, a non-2xx answer, states: its problem document's code,
    retryability and detail, a `/v2` problem read by its `action` (`v2_problem_error`),
    else its status (`transient_status`) and the wait its `Retry-After` states."""
    if (v2 := v2_problem_error(response)) is not None:
        return v2
    problem = parse_problem_json(response.content)
    if problem is None:
        status = response.status_code
        return LiveApisError(
            status=status,
            code=None,
            retryable=transient_status(status),
            retry_after_s=stated_wait_s(response.headers),
        )
    return LiveApisError(
        status=response.status_code,
        code=text(problem.get("code")),
        retryable=problem["retryable"],
        constraint_id=text(problem.get("constraint_id")),
        detail=text(problem.get("detail")),
    )


def v2_problem_error(response: httpx2.Response) -> LiveApisError | None:
    """The error a `/v2` problem document `response` carries (`read_v2_problem`); `None` for
    any other body. It is retryable when the problem's action is `retry`."""
    problem = read_v2_problem(
        response.content,
        status=response.status_code,
        retry_after=response.headers.get("Retry-After"),
    )
    if problem is None:
        return None
    return LiveApisError(
        status=response.status_code,
        code=problem.code,
        retryable=problem.retryable,
        detail=problem.detail,
        cause=problem.cause,
        pointer=problem.pointer,
        parameter=problem.parameter,
        alternatives=problem.alternatives,
        action=problem.action,
        retry_after_s=problem.retry_after_s,
        problem=problem,
    )


def invalid(response: httpx2.Response, what: str) -> LiveApisError:
    return LiveApisError(
        status=response.status_code,
        code=RESPONSE_INVALID,
        retryable=False,
        detail=f"{what} is outside the contract",
    )


def json_object(response: httpx2.Response, what: str) -> dict[str, Any]:
    try:
        parsed = response.json()
    except ValueError:
        parsed = None
    if not isinstance(parsed, dict):
        raise invalid(response, what)
    return parsed


def frame_pair(value: object) -> FramePair | None:
    if not isinstance(value, Mapping):
        return None
    spec_id, content_version = text(value.get("spec_id")), text(value.get("content_version"))
    if spec_id is None or content_version is None:
        return None
    return FramePair(spec_id=spec_id, content_version=content_version)


def _dataset_version(item: dict[str, Any]) -> DatasetVersion | None:
    """One entry of the versions answer, or `None` when it is outside the contract:
    no `content_version`, a `rendering` that is none of the four, a `groupby` present on
    anything but a `groupby` rendering, or a `without_party_totals` that is not a
    boolean. apis leaves a false `without_party_totals` out, and a
    `without_party_totals` rendering implies it. apis also leaves out the
    `enrichment_stamp` of a version that has none."""
    content_version = text(item.get("content_version"))
    base_content_version = text(item.get("base_content_version"))
    groupby = item.get("groupby")
    without_party_totals = item.get("without_party_totals", False)
    stamp = text(item.get("enrichment_stamp"))
    if content_version is None or not isinstance(without_party_totals, bool):
        return None
    match item.get("rendering"):
        case "groupby" if isinstance(groupby, dict):
            return DatasetVersion(
                content_version,
                base_content_version,
                "groupby",
                groupby,
                without_party_totals,
                enrichment_stamp=stamp,
            )
        case "without_party_totals" if groupby is None:
            return DatasetVersion(
                content_version,
                base_content_version,
                "without_party_totals",
                None,
                True,
                enrichment_stamp=stamp,
            )
        case ("plain" | "not_recorded") as rendering if groupby is None:
            return DatasetVersion(
                content_version, base_content_version, rendering, None, enrichment_stamp=stamp
            )
    return None


def versions_page(response: httpx2.Response) -> tuple[list[DatasetVersion], str | None]:
    """One page of the versions answer and the cursor that continues it, `None` on
    the complete page. A page that is not complete must list a version and name a
    cursor."""
    body = json_object(response, "versions answer")
    items, complete, cursor = body.get("versions"), body.get("complete"), body.get("next_cursor")
    if not isinstance(items, list) or not isinstance(complete, bool):
        raise invalid(response, "versions answer")
    if complete != (cursor is None) or (not complete and (text(cursor) is None or not items)):
        raise invalid(response, "versions answer")
    page: list[DatasetVersion] = []
    for item in items:
        version = _dataset_version(item) if isinstance(item, dict) else None
        if version is None:
            raise invalid(response, "versions answer")
        page.append(version)
    return page, text(cursor)


def stated_scope_reading(value: object) -> StatedScopeReading | None:
    """One reading of the stated scope answer, or `None` when it is outside the
    contract: entries each naming an axis, an option and the words of a text origin, a
    bool `total` and `sums_providers`, and mentions that are option ids."""
    if not isinstance(value, dict):
        return None
    entries, total, mentions = value.get("entries"), value.get("total"), value.get("mentions")
    sums_providers = value.get("sums_providers")
    years, projection = value.get("named_years", []), value.get("projection", False)
    if (
        not isinstance(entries, list)
        or not isinstance(total, bool)
        or not isinstance(sums_providers, bool)
        or not isinstance(projection, bool)
        or not isinstance(years, list)
    ):
        return None
    named_years = [year for year in years if type(year) is int]
    if len(named_years) != len(years):
        return None
    named = [text(mention) for mention in mentions] if isinstance(mentions, list) else None
    if named is None or None in named:
        return None
    read: list[StatedScopeEntry] = []
    for entry in entries:
        origin = entry.get("origin") if isinstance(entry, dict) else None
        axis = text(entry.get("axis")) if isinstance(entry, dict) else None
        option_id = text(entry.get("option_id")) if isinstance(entry, dict) else None
        words = text(origin.get("text")) if isinstance(origin, dict) else None
        if axis is None or option_id is None or words is None:
            return None
        read.append(StatedScopeEntry(axis=axis, option_id=option_id, words=words))
    return StatedScopeReading(
        entries=tuple(read),
        total=total,
        sums_providers=sums_providers,
        mentions=tuple(m for m in named if m is not None),
        named_years=tuple(named_years),
        projection=projection,
    )


def rendering_name(body: Mapping[str, Any]) -> RenderingName | None:
    """The rendering name answer, or `None` when it is outside the contract, which a
    name whose file dfo-apis does not state as `current` is."""
    spec_id, frame_version = text(body.get("spec_id")), text(body.get("frame_version"))
    content_version, rendering = text(body.get("content_version")), body.get("rendering")
    digest, stamp = body.get("artifact_digest"), body.get("enrichment_stamp")
    artifact_rendering = body.get("artifact_rendering")
    if (
        spec_id is None
        or frame_version is None
        or content_version is None
        or not isinstance(rendering, dict)
        or not isinstance(digest, str | None)
        or not isinstance(stamp, str | None)
        or not isinstance(artifact_rendering, dict | None)
        or body.get("current") is not True
    ):
        return None
    return RenderingName(
        spec_id,
        frame_version,
        content_version,
        rendering,
        digest,
        stamp,
        None if artifact_rendering is None else cast("dict[str, Any]", artifact_rendering),
    )


def required_frame(response: httpx2.Response, value: object, what: str) -> FramePair:
    frame = frame_pair(value)
    if frame is None:
        raise invalid(response, what)
    return frame
