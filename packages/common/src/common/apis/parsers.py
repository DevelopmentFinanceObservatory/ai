from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast
from urllib.parse import quote

import httpx2

from common.apis.components import DATASET_ID, VERSION_ID
from common.apis.errors import RESPONSE_INVALID, LiveApisError
from common.apis.identity_view import is_version_2
from common.apis.models import (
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


# The wait a retryable answer names when dfo-apis sent none.
DEFAULT_RETRY_AFTER_S = 5.0


def problem_json(response: httpx2.Response) -> Mapping[str, Any] | None:
    """`response`'s JSON object body, `None` when it has none."""
    try:
        body = response.json()
    except ValueError:
        return None
    return body if isinstance(body, Mapping) else None


def retry_after_s(response: httpx2.Response) -> float:
    """The wait `response`'s `Retry-After` header names, `DEFAULT_RETRY_AFTER_S`
    without a readable one."""
    try:
        return max(float(response.headers.get("retry-after", "")), 0.0)
    except ValueError:
        return DEFAULT_RETRY_AFTER_S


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


def stored_dataset(response: httpx2.Response) -> dict[str, Any]:
    """The dataset a 200 of `GET /v2/datasets/{id}` (route 6) states, with its `id` and, where
    it has a public one, its identity version 2 `definition`.

    Raises:
        LiveApisError: The body is outside the contract (`response_invalid`).
    """
    dataset = json_object(response, "dataset")
    if "definition" in dataset:
        return _with_definition(response, dataset)
    if not isinstance(dataset.get("id"), str):
        raise invalid(response, "dataset")
    return dataset


def _with_definition(response: httpx2.Response, dataset: dict[str, Any]) -> dict[str, Any]:
    definition = dataset.get("definition")
    if (
        not isinstance(dataset.get("id"), str)
        or not isinstance(definition, dict)
        or not is_version_2(definition)
    ):
        raise invalid(response, "dataset")
    return dataset


_BASE_FIELDS = {
    "id": str,
    "kind": str,
    "links": dict,
    "as_input": dict,
    "sentence": str,
    "checked_at": str,
    "expires_at": str,
    "whole": dict,
    "variables": int,
    "latest_version": (dict, type(None)),
}


def rolling_definition(response: httpx2.Response) -> dict[str, Any] | None:
    """Only a registered base can be known to be fixed without its public definition."""
    dataset = json_object(response, "dataset")
    dataset_id = response.url.path.rsplit("/", 1)[-1]
    if dataset.get("id") != dataset_id:
        raise invalid(response, "dataset")
    if "definition" in dataset:
        return _with_definition(response, dataset)["definition"]
    links = dataset.get("links")
    if (
        dataset.get("kind") != "base"
        or not DATASET_ID.fullmatch(dataset_id)
        or any(
            key not in _BASE_FIELDS or not isinstance(value, _BASE_FIELDS[key])
            for key, value in dataset.items()
        )
        or (
            "variables" in dataset
            and (type(dataset["variables"]) is not int or dataset["variables"] < 0)
        )
        or not isinstance(links, dict)
        or links.get("versions") != f"/v2/datasets/{dataset_id}/versions"
        or "latest_version" not in dataset
        or not _valid_latest(dataset["latest_version"])
    ):
        raise invalid(response, "dataset")
    return None


def _valid_latest(latest: object) -> bool:
    if latest is None:
        return True
    return (
        isinstance(latest, dict)
        and isinstance(latest.get("id"), str)
        and VERSION_ID.fullmatch(latest["id"]) is not None
        and latest.get("retention") in ("temporary", "kept", "permanent")
        and (latest["retention"] == "temporary") == isinstance(latest.get("expires_at"), str)
        and isinstance(latest.get("built_at"), str)
        and isinstance(latest.get("href"), str)
    )


def frame_pair(value: object) -> FramePair | None:
    if not isinstance(value, Mapping):
        return None
    spec_id, content_version = text(value.get("spec_id")), text(value.get("content_version"))
    if spec_id is None or content_version is None:
        return None
    return FramePair(spec_id=spec_id, content_version=content_version)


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
