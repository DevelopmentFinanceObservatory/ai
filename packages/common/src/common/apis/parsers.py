from __future__ import annotations

from collections.abc import Mapping
from typing import Any
from urllib.parse import quote

import httpx2

from common.apis.errors import RESPONSE_INVALID, LiveApisError
from common.apis.identity_view import is_version_2
from common.apis.models import (
    FramePair,
    StatedScopeEntry,
    StatedScopeReading,
)
from common.apis.v2_problem import read_v2_problem
from common.http import stated_wait_s


def segment(value: str) -> str:
    """Quoted, so an id cannot alter the route."""
    return quote(value, safe="")


def text(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def dataset_ref_id(value: object) -> str | None:
    return text(value.get("id")) if isinstance(value, Mapping) else None


DEFAULT_RETRY_AFTER_S = 5.0


def problem_json(response: httpx2.Response) -> Mapping[str, Any] | None:
    try:
        body = response.json()
    except ValueError:
        return None
    return body if isinstance(body, Mapping) else None


def retry_after_s(response: httpx2.Response) -> float:
    """`DEFAULT_RETRY_AFTER_S` without a readable header."""
    try:
        return max(float(response.headers.get("retry-after", "")), 0.0)
    except ValueError:
        return DEFAULT_RETRY_AFTER_S


TRANSIENT_STATUSES = frozenset({408, 429})


def transient_status(status: int) -> bool:
    """For an answer with no problem document. Any 4xx but 408 and 429 stops."""
    return status >= 500 or status in TRANSIENT_STATUSES


def error_from(response: httpx2.Response) -> LiveApisError:
    if (v2 := v2_problem_error(response)) is not None:
        return v2
    return LiveApisError(
        status=response.status_code,
        code=None,
        retryable=transient_status(response.status_code),
        retry_after_s=stated_wait_s(response.headers),
    )


def v2_problem_error(response: httpx2.Response) -> LiveApisError | None:
    """`None` for a body that is no `/v2` problem."""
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
    """Raises `LiveApisError` (`response_invalid`) when the body is outside the contract."""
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


def frame_pair(value: object) -> FramePair | None:
    if not isinstance(value, Mapping):
        return None
    spec_id, content_version = text(value.get("spec_id")), text(value.get("content_version"))
    if spec_id is None or content_version is None:
        return None
    return FramePair(spec_id=spec_id, content_version=content_version)


def stated_scope_reading(value: object) -> StatedScopeReading | None:
    """`None` when the reading is outside the contract."""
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
