"""Resolve a saved frame to the exact canonical version certified by dfo-apis."""

from __future__ import annotations

import re
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Protocol

import httpx2

from common.apis.components import DATASET_ID, VERSION_ID
from common.apis.errors import RESPONSE_INVALID, ApisCallError, LiveApisError
from common.apis.identity_view import definition_window
from common.apis.parsers import error_from, invalid, json_object, text
from common.materialisation.frame_ref import FrameRef

DATASET_ROUTE = "/v2/datasets/{dataset_id}"
REFERENCE_ROUTE = "/internal/presentation/datasets/{dataset_id}/versions/{version_id}/reference"
RECIPE_ROUTE = "/internal/presentation/datasets/{dataset_id}/versions/{version_id}/recipe"
_REPLAY_KEY = re.compile(r"rpk_[0-9a-f]{32}")
_RECIPE_FIELDS = {
    "schema_version",
    "normal_form_hash",
    "replay_key",
    "execution_identity",
    "tree",
    "roots",
    "anchor",
    "left_out",
}
OPS_ID = re.compile(r"ops_[0-9a-f]{32}")
_OLD_VERSION = re.compile(r"ocv_[0-9a-f]{32}")
_PERIOD = re.compile(r"[0-9]+")
_saved_references: ContextVar[dict[tuple[str, str], FrameRef] | None] = ContextVar(
    "saved_references_for_call", default=None
)


@contextmanager
def saved_references_for_call() -> Generator[None]:
    """Share authenticated exact pairs with row readers inside one call."""
    token = _saved_references.set({})
    try:
        yield
    finally:
        _saved_references.reset(token)


def certified_saved_frame(spec_id: str, content_version: str) -> FrameRef | None:
    """The version already certified for this pair in the enclosing call."""
    held = _saved_references.get()
    return None if held is None else held.get((spec_id, content_version))


class _Sender(Protocol):
    async def request(
        self,
        method: str,
        path: str,
        *,
        route: str,
        headers: Mapping[str, str] | None = None,
        retry: bool = True,
    ) -> httpx2.Response: ...


async def read_saved_frame(
    sender: _Sender, frame: FrameRef, *, headers: Mapping[str, str] | None = None
) -> FrameRef:
    """Read the certified canonical pair for the exact saved pair, without redirects."""
    answer = await _reference(sender, frame, headers=headers)
    body = json_object(answer, "saved frame reference")
    if body.keys() != {"dataset", "version"}:
        raise invalid(answer, "saved frame reference")
    canonical = _canonical_pair(answer, body)
    if (held := _saved_references.get()) is not None:
        held[(frame.spec_id, frame.content_version)] = canonical
    return canonical


async def read_saved_recipe(sender: _Sender, frame: FrameRef) -> dict[str, Any] | None:
    """Read the replay record attached to the original archive pair."""
    dataset, version = frame.spec_id, frame.content_version
    if not OPS_ID.fullmatch(dataset) or not _OLD_VERSION.fullmatch(version):
        raise LiveApisError(
            status=None, code=RESPONSE_INVALID, retryable=False, detail="Invalid saved recipe pair"
        )
    path = RECIPE_ROUTE.format(dataset_id=dataset, version_id=version)
    answer = await _exact_read(sender, path, route=RECIPE_ROUTE, what="saved recipe")
    body = json_object(answer, "saved recipe")
    if body.keys() != {"dataset", "version", "recipe"} or (body["dataset"], body["version"]) != (
        dataset,
        version,
    ):
        raise invalid(answer, "saved recipe")
    recipe = body["recipe"]
    if recipe is None:
        return None
    if (
        not isinstance(recipe, dict)
        or recipe.keys() - {"frozen"} != _RECIPE_FIELDS
        or not _REPLAY_KEY.fullmatch(text(recipe.get("replay_key")) or "")
        or type(recipe.get("schema_version")) is not int
        or recipe["schema_version"] not in {1, 2}
        or not isinstance(recipe.get("tree"), dict)
        or not isinstance(recipe.get("roots"), list)
        or (recipe["anchor"] is not None and not isinstance(recipe["anchor"], dict))
        or (recipe["left_out"] is not None and not isinstance(recipe["left_out"], dict))
    ):
        raise invalid(answer, "saved recipe")
    return recipe


@dataclass(frozen=True, kw_only=True)
class FrameTiming:
    """The version certified by dfo-apis and the timing facts of its inputs."""

    canonical: FrameRef
    periods: frozenset[str]
    window: Mapping[str, Any] | None


async def read_frame_timing(sender: _Sender, frame: FrameRef) -> FrameTiming:
    """Read the certified frame's periods and definition window with one refresh grant."""
    answer = await _reference(sender, frame, expand_timing=True)
    body = json_object(answer, "saved frame timing")
    timing = body.get("timing")
    if body.keys() != {"dataset", "version", "timing"} or not isinstance(timing, Mapping):
        raise invalid(answer, "saved frame timing")
    periods, window = timing.get("periods"), timing.get("window")
    if (
        timing.keys() != {"periods", "window"}
        or not isinstance(periods, list)
        or any(not isinstance(period, str) or not _PERIOD.fullmatch(period) for period in periods)
        or (window is not None and not _is_window(window))
    ):
        raise invalid(answer, "saved frame timing")
    try:
        ordered = [str(year) for year in sorted({int(period) for period in periods})]
    except ValueError:
        raise invalid(answer, "saved frame timing periods") from None
    if periods != ordered:
        raise invalid(answer, "saved frame timing periods")
    return FrameTiming(
        canonical=_canonical_pair(answer, body),
        periods=frozenset(periods),
        window=definition_window(window),
    )


def _is_window(window: object) -> bool:
    if not isinstance(window, Mapping) or window.keys() - {"kind", "from", "to", "include"}:
        return False
    start, end = window.get("from"), window.get("to")
    include = window.get("include", [])
    if not isinstance(include, list) or any(
        flag not in ("partial", "projected") for flag in include
    ):
        return False
    match window.get("kind"):
        case "range":
            return (start is not None or end is not None) and all(
                year is None or type(year) is int for year in (start, end)
            )
        case "all" | "latest":
            return start is None and end is None
        case _:
            return False


async def _reference(
    sender: _Sender,
    frame: FrameRef,
    *,
    headers: Mapping[str, str] | None = None,
    expand_timing: bool = False,
) -> httpx2.Response:
    dataset, version = frame.spec_id, frame.content_version
    if not (
        (DATASET_ID.fullmatch(dataset) and VERSION_ID.fullmatch(version))
        or (OPS_ID.fullmatch(dataset) and _OLD_VERSION.fullmatch(version))
    ):
        raise LiveApisError(
            status=None, code=RESPONSE_INVALID, retryable=False, detail="Invalid saved frame pair"
        )
    path = REFERENCE_ROUTE.format(dataset_id=dataset, version_id=version)
    if expand_timing:
        path += "?expand=timing"
    return await _exact_read(
        sender, path, route=REFERENCE_ROUTE, what="saved frame reference", headers=headers
    )


async def _exact_read(
    sender: _Sender,
    path: str,
    *,
    route: str,
    what: str,
    headers: Mapping[str, str] | None = None,
) -> httpx2.Response:
    try:
        answer = await sender.request("GET", path, route=route, headers=headers, retry=False)
    except ApisCallError as exc:
        if exc.status is not None and 300 <= exc.status < 400:
            raise LiveApisError(
                status=exc.status,
                code=RESPONSE_INVALID,
                retryable=False,
                detail=f"The {what} cannot redirect",
            ) from None
        raise
    if answer.is_redirect:
        raise invalid(answer, what)
    if answer.status_code != httpx2.codes.OK:
        if answer.is_success:
            raise invalid(answer, what)
        raise error_from(answer)
    return answer


def _canonical_pair(answer: httpx2.Response, body: Mapping[str, Any]) -> FrameRef:
    canonical, pinned = text(body.get("dataset")), text(body.get("version"))
    if (
        canonical is None
        or pinned is None
        or not DATASET_ID.fullmatch(canonical)
        or not VERSION_ID.fullmatch(pinned)
    ):
        raise invalid(answer, "saved frame reference")
    return FrameRef(spec_id=canonical, content_version=pinned)


def redirected_dataset(
    origin: httpx2.URL, location: str | None, asked: str, *, options: bool = False
) -> str | None:
    """The canonical Spec of one same-origin dataset or options redirect."""
    if not location:
        return None
    try:
        target = origin.join(location)
    except (httpx2.InvalidURL, ValueError):
        return None
    suffix = "/options" if options else ""
    canonical = target.path.removesuffix(suffix).rsplit("/", 1)[-1]
    if (
        (target.scheme, target.host, target.port) != (origin.scheme, origin.host, origin.port)
        or target.userinfo
        or sorted(target.params.multi_items()) != sorted(origin.params.multi_items())
        or target.fragment
        or canonical == asked
        or not DATASET_ID.fullmatch(canonical)
        or target.path != DATASET_ROUTE.format(dataset_id=canonical) + suffix
    ):
        return None
    return canonical
