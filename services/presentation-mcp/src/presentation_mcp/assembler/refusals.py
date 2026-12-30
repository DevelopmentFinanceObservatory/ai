"""The refusals and request-header constants the platform client builds, with the frame-record helpers that write them."""

from __future__ import annotations

import logging
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import httpx2
from common.apis.parsers import DEFAULT_RETRY_AFTER_S
from common.materialisation.records.record_verdict import RecordVerdict, Verdict
from common.mcp.echoed_text import truncate_value
from common.mcp.refusal import RetryMode

from presentation_mcp.assembler.contract import Refusal
from presentation_mcp.assembler.errors import PlatformError
from presentation_mcp.assembler.tool_schema import (
    COMPONENT_ID_REGEX,
    CONTENT_VERSION_REGEX,
    SPEC_ID_REGEX,
)

logger = logging.getLogger(__name__)

# These match apis' presentation path-parameter checks. They deliberately
# admit well-formed unknown ids so the platform, rather than this client,
# decides whether a referenced component or frame exists.
COMPONENT_ID_PATTERN = re.compile(COMPONENT_ID_REGEX)
_SPEC_ID_PATTERN = re.compile(SPEC_ID_REGEX)
_CONTENT_VERSION_PATTERN = re.compile(CONTENT_VERSION_REGEX)

# The service principal of a first-party read under `/internal/`
# (`PlatformAssembler.request`).
PRINCIPAL_HEADER = "x-dfo-principal"

# The parsed door serves SSE or a buffered body from one route, chosen by
# `Accept`. Every caller here wants the buffered body.
DEFAULT_ACCEPT_HEADER = "application/json"

SleepFn = Callable[[float], Awaitable[None]]


def component_id_refusal(component_id: str) -> Refusal | None:
    """A local refusal for an invalid `component_id` path segment.

    Guards `get_component` and `revise_component`, both of which format
    `_COMPONENT_ROUTE` from this id before issuing a request. This check
    catches empty ids and strings that would alter the route, so neither call
    ever reaches the platform with an invalid component id.
    """
    if COMPONENT_ID_PATTERN.fullmatch(component_id):
        return None
    return Refusal(
        error="request_invalid",
        retry=RetryMode.DO_NOT_RETRY,
        detail="component_id must be a valid id a previous write_component reply returned.",
        pointer="/component_id",
    )


def frame_ref_incomplete(spec_id: str) -> Refusal:
    """The refusal for a `frame_ref` that names `spec_id` without its
    `content_version` where `spec_id` is not a `spec_` id. The platform
    resolves only a `spec_` id to its newest version."""
    return Refusal(
        error="frame_ref_incomplete",
        retry=RetryMode.CORRECT_AND_RETRY,
        detail=(
            f"frame_ref names {truncate_value(spec_id)} without its content_version. Only a "
            "spec_ id can be passed alone. Pass the frame_ref the call that made this frame "
            "returned."
        ),
        fix=(
            "Pass frame_ref as the spec_id and content_version pair the call that made "
            "the frame returned."
        ),
        pointer="/frame_ref/content_version",
    )


def frame_pair_required(spec_id: str | None) -> Refusal:
    """The `frame_ref_incomplete` refusal of a content-keyed create whose `frame_ref`
    is not a whole `{spec_id, content_version}` pair. A `spec_` id alone names its
    newest version, which changes, so the same create would not draw the same chart."""
    named = "frame_ref" if spec_id is None else f"frame_ref {truncate_value(spec_id)}"
    return Refusal(
        error="frame_ref_incomplete",
        retry=RetryMode.CORRECT_AND_RETRY,
        detail=(
            f"{named} has no content_version. A chart needs the whole frame: the spec_id "
            "and content_version pair get_data returned."
        ),
        fix=(
            "Pass frame_ref as the spec_id and content_version pair get_data returned. "
            "Call get_data on the spec_id first if no call returned one."
        ),
        pointer="/frame_ref/content_version",
    )


def resolves_alone(spec_id: str) -> bool:
    """Whether the platform resolves `spec_id` with no `content_version`: a
    `spec_` id names a fetch, and its newest version is the one drawn."""
    return spec_id.startswith("spec_")


REBUILT_AGAIN = "built again from the same definition"

# What a caller does for a frame whose version dfo-apis no longer serves.
FETCH_AGAIN_FIX = "Call get_data for the same data and pass the frame_ref it returns."

# The codes of a version dfo-apis does not serve that another fetch stands in for. One it
# withdrew with no successor (`version_withdrawn`) has none.
VERSION_REFETCHED = frozenset({"version_expired", "version_replaced", "version_unknown"})


def version_expired(exc: PlatformError) -> bool:
    """Whether dfo-apis refused a dataset version because its files aged out, the one state
    of a version its rebuild request mends. A version taken down answers another code
    (`version_withdrawn`, `version_replaced`) and is never built again."""
    return exc.status == httpx2.codes.GONE and exc.code == "version_expired"


# The code of a write whose visitor's sign-in no longer stands.
AUTHENTICATION_REQUIRED = "authentication_required"


def sign_in_unusable() -> Refusal:
    """The refusal of a create whose visitor carries a sign-in that cannot be sent. Sent
    without it, the component would have no owner, and its maker could never edit or remove
    it."""
    return Refusal(
        error=AUTHENTICATION_REQUIRED,
        retry=RetryMode.DO_NOT_RETRY,
        detail=(
            "The visitor's sign-in for this message has run out or cannot be read, so nothing "
            "was saved. Sending the message again saves it under a current "
            "sign-in."
        ),
    )


def stored_unread(component_id: str, url: str | None, *, created: bool) -> Refusal:
    """The answer to a write DFO stored, the create of `component_id` or a change to it,
    whose component could not be read back afterwards. The write stands, so the caller
    reads the component, at its public `url` where the deployment has one, and makes no
    second write."""
    stored = "stored the component" if created else "stored the change to component"
    named = component_id if url is None else f"{component_id} ({url})"
    return Refusal(
        error="component_stored_unread",
        retry=RetryMode.DO_NOT_RETRY,
        detail=(
            f"DFO {stored} {named}, but it could not be read back just now. "
            f"Read {component_id} with describe_component; do not write it again."
        ),
        # `stored_component`, no argument of the write: a retry merges nothing into it.
        fix={
            "stored_component": component_id,
            **({} if url is None else {"url": url}),
            "tool": "describe_component",
        },
    )


def stored_unfixed(component_id: str, refused: Refusal) -> Refusal:
    """`refused`, the refusal of a fix sent after a change DFO stored to `component_id`,
    saying which of the two is done."""
    return replace(
        refused,
        detail=(
            f"DFO stored the change to component {component_id}, so do not send it again. "
            f"Fixing the component then failed: {refused.detail}"
        ),
    )


def rebuilt_note(spec_id: str, asked: str, *, how: str, read: tuple[object, object]) -> str:
    """The sentence naming the frame a frame_ref asked for and the pair built in its
    place, `read`, when the platform named it. A replay can mint a new `ops_` id, so
    the version alone would name a pair no store holds."""
    lead = f"The frame {spec_id}, {asked} was no longer held, so it was {how}"
    read_spec_id, version = read
    if isinstance(read_spec_id, str) and isinstance(version, str):
        return f"{lead}: {read_spec_id}, {version} in place of {asked}."
    return f"{lead}."


def rendering_not_recorded(spec_id: str, asked: str, *, options: Sequence[str] = ()) -> Refusal:
    """The refusal for a `spec_` frame no read is known to hold the rows of: its record
    holds the `options` no read carries, or, for a lost frame with no `options`, the
    platform's refresh names no current frame of its rendering."""
    if options:
        return Refusal(
            error="rendering_not_recorded",
            retry=RetryMode.CORRECT_AND_RETRY,
            detail=(
                f"The frame {spec_id}, {asked} was fetched with {', '.join(options)}, which "
                "this call cannot read the frame with."
            ),
            fix=(
                "Call get_data for the same data without those options and pass the "
                "frame_ref it returns."
            ),
        )
    return Refusal(
        error="rendering_not_recorded",
        retry=RetryMode.CORRECT_AND_RETRY,
        detail=(f"No record states how to read the frame {spec_id}, {asked} with the same rows."),
        fix=FETCH_AGAIN_FIX,
    )


def retry_shortly(failure: str) -> Refusal:
    """The retryable refusal for the failure `failure` describes, one that names no wait
    of its own, so the caller retries after `DEFAULT_RETRY_AFTER_S`."""
    return Refusal(
        error="transient_unavailable",
        retry=RetryMode.RETRY_AFTER_DELAY,
        detail=f"{failure} Retry the same call after {DEFAULT_RETRY_AFTER_S:.1f}s.",
        retry_after_s=DEFAULT_RETRY_AFTER_S,
    )


def verdict_refusal(spec_id: str, asked: str, read: RecordVerdict) -> Refusal | None:
    """The refusal of the frame `spec_id`, `asked` whose record read gave `read`
    (`common.materialisation.records.record_verdict.verdict_of`) before the platform is called, `None` for a
    verdict that sends a pair. The one place this module turns a verdict into a refusal
    that names no platform answer."""
    match read.verdict:
        case Verdict.READ | Verdict.SEND_AS_GIVEN | Verdict.UNDECODABLE:
            return None
        case Verdict.UNKNOWN_RENDERING:
            # The record names a dataset pair whose plain file holds other rows.
            return rendering_not_recorded(spec_id, asked, options=read.options)
        case Verdict.RETRY:
            return retry_shortly(
                f"The record of the frame {spec_id}, {asked} could not be read just now."
            )


@dataclass(frozen=True, kw_only=True)
class Sent:
    """The pair the platform is sent for a frame_ref, and the verdict of its mint record
    (`common.materialisation.records.record_verdict.frame_verdict`). A rebuild of the
    frame reads this verdict, so the record is read once per frame."""

    pair: tuple[str, str]
    read: RecordVerdict
    mapped: bool = False


def rebuild_waits(spec_id: str, asked: str, *, wait: float, busy: str | None = None) -> Refusal:
    """The retryable refusal for a lost frame that cannot be built again yet."""
    why = (
        f"the analysis service is busy: {busy}"
        if busy is not None
        else "the data it reads is still being prepared upstream"
    )
    return Refusal(
        error="transient_unavailable",
        retry=RetryMode.RETRY_AFTER_DELAY,
        detail=(
            f"The frame {spec_id}, {asked} is no longer held and cannot be built "
            f"again yet: {why}. Retry the same call after {wait:.1f}s."
        ),
        retry_after_s=wait,
    )


def frame_ref_or_refusal(
    frame_ref: Mapping[str, Any], *, allow_ops_alone: bool = False
) -> tuple[str, str | None] | Refusal:
    """Return valid frame path segments, or a local refusal before routing.

    `spec_id` and `content_version` are interpolated into `_FRAME_ROUTE`, so
    accepting route syntax in either field could select a different platform
    resource after URL normalization. `content_version` is `None` for a
    bare Spec or, when the v2 route can resolve it, a bare calculation id.
    """
    spec_id = frame_ref.get("spec_id")
    content_version = frame_ref.get("content_version")
    if not isinstance(spec_id, str) or not _SPEC_ID_PATTERN.fullmatch(spec_id):
        return Refusal(
            error="request_invalid",
            retry=RetryMode.DO_NOT_RETRY,
            detail="frame_ref.spec_id must be a valid id a previous frame reference returned.",
            pointer="/frame_ref/spec_id",
        )
    if content_version is None:
        if resolves_alone(spec_id) or (allow_ops_alone and spec_id.startswith("ops_")):
            return spec_id, None
        return frame_ref_incomplete(spec_id)
    if (
        not isinstance(content_version, str)
        or not _CONTENT_VERSION_PATTERN.fullmatch(content_version)
        or not content_version.startswith("ocv_" if spec_id.startswith("ops_") else "cv_")
    ):
        return Refusal(
            error="request_invalid",
            retry=RetryMode.DO_NOT_RETRY,
            detail=(
                "frame_ref.content_version must be a valid id a previous frame reference returned."
            ),
            pointer="/frame_ref/content_version",
        )
    return spec_id, content_version
