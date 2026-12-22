"""The refusals and request-header constants the platform client builds, with the frame-record helpers that write them."""

from __future__ import annotations

import logging
import re
import secrets
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import httpx2
from common.apis.derived_replay import DEFAULT_RETRY_AFTER_S, ReplayBusy, ReplayPending
from common.apis.models import Current, FramePair, Moved
from common.materialisation.frame_name import WITHOUT_PARTY_TOTALS, frame_ref_for
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.mint_record import MintRecord
from common.materialisation.records.record_verdict import RecordVerdict, Verdict
from common.materialisation.rendering import record_bare_read, write_mint_record
from common.mcp.echoed_text import truncate_value
from common.mcp.refusal import RetryMode
from pydantic import ValidationError

from presentation_mcp.assembler.contract import Refusal, WriteReply
from presentation_mcp.assembler.errors import PlatformError
from presentation_mcp.assembler.tool_schema import (
    COMPONENT_ID_REGEX,
    CONTENT_VERSION_REGEX,
    SPEC_ID_REGEX,
    WRITE_TOKEN_REGEX,
)

logger = logging.getLogger(__name__)

# These match apis' presentation path-parameter checks. They deliberately
# admit well-formed unknown ids so the platform, rather than this client,
# decides whether a referenced component or frame exists.
COMPONENT_ID_PATTERN = re.compile(COMPONENT_ID_REGEX)
WRITE_TOKEN_PATTERN = re.compile(WRITE_TOKEN_REGEX)
_SPEC_ID_PATTERN = re.compile(SPEC_ID_REGEX)
_CONTENT_VERSION_PATTERN = re.compile(CONTENT_VERSION_REGEX)

# Sent on the two calls whose apis route reads it, a first-party component
# create and revise. apis spends one unit of a per-caller daily card allowance
# on each create and revise, and exempts a principal holding the publish grant,
# so Studio's conversations, which share the harness's one address, spend
# none. The frame refresh route reads the same header for its own principal,
# which `LiveApisClient` sends. No other route reads it, so no other call carries it.
PRINCIPAL_HEADER = "x-dfo-principal"

# Sent only on a revise: the component's write token, which apis checks
# before it merges a patch.
WRITE_TOKEN_HEADER = "x-dfo-write-token"

# The code apis answers a revise with when its write token is missing or
# wrong (403, not retryable). The apis service's own detail and fix name its REST
# routes and the write-token header, which a caller of this server cannot
# use, so `_refusal` answers this code with the tool-level text below.
WRITE_REFUSED = "write_refused"
WRITE_REFUSED_DETAIL = (
    "The write_token sent does not grant revising this component: it is not the "
    "token this component's create returned, or the component predates write tokens. "
    "To go on, call write_component without component_id. describe_component on this "
    "id returns the intent to start from."
)
WRITE_REFUSED_FIX = (
    "Create a new component: call write_component without component_id. "
    "describe_component on this id returns its intent, which the new "
    "component can start from."
)

# The parsed door serves SSE or a buffered body from one route, chosen by
# `Accept`. Every caller here wants the buffered body.
DEFAULT_ACCEPT_HEADER = "application/json"

SleepFn = Callable[[float], Awaitable[None]]


def new_write_token() -> str:
    """Mint a component write token: `cmw_` and 22 url-safe characters (128 bits)."""
    return f"cmw_{secrets.token_urlsafe(16)}"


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


def write_token_refusal(write_token: str) -> Refusal | None:
    """A local refusal for a malformed `write_token`, which would otherwise
    reach the wire as a header value."""
    if WRITE_TOKEN_PATTERN.fullmatch(write_token):
        return None
    return Refusal(
        error="request_invalid",
        retry=RetryMode.DO_NOT_RETRY,
        detail="write_token must be the token this component's create returned.",
        fix=WRITE_REFUSED_FIX,
        pointer="/write_token",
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


# The `frame_unavailable` causes of a frame apis does not hold, which a rebuild can
# stand in for. dfo-apis names every other cause for a frame it refuses to serve.
_LOST_CAUSES = frozenset({"unknown", "expired", "ops_unsupported"})
# dfo-apis also answers `missing_rendering` for a `spec_` frame whose stored frame file
# expired while a later file of the version did not, which its refresh renders again. For
# an `ops_` frame the cause means over the row bound, which a replay would only repeat.
_LOST_SPEC_CAUSES = _LOST_CAUSES | {"missing_rendering"}


def frame_lost(exc: PlatformError, spec_id: str) -> bool:
    """Whether the platform refused a pair of `spec_id` because it no longer holds it.
    That is a 404 `frame_unavailable` whose `cause.code` is in `_LOST_CAUSES`, or
    `_LOST_SPEC_CAUSES` for a `spec_` id, whatever its `retryable` flag, since apis
    marks an expired frame retryable. dfo-apis checks revocation before any of these
    causes, so a revoked frame answers another cause. Any other 404
    stays the platform's refusal, since a revoked, quarantined or digest-mismatched
    frame must not be read again under a newer version. A retryable 404 `frame_unavailable`
    whose cause is `recipe_pending`, and a 503 `service_unavailable` for a failed read, pass
    back as the retryable refusals they are. With `rebuild_lost_frames`, the frame is then
    built again as the analysis verbs' rebuild builds it, a `spec_` frame in the rendering
    it holds (`_lost_spec_frame`) and an `ops_` frame computed again from its recipe
    (`common.apis.derived_replay`)."""
    return (
        exc.code == "frame_unavailable"
        and exc.status == httpx2.codes.NOT_FOUND
        and exc.cause_code in (_LOST_SPEC_CAUSES if resolves_alone(spec_id) else _LOST_CAUSES)
    )


# How a lost frame was built again, by its id's kind, as the frame note says.
FETCHED_AGAIN = "fetched again at its newest version"
RENDERED_AGAIN = "rendered again from its dataset's current version"
COMPUTED_AGAIN = "computed again from its recipe on current data"
REBUILT_AGAIN = "built again from the same definition"

# What a caller does for a frame whose version dfo-apis no longer serves.
FETCH_AGAIN_FIX = "Call get_data for the same data and pass the frame_ref it returns."

# The codes of a version dfo-apis no longer serves that another fetch stands in for. One it
# withdrew with no successor (`version_withdrawn`) has none.
VERSION_REFETCHED = frozenset({"version_expired", "version_replaced"})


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


def stored_unnamed(problem: PlatformError) -> Refusal:
    """The answer to a create DFO stored and answered with `problem`, which states the
    component's validator and not its id.

    Where `problem` can pass, the same create sent again is asked for: it carries the same
    `Idempotency-Key`, so it answers the stored component and stores no second one. That
    holds while the admitted release stands and, for a create that names no version, while
    the dataset's latest version does. Where it cannot pass, the same create would meet it
    again, so none is asked for; a version whose files expired is fetched again and the
    frame that gives is drawn."""
    stored = (
        "DFO stored the component, but could not read it back, and its answer does not name it."
    )
    if problem.retryable:
        return Refusal(
            error="component_stored_unread",
            retry=RetryMode.RETRY_AFTER_DELAY,
            detail=(
                f"{stored} The identical write_component call answers the same component "
                "once it can be read; a changed one stores a second component."
            ),
            fix="Repeat the identical write_component call. Change nothing in it.",
            retry_after_s=problem.retry_after_s,
        )
    expired = version_expired(problem)
    return Refusal(
        error="component_stored_unread",
        retry=RetryMode.DO_NOT_RETRY,
        detail=(
            f"{stored} The data version it draws has expired, so this call meets the same answer."
            if expired
            else f"{stored} This call would meet the same answer."
        ),
        fix=(
            "Call get_data for the same data, then write the component from the frame_ref "
            "it returns."
            if expired
            else None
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


def _frame_gone(spec_id: str, asked: str) -> Refusal:
    """The refusal for a `spec_` frame whose file dfo-apis no longer serves
    (`artifact_expired`): it aged out or a later render replaced it, so no read holds the
    frame's rows."""
    return Refusal(
        error="frame_unavailable",
        retry=RetryMode.CORRECT_AND_RETRY,
        detail=f"The frame {spec_id}, {asked} is no longer held.",
        fix=FETCH_AGAIN_FIX,
    )


def _frame_taken_down(spec_id: str, asked: str) -> Refusal:
    """The refusal for a `spec_` frame read from a dataset version dfo-apis took down
    (`snapshot_revoked`)."""
    return Refusal(
        error="frame_unavailable",
        retry=RetryMode.CORRECT_AND_RETRY,
        detail=f"The data behind the frame {spec_id}, {asked} was taken down.",
        fix=FETCH_AGAIN_FIX,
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
        case Verdict.GONE:
            return _frame_gone(spec_id, asked)
        case Verdict.REVOKED:
            return _frame_taken_down(spec_id, asked)


@dataclass(frozen=True, kw_only=True)
class Sent:
    """The pair the platform is sent for a frame_ref, and the verdict of its mint record
    (`common.materialisation.records.record_verdict.frame_verdict`). A rebuild of the
    frame reads this verdict, so the record is read once per frame."""

    pair: tuple[str, str]
    read: RecordVerdict


def replay_waits(spec_id: str, asked: str, waiting: ReplayPending | ReplayBusy) -> Refusal:
    """The retryable refusal for a lost frame that cannot be built again yet."""
    wait = waiting.retry_after_s
    why = (
        f"the analysis service is busy: {waiting.detail}"
        if isinstance(waiting, ReplayBusy)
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


@dataclass(frozen=True, kw_only=True)
class Refreshed:
    """The refresh route's answer for a lost `spec_` frame: `frame` is the pair the platform
    holds and reads, and `named` the pair a caller names it by, `None` when the frame asked
    for still stands."""

    frame: FramePair
    named: tuple[str, str] | None


@dataclass(frozen=True, kw_only=True)
class Rebuild:
    """A create's intent with its lost frame_ref built again, with `how` the frame
    `spec_id`, `asked` was built and the pair `read` in its place (`None` when the
    create's reply names it). `same_frame` says `read` is the frame asked for, so the
    reply has nothing to note."""

    intent: Mapping[str, Any]
    spec_id: str
    asked: str
    how: str
    read: tuple[str, str] | None
    same_frame: bool = False


def input_version(envelope: Mapping[str, Any] | None, spec_id: str) -> object:
    """The content_version of `spec_id` among the envelope's provenance
    inputs, `None` when no input names it."""
    provenance = envelope.get("provenance") if isinstance(envelope, Mapping) else None
    inputs = provenance.get("inputs") if isinstance(provenance, Mapping) else None
    for frame in inputs if isinstance(inputs, list) else ():
        if isinstance(frame, Mapping) and frame.get("spec_id") == spec_id:
            return frame.get("content_version")
    return None


async def _record_moved_pair(lost: MintRecord, frame: FramePair) -> tuple[str, str]:
    """The pair that names the rendering of the record `lost` at `frame`, the version the
    refresh route moved it to, with that pair's mint record written.

    `frame` alone may be the raw head, the pair of the plain frame, when the rendering leaves
    the frame unchanged, so the frame is named as `get_data` names it (`frame_ref_for`) and
    `frame` is the record's `dataset`. The stamp, the artifact digest and the StatVar count
    described the old frame, so none is kept. A value that does not fit `FrameRef` writes
    nothing and names itself.
    """
    try:
        dataset = FrameRef(spec_id=frame.spec_id, content_version=frame.content_version)
        named = frame_ref_for(
            spec_id=frame.spec_id,
            content_version=frame.content_version,
            columns=tuple(lost.options.get("columns") or ()),
            groupby=lost.options.get("groupby"),
            without_party_totals=lost.options.get(WITHOUT_PARTY_TOTALS) is True,
        )
    except ValidationError:
        return frame.spec_id, frame.content_version
    moved = lost.model_copy(
        update={
            "frame": named,
            "dataset": dataset,
            "stat_var_count": None,
            "enrichment_stamp": None,
            "artifact_digest": None,
        }
    )
    await write_mint_record(moved, logger=logger)
    return named.spec_id, named.content_version


async def named_frame(answer: Current | Moved, record: MintRecord | None) -> Refreshed:
    """The refresh route's `answer` with the name of the frame it holds. A frame that moved
    is named by `_record_moved_pair` when its `record` is known, and by the route's pair
    when not, since no options are known to name it by."""
    frame = answer.frame
    if isinstance(answer, Current):
        return Refreshed(frame=frame, named=None)
    if record is None:
        return Refreshed(frame=frame, named=(frame.spec_id, frame.content_version))
    return Refreshed(frame=frame, named=await _record_moved_pair(record, frame))


async def record_drawn_pair(spec_id: str, reply: WriteReply) -> None:
    """Write the mint record of the pair a create resolved the bare `spec_id` to, which
    the reply's provenance names (`common.materialisation.rendering.record_bare_read`)."""
    version = input_version(reply.resolved_payload, spec_id)
    if isinstance(version, str):
        await record_bare_read(spec_id, version, logger=logger)


def frame_ref_or_refusal(frame_ref: Mapping[str, Any]) -> tuple[str, str | None] | Refusal:
    """Return valid frame path segments, or a local refusal before routing.

    `spec_id` and `content_version` are interpolated into `_FRAME_ROUTE`, so
    accepting route syntax in either field could select a different platform
    resource after URL normalization. `content_version` is `None` for a
    `spec_` id passed alone, which `_SPEC_FRAME_ROUTE` resolves.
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
        return (spec_id, None) if resolves_alone(spec_id) else frame_ref_incomplete(spec_id)
    if not isinstance(content_version, str) or not _CONTENT_VERSION_PATTERN.fullmatch(
        content_version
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
