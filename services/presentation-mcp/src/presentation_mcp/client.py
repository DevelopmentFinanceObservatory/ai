"""Async HTTP `Assembler` implementation over apis' presentation surface.

Copies `data_mcp.client.UpstreamClient`'s shape: one `httpx2.AsyncClient`
behind a retry loop bounded by wall-clock, problem-body parsing that keeps a
refusal's `code` intact, a span per call, injectable transport and sleep, and
`route` kept separate from the interpolated path for span cardinality. No
surface probe: the server's startup `release()` fetch already proves the
surface is mounted before any tool call reaches this client.

The `caller` kwarg on `create_component`/`revise_component` is
presentation-mcp's own reading of the transport a write arrived on
(`server._transport_caller`), and decides which caller headers the write
carries (`PlatformAssembler._card_write_headers`). The kind itself never goes
on the wire.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import re
import secrets
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Self

import httpx2
from common.apis.auth import ApisAuthError, AuthProvider
from common.apis.client import LiveApisClient
from common.apis.derived_replay import (
    DEFAULT_RETRY_AFTER_S,
    ReplayBusy,
    ReplayFailed,
    ReplayPending,
    replay_derived,
)
from common.apis.models import (
    Current,
    FramePair,
    LiveApisError,
    LiveApisNotConfigured,
    Moved,
    Pending,
)
from common.materialisation.frame_name import WITHOUT_PARTY_TOTALS, frame_ref_for
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.mint_record import MintRecord
from common.materialisation.records.record_verdict import RecordVerdict, Verdict, frame_verdict
from common.materialisation.rendering import record_bare_read, write_mint_record
from common.mcp.echoed_text import truncate_value
from common.service.caller import WEBSITE_CALLER, current_caller, vouched_caller_headers
from opentelemetry import trace
from pydantic import ValidationError

from presentation_mcp.assembler_holder import held_release
from presentation_mcp.errors import PlatformError, PlatformTransportError
from presentation_mcp.platform_contract import (
    FRAME_NOTE_KEY,
    Caller,
    Ceiling,
    Refusal,
    RetryMode,
    WriteReply,
    period_members,
)
from presentation_mcp.settings import Settings

logger = logging.getLogger(__name__)
tracer = trace.get_tracer(__name__)

_COMPONENTS_ROUTE = "/api/presentation/components"
_COMPONENT_ROUTE = "/api/presentation/components/{component_id}"
_FRAME_ROUTE = "/api/presentation/frames/{spec_id}/{content_version}"
# The newest version of a `spec_` frame, with its `spec_id` and
# `content_version` beside the pair route's body.
_SPEC_FRAME_ROUTE = "/api/presentation/frames/{spec_id}"
_RELEASE_ROUTE = "/api/presentation/release"

# These match apis' presentation path-parameter checks. They deliberately
# admit well-formed unknown ids so the platform, rather than this client,
# decides whether a referenced component or frame exists.
COMPONENT_ID_PATTERN = re.compile(r"^cmp_[A-Za-z0-9_-]{1,64}$")
WRITE_TOKEN_PATTERN = re.compile(r"^cmw_[A-Za-z0-9_-]{1,64}$")
_SPEC_ID_PATTERN = re.compile(r"^(?:spec|ops)_[a-z0-9]{1,64}$")
_CONTENT_VERSION_PATTERN = re.compile(r"^(?:cv|ocv)_[a-z0-9]{1,64}$")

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
_WRITE_REFUSED_DETAIL = (
    "The write_token sent does not grant revising this component: it is not the "
    "token this component's create returned, or the component predates write tokens. "
    "To go on, call write_component without component_id. describe_component on this "
    "id returns the intent to start from."
)
_WRITE_REFUSED_FIX = (
    "Create a new component: call write_component without component_id. "
    "describe_component on this id returns its intent, which the new "
    "component can start from."
)

# The parsed door serves SSE or a buffered body from one route, chosen by
# `Accept`. Every caller here wants the buffered body.
DEFAULT_ACCEPT_HEADER = "application/json"

SleepFn = Callable[[float], Awaitable[None]]


async def _default_sleep(seconds: float) -> None:
    """Real sleep; tests inject a fake to keep backoff assertions fast."""
    await asyncio.sleep(seconds)


def _new_write_token() -> str:
    """Mint a component write token: `cmw_` and 22 url-safe characters (128 bits)."""
    return f"cmw_{secrets.token_urlsafe(16)}"


def _component_id_refusal(component_id: str) -> Refusal | None:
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


def _write_token_refusal(write_token: str) -> Refusal | None:
    """A local refusal for a malformed `write_token`, which would otherwise
    reach the wire as a header value."""
    if WRITE_TOKEN_PATTERN.fullmatch(write_token):
        return None
    return Refusal(
        error="request_invalid",
        retry=RetryMode.DO_NOT_RETRY,
        detail="write_token must be the token this component's create returned.",
        fix=_WRITE_REFUSED_FIX,
        pointer="/write_token",
    )


def _frame_ref_incomplete(spec_id: str) -> Refusal:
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


def _resolves_alone(spec_id: str) -> bool:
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


def _frame_lost(exc: PlatformError, spec_id: str) -> bool:
    """Whether the platform refused a pair of `spec_id` because it no longer holds it.
    That is a 404 `frame_unavailable` whose `cause.code` is in `_LOST_CAUSES`, or
    `_LOST_SPEC_CAUSES` for a `spec_` id, whatever its `retryable` flag, since apis
    marks an expired frame retryable. dfo-apis checks revocation before any of these
    causes, so a revoked frame answers another cause. Any other 404
    stays the platform's refusal, since a revoked, quarantined or digest-mismatched
    frame must not be read again under a newer version. A retryable 404 `frame_unavailable`
    whose cause is `recipe_pending`, and a 503 `service_unavailable` for a failed read, pass
    back as the retryable refusals they are. With `rebuild_lost_frames`, the frame is then built again as the analysis
    verbs' rebuild builds it, a `spec_` frame in the rendering it holds
    (`_lost_spec_frame`) and an `ops_` frame computed again from its recipe
    (`common.derived_replay`)."""
    return (
        exc.code == "frame_unavailable"
        and exc.status == httpx2.codes.NOT_FOUND
        and exc.cause_code in (_LOST_SPEC_CAUSES if _resolves_alone(spec_id) else _LOST_CAUSES)
    )


# How a lost frame was built again, by its id's kind, as the frame note says.
_FETCHED_AGAIN = "fetched again at its newest version"
_RENDERED_AGAIN = "rendered again from its dataset's current version"
_COMPUTED_AGAIN = "computed again from its recipe on current data"


def _rebuilt_note(spec_id: str, asked: str, *, how: str, read: tuple[object, object]) -> str:
    """The sentence naming the frame a frame_ref asked for and the pair built in its
    place, `read`, when the platform named it. A replay can mint a new `ops_` id, so
    the version alone would name a pair no store holds."""
    lead = f"The frame {spec_id}, {asked} was no longer held, so it was {how}"
    read_spec_id, version = read
    if isinstance(read_spec_id, str) and isinstance(version, str):
        return f"{lead}: {read_spec_id}, {version} in place of {asked}."
    return f"{lead}."


def _rendering_not_recorded(spec_id: str, asked: str, *, options: Sequence[str] = ()) -> Refusal:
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
        fix="Call get_data for the same data and pass the frame_ref it returns.",
    )


def _retry_shortly(failure: str) -> Refusal:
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
        fix="Call get_data for the same data and pass the frame_ref it returns.",
    )


def _frame_taken_down(spec_id: str, asked: str) -> Refusal:
    """The refusal for a `spec_` frame read from a dataset version dfo-apis took down
    (`snapshot_revoked`)."""
    return Refusal(
        error="frame_unavailable",
        retry=RetryMode.CORRECT_AND_RETRY,
        detail=f"The data behind the frame {spec_id}, {asked} was taken down.",
        fix="Call get_data for the same data and pass the frame_ref it returns.",
    )


def _verdict_refusal(spec_id: str, asked: str, read: RecordVerdict) -> Refusal | None:
    """The refusal of the frame `spec_id`, `asked` whose record read gave `read`
    (`common.materialisation.verdict_of`) before the platform is called, `None` for a
    verdict that sends a pair. The one place this module turns a verdict into a refusal
    that names no platform answer."""
    match read.verdict:
        case Verdict.READ | Verdict.SEND_AS_GIVEN | Verdict.UNDECODABLE:
            return None
        case Verdict.UNKNOWN_RENDERING:
            # The record names a dataset pair whose plain file holds other rows.
            return _rendering_not_recorded(spec_id, asked, options=read.options)
        case Verdict.RETRY:
            return _retry_shortly(
                f"The record of the frame {spec_id}, {asked} could not be read just now."
            )
        case Verdict.GONE:
            return _frame_gone(spec_id, asked)
        case Verdict.REVOKED:
            return _frame_taken_down(spec_id, asked)


@dataclass(frozen=True, kw_only=True)
class _Sent:
    """The pair the platform is sent for a frame_ref, and the verdict of its record read
    (`common.materialisation.frame_verdict`). A rebuild of the frame reads this verdict,
    so dfo-apis is asked once per frame."""

    pair: tuple[str, str]
    read: RecordVerdict


def _replay_waits(spec_id: str, asked: str, waiting: ReplayPending | ReplayBusy) -> Refusal:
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
class _Refreshed:
    """The refresh route's answer for a lost `spec_` frame: `frame` is the pair the platform
    holds and reads, and `named` the pair a caller names it by, `None` when the frame asked
    for still stands."""

    frame: FramePair
    named: tuple[str, str] | None


@dataclass(frozen=True, kw_only=True)
class _Rebuild:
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


def _input_version(envelope: Mapping[str, Any] | None, spec_id: str) -> object:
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


async def _named_frame(answer: Current | Moved, record: MintRecord | None) -> _Refreshed:
    """The refresh route's `answer` with the name of the frame it holds. A frame that moved
    is named by `_record_moved_pair` when its `record` is known, and by the route's pair
    when not, since no options are known to name it by."""
    frame = answer.frame
    if isinstance(answer, Current):
        return _Refreshed(frame=frame, named=None)
    if record is None:
        return _Refreshed(frame=frame, named=(frame.spec_id, frame.content_version))
    return _Refreshed(frame=frame, named=await _record_moved_pair(record, frame))


async def _record_drawn_pair(spec_id: str, reply: WriteReply) -> None:
    """Write the mint record of the pair a create resolved the bare `spec_id` to, which
    the reply's provenance names (`common.materialisation.record_bare_read`)."""
    version = _input_version(reply.resolved_payload, spec_id)
    if isinstance(version, str):
        await record_bare_read(spec_id, version, logger=logger)


def _frame_ref_or_refusal(frame_ref: Mapping[str, Any]) -> tuple[str, str | None] | Refusal:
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
        return (spec_id, None) if _resolves_alone(spec_id) else _frame_ref_incomplete(spec_id)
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


def _parse_problem_json(body: bytes) -> dict[str, Any] | None:
    """Parse `body` as an apis service problem document, ignoring `Content-Type`.

    Returns `None` unless `retryable` is present as a real bool, which is
    what separates an apis service problem (`dfo_platform.problem.ProblemDetails`)
    from a proxy's `{"error": "unavailable"}` on the same status.
    """
    if not body:
        return None
    try:
        parsed = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(parsed, dict):
        return None
    if not isinstance(parsed.get("retryable"), bool):
        return None
    return parsed


def _str_member(problem: Mapping[str, Any], name: str) -> str | None:
    """The non-empty string member `name` of `problem`, else `None`."""
    value = problem.get(name)
    return value if isinstance(value, str) and value else None


def _int_member(problem: Mapping[str, Any], name: str) -> int | None:
    """The integer member `name` of `problem`, else `None`."""
    value = problem.get(name)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _cause_code(problem: Mapping[str, Any]) -> str | None:
    """The `cause.code` of the problem document `problem`, `None` without one."""
    cause = problem.get("cause")
    code = cause.get("code") if isinstance(cause, Mapping) else None
    return code if isinstance(code, str) else None


def _render_alternatives(alternatives: Sequence[Mapping[str, Any]]) -> str:
    """Each legal value as `label (ref)`, or its ref alone where the two match.

    A retry's select names values by ref (`country/USA`), so the ref rides
    beside the label the model reads.
    """
    rendered = []
    for alt in alternatives:
        label, ref = str(alt["label"]), str(alt["ref"])
        rendered.append(ref if label == ref else f"{label} ({ref})")
    return ", ".join(rendered)


def _render_fix(exc: PlatformError) -> str | None:
    """A short, model-facing rendering of what would satisfy the request instead.

    `constraint_id` names the violated rule, `alternatives` is a flat list of
    legal values for the axis that triggered the refusal, and `issues` is one
    such list per axis/member the refusal concerns. Each list gets its own
    more-values-exist note from its own `truncated` flag: the top-level
    `truncated` for `alternatives`, and each issue's own `truncated` for that
    issue's list -- the two are computed independently on the wire and do not
    imply one another.
    """
    parts: list[str] = []
    if exc.constraint_id:
        parts.append(f"violates constraint {exc.constraint_id!r}")
    if exc.alternatives:
        labels = _render_alternatives(exc.alternatives)
        if exc.truncated:
            labels += " (more values exist than are listed)"
        parts.append(f"legal values: {labels}")
    if exc.issues:
        for issue in exc.issues:
            axis = issue.get("axis") or issue.get("member") or issue.get("pointer") or "field"
            alternatives = issue.get("alternatives") or []
            if alternatives:
                labels = _render_alternatives(alternatives)
                if issue.get("truncated"):
                    labels += " (more values exist than are listed)"
                parts.append(f"{axis}: {labels}")
    if not parts:
        return None
    return "; ".join(parts)


class PlatformAssembler:
    """`Assembler` implementation calling apis' `/api/presentation/*` surface.

    Use as an async context manager or call `aclose()` directly to release
    the connection pool.
    """

    def __init__(
        self,
        *,
        settings: Settings,
        auth: AuthProvider | None = None,
        sleep: SleepFn = _default_sleep,
        transport: httpx2.AsyncBaseTransport | None = None,
    ) -> None:
        """Build a client from `settings`.

        Args:
            settings: The service's `Settings`, supplying the base URL and
                the `upstream_*` timeout/retry knobs.
            auth: Async credential provider, called once per call rather than
                per attempt. The deployed assembler gets
                `common.apis_auth.apis_auth_provider`'s Cloud Run ID token.
                Injects nothing by default. The refresh client sends the same one.
            sleep: Backoff sleep, which tests replace to avoid waiting.
            transport: `httpx2` transport override, `httpx2.MockTransport` in
                tests.
        """
        self._retry_budget_s = settings.upstream_retry_budget_s
        self._max_attempts = settings.upstream_max_attempts
        self._backoff_base_s = settings.upstream_backoff_base_s
        self._read_timeout_s = settings.upstream_read_timeout_s
        self._connect_timeout_s = settings.upstream_connect_timeout_s
        self._publish_principal = settings.datasets_first_party_principal
        self._caller_principal = (
            None
            if settings.dfo_caller_principal is None
            else settings.dfo_caller_principal.get_secret_value()
        )
        self._auth = auth
        self._sleep = sleep
        self._client = httpx2.AsyncClient(
            base_url=settings.dfo_apis_url,
            timeout=httpx2.Timeout(
                settings.upstream_connect_timeout_s, read=settings.upstream_read_timeout_s
            ),
            transport=transport,
            headers={"Accept": DEFAULT_ACCEPT_HEADER},
        )
        self._live_apis = LiveApisClient(
            base_url=settings.dfo_apis_url,
            live_refresh_principal=(
                None
                if settings.live_refresh_principal is None
                else settings.live_refresh_principal.get_secret_value()
            ),
            auth=auth,
            transport=transport,
            connect_timeout_s=settings.upstream_connect_timeout_s,
            read_timeout_s=settings.upstream_read_timeout_s,
            max_attempts=settings.upstream_max_attempts,
            backoff_base_s=settings.upstream_backoff_base_s,
            sleep=sleep,
        )
        # code -> RetryMode, cached from the last successful `release()`
        # call. The server lifespan always calls `release()` before any tool
        # call, so this is populated in practice by the time a refusal needs
        # to compose a retry mode.
        self._retry_modes: dict[str, RetryMode] = {}
        # The repr of each write reply `catalog_version` `_check_catalog_version`
        # has logged as differing from the admitted release's.
        self._unadmitted: set[str] = set()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Release the underlying connection pools."""
        await self._client.aclose()
        await self._live_apis.aclose()

    async def create_component(
        self,
        *,
        intent: Mapping[str, Any],
        caller: Caller,
        rebuild_lost_frames: bool = False,
    ) -> WriteReply | Refusal:
        """Create a component, retrying transport failures and retryable 5xx replies.

        The write token is minted here, once per call, and sent in the body of
        every attempt. apis treats it as the create's idempotency key: a
        repeat carrying the same token and intent returns the draft the first
        attempt stored, so a create is retried like any other call. One
        duplicate path remains: when every attempt fails, the model may call
        `write_component` again, which mints a fresh token and can store a
        second draft.

        `caller` picks the headers that name who the card counts against
        (`_card_write_headers`).

        With `rebuild_lost_frames`, a frame_ref the platform no longer holds
        is built again (`_rebuilt_intent`), and the reply's `frame_note` names
        both versions. Without it, the platform's `frame_unavailable` is the
        reply.
        """
        write_token = _new_write_token()
        # A create's intent is complete. The platform resolves a `spec_` id
        # with no content_version to its newest version and stores that pair,
        # so only another id alone is refused. `frame_ref` is create-only, so
        # a revise's patch naming one goes to the platform, which refuses it.
        frame_ref = intent.get("frame_ref")
        if (
            isinstance(frame_ref, Mapping)
            and isinstance(spec_id := frame_ref.get("spec_id"), str)
            and frame_ref.get("content_version") is None
            and not _resolves_alone(spec_id)
        ):
            return _frame_ref_incomplete(spec_id)
        presentable = await self._presentable(intent)
        if isinstance(presentable, Refusal):
            return presentable
        body, sent = presentable
        try:
            response = await self._post_create(body, write_token=write_token, caller=caller)
        except PlatformError as exc:
            rebuild = (
                await self._rebuilt_intent(intent, sent, exc)
                if rebuild_lost_frames and sent is not None
                else None
            )
            if rebuild is None:
                return self._refusal(exc)
            if isinstance(rebuild, Refusal):
                return rebuild
            # The refused create stored nothing, so the same write token keys this one.
            return await self._create_rebuilt(rebuild, write_token=write_token, caller=caller)
        reply = self._write_reply(response.json())
        if (
            isinstance(frame_ref, Mapping)
            and isinstance(bare_id := frame_ref.get("spec_id"), str)
            and frame_ref.get("content_version") is None
        ):
            await _record_drawn_pair(bare_id, reply)
        return reply

    async def _create_rebuilt(
        self, rebuild: _Rebuild, *, write_token: str, caller: Caller
    ) -> WriteReply | Refusal:
        """Create from `rebuild.intent`, naming both versions in `frame_note` when
        they differ."""
        try:
            response = await self._post_create(
                rebuild.intent, write_token=write_token, caller=caller
            )
        except PlatformError as exc:
            return self._refusal(exc)
        reply = self._write_reply(response.json())
        if rebuild.same_frame:
            return reply
        if rebuild.read is None:
            await _record_drawn_pair(rebuild.spec_id, reply)
        read = rebuild.read or (
            rebuild.spec_id,
            _input_version(reply.resolved_payload, rebuild.spec_id),
        )
        note = _rebuilt_note(rebuild.spec_id, rebuild.asked, how=rebuild.how, read=read)
        return replace(reply, frame_note=note)

    async def _rebuilt_intent(
        self, intent: Mapping[str, Any], sent: _Sent, lost: PlatformError
    ) -> _Rebuild | Refusal | None:
        """`intent`, its frame_ref sent as `sent`, with the frame_ref the platform refused as
        `lost` built again, the refusal of a rebuild that could not, or `None` when the
        refusal is no lost frame. A `spec_` frame_ref names the pair the refresh route answered, or
        loses its content_version, which the platform reads as the Spec's newest
        version, when that read holds its rows (`_lost_spec_frame`). An `ops_` frame_ref
        names the pair its replay computed."""
        frame_ref = intent.get("frame_ref")
        if not (
            isinstance(frame_ref, Mapping)
            and isinstance(spec_id := frame_ref.get("spec_id"), str)
            and isinstance(asked := frame_ref.get("content_version"), str)
            and _frame_lost(lost, spec_id)
        ):
            return None
        if _resolves_alone(spec_id):
            stand_in = await self._lost_spec_frame(spec_id, asked, lost, sent=sent)
            if isinstance(stand_in, Refusal):
                return stand_in
            if stand_in is None:
                newest = {
                    key: value for key, value in frame_ref.items() if key != "content_version"
                }
                return _Rebuild(
                    intent={**intent, "frame_ref": newest},
                    spec_id=spec_id,
                    asked=asked,
                    how=_FETCHED_AGAIN,
                    read=None,
                )
            return _Rebuild(
                intent={**intent, "frame_ref": {**frame_ref, **stand_in.frame.as_json()}},
                spec_id=spec_id,
                asked=asked,
                how=_RENDERED_AGAIN,
                read=stand_in.named,
                same_frame=stand_in.named is None,
            )
        replayed = await self._replayed(spec_id, asked, lost)
        if isinstance(replayed, Refusal):
            return replayed
        return _Rebuild(
            intent={**intent, "frame_ref": {**frame_ref, **replayed.model_dump()}},
            spec_id=spec_id,
            asked=asked,
            how=_COMPUTED_AGAIN,
            read=(replayed.spec_id, replayed.content_version),
        )

    async def _lost_spec_frame(
        self, spec_id: str, asked: str, lost: PlatformError, *, sent: _Sent
    ) -> _Refreshed | Refusal | None:
        """What stands for the lost `spec_` frame `spec_id`, `asked`: `None` when a read of
        `spec_id` alone does, the refresh route's answer (`_refreshed`) when its rendering
        is another or no record states it, or the refusal of a frame neither can build. A
        bare read holds the frame's rows only when its mint record states the default rows.
        A pair that is no frame's refuses as `lost`, and any other verdict as
        `_verdict_refusal` says.

        The verdict is the one read when the pair was sent (`sent.read`), so a call asks
        dfo-apis for it once. The route does not check revocation, so it reads only
        `sent.pair`, the pair the platform refused as `lost`."""
        try:
            ref = FrameRef(spec_id=spec_id, content_version=asked)
        except ValidationError:
            return self._refusal(lost)
        read = sent.read
        if (refusal := _verdict_refusal(spec_id, asked, read)) is not None:
            return refusal
        if (known := read.stated) is not None and known.default_rows:
            return None
        record = read.record
        held = record.dataset if record else ref
        answer = await self._refreshed(held, spec_id, asked)
        return answer if isinstance(answer, Refusal) else await _named_frame(answer, record)

    async def _refreshed(
        self, held: FrameRef, spec_id: str, asked: str
    ) -> Current | Moved | Refusal:
        """The refresh route's answer for the lost `spec_` frame `spec_id`, `asked`, or the
        refusal of a route that names no frame to read.

        The route works out the rendering from dfo-apis' own records and renders an expired
        file again, so it takes `held`, the pair dfo-apis holds. It does not
        check revocation, so only a frame `_frame_lost` passed may reach it. A queued
        rebuild and a retryable failure refuse retryably. Any other failure, an unknown
        version, a rendering its records cannot say or a deployment with no
        `live_refresh_principal`, refuses `rendering_not_recorded`.
        """
        unanswered = _retry_shortly(f"The frame {spec_id}, {asked} could not be rebuilt just now.")
        try:
            async with asyncio.timeout(max(self._retry_budget_s, self._read_timeout_s)):
                answer = await self._live_apis.refresh_frame(
                    spec_id=held.spec_id, content_version=held.content_version
                )
        except TimeoutError:
            return unanswered
        except LiveApisNotConfigured:
            logger.warning("no live_refresh_principal to rebuild %s/%s", spec_id, asked)
            return _rendering_not_recorded(spec_id, asked)
        except LiveApisError as exc:
            if exc.retryable:
                return unanswered
            logger.warning(
                "frame refresh of %s/%s refused: status=%s code=%s",
                held.spec_id,
                held.content_version,
                exc.status,
                exc.code,
            )
            return _rendering_not_recorded(spec_id, asked)
        if isinstance(answer, Pending):
            waiting = ReplayPending(
                retry_after_s=answer.retry_after_s, operations=(answer.operation_id,)
            )
            return _replay_waits(spec_id, asked, waiting)
        return answer

    async def _replayed(self, spec_id: str, asked: str, lost: PlatformError) -> FrameRef | Refusal:
        """The pair the runner computed the lost derived frame `spec_id`, `asked`
        again under, or the retryable refusal of a replay that must wait. A
        replay that fails, or a pair that is no frame's, refuses as `lost`."""
        try:
            ref = FrameRef(spec_id=spec_id, content_version=asked)
        except ValidationError:
            return self._refusal(lost)
        replayed = await replay_derived(ref, self._post_analysis, logger=logger)
        match replayed:
            case ReplayPending() | ReplayBusy():
                return _replay_waits(spec_id, asked, replayed)
            case ReplayFailed():
                return self._refusal(lost)
        return replayed

    async def _post_analysis(self, path: str, body: Mapping[str, Any]) -> httpx2.Response | Refusal:
        """POST `body` to apis' analysis `path` once, for `common.derived_replay`.
        Returns the response whatever its status, or `transient_unavailable` for a
        call that got none. It names the caller and turn as analysis-mcp's own
        analysis calls do (`vouched_caller_headers`): an `ip:` or `user:` caller with its
        surface, user agent and MCP client name, a Studio `conversation:` caller with its turn,
        or the surface shared work serves. It waits as long as a whole
        presentation call may."""
        try:
            headers = dict(await self._auth()) if self._auth else {}
        except ApisAuthError as exc:
            return self._refusal(PlatformTransportError(detail=f"no dfo-apis ID token: {exc}"))
        headers.update(vouched_caller_headers(self._caller_principal))
        timeout = self._attempt_timeout(max(self._retry_budget_s, self._read_timeout_s))
        try:
            return await self._client.post(path, json=dict(body), headers=headers, timeout=timeout)
        except httpx2.TransportError as exc:
            return self._refusal(PlatformTransportError(detail=str(exc)))

    async def _post_create(
        self, intent: Mapping[str, Any], *, write_token: str, caller: Caller
    ) -> httpx2.Response:
        return await self.request(
            "POST",
            _COMPONENTS_ROUTE,
            route=_COMPONENTS_ROUTE,
            json={"intent": dict(intent), "write_token": write_token},
            headers=self._card_write_headers(caller),
        )

    async def revise_component(
        self,
        *,
        component_id: str,
        patch: Mapping[str, Any],
        write_token: str,
        caller: Caller,
    ) -> WriteReply | Refusal:
        # `caller` picks the headers that name who the card counts against
        # (`_card_write_headers`). A revise names the component
        # it targets and merges the same patch into the same stored intent
        # every time -- a repeated identical patch is the platform's
        # structural no-op, so it is safe to retry.
        refusal = _component_id_refusal(component_id) or _write_token_refusal(write_token)
        if refusal is not None:
            return refusal
        # A patch's `frame_ref` goes as given: the field is create-only, and the platform
        # refuses a patch naming it whatever pair it names.
        path = _COMPONENT_ROUTE.format(component_id=component_id)
        try:
            response = await self.request(
                "PATCH",
                path,
                route=_COMPONENT_ROUTE,
                json={"intent": dict(patch)},
                headers={**self._card_write_headers(caller), WRITE_TOKEN_HEADER: write_token},
            )
        except PlatformError as exc:
            return self._refusal(exc)
        body = response.json()
        # The platform lists each patched field in `changed` on a revise it mints. One
        # that lists none for a non-empty patch changed nothing, and answers with the
        # stored revision under the release that minted it.
        return self._write_reply(body, stored=bool(patch) and not body.get("changed"))

    def _card_write_headers(self, caller: Caller) -> dict[str, str]:
        """The headers that tell dfo-apis whose card allowance a create or revise spends.

        A first-party write, Studio's, carries the publish principal, which
        dfo-apis exempts. An external write carries the caller principal and
        the caller the website named, when this process holds the principal
        and the request's `x-dfo-caller` is an `ip:` or `user:` digest
        (`vouched_caller_headers`, with the surface, user agent and MCP client
        name), so dfo-apis counts that client or account. Any other external
        write carries neither, and dfo-apis counts it against the address it
        sees for this service.
        """
        if caller is Caller.FIRST_PARTY:
            principal = self._publish_principal
            return {} if principal is None else {PRINCIPAL_HEADER: principal}
        named = current_caller()
        if named is None or not WEBSITE_CALLER.fullmatch(named):
            return {}
        return vouched_caller_headers(self._caller_principal, caller_required=True)

    async def get_frame_view(
        self,
        *,
        frame_ref: Mapping[str, Any],
        dimension: str | None = None,
        query: str | None = None,
        rebuild_lost_frames: bool = False,
    ) -> Mapping[str, Any] | Refusal:
        frame_ref_or_refusal = _frame_ref_or_refusal(frame_ref)
        if isinstance(frame_ref_or_refusal, Refusal):
            return frame_ref_or_refusal
        spec_id, content_version = frame_ref_or_refusal
        params = {
            k: v for k, v in {"dimension": dimension, "query": query}.items() if v is not None
        } or None
        if content_version is None:
            return await self._newest_frame_view(spec_id, params=params)
        sent = await self._platform_pair(spec_id, content_version)
        if isinstance(sent, Refusal):
            return sent
        platform_spec_id, platform_content_version = sent.pair
        path = _FRAME_ROUTE.format(
            spec_id=platform_spec_id, content_version=platform_content_version
        )
        try:
            response = await self.request("GET", path, route=_FRAME_ROUTE, params=params)
        except PlatformError as exc:
            if rebuild_lost_frames and _frame_lost(exc, spec_id):
                return await self._rebuilt_frame_view(
                    spec_id, content_version, exc, sent=sent, params=params
                )
            return self._refusal(exc)
        return response.json()

    async def _rebuilt_frame_view(
        self,
        spec_id: str,
        asked: str,
        lost: PlatformError,
        *,
        sent: _Sent,
        params: Mapping[str, str] | None,
    ) -> Mapping[str, Any] | Refusal:
        """The view of the frame `spec_id`, `asked`, which the platform refused as
        `lost`, built again, with both pairs under `FRAME_NOTE_KEY` when they differ.
        A `spec_` frame is read at its newest version when that read holds its rows and
        otherwise at the pair the refresh route answered (`_lost_spec_frame`), an `ops_`
        frame at the pair its replay computed."""
        if _resolves_alone(spec_id):
            stand_in = await self._lost_spec_frame(spec_id, asked, lost, sent=sent)
            if isinstance(stand_in, Refusal):
                return stand_in
            if stand_in is None:
                view = await self._newest_frame_view(spec_id, params=params)
                if isinstance(view, Refusal):
                    return view
                how = _FETCHED_AGAIN
                read = (view.get("spec_id"), view.get("content_version"))
            else:
                path = _FRAME_ROUTE.format(**stand_in.frame.as_json())
                view = await self._frame_view(path, route=_FRAME_ROUTE, params=params)
                if isinstance(view, Refusal) or stand_in.named is None:
                    return view
                how = _RENDERED_AGAIN
                read = stand_in.named
        else:
            replayed = await self._replayed(spec_id, asked, lost)
            if isinstance(replayed, Refusal):
                return replayed
            path = _FRAME_ROUTE.format(**replayed.model_dump())
            view = await self._frame_view(path, route=_FRAME_ROUTE, params=params)
            if isinstance(view, Refusal):
                return view
            how = _COMPUTED_AGAIN
            read = (replayed.spec_id, replayed.content_version)
        note = _rebuilt_note(spec_id, asked, how=how, read=read)
        return {**view, FRAME_NOTE_KEY: note}

    async def _newest_frame_view(
        self, spec_id: str, *, params: Mapping[str, str] | None
    ) -> Mapping[str, Any] | Refusal:
        """The view of `spec_id` at its newest version, which apis resolves and
        names in the body. The pair it names gets a mint record
        (`common.materialisation.record_bare_read`), so a later call can name it."""
        path = _SPEC_FRAME_ROUTE.format(spec_id=spec_id)
        view = await self._frame_view(path, route=_SPEC_FRAME_ROUTE, params=params)
        match view:
            case {"spec_id": str(read_id), "content_version": str(version)}:
                await record_bare_read(read_id, version, logger=logger)
        return view

    async def _frame_view(
        self, path: str, *, route: str, params: Mapping[str, str] | None
    ) -> Mapping[str, Any] | Refusal:
        try:
            response = await self.request("GET", path, route=route, params=params)
        except PlatformError as exc:
            return self._refusal(exc)
        return response.json()

    async def get_component(
        self,
        *,
        component_id: str,
        revision: int | None = None,
    ) -> Mapping[str, Any] | Refusal:
        refusal = _component_id_refusal(component_id)
        if refusal is not None:
            return refusal
        path = _COMPONENT_ROUTE.format(component_id=component_id)
        params = {"revision": revision} if revision is not None else None
        try:
            response = await self.request(
                "GET",
                path,
                route=_COMPONENT_ROUTE,
                params=params,
            )
        except PlatformError as exc:
            return self._refusal(exc)
        return response.json()

    async def release(self) -> Mapping[str, Any]:
        """The platform's release document, fetched fresh every call.

        Raises `PlatformError`/`PlatformTransportError` on failure -- the one
        `Assembler` call with no `Refusal` path. On success, caches this
        document's `retry_modes` table for `_refusal` to compose a retry mode
        from.
        """
        response = await self.request("GET", _RELEASE_ROUTE, route=_RELEASE_ROUTE)
        document = response.json()
        retry_modes = document.get("retry_modes")
        if isinstance(retry_modes, Mapping):
            parsed = {code: self._parse_retry_mode(mode) for code, mode in retry_modes.items()}
            self._retry_modes = {code: mode for code, mode in parsed.items() if mode is not None}
        return document

    @staticmethod
    def _parse_retry_mode(value: Any) -> RetryMode | None:
        try:
            return RetryMode(value)
        except ValueError:
            return None

    def _write_reply(self, body: Mapping[str, Any], *, stored: bool = False) -> WriteReply:
        """The wire's create/revise reply, mapped onto `WriteReply`.

        `catalog_version`, `composition_id`, and `composition_revision` are
        deliberately omitted from `WriteReply`. A reply that minted a revision
        under a `catalog_version` other than the one presentation-mcp admitted
        at startup (`held_release`) logs an ERROR, once per distinct value: the
        harness counts charts against the admitted release's limits, which the
        minting release may have moved. A reply with no `catalog_version`, or
        one that returns the `stored` revision of a revise that changed
        nothing, minted nothing and logs nothing.
        `resolved_payload` is kept verbatim for the server to carry in the tool result's
        `_meta`. `write_token` is present on a create's reply alone.

        The wire's `affordance` is the REST door's line naming its `PATCH`
        and `GET` routes. This service omits it too. The equivalent
        guidance lives in `tool_schema.py`'s parameter descriptions, which
        reach a model through `tools/list`.
        """
        if not stored:
            self._check_catalog_version(body.get("catalog_version"))
        return WriteReply(
            component_id=body["component_id"],
            revision=body["revision"],
            changed=tuple(body.get("changed") or ()),
            fact_summary=body["fact_summary"],
            resolved_payload=body.get("resolved_payload"),
            write_token=body.get("write_token"),
            **period_members(body),
        )

    def _check_catalog_version(self, minted: object) -> None:
        held = held_release()
        # Keyed by repr, since a malformed reply may state an unhashable value.
        if (
            held is None
            or minted is None
            or minted == held.catalog_version
            or repr(minted) in self._unadmitted
        ):
            return
        self._unadmitted.add(repr(minted))
        logger.error(
            "platform call minted catalog_version %r, not the admitted %r; the harness "
            "counts charts against the admitted release's limits until it restarts",
            minted,
            held.catalog_version,
        )

    def _refusal(self, exc: PlatformError) -> Refusal:
        """Translate a `PlatformError` into the model-facing `Refusal`."""
        if isinstance(exc, PlatformTransportError):
            return Refusal(
                error="transient_unavailable",
                retry=RetryMode.RETRY_AFTER_DELAY,
                detail=exc.detail or "The platform call failed before a response arrived.",
            )
        if exc.code is None:
            # No problem body parsed: classified by status alone. `detail`
            # holds prose describing the failure for an integrator to read.
            # The status code is logged here for tracing.
            logger.debug("platform call answered %s with no problem body", exc.status)
            if exc.status is not None and exc.status < 500:
                detail = exc.detail or "The platform rejected this call and returned no reason."
                return Refusal(error="request_invalid", retry=RetryMode.DO_NOT_RETRY, detail=detail)
            detail = exc.detail or "The platform failed to answer this call."
            return Refusal(
                error="transient_unavailable", retry=RetryMode.RETRY_AFTER_DELAY, detail=detail
            )
        retry = self._occurrence_retry_mode(exc)
        if exc.code == WRITE_REFUSED:
            detail, fix = _WRITE_REFUSED_DETAIL, _WRITE_REFUSED_FIX
        else:
            detail, fix = exc.detail or "The platform refused this call.", _render_fix(exc)
        if isinstance(exc.trace_id, str) and exc.trace_id:
            logger.warning(
                "platform refused a call code=%s status=%s platform_trace_id=%s",
                exc.code,
                exc.status,
                exc.trace_id,
            )
        return Refusal(
            error=exc.code,
            retry=retry,
            detail=detail,
            fix=fix,
            pointer=exc.pointer,
            limit_name=exc.limit_name,
            ceiling=Ceiling(kind=exc.ceiling_kind, cap=exc.cap, count=exc.count)
            if exc.ceiling_kind
            else None,
        )

    def _occurrence_retry_mode(self, exc: PlatformError) -> RetryMode:
        """The retry mode the problem states (`retry_mode`), when it states a known one.
        A platform that states none answers by `retryable`, giving `DO_NOT_RETRY` when
        false and otherwise the code's mode from the cached `release()` table
        (`_retry_mode_for`)."""
        stated = self._parse_retry_mode(exc.retry_mode)
        if stated is not None:
            return stated
        if exc.retry_mode is not None:
            logger.warning(
                "platform stated an unknown retry_mode %r for code=%s", exc.retry_mode, exc.code
            )
        if not exc.retryable or exc.code is None:
            return RetryMode.DO_NOT_RETRY
        return self._retry_mode_for(exc.code)

    def _retry_mode_for(self, code: str) -> RetryMode:
        """The retry mode for a retryable `code`, from the cached `release()` table.

        Falls back to `RETRY_AFTER_DELAY` for a code the table doesn't name,
        or before the table has ever been populated.
        """
        return self._retry_modes.get(code, RetryMode.RETRY_AFTER_DELAY)

    async def _presentable(
        self, body: Mapping[str, Any]
    ) -> tuple[Mapping[str, Any], _Sent | None] | Refusal:
        """The intent `body` with its `frame_ref` turned into the pair the platform
        holds -- `create_component`'s own hook -- with what was sent for it, `None` when nothing was looked up, or the
        refusal of a frame_ref no pair can be sent for (`_platform_pair`). Unlike
        `get_frame_view`'s own `frame_ref` argument, the one under `body` is
        never locally validated at all (`platform_contract.py`'s own
        docstring: intents and patches stay opaque to this client, `frame_ref`
        being the one exception `get_frame_view` reads). Reads only the two
        fields it needs to decide whether to act -- `body` itself for anything
        that isn't a mapping carrying both as strings, deferring entirely to
        whatever the platform's own intent validation makes of it.
        """
        frame_ref = body.get("frame_ref")
        if not isinstance(frame_ref, Mapping):
            return body, None
        spec_id = frame_ref.get("spec_id")
        content_version = frame_ref.get("content_version")
        if not isinstance(spec_id, str) or not isinstance(content_version, str):
            return body, None
        sent = await self._platform_pair(spec_id, content_version)
        if isinstance(sent, Refusal):
            return sent
        if sent.pair == (spec_id, content_version):
            return body, sent
        platform_spec_id, platform_content_version = sent.pair
        return {
            **body,
            "frame_ref": {
                **frame_ref,
                "spec_id": platform_spec_id,
                "content_version": platform_content_version,
            },
        }, sent

    async def _platform_pair(self, spec_id: str, content_version: str) -> _Sent | Refusal:
        """The pair apis holds for the frame `{spec_id, content_version}`, with the verdict
        of the record read that named it (`common.materialisation.frame_verdict`), or the
        refusal of a frame no pair can be sent for (`_verdict_refusal`).

        A record names the dataset pair (`MintRecord.dataset`); one holding an option no
        read carries refuses `rendering_not_recorded`, since the platform holds the
        version's own rendering under that pair, not the frame's. A pair nothing names, or
        whose stored record does not decode, goes to the platform as given, which
        refuses it `frame_unavailable` when it does not hold it; `get_frame_view` and
        `create_component` with `rebuild_lost_frames` then build it again. A frame whose
        file dfo-apis no longer serves refuses as no longer held, one read from a version
        it took down as taken down, and a record the store or dfo-apis could not read
        retryably, before the platform is called.
        """
        read = await frame_verdict(spec_id, content_version, logger=logger)
        if (refusal := _verdict_refusal(spec_id, content_version, read)) is not None:
            return refusal
        return _Sent(pair=read.held or (spec_id, content_version), read=read)

    async def request(
        self,
        method: str,
        path: str,
        *,
        route: str,
        json: Any | None = None,
        params: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> httpx2.Response:
        """Issue one apis presentation call, retried within a wall-clock budget.

        Args:
            method: HTTP method, e.g. "GET" or "POST".
            path: The interpolated request path, e.g.
                `/api/presentation/components/cmp_1`.
            route: The path *template*, e.g.
                `/api/presentation/components/{component_id}`. Kept separate
                from `path` because it lands on the span as `url.template`,
                which bounds span cardinality.
            json: JSON request body.
            params: Query parameters.
            headers: Further request headers, sent on every attempt. A component
                create and revise send their principal here
                (`_card_write_headers`), and `revise_component` sends
                `WRITE_TOKEN_HEADER`.

        Returns:
            The 2xx `httpx2.Response`.

        Raises:
            PlatformError: apis returned a non-2xx response.
            PlatformTransportError: no response was ever received, or the auth
                provider could not mint a token and nothing was sent.
        """
        try:
            request_headers = dict(await self._auth()) if self._auth else {}
        except ApisAuthError as exc:
            raise PlatformTransportError(detail=f"no dfo-apis ID token: {exc}") from exc
        request_headers.update(headers or {})
        call_budget_s = max(self._retry_budget_s, self._read_timeout_s)

        with tracer.start_as_current_span(
            "platform.request",
            attributes={"http.request.method": method, "url.template": route},
        ) as call_span:
            start = time.monotonic()
            deadline = start + call_budget_s
            attempt = 0
            result: PlatformError | None = None

            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                attempt += 1
                with tracer.start_as_current_span(
                    "platform.attempt",
                    attributes={"http.request.resend_count": attempt - 1},
                ) as attempt_span:
                    try:
                        async with asyncio.timeout(remaining):
                            attempted = await self._attempt(
                                method,
                                path,
                                json=json,
                                params=params,
                                headers=request_headers,
                                timeout=min(self._read_timeout_s, remaining),
                            )
                    except TimeoutError:
                        # Builtin `TimeoutError`, distinct from
                        # `httpx2.TimeoutException`. `asyncio.timeout` bounds
                        # connect, write and pool as well as read, so an
                        # attempt that keeps trickling bytes cannot outlive
                        # the budget.
                        attempted = PlatformTransportError(
                            detail=f"attempt exceeded the call's {call_budget_s:.1f}s retry budget"
                        )
                    if isinstance(attempted, httpx2.Response):
                        attempt_span.set_attribute(
                            "http.response.status_code", attempted.status_code
                        )
                        call_span.set_attribute("http.response.status_code", attempted.status_code)
                        call_span.set_attribute("http.request.resend_count", attempt - 1)
                        return attempted
                    result = attempted
                    if result.status is not None:
                        attempt_span.set_attribute("http.response.status_code", result.status)

                should_retry = self._should_retry(result) and attempt < self._max_attempts
                backoff = 0.0
                if should_retry:
                    backoff = random.uniform(0, self._backoff_base_s * (2 ** (attempt - 1)))
                    if time.monotonic() + backoff >= deadline:
                        should_retry = False

                if not should_retry:
                    break
                await self._sleep(backoff)

            if result is None:
                # Only on a zero or negative budget. A typed error keeps
                # every failure leaving here a `PlatformError`.
                result = PlatformTransportError(
                    detail=f"the call's {call_budget_s:.1f}s budget expired before any attempt"
                )
            call_span.set_attribute("http.request.resend_count", attempt - 1)
            if result.status is not None:
                call_span.set_attribute("http.response.status_code", result.status)
            raise result

    async def _attempt(
        self,
        method: str,
        path: str,
        *,
        json: Any | None,
        params: Mapping[str, Any] | None,
        headers: Mapping[str, str],
        timeout: float,
    ) -> httpx2.Response | PlatformError:
        """Issue one HTTP attempt, returning the response or a classified error.

        Never raises for ordinary failure modes (transport errors, non-2xx
        responses). Those become the return value, so `request()`'s retry
        loop decides what to do with them.
        """
        try:
            response = await self._client.request(
                method,
                path,
                json=json,
                params=params,
                headers=headers,
                timeout=self._attempt_timeout(timeout),
            )
        except httpx2.TransportError as exc:
            return PlatformTransportError(detail=str(exc))
        if response.is_success:
            return response
        return self._to_platform_error(response)

    def _attempt_timeout(self, read: float) -> httpx2.Timeout:
        """Build the per-attempt timeout, varying only the read deadline."""
        return httpx2.Timeout(self._connect_timeout_s, read=read)

    def _to_platform_error(self, response: httpx2.Response) -> PlatformError:
        """Classify a non-2xx response into a `PlatformError`.

        Falls back to treating any unparsed 5xx as retryable and any
        unparsed 4xx as not, leaving `code` as `None` either way -- `code` is
        only ever read off the wire.
        """
        problem = _parse_problem_json(response.content)
        if problem is None:
            return PlatformError(
                status=response.status_code,
                code=None,
                retryable=response.status_code >= 500,
            )
        over_ceiling = problem.get("code") == "over_ceiling"
        return PlatformError(
            status=response.status_code,
            code=problem.get("code"),
            retryable=bool(problem.get("retryable", False)),
            detail=problem.get("detail"),
            pointer=problem.get("pointer"),
            alternatives=problem.get("alternatives"),
            issues=problem.get("issues"),
            constraint_id=problem.get("constraint_id"),
            truncated=bool(problem.get("truncated", False)),
            trace_id=problem.get("trace_id"),
            cause_code=_cause_code(problem),
            limit_name=_str_member(problem, "limit_name"),
            ceiling_kind=_str_member(problem, "ceiling_kind") if over_ceiling else None,
            cap=_int_member(problem, "cap") if over_ceiling else None,
            count=_int_member(problem, "count") if over_ceiling else None,
            retry_mode=problem.get("retry_mode")
            if isinstance(problem.get("retry_mode"), str)
            else None,
        )

    def _should_retry(self, error: PlatformError) -> bool:
        """Whether `error` is eligible for another attempt.

        Every call this client makes is safe to repeat: a read changes nothing,
        a revise merges the same patch into the same stored intent, and a create carries its own write token, so
        the platform answers a repeat with the draft the first attempt stored.
        A transport error is therefore always eligible, and so is a received
        5xx that reports `retryable: true` (a platform `timeout` 504 can arrive
        while the worker still commits). A 4xx describes the request, so
        repeating it reproduces it.
        """
        if isinstance(error, PlatformTransportError):
            return True
        if error.status is not None and error.status < 500:
            return False
        return error.retryable
