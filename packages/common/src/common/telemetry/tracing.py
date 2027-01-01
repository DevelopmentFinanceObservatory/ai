"""Telemetry for all dfo-ai services, on Langfuse, a generic OTLP endpoint, or off.

Every span of one unit of work (a harness turn) lands on one trace seeded on its id, so a turn
paused and resumed by another request or instance stays one trace, and no span outlives the request
that opened it.

Third-party imports are lazy, so the module stays cheap to import when telemetry is off.
"""

# ruff: noqa: PLC0415 -- every third-party import below is deliberately lazy
# (see module docstring); that's this file's whole reason for existing.

from __future__ import annotations

import asyncio
import contextvars
import hashlib
import logging
import os
import secrets
import threading
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager, suppress
from dataclasses import dataclass
from functools import cache
from typing import Any, Literal

from common.mcp.meta_keys import SESSION_META_KEY, TAGS_META_KEY, USER_META_KEY

logger = logging.getLogger(__name__)
_TRACER_NAME = "common.telemetry"

_LANGFUSE_ENV_VARS = ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_BASE_URL")

_AUTH_CHECK_THREAD_NAME = "langfuse-auth-check"
_FLUSH_THREAD_NAME = "telemetry-flush"

_CAPTURE_MESSAGE_CONTENT_VAR = "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT"

# A longer wait would hold a response open on an unreachable backend, whose export times out after
# `LANGFUSE_TIMEOUT`, 5 seconds by default.
FLUSH_TIMEOUT_SECONDS = 3.0

# Exporters and the Langfuse UI handle large attributes poorly. The limit is for a string and for
# the number of metadata entries.
_MAX_EVENT_STR_CHARS = 500
_MAX_EVENT_METADATA_ITEMS = 32

# The observation a close writes, and the Langfuse trace name of every span of a turn, on an MCP
# server too.
TURN_SPAN_NAME = "turn"
# The observation a pause writes. A reader that sees names and no metadata, as the Langfuse BigQuery
# export does, tells a pause from a close by it.
TURN_PAUSE_NAME = "turn.pause"
TURN_SEGMENT_NAME = "turn.segment"

# The Langfuse SDK's variable, which an operator sets by hand, goes before the one Cloud Run sets.
_RELEASE_VARS = ("LANGFUSE_RELEASE", "K_REVISION")

_MCP_SDK_SCOPE = "mcp-python-sdk"

type Backend = Literal["langfuse", "otel", "off"]
type EventLevel = Literal["DEBUG", "DEFAULT", "WARNING", "ERROR"]

_configured = False
# Set once and never revisited, so no reader can drift from what `init_telemetry` decided.
_backend: Literal["langfuse", "otel"] | None = None
# Later failures log at DEBUG, so a broken exporter is visible once without a line per event.
_event_failure_warned = False
# Single-flight state for `flush_telemetry`, guarded by `_flush_lock`. The flush thread checks
# `_flush_pending` and clears `_flush_running` in one locked step, so a call is either seen by the
# running thread or starts its own flush. It takes that step before it wakes the pass's waiters.
_flush_lock = threading.Lock()
_flush_running = False
_flush_pending = False
_flush_waiters: list[Callable[[], None]] = []

# Marks the context that entered a `_use_turn_span` block, so leaving the block in another one is
# recognisable.
_turn_scope_marker: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "dfo_turn_scope_marker", default=False
)


def backend() -> Backend:
    """The backend `init_telemetry` resolved, `"off"` when there is none or before it runs."""
    return _backend or "off"


def init_telemetry(*, service_name: str) -> None:
    """Configure tracing from the environment. It makes no network call to decide, and a second call
    does nothing.
    """
    global _configured  # noqa: PLW0603 -- deliberate idempotent-init state
    if _configured:
        return
    _configured = True

    try:
        disabled_reason = _start_backend(service_name=service_name)
    except Exception:
        logger.exception(
            "Telemetry disabled for %s: the exporter could not be constructed", service_name
        )
        return
    if disabled_reason is not None:
        logger.warning(
            "Telemetry disabled for %s (%s); no traces will be exported",
            service_name,
            disabled_reason,
        )


def _start_backend(*, service_name: str) -> str | None:
    """Returns why no backend was selected, or `None` when one came up. Raises when the selected
    exporter cannot be constructed.
    """
    global _backend  # noqa: PLW0603 -- the backend is fixed once the exporter exists
    disabled_reason = _otel_sdk_disabled_reason()
    if disabled_reason is not None:
        return disabled_reason

    missing = [var for var in _LANGFUSE_ENV_VARS if not os.getenv(var)]
    if not missing:
        disabled_reason = _langfuse_disabled_reason()
        if disabled_reason is None:
            _capture_message_content()
            _init_langfuse(service_name=service_name)
        return disabled_reason
    if os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT"):
        _capture_message_content()
        _init_otel(service_name=service_name)
        _backend = "otel"
        return None
    if len(missing) == len(_LANGFUSE_ENV_VARS):
        return "no LANGFUSE_* or OTEL_EXPORTER_OTLP_ENDPOINT set"
    return f"LANGFUSE_* incomplete, missing {', '.join(missing)}"


def _capture_message_content() -> None:
    """Have the agents write message content on their spans, which they do not by default. A value
    already in the environment, even an empty one, is left as it is.
    """
    os.environ.setdefault(_CAPTURE_MESSAGE_CONTENT_VAR, "SPAN_ONLY")


def _otel_sdk_disabled_reason() -> str | None:
    """The SDK's tracer provider then hands out no-op tracers. The SDK compares the value lowercased
    and stripped, and so does this.
    """
    if os.getenv("OTEL_SDK_DISABLED", "").strip().lower() == "true":
        return "OTEL_SDK_DISABLED=true"
    return None


def _langfuse_disabled_reason() -> str | None:
    """Why the Langfuse SDK would export nothing although its credentials are set, or `None`. A
    sample rate the SDK rejects is left to it: creating the client raises, which `init_telemetry`
    reports.
    """
    if os.getenv("LANGFUSE_TRACING_ENABLED", "true").lower() == "false":
        return "LANGFUSE_TRACING_ENABLED=false"
    with suppress(ValueError):
        if float(os.getenv("LANGFUSE_SAMPLE_RATE", "1.0")) == 0.0:
            return "LANGFUSE_SAMPLE_RATE=0"
    return None


def _init_langfuse(*, service_name: str) -> None:
    """Create the Langfuse client and check the credentials in the background.

    The SDK keeps the first client built in a process and ignores the arguments of a later one, so
    this has to run before anything else builds one. Spans are exported whatever the check finds, so
    the backend is recorded before it.
    """
    global _backend  # noqa: PLW0603 -- the backend is fixed the moment the exporter exists
    from langfuse import Langfuse

    if _langfuse_client_exists():
        logger.warning(
            "A Langfuse client already exists in %s, so its exporter stays in force and "
            "may export credentials in span URIs unredacted",
            service_name,
        )
    client = Langfuse(
        span_exporter=_langfuse_exporter(),
        release=deploy_release(),
        should_export_span=_export_span,
    )
    _backend = "langfuse"
    logger.info("Telemetry configured for %s via Langfuse", service_name)
    try:
        threading.Thread(
            target=_check_langfuse_auth,
            args=(client, service_name),
            name=_AUTH_CHECK_THREAD_NAME,
            daemon=True,
        ).start()
    except Exception:
        logger.warning(
            "Langfuse auth check for %s could not be started; credentials are unchecked",
            service_name,
            exc_info=True,
        )


def _langfuse_exporter() -> Any:
    """The OTLP exporter the Langfuse SDK builds by default, behind `UriRedactingExporter` so no
    span has a whole credential URI.

    The SDK wires no endpoint, credentials, headers or timeout into an exporter it is handed, so
    this sets them. `x-langfuse-ingestion-version: 4` is what the SDK asks of a custom exporter so
    that a Langfuse v4 server processes the spans in real time.
    """
    import base64

    from langfuse import __version__ as langfuse_version

    # Private SDK helpers, so the exporter follows the SDK's compression and batch-size settings.
    from langfuse._client.span_processor import (
        _resolve_compression,
        _resolve_max_batch_size_bytes,
    )
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

    from common.telemetry.uri_redaction import UriRedactingExporter

    public_key = os.environ["LANGFUSE_PUBLIC_KEY"]
    secret_key = os.environ["LANGFUSE_SECRET_KEY"]
    credentials = base64.b64encode(f"{public_key}:{secret_key}".encode()).decode("ascii")
    path = os.getenv("LANGFUSE_OTEL_TRACES_EXPORT_PATH") or "api/public/otel/v1/traces"
    return UriRedactingExporter(
        OTLPSpanExporter(
            endpoint=f"{os.environ['LANGFUSE_BASE_URL']}/{path}",
            headers={
                "Authorization": f"Basic {credentials}",
                "x-langfuse-sdk-name": "python",
                "x-langfuse-sdk-version": langfuse_version,
                "x-langfuse-public-key": public_key,
                "x-langfuse-ingestion-version": "4",
            },
            timeout=int(os.getenv("LANGFUSE_TIMEOUT", "5")),
            compression=_resolve_compression(None),
            max_request_size=_resolve_max_batch_size_bytes(),
        )
    )


def _langfuse_client_exists() -> bool:
    """Whether the SDK already has a client. The SDK has no public query for it, so this reads its
    registry and answers `False` if that moves: the answer only decides whether to log a WARNING.
    """
    try:
        from langfuse._client.resource_manager import LangfuseResourceManager

        return bool(LangfuseResourceManager._instances)
    except Exception:
        logger.debug("could not tell whether a Langfuse client exists", exc_info=True)
        return False


def _check_langfuse_auth(client: Any, service_name: str) -> None:
    """`auth_check` blocks for up to the SDK's request timeout, so this runs on its own thread. It
    changes no state, and the exporter keeps retrying.
    """
    try:
        if client.auth_check():
            return
    except Exception:
        logger.warning(
            "Langfuse auth check errored for %s; traces may not be reaching Langfuse "
            "(check LANGFUSE_BASE_URL and the key pair)",
            service_name,
            exc_info=True,
        )
        return
    logger.warning(
        "Langfuse auth check failed for %s; traces may not be reaching Langfuse "
        "(check LANGFUSE_BASE_URL and the key pair)",
        service_name,
    )


def _init_otel(*, service_name: str) -> None:
    from opentelemetry import trace
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import SERVICE_NAME, Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    from common.telemetry.uri_redaction import UriRedactingExporter

    provider = TracerProvider(resource=Resource.create({SERVICE_NAME: service_name}))
    provider.add_span_processor(BatchSpanProcessor(UriRedactingExporter(OTLPSpanExporter())))
    trace.set_tracer_provider(provider)
    logger.info("Telemetry configured for %s via OTLP", service_name)


@dataclass(frozen=True, slots=True)
class _TurnSpan:
    """The handle `_start_turn_span` returns.

    `context` is the context `scope` was entered in and must be exited in: a context token can only
    be reset in the context that created it, and an async generator can be closed in another one.
    `observation` is `None` off Langfuse.
    """

    scope: Any
    context: contextvars.Context
    otel_context: Any
    observation: Any | None


def _export_span(span: Any) -> bool:
    """Whether the Langfuse exporter sends `span`: the SDK's default filter, or the `mcp` SDK's `MCP
    send tools/call` span.

    That span is the parent of the server's span, which passes the default filter. Without it, every
    tool call's server span would reach Langfuse with a parent that is not on the trace.
    """
    from langfuse import is_default_export_span

    if is_default_export_span(span):
        return True
    scope = span.instrumentation_scope
    return (
        scope is not None
        and scope.name == _MCP_SDK_SCOPE
        and (span.attributes or {}).get("mcp.method.name") == "tools/call"
    )


def deploy_release() -> str | None:
    """The revision this process runs as, or `None`, as in local dev and tests. Where it is `None`,
    the Langfuse SDK may still take a release from a CI variable such as `GITHUB_SHA`.
    """
    return next((value for name in _RELEASE_VARS if (value := os.environ.get(name))), None)


@contextmanager
def turn_segment(
    external_id: str,
    *,
    session_id: str | None = None,
    user_id: str | None = None,
    tags: Sequence[str] = (),
) -> Generator[None]:
    """Run the block inside one `TURN_SEGMENT_NAME` span on the trace of `external_id`.

    The trace id is `Langfuse.create_trace_id(seed=external_id)`, so a person with only
    `external_id` can find the trace. The Langfuse SDK drops a `session_id` over 200 characters.

    A block that raises ends the segment at `ERROR` with the exception's class name and no text. A
    cancel or a close ends it at the default level, since a stopped or dropped stream is no fault.
    """
    handle = start_turn_segment(external_id, session_id=session_id, user_id=user_id, tags=tags)
    error: str | None = None
    try:
        with use_turn_segment(handle):
            yield
    except Exception as exc:
        error = type(exc).__name__
        raise
    finally:
        end_turn_segment(handle, status=error)


def start_turn_segment(
    external_id: str,
    *,
    session_id: str | None = None,
    user_id: str | None = None,
    tags: Sequence[str] = (),
    trace_metadata: Mapping[str, str] | None = None,
) -> Any | None:
    """Open the span `turn_segment` opens, for a caller whose segment starts and ends in different
    places. `None` means the caller runs untraced.
    """
    return _start_turn_span(
        external_id,
        name=TURN_SEGMENT_NAME,
        session_id=session_id,
        user_id=user_id,
        tags=tags,
        trace_metadata=trace_metadata,
    )


def use_turn_segment(handle: Any | None) -> AbstractContextManager[None]:
    """Make the segment behind `handle` current for a `with` block and every task started inside it,
    without ending it.
    """
    return _use_turn_span(handle if isinstance(handle, _TurnSpan) else None)


def end_turn_segment(
    handle: Any | None,
    *,
    status: str | None = None,
    level: EventLevel = "ERROR",
    attributes: Mapping[str, str] | None = None,
) -> None:
    """End the segment behind `handle`, from any task. `status` is a machine-readable code. Never
    raises.
    """
    _end_turn_span(
        handle if isinstance(handle, _TurnSpan) else None,
        error=status,
        level=level,
        attributes=attributes,
    )


# Neither is a failure: `cancelled` is a unit of work ended by a Stop or by the client leaving, and
# `abandoned` one a newer unit of work closed.
WARNING_TURN_ERRORS = frozenset({"cancelled", "abandoned"})


def record_turn_outcome(
    external_id: str,
    *,
    session_id: str | None = None,
    user_id: str | None = None,
    tags: Sequence[str] = (),
    trace_metadata: Mapping[str, str] | None = None,
    request: Any = None,
    response: Any = None,
    error: str | None = None,
    paused: bool = False,
) -> None:
    """Write how the unit of work `external_id` ended, or that it paused, as one zero-duration
    observation on its trace. Never raises.

    On Langfuse, an evaluator filtered on the name `turn` reads `request` and `response` as its
    input and output. `error` is a machine-readable code. Each call writes an observation, so a unit
    of work can have several pauses and closes, and a reader picks one close by rule.
    """
    metadata = {"dfo.turn_error": error} if error else {}
    if paused:
        metadata["dfo.turn_status"] = "paused"
    handle = _start_turn_span(
        external_id,
        name=TURN_PAUSE_NAME if paused else TURN_SPAN_NAME,
        session_id=session_id,
        user_id=user_id,
        tags=tags,
        metadata=metadata,
        trace_metadata=trace_metadata,
    )
    _end_turn_span(
        handle,
        request=request,
        response=response,
        error=error,
        level="WARNING" if error in WARNING_TURN_ERRORS else "ERROR",
    )


@contextmanager
def root_if_span_ended(name: str) -> Generator[bool]:
    """Run the block inside a root observation on the turn's trace, and yield `True`, when the
    enclosing `turn_segment`'s span has ended. Otherwise run it as it is and yield `False`.

    A task such as an early mint can outlive the segment's request, and the root gives what it
    records a live parent. A caller that sees `True` calls `flush_telemetry` after the block. Never
    raises.
    """
    handle: _TurnSpan | None = None
    try:
        from opentelemetry import context as otel_context_api
        from opentelemetry import trace

        segment = otel_context_api.get_value(_turn_span_key())
        if not isinstance(segment, trace.Span):
            segment = trace.INVALID_SPAN
        context = segment.get_span_context()
        # A segment the sampler dropped is live and records nothing, so only a sampled one that
        # stopped recording has ended.
        if (
            _backend is not None
            and context.is_valid
            and context.trace_flags.sampled
            and not segment.is_recording()
        ):
            call_meta = turn_call_meta()
            session = call_meta.get(SESSION_META_KEY)
            user = call_meta.get(USER_META_KEY)
            tags = call_meta.get(TAGS_META_KEY)
            handle = _start_turn_span(
                None,
                name=name,
                session_id=session if isinstance(session, str) else None,
                user_id=user if isinstance(user, str) else None,
                tags=[tag for tag in tags if isinstance(tag, str)]
                if isinstance(tags, list)
                else (),
                trace_id=context.trace_id,
            )
    except Exception:
        logger.debug("failed to open a root for an ended span -- continuing", exc_info=True)
    try:
        with _use_turn_span(handle):
            yield handle is not None
    finally:
        _end_turn_span(handle)


def _start_turn_span(
    external_id: str | None,
    *,
    name: str,
    session_id: str | None = None,
    user_id: str | None = None,
    tags: Sequence[str] = (),
    metadata: Mapping[str, str] | None = None,
    trace_metadata: Mapping[str, str] | None = None,
    trace_id: int | None = None,
) -> _TurnSpan | None:
    """Open one root span on the trace of `external_id`, or on `trace_id` when the caller has only
    that. `None` when telemetry is off or opening the span fails.

    It opens in a private copy of the caller's context, so nothing is left attached there, and from
    an empty OpenTelemetry context, so the span is a root (on OTLP a child of the turn's synthetic
    parent) whatever span is current here.
    """
    if _backend is None:
        return None
    try:
        from opentelemetry import context as otel_context_api
        from opentelemetry import trace

        context = contextvars.copy_context()
        context.run(otel_context_api.attach, otel_context_api.Context())
        if trace_id is None:
            assert external_id is not None, "a turn span names its trace"
            trace_id = _seeded_trace_id(external_id)
        scope, observation = context.run(
            _enter_turn_scope,
            external_id,
            trace_id,
            name,
            session_id,
            user_id,
            list(tags),
            dict(metadata or {}),
            dict(trace_metadata or {}),
        )
        otel_context = context.run(otel_context_api.get_current)
        # Kept beside the call meta, so `root_if_span_ended` reads the turn span itself however deep
        # the current span sits under it.
        otel_context = otel_context_api.set_value(
            _turn_span_key(), trace.get_current_span(otel_context), otel_context
        )
        return _TurnSpan(
            scope=scope, context=context, otel_context=otel_context, observation=observation
        )
    except Exception:
        logger.exception("failed to open a turn span for %s -- continuing untraced", external_id)
        return None


def _enter_turn_scope(
    external_id: str | None,
    trace_id: int,
    name: str,
    session_id: str | None,
    user_id: str | None,
    tags: list[str],
    extra_metadata: dict[str, str],
    trace_metadata: dict[str, str],
) -> tuple[Any, Any | None]:
    """Returns the entered context manager and the Langfuse observation, `None` off Langfuse. The
    scope exits the attribute propagation and the call meta before the span.
    """
    attributes = {"dfo.external_id": external_id} if external_id is not None else {}
    if _backend == "langfuse":
        from langfuse import get_client, propagate_attributes

        derived = format(trace_id, "032x")
        metadata: dict[str, Any] = {**attributes, **extra_metadata}
        with ExitStack() as stack:
            observation = stack.enter_context(
                get_client().start_as_current_observation(
                    name=name,
                    as_type="span",
                    trace_context={"trace_id": derived},
                    metadata=metadata,
                )
            )
            stack.enter_context(
                propagate_attributes(
                    trace_name=TURN_SPAN_NAME,
                    session_id=session_id or None,
                    user_id=user_id or None,
                    tags=tags or None,
                    metadata=trace_metadata or None,
                )
            )
            call_meta: dict[str, Any] = {}
            if session_id:
                call_meta[SESSION_META_KEY] = session_id
            if user_id:
                call_meta[USER_META_KEY] = user_id
            if tags:
                call_meta[TAGS_META_KEY] = list(tags)
            if call_meta:
                stack.enter_context(_hold_turn_call_meta(call_meta))
            scope = stack.pop_all()
        logger.debug("%s span opened: %s -> langfuse trace %s", name, external_id, derived)
        return scope, observation

    from opentelemetry import trace

    scope = trace.get_tracer(_TRACER_NAME).start_as_current_span(
        name, context=_seeded_trace_context(trace_id), attributes=attributes
    )
    scope.__enter__()
    return scope, None


def _seeded_trace_id(external_id: str) -> int:
    """The trace id `Langfuse.create_trace_id(seed=external_id)` computes, so a plain OTLP backend
    gets the same one.
    """
    return int.from_bytes(hashlib.sha256(external_id.encode("utf-8")).digest()[:16])


def _seeded_trace_context(trace_id: int) -> Any:
    """A context whose current span is the turn's synthetic parent. Its span id is read off
    `trace_id`, so every root of one turn has one parent, including an early-mint root that knows
    only the trace id.
    """
    from opentelemetry import trace

    digest = hashlib.sha256(trace_id.to_bytes(16)).digest()
    parent = trace.SpanContext(
        trace_id=trace_id,
        span_id=int.from_bytes(digest[:8]) or 1,
        is_remote=True,
        trace_flags=trace.TraceFlags(trace.TraceFlags.SAMPLED),
    )
    return trace.set_span_in_context(trace.NonRecordingSpan(parent))


@cache
def _turn_call_meta_key() -> str:
    """A private key, so no other code can set or read it by name."""
    from opentelemetry import context as otel_context_api

    return otel_context_api.create_key("dfo.turn_call_meta")


@cache
def _turn_span_key() -> str:
    from opentelemetry import context as otel_context_api

    return otel_context_api.create_key("dfo.turn_span")


@contextmanager
def _hold_turn_call_meta(call_meta: dict[str, Any]) -> Generator[None]:
    from opentelemetry import context as otel_context_api

    token = otel_context_api.attach(otel_context_api.set_value(_turn_call_meta_key(), call_meta))
    try:
        yield
    finally:
        otel_context_api.detach(token)


def turn_call_meta() -> dict[str, Any]:
    """The session, user and tags of the enclosing `turn_segment`, to pass as the `meta` of a
    client's `call_tool`. Never raises.
    """
    try:
        from opentelemetry import context as otel_context_api

        call_meta = otel_context_api.get_value(_turn_call_meta_key())
    except Exception:
        logger.debug("failed to read the turn call meta -- continuing", exc_info=True)
        return {}
    if not isinstance(call_meta, dict):
        return {}
    return {str(key): value for key, value in call_meta.items()}


@contextmanager
def use_call_session(
    session_id: str | None, *, user_id: str | None = None, tags: Sequence[str] = ()
) -> Generator[None]:
    """Put the Langfuse session, user and tags on the current span and every span opened in the
    block, for an MCP server whose client sent them in `_meta`. They are not put in baggage, so
    no outbound HTTP request carries them. Never raises.
    """
    with ExitStack() as stack:
        if _backend == "langfuse" and session_id:
            try:
                from langfuse import propagate_attributes

                stack.enter_context(
                    propagate_attributes(
                        session_id=session_id,
                        user_id=user_id or None,
                        tags=list(tags) or None,
                        trace_name=TURN_SPAN_NAME,
                        as_baggage=False,
                    )
                )
            except Exception:
                logger.debug("failed to propagate a call session -- continuing", exc_info=True)
        yield


@contextmanager
def _use_turn_span(handle: _TurnSpan | None) -> Generator[None]:
    """Make the span behind `handle` current for the block and every task started inside it. Never
    raises and never ends the span.

    A context token can only be detached in the context that made it. An async generator closed
    after its task was cancelled leaves the block in another context, where there is nothing to
    restore, so nothing is detached there.
    """
    attached: tuple[Any, contextvars.Token[bool]] | None = None
    if isinstance(handle, _TurnSpan):
        try:
            from opentelemetry import context as otel_context_api

            token = otel_context_api.attach(handle.otel_context)
            attached = (token, _turn_scope_marker.set(True))
        except Exception:
            logger.debug("failed to attach a turn span -- continuing", exc_info=True)
    try:
        yield
    finally:
        if attached is not None:
            _leave_turn_scope(*attached)


def _leave_turn_scope(token: Any, marker: contextvars.Token[bool]) -> None:
    try:
        _turn_scope_marker.reset(marker)
    except ValueError:
        logger.debug("turn span scope left in another context; nothing to detach")
        return
    except Exception:
        logger.debug("failed to leave a turn span scope -- continuing", exc_info=True)
        return
    try:
        from opentelemetry import context as otel_context_api

        otel_context_api.detach(token)
    except Exception:
        logger.debug("failed to detach a turn span -- continuing", exc_info=True)


def _end_turn_span(
    handle: _TurnSpan | None,
    *,
    request: Any = None,
    response: Any = None,
    error: str | None = None,
    level: EventLevel = "ERROR",
    attributes: Mapping[str, str] | None = None,
) -> None:
    """End a span opened by `_start_turn_span`, from any asyncio task. `error` is a machine-readable
    code, with no exception text. An error from closing the span is swallowed, since telemetry
    must not break what the caller was doing.
    """
    if not isinstance(handle, _TurnSpan):
        return
    if attributes:
        try:
            from opentelemetry import trace

            trace.get_current_span(handle.otel_context).set_attributes(dict(attributes))
        except Exception:
            logger.debug("failed to set a turn span's attributes -- continuing", exc_info=True)
    if handle.observation is not None:
        try:
            handle.observation.update(
                input=request,
                output=response,
                level=level if error else None,
                status_message=error or None,
                **({"metadata": dict(attributes)} if attributes else {}),
            )
        except Exception:
            logger.debug("failed to record a turn's input and output -- continuing", exc_info=True)
    try:
        handle.context.run(handle.scope.__exit__, None, None, None)
    except Exception:
        logger.debug("failed to close a turn span -- continuing", exc_info=True)


@dataclass(frozen=True, slots=True)
class RequestSpan:
    observation: Any | None
    span: Any

    def set_attributes(self, attributes: Mapping[str, Any]) -> None:
        if not attributes:
            return
        try:
            self.span.set_attributes(dict(attributes))
        except Exception:
            logger.debug("failed to set request span attributes -- continuing", exc_info=True)
        if self.observation is not None:
            try:
                self.observation.update(metadata=dict(attributes))
            except Exception:
                logger.debug("failed to set request span metadata -- continuing", exc_info=True)

    def record_outcome(self, *, level: EventLevel, status_message: str) -> None:
        """Never raises. Under plain OpenTelemetry only an `ERROR` changes the span: the other
        levels have no OpenTelemetry status, and a server span leaves its status unset for a
        failure the caller caused.
        """
        try:
            if self.observation is not None:
                self.observation.update(level=level, status_message=status_message)
            elif level == "ERROR":
                from opentelemetry.trace import Status, StatusCode

                self.span.set_status(Status(StatusCode.ERROR, status_message))
        except Exception:
            logger.debug("failed to record a request outcome -- continuing", exc_info=True)


@contextmanager
def use_request_span(name: str) -> Generator[RequestSpan]:
    """Run the block in a span the backend records, so `current_trace_id` names a trace an operator
    can open.

    fastmcp opens a SERVER span per request, so under plain OTel nothing opens here: a second span
    would split the request in two. Langfuse's default filter does not export fastmcp's span, so
    under Langfuse the block gets an observation. With no valid span current, a non-recording one
    keeps the id the same through the block.
    """
    from opentelemetry import trace

    observation = None
    with ExitStack() as stack:
        try:
            if _backend == "langfuse":
                from langfuse import get_client

                observation = stack.enter_context(
                    get_client().start_as_current_observation(name=name, as_type="span")
                )
            elif not trace.get_current_span().get_span_context().is_valid:
                stack.enter_context(trace.use_span(_untraced_span(), end_on_exit=False))
        except Exception:
            logger.debug("failed to open request span %s -- continuing as is", name, exc_info=True)
        handle = RequestSpan(observation=observation, span=trace.get_current_span())
        try:
            yield handle
        except Exception as exc:
            handle.record_outcome(level="ERROR", status_message=type(exc).__name__)
            raise


def _untraced_span() -> Any:
    from opentelemetry import trace

    context = trace.SpanContext(
        trace_id=secrets.randbits(128) or 1,
        span_id=secrets.randbits(64) or 1,
        is_remote=False,
    )
    return trace.NonRecordingSpan(context)


def current_trace_id() -> str:
    """The current trace's id. With no valid span current, a fresh random id, so a log line and the
    reply it explains still share one.
    """
    from opentelemetry import trace

    span_context = trace.get_current_span().get_span_context()
    if span_context.is_valid:
        return trace.format_trace_id(span_context.trace_id)
    return secrets.token_hex(16)


def record_span(name: str, attributes: dict[str, Any]) -> None:
    """Open and close a child span of the current span, for a point-in-time fact with no work to
    wrap. Errors are swallowed.

    On Langfuse the span must come from the Langfuse client, whose span processor drops a plain OTel
    span without a `gen_ai.*` attribute.
    """
    try:
        if _backend == "langfuse":
            from langfuse import get_client

            with get_client().start_as_current_observation(
                name=name, as_type="span", metadata=attributes
            ):
                pass
            return

        from opentelemetry import trace

        with trace.get_tracer(_TRACER_NAME).start_as_current_span(name, attributes=attributes):
            pass
    except Exception:
        logger.debug("failed to record span %s -- continuing", name, exc_info=True)


@contextmanager
def work_span(
    name: str, attributes: Mapping[str, Any]
) -> Generator[Callable[[Mapping[str, Any]], None]]:
    """A child span around the block, with `attributes` and what the block adds through the callable
    it is given. Telemetry errors are logged and swallowed, and an exception the block raises
    propagates.
    """
    manager: AbstractContextManager[Any] | None = None
    add: Callable[[Mapping[str, Any]], None] | None = None
    try:
        if _backend == "langfuse":
            from langfuse import get_client

            manager = get_client().start_as_current_observation(
                name=name, as_type="span", metadata=dict(attributes)
            )
            observation = manager.__enter__()

            def add_metadata(added: Mapping[str, Any]) -> None:
                observation.update(metadata=dict(added))

            add = add_metadata
        else:
            from opentelemetry import trace

            manager = trace.get_tracer(_TRACER_NAME).start_as_current_span(
                name, attributes=dict(attributes)
            )
            add = manager.__enter__().set_attributes
    except Exception:
        manager, add = None, None
        logger.debug("failed to open span %s -- continuing", name, exc_info=True)

    def note(added: Mapping[str, Any]) -> None:
        if add is None:
            return
        try:
            add(added)
        except Exception:
            logger.debug("failed to add to span %s -- continuing", name, exc_info=True)

    def close(error: BaseException | None) -> None:
        if manager is None:
            return
        try:
            if error is None:
                manager.__exit__(None, None, None)
            else:
                manager.__exit__(type(error), error, error.__traceback__)
        except Exception as closing:
            if closing is not error:
                logger.debug("failed to close span %s -- continuing", name, exc_info=True)

    try:
        yield note
    except BaseException as error:
        close(error)
        raise
    close(None)


async def flush_telemetry(*, timeout_seconds: float = FLUSH_TIMEOUT_SECONDS) -> None:
    """Export the spans queued so far, waiting at most `timeout_seconds`. Call it before a response
    ends: a platform that throttles CPU between requests can leave the exporters' batch thread
    idle with spans in memory.

    The SDK's `flush()` blocks its caller and ignores any timeout, so it runs on a daemon thread.
    One flush runs at a time, so a backend that hangs cannot pile up threads, and a call that finds
    one running has it flush again. Never raises, except a cancelled caller's `CancelledError`.
    """
    if _backend is None:
        return
    loop = asyncio.get_running_loop()
    finished = asyncio.Event()

    def wake() -> None:
        with suppress(RuntimeError):  # the loop closed while the flush ran
            loop.call_soon_threadsafe(finished.set)

    if not _start_flush(wake):
        return
    try:
        await asyncio.wait_for(finished.wait(), timeout=timeout_seconds)
    except TimeoutError:
        logger.warning(
            "telemetry flush still running after %.1fs; the response proceeds and the "
            "export finishes in the background",
            timeout_seconds,
        )
    finally:
        with _flush_lock, suppress(ValueError):  # a pass already took it
            _flush_waiters.remove(wake)


def start_telemetry_flush() -> None:
    """Start the export without waiting for it, for a caller that must not await, such as a
    cancelled task's unwind. Never raises.
    """
    if _backend is not None:
        _start_flush(None)


def _start_flush(on_done: Callable[[], None] | None) -> bool:
    """Start the flush thread, or ask the running one for another pass. `on_done` is called after
    the first full pass that starts after this call. `False` only when no thread could be
    started.
    """
    global _flush_running, _flush_pending  # noqa: PLW0603 -- single-flight state
    with _flush_lock:
        if on_done is not None:
            _flush_waiters.append(on_done)
        if _flush_running:
            _flush_pending = True
            logger.debug("telemetry flush deferred to the one already running")
            return True
        _flush_running = True

    def flush_off_the_loop() -> None:
        global _flush_running, _flush_pending  # noqa: PLW0603 -- single-flight state
        while True:
            with _flush_lock:
                waiters = _flush_waiters[:]
                _flush_waiters.clear()
                _flush_pending = False
            try:
                _flush_backend()
            except Exception:
                logger.warning("telemetry flush failed", exc_info=True)
            # Settle the state before waking anyone, so a woken caller finds this thread finished
            # unless another pass was asked for.
            with _flush_lock:
                done = not _flush_pending
                if done:
                    _flush_running = False
            for waiter in waiters:
                waiter()
            if done:
                return

    try:
        threading.Thread(target=flush_off_the_loop, name=_FLUSH_THREAD_NAME, daemon=True).start()
    except Exception:
        with _flush_lock:
            _flush_running = False
            _flush_pending = False
            _flush_waiters.clear()
        logger.warning("telemetry flush thread could not be started", exc_info=True)
        return False
    return True


def _flush_backend() -> None:
    if _backend == "langfuse":
        from langfuse import get_client

        get_client().flush()
        return

    from opentelemetry import trace

    force_flush = getattr(trace.get_tracer_provider(), "force_flush", None)
    if force_flush is not None:
        force_flush()


def record_event(
    name: str,
    *,
    level: EventLevel = "WARNING",
    metadata: Mapping[str, str | int | float | bool] | None = None,
) -> None:
    """Attach a named event to the current trace. Never raises.

    Without a live current span it does nothing: Langfuse would turn an event made outside any span
    into a one-event trace. Only scalar metadata values are kept, and long strings and entry lists
    are cut.
    """
    global _event_failure_warned  # noqa: PLW0603 -- one process-wide first-failure latch
    if _backend is None:
        return
    try:
        from opentelemetry import trace

        current = trace.get_current_span()
        if not current.get_span_context().is_valid:
            return
        attributes = _clean_event_metadata(metadata or {})
        name = name[:_MAX_EVENT_STR_CHARS]
        if _backend == "langfuse":
            from langfuse import get_client

            get_client().create_event(name=name, level=level, metadata=attributes)
            return

        if not current.is_recording():
            from opentelemetry import context as otel_context_api

            segment = otel_context_api.get_value(_turn_span_key())
            if isinstance(segment, trace.Span) and segment.is_recording():
                current = segment
        current.add_event(name, attributes={**attributes, "level": level})
    except Exception:
        if _event_failure_warned:
            logger.debug("failed to record telemetry event %r -- continuing", name, exc_info=True)
        else:
            _event_failure_warned = True
            logger.warning(
                "failed to record telemetry event %r; later failures log at DEBUG",
                name,
                exc_info=True,
            )


def _clean_event_metadata(metadata: Mapping[str, Any]) -> dict[str, str | int | float | bool]:
    cleaned: dict[str, str | int | float | bool] = {}
    for key, value in metadata.items():
        if len(cleaned) == _MAX_EVENT_METADATA_ITEMS:
            break
        if not isinstance(key, str) or not isinstance(value, str | int | float | bool):
            continue
        cleaned[key[:_MAX_EVENT_STR_CHARS]] = (
            value[:_MAX_EVENT_STR_CHARS] if isinstance(value, str) else value
        )
    return cleaned
