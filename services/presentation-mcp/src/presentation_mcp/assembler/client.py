"""Async HTTP `Assembler` implementation over apis' presentation surface.

Copies `data_mcp.upstream.client.UpstreamClient`'s shape: one `httpx2.AsyncClient`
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
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, Self

import httpx2
from common.apis.auth import TOKEN_HEADER, ApisAuthError, AuthProvider, service_token_headers
from common.apis.client import LiveApisClient
from common.apis.components import (
    COMPONENT_ID,
    COMPONENT_PATH,
    DATASET_ID,
    STRONG_ETAG,
    VERSION_DRAWING,
    VERSION_ID,
    drawing_redirect,
)
from common.apis.derived_replay import (
    ReplayBusy,
    ReplayFailed,
    ReplayPending,
    replay_derived,
    retry_after_s,
)
from common.apis.errors import LiveApisError, LiveApisNotConfigured
from common.apis.models import Current, Moved, Pending
from common.apis.parsers import dataset_ref_id, transient_status
from common.apis.v2_problem import read_v2_problem
from common.http import default_sleep, parse_problem_json, retry_pause_s, stated_wait_s
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.record_verdict import frame_verdict
from common.materialisation.rendering import record_bare_read
from common.mcp.refusal import RETRY_MODE_BY_ACTION, RetryMode, relayed_problem
from common.service.call_limit import WRITE_RESERVE_S, current_call_deadline
from common.service.caller import (
    WEBSITE_CALLER,
    current_caller,
    current_turn,
    current_visitor_token,
    vouched_caller_headers,
)
from opentelemetry import trace
from pydantic import ValidationError

from presentation_mcp.assembler.content_key import chart_key, content_keyed_token
from presentation_mcp.assembler.contract import (
    FRAME_NOTE_KEY,
    Caller,
    Ceiling,
    Refusal,
    WriteReply,
    period_members,
)
from presentation_mcp.assembler.errors import PlatformError, PlatformTransportError
from presentation_mcp.assembler.holder import admitted_release, held_release
from presentation_mcp.assembler.native import (
    carried_layout,
    changes_intent,
    chart_create,
    component_patch,
    invalid_response,
    native_create,
    page_unread,
    presentation_body,
    response_object,
)
from presentation_mcp.assembler.refusals import (
    AUTHENTICATION_REQUIRED,
    COMPUTED_AGAIN,
    DEFAULT_ACCEPT_HEADER,
    FETCH_AGAIN_FIX,
    FETCHED_AGAIN,
    PRINCIPAL_HEADER,
    REBUILT_AGAIN,
    RENDERED_AGAIN,
    VERSION_REFETCHED,
    WRITE_REFUSED,
    WRITE_REFUSED_DETAIL,
    WRITE_REFUSED_FIX,
    WRITE_TOKEN_HEADER,
    Rebuild,
    Refreshed,
    Sent,
    SleepFn,
    component_id_refusal,
    frame_lost,
    frame_pair_required,
    frame_ref_incomplete,
    frame_ref_or_refusal,
    input_version,
    named_frame,
    new_write_token,
    rebuilt_note,
    record_drawn_pair,
    rendering_not_recorded,
    replay_waits,
    resolves_alone,
    retry_shortly,
    sign_in_unusable,
    stored_unfixed,
    stored_unread,
    verdict_refusal,
    version_expired,
    write_token_refusal,
)
from presentation_mcp.settings import Settings

logger = logging.getLogger(__name__)
# A fixed scope name, independent of this module's path, so spans keep one
# instrumentation scope.
tracer = trace.get_tracer("presentation_mcp.client")

_COMPONENTS_ROUTE = "/api/presentation/components"
_COMPONENT_ROUTE = "/api/presentation/components/{component_id}"
_FRAME_ROUTE = "/api/presentation/frames/{spec_id}/{content_version}"
# The newest version of a `spec_` frame, with its `spec_id` and
# `content_version` beside the pair route's body.
_SPEC_FRAME_ROUTE = "/api/presentation/frames/{spec_id}"
_RELEASE_ROUTE = "/api/presentation/release"
_NATIVE_COMPONENT_ROUTE = COMPONENT_PATH + "/{component_id}"
# The route and media type of each write an owner makes to a stored component, by its
# method: the PATCH that changes it and the POST that fixes it.
_OWNER_WRITES = {
    "PATCH": (_NATIVE_COMPONENT_ROUTE, "application/merge-patch+json"),
    "POST": (_NATIVE_COMPONENT_ROUTE + "/fix", "application/json"),
}
_DATASET_ROUTE = "/v2/datasets/{dataset_id}"
_VERSIONS_ROUTE = _DATASET_ROUTE + "/versions"
_VERSION_ROUTE = _VERSIONS_ROUTE + "/{version_id}"
# The first-party presentation reads, which take the live-refresh principal (`request`).
_INTERNAL_PREFIX = "/internal/"
_CATALOGUE_ROUTE = "/internal/presentation/catalogue"
_COMPONENT_DRAWING_ROUTE = "/internal/presentation/components/{component_id}/drawing"
_VERSION_DRAWING_ROUTE = (
    "/internal/presentation/datasets/{dataset_id}/versions/{version_id}/drawing"
)
# The header dfo-apis keys a component create on, for the caller that sends it: the same key
# and body answer the component the first create stored, for 24 hours.
_IDEMPOTENCY_HEADER = "Idempotency-Key"
# The longest `Prefer: wait` the contract takes, in seconds.
_MAX_WAIT_S = 60.0
# What a rebuild's `Prefer: wait` keeps back of the time it has, so an answer dfo-apis
# holds to the end of the wait still reaches the caller inside it.
_WAIT_MARGIN_S = 5.0


def _changed_intent(before: Mapping[str, Any], after: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [
        {"field": key, "prior": before.get(key), "new": after.get(key), "disclosed": True}
        for key in sorted(before.keys() | after.keys())
        if before.get(key) != after.get(key)
    ]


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


def _redirect_refused(detail: str) -> PlatformError:
    """The refusal of a version drawing's 308 this client does not follow (`_version_drawing`)."""
    return PlatformError(status=308, code="response_invalid", retryable=False, detail=detail)


def _draws_chart(component: Mapping[str, Any]) -> bool:
    """Whether the component body `component` draws a catalogue chart: its `select` holds an
    `intent`, the one selection whose drawing serves `payload.chart`."""
    select = component.get("select")
    return isinstance(select, Mapping) and "intent" in select


def _authored(component: Mapping[str, Any]) -> dict[str, Any]:
    """What an author set on the public component body `component` that draws a chart: its
    title and its chart's own fields, as its `select.intent` states them."""
    select = component.get("select")
    intent = select.get("intent") if isinstance(select, Mapping) else None
    title = component.get("title")
    return {
        **({} if title is None else {"title": title}),
        **(intent if isinstance(intent, Mapping) else {}),
    }


def _validator(response: httpx2.Response, document: Mapping[str, Any]) -> str | None:
    """The strong entity tag the `/v2` problem `document` that `response` carries states for
    a stored component, in its one `ETag` or its `current` member, `None` when it states
    none."""
    tags = response.headers.get_list("etag")
    for tag in (*(tags if len(tags) == 1 else ()), document.get("current")):
        if isinstance(tag, str) and STRONG_ETAG.fullmatch(tag):
            return tag
    return None


def _strong_tag(response: httpx2.Response) -> str:
    """The one strong entity tag `response` states for its unencoded body, which the next
    write of the component sends as `If-Match`.

    Raises:
        PlatformError: `response` states none, several or a weak one, or is encoded.
    """
    tags = response.headers.get_list("etag")
    encoding = response.headers.get("content-encoding", "identity").lower()
    if len(tags) != 1 or not STRONG_ETAG.fullmatch(tags[0]) or encoding != "identity":
        raise invalid_response()
    return tags[0]


def _rebuild_wait_s(read_timeout_s: float, *, reserve_s: float) -> int:
    """The whole seconds a rebuild asks dfo-apis to hold its answer: the smallest of
    `_MAX_WAIT_S`, the read timeout and what the call's deadline leaves once `reserve_s` is
    kept for the work after the rebuild, less `_WAIT_MARGIN_S`."""
    deadline = current_call_deadline()
    left_s = math.inf if deadline is None else deadline.reserving(reserve_s).remaining()
    return max(0, math.floor(min(_MAX_WAIT_S, read_timeout_s, left_s) - _WAIT_MARGIN_S))


def _render_alternatives(alternatives: Sequence[Mapping[str, Any]]) -> str:
    """Each legal value as `label (ref)`, or its ref alone where the two match.

    A retry's select names values by ref (`country/USA`), so the ref rides
    beside the label the model reads. A `/v2` problem's alternative has a label and no ref,
    and its label arrives fenced (`PlatformAssembler._to_platform_error`).
    """
    rendered = []
    for alt in alternatives:
        label, ref = alt.get("label"), alt.get("ref")
        if label is None or ref is None or label == ref:
            rendered.append(str(label if ref is None else ref))
        else:
            rendered.append(f"{label} ({ref})")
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


def _create_frame_ref_refusal(frame_ref: object, *, content_keyed: bool) -> Refusal | None:
    """The refusal of a create's `frame_ref` that names no frame it can send, else `None`.

    A create's intent is complete. The platform resolves a `spec_` id with no
    content_version to its newest version and stores that pair, so only another id
    alone is refused. A content-keyed create needs the whole pair, since a `spec_` id
    alone names a version that changes. `frame_ref` is create-only, so a revise's patch
    naming one goes to the platform, which refuses it.
    """
    spec_id = frame_ref.get("spec_id") if isinstance(frame_ref, Mapping) else None
    content_version = frame_ref.get("content_version") if isinstance(frame_ref, Mapping) else None
    if content_keyed and not (isinstance(spec_id, str) and isinstance(content_version, str)):
        return frame_pair_required(spec_id if isinstance(spec_id, str) else None)
    if isinstance(spec_id, str) and content_version is None and not resolves_alone(spec_id):
        return frame_ref_incomplete(spec_id)
    return None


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
        sleep: SleepFn = default_sleep,
        transport: httpx2.AsyncBaseTransport | None = None,
    ) -> None:
        """Build a client from `settings`.

        Args:
            settings: The service's `Settings`, supplying the base URL and
                the `upstream_*` timeout/retry knobs.
            auth: Async credential provider, called once per call rather than
                per attempt. The deployed assembler gets
                `common.apis.auth.apis_auth_provider`'s Cloud Run ID token.
                Injects nothing by default. The refresh client sends the same one.
            sleep: Backoff sleep, which tests replace to avoid waiting.
            transport: `httpx2` transport override, `httpx2.MockTransport` in
                tests.
        """
        self._v2_presentation_enabled = settings.v2_presentation_enabled
        self._v2_components_enabled = settings.v2_components_enabled
        self._retry_budget_s = settings.upstream_retry_budget_s
        self._max_attempts = settings.upstream_max_attempts
        self._backoff_base_s = settings.upstream_backoff_base_s
        self._read_timeout_s = settings.upstream_read_timeout_s
        self._connect_timeout_s = settings.upstream_connect_timeout_s
        self._publish_principal = settings.datasets_first_party_principal
        self._live_refresh_principal = (
            None
            if settings.live_refresh_principal is None
            else settings.live_refresh_principal.get_secret_value()
        )
        self._caller_principal = (
            None
            if settings.dfo_caller_principal is None
            else settings.dfo_caller_principal.get_secret_value()
        )
        # The key a content-keyed create derives its write token under
        # (`content_key`), `None` without `DFO_CALLER_PRINCIPAL`.
        self._chart_key = (
            None if self._caller_principal is None else chart_key(self._caller_principal)
        )
        self._auth = auth
        self._sleep = sleep
        self._site_origin = settings.dfo_site_origin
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
            live_refresh_principal=self._live_refresh_principal,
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
        content_keyed: bool = False,
    ) -> WriteReply | Refusal:
        """Create a component, retrying transport failures and retryable 5xx replies.

        The write token is minted here, once per call, and sent in the body of
        every attempt. apis treats it as the create's idempotency key: a
        repeat carrying the same token and intent returns the draft the first
        attempt stored, so a create is retried like any other call. When every
        attempt fails, the model may call `write_component` again, which mints a
        fresh token and can store a second draft.

        With `content_keyed`, the token is derived from the create it is sent
        with (`_write_token`) instead of drawn at random, so an identical create
        returns the component the first one stored, at revision 1. Its
        `frame_ref` must be a whole `{spec_id, content_version}` pair, since a
        `spec_` id alone names a version that changes; anything else refuses
        `frame_ref_incomplete` before any call.

        With `v2_components_enabled`, a create `native.chart_create` can translate
        goes to `/v2/components`, which takes no write token and keys the create on its
        `Idempotency-Key` (`_idempotency_key`). The same call made again answers the
        component the first one stored, for a Studio create within one turn.

        `caller` picks the headers that name who the card counts against
        (`_card_write_headers`).

        With `rebuild_lost_frames`, a frame_ref the platform no longer holds
        is built again (`_rebuilt_intent`), and the reply's `frame_note` names
        both versions. Without it, the platform's `frame_unavailable` is the
        reply. A content-keyed rebuild names the replacement by its whole pair,
        so its token is derived from the version it draws.
        """
        if self._v2_components_enabled and "kind" in intent and not content_keyed:
            return await self._native_write(native_create(intent), caller=caller)
        return await self._create_catalogue(
            intent, caller=caller, rebuild=rebuild_lost_frames, content_keyed=content_keyed
        )

    async def _create_catalogue(
        self, intent: Mapping[str, Any], *, caller: Caller, rebuild: bool, content_keyed: bool
    ) -> WriteReply | Refusal:
        frame_ref = intent.get("frame_ref")
        if (
            refusal := _create_frame_ref_refusal(frame_ref, content_keyed=content_keyed)
        ) is not None:
            return refusal
        presentable = await self._presentable(intent)
        if isinstance(presentable, Refusal):
            return presentable
        body, sent = presentable
        native = chart_create(body) if self._v2_components_enabled else None
        if native is None:
            return await self._create_legacy(
                body,
                intent=intent,
                sent=sent,
                caller=caller,
                rebuild=rebuild,
                content_keyed=content_keyed,
            )
        return await self._create_chart(native, caller=caller, rebuild=rebuild)

    async def _create_chart(
        self, native: dict[str, Any], *, caller: Caller, rebuild: bool
    ) -> WriteReply | Refusal:
        """Create the component `native` states (`chart_create`), its source fixed at the
        dataset's latest version when it names none. With `rebuild`, a version whose files
        aged out is built again (`_rebuilt_version`) and drawn, the reply's `frame_note`
        naming both versions when they differ."""
        source = native.get("source")
        try:
            if source is not None and "version" not in source:
                source["version"] = await self._latest_version(source["dataset"])
            return await self._create_native(native, caller=caller)
        except PlatformError as exc:
            if not (rebuild and source is not None and version_expired(exc)):
                return self._refusal(exc)
            lost = exc
        rebuilt = await self._rebuilt_version(source["dataset"], source["version"], lost)
        if isinstance(rebuilt, Refusal):
            return rebuilt
        dataset, version = rebuilt
        # The rebuilt body names the version it draws, so it is keyed on its own: a rebuild
        # that gives the same version repeats the first create under the first create's key.
        drawn = await self._native_write(
            {**native, "source": {"dataset": dataset, "version": version}}, caller=caller
        )
        if isinstance(drawn, Refusal) or version == source["version"]:
            return drawn
        note = rebuilt_note(
            source["dataset"], source["version"], how=REBUILT_AGAIN, read=(dataset, version)
        )
        return replace(drawn, frame_note=note)

    async def _create_legacy(
        self,
        body: Mapping[str, Any],
        *,
        intent: Mapping[str, Any],
        sent: Sent | None,
        caller: Caller,
        rebuild: bool,
        content_keyed: bool,
    ) -> WriteReply | Refusal:
        write_token = self._write_token(body, content_keyed=content_keyed)
        try:
            response = await self._post_create(body, write_token=write_token, caller=caller)
        except PlatformError as exc:
            replacement = (
                await self._rebuilt_intent(intent, sent, exc, whole_pair=content_keyed)
                if rebuild and sent is not None
                else None
            )
            if replacement is None:
                return self._refusal(exc)
            if isinstance(replacement, Refusal):
                return replacement
            # The refused create stored nothing, so the same random write token keys
            # this one. A content-keyed one is derived from the rebuilt body, which
            # names the replacement's whole pair: identical rebuilds that draw the
            # same version send one token, and a newer version another.
            if content_keyed:
                write_token = self._write_token(replacement.intent, content_keyed=True)
            return await self._create_rebuilt(replacement, write_token=write_token, caller=caller)
        reply = self._write_reply(response.json())
        frame_ref = intent.get("frame_ref")
        if (
            isinstance(frame_ref, Mapping)
            and isinstance(bare_id := frame_ref.get("spec_id"), str)
            and frame_ref.get("content_version") is None
        ):
            await record_drawn_pair(bare_id, reply)
        return reply

    def _write_token(self, intent: Mapping[str, Any], *, content_keyed: bool) -> str:
        """The write token a create of `intent` sends: random, or with `content_keyed`
        derived from `intent` and the admitted release (`content_key`).

        Raises:
            RuntimeError: A content-keyed create with no `DFO_CALLER_PRINCIPAL`
                to key it, or with no admitted release. Settings refuse a
                deployment without the principal (`Settings`), and no tool is
                mounted before a release is admitted.
        """
        if not content_keyed:
            return new_write_token()
        if self._chart_key is None:
            msg = (
                "a content-keyed create needs DFO_CALLER_PRINCIPAL to key its write token, "
                "and it is not set"
            )
            raise RuntimeError(msg)
        return content_keyed_token(
            self._chart_key,
            release=admitted_release().catalog_version,
            # `_post_create` sends no composition_id.
            composition_id=None,
            intent=intent,
        )

    def _idempotency_key(self, posted: Mapping[str, Any], *, caller: Caller) -> str:
        """The `Idempotency-Key` of a `/v2` create of `posted`, derived as a content-keyed
        create's write token is (`content_key`), so it differs whenever the body or the
        admitted release does. A Studio create's differs by conversation and turn too: a
        chart asked for again in a later turn is a component of its own, and a repeat
        inside one turn answers the component the first stored. A process that holds no `DFO_CALLER_PRINCIPAL` or has
        admitted no release derives it over an empty one."""
        held = held_release()
        return content_keyed_token(
            self._chart_key or b"",
            release="" if held is None else held.catalog_version,
            composition_id=None,
            intent=posted,
            studio_turn=(
                (current_caller(), current_turn()) if caller is Caller.FIRST_PARTY else None
            ),
        )

    async def _create_rebuilt(
        self, rebuild: Rebuild, *, write_token: str, caller: Caller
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
            await record_drawn_pair(rebuild.spec_id, reply)
        read = rebuild.read or (
            rebuild.spec_id,
            input_version(reply.resolved_payload, rebuild.spec_id),
        )
        note = rebuilt_note(rebuild.spec_id, rebuild.asked, how=rebuild.how, read=read)
        return replace(reply, frame_note=note)

    async def _rebuilt_intent(
        self, intent: Mapping[str, Any], sent: Sent, lost: PlatformError, *, whole_pair: bool
    ) -> Rebuild | Refusal | None:
        """`intent`, its frame_ref sent as `sent`, with the frame_ref the platform refused as
        `lost` built again, the refusal of a rebuild that could not, or `None` when the
        refusal is no lost frame. A `spec_` frame_ref names the pair the refresh route answered, or
        loses its content_version, which the platform reads as the Spec's newest
        version, when that read holds its rows (`_lost_spec_frame`). With `whole_pair`
        it names that newest version's pair instead, read first (`_newest_rebuild`). An
        `ops_` frame_ref names the pair its replay computed."""
        frame_ref = intent.get("frame_ref")
        if not (
            isinstance(frame_ref, Mapping)
            and isinstance(spec_id := frame_ref.get("spec_id"), str)
            and isinstance(asked := frame_ref.get("content_version"), str)
            and frame_lost(lost, spec_id)
        ):
            return None
        if resolves_alone(spec_id):
            stand_in = await self._lost_spec_frame(spec_id, asked, lost, sent=sent)
            if isinstance(stand_in, Refusal):
                return stand_in
            if stand_in is None:
                return await self._newest_rebuild(intent, spec_id, asked, whole_pair=whole_pair)
            return Rebuild(
                intent={**intent, "frame_ref": {**frame_ref, **stand_in.frame.as_json()}},
                spec_id=spec_id,
                asked=asked,
                how=RENDERED_AGAIN,
                read=stand_in.named,
                same_frame=stand_in.named is None,
            )
        replayed = await self._replayed(spec_id, asked, lost)
        if isinstance(replayed, Refusal):
            return replayed
        return Rebuild(
            intent={**intent, "frame_ref": {**frame_ref, **replayed.model_dump()}},
            spec_id=spec_id,
            asked=asked,
            how=COMPUTED_AGAIN,
            read=(replayed.spec_id, replayed.content_version),
        )

    async def _newest_rebuild(
        self, intent: Mapping[str, Any], spec_id: str, asked: str, *, whole_pair: bool
    ) -> Rebuild | Refusal:
        """`intent` with its lost `spec_` frame_ref read at the Spec's newest version: by
        `spec_id` alone, which the platform resolves, or with `whole_pair` by the pair apis
        names in the newest version's view (`_newest_frame_view`), read first. A view that
        names no pair refuses retryably."""
        frame_ref = intent["frame_ref"]
        if not whole_pair:
            bare = {key: value for key, value in frame_ref.items() if key != "content_version"}
            return Rebuild(
                intent={**intent, "frame_ref": bare},
                spec_id=spec_id,
                asked=asked,
                how=FETCHED_AGAIN,
                read=None,
            )
        view = await self._newest_frame_view(spec_id, params=None)
        match view:
            case Refusal():
                return view
            case {"spec_id": str(read_id), "content_version": str(version)}:
                return Rebuild(
                    intent={
                        **intent,
                        "frame_ref": {**frame_ref, "spec_id": read_id, "content_version": version},
                    },
                    spec_id=spec_id,
                    asked=asked,
                    how=FETCHED_AGAIN,
                    read=(read_id, version),
                )
        return retry_shortly(f"The frame {spec_id}, {asked} could not be rebuilt just now.")

    async def _lost_spec_frame(
        self, spec_id: str, asked: str, lost: PlatformError, *, sent: Sent
    ) -> Refreshed | Refusal | None:
        """What stands for the lost `spec_` frame `spec_id`, `asked`: `None` when a read of
        `spec_id` alone does, the refresh route's answer (`_refreshed`) when its rendering
        is another or no record states it, or the refusal of a frame neither can build. A
        bare read holds the frame's rows only when its mint record states the default rows.
        A pair that is no frame's refuses as `lost`, and any other verdict as
        `refusals.verdict_refusal` says.

        The verdict is the one read when the pair was sent (`sent.read`), so a call reads
        the store for it once. The route does not check revocation, so it reads only
        `sent.pair`, the pair the platform refused as `lost`."""
        try:
            ref = FrameRef(spec_id=spec_id, content_version=asked)
        except ValidationError:
            return self._refusal(lost)
        read = sent.read
        if (refusal := verdict_refusal(spec_id, asked, read)) is not None:
            return refusal
        if (known := read.stated) is not None and known.default_rows:
            return None
        record = read.record
        held = record.dataset if record else ref
        answer = await self._refreshed(held, spec_id, asked)
        return answer if isinstance(answer, Refusal) else await named_frame(answer, record)

    async def _refreshed(
        self, held: FrameRef, spec_id: str, asked: str
    ) -> Current | Moved | Refusal:
        """The refresh route's answer for the lost `spec_` frame `spec_id`, `asked`, or the
        refusal of a route that names no frame to read.

        The route works out the rendering from dfo-apis' own records and renders an expired
        file again, so it takes `held`, the pair dfo-apis holds. It does not
        check revocation, so only a frame `refusals.frame_lost` passed may reach it. A queued
        rebuild and a retryable failure refuse retryably. Any other failure, an unknown
        version, a rendering its records cannot say or a deployment with no
        `live_refresh_principal`, refuses `rendering_not_recorded`.
        """
        unanswered = retry_shortly(f"The frame {spec_id}, {asked} could not be rebuilt just now.")
        try:
            async with asyncio.timeout(max(self._retry_budget_s, self._read_timeout_s)):
                answer = await self._live_apis.refresh_frame(
                    spec_id=held.spec_id, content_version=held.content_version
                )
        except TimeoutError:
            return unanswered
        except LiveApisNotConfigured:
            logger.warning("no live_refresh_principal to rebuild %s/%s", spec_id, asked)
            return rendering_not_recorded(spec_id, asked)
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
            return rendering_not_recorded(spec_id, asked)
        if isinstance(answer, Pending):
            waiting = ReplayPending(
                retry_after_s=answer.retry_after_s, operations=(answer.operation_id,)
            )
            return replay_waits(spec_id, asked, waiting)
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
                return replay_waits(spec_id, asked, replayed)
            case ReplayFailed():
                return self._refusal(lost)
        return replayed

    async def _post_analysis(self, path: str, body: Mapping[str, Any]) -> httpx2.Response | Refusal:
        """POST `body` to apis' analysis `path` once, for `common.apis.derived_replay`.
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
        headers.update(vouched_caller_headers(self._caller_principal, path=path))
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

    def _native_headers(self, path: str, *, component_create: bool = False) -> dict[str, str]:
        return vouched_caller_headers(
            self._caller_principal,
            path=path,
            caller_required=True,
            component_create=component_create,
        )

    async def _native_write(
        self, body: Mapping[str, Any], *, caller: Caller
    ) -> WriteReply | Refusal:
        """`_create_native`, with a create the platform refused as its refusal."""
        try:
            return await self._create_native(body, caller=caller)
        except PlatformError as exc:
            return self._refusal(exc)

    async def _create_native(
        self, body: Mapping[str, Any], *, caller: Caller
    ) -> WriteReply | Refusal:
        """Create the component `body` states through `POST /v2/components`.

        The create carries an `Idempotency-Key` derived from `body` as it is posted, its
        source version included, the admitted release and, for Studio, the conversation and
        turn (`_idempotency_key`). An attempt whose reply was lost, and the same call made
        again under the same key, answer the component the first
        stored, in its current state; two bodies that differ never share a key. The body is
        posted in the key order the key is derived over, so one key always goes with the
        same bytes.

        A create whose visitor carries a sign-in that cannot be sent, one run out, out of
        form or of a tier Studio does not take, refuses before any call
        (`refusals.sign_in_unusable`), as a revise does, since sent without it the component
        would have no owner. A visitor who carried no sign-in creates one with no owner.

        Raises:
            PlatformError: The platform refused the create or answered outside the contract.
        """
        headers = self._native_headers(COMPONENT_PATH, component_create=True)
        if "Authorization" not in headers and current_visitor_token.get() is not None:
            return sign_in_unusable()
        posted: dict[str, Any] = json.loads(json.dumps(dict(body), sort_keys=True))
        answer = await self.request(
            "POST",
            COMPONENT_PATH,
            route=COMPONENT_PATH,
            json=posted,
            headers={**headers, _IDEMPOTENCY_HEADER: self._idempotency_key(posted, caller=caller)},
        )
        created = await self._read_back(answer)
        if isinstance(created, Refusal):
            return created
        return self._write_reply({**created, "tokenless": "Authorization" not in headers})

    async def _read_back(
        self, answer: httpx2.Response, *, revised: str | None = None
    ) -> dict[str, Any] | Refusal:
        """The component a write left, from the write's `answer`: the one read after a write.

        A write answers the component as stored, without its chart, rows or warnings. They
        are read once, at the revision the write stored (`_drawn_component`). A note has
        none of them, so its stored state is returned and nothing is read.

        The write stands whatever the read meets, so a failed read answers `stored_unread`,
        which names the component and asks for no second write. `revised` is the id of the
        component a revise changed, and `None` for a create, whose answer gives the id.

        Raises:
            PlatformError: A create's answer names no component.
        """
        component_id = revised
        try:
            stored = response_object(answer)
            written = presentation_body(stored, requested_id=revised)
            component_id = written["component_id"]
            if stored.get("kind") == "note":
                return written
            return await self._drawn_component(
                component_id, revision=written["revision"], required=_draws_chart(stored)
            )
        except PlatformError as exc:
            if component_id is None:
                raise
            logger.warning(
                "%s is stored and could not be read back: status=%s code=%s",
                component_id,
                exc.status,
                exc.code,
            )
            return stored_unread(
                component_id, self._component_url(component_id), created=revised is None
            )

    async def _rebuilt_version(
        self, dataset: str, version: str, lost: PlatformError, *, reserve_s: float = 0.0
    ) -> tuple[str, str] | Refusal:
        """The dataset and version dfo-apis built again for `version`, whose files aged out
        (`lost`), or the refusal of a rebuild that gave none. Unchanged source data gives
        the same version.

        The rebuild is the request a `version_expired` problem offers in `next`
        (`POST /v2/datasets/{id}/versions` with body `{"rebuild": cv}`), held for
        `_rebuild_wait_s`, which keeps
        `reserve_s` of the call for the work after it.
        A build still running and a retryable failure refuse retryably, and the same call
        joins that build. A version taken down meanwhile and a spent limit refuse as
        themselves, and any other failure as `lost`, whose way on is another fetch.
        """
        path = _VERSIONS_ROUTE.format(dataset_id=dataset)
        wait_s = _rebuild_wait_s(self._read_timeout_s, reserve_s=reserve_s)
        try:
            response = await self.request(
                "POST",
                path,
                route=_VERSIONS_ROUTE,
                json={"rebuild": version},
                headers={
                    **vouched_caller_headers(self._caller_principal, path=path),
                    "Prefer": f"wait={wait_s}",
                },
            )
            if response.status_code == httpx2.codes.ACCEPTED:
                waiting = ReplayPending(retry_after_s=retry_after_s(response), operations=())
                return replay_waits(dataset, version, waiting)
            facts = response_object(response)
            built = dataset_ref_id(facts.get("dataset")), facts.get("id")
            match built:
                case (str(built_dataset), str(built_version)) if DATASET_ID.fullmatch(
                    built_dataset
                ) and VERSION_ID.fullmatch(built_version):
                    return built_dataset, built_version
            raise invalid_response()
        except PlatformError as exc:
            # A version taken down, and a limit of the caller's with its own wait.
            if exc.status in (httpx2.codes.GONE, httpx2.codes.TOO_MANY_REQUESTS):
                return self._refusal(exc)
            if exc.retryable:
                return retry_shortly(
                    f"The frame {dataset}, {version} could not be rebuilt just now."
                )
            logger.warning(
                "rebuild of %s/%s refused: status=%s code=%s",
                dataset,
                version,
                exc.status,
                exc.code,
            )
            return self._refusal(lost)

    async def _revise_native(
        self, component_id: str, patch: Mapping[str, Any]
    ) -> WriteReply | Refusal:
        """Change the component `component_id` by `patch`, and fix it on the version it
        draws where `patch` sets `fix` (`_change_and_fix`).

        The write goes under the validator of a read made first. The drawing is read before
        it only for a patch that changes an intent field (`changes_intent`), which merges
        into the stored intent the drawing alone serves. An owner's read that fails with a
        validator still lets any other patch go under it, so an owner can take down or
        retitle a component whose data can no longer be read. A patch that changes a page's
        items and states no layout refuses on a failed read, since the platform would
        remove the stored layout.
        """
        patch = dict(patch)
        fix = bool(patch.pop("fix", None))
        merges = changes_intent(patch)
        component: dict[str, Any] | None = None
        stored: Mapping[str, Any] | None = None
        try:
            try:
                component, tag = await self._owned_component(component_id)
            except PlatformError as exc:
                # A page's stored layout goes with a patch that changes its items, so the
                # patch waits for the read.
                needs_layout = patch.get("items") is not None and "layout" not in patch
                if needs_layout and exc.retryable:
                    raise page_unread(exc) from exc
                if exc.validator is None or merges or needs_layout:
                    raise
                logger.warning(
                    "revising %s, which cannot be read: status=%s code=%s",
                    component_id,
                    exc.status,
                    exc.code,
                )
                tag = exc.validator
            if component is not None and merges and _draws_chart(component):
                drawn = await self._drawn_component(
                    component_id, revision=component["revision"], required=True
                )
                stored = drawn.get("stored_intent")
            body = component_patch(
                patch, kind=None if component is None else component.get("kind"), stored=stored
            )
            if component is not None and "items" in body and "layout" not in body:
                layout = carried_layout(component, body["items"])
                if layout is not None:
                    body["layout"] = layout
            answer = await self._change_and_fix(component_id, body, tag=tag, fix=fix)
        except PlatformError as exc:
            return self._refusal(exc)
        if isinstance(answer, Refusal):
            return answer
        revised = await self._read_back(answer, revised=component_id)
        if isinstance(revised, Refusal):
            return revised
        if component is None:
            return self._write_reply(revised)
        after = revised.get("stored_intent")
        if isinstance(after, Mapping) and _draws_chart(component):
            revised["changed"] = (
                _changed_intent(stored, after)
                if stored is not None
                else _changed_intent(_authored(component), _authored({**component, **body}))
            )
        return self._write_reply(revised, stored=component["revision"] == revised["revision"])

    async def _change_and_fix(
        self, component_id: str, body: Mapping[str, Any], *, tag: str, fix: bool
    ) -> httpx2.Response | Refusal:
        """The answer to the last write of `component_id`: the PATCH of `body` under `tag`,
        then, with `fix`, the fix under the validator the PATCH answered. A fix with nothing
        to change is sent alone. A fix that fails after the PATCH leaves the change stored,
        and its refusal says so (`stored_unfixed`).

        Raises:
            PlatformError: The first write failed.
        """
        if fix and not body:
            return await self._owner_write("POST", component_id, {}, tag=tag)
        changed = await self._owner_write("PATCH", component_id, body, tag=tag)
        if not fix:
            return changed
        try:
            return await self._owner_write("POST", component_id, {}, tag=_strong_tag(changed))
        except PlatformError as exc:
            return stored_unfixed(component_id, self._refusal(exc))

    async def _owner_write(
        self, method: str, component_id: str, body: Mapping[str, Any], *, tag: str
    ) -> httpx2.Response:
        """The answer to an owner's write of `component_id` as `tag` states it, sent once: a
        `PATCH` of the component, or the `POST` that fixes it.

        Raises:
            PlatformError: The caller holds no sign-in, or the platform refused the write.
        """
        route, media = _OWNER_WRITES[method]
        path = route.format(component_id=component_id)
        return await self.request(
            method,
            path,
            route=route,
            json=body,
            headers={**self._owner_headers(path), "If-Match": tag, "Content-Type": media},
            retry=False,
        )

    def _owner_headers(self, path: str) -> dict[str, str]:
        """The headers of an owner's call to `path`, whose answer states a validator.

        Raises:
            PlatformError: The caller holds no sign-in.
        """
        headers = self._native_headers(path)
        if "Authorization" not in headers:
            raise PlatformError(
                status=401,
                code=AUTHENTICATION_REQUIRED,
                retryable=False,
                detail="An active owner credential is required to revise this component.",
            )
        return {**headers, "Accept-Encoding": "identity"}

    async def _owned_component(self, component_id: str) -> tuple[dict[str, Any], str]:
        """The public body of `component_id`, read as its owner, and its strong validator.

        Raises:
            PlatformError: The caller holds no sign-in, or the platform refused the read or
                answered outside the contract.
        """
        path = _NATIVE_COMPONENT_ROUTE.format(component_id=component_id)
        response = await self.request(
            "GET", path, route=_NATIVE_COMPONENT_ROUTE, headers=self._owner_headers(path)
        )
        tag = _strong_tag(response)
        component = response_object(response)
        presentation_body(component, requested_id=component_id)
        return component, tag

    def _component_url(self, component_id: str) -> str | None:
        """The public `/v2` URL of native component `component_id`, on the website's origin
        (`DFO_SITE_ORIGIN`), `None` when none is set: the address this client calls is
        internal."""
        if self._site_origin is None:
            return None
        return self._site_origin + _NATIVE_COMPONENT_ROUTE.format(component_id=component_id)

    async def revise_component(
        self,
        *,
        component_id: str,
        patch: Mapping[str, Any],
        write_token: str,
        caller: Caller,
    ) -> WriteReply | Refusal:
        # `caller` picks the headers that name who the card counts against
        # (`_card_write_headers`). A repeated identical patch is the platform's
        # structural no-op, so a revise is safe to retry.
        if self._v2_components_enabled and COMPONENT_ID.fullmatch(component_id):
            return await self._revise_native(component_id, patch)
        refusal = component_id_refusal(component_id) or write_token_refusal(write_token)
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
        if self._v2_components_enabled and "dataset" in frame_ref:
            return await self._native_facts(frame_ref, dimension=dimension, query=query)
        checked = frame_ref_or_refusal(frame_ref)
        if isinstance(checked, Refusal):
            return checked
        spec_id, content_version = checked
        if self._v2_components_enabled and DATASET_ID.fullmatch(spec_id):
            return await self._catalogue_frame_view(
                spec_id,
                content_version,
                dimension=dimension,
                query=query,
                rebuild_lost_frames=rebuild_lost_frames,
            )
        return await self._legacy_frame_view(
            spec_id,
            content_version,
            dimension=dimension,
            query=query,
            rebuild_lost_frames=rebuild_lost_frames,
        )

    async def _legacy_frame_view(
        self,
        spec_id: str,
        content_version: str | None,
        *,
        dimension: str | None,
        query: str | None,
        rebuild_lost_frames: bool,
    ) -> Mapping[str, Any] | Refusal:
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
            if rebuild_lost_frames and frame_lost(exc, spec_id):
                return await self._rebuilt_frame_view(
                    spec_id, content_version, exc, sent=sent, params=params
                )
            return self._refusal(exc)
        return response.json()

    async def _latest_version(self, dataset: str) -> str:
        path = _DATASET_ROUTE.format(dataset_id=dataset)
        definition = response_object(await self.request("GET", path, route=_DATASET_ROUTE))
        latest = definition.get("latest_version")
        version = latest.get("id") if isinstance(latest, dict) else None
        if version is None:
            raise PlatformError(
                status=404,
                code="not_found",
                retryable=False,
                detail="This dataset has no stored version.",
            )
        if not isinstance(version, str) or not VERSION_ID.fullmatch(version):
            raise invalid_response()
        return version

    async def _catalogue_frame_view(
        self,
        dataset: str,
        version: str | None,
        *,
        dimension: str | None,
        query: str | None,
        rebuild_lost_frames: bool,
    ) -> Mapping[str, Any] | Refusal:
        requested_dataset, requested_version = dataset, version
        params: dict[str, str] = {}
        if dimension is not None:
            params["dimension"] = dimension
        if query is not None:
            params["q"] = query
        try:
            if version is None:
                version = await self._latest_version(dataset)
            else:
                source = await self._platform_pair(dataset, version)
                if isinstance(source, Refusal):
                    return source
                dataset, version = source.pair
            if not (DATASET_ID.fullmatch(dataset) and VERSION_ID.fullmatch(version)):
                return await self._legacy_frame_view(
                    requested_dataset,
                    requested_version,
                    dimension=dimension,
                    query=query,
                    rebuild_lost_frames=rebuild_lost_frames,
                )
            presentation = await self._version_view(dataset, version, params=params)
        except PlatformError as exc:
            if rebuild_lost_frames and version is not None and version_expired(exc):
                return await self._rebuilt_version_view(dataset, version, exc, params=params)
            if exc.status == 404 and exc.code in {
                "not_found",
                "dataset_unknown",
                "version_unknown",
            }:
                # An earlier frame may have no `/v2` version, and the earlier route holds
                # its exact rendering. A version dfo-apis withdrew answers 410 and never
                # reaches that route.
                return await self._legacy_frame_view(
                    requested_dataset,
                    requested_version,
                    dimension=dimension,
                    query=query,
                    rebuild_lost_frames=rebuild_lost_frames,
                )
            return self._refusal(exc)
        if requested_version is None:
            await record_bare_read(dataset, version, logger=logger)
        return presentation

    async def _version_view(
        self, dataset: str, version: str, *, params: Mapping[str, str]
    ) -> dict[str, Any]:
        """The frame view of `version`, its version drawing's `presentation`, with
        `params` (`dimension`, `q`) as the drawing takes them."""
        path = _VERSION_DRAWING_ROUTE.format(dataset_id=dataset, version_id=version)
        response, moved = await self._version_drawing(path, params=params or None)
        if moved is not None:
            # An old version's drawing is the kept version's, under its own dataset.
            found = VERSION_DRAWING.fullmatch(moved.url.path)
            if found is None:
                raise invalid_response()
            dataset, version = found["dataset"], found["version"]
        facts = response_object(response)
        if facts.get("id") != version or dataset_ref_id(facts.get("dataset")) != dataset:
            raise invalid_response()
        presentation = facts.get("presentation")
        if not isinstance(presentation, dict):
            raise invalid_response()
        return presentation

    async def _rebuilt_version_view(
        self, dataset: str, version: str, lost: PlatformError, *, params: Mapping[str, str]
    ) -> Mapping[str, Any] | Refusal:
        """The view of `version`, refused as `lost`, at the version built again in its place
        (`_rebuilt_version`), with both named under `FRAME_NOTE_KEY` when they differ. A
        public chart reads a view before its write and waits on it no later than
        `WRITE_RESERVE_S` before its deadline, so the rebuild answers within that."""
        rebuilt = await self._rebuilt_version(dataset, version, lost, reserve_s=WRITE_RESERVE_S)
        if isinstance(rebuilt, Refusal):
            return rebuilt
        try:
            view = await self._version_view(*rebuilt, params=params)
        except PlatformError as exc:
            return self._refusal(exc)
        if rebuilt[1] == version:
            return view
        note = rebuilt_note(dataset, version, how=REBUILT_AGAIN, read=rebuilt)
        return {**view, FRAME_NOTE_KEY: note}

    async def _read_version(self, dataset: str, version: str) -> dict[str, Any]:
        """The facts of `version`, which the answer must name with `dataset`."""
        path = _VERSION_ROUTE.format(dataset_id=dataset, version_id=version)
        facts = response_object(await self.request("GET", path, route=_VERSION_ROUTE))
        if facts.get("id") != version or dataset_ref_id(facts.get("dataset")) != dataset:
            raise invalid_response()
        return facts

    async def _native_facts(
        self, frame_ref: Mapping[str, Any], *, dimension: str | None, query: str | None
    ) -> Mapping[str, Any] | Refusal:
        dataset, version = frame_ref.get("dataset"), frame_ref.get("version")
        if (
            not isinstance(dataset, str)
            or not DATASET_ID.fullmatch(dataset)
            or (
                version is not None
                and not (isinstance(version, str) and VERSION_ID.fullmatch(version))
            )
            or frame_ref.keys() - {"dataset", "version"}
            or dimension is not None
            or query is not None
        ):
            return Refusal(
                error="request_invalid",
                retry=RetryMode.CORRECT_AND_RETRY,
                detail="Pass a dataset and optional version for native frame facts without dimension or query.",
                pointer="/frame_ref",
            )
        try:
            return await self._read_version(dataset, version or await self._latest_version(dataset))
        except PlatformError as exc:
            return self._refusal(exc)

    async def _rebuilt_frame_view(
        self,
        spec_id: str,
        asked: str,
        lost: PlatformError,
        *,
        sent: Sent,
        params: Mapping[str, str] | None,
    ) -> Mapping[str, Any] | Refusal:
        """The view of the frame `spec_id`, `asked`, which the platform refused as
        `lost`, built again, with both pairs under `FRAME_NOTE_KEY` when they differ.
        A `spec_` frame is read at its newest version when that read holds its rows and
        otherwise at the pair the refresh route answered (`_lost_spec_frame`), an `ops_`
        frame at the pair its replay computed."""
        if resolves_alone(spec_id):
            stand_in = await self._lost_spec_frame(spec_id, asked, lost, sent=sent)
            if isinstance(stand_in, Refusal):
                return stand_in
            if stand_in is None:
                view = await self._newest_frame_view(spec_id, params=params)
                if isinstance(view, Refusal):
                    return view
                how = FETCHED_AGAIN
                read = (view.get("spec_id"), view.get("content_version"))
            else:
                path = _FRAME_ROUTE.format(**stand_in.frame.as_json())
                view = await self._frame_view(path, route=_FRAME_ROUTE, params=params)
                if isinstance(view, Refusal) or stand_in.named is None:
                    return view
                how = RENDERED_AGAIN
                read = stand_in.named
        else:
            replayed = await self._replayed(spec_id, asked, lost)
            if isinstance(replayed, Refusal):
                return replayed
            path = _FRAME_ROUTE.format(**replayed.model_dump())
            view = await self._frame_view(path, route=_FRAME_ROUTE, params=params)
            if isinstance(view, Refusal):
                return view
            how = COMPUTED_AGAIN
            read = (replayed.spec_id, replayed.content_version)
        note = rebuilt_note(spec_id, asked, how=how, read=read)
        return {**view, FRAME_NOTE_KEY: note}

    async def _newest_frame_view(
        self, spec_id: str, *, params: Mapping[str, str] | None
    ) -> Mapping[str, Any] | Refusal:
        """The view of `spec_id` at its newest version, which apis resolves and
        names in the body. The pair it names gets a mint record
        (`common.materialisation.rendering.record_bare_read`), so a later call can name it."""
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

    async def _drawn_component(
        self, component_id: str, *, revision: int | None, required: bool = False
    ) -> dict[str, Any]:
        """The native component `component_id` at `revision` (the head when `None`) with its
        chart, read from the component drawing, the one read that serves `payload.chart`.

        The drawing honours the visitor token beside the principal, so an owner reads an
        unpublished component: the call carries the headers a public read of the component
        would (`_native_headers`), and `request` adds the principal. With `required`, a
        component the drawing gives no chart for is an invalid answer.

        Raises:
            PlatformError: The platform refused the read or answered outside the contract.
        """
        path = _COMPONENT_DRAWING_ROUTE.format(component_id=component_id)
        public = _NATIVE_COMPONENT_ROUTE.format(component_id=component_id)
        response = await self.request(
            "GET",
            path,
            route=_COMPONENT_DRAWING_ROUTE,
            params=None if revision is None else {"revision": revision},
            headers=self._native_headers(public),
        )
        drawn = presentation_body(
            response_object(response), requested_id=component_id, required=required
        )
        if revision is not None and drawn["revision"] != revision:
            raise invalid_response()
        return drawn

    async def _version_drawing(
        self, path: str, *, params: Mapping[str, Any] | None
    ) -> tuple[httpx2.Response, httpx2.Response | None]:
        """The version drawing `path`, with the 308 it answered first when it moved.

        A drawing answers 308 for an old version, naming the kept one in `Location`. One 308
        is followed, to the same origin and to a version drawing
        (`common.apis.components.drawing_redirect`), with the principal and its proof
        `request` adds.

        Raises:
            PlatformError: `response_invalid` for a 308 to another origin, to a path that is
                no version drawing, or answered by a second 308; else the read's own refusal.
        """
        route = _VERSION_DRAWING_ROUTE
        first = await self.request("GET", path, route=route, params=params, redirect=True)
        if first.status_code != httpx2.codes.PERMANENT_REDIRECT:
            return first, None
        try:
            target = drawing_redirect(self._client.base_url, first.headers.get("location"))
        except ValueError as exc:
            raise _redirect_refused(str(exc)) from None
        second = await self.request("GET", target, route=route, redirect=True)
        if second.status_code == httpx2.codes.PERMANENT_REDIRECT:
            raise _redirect_refused("The drawing answered a second 308, which is not followed.")
        return second, second

    async def get_component(
        self,
        *,
        component_id: str,
        revision: int | None = None,
    ) -> Mapping[str, Any] | Refusal:
        if self._v2_components_enabled and COMPONENT_ID.fullmatch(component_id):
            try:
                return await self._drawn_component(component_id, revision=revision)
            except PlatformError as exc:
                return self._refusal(exc)
        refusal = component_id_refusal(component_id)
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

        Raises `PlatformError`/`PlatformTransportError` on failure; it is the one
        `Assembler` call with no `Refusal` path. On success, caches this
        document's `retry_modes` table for `_refusal` to compose a retry mode
        from.
        """
        if self._v2_presentation_enabled:
            response = await self.request("GET", _CATALOGUE_ROUTE, route=_CATALOGUE_ROUTE)
            document = response.json()
            if not isinstance(document, Mapping):
                raise PlatformError(
                    status=502,
                    code="response_invalid",
                    retryable=False,
                    detail="The v2 service did not return its Presentation catalogue.",
                )
        else:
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
        omitted from `WriteReply`. A reply that minted a revision
        under a `catalog_version` other than the one presentation-mcp admitted
        at startup (`held_release`) logs an ERROR, once per distinct value: the
        harness counts charts against the admitted release's limits, which the
        minting release may have moved. A reply with no `catalog_version`, or
        one that returns the `stored` revision of a revise that changed
        nothing, minted nothing and logs nothing.
        `resolved_payload` is kept verbatim for the server to carry in the tool result's
        `_meta`. `write_token` is present on a create's reply alone.

        The wire's `affordance` is the REST door's line naming its `PATCH`
        and `GET` routes. This service omits it; the equivalent
        guidance lives in `assembler/tool_schema.py`'s parameter descriptions, which
        reach a model through `tools/list`.
        """
        if not stored:
            self._check_catalog_version(body.get("catalog_version"))
        return WriteReply(
            component_id=body["component_id"],
            revision=body["revision"],
            changed=tuple(body.get("changed") or ()),
            fact_summary=body.get("fact_summary", {}),
            resolved_payload=body.get("resolved_payload"),
            write_token=body.get("write_token"),
            warnings=body.get("warnings"),
            caller_text=body.get("caller_text"),
            tokenless=body.get("tokenless"),
            native_component=body.get("native_component"),
            description=body.get("description"),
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
            if not exc.retryable:
                detail = exc.detail or "The platform rejected this call and returned no reason."
                return Refusal(error="request_invalid", retry=RetryMode.DO_NOT_RETRY, detail=detail)
            detail = exc.detail or "The platform failed to answer this call."
            return Refusal(
                error="transient_unavailable",
                retry=RetryMode.RETRY_AFTER_DELAY,
                detail=detail,
                retry_after_s=exc.retry_after_s,
            )
        retry = self._occurrence_retry_mode(exc)
        if exc.code == WRITE_REFUSED:
            detail, fix = WRITE_REFUSED_DETAIL, WRITE_REFUSED_FIX
        else:
            detail, fix = exc.detail or "The platform refused this call.", _render_fix(exc)
            if fix is None and exc.code in VERSION_REFETCHED:
                fix = FETCH_AGAIN_FIX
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
            parameter=exc.parameter,
            retry_after_s=exc.retry_after_s if retry is RetryMode.RETRY_AFTER_DELAY else None,
            limit_name=exc.limit_name,
            ceiling=Ceiling(kind=exc.ceiling_kind, cap=exc.cap, count=exc.count)
            if exc.ceiling_kind
            else None,
        )

    def _occurrence_retry_mode(self, exc: PlatformError) -> RetryMode:
        """The retry mode the problem states (`retry_mode`), when it states a known one, or
        the one a `/v2` problem's `action` names.
        A platform that states none answers by `retryable`, giving `DO_NOT_RETRY` when
        false and otherwise the code's mode from the cached `release()` table
        (`_retry_mode_for`)."""
        if exc.action is not None:
            return RETRY_MODE_BY_ACTION[exc.action]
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
    ) -> tuple[Mapping[str, Any], Sent | None] | Refusal:
        """The intent `body` with its `frame_ref` turned into the pair the platform
        holds, with what was sent for it (`None` when nothing was looked up), or the
        refusal of a frame_ref no pair can be sent for (`_platform_pair`).

        The `frame_ref` under `body` is not validated locally: intents are opaque to
        this client (see `assembler/contract.py`). Only a `frame_ref` mapping that
        carries both `spec_id` and `content_version` as strings is looked up;
        anything else goes through as given, for the platform's own intent
        validation to judge.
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

    async def _platform_pair(self, spec_id: str, content_version: str) -> Sent | Refusal:
        """The pair apis holds for the frame `{spec_id, content_version}`, with the verdict
        of its mint record (`common.materialisation.records.record_verdict.frame_verdict`:
        the store's, else what dfo-apis names), or the refusal of a frame no pair can be
        sent for (`refusals.verdict_refusal`).

        A record names the dataset pair (`MintRecord.dataset`); one holding an option no
        read carries refuses `rendering_not_recorded`, since the platform holds the
        version's own rendering under that pair, not the frame's. A record that could
        not be read refuses retryably, and a file or version dfo-apis no longer serves
        refuses before the platform is called. A frame of a `/v2` dataset version, held
        in the store or served by dfo-apis, goes as that version's pair
        (`RecordVerdict.version`). So does a version 1 pair route 10 redirects to its
        kept `cv_`, and a rendering of a version, the frame `get_data` reads with
        `place_types`, whose stored trace names the version's pair
        (`common.materialisation.stores.holder.stored_version`): it holds the version's
        rows in the same order beside the places' type columns, and the platform
        holds the version's canonical frame, those rows without the type columns, so
        the pair `get_data` prints reads the same rows here. Any other pair, and one whose
        stored record does not decode, goes to the platform as given, which refuses it
        `frame_unavailable` when it does not hold it; `get_frame_view` and
        `create_component` with `rebuild_lost_frames` then build it again.
        """
        read = await frame_verdict(spec_id, content_version, logger=logger)
        if (refusal := verdict_refusal(spec_id, content_version, read)) is not None:
            return refusal
        if read.version is not None:
            return Sent(pair=(read.version.spec_id, read.version.content_version), read=read)
        return Sent(pair=read.held or (spec_id, content_version), read=read)

    async def request(
        self,
        method: str,
        path: str,
        *,
        route: str,
        json: Any | None = None,
        params: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        retry: bool = True,
        redirect: bool = False,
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
            redirect: Return a 308 as it came, for `_version_drawing` to follow or refuse.

        A path under `/internal/` is a first-party read, and this is the one place that
        proves it: the call carries `LIVE_REFRESH_PRINCIPAL` in `PRINCIPAL_HEADER`, with
        the workload's ID token as the service-token proof beside it. A visitor token in
        `headers` travels with them, since a component drawing names its reader by it.
        On `/v2` and `/internal/` the auth hook's `Authorization` moves to `TOKEN_HEADER`,
        as `Authorization` there is the visitor's.

        Returns:
            The 2xx `httpx2.Response`.

        Raises:
            PlatformError: apis returned a non-2xx response, or `not_configured` before
                any call for an `/internal/` path with no `LIVE_REFRESH_PRINCIPAL`.
            PlatformTransportError: no response was ever received, or the auth
                provider could not mint a token and nothing was sent.
        """
        internal = path.startswith(_INTERNAL_PREFIX)
        if internal:
            if self._live_refresh_principal is None:
                logger.error("LIVE_REFRESH_PRINCIPAL is not set, so %s cannot be read", route)
                raise PlatformError(
                    status=None,
                    code="not_configured",
                    retryable=False,
                    detail="This deployment is not set up to read charts from DFO.",
                )
            headers = {**(headers or {}), PRINCIPAL_HEADER: self._live_refresh_principal}
        try:
            request_headers = dict(await self._auth()) if self._auth else {}
        except ApisAuthError as exc:
            raise PlatformTransportError(detail=f"no dfo-apis ID token: {exc}") from exc
        v2 = path == "/v2" or path.startswith("/v2/")
        if (v2 or internal) and "Authorization" in request_headers:
            request_headers.setdefault(TOKEN_HEADER, request_headers.pop("Authorization"))
        proof = (
            service_token_headers(request_headers)
            if headers
            and PRINCIPAL_HEADER in headers
            and not v2
            and path.startswith("/")
            and not path.startswith("//")
            else {}
        )
        request_headers.update(headers or {})
        request_headers.update(proof)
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
                                redirect=redirect,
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

                should_retry = retry and self._should_retry(result) and attempt < self._max_attempts
                backoff = 0.0
                if should_retry:
                    pause = retry_pause_s(
                        attempt=attempt, base_s=self._backoff_base_s, stated_s=result.retry_after_s
                    )
                    if pause is None or time.monotonic() + pause >= deadline:
                        should_retry = False
                    else:
                        backoff = pause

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
        redirect: bool = False,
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
        if response.is_success or (
            redirect and response.status_code == httpx2.codes.PERMANENT_REDIRECT
        ):
            return response
        return self._to_platform_error(response)

    def _attempt_timeout(self, read: float) -> httpx2.Timeout:
        """Build the per-attempt timeout, varying only the read deadline."""
        return httpx2.Timeout(self._connect_timeout_s, read=read)

    def _to_platform_error(self, response: httpx2.Response) -> PlatformError:
        """Classify a non-2xx response into a `PlatformError`, a `/v2` problem by its
        `action` (`common.apis.v2_problem`), with its text fenced and a refused
        credential's action `stop` (`common.mcp.refusal.relayed_problem`).

        A body that is no problem document is classified by its status
        (`common.apis.parsers.transient_status`), with the wait its
        `Retry-After` states, and leaves `code` as `None`; `code` is only
        read off the wire.
        """
        v2 = read_v2_problem(
            response.content,
            status=response.status_code,
            retry_after=response.headers.get("Retry-After"),
        )
        if v2 is not None:
            v2 = relayed_problem(v2)
            return PlatformError(
                status=response.status_code,
                code=v2.code,
                retryable=v2.retryable,
                detail=v2.detail,
                pointer=v2.pointer,
                parameter=v2.parameter,
                alternatives=list(v2.alternatives),
                trace_id=v2.trace_id,
                cause_code=v2.cause,
                action=v2.action,
                retry_after_s=v2.retry_after_s,
                validator=_validator(response, v2.document),
            )
        problem = parse_problem_json(response.content)
        if problem is None:
            return PlatformError(
                status=response.status_code,
                code=None,
                retryable=transient_status(response.status_code),
                retry_after_s=stated_wait_s(response.headers),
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
        a revise merges the same patch into the same stored intent, a create
        carries its own write token or `Idempotency-Key`, so the platform answers
        a repeat with the draft the first attempt stored, and a version rebuild
        joins the build the first attempt started.
        A transport error is therefore always eligible, and so is a received
        5xx that reports `retryable: true` (a platform `timeout` 504 can arrive
        while the worker still commits). A 4xx problem describes the request, so
        repeating it reproduces it. A 408 or 429 with no problem body is a proxy's
        and can pass.
        """
        if isinstance(error, PlatformTransportError):
            return True
        if error.code is not None and error.status is not None and error.status < 500:
            return False
        return error.retryable
