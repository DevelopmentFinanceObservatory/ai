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
import logging
import time
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Self

import httpx2
from common.apis.auth import TOKEN_HEADER, ApisAuthError, AuthProvider, service_token_headers
from common.apis.client import LiveApisClient
from common.apis.components import (
    COMPONENT_ID,
    DATASET_ID,
    VERSION_ID,
)
from common.apis.parsers import transient_status
from common.apis.v2_problem import read_v2_problem
from common.http import default_sleep, parse_problem_json, retry_pause_s, stated_wait_s
from common.materialisation.records.record_verdict import Verdict, frame_verdict
from common.mcp.refusal import RETRY_MODE_BY_ACTION, RetryMode, relayed_problem
from common.service.caller import (
    WEBSITE_CALLER,
    current_caller,
    vouched_caller_headers,
)
from opentelemetry import trace

from presentation_mcp.assembler.content_key import chart_key
from presentation_mcp.assembler.contract import (
    Caller,
    Ceiling,
    Refusal,
    WriteReply,
    period_members,
)
from presentation_mcp.assembler.errors import PlatformError, PlatformTransportError
from presentation_mcp.assembler.holder import held_release
from presentation_mcp.assembler.native import (
    chart_create,
    native_create,
)
from presentation_mcp.assembler.refusals import (
    DEFAULT_ACCEPT_HEADER,
    FETCH_AGAIN_FIX,
    PRINCIPAL_HEADER,
    VERSION_REFETCHED,
    WRITE_REFUSED,
    WRITE_REFUSED_DETAIL,
    WRITE_REFUSED_FIX,
    Sent,
    SleepFn,
    component_id_refusal,
    frame_pair_required,
    frame_ref_incomplete,
    frame_ref_or_refusal,
    resolves_alone,
    verdict_refusal,
    write_token_refusal,
)
from presentation_mcp.assembler.v2_client import V2PresentationClient, _validator
from presentation_mcp.settings import Settings

logger = logging.getLogger(__name__)
# A fixed scope name, independent of this module's path, so spans keep one
# instrumentation scope.
tracer = trace.get_tracer("presentation_mcp.client")

_INTERNAL_PREFIX = "/internal/"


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


def _checked_create_frame_ref(
    frame_ref: object, *, content_keyed: bool, v2_enabled: bool
) -> tuple[str, str | None] | Refusal | None:
    """Check a create's frame reference and return the pair used for v2 routing when enabled.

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
    if v2_enabled and isinstance(frame_ref, Mapping):
        return frame_ref_or_refusal(frame_ref)
    return None


def _legacy_frame(spec_id: str, content_version: str | None, sent: Sent | None) -> bool:
    """Whether the frame's id or stored mint identifies a v1 rendering."""
    return (
        spec_id.startswith("ops_")
        or not DATASET_ID.fullmatch(spec_id)
        or (content_version is not None and not VERSION_ID.fullmatch(content_version))
        or (sent is not None and (sent.read.record is not None or sent.read.legacy))
    )


if TYPE_CHECKING:
    from presentation_mcp.assembler.legacy.client import LegacyPresentationClient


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
        self._v2 = V2PresentationClient(self)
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

    @property
    def _legacy(self) -> LegacyPresentationClient:
        from presentation_mcp.assembler.legacy.client import LegacyPresentationClient  # noqa: PLC0415 -- load the legacy reader only on its own path

        return LegacyPresentationClient(self)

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
        if self._v2_components_enabled and "kind" in intent:
            if content_keyed:
                return frame_pair_required(None)
            return await self._v2.create_component(native_create(intent), caller=caller)
        return await self._create_catalogue(
            intent, caller=caller, rebuild=rebuild_lost_frames, content_keyed=content_keyed
        )

    async def _create_catalogue(
        self, intent: Mapping[str, Any], *, caller: Caller, rebuild: bool, content_keyed: bool
    ) -> WriteReply | Refusal:
        checked = _checked_create_frame_ref(
            intent.get("frame_ref"),
            content_keyed=content_keyed,
            v2_enabled=self._v2_components_enabled,
        )
        if isinstance(checked, Refusal):
            return checked
        presentable = await self._presentable(intent)
        if isinstance(presentable, Refusal):
            return presentable
        body, sent = presentable
        legacy = not self._v2_components_enabled or (
            checked is not None and _legacy_frame(*checked, sent)
        )
        latest = None
        if not legacy and checked is not None and checked[1] is None:
            latest = await self._v2.resolve_bare_frame(checked[0])
            if isinstance(latest, Refusal):
                return latest
        if legacy:
            return await self._legacy.create_component(
                body,
                intent=intent,
                sent=sent,
                caller=caller,
                rebuild=rebuild,
                content_keyed=content_keyed,
            )
        native = chart_create(body)
        if native is None:
            return Refusal(
                error="request_invalid",
                retry=RetryMode.CORRECT_AND_RETRY,
                detail="This component intent cannot be created through the v2 route.",
                pointer="/intent",
            )
        if latest is not None:
            native["source"] = {"dataset": latest[0], "version": latest[1]}
        return await self._v2.create_chart(native, caller=caller, rebuild=rebuild)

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
            return await self._v2.revise_component(component_id, patch)
        refusal = component_id_refusal(component_id) or write_token_refusal(write_token)
        if refusal is not None:
            return refusal
        try:
            return await self._legacy.revise_component(
                component_id=component_id, patch=patch, write_token=write_token, caller=caller
            )
        except PlatformError as exc:
            return self._refusal(exc)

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
            return await self._v2.read_dataset_facts(frame_ref, dimension=dimension, query=query)
        checked = frame_ref_or_refusal(frame_ref)
        if isinstance(checked, Refusal):
            return checked
        spec_id, content_version = checked
        sent = None
        if self._v2_components_enabled:
            if content_version is not None:
                sent = await self._platform_pair(spec_id, content_version)
                if isinstance(sent, Refusal):
                    return sent
            if not _legacy_frame(spec_id, content_version, sent):
                pair = sent.pair if sent is not None else await self._v2.resolve_bare_frame(spec_id)
                if isinstance(pair, Refusal):
                    return pair
                return await self._v2.read_frame_view(
                    *pair,
                    dimension=dimension,
                    query=query,
                    rebuild_lost_frames=rebuild_lost_frames,
                    remember_bare=sent is None,
                )
        return await self._legacy.read_frame_view(
            spec_id,
            content_version,
            dimension=dimension,
            query=query,
            rebuild_lost_frames=rebuild_lost_frames,
            sent=sent,
        )

    async def get_component(
        self,
        *,
        component_id: str,
        revision: int | None = None,
    ) -> Mapping[str, Any] | Refusal:
        if self._v2_components_enabled and COMPONENT_ID.fullmatch(component_id):
            try:
                return await self._v2.draw_component(component_id, revision=revision)
            except PlatformError as exc:
                return self._refusal(exc)
        refusal = component_id_refusal(component_id)
        if refusal is not None:
            return refusal
        try:
            return await self._legacy.get_component(component_id=component_id, revision=revision)
        except PlatformError as exc:
            return self._refusal(exc)

    async def release(self) -> Mapping[str, Any]:
        """The platform's release document, fetched fresh every call.

        Raises `PlatformError`/`PlatformTransportError` on failure; it is the one
        `Assembler` call with no `Refusal` path. On success, caches this
        document's `retry_modes` table for `_refusal` to compose a retry mode
        from.
        """
        client = self._v2 if self._v2_presentation_enabled else self._legacy
        document = await client.release()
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
            retry_after_s=exc.retry_after_s,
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
        read = await frame_verdict(
            spec_id,
            content_version,
            logger=logger,
            v2_enabled=self._v2_components_enabled,
        )
        if self._v2_components_enabled and read.verdict is Verdict.UNDECODABLE:
            return Refusal(
                error="frame_unavailable",
                retry=RetryMode.DO_NOT_RETRY,
                detail="The stored frame could not be verified.",
            )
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
            redirect: Return a 308 as it came, for the caller to validate.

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
