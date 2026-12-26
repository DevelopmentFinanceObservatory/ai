"""Presentation requests for v2 components and dataset versions."""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import httpx2
from common.apis.components import (
    COMPONENT_ID,
    COMPONENT_PATH,
    DATASET_ID,
    STRONG_ETAG,
    VERSION_DRAWING,
    VERSION_ID,
    drawing_redirect,
)
from common.apis.frame_reference import DATASET_ROUTE, OPS_ID, redirected_dataset
from common.apis.identity_view import is_version_2
from common.apis.parsers import dataset_ref_id, retry_after_s
from common.materialisation.rendering import record_bare_read
from common.mcp.refusal import RetryMode
from common.service.call_limit import WRITE_RESERVE_S, current_call_deadline
from common.service.caller import (
    current_caller,
    current_turn,
    current_visitor_token,
    vouched_caller_headers,
)

from presentation_mcp.assembler.content_key import content_keyed_token
from presentation_mcp.assembler.contract import (
    FRAME_NOTE_KEY,
    Caller,
    Refusal,
    WriteReply,
)
from presentation_mcp.assembler.errors import PlatformError
from presentation_mcp.assembler.holder import held_release
from presentation_mcp.assembler.native import (
    carried_layout,
    changes_intent,
    component_patch,
    invalid_response,
    page_unread,
    presentation_body,
    response_object,
)
from presentation_mcp.assembler.refusals import (
    AUTHENTICATION_REQUIRED,
    REBUILT_AGAIN,
    frame_ref_or_refusal,
    rebuild_waits,
    rebuilt_note,
    retry_shortly,
    sign_in_unusable,
    stored_unfixed,
    stored_unread,
    version_expired,
)

if TYPE_CHECKING:
    from presentation_mcp.assembler.client import PlatformAssembler

logger = logging.getLogger("presentation_mcp.assembler.client")

_NATIVE_COMPONENT_ROUTE = COMPONENT_PATH + "/{component_id}"
# The route and media type of each write an owner makes to a stored component, by its
# method: the PATCH that changes it and the POST that fixes it.
_OWNER_WRITES = {
    "PATCH": (_NATIVE_COMPONENT_ROUTE, "application/merge-patch+json"),
    "POST": (_NATIVE_COMPONENT_ROUTE + "/fix", "application/json"),
}
_DATASET_ROUTE = DATASET_ROUTE
_VERSIONS_ROUTE = _DATASET_ROUTE + "/versions"
_VERSION_ROUTE = _VERSIONS_ROUTE + "/{version_id}"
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


def _incompatible_frame() -> Refusal:
    return Refusal(
        error="request_invalid",
        retry=RetryMode.CORRECT_AND_RETRY,
        detail="Use the complete frame reference returned by the call that produced it.",
        pointer="/frame_ref",
    )


def _validator(response: httpx2.Response, document: Mapping[str, Any]) -> str | None:
    """The strong entity tag the `/v2` problem `document` that `response` carries states for
    a stored component, in its one `ETag` or its `current` member, `None` when it states
    none."""
    tags = response.headers.get_list("etag")
    for tag in (*(tags if len(tags) == 1 else ()), document.get("current")):
        if isinstance(tag, str) and STRONG_ETAG.fullmatch(tag):
            return tag
    return None


class V2PresentationClient:
    """V2 components and version drawings over the assembler's transport."""

    def __init__(self, platform: PlatformAssembler) -> None:
        self._platform = platform

    async def create_chart(
        self, native: dict[str, Any], *, caller: Caller, rebuild: bool
    ) -> WriteReply | Refusal:
        """Create the component `native` states (`chart_create`), its source fixed at the
        dataset's latest version when it names none. With `rebuild`, a version whose files
        aged out is built again (`_rebuilt_version`) and drawn, the reply's `frame_note`
        naming both versions when they differ."""
        source = native.get("source")
        try:
            return await self._create_native(native, caller=caller)
        except PlatformError as exc:
            if not (rebuild and source is not None and version_expired(exc)):
                return self._platform._refusal(exc)
            lost = exc
        rebuilt = await self._rebuilt_version(source["dataset"], source["version"], lost)
        if isinstance(rebuilt, Refusal):
            return rebuilt
        dataset, version = rebuilt
        # The rebuilt body names the version it draws, so it is keyed on its own: a rebuild
        # that gives the same version repeats the first create under the first create's key.
        drawn = await self.create_component(
            {**native, "source": {"dataset": dataset, "version": version}}, caller=caller
        )
        if isinstance(drawn, Refusal) or version == source["version"]:
            return drawn
        note = rebuilt_note(
            source["dataset"], source["version"], how=REBUILT_AGAIN, read=(dataset, version)
        )
        return replace(drawn, frame_note=note)

    def _idempotency_key(self, posted: Mapping[str, Any], *, caller: Caller) -> str:
        """The `Idempotency-Key` of a `/v2` create of `posted`, derived as a content-keyed
        create's write token is (`content_key`), so it differs whenever the body or the
        admitted release does. A Studio create's differs by conversation and turn too: a
        chart asked for again in a later turn is a component of its own, and a repeat
        inside one turn answers the component the first stored. A process that holds no `DFO_CALLER_PRINCIPAL` or has
        admitted no release derives it over an empty one."""
        held = held_release()
        return content_keyed_token(
            self._platform._chart_key or b"",
            release="" if held is None else held.catalog_version,
            composition_id=None,
            intent=posted,
            studio_turn=(
                (current_caller(), current_turn()) if caller is Caller.FIRST_PARTY else None
            ),
        )

    def _native_headers(self, path: str, *, component_create: bool = False) -> dict[str, str]:
        return vouched_caller_headers(
            self._platform._caller_principal,
            path=path,
            caller_required=True,
            component_create=component_create,
        )

    async def create_component(
        self, body: Mapping[str, Any], *, caller: Caller
    ) -> WriteReply | Refusal:
        """`_create_native`, with a create the platform refused as its refusal."""
        try:
            return await self._create_native(body, caller=caller)
        except PlatformError as exc:
            return self._platform._refusal(exc)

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
        answer = await self._platform.request(
            "POST",
            COMPONENT_PATH,
            route=COMPONENT_PATH,
            json=posted,
            headers={**headers, _IDEMPOTENCY_HEADER: self._idempotency_key(posted, caller=caller)},
        )
        created = await self._read_back(answer)
        if isinstance(created, Refusal):
            return created
        return self._platform._write_reply({**created, "tokenless": "Authorization" not in headers})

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
            return await self.draw_component(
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
        wait_s = _rebuild_wait_s(self._platform._read_timeout_s, reserve_s=reserve_s)
        try:
            response = await self._platform.request(
                "POST",
                path,
                route=_VERSIONS_ROUTE,
                json={"rebuild": version},
                headers={
                    **vouched_caller_headers(self._platform._caller_principal, path=path),
                    "Prefer": f"wait={wait_s}",
                },
            )
            if response.status_code == httpx2.codes.ACCEPTED:
                return rebuild_waits(dataset, version, wait=retry_after_s(response))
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
                return self._platform._refusal(exc)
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
            return self._platform._refusal(lost)

    async def revise_component(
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
                drawn = await self.draw_component(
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
            return self._platform._refusal(exc)
        if isinstance(answer, Refusal):
            return answer
        revised = await self._read_back(answer, revised=component_id)
        if isinstance(revised, Refusal):
            return revised
        if component is None:
            return self._platform._write_reply(revised)
        after = revised.get("stored_intent")
        if isinstance(after, Mapping) and _draws_chart(component):
            revised["changed"] = (
                _changed_intent(stored, after)
                if stored is not None
                else _changed_intent(_authored(component), _authored({**component, **body}))
            )
        return self._platform._write_reply(
            revised, stored=component["revision"] == revised["revision"]
        )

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
            return stored_unfixed(component_id, self._platform._refusal(exc))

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
        return await self._platform.request(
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
        response = await self._platform.request(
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
        if self._platform._site_origin is None:
            return None
        return self._platform._site_origin + _NATIVE_COMPONENT_ROUTE.format(
            component_id=component_id
        )

    async def resolve_bare_frame(self, dataset: str) -> tuple[str, str] | Refusal:
        """Resolve a bare Spec to a version served through the v2 route."""
        try:
            return await self._latest_frame(dataset)
        except PlatformError as exc:
            return self._platform._refusal(exc)

    async def _latest_frame(self, dataset: str) -> tuple[str, str]:
        path = _DATASET_ROUTE.format(dataset_id=dataset)
        answer = await self._platform.request("GET", path, route=_DATASET_ROUTE, redirect=True)
        if answer.status_code == httpx2.codes.PERMANENT_REDIRECT:
            target = redirected_dataset(
                self._platform._client.base_url, answer.headers.get("location"), dataset
            )
            if target is None:
                raise invalid_response()
            dataset = target
            path = _DATASET_ROUTE.format(dataset_id=dataset)
            answer = await self._platform.request("GET", path, route=_DATASET_ROUTE, redirect=True)
        if answer.status_code != httpx2.codes.OK:
            raise invalid_response()
        document = response_object(answer)
        links = document.get("links")
        definition = document.get("definition")
        if (
            document.get("id") != dataset
            or not DATASET_ID.fullmatch(dataset)
            or document.get("kind") not in ("base", "derived")
            or not isinstance(links, dict)
            or links.get("versions") != _VERSIONS_ROUTE.format(dataset_id=dataset)
            or "latest_version" not in document
            or (
                "definition" in document
                and (not isinstance(definition, dict) or not is_version_2(definition))
            )
        ):
            raise invalid_response()
        latest = document["latest_version"]
        if latest is None:
            raise PlatformError(
                status=404,
                code="not_found",
                retryable=False,
                detail="This dataset has no stored version.",
            )
        version = latest.get("id") if isinstance(latest, dict) else None
        if (
            not isinstance(latest, dict)
            or not isinstance(version, str)
            or not VERSION_ID.fullmatch(version)
            or not isinstance(latest.get("built_at"), str)
            or not isinstance(latest.get("retention"), str)
            or latest.get("href") != _VERSION_ROUTE.format(dataset_id=dataset, version_id=version)
        ):
            raise invalid_response()
        return dataset, version

    async def read_frame_view(
        self,
        dataset: str,
        version: str,
        *,
        dimension: str | None,
        query: str | None,
        rebuild_lost_frames: bool,
        remember_bare: bool = False,
        exact: bool = False,
    ) -> Mapping[str, Any] | Refusal:
        if not DATASET_ID.fullmatch(dataset) or not VERSION_ID.fullmatch(version):
            return _incompatible_frame()
        params: dict[str, str] = {}
        if dimension is not None:
            params["dimension"] = dimension
        if query is not None:
            params["q"] = query
        try:
            presentation = await self._version_view(dataset, version, params=params, exact=exact)
        except PlatformError as exc:
            if rebuild_lost_frames and version_expired(exc):
                return await self._rebuilt_version_view(dataset, version, exc, params=params)
            return self._platform._refusal(exc)
        if remember_bare:
            await record_bare_read(dataset, version, logger=logger)
        return presentation

    async def _version_view(
        self, dataset: str, version: str, *, params: Mapping[str, str], exact: bool = False
    ) -> dict[str, Any]:
        """The frame view of `version`, its version drawing's `presentation`, with
        `params` (`dimension`, `q`) as the drawing takes them."""
        path = _VERSION_DRAWING_ROUTE.format(dataset_id=dataset, version_id=version)
        response, moved = await self._version_drawing(path, params=params or None, exact=exact)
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
            return self._platform._refusal(exc)
        if rebuilt[1] == version:
            return view
        note = rebuilt_note(dataset, version, how=REBUILT_AGAIN, read=rebuilt)
        return {**view, FRAME_NOTE_KEY: note}

    async def _read_version(self, dataset: str, version: str) -> dict[str, Any]:
        """The facts of `version`, which the answer must name with `dataset`."""
        path = _VERSION_ROUTE.format(dataset_id=dataset, version_id=version)
        facts = response_object(await self._platform.request("GET", path, route=_VERSION_ROUTE))
        if facts.get("id") != version or dataset_ref_id(facts.get("dataset")) != dataset:
            raise invalid_response()
        return facts

    async def read_dataset_facts(
        self, frame_ref: Mapping[str, Any], *, dimension: str | None, query: str | None
    ) -> Mapping[str, Any] | Refusal:
        dataset, version = frame_ref.get("dataset"), frame_ref.get("version")
        if (
            not isinstance(dataset, str)
            or not (DATASET_ID.fullmatch(dataset) or OPS_ID.fullmatch(dataset))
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
            if version is None:
                pair = await self._latest_frame(dataset)
            else:
                checked = frame_ref_or_refusal({"spec_id": dataset, "content_version": version})
                if isinstance(checked, Refusal):
                    return checked
                assert isinstance(version, str)
                sent = await self._platform._platform_pair(dataset, version)
                if isinstance(sent, Refusal):
                    return sent
                pair = sent.pair
            return await self._read_version(*pair)
        except PlatformError as exc:
            return self._platform._refusal(exc)

    async def draw_component(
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
        if not COMPONENT_ID.fullmatch(component_id):
            component_id, revision = await self.component_alias(component_id, revision=revision)
        path = _COMPONENT_DRAWING_ROUTE.format(component_id=component_id)
        public = _NATIVE_COMPONENT_ROUTE.format(component_id=component_id)
        response = await self._platform.request(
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

    async def component_alias(
        self, component_id: str, *, revision: int | None
    ) -> tuple[str, int | None]:
        """Resolve one old card and any requested revision through the private drawing route."""
        path = _COMPONENT_DRAWING_ROUTE.format(component_id=component_id)
        public = _NATIVE_COMPONENT_ROUTE.format(component_id=component_id)
        answer = await self._platform.request(
            "GET",
            path,
            route=_COMPONENT_DRAWING_ROUTE,
            params=None if revision is None else {"revision": revision},
            headers=self._native_headers(public),
            redirect=True,
        )
        location = answer.headers.get("location")
        if answer.status_code != httpx2.codes.PERMANENT_REDIRECT or not location:
            raise invalid_response()
        origin = self._platform._client.base_url
        try:
            target = origin.join(location)
        except (httpx2.InvalidURL, ValueError):
            raise invalid_response() from None
        canonical = target.path.rsplit("/", 2)[-2] if "/" in target.path else ""
        if (
            (target.scheme, target.host, target.port) != (origin.scheme, origin.host, origin.port)
            or target.userinfo
            or target.fragment
            or not COMPONENT_ID.fullmatch(canonical)
            or target.path != _COMPONENT_DRAWING_ROUTE.format(component_id=canonical)
        ):
            raise invalid_response()
        if revision is None and not target.query:
            return canonical, None
        params = target.params.multi_items()
        if revision is not None and len(params) == 1 and params[0][0] == "revision":
            mapped = params[0][1]
            if (
                mapped.isascii()
                and mapped.isdecimal()
                and len(mapped) <= 10
                and 1 <= int(mapped) <= 2_147_483_647
            ):
                return canonical, int(mapped)
        raise invalid_response()

    async def _version_drawing(
        self, path: str, *, params: Mapping[str, Any] | None, exact: bool = False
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
        first = await self._platform.request("GET", path, route=route, params=params, redirect=True)
        if first.status_code != httpx2.codes.PERMANENT_REDIRECT:
            return first, None
        if exact:
            raise _redirect_refused("The certified version drawing redirected.")
        try:
            target = drawing_redirect(
                self._platform._client.base_url, first.headers.get("location")
            )
        except ValueError as exc:
            raise _redirect_refused(str(exc)) from None
        second = await self._platform.request("GET", target, route=route, redirect=True)
        if second.status_code == httpx2.codes.PERMANENT_REDIRECT:
            raise _redirect_refused("The drawing answered a second 308, which is not followed.")
        return second, second

    async def release(self) -> Mapping[str, Any]:
        response = await self._platform.request("GET", _CATALOGUE_ROUTE, route=_CATALOGUE_ROUTE)
        document = response.json()
        if not isinstance(document, Mapping):
            raise PlatformError(
                status=502,
                code="response_invalid",
                retryable=False,
                detail="The v2 service did not return its Presentation catalogue.",
            )
        return document
