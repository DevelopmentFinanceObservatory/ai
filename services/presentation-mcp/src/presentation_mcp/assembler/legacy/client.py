"""Presentation requests for legacy components and frame renderings."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import httpx2
from common.apis.auth import ApisAuthError
from common.apis.errors import LiveApisError, LiveApisNotConfigured
from common.apis.legacy.datasets import legacy_datasets
from common.apis.legacy.derived_replay import (
    ReplayBusy,
    ReplayFailed,
    ReplayPending,
    replay_derived,
)
from common.apis.models import Current, Moved, Pending
from common.materialisation.frame_ref import FrameRef
from common.materialisation.rendering import record_bare_read
from common.service.caller import (
    vouched_caller_headers,
)
from pydantic import ValidationError

from presentation_mcp.assembler.content_key import content_keyed_token
from presentation_mcp.assembler.contract import (
    FRAME_NOTE_KEY,
    Caller,
    Refusal,
    WriteReply,
)
from presentation_mcp.assembler.errors import PlatformError, PlatformTransportError
from presentation_mcp.assembler.holder import admitted_release
from presentation_mcp.assembler.refusals import (
    COMPUTED_AGAIN,
    FETCHED_AGAIN,
    RENDERED_AGAIN,
    WRITE_TOKEN_HEADER,
    Rebuild,
    Refreshed,
    Sent,
    frame_lost,
    input_version,
    named_frame,
    new_write_token,
    rebuild_waits,
    rebuilt_note,
    record_drawn_pair,
    rendering_not_recorded,
    resolves_alone,
    retry_shortly,
    verdict_refusal,
)

if TYPE_CHECKING:
    from presentation_mcp.assembler.client import PlatformAssembler

logger = logging.getLogger("presentation_mcp.assembler.client")

_COMPONENTS_ROUTE = "/api/presentation/components"
_COMPONENT_ROUTE = "/api/presentation/components/{component_id}"
_FRAME_ROUTE = "/api/presentation/frames/{spec_id}/{content_version}"
# The newest version of a `spec_` frame, with its `spec_id` and
# `content_version` beside the pair route's body.
_SPEC_FRAME_ROUTE = "/api/presentation/frames/{spec_id}"
_RELEASE_ROUTE = "/api/presentation/release"


class LegacyPresentationClient:
    """Version 1 reads, writes, and rebuilds over the assembler's transport."""

    def __init__(self, platform: PlatformAssembler) -> None:
        self._platform = platform

    async def create_component(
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
                return self._platform._refusal(exc)
            if isinstance(replacement, Refusal):
                return replacement
            # The refused create stored nothing, so the same random write token keys
            # this one. A content-keyed one is derived from the rebuilt body, which
            # names the replacement's whole pair: identical rebuilds that draw the
            # same version send one token, and a newer version another.
            if content_keyed:
                write_token = self._write_token(replacement.intent, content_keyed=True)
            return await self._create_rebuilt(replacement, write_token=write_token, caller=caller)
        reply = self._platform._write_reply(response.json())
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
        if self._platform._chart_key is None:
            msg = (
                "a content-keyed create needs DFO_CALLER_PRINCIPAL to key its write token, "
                "and it is not set"
            )
            raise RuntimeError(msg)
        return content_keyed_token(
            self._platform._chart_key,
            release=admitted_release().catalog_version,
            # `_post_create` sends no composition_id.
            composition_id=None,
            intent=intent,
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
            return self._platform._refusal(exc)
        reply = self._platform._write_reply(response.json())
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
            return self._platform._refusal(lost)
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
            async with asyncio.timeout(
                max(self._platform._retry_budget_s, self._platform._read_timeout_s)
            ):
                answer = await legacy_datasets(self._platform._live_apis).refresh_frame(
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
            return rebuild_waits(spec_id, asked, wait=answer.retry_after_s)
        return answer

    async def _replayed(self, spec_id: str, asked: str, lost: PlatformError) -> FrameRef | Refusal:
        """The pair the runner computed the lost derived frame `spec_id`, `asked`
        again under, or the retryable refusal of a replay that must wait. A
        replay that fails, or a pair that is no frame's, refuses as `lost`."""
        try:
            ref = FrameRef(spec_id=spec_id, content_version=asked)
        except ValidationError:
            return self._platform._refusal(lost)
        replayed = await replay_derived(ref, self._post_analysis, logger=logger)
        match replayed:
            case ReplayPending() | ReplayBusy():
                busy = replayed.detail if isinstance(replayed, ReplayBusy) else None
                return rebuild_waits(spec_id, asked, wait=replayed.retry_after_s, busy=busy)
            case ReplayFailed():
                return self._platform._refusal(lost)
        return replayed

    async def _post_analysis(self, path: str, body: Mapping[str, Any]) -> httpx2.Response | Refusal:
        """POST `body` to apis' analysis `path` once, for `common.apis.legacy.derived_replay`.
        Returns the response whatever its status, or `transient_unavailable` for a
        call that got none. It names the caller and turn as analysis-mcp's own
        analysis calls do (`vouched_caller_headers`): an `ip:` or `user:` caller with its
        surface, user agent and MCP client name, a Studio `conversation:` caller with its turn,
        or the surface shared work serves. It waits as long as a whole
        presentation call may."""
        try:
            headers = dict(await self._platform._auth()) if self._platform._auth else {}
        except ApisAuthError as exc:
            return self._platform._refusal(
                PlatformTransportError(detail=f"no dfo-apis ID token: {exc}")
            )
        headers.update(vouched_caller_headers(self._platform._caller_principal, path=path))
        timeout = self._platform._attempt_timeout(
            max(self._platform._retry_budget_s, self._platform._read_timeout_s)
        )
        try:
            return await self._platform._client.post(
                path, json=dict(body), headers=headers, timeout=timeout
            )
        except httpx2.TransportError as exc:
            return self._platform._refusal(PlatformTransportError(detail=str(exc)))

    async def _post_create(
        self, intent: Mapping[str, Any], *, write_token: str, caller: Caller
    ) -> httpx2.Response:
        return await self._platform.request(
            "POST",
            _COMPONENTS_ROUTE,
            route=_COMPONENTS_ROUTE,
            json={"intent": dict(intent), "write_token": write_token},
            headers=self._platform._card_write_headers(caller),
        )

    async def read_frame_view(
        self,
        spec_id: str,
        content_version: str | None,
        *,
        dimension: str | None,
        query: str | None,
        rebuild_lost_frames: bool,
        sent: Sent | None = None,
    ) -> Mapping[str, Any] | Refusal:
        params = {
            k: v for k, v in {"dimension": dimension, "query": query}.items() if v is not None
        } or None
        if content_version is None:
            return await self._newest_frame_view(spec_id, params=params)
        resolved = (
            sent
            if sent is not None
            else await self._platform._platform_pair(spec_id, content_version)
        )
        if isinstance(resolved, Refusal):
            return resolved
        platform_spec_id, platform_content_version = resolved.pair
        path = _FRAME_ROUTE.format(
            spec_id=platform_spec_id, content_version=platform_content_version
        )
        try:
            response = await self._platform.request("GET", path, route=_FRAME_ROUTE, params=params)
        except PlatformError as exc:
            if rebuild_lost_frames and frame_lost(exc, spec_id):
                return await self._rebuilt_frame_view(
                    spec_id, content_version, exc, sent=resolved, params=params
                )
            return self._platform._refusal(exc)
        return response.json()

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
            response = await self._platform.request("GET", path, route=route, params=params)
        except PlatformError as exc:
            return self._platform._refusal(exc)
        return response.json()

    async def get_component(self, *, component_id: str, revision: int | None) -> Mapping[str, Any]:
        path = _COMPONENT_ROUTE.format(component_id=component_id)
        params = {"revision": revision} if revision is not None else None
        response = await self._platform.request("GET", path, route=_COMPONENT_ROUTE, params=params)
        return response.json()

    async def revise_component(
        self, *, component_id: str, patch: Mapping[str, Any], write_token: str, caller: Caller
    ) -> WriteReply:
        path = _COMPONENT_ROUTE.format(component_id=component_id)
        response = await self._platform.request(
            "PATCH",
            path,
            route=_COMPONENT_ROUTE,
            json={"intent": dict(patch)},
            headers={
                **self._platform._card_write_headers(caller),
                WRITE_TOKEN_HEADER: write_token,
            },
        )
        body = response.json()
        return self._platform._write_reply(body, stored=bool(patch) and not body.get("changed"))

    async def release(self) -> Mapping[str, Any]:
        response = await self._platform.request("GET", _RELEASE_ROUTE, route=_RELEASE_ROUTE)
        return response.json()
