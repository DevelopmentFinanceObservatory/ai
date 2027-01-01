"""One async client for the apis routes live Studio shares use.

An `/internal/` call is proved by its principal or by the workload's ID token. Neither value appears
in an exception message, an attribute or a `repr`.

Every call returns the same answer on a repeat, so transport failures and `retryable` 5xx, 408 and
429 answers are retried. A `/v2` problem that names a wait is repeated no sooner, and not at all
when the wait is longer than the backoff or the time left in the call: it is raised with the wait in
`LiveApisError.retry_after_s`.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping, Sequence
from contextlib import aclosing
from typing import Any, Self

import httpx2

from common.apis.auth import TOKEN_HEADER, ApisAuthError, AuthProvider, service_token_headers
from common.apis.components import COMPONENT_PATH
from common.apis.edit import DatasetEdit
from common.apis.errors import (
    RESPONSE_INVALID,
    WITHDRAWAL_CHECK_FAILED,
    ApisRouteGroupAbsent,
    LiveApisError,
    LiveApisNotConfigured,
    LiveApisTransportError,
    LiveApisUnreadableAnswerError,
    absent_route_group,
)
from common.apis.frame_reference import (
    OPS_ID,
    RECIPE_ROUTE,
    read_saved_frame,
    redirected_dataset,
)
from common.apis.guard import forbid_legacy_api
from common.apis.identity_view import is_version_2
from common.apis.models import (
    PlaceListing,
    StatedScopeReading,
)
from common.apis.parsers import (
    TRANSIENT_STATUSES,
    dataset_ref_id,
    error_from,
    invalid,
    json_object,
    segment,
    stated_scope_reading,
    stored_dataset,
    text,
)
from common.http import default_sleep, retry_pause_s
from common.materialisation.frame_ref import FrameRef
from common.service.call_limit import CallDeadline, current_call_deadline, use_call_deadline
from common.service.caller import is_v2_path, vouched_caller_headers

logger = logging.getLogger(__name__)

PRINCIPAL_HEADER = "x-dfo-principal"

_DATASET_PATH = "/v2/datasets/{dataset_id}"
_DATASETS_PATH = "/v2/datasets"
_IMPORTS_PATH = "/internal/datasets/imports"
_DATASET_OPTIONS_PATH = "/v2/datasets/{dataset_id}/options"
_DATASET_VERSION_PATH = "/v2/datasets/{dataset_id}/versions/{content_version}"
# The most options route 7 lists a page.
_OPTIONS_PAGE_SIZE = 500
# The route 7 axes that list nothing while the withdrawal check cannot be made.
_EMPTIED_AXES = frozenset({"currency", "base_year"})
_ANSWER_PATH = "/v2/search/resolve"
_STATED_SCOPE_INTERNAL_PATH = "/internal/search/stated-scope"
_GRAPH_CODES_PATH = "/internal/graph/codes"

RENDERING_NOT_RECORDED = "rendering_not_recorded"


async def _guard_native_request(request: httpx2.Request) -> None:
    forbid_legacy_api(request.url)


class LiveApisClient:
    """Use as an async context manager, or call `aclose`."""

    def __init__(
        self,
        *,
        base_url: str,
        datasets_principal: str | None = None,
        live_refresh_principal: str | None = None,
        caller_principal: str | None = None,
        first_party: bool = False,
        auth: AuthProvider | None = None,
        transport: httpx2.AsyncBaseTransport | None = None,
        connect_timeout_s: float = 5.0,
        read_timeout_s: float = 50.0,
        max_attempts: int = 3,
        backoff_base_s: float = 1.0,
        sleep: Callable[[float], Awaitable[None]] = default_sleep,
    ) -> None:
        """`first_party` means every call is this service's, made for no visitor, as a job's are and
        those whose answer is kept for every visitor. Its `/v2` calls then have the service-token
        proof. Without it dfo-apis counts a call that names no caller against the anonymous
        allowance.

        `caller_principal` vouches for the caller a call names. `backoff_base_s` is the longest
        first wait, which doubles with each retry.
        """
        self._datasets_principal = datasets_principal
        self._live_refresh_principal = live_refresh_principal
        self._caller_principal = caller_principal
        self._first_party = first_party
        self._auth = auth
        self._max_attempts = max_attempts
        self._backoff_base_s = backoff_base_s
        self._sleep = sleep
        self._read_timeout_s = read_timeout_s
        self._client = httpx2.AsyncClient(
            base_url=base_url,
            timeout=httpx2.Timeout(connect_timeout_s, read=read_timeout_s),
            transport=transport,
            event_hooks={"request": [_guard_native_request]},
        )

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._client.aclose()

    @property
    def is_closed(self) -> bool:
        return self._client.is_closed

    @property
    def read_timeout_s(self) -> float:
        return self._read_timeout_s

    async def request(
        self,
        method: str,
        path: str,
        *,
        route: str,
        json: Any | None = None,
        params: Mapping[str, Any] | None = None,
        timeout: float | None = None,
        retry: bool = True,
        deadline: CallDeadline | None = None,
        headers: Mapping[str, str] | None = None,
        redirects: bool = False,
    ) -> httpx2.Response:
        """`deadline` bounds the whole call, its token, attempts and backoff included."""
        named = headers
        if not is_v2_path(path):
            vouched = vouched_caller_headers(self._caller_principal, path=path)
            named = {**(headers or {}), **vouched}
        left_s = None if deadline is None else max(deadline.remaining(), 0.0)
        try:
            with use_call_deadline(deadline or current_call_deadline()):
                async with asyncio.timeout(left_s):
                    return await self._send(
                        method,
                        path,
                        headers=named,
                        json=json,
                        params=params,
                        read_timeout_s=timeout,
                        attempts=self._max_attempts if retry else 1,
                        redirects=redirects,
                    )
        except TimeoutError as exc:
            raise LiveApisTransportError(detail=f"{method} {route} outlasted its call") from exc

    async def check_refresh_grant(self) -> None:
        """Check the refresh grant before admitting work.

        The saved-recipe route refuses ids that name none without a database or graph read, so a
        slow graph does not keep the process from starting.
        """
        path = RECIPE_ROUTE.format(dataset_id="none", version_id="none")
        try:
            await self.request("GET", path, route=RECIPE_ROUTE)
        except LiveApisError as exc:
            if exc.code == "version_unknown":
                return
            raise
        raise RuntimeError("The saved-recipe reader answered for ids that name no recipe")

    async def check_mounted_routes(self) -> None:
        """Each read has a wrong parameter, so a served route refuses it `request_invalid` before it
        reads the graph or the database, and one left out answers `not_found`.
        """
        reads: tuple[tuple[str, dict[str, Any]], ...] = (
            (_GRAPH_CODES_PATH, {}),
            (COMPONENT_PATH, {"page_size": 0}),
        )
        for path, params in reads:
            try:
                await self.request("GET", path, route=path, params=params)
            except LiveApisError as exc:
                if exc.code != "request_invalid":
                    logger.error("dfo-apis did not refuse GET %s as a served route does", path)
                    raise
            else:
                raise RuntimeError(f"GET {path} answered a read it should refuse")

    async def read_saved_frame(self, frame: FrameRef) -> FrameRef:
        return await read_saved_frame(self, frame)

    async def read_dataset(
        self, *, dataset_id: str, follow_redirects: bool = True
    ) -> dict[str, Any]:
        """Route 6. A dataset under a version 1 identity that no id map moves has no `definition`.
        An id the map has answers 308 to its version 2 dataset, which the call follows.
        """
        path = _DATASET_PATH.format(dataset_id=segment(dataset_id))
        response = await self._send("GET", path, redirects=follow_redirects)
        if response.status_code == httpx2.codes.PERMANENT_REDIRECT:
            canonical = redirected_dataset(
                self._client.base_url, response.headers.get("location"), dataset_id
            )
            if canonical is None:
                raise invalid(response, "dataset redirect")
            dataset_id = canonical
            path = _DATASET_PATH.format(dataset_id=canonical)
            response = await self._send("GET", path)
        if response.status_code != httpx2.codes.OK or OPS_ID.fullmatch(dataset_id):
            raise invalid(response, "dataset")
        dataset = stored_dataset(response)
        if dataset["id"] != dataset_id:
            raise invalid(response, "dataset")
        return dataset

    async def read_dataset_definition(self, *, dataset_id: str) -> dict[str, Any]:
        """Raises `response_invalid` for a dataset with no public definition."""
        definition = (await self.read_dataset(dataset_id=dataset_id)).get("definition")
        if definition is None:
            raise LiveApisError(
                status=httpx2.codes.OK,
                code=RESPONSE_INVALID,
                retryable=False,
                detail=f"{dataset_id} has no public definition",
            )
        return definition

    async def read_dataset_version(
        self, *, dataset_id: str, content_version: str
    ) -> dict[str, Any]:
        """Route 10. A redirect raises with its status: a pinned version's `cv_` in the id map
        answers 308.
        """
        path = _DATASET_VERSION_PATH.format(
            dataset_id=segment(dataset_id), content_version=segment(content_version)
        )
        response = await self._send("GET", path)
        facts = json_object(response, "dataset version")
        if text(facts.get("id")) is None or dataset_ref_id(facts.get("dataset")) is None:
            raise invalid(response, "dataset version")
        return facts

    async def import_dataset(self, *, definition: Mapping[str, Any]) -> dict[str, Any]:
        """Import the version 1 `definition` to an identity version 2 dataset, with no model call."""
        response = await self._send(
            "POST",
            _IMPORTS_PATH,
            headers=vouched_caller_headers(
                self._caller_principal, path=_IMPORTS_PATH, caller_required=True
            ),
            json={"import": dict(definition)},
        )
        dataset = json_object(response, "dataset")
        imported = dataset.get("definition")
        if (
            text(dataset.get("id")) is None
            or not isinstance(imported, dict)
            or not is_version_2(imported)
        ):
            raise invalid(response, "dataset")
        return dataset

    async def read_currency_options(self, *, dataset_id: str) -> list[dict[str, Any]]:
        """Route 7. Empty for a dataset whose figures are withdrawn. Raises `LiveApisError` with
        `withdrawal_check_failed` when that could not be checked.
        """
        return await self._read_options(dataset_id, {"axis": "currency"})

    async def read_base_year_options(
        self, *, dataset_id: str, currency: str
    ) -> list[dict[str, Any]]:
        """Route 7. `edits` is empty where route 5 refuses the year."""
        return await self._read_options(dataset_id, {"axis": "base_year", "currency": currency})

    async def read_place_options(self, *, dataset_id: str, role: str, limit: int) -> PlaceListing:
        """The places with data on `role` (route 7). `partial` says another read may list more."""
        items: list[dict[str, Any]] = []
        partial = False
        async with aclosing(self._option_pages(dataset_id, {"axis": role})) as pages:
            async for page, more in pages:
                items.extend(page["items"])
                partial = partial or page.get("partial") is True
                if len(items) > limit or not more:
                    return PlaceListing(
                        items=items[:limit], more=len(items) > limit or more, partial=partial
                    )
        return PlaceListing(items=items[:limit], more=False, partial=partial)

    async def _read_options(
        self, dataset_id: str, query: Mapping[str, str]
    ) -> list[dict[str, Any]]:
        return [
            item
            async for page, _ in self._option_pages(dataset_id, query)
            for item in page["items"]
        ]

    async def _option_pages(
        self, dataset_id: str, query: Mapping[str, str]
    ) -> AsyncGenerator[tuple[dict[str, Any], bool]]:
        """Each page of route 7, and whether another follows it.

        A repeated page token is refused, since reading on would never end. A currency or base year
        page that warns `withdrawal_check_failed` lists nothing a later read may list, so it raises
        as a failure that can pass. A role's page under that warning lists every place.
        """
        path = _DATASET_OPTIONS_PATH.format(dataset_id=segment(dataset_id))
        token: str | None = None
        seen: set[str] = set()
        while True:
            params: dict[str, Any] = {**query, "page_size": _OPTIONS_PAGE_SIZE}
            if token is not None:
                params["page_token"] = token
            response = await self._send("GET", path, params=params, redirects=True)
            if response.is_redirect:
                canonical = redirected_dataset(
                    response.request.url, response.headers.get("location"), dataset_id, options=True
                )
                if response.status_code != httpx2.codes.PERMANENT_REDIRECT or canonical is None:
                    raise invalid(response, "options redirect")
                dataset_id = canonical
                path = _DATASET_OPTIONS_PATH.format(dataset_id=canonical)
                response = await self._send("GET", path, params=params)
            page = json_object(response, "options page")
            listed = page.get("items")
            if not isinstance(listed, list) or not all(isinstance(i, dict) for i in listed):
                raise invalid(response, "options page")
            if query.get("axis") in _EMPTIED_AXES and any(
                isinstance(warning, Mapping) and warning.get("code") == WITHDRAWAL_CHECK_FAILED
                for warning in page.get("warnings") or ()
            ):
                raise LiveApisError(
                    status=response.status_code, code=WITHDRAWAL_CHECK_FAILED, retryable=True
                )
            token = text(page.get("next_page_token"))
            if token is not None:
                if token in seen:
                    raise invalid(response, "options page")
                seen.add(token)
            yield page, token is not None
            if token is None:
                return

    async def post_dataset_edit(self, *, edit: DatasetEdit) -> dict[str, Any]:
        """Route 5. An edit of scope options makes no model call on apis."""
        response = await self._send("POST", _DATASETS_PATH, json=edit.body())
        dataset = json_object(response, "dataset")
        if text(dataset.get("id")) is None:
            raise invalid(response, "dataset")
        return dataset

    async def post_dataset_whole(self, *, base: str, whole: Mapping[str, Any]) -> dict[str, Any]:
        """Route 5. `whole` is `{axis}`, or `{axis, option}` as a refusal's alternative edit names
        it.
        """
        response = await self._send(
            "POST", _DATASETS_PATH, json={"base": base, "whole": dict(whole)}
        )
        dataset = json_object(response, "dataset")
        if text(dataset.get("id")) is None or not isinstance(dataset.get("whole"), dict):
            raise invalid(response, "dataset")
        return dataset

    async def describe_dataset(self, *, dataset_id: str) -> dict[str, Any]:
        """Route 4 with a base body, which makes no model call. A base the engine cannot serve
        answers 200 with one `unsupported` part.
        """
        response = await self._send("POST", _ANSWER_PATH, json={"base": dataset_id})
        answer = json_object(response, "answer")
        if not isinstance(answer.get("parts"), list):
            raise invalid(response, "answer")
        return answer

    async def read_stated_scopes(self, *, texts: Sequence[str]) -> tuple[StatedScopeReading, ...]:
        response = await self._send(
            "POST",
            _STATED_SCOPE_INTERNAL_PATH,
            json={"texts": list(texts)},
        )
        return parse_stated_scopes(response, count=len(texts))

    async def _send(
        self,
        method: str,
        path: str,
        *,
        headers: Mapping[str, str] | None = None,
        json: Any | None = None,
        params: Mapping[str, Any] | None = None,
        read_timeout_s: float | None = None,
        attempts: int | None = None,
        redirects: bool = False,
    ) -> httpx2.Response:
        """Returns the 2xx response, or with `redirects` a redirect, unfollowed."""
        attempts = self._max_attempts if attempts is None else attempts
        v2 = is_v2_path(path)
        if v2:
            named = vouched_caller_headers(self._caller_principal, path=path)
            headers = {**named, **(headers or {})}
        headers = await self._with_auth(headers, path=path)
        attempt = 0
        while True:
            attempt += 1
            error = await self._attempt(
                method,
                path,
                headers=headers,
                json=json,
                params=params,
                read_timeout_s=read_timeout_s,
                redirects=redirects,
            )
            if isinstance(error, httpx2.Response):
                return error
            transient = isinstance(error, LiveApisTransportError) or (
                error.retryable
                and error.status is not None
                and (error.status >= 500 or error.status in TRANSIENT_STATUSES)
            )
            if not transient or attempt >= attempts:
                raise error
            pause_s = self._pause_s(error, attempt=attempt)
            if pause_s is None:
                raise error
            await self._sleep(pause_s)

    def _pause_s(self, error: LiveApisError, *, attempt: int) -> float | None:
        """`None` when the wait `error` names outlasts the backoff or the call's deadline."""
        stated_s = error.retry_after_s
        pause_s = retry_pause_s(attempt=attempt, base_s=self._backoff_base_s, stated_s=stated_s)
        deadline = current_call_deadline()
        if pause_s is None or stated_s is None or deadline is None:
            return pause_s
        return pause_s if pause_s < deadline.remaining() else None

    async def _with_auth(self, headers: Mapping[str, str] | None, *, path: str) -> dict[str, str]:
        """The hook's headers win. On a `/v2` or `/internal/` path its `Authorization` moves to
        `TOKEN_HEADER`, since `Authorization` there is the visitor's. Only a `first_party` client
        sends the service-token proof on `/v2`.
        """
        v2, internal = is_v2_path(path), path.startswith("/internal/")
        try:
            auth = dict(await self._auth()) if self._auth else {}
        except ApisAuthError as exc:
            raise LiveApisTransportError(detail=f"no dfo-apis ID token: {exc}") from exc
        if (v2 or internal) and "Authorization" in auth:
            auth.setdefault(TOKEN_HEADER, auth.pop("Authorization"))
        proof: dict[str, str] = {}
        if path == _STATED_SCOPE_INTERNAL_PATH:
            proof = first_party_headers(
                auth, principal=self._datasets_principal, setting="DATASETS_FIRST_PARTY_PRINCIPAL"
            )
        elif internal:
            proof = live_refresh_headers(auth, principal=self._live_refresh_principal)
        elif v2 and self._first_party:
            proof = service_token_headers(auth)
        return {**(headers or {}), **auth, **proof}

    async def _attempt(
        self,
        method: str,
        path: str,
        *,
        headers: Mapping[str, str],
        json: Any | None,
        params: Mapping[str, Any] | None,
        read_timeout_s: float | None,
        redirects: bool,
    ) -> httpx2.Response | LiveApisError:
        timeout = (
            self._client.timeout
            if read_timeout_s is None
            else httpx2.Timeout(**{**self._client.timeout.as_dict(), "read": read_timeout_s})
        )
        try:
            response = await self._client.request(
                method,
                path,
                headers=headers,
                json=json,
                params=params,
                timeout=timeout,
            )
        except httpx2.TransportError as exc:
            return LiveApisTransportError(detail=type(exc).__name__)
        except (httpx2.DecodingError, httpx2.TooManyRedirects) as exc:
            return LiveApisUnreadableAnswerError(detail=type(exc).__name__)
        if response.is_success or (redirects and response.has_redirect_location):
            return response
        error = error_from(response)
        setting = absent_route_group(method, path, status=error.status, code=error.code)
        if setting is None:
            return error
        absent = ApisRouteGroupAbsent(method=method, path=path, setting=setting)
        logger.error("%s", absent.detail)
        return absent


def parse_stated_scopes(response: httpx2.Response, *, count: int) -> tuple[StatedScopeReading, ...]:
    readings = json_object(response, "stated scope answer").get("readings")
    if not isinstance(readings, list) or len(readings) != count:
        raise invalid(response, "stated scope answer")
    read = [stated_scope_reading(reading) for reading in readings]
    if any(reading is None for reading in read):
        raise invalid(response, "stated scope answer")
    return tuple(reading for reading in read if reading is not None)


def live_refresh_headers(auth: Mapping[str, str], *, principal: str | None) -> dict[str, str]:
    """For apis' refresh, render and `/internal/` routes but the stated scope read."""
    return first_party_headers(auth, principal=principal, setting="LIVE_REFRESH_PRINCIPAL")


def first_party_headers(
    auth: Mapping[str, str], *, principal: str | None, setting: str
) -> dict[str, str]:
    """dfo-apis takes the token or the shared secret until it takes the token alone. Raises
    `LiveApisNotConfigured` when there is neither.
    """
    token = service_token_headers(auth)
    held = {PRINCIPAL_HEADER: principal} if principal and principal.strip() else {}
    if not token and not held:
        raise LiveApisNotConfigured(
            f"{setting} is not set and this process mints no Google ID token, "
            "so this dfo-apis call cannot be made"
        )
    return {**held, **token}
