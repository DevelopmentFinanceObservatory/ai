"""One async client for the apis routes live Studio shares use.

Native dataset, component and search readers share the client. A service with no
client of its own sends version and derive calls through `request`. Rollback adapters
under `common.apis.legacy` use the same transport.

The datasets principal (`DATASETS_FIRST_PARTY_PRINCIPAL`) grants the first-party stated
scope read. The live refresh principal (`LIVE_REFRESH_PRINCIPAL`) grants exact
references and legacy refreshes. Both are sent in `PRINCIPAL_HEADER`.
A call whose principal is unset or blank raises `LiveApisNotConfigured` before any
request is made. Neither value appears in an exception message, an attribute or a
`repr`.

Every call also carries the headers of the `auth` hook, once per call: the Cloud
Run ID token from `common.apis.auth.apis_auth_provider`, which Cloud Run IAM in
front of dfo-apis checks. A hook that raises `ApisAuthError` fails the call
with `LiveApisTransportError` before any request is made, as an unreachable
dfo-apis does.

A refusal is an RFC 9457 problem body. `LiveApisError` carries its `code` and
`constraint_id`.

A 404 from a `/v2` route whose group dfo-apis does not mount raises
`ApisRouteGroupAbsent`, code `route_group_absent`, naming the setting that mounts it
(`common.apis.errors.absent_route_group`), which no retry mends.

A call that ends in a transport failure (`httpx2.TransportError`) raises
`LiveApisTransportError`, which is retried. One whose body does not decode or whose
redirects loop raises `LiveApisUnreadableAnswerError`, code `response_invalid`, which is not.
Both carry no status.

Every call returns the same answer on a repeat, as a refresh behind single-flight does, so transport
failures and `retryable` 5xx, 408 and 429 answers are retried up to `max_attempts`,
each after a jittered backoff. A `/v2` problem that names a wait is repeated no sooner, and
not at all when the wait is longer than the backoff or than the time left in the call
(`common.http.retry_pause_s`, `common.service.call_limit.current_call_deadline`): it is
raised with the wait in `LiveApisError.retry_after_s`.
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
    rolling_definition,
    segment,
    stated_scope_reading,
    stored_dataset,
    text,
)
from common.http import default_sleep, retry_pause_s
from common.materialisation.frame_ref import FrameRef
from common.service.call_limit import CallDeadline, current_call_deadline, use_call_deadline
from common.service.caller import is_v2_path, vouched_caller_headers
from common.service.settings import readers

logger = logging.getLogger(__name__)

# apis' principal header (`principal_header`, default `x-dfo-principal`).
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

# Codes apis registers that a caller branches on.
SPEC_NOT_FOUND = "spec_not_found"
RENDERING_NOT_RECORDED = "rendering_not_recorded"
SNAPSHOT_REVOKED = "snapshot_revoked"
ARTIFACT_EXPIRED = "artifact_expired"


async def _guard_native_request(request: httpx2.Request) -> None:
    forbid_legacy_api(request.url, native=readers().native)


class LiveApisClient:
    """Typed calls to the apis routes live Studio shares use.

    Use as an async context manager, or call `aclose`.
    """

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
        """Build a client for the apis service at `base_url` (`DFO_APIS_URL`).

        Args:
            base_url: Origin of apis.
            datasets_principal: `DATASETS_FIRST_PARTY_PRINCIPAL`, for the first-party scope
                read.
            live_refresh_principal: `LIVE_REFRESH_PRINCIPAL`, for refreshes.
            caller_principal: `DFO_CALLER_PRINCIPAL`, which vouches for the caller a call
                names.
            first_party: Whether every call is this service's own, made for no visitor, as a
                job's are and those whose answer is kept for every visitor. Its `/v2` calls
                then carry the service-token proof, which dfo-apis counts against the
                first-party allowance. Without it dfo-apis counts a `/v2` call that names no
                caller against the anonymous allowance.
            auth: Async credential hook, called once per call. Adds nothing by default.
            transport: An `httpx2` transport, `httpx2.MockTransport` in tests.
            connect_timeout_s: Connection deadline of each attempt.
            read_timeout_s: Read deadline of each attempt.
            max_attempts: Attempts of one call, retries included.
            backoff_base_s: The first retry waits up to this long, each later one twice as long.
            sleep: Backoff sleep, replaced in tests.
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
        """Release the connection pool."""
        await self._client.aclose()

    @property
    def is_closed(self) -> bool:
        """Whether `aclose` has released the connection pool, after which a call raises."""
        return self._client.is_closed

    @property
    def read_timeout_s(self) -> float:
        """The read timeout of a call that passes no `timeout` (`request`)."""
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
        """One call as `common.apis.versions.ApisSender` sends it, with the headers that name
        the current caller to dfo-apis (`vouched_caller_headers`), which `_send` adds on a
        `/v2` path. `deadline` bounds the whole
        call, its token, attempts and backoff included.

        Raises:
            LiveApisError: dfo-apis refused the call.
            LiveApisTransportError: No answer arrived by `deadline`.
        """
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

    # Refresh and render routes, called with the live-refresh principal.

    async def check_refresh_grant(self) -> None:
        """Check the refresh grant before admitting work. The saved-recipe route checks the
        grant, then answers `version_unknown` for ids it can tell are none without a database
        or graph read, so a slow or unreachable graph does not keep the process from starting.

        Raises:
            LiveApisError: dfo-apis refused the principal, or gave no answer.
            RuntimeError: The route found a recipe under ids that name none.
        """
        path = RECIPE_ROUTE.format(dataset_id="none", version_id="none")
        try:
            await self.request("GET", path, route=RECIPE_ROUTE, headers=self._live_headers())
        except LiveApisError as exc:
            if exc.code == "version_unknown":
                return
            raise
        raise RuntimeError("The saved-recipe reader answered for ids that name no recipe")

    async def check_mounted_routes(self) -> None:
        """Check that dfo-apis serves its graph and component routes, two groups it can leave
        out. Each read misses or misstates a parameter, so a served route refuses it
        `request_invalid` before it reads the graph or the database, and one left out answers
        `not_found`.

        Raises:
            LiveApisError: A route is not served, refused the principal, or gave no answer.
            RuntimeError: A route answered a read it should refuse.
        """
        reads: tuple[tuple[str, dict[str, Any], dict[str, str]], ...] = (
            (_GRAPH_CODES_PATH, {}, self._live_headers()),
            (COMPONENT_PATH, {"page_size": 0}, {}),
        )
        for path, params, headers in reads:
            try:
                await self.request("GET", path, route=path, params=params, headers=headers)
            except LiveApisError as exc:
                if exc.code != "request_invalid":
                    logger.error("dfo-apis did not refuse GET %s as a served route does", path)
                    raise
            else:
                raise RuntimeError(f"GET {path} answered a read it should refuse")

    async def read_saved_frame(self, frame: FrameRef) -> FrameRef:
        """Resolve a saved frame through the refresh-granted exact-reference route."""
        return await read_saved_frame(self, frame, headers=self._live_headers())

    # No credential.

    async def read_dataset(
        self, *, dataset_id: str, follow_redirects: bool = True
    ) -> dict[str, Any]:
        """The dataset `dataset_id`, read from its `/v2` route (`GET /v2/datasets/{id}`,
        route 6), with its `definition`: a base definition or a derived one, each stating
        `"identity_version": 2`. A dataset registered under a version 1 identity that no id
        map moves has none. An identity version 1 id the id map holds answers 308
        to its version 2 dataset, which the call follows. A bare `ops_` id must redirect
        to a canonical `spec_` id. The route reads the stored dataset alone, so the call
        starts no work on apis.

        Raises:
            LiveApisError: apis refused the call, `dataset_unknown`, `not_found` or
                `dataset_not_carried_over` for an id it holds no dataset under included,
                or answered a body outside the contract (`response_invalid`).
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

    async def read_rolling_definition(self, *, dataset_id: str) -> dict[str, Any] | None:
        """Read a rolling definition, recognising a registered base with no public definition.

        A base registered under a v1 identity has no public definition. The separate
        reader keeps the stricter definition contract used by other consumers.
        """
        path = _DATASET_PATH.format(dataset_id=segment(dataset_id))
        response = await self._send("GET", path, follow_redirects=True)
        return rolling_definition(response)

    async def read_dataset_definition(self, *, dataset_id: str) -> dict[str, Any]:
        """The stored definition of the dataset `dataset_id`. Raises as `read_dataset` does,
        and `response_invalid` for a dataset with no public definition."""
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
        """The facts of the `/v2` dataset version `content_version` of `dataset_id`
        (`GET /v2/datasets/{id}/versions/{cv}`, route 10), which name the version by its
        `id` and its dataset by the `id` of its `dataset` reference (`dataset_ref_id`). A
        redirect raises with its status: a `cv_` the id map has as a pinned version's
        answers 308. The route reads the stored version alone, so the call starts no work
        on apis.

        Raises:
            LiveApisError: apis refused the call, `version_unknown` for a pair it holds
                no version under included, answered a redirect, or answered a body outside
                the contract (`response_invalid`).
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
        """The identity version 2 dataset dfo-apis imports the identity version 1
        `definition` to, posted to the first-party `/internal/datasets/imports` as
        `{"import": definition}` with the refresh principal, which answers the dataset with its `id` and its `definition`, stating `"identity_version": 2`:
        200 for a version 1 id its id map holds, and for one already imported, else 201.
        The import runs dfo-apis' cutover importer and makes no model call.

        Raises:
            LiveApisNotConfigured: the client holds no live refresh principal.
            LiveApisError: apis refused the import, a 422 `no_family`, `placement_error`,
                `pinned_variable` or `merge_unverified` for a definition its importer
                holds included, or answered a body outside the contract
                (`response_invalid`).
        """
        response = await self._send(
            "POST",
            _IMPORTS_PATH,
            headers={
                **vouched_caller_headers(
                    self._caller_principal, path=_IMPORTS_PATH, caller_required=True
                ),
                **self._live_headers(),
            },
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
        """Each currency dfo-apis' unit conversion converts the dataset `dataset_id` to,
        read from `/v2` route 7 (`GET /v2/datasets/{id}/options?axis=currency`), every
        page of it: each item is `{kind, id, label}`, of kind `currency`, the ISO 4217
        code and its plural noun, with `roles` naming the roles whose one bound entity
        has it as national currency, `current` and `constant`, its conversion at each price basis
        (`coverage`, at constant prices `base_years`, a list of `{from, to}` spans, and
        `base_year`), where it converts, and `edits`, each `{label, change, prices, edit}`,
        `edit` the route 5 body stating that price basis. Empty for a dataset whose figures are
        withdrawn.
        An identity version 1 id the id map holds answers 308 to its version 2 dataset,
        which the call follows.

        Raises:
            LiveApisError: apis refused the call, `not_found` for a derived dataset
                included, could not check whether the figures were withdrawn
                (`withdrawal_check_failed`), or answered a body outside the contract
                (`response_invalid`): a page with no `items` list or an item that is no
                object.
        """
        return await self._read_options(dataset_id, {"axis": "currency"})

    async def read_base_year_options(
        self, *, dataset_id: str, currency: str
    ) -> list[dict[str, Any]]:
        """Each base year a constant-price request for the dataset `dataset_id` in
        `currency` converts at, read from `/v2` route 7
        (`GET /v2/datasets/{id}/options?axis=base_year&currency=`), every page of it: each
        item is `{kind, id, label}`, of kind `base_year`, its id and label the year,
        with `edits`, holding the route 5 edit stating constant prices in `currency` at
        that base year, empty where route 5 refuses it, and `active`, true on the base year of the unit in force. An identity
        version 1 id the id map has answers 308 to its version 2 dataset, which the call
        follows.

        Raises:
            LiveApisError: apis refused the call, `request_invalid` for a currency the
                dataset does not convert to included, could not check whether the figures
                were withdrawn (`withdrawal_check_failed`), or answered a body outside the
                contract (`response_invalid`).
        """
        return await self._read_options(dataset_id, {"axis": "base_year", "currency": currency})

    async def read_place_options(self, *, dataset_id: str, role: str, limit: int) -> PlaceListing:
        """The places the dataset `dataset_id` can bind on `role` (`provider`, `recipient`
        or `place`), read from `/v2` route 7 (`GET /v2/datasets/{id}/options?axis=`) page
        by page until `limit` are read, whether more were listed, and whether a page read
        was `partial`, which another read may list in full. Each item is
        `{kind, id, label}`, of kind `entity`, the node and its label, with `coverage` (`from`, `to`) over the
        dataset's window and `edits`, whose `set` entry holds the route 5 `edit` that
        picks it with the dataset as base;
        route 7 lists only places with data there. A version 1 id the id map holds
        answers 308 to its version 2 dataset, which the call follows.

        Raises:
            LiveApisError: apis refused the call, `request_invalid` for a role the
                dataset does not take and `not_found` for a derived dataset included,
                or answered a body outside the contract (`response_invalid`).
        """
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
        """Every item of route 7 for `dataset_id` asked with `query`, page by page."""
        return [
            item
            async for page, _ in self._option_pages(dataset_id, query)
            for item in page["items"]
        ]

    async def _option_pages(
        self, dataset_id: str, query: Mapping[str, str]
    ) -> AsyncGenerator[tuple[dict[str, Any], bool]]:
        """Each page of route 7 for `dataset_id` asked with `query`, in order, with
        whether another follows it. A page naming a page token an earlier page named is
        outside the contract, since reading on would ask for the same pages without end.
        A currency or base year page that warns `withdrawal_check_failed` lists nothing a
        later read may list, so it raises as a failure that can pass. A role's page under
        that warning lists every place, and one that warns `observations_withdrawn` lists
        what there is."""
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
        """The dataset `edit` stores, posted to `/v2` route 5 (`POST /v2/datasets`) as
        `DatasetEdit.body` writes it, which answers the dataset with its `id`: 201 when
        stored now, 200 when already stored. A route 4 answer's ready edit
        (`{base, options}` or `{base, set, clear}`) is validated into a `DatasetEdit`
        before it is posted. An edit of scope options makes no model call on apis.

        Raises:
            LiveApisError: apis refused the edit, `requested_option_unavailable` or
                `conflicting_requested_options` for options it cannot apply included,
                or answered a body outside the contract (`response_invalid`).
        """
        response = await self._send("POST", _DATASETS_PATH, json=edit.body())
        dataset = json_object(response, "dataset")
        if text(dataset.get("id")) is None:
            raise invalid(response, "dataset")
        return dataset

    async def post_dataset_whole(self, *, base: str, whole: Mapping[str, Any]) -> dict[str, Any]:
        """The dataset counting the whole of the dataset `base` on one axis, posted to
        `/v2` route 5 (`POST /v2/datasets`) as `{"base": base, "whole": whole}` and
        nothing else, which answers the dataset with its `id` and the `whole` it
        minted (`axis`, `kind`, `option`, and `rebind` where another side moved): 201
        when stored now, 200 when already stored. `whole` is `{axis}`, or
        `{axis, option}` as a refusal's alternative edit names it. Plans call the axis of
        the streams a figure counts `provider`, and route 5 calls it `flow_scope`: the
        answer and a refusal's alternatives name it as plans do. It makes no model call
        on apis.

        Raises:
            LiveApisError: apis refused the whole, a 422 `requested_option_unavailable`
                or `conflicting_requested_options` with its `cause` and the edits it
                offers in its place (`alternatives`) included, or answered a body
                outside the contract (`response_invalid`): one with no `id` or no
                `whole`.
        """
        sent = _with_axis(whole, _WIRE_AXES)
        try:
            response = await self._send("POST", _DATASETS_PATH, json={"base": base, "whole": sent})
        except LiveApisError as exc:
            exc.alternatives = tuple(_plan_alternative(each) for each in exc.alternatives)
            raise
        dataset = json_object(response, "dataset")
        minted = dataset.get("whole")
        if text(dataset.get("id")) is None or not isinstance(minted, dict):
            raise invalid(response, "dataset")
        return {**dataset, "whole": _with_axis(minted, _PLAN_AXES)}

    async def describe_dataset(self, *, dataset_id: str) -> dict[str, Any]:
        """The one-part answer describing the dataset `dataset_id`, read from `/v2`
        route 4 with a base body (`POST /v2/search/resolve`, `{"base": dataset_id}`),
        which makes no model call. A base the engine cannot serve answers 200 with
        one `unsupported` part.

        Raises:
            LiveApisError: apis refused the call, `dataset_unknown` for an id it holds no
                dataset under included, or answered a body outside the contract
                (`response_invalid`): one holding no `parts` list.
        """
        response = await self._send("POST", _ANSWER_PATH, json={"base": dataset_id})
        answer = json_object(response, "answer")
        if not isinstance(answer.get("parts"), list):
            raise invalid(response, "answer")
        return answer

    async def read_stated_scopes(self, *, texts: Sequence[str]) -> tuple[StatedScopeReading, ...]:
        """Read the scope each text states using Search's publish-granted internal route."""
        response = await self._send(
            "POST",
            _STATED_SCOPE_INTERNAL_PATH,
            headers=self._datasets_headers(),
            json={"texts": list(texts)},
        )
        return parse_stated_scopes(response, count=len(texts))

    # Wire.

    def _datasets_headers(self) -> dict[str, str]:
        return _principal_headers(self._datasets_principal, "DATASETS_FIRST_PARTY_PRINCIPAL")

    def _live_headers(self) -> dict[str, str]:
        return live_refresh_headers(self._live_refresh_principal)

    async def _send(
        self,
        method: str,
        path: str,
        *,
        headers: Mapping[str, str] | None = None,
        json: Any | None = None,
        params: Mapping[str, Any] | None = None,
        follow_redirects: bool = False,
        read_timeout_s: float | None = None,
        attempts: int | None = None,
        redirects: bool = False,
    ) -> httpx2.Response:
        """Issue one call, retrying a transport failure, a `retryable` 5xx, or a
        `retryable` 408 or 429 (`TRANSIENT_STATUSES`), each after a jittered backoff
        and no sooner than the wait the answer names (`_pause_s`), up to `attempts`, else
        `max_attempts`. `read_timeout_s` bounds each attempt's read in place of the client's.
        A `/v2` call names the caller it serves (`vouched_caller_headers`), whose allowance
        dfo-apis counts it against.

        Returns the 2xx response, or with `redirects` a redirect, unfollowed.
        """
        attempts = self._max_attempts if attempts is None else attempts
        v2 = is_v2_path(path)
        if v2:
            named = vouched_caller_headers(self._caller_principal, path=path)
            headers = {**named, **(headers or {})}
        headers = await self._with_auth(
            headers,
            v2=v2,
            internal=path.startswith("/internal/"),
        )
        attempt = 0
        while True:
            attempt += 1
            error = await self._attempt(
                method,
                path,
                headers=headers,
                json=json,
                params=params,
                follow_redirects=follow_redirects,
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
        """The wait before the repeat after `attempt` failed with `error`, or `None` when
        the wait `error` names outlasts the backoff or the call's deadline."""
        stated_s = error.retry_after_s
        pause_s = retry_pause_s(attempt=attempt, base_s=self._backoff_base_s, stated_s=stated_s)
        deadline = current_call_deadline()
        if pause_s is None or stated_s is None or deadline is None:
            return pause_s
        return pause_s if pause_s < deadline.remaining() else None

    async def _with_auth(
        self, headers: Mapping[str, str] | None, *, v2: bool = False, internal: bool = False
    ) -> dict[str, str]:
        """`headers` plus the auth hook's, minted after the principal check has passed.

        The auth hook's headers win over a header of the same name in `headers`. On a `v2`
        or `internal` path the hook's `Authorization` moves to `TOKEN_HEADER`, since
        `Authorization` there is the visitor's. A call with a principal carries the
        service-token proof, except on a `v2` path, where only a `first_party` client's does.

        Raises:
            LiveApisTransportError: the hook could not mint a token.
        """
        try:
            auth = dict(await self._auth()) if self._auth else {}
        except ApisAuthError as exc:
            raise LiveApisTransportError(detail=f"no dfo-apis ID token: {exc}") from exc
        if (v2 or internal) and "Authorization" in auth:
            auth.setdefault(TOKEN_HEADER, auth.pop("Authorization"))
        principal = headers is not None and PRINCIPAL_HEADER in headers
        proven = self._first_party if v2 else principal
        proof = service_token_headers(auth) if proven else {}
        return {**(headers or {}), **auth, **proof}

    async def _attempt(
        self,
        method: str,
        path: str,
        *,
        headers: Mapping[str, str],
        json: Any | None,
        params: Mapping[str, Any] | None,
        follow_redirects: bool,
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
                follow_redirects=follow_redirects,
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
    """Read the ordered scope answers, one for each submitted text."""
    readings = json_object(response, "stated scope answer").get("readings")
    if not isinstance(readings, list) or len(readings) != count:
        raise invalid(response, "stated scope answer")
    read = [stated_scope_reading(reading) for reading in readings]
    if any(reading is None for reading in read):
        raise invalid(response, "stated scope answer")
    return tuple(reading for reading in read if reading is not None)


_WIRE_AXES = {"provider": "flow_scope"}
_PLAN_AXES = {"flow_scope": "provider"}


def _with_axis(whole: Mapping[str, Any], names: Mapping[str, str]) -> dict[str, Any]:
    """`whole` with its `axis` by its name in `names`, where that has one."""
    axis = whole.get("axis")
    return {**whole, "axis": names.get(axis, axis)} if isinstance(axis, str) else dict(whole)


def _plan_alternative(alternative: Mapping[str, Any]) -> dict[str, Any]:
    """`alternative`, an edit a refused whole offers, with its axis named as plans name it."""
    edit = alternative.get("edit")
    if not isinstance(edit, Mapping) or not isinstance(whole := edit.get("whole"), Mapping):
        return dict(alternative)
    return {**alternative, "edit": {**edit, "whole": _with_axis(whole, _PLAN_AXES)}}


def live_refresh_headers(principal: str | None) -> dict[str, str]:
    """The headers presenting `principal`, `LIVE_REFRESH_PRINCIPAL`, as the Datasets
    principal proof apis' refresh, render and `/internal/` routes take.

    Raises:
        LiveApisNotConfigured: `principal` is unset or blank, so nothing can be sent.
    """
    return _principal_headers(principal, "LIVE_REFRESH_PRINCIPAL")


def _principal_headers(principal: str | None, setting: str) -> dict[str, str]:
    if principal is None or not principal.strip():
        raise LiveApisNotConfigured(f"{setting} is not set, so this dfo-apis call cannot be made")
    return {PRINCIPAL_HEADER: principal}
