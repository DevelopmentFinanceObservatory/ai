"""One async client for the apis routes live Studio shares use.

Four consumers share it: the harness refresh endpoint and replayer,
presentation-mcp's rebuild of a lost summed or cut frame, the planner's read of
the provider scope the user's words state (`read_stated_scopes`), and the harness's
reads of a dataset version's definition its own store misses
(`read_version_definition`) and of a `/v2` dataset's stored definition
(`read_dataset_definition`), the planner's and plan card's scope switches, which
post an answer's ready edit (`post_dataset_edit`) and describe the dataset it stores
(`describe_dataset`), and the planner's declared wholes (`post_dataset_whole`). A service
with no client of its own sends the version and derive routes through `request`
(`common.apis.versions`, `common.apis.derive`). Each call is one apis route and returns a small typed result or
raises `LiveApisError`.

Two credentials, sent in apis' principal header (`PRINCIPAL_HEADER`):

- `datasets_principal` (`DATASETS_FIRST_PARTY_PRINCIPAL`, the publish door's own)
  on the recipe routes: `read_recipe`, `find_replay`, and on
  `read_stated_scopes` when it is called `first_party`.
- `live_refresh_principal` (`LIVE_REFRESH_PRINCIPAL`) on `refresh_frame`,
  `render` and `stream_render_data`, and on `read_component` of a native component,
  which reads the first-party component drawing.

`read_component` of a legacy card, `read_version_definition`, `read_dataset_definition`,
`post_dataset_edit`, `post_dataset_whole`, `describe_dataset`, `list_versions`, `read_rendering_name`, `analysis_execution_identity`,
`read_stated_scopes` (unless `first_party`) and `read_search_doors` need neither.
A call whose principal is unset or blank raises `LiveApisNotConfigured` before any
request is made. Neither value appears in an exception message, an attribute or a
`repr`.

Every call also carries the headers of the `auth` hook, once per call: the Cloud
Run ID token from `common.apis.auth.apis_auth_provider`, which Cloud Run IAM in
front of dfo-apis checks. A hook that raises `ApisAuthError` fails the call
with `LiveApisTransportError` before any request is made, as an unreachable
dfo-apis does.

Every wire path and body is built in this module, in the `_*_PATH` constants and
the method that uses each. A refusal is an RFC 9457 problem body; `LiveApisError`
carries its `code` and `constraint_id`.

A 404 from a `/v2` route whose group dfo-apis does not mount raises
`ApisRouteGroupAbsent`, code `route_group_absent`, naming the setting that mounts it
(`common.apis.errors.absent_route_group`), which no retry mends.

A call that ends in a transport failure (`httpx2.TransportError`) raises
`LiveApisTransportError`, which is retried. One whose body does not decode or whose
redirects loop raises `LiveApisUnreadableAnswerError`, code `response_invalid`, which is not.
Both carry no status.

Every call returns the same answer on a repeat (a PUT of the same recipe, a
refresh behind single-flight, a render that appends no revision), so transport
failures and `retryable` 5xx, 408 and 429 answers are retried up to `max_attempts`,
each after a jittered backoff. A `/v2` problem that names a wait is repeated no sooner, and
not at all when the wait is longer than the backoff or than the time left in the call
(`common.http.retry_pause_s`, `common.service.call_limit.current_call_deadline`): it is
raised with the wait in `LiveApisError.retry_after_s`.
`stream_render_data` sends one attempt, since a body already begun cannot be resent.

`analysis_execution_identity` reads apis' capabilities document and keeps its answer
for the `max-age` the document's `Cache-Control` names (300 seconds as apis serves it),
so a new apis deployment's identity is read within that long of its first answer.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping, Sequence
from contextlib import aclosing, asynccontextmanager
from typing import Any, Self

import httpx2

from common.apis.auth import TOKEN_HEADER, ApisAuthError, AuthProvider, service_token_headers
from common.apis.components import (
    COMPONENT_ID,
    COMPONENT_PATH,
    chart_projection,
    component_frame,
)
from common.apis.edit import DatasetEdit
from common.apis.errors import (
    WITHDRAWAL_CHECK_FAILED,
    ApisRouteGroupAbsent,
    LiveApisError,
    LiveApisNotConfigured,
    LiveApisTransportError,
    LiveApisUnreadableAnswerError,
    absent_route_group,
)
from common.apis.identity_view import is_version_2
from common.apis.models import (
    ComponentRead,
    Current,
    DatasetVersion,
    FramePair,
    Moved,
    Pending,
    PlaceListing,
    RefreshResult,
    RenderDataStream,
    RenderingName,
    StatedScopeReading,
)
from common.apis.parsers import (
    TRANSIENT_STATUSES,
    dataset_ref_id,
    error_from,
    frame_pair,
    invalid,
    json_object,
    rendering_name,
    required_frame,
    segment,
    stated_scope_reading,
    text,
    versions_page,
)
from common.http import default_sleep, retry_pause_s
from common.service.call_limit import CallDeadline, current_call_deadline, use_call_deadline
from common.service.caller import vouched_caller_headers

logger = logging.getLogger(__name__)

# apis' principal header (`principal_header`, default `x-dfo-principal`).
PRINCIPAL_HEADER = "x-dfo-principal"

_RECIPE_PATH = "/api/datasets/frames/{spec_id}/{content_version}/recipe"
_REPLAY_PATH = "/api/datasets/recipes/replays/{replay_key}"
_VERSION_DEFINITION_PATH = "/api/datasets/{spec_id}/{content_version}/definition"
_VERSIONS_PATH = "/api/datasets/{spec_id}/versions"
_DATASET_PATH = "/v2/datasets/{dataset_id}"
_DATASETS_PATH = "/v2/datasets"
_DATASET_OPTIONS_PATH = "/v2/datasets/{dataset_id}/options"
_DATASET_VERSION_PATH = "/v2/datasets/{dataset_id}/versions/{content_version}"
# The most options route 7 lists a page.
_OPTIONS_PAGE_SIZE = 500
# The route 7 axes that list nothing while the withdrawal check cannot be made.
_EMPTIED_AXES = frozenset({"currency", "base_year"})
_ANSWER_PATH = "/v2/search/resolve"
_RENDERING_NAME_PATH = "/api/datasets/{spec_id}/renderings/{frame_version}"
_REFRESH_PATH = "/api/datasets/frames/refresh"
_COMPONENT_PATH = "/api/presentation/components/{component_id}"
_COMPONENT_DRAWING_PATH = "/internal/presentation/components/{component_id}/drawing"
_RENDER_PATH = "/api/presentation/components/{component_id}/revisions/{revision}/render"
_RENDER_DATA_PATH = f"{_RENDER_PATH}/data"
_CAPABILITIES_PATH = "/api/datasets/capabilities"
_STATED_SCOPE_PATH = "/api/search/stated-scope"
_STATED_SCOPE_FIRST_PARTY_PATH = "/api/search/stated-scope-read"
_SEARCH_CAPABILITIES_PATH = "/api/search/capabilities"

# The capabilities field naming the engine apis' analysis runner computes with.
_EXECUTION_IDENTITY_FIELD = "analysis_execution_identity"
_MAX_AGE = re.compile(r"(?:^|,)\s*max-age\s*=\s*(\d+)\s*(?:,|$)", re.IGNORECASE)

# Codes apis registers that a caller branches on.
RECIPE_NOT_FOUND = "recipe_not_found"
SPEC_NOT_FOUND = "spec_not_found"
RENDERING_NOT_RECORDED = "rendering_not_recorded"
SNAPSHOT_NOT_FOUND = "snapshot_not_found"
SNAPSHOT_REVOKED = "snapshot_revoked"
ARTIFACT_EXPIRED = "artifact_expired"

# The most pages `list_versions` reads for one dataset: 100,000 versions at apis'
# default page of 100. A walk past it is a server fault, refused as outside the contract.
VERSIONS_MAX_PAGES = 1_000

type RecipeBody = Mapping[str, Any]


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
        native_components: bool = False,
        caller_principal: str | None = None,
        auth: AuthProvider | None = None,
        transport: httpx2.AsyncBaseTransport | None = None,
        connect_timeout_s: float = 5.0,
        read_timeout_s: float = 50.0,
        max_attempts: int = 3,
        backoff_base_s: float = 1.0,
        sleep: Callable[[float], Awaitable[None]] = default_sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Build a client for the apis service at `base_url` (`DFO_APIS_URL`).

        Args:
            base_url: Origin of apis.
            datasets_principal: `DATASETS_FIRST_PARTY_PRINCIPAL`, for the recipe routes.
            live_refresh_principal: `LIVE_REFRESH_PRINCIPAL`, for refresh and render.
            auth: Async credential hook, called once per call. Adds nothing by default.
            transport: An `httpx2` transport, `httpx2.MockTransport` in tests.
            connect_timeout_s: Connection deadline of each attempt.
            read_timeout_s: Read deadline of each attempt.
            max_attempts: Attempts of one call, retries included.
            backoff_base_s: The first retry waits up to this long, each later one twice as long.
            sleep: Backoff sleep, replaced in tests.
            clock: Monotonic seconds, which time the capabilities answer's `max-age`.
        """
        self._datasets_principal = datasets_principal
        self._live_refresh_principal = live_refresh_principal
        self.native_components = native_components
        self._caller_principal = caller_principal
        self._auth = auth
        self._max_attempts = max_attempts
        self._backoff_base_s = backoff_base_s
        self._sleep = sleep
        self._clock = clock
        # The last capabilities answer's execution identity and when it goes stale.
        self._execution_identity: dict[str, str] | None = None
        self._execution_identity_expires = float("-inf")
        self._capabilities_read = asyncio.Lock()
        self._read_timeout_s = read_timeout_s
        self._client = httpx2.AsyncClient(
            base_url=base_url,
            timeout=httpx2.Timeout(connect_timeout_s, read=read_timeout_s),
            transport=transport,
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
        the current caller to dfo-apis (`vouched_caller_headers`). `deadline` bounds the whole
        call, its token, attempts and backoff included.

        Raises:
            LiveApisError: dfo-apis refused the call.
            LiveApisTransportError: No answer arrived by `deadline`.
        """
        named = {**(headers or {}), **vouched_caller_headers(self._caller_principal, path=path)}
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

    # Recipe routes, called with the publish principal.

    async def read_recipe(self, *, spec_id: str, content_version: str) -> RecipeBody | None:
        """The frame's recipe as stored, or `None` on `recipe_not_found`."""
        try:
            response = await self._send(
                "GET",
                _RECIPE_PATH.format(
                    spec_id=segment(spec_id), content_version=segment(content_version)
                ),
                headers=self._datasets_headers(),
            )
        except LiveApisError as exc:
            if exc.code == RECIPE_NOT_FOUND:
                return None
            raise
        return json_object(response, "recipe")

    async def find_replay(self, *, replay_key: str) -> FramePair | None:
        """The frame stored under `replay_key`, or `None` on `recipe_not_found`."""
        try:
            response = await self._send(
                "GET",
                _REPLAY_PATH.format(replay_key=segment(replay_key)),
                headers=self._datasets_headers(),
            )
        except LiveApisError as exc:
            if exc.code == RECIPE_NOT_FOUND:
                return None
            raise
        return required_frame(response, json_object(response, "replay answer"), "replay answer")

    # Refresh and render routes, called with the live-refresh principal.

    async def refresh_frame(self, *, spec_id: str, content_version: str) -> RefreshResult:
        """Whether the dataset frame named is current, and if not, what is.

        Raises:
            LiveApisError: `frame_not_refreshable` for a derived frame,
                `rendering_not_recorded` for a collapsed frame with no recorded groupby,
                `refresh_not_permitted` for a rejected principal, and
                `snapshot_not_found` or `spec_not_found` for an unknown frame.
        """
        response = await self._send(
            "POST",
            _REFRESH_PATH,
            headers=self._live_headers(),
            json={"spec_id": spec_id, "content_version": content_version},
        )
        body = json_object(response, "refresh answer")
        match body.get("status"):
            case "current":
                return Current(required_frame(response, body.get("frame"), "refresh answer"))
            case "moved":
                return Moved(required_frame(response, body.get("frame"), "refresh answer"))
            case "pending":
                operation_id = text(body.get("operation_id"))
                retry_after = _number(body.get("retry_after_s"))
                if operation_id is None or retry_after is None:
                    raise invalid(response, "refresh answer")
                return Pending(operation_id=operation_id, retry_after_s=retry_after)
        raise invalid(response, "refresh answer")

    async def render(self, *, component_id: str, revision: int, frame: FramePair) -> dict[str, Any]:
        """The component revision drawn on `frame`, as apis answers it.

        Raises:
            LiveApisError: `render_target_mismatch` when `frame` is not an
                acceptable target for the revision, `refresh_not_permitted` for a
                rejected principal.
        """
        if self.native_components and COMPONENT_ID.fullmatch(component_id):
            component = await self._read_native_component(component_id, revision=revision)
            if component.frame_ref != frame:
                raise LiveApisError(
                    status=409,
                    code="render_target_mismatch",
                    retryable=False,
                    detail="This component revision does not draw the requested version.",
                )
            return component_render(component)
        response = await self._send(
            "POST",
            _RENDER_PATH.format(component_id=segment(component_id), revision=revision),
            headers=self._live_headers(),
            json={"frame": frame.as_json()},
        )
        return json_object(response, "render answer")

    @asynccontextmanager
    async def stream_render_data(
        self,
        *,
        component_id: str,
        revision: int,
        frame: FramePair,
        format: str | None = None,
        bundle: bool | None = None,
    ) -> AsyncGenerator[RenderDataStream]:
        """The revision's data export drawn on `frame`, as an open byte stream.

        `format` and `bundle` go to apis when set, which validates them.

        Raises:
            LiveApisError: on a refusal, raised on entering the block.
            LiveApisTransportError: on a transport failure, including one that cuts
                the body short.
        """
        headers = await self._with_auth(self._live_headers())
        params: dict[str, str] = frame.as_json()
        if format is not None:
            params["format"] = format
        if bundle is not None:
            params["bundle"] = "true" if bundle else "false"
        path = _RENDER_DATA_PATH.format(component_id=segment(component_id), revision=revision)
        try:
            async with self._client.stream("GET", path, params=params, headers=headers) as response:
                if not response.is_success:
                    await response.aread()
                    raise error_from(response)
                length = response.headers.get("content-length", "")
                yield RenderDataStream(
                    content_type=response.headers.get("content-type"),
                    content_disposition=response.headers.get("content-disposition"),
                    content_length=int(length) if length.isdigit() else None,
                    chunks=response.aiter_bytes(),
                )
        except httpx2.TransportError as exc:
            raise LiveApisTransportError(detail=type(exc).__name__) from exc
        except (httpx2.DecodingError, httpx2.TooManyRedirects) as exc:
            raise LiveApisUnreadableAnswerError(detail=type(exc).__name__) from exc

    # No credential.

    async def read_version_definition(
        self, *, spec_id: str, content_version: str
    ) -> dict[str, Any]:
        """The definition a stored dataset version was minted under, read from the
        version's own route (`GET /api/datasets/{spec_id}/{content_version}/definition`),
        which answers `{schema_version, spec_id, content_version, definition}` and returns
        the `definition`: `{schema_version, spec_id, identity}`, its `spec_id` the id the
        version was minted under. The route reads the stored version alone, so the call
        starts no work on apis and lists no artifact.

        Raises:
            LiveApisError: apis refused the call, `snapshot_not_found` or `spec_not_found`
                for a version it does not hold and `snapshot_revoked` for one taken down
                included, or answered a body outside the contract (`response_invalid`).
        """
        path = _VERSION_DEFINITION_PATH.format(
            spec_id=segment(spec_id), content_version=segment(content_version)
        )
        response = await self._send("GET", path)
        definition = json_object(response, "version definition").get("definition")
        if not isinstance(definition, dict) or not isinstance(definition.get("identity"), dict):
            raise invalid(response, "version definition")
        return definition

    async def read_dataset_definition(self, *, dataset_id: str) -> dict[str, Any]:
        """The stored definition of the dataset `dataset_id`, read from its `/v2` route
        (`GET /v2/datasets/{id}`, route 6), which answers the dataset with its
        `definition`: a base definition or a derived one, each stating
        `"identity_version": 2`. An identity version 1 id the id map holds answers 308
        to its version 2 dataset, which the call follows. The route reads the stored
        dataset alone, so the call starts no work on apis.

        Raises:
            LiveApisError: apis refused the call, `dataset_unknown`, `not_found` or
                `dataset_not_carried_over` for an id it holds no dataset under included,
                or answered a body outside the contract (`response_invalid`).
        """
        path = _DATASET_PATH.format(dataset_id=segment(dataset_id))
        response = await self._send("GET", path, follow_redirects=True)
        definition = json_object(response, "dataset").get("definition")
        if not isinstance(definition, dict) or not is_version_2(definition):
            raise invalid(response, "dataset")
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
            LiveApisError: apis refused the call, `not_found` for a pair it holds no
                version under included, answered a redirect, or answered a body outside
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
        `definition` to, posted to `/v2` route 5 as `{"import": definition}`, which answers
        the dataset with its `id` and its `definition`, stating `"identity_version": 2`:
        200 for a version 1 id its id map holds, and for one already imported, else 201.
        The import runs dfo-apis' cutover importer and makes no model call.

        Raises:
            LiveApisError: apis refused the import, a 422 `no_family`, `placement_error`,
                `pinned_variable` or `merge_unverified` for a definition its importer
                holds included, or answered a body outside the contract
                (`response_invalid`).
        """
        response = await self._send("POST", _DATASETS_PATH, json={"import": dict(definition)})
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
        has it as national currency, and `current` and `constant`, its conversion at each price basis
        (`coverage`, at constant prices `base_years` and `base_year`, and the `edit`
        stating it), where it converts. Empty for a dataset whose figures are withdrawn.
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
        with `edit`, the route 5 edit stating constant prices in `currency` at that base
        year, absent where route 5 refuses it, and `active`, true on the base year of the unit in force. An identity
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
        dataset's window and the route 5 `edit` that picks it with the dataset as base;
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
            response = await self._send("GET", path, params=params, follow_redirects=True)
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
        `{axis, option}` as a refusal's alternative edit names it. It makes no model
        call on apis.

        Raises:
            LiveApisError: apis refused the whole, a 422 `requested_option_unavailable`
                or `conflicting_requested_options` with its `cause` and the edits it
                offers in its place (`alternatives`) included, or answered a body
                outside the contract (`response_invalid`): one with no `id` or no
                `whole`.
        """
        response = await self._send(
            "POST", _DATASETS_PATH, json={"base": base, "whole": dict(whole)}
        )
        dataset = json_object(response, "dataset")
        if text(dataset.get("id")) is None or not isinstance(dataset.get("whole"), dict):
            raise invalid(response, "dataset")
        return dataset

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

    async def list_versions(self, *, spec_id: str) -> tuple[DatasetVersion, ...]:
        """Every stored version of the dataset, newest first, each with its own
        `enrichment_stamp`, read page by page.

        A dataset id apis registers no dataset under (`spec_not_found` on the
        first page) has no versions, so it returns `()`.

        Raises:
            LiveApisError: apis refused or failed a page, `spec_not_found` on a
                later page included, or answered one outside the contract
                (`response_invalid`): a page that is not complete and names no new
                cursor, or a walk that would read past `VERSIONS_MAX_PAGES` pages.
        """
        path = _VERSIONS_PATH.format(spec_id=segment(spec_id))
        try:
            response = await self._send("GET", path)
        except LiveApisError as exc:
            if exc.code == SPEC_NOT_FOUND:
                return ()
            raise
        versions, cursor = versions_page(response)
        # `followed` holds one cursor per page read but the first.
        followed: set[str] = set()
        while cursor is not None:
            if cursor in followed or len(followed) + 1 >= VERSIONS_MAX_PAGES:
                raise invalid(response, "versions answer")
            followed.add(cursor)
            response = await self._send("GET", path, params={"cursor": cursor})
            page, cursor = versions_page(response)
            versions.extend(page)
        return tuple(versions)

    async def read_rendering_name(
        self, *, spec_id: str, frame_version: str
    ) -> RenderingName | None:
        """The row naming the frame `{spec_id, frame_version}`, or `None` when no mint named
        it and it is no stored version's own pair (`snapshot_not_found`).

        Raises:
            LiveApisError: apis refused the call, `snapshot_revoked` for a pair whose
                dataset version is taken down and `artifact_expired` for a name whose file
                aged out or was replaced included, or answered a body outside the contract
                (`response_invalid`).
        """
        path = _RENDERING_NAME_PATH.format(
            spec_id=segment(spec_id), frame_version=segment(frame_version)
        )
        try:
            response = await self._send("GET", path)
        except LiveApisError as exc:
            if exc.code == SNAPSHOT_NOT_FOUND:
                return None
            raise
        name = rendering_name(json_object(response, "rendering name"))
        if name is None:
            raise invalid(response, "rendering name")
        return name

    async def read_component(
        self, *, component_id: str, revision: int | None = None
    ) -> ComponentRead:
        """A component revision (the head when `revision` is `None`).

        Raises:
            LiveApisError: `not_found` for an unknown component or revision.
        """
        if self.native_components and COMPONENT_ID.fullmatch(component_id):
            return await self._read_native_component(component_id, revision=revision)
        response = await self._send(
            "GET",
            _COMPONENT_PATH.format(component_id=segment(component_id)),
            params={"revision": revision} if revision is not None else None,
        )
        body = json_object(response, "component read")
        intent = body.get("stored_intent")
        frame_ref = frame_pair(intent.get("frame_ref")) if isinstance(intent, dict) else None
        return ComponentRead(frame_ref=frame_ref, body=body)

    async def _read_native_component(
        self, component_id: str, *, revision: int | None
    ) -> ComponentRead:
        """The component's drawing (`_COMPONENT_DRAWING_PATH`), the one read that serves
        `payload.chart`, under `live_refresh_principal`. The visitor token a public read
        would carry travels beside it, so an owner reads an unpublished component."""
        public = f"{COMPONENT_PATH}/{segment(component_id)}"
        headers = {
            **vouched_caller_headers(self._caller_principal, path=public),
            **self._live_headers(),
        }
        response = await self._send(
            "GET",
            _COMPONENT_DRAWING_PATH.format(component_id=segment(component_id)),
            headers=headers,
            params=None if revision is None else {"revision": revision},
        )
        body = json_object(response, "v2 component")
        returned_revision = body.get("revision")
        if (
            body.get("id") != component_id
            or type(returned_revision) is not int
            or returned_revision < 1
            or (revision is not None and revision != returned_revision)
        ):
            raise invalid(response, "v2 component")
        return ComponentRead(frame_ref=component_frame(body), body=body)

    async def analysis_execution_identity(self) -> dict[str, str] | None:
        """The execution identity of the engine apis' analysis runner computes with,
        as the capabilities document's `analysis_execution_identity` states it: an
        object of string fields, `ExecutionIdentity`'s.

        `None` when the document has no such object, which an apis deployed before
        it served one answers, or when the document cannot be read. An answer is
        kept for the `max-age` of its `Cache-Control`, and concurrent callers share
        one read; a failed read is not kept.
        """
        async with self._capabilities_read:
            if self._clock() < self._execution_identity_expires:
                return self._execution_identity
            try:
                response = await self._send("GET", _CAPABILITIES_PATH)
                document = json_object(response, "capabilities document")
            except LiveApisError:
                return None
            identity = document.get(_EXECUTION_IDENTITY_FIELD)
            if not (
                isinstance(identity, dict)
                and identity
                and all(isinstance(value, str) for value in identity.values())
            ):
                identity = None
            self._execution_identity = identity
            self._execution_identity_expires = self._clock() + _max_age(response)
            return identity

    async def read_search_doors(self) -> frozenset[str]:
        """The names of the doors Search's capabilities document lists as live
        (`GET /api/search/capabilities`, `doors[]` of `{name, live}`).

        Raises:
            LiveApisError: apis refused the call, or answered a document whose `doors`
                is no list of named doors (`response_invalid`).
        """
        response = await self._send("GET", _SEARCH_CAPABILITIES_PATH)
        doors = json_object(response, "search capabilities document").get("doors")
        if not isinstance(doors, list) or not all(
            isinstance(door, dict) and isinstance(door.get("name"), str) for door in doors
        ):
            raise invalid(response, "search capabilities document")
        return frozenset(door["name"] for door in doors if door.get("live") is True)

    async def read_stated_scopes(
        self, *, texts: Sequence[str], first_party: bool = False
    ) -> tuple[StatedScopeReading, ...]:
        """The scope each of `texts` states, in order, as Search's reader reads it.

        One call for every text. apis takes at most 64 texts, each at most its
        `max_query_chars` (apis' capabilities document), and refuses more with
        `request_invalid`, which the caller keeps its texts under.

        With `first_party`, the call goes to `POST /api/search/stated-scope-read`
        with the datasets principal, which apis admits only from the publish
        principal (any other caller gets 403 `forbidden`) and serves only when it
        runs its v2 search mount (otherwise 404). The body and answer are the same.

        Raises:
            LiveApisNotConfigured: `first_party` and the datasets principal is unset.
            LiveApisError: apis refused the call, or answered a reading count other
                than one per text or a reading outside the contract
                (`response_invalid`).
        """
        if first_party:
            response = await self._send(
                "POST",
                _STATED_SCOPE_FIRST_PARTY_PATH,
                headers=self._datasets_headers(),
                json={"texts": list(texts)},
            )
        else:
            response = await self._send("POST", _STATED_SCOPE_PATH, json={"texts": list(texts)})
        readings = json_object(response, "stated scope answer").get("readings")
        if not isinstance(readings, list) or len(readings) != len(texts):
            raise invalid(response, "stated scope answer")
        read = [stated_scope_reading(reading) for reading in readings]
        if any(reading is None for reading in read):
            raise invalid(response, "stated scope answer")
        return tuple(reading for reading in read if reading is not None)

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

        Returns the 2xx response, or with `redirects` a redirect, unfollowed.
        """
        attempts = self._max_attempts if attempts is None else attempts
        headers = await self._with_auth(
            headers,
            v2=path == "/v2" or path.startswith("/v2/"),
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
        `Authorization` there is the visitor's; an `internal` call keeps its principal's
        service-token proof.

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
        proof = service_token_headers(auth) if principal and not v2 else {}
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


def component_render(component: ComponentRead) -> dict[str, Any]:
    """The read drawing in the format expected by Studio's live refresh response."""
    chart = chart_projection(component.body)
    if chart is None:
        return component.body
    return {
        **chart,
        "component_id": component.body["id"],
        "revision": component.body["revision"],
        "frame": component.frame_ref.as_json() if component.frame_ref is not None else None,
    }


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


def _max_age(response: httpx2.Response) -> float:
    """The seconds `response`'s `Cache-Control` lets it be reused, 0 when it names none."""
    match = _MAX_AGE.search(response.headers.get("cache-control", ""))
    return float(match.group(1)) if match else 0.0


def _number(value: object) -> float | None:
    return value if isinstance(value, int | float) and not isinstance(value, bool) else None
