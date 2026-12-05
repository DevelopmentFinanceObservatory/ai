"""One async client for the apis routes live Studio shares use.

Four consumers share it: the harness refresh endpoint and replayer,
presentation-mcp's rebuild of a lost summed or cut frame, the planner's read of
the provider scope the user's words state (`read_stated_scopes`), and the harness's
read of a dataset version's definition its own store misses
(`read_version_definition`). Each call is one apis
route and returns a small typed result or raises `LiveApisError`.

Two credentials, sent in apis' principal header (`PRINCIPAL_HEADER`):

- `datasets_principal` (`DATASETS_FIRST_PARTY_PRINCIPAL`, the publish door's own)
  on the recipe routes: `read_recipe`, `find_replay`.
- `live_refresh_principal` (`LIVE_REFRESH_PRINCIPAL`) on `refresh_frame`,
  `render` and `stream_render_data`.

`read_component`, `read_version_definition`, `list_versions`, `read_rendering_name`,
`analysis_execution_identity`, `read_stated_scopes` and `read_search_doors` need neither.
A call whose principal is unset or blank raises `LiveApisNotConfigured` before any
request is made. Neither value appears in an exception message, an attribute or a
`repr`.

Every call also carries the headers of the `auth` hook, once per call: the Cloud
Run ID token from `common.apis_auth.apis_auth_provider`, which Cloud Run IAM in
front of dfo-apis checks. A hook that raises `ApisAuthError` fails the call
with `LiveApisTransportError` before any request is made, as an unreachable
dfo-apis does.

Every wire path and body is built in this module, in the `_*_PATH` constants and
the method that uses each. A refusal is an RFC 9457 problem body; `LiveApisError`
carries its `code` and `constraint_id`.

A call that ends in a transport failure (`httpx2.TransportError`) raises
`LiveApisTransportError`, which is retried. One whose body does not decode or whose
redirects loop raises `LiveApisUnreadableAnswerError`, code `response_invalid`, which is not.
Both carry no status.

Every call returns the same answer on a repeat (a PUT of the same recipe, a
refresh behind single-flight, a render that appends no revision), so transport
failures and `retryable` 5xx, 408, 425 and 429 answers are retried up to `max_attempts`,
each after a jittered backoff.
`stream_render_data` sends one attempt, since a body already begun cannot be resent.

`analysis_execution_identity` reads apis' capabilities document and keeps its answer
for the `max-age` the document's `Cache-Control` names (300 seconds as apis serves it),
so a new apis deployment's identity is read within that long of its first answer.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import re
import time
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, Literal, Self, cast
from urllib.parse import quote

import httpx2

from common.apis_auth import ApisAuthError, AuthProvider

logger = logging.getLogger(__name__)

# apis' principal header (`principal_header`, default `x-dfo-principal`).
PRINCIPAL_HEADER = "x-dfo-principal"

_RECIPE_PATH = "/api/datasets/frames/{spec_id}/{content_version}/recipe"
_REPLAY_PATH = "/api/datasets/recipes/replays/{replay_key}"
_VERSION_DEFINITION_PATH = "/api/datasets/{spec_id}/{content_version}/definition"
_VERSIONS_PATH = "/api/datasets/{spec_id}/versions"
_RENDERING_NAME_PATH = "/api/datasets/{spec_id}/renderings/{frame_version}"
_REFRESH_PATH = "/api/datasets/frames/refresh"
_COMPONENT_PATH = "/api/presentation/components/{component_id}"
_RENDER_PATH = "/api/presentation/components/{component_id}/revisions/{revision}/render"
_RENDER_DATA_PATH = f"{_RENDER_PATH}/data"
_CAPABILITIES_PATH = "/api/datasets/capabilities"
_STATED_SCOPE_PATH = "/api/search/stated-scope"
_SEARCH_CAPABILITIES_PATH = "/api/search/capabilities"
_SEARCH_OPTIONS_PATH = "/api/search/options"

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

# The one code this module mints itself, for a 2xx answer outside the contract.
RESPONSE_INVALID = "response_invalid"

# The most pages `list_versions` reads for one dataset: 100,000 versions at apis'
# default page of 100. A walk past it is a server fault, refused as outside the contract.
VERSIONS_MAX_PAGES = 1_000

type RecipeBody = Mapping[str, Any]


class LiveApisNotConfigured(RuntimeError):  # noqa: N818 -- a configuration state, not a failed call
    """A principal this call needs is unset or blank. No request was made."""


class LiveApisError(Exception):
    """An apis service call failed.

    `status` is the HTTP status and `code` the problem body's machine-readable
    code, `None` when the body is not a problem document. `constraint_id` names the
    cause of a 409. `detail` is apis' own text.
    """

    def __init__(
        self,
        *,
        status: int | None,
        code: str | None,
        retryable: bool,
        constraint_id: str | None = None,
        detail: str | None = None,
    ) -> None:
        self.status = status
        self.code = code
        self.retryable = retryable
        self.constraint_id = constraint_id
        self.detail = detail
        super().__init__(f"dfo-apis call failed: status={status} code={code}")


class LiveApisTransportError(LiveApisError):
    """No response arrived, from a connection failure or a timeout."""

    def __init__(self, *, detail: str) -> None:
        super().__init__(status=None, code=None, retryable=True, detail=detail)


class LiveApisUnreadableAnswerError(LiveApisError):
    """An answer arrived that cannot be read: a body that does not decode, or redirects
    that loop. Its code is `response_invalid` and no retry mends it. httpx raises these
    with no status, so `status` is `None`: tell one from a transport failure by its type
    (`LiveApisTransportError`), not by its status."""

    def __init__(self, *, detail: str) -> None:
        super().__init__(status=None, code=RESPONSE_INVALID, retryable=False, detail=detail)


@dataclass(frozen=True)
class FramePair:
    """A stored frame, named by a dataset (`spec_`) or derived (`ops_`) id and its version."""

    spec_id: str
    content_version: str

    def as_json(self) -> dict[str, str]:
        return {"spec_id": self.spec_id, "content_version": self.content_version}


# How a stored version was rendered: `plain` for a raw version, `groupby` for a
# collapse whose `groupby` apis recorded, `without_party_totals` for a frame cut of
# the group totals of its open party roles and not summed, `not_recorded` for a derived
# version whose options apis recorded none of.
VersionRendering = Literal["plain", "groupby", "without_party_totals", "not_recorded"]


@dataclass(frozen=True)
class DatasetVersion:
    """One stored version of a dataset. `base_content_version` names the raw
    version a derived version (a groupby collapse, a party-totals cut, or both) was
    built from, else `None`. `groupby` is the mint request's `options.groupby` that
    made the collapse, set exactly when `rendering` is `groupby`.
    `without_party_totals` is true when the version's frame leaves out the group totals
    of its open party roles: on every `without_party_totals` rendering, and on a
    `groupby` one that summed such a frame.

    `enrichment_stamp` is the stamp a file of this version holding party-kind cells
    carries: the answering code index's digest when the version's frame holds a party
    role, and `None` when it holds none, or when apis lists no stamp on its versions."""

    content_version: str
    base_content_version: str | None
    rendering: VersionRendering
    groupby: Mapping[str, Any] | None
    without_party_totals: bool = False
    enrichment_stamp: str | None = None


@dataclass(frozen=True)
class RenderingName:
    """The row dfo-apis keeps naming a frame pair `{spec_id, frame_version}`, written when
    a mint listed the file the frame is read from (`read_rendering_name`), answered only
    while that file is still the servable file its dataset version links.

    `content_version` is the dataset version the file is linked under. `rendering` holds
    the members the name was computed from: `columns`, `groupby` and a true
    `without_party_totals`, each absent when unset. `artifact_digest` and
    `enrichment_stamp` are the ones the name holds. `artifact_rendering` is the whole
    rendering the version store records for the link of that file, an incomplete
    rendering's `metadata` marker included. A version's own pair names no file, so its
    `rendering` is empty and the other three are `None`."""

    spec_id: str
    frame_version: str
    content_version: str
    rendering: Mapping[str, Any]
    artifact_digest: str | None
    enrichment_stamp: str | None
    artifact_rendering: Mapping[str, Any] | None


@dataclass(frozen=True)
class Current:
    """The head stands and `frame` is the named frame's rendering of it."""

    frame: FramePair


@dataclass(frozen=True)
class Moved:
    """The named frame is stale, and `frame` is the current frame of the same rendering."""

    frame: FramePair


@dataclass(frozen=True)
class Pending:
    """A rebuild over the inline budget is queued as `operation_id`."""

    operation_id: str
    retry_after_s: float


type RefreshResult = Current | Moved | Pending


@dataclass(frozen=True)
class ComponentRead:
    """A component revision as apis stores it. `frame_ref` is the stored
    intent's frame, `None` for a revision with no frame. `body` is the answer
    untouched."""

    frame_ref: FramePair | None
    body: dict[str, Any]


@dataclass(frozen=True)
class StatedScopeEntry:
    """One scope option a text states (`StatedScopeReading.entries`): its axis, its
    option and the words of the text it was read from."""

    axis: str
    option_id: str
    words: str


@dataclass(frozen=True)
class StatedScopeReading:
    """What one text states of its scope, as Search's reader reads it
    (`read_stated_scopes`).

    `entries` hold one option per axis the text states one option on. `total` says the
    text asks for a total. `sums_providers` says its provider entry sums the bilateral
    and multilateral lines naming no imputed share ("bilateral plus multilateral"),
    which a dataset reads as its own summing option (`provider:contributions` on DAC1).
    `mentions` are the provider options the text names, in order of first mention,
    both options of a text naming two, which therefore has no provider entry,
    included. `named_years` are the calendar years the text names, ascending.
    `projection` says the text asks about the future or about projections. A
    reading from an apis that predates both fields has `()` and `False`."""

    entries: tuple[StatedScopeEntry, ...]
    total: bool
    sums_providers: bool
    mentions: tuple[str, ...]
    named_years: tuple[int, ...] = ()
    projection: bool = False


@dataclass
class RenderDataStream:
    """An open render data response. `chunks` is single use and ends with the
    `stream_render_data` block."""

    content_type: str | None
    content_disposition: str | None
    content_length: int | None
    chunks: AsyncIterator[bytes]


async def _default_sleep(seconds: float) -> None:
    await asyncio.sleep(seconds)


def _segment(value: str) -> str:
    """`value` as one URL path segment, so an id cannot alter the route."""
    return quote(value, safe="")


def _problem(body: bytes) -> dict[str, Any] | None:
    """The body as an apis service problem document, else `None`.

    A document counts only with a bool `retryable`, which separates a
    apis refusal from a proxy's own error body on the same status.
    """
    try:
        parsed = json.loads(body) if body else None
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(parsed, dict) or not isinstance(parsed.get("retryable"), bool):
        return None
    return parsed


def _text(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


# The statuses below 500 a proxy or load balancer answers, with no problem document,
# for a call that can pass later: a request timeout, too early, and rate limited.
_TRANSIENT_STATUSES = frozenset({408, 425, 429})


def _error_from(response: httpx2.Response) -> LiveApisError:
    problem = _problem(response.content)
    if problem is None:
        status = response.status_code
        return LiveApisError(
            status=status,
            code=None,
            retryable=status >= 500 or status in _TRANSIENT_STATUSES,
        )
    return LiveApisError(
        status=response.status_code,
        code=_text(problem.get("code")),
        retryable=problem["retryable"],
        constraint_id=_text(problem.get("constraint_id")),
        detail=_text(problem.get("detail")),
    )


def _invalid(response: httpx2.Response, what: str) -> LiveApisError:
    return LiveApisError(
        status=response.status_code,
        code=RESPONSE_INVALID,
        retryable=False,
        detail=f"{what} is outside the contract",
    )


def _json_object(response: httpx2.Response, what: str) -> dict[str, Any]:
    try:
        parsed = response.json()
    except ValueError:
        parsed = None
    if not isinstance(parsed, dict):
        raise _invalid(response, what)
    return parsed


def _frame_pair(value: object) -> FramePair | None:
    if not isinstance(value, Mapping):
        return None
    spec_id, content_version = _text(value.get("spec_id")), _text(value.get("content_version"))
    if spec_id is None or content_version is None:
        return None
    return FramePair(spec_id=spec_id, content_version=content_version)


def _dataset_version(item: dict[str, Any]) -> DatasetVersion | None:
    """One entry of the versions answer, or `None` when it is outside the contract:
    no `content_version`, a `rendering` that is none of the four, a `groupby` present on
    anything but a `groupby` rendering, or a `without_party_totals` that is not a
    boolean. apis leaves a false `without_party_totals` out, and a
    `without_party_totals` rendering implies it. apis also leaves out the
    `enrichment_stamp` of a version that has none."""
    content_version = _text(item.get("content_version"))
    base_content_version = _text(item.get("base_content_version"))
    groupby = item.get("groupby")
    without_party_totals = item.get("without_party_totals", False)
    stamp = _text(item.get("enrichment_stamp"))
    if content_version is None or not isinstance(without_party_totals, bool):
        return None
    match item.get("rendering"):
        case "groupby" if isinstance(groupby, dict):
            return DatasetVersion(
                content_version,
                base_content_version,
                "groupby",
                groupby,
                without_party_totals,
                enrichment_stamp=stamp,
            )
        case "without_party_totals" if groupby is None:
            return DatasetVersion(
                content_version,
                base_content_version,
                "without_party_totals",
                None,
                True,
                enrichment_stamp=stamp,
            )
        case ("plain" | "not_recorded") as rendering if groupby is None:
            return DatasetVersion(
                content_version, base_content_version, rendering, None, enrichment_stamp=stamp
            )
    return None


def _versions_page(response: httpx2.Response) -> tuple[list[DatasetVersion], str | None]:
    """One page of the versions answer and the cursor that continues it, `None` on
    the complete page. A page that is not complete must list a version and name a
    cursor."""
    body = _json_object(response, "versions answer")
    items, complete, cursor = body.get("versions"), body.get("complete"), body.get("next_cursor")
    if not isinstance(items, list) or not isinstance(complete, bool):
        raise _invalid(response, "versions answer")
    if complete != (cursor is None) or (not complete and (_text(cursor) is None or not items)):
        raise _invalid(response, "versions answer")
    page: list[DatasetVersion] = []
    for item in items:
        version = _dataset_version(item) if isinstance(item, dict) else None
        if version is None:
            raise _invalid(response, "versions answer")
        page.append(version)
    return page, _text(cursor)


def _stated_scope_reading(value: object) -> StatedScopeReading | None:
    """One reading of the stated scope answer, or `None` when it is outside the
    contract: entries each naming an axis, an option and the words of a text origin, a
    bool `total` and `sums_providers`, and mentions that are option ids."""
    if not isinstance(value, dict):
        return None
    entries, total, mentions = value.get("entries"), value.get("total"), value.get("mentions")
    sums_providers = value.get("sums_providers")
    years, projection = value.get("named_years", []), value.get("projection", False)
    if (
        not isinstance(entries, list)
        or not isinstance(total, bool)
        or not isinstance(sums_providers, bool)
        or not isinstance(projection, bool)
        or not isinstance(years, list)
    ):
        return None
    named_years = [year for year in years if type(year) is int]
    if len(named_years) != len(years):
        return None
    named = [_text(mention) for mention in mentions] if isinstance(mentions, list) else None
    if named is None or None in named:
        return None
    read: list[StatedScopeEntry] = []
    for entry in entries:
        origin = entry.get("origin") if isinstance(entry, dict) else None
        axis = _text(entry.get("axis")) if isinstance(entry, dict) else None
        option_id = _text(entry.get("option_id")) if isinstance(entry, dict) else None
        words = _text(origin.get("text")) if isinstance(origin, dict) else None
        if axis is None or option_id is None or words is None:
            return None
        read.append(StatedScopeEntry(axis=axis, option_id=option_id, words=words))
    return StatedScopeReading(
        entries=tuple(read),
        total=total,
        sums_providers=sums_providers,
        mentions=tuple(m for m in named if m is not None),
        named_years=tuple(named_years),
        projection=projection,
    )


def _rendering_name(body: Mapping[str, Any]) -> RenderingName | None:
    """The rendering name answer, or `None` when it is outside the contract, which a
    name whose file dfo-apis does not state as `current` is."""
    spec_id, frame_version = _text(body.get("spec_id")), _text(body.get("frame_version"))
    content_version, rendering = _text(body.get("content_version")), body.get("rendering")
    digest, stamp = body.get("artifact_digest"), body.get("enrichment_stamp")
    artifact_rendering = body.get("artifact_rendering")
    if (
        spec_id is None
        or frame_version is None
        or content_version is None
        or not isinstance(rendering, dict)
        or not isinstance(digest, str | None)
        or not isinstance(stamp, str | None)
        or not isinstance(artifact_rendering, dict | None)
        or body.get("current") is not True
    ):
        return None
    return RenderingName(
        spec_id,
        frame_version,
        content_version,
        rendering,
        digest,
        stamp,
        None if artifact_rendering is None else cast("dict[str, Any]", artifact_rendering),
    )


def _required_frame(response: httpx2.Response, value: object, what: str) -> FramePair:
    frame = _frame_pair(value)
    if frame is None:
        raise _invalid(response, what)
    return frame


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
        auth: AuthProvider | None = None,
        transport: httpx2.AsyncBaseTransport | None = None,
        connect_timeout_s: float = 5.0,
        read_timeout_s: float = 50.0,
        max_attempts: int = 3,
        backoff_base_s: float = 1.0,
        sleep: Callable[[float], Awaitable[None]] = _default_sleep,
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
        self._auth = auth
        self._max_attempts = max_attempts
        self._backoff_base_s = backoff_base_s
        self._sleep = sleep
        self._clock = clock
        # The last capabilities answer's execution identity and when it goes stale.
        self._execution_identity: dict[str, str] | None = None
        self._execution_identity_expires = float("-inf")
        self._capabilities_read = asyncio.Lock()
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

    # Recipe routes, called with the publish principal.

    async def read_recipe(self, *, spec_id: str, content_version: str) -> RecipeBody | None:
        """The frame's recipe as stored, or `None` on `recipe_not_found`."""
        try:
            response = await self._send(
                "GET",
                _RECIPE_PATH.format(
                    spec_id=_segment(spec_id), content_version=_segment(content_version)
                ),
                headers=self._datasets_headers(),
            )
        except LiveApisError as exc:
            if exc.code == RECIPE_NOT_FOUND:
                return None
            raise
        return _json_object(response, "recipe")

    async def find_replay(self, *, replay_key: str) -> FramePair | None:
        """The frame stored under `replay_key`, or `None` on `recipe_not_found`."""
        try:
            response = await self._send(
                "GET",
                _REPLAY_PATH.format(replay_key=_segment(replay_key)),
                headers=self._datasets_headers(),
            )
        except LiveApisError as exc:
            if exc.code == RECIPE_NOT_FOUND:
                return None
            raise
        return _required_frame(response, _json_object(response, "replay answer"), "replay answer")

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
        body = _json_object(response, "refresh answer")
        match body.get("status"):
            case "current":
                return Current(_required_frame(response, body.get("frame"), "refresh answer"))
            case "moved":
                return Moved(_required_frame(response, body.get("frame"), "refresh answer"))
            case "pending":
                operation_id = _text(body.get("operation_id"))
                retry_after = _number(body.get("retry_after_s"))
                if operation_id is None or retry_after is None:
                    raise _invalid(response, "refresh answer")
                return Pending(operation_id=operation_id, retry_after_s=retry_after)
        raise _invalid(response, "refresh answer")

    async def render(self, *, component_id: str, revision: int, frame: FramePair) -> dict[str, Any]:
        """The component revision drawn on `frame`, as apis answers it.

        Raises:
            LiveApisError: `render_target_mismatch` when `frame` is not an
                acceptable target for the revision, `refresh_not_permitted` for a
                rejected principal.
        """
        response = await self._send(
            "POST",
            _RENDER_PATH.format(component_id=_segment(component_id), revision=revision),
            headers=self._live_headers(),
            json={"frame": frame.as_json()},
        )
        return _json_object(response, "render answer")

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
        path = _RENDER_DATA_PATH.format(component_id=_segment(component_id), revision=revision)
        try:
            async with self._client.stream("GET", path, params=params, headers=headers) as response:
                if not response.is_success:
                    await response.aread()
                    raise _error_from(response)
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
            spec_id=_segment(spec_id), content_version=_segment(content_version)
        )
        response = await self._send("GET", path)
        definition = _json_object(response, "version definition").get("definition")
        if not isinstance(definition, dict) or not isinstance(definition.get("identity"), dict):
            raise _invalid(response, "version definition")
        return definition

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
        path = _VERSIONS_PATH.format(spec_id=_segment(spec_id))
        try:
            response = await self._send("GET", path)
        except LiveApisError as exc:
            if exc.code == SPEC_NOT_FOUND:
                return ()
            raise
        versions, cursor = _versions_page(response)
        # `followed` holds one cursor per page read but the first.
        followed: set[str] = set()
        while cursor is not None:
            if cursor in followed or len(followed) + 1 >= VERSIONS_MAX_PAGES:
                raise _invalid(response, "versions answer")
            followed.add(cursor)
            response = await self._send("GET", path, params={"cursor": cursor})
            page, cursor = _versions_page(response)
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
            spec_id=_segment(spec_id), frame_version=_segment(frame_version)
        )
        try:
            response = await self._send("GET", path)
        except LiveApisError as exc:
            if exc.code == SNAPSHOT_NOT_FOUND:
                return None
            raise
        name = _rendering_name(_json_object(response, "rendering name"))
        if name is None:
            raise _invalid(response, "rendering name")
        return name

    async def read_component(
        self, *, component_id: str, revision: int | None = None
    ) -> ComponentRead:
        """A component revision (the head when `revision` is `None`).

        Raises:
            LiveApisError: `not_found` for an unknown component or revision.
        """
        response = await self._send(
            "GET",
            _COMPONENT_PATH.format(component_id=_segment(component_id)),
            params={"revision": revision} if revision is not None else None,
        )
        body = _json_object(response, "component read")
        intent = body.get("stored_intent")
        frame_ref = _frame_pair(intent.get("frame_ref")) if isinstance(intent, dict) else None
        return ComponentRead(frame_ref=frame_ref, body=body)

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
                document = _json_object(response, "capabilities document")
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
        doors = _json_object(response, "search capabilities document").get("doors")
        if not isinstance(doors, list) or not all(
            isinstance(door, dict) and isinstance(door.get("name"), str) for door in doors
        ):
            raise _invalid(response, "search capabilities document")
        return frozenset(door["name"] for door in doors if door.get("live") is True)

    async def read_stated_scopes(self, *, texts: Sequence[str]) -> tuple[StatedScopeReading, ...]:
        """The scope each of `texts` states, in order, as Search's reader reads it.

        One call for every text. apis takes at most 64 texts, each at most its
        `max_query_chars` (apis' capabilities document), and refuses more with
        `request_invalid`, which the caller keeps its texts under.

        Raises:
            LiveApisError: apis refused the call, or answered a reading count other
                than one per text or a reading outside the contract
                (`response_invalid`).
        """
        response = await self._send("POST", _STATED_SCOPE_PATH, json={"texts": list(texts)})
        readings = _json_object(response, "stated scope answer").get("readings")
        if not isinstance(readings, list) or len(readings) != len(texts):
            raise _invalid(response, "stated scope answer")
        read = [_stated_scope_reading(reading) for reading in readings]
        if any(reading is None for reading in read):
            raise _invalid(response, "stated scope answer")
        return tuple(reading for reading in read if reading is not None)

    async def read_entity_options(
        self, *, identity: Mapping[str, Any], role: str
    ) -> tuple[tuple[tuple[str, str], ...], bool]:
        """The places of the same kind Search lists for role `role` of
        `identity` (`POST /api/search/options`, `for: {role, scope: peers}`),
        each as `(ref, label)`, in the order Search lists them, and whether
        Search capped the list (`truncated`). Search lists every place with
        data at any date, so when `identity`'s `requested_window` is a range
        the call asks for each place's coverage (`include_coverage`), which
        Search counts over that range, and a place whose coverage says it
        holds no data there is left out. One listed with no coverage, which
        Search answers when its coverage read fails, is kept. Under any other
        window every listed place holds data in it, so the call asks for no
        coverage. Asking for it adds up to about 1 s to a first read. A listed
        entry whose value names no ref is left out, and so is one outside the
        contract (an item or `value` that is no object, or a `ref` that is no
        object naming a ref with a text label), which is logged, so one bad
        entry leaves the rest of the list readable.

        Raises:
            LiveApisError: apis refused the call, or answered a body with no
                `options.items` list (`response_invalid`).
        """
        window = identity.get("requested_window")
        ranged = isinstance(window, Mapping) and window.get("kind") == "range"
        response = await self._send(
            "POST",
            _SEARCH_OPTIONS_PATH,
            json={
                "schema_version": 1,
                "identity": dict(identity),
                "for": {"role": role, "scope": "peers"},
                "include_coverage": ranged,
            },
        )
        options = _json_object(response, "options answer").get("options")
        items = options.get("items") if isinstance(options, dict) else None
        if not isinstance(items, list):
            raise _invalid(response, "options answer")
        listed = []
        for index, item in enumerate(items):
            value = item.get("value") if isinstance(item, dict) else None
            if isinstance(value, dict) and value.get("ref") is None:
                continue
            coverage = item.get("coverage") if isinstance(item, dict) else None
            if isinstance(coverage, dict) and coverage.get("has_data") is False:
                continue
            ref: object = value.get("ref") if isinstance(value, dict) else None
            named = ref.get("ref") if isinstance(ref, dict) else None
            label = ref.get("label") if isinstance(ref, dict) else None
            if not isinstance(named, str) or not named or not isinstance(label, str | None):
                logger.warning(
                    "options answer item %d is outside the contract and is left out: %.200r",
                    index,
                    item,
                )
                continue
            listed.append((named, label or named))
        assert isinstance(options, dict)
        return tuple(listed), options.get("truncated") is True

    # Wire.

    def _datasets_headers(self) -> dict[str, str]:
        return _principal_headers(self._datasets_principal, "DATASETS_FIRST_PARTY_PRINCIPAL")

    def _live_headers(self) -> dict[str, str]:
        return _principal_headers(self._live_refresh_principal, "LIVE_REFRESH_PRINCIPAL")

    async def _send(
        self,
        method: str,
        path: str,
        *,
        headers: Mapping[str, str] | None = None,
        json: Any | None = None,
        params: Mapping[str, Any] | None = None,
    ) -> httpx2.Response:
        """Issue one call, retrying a transport failure, a `retryable` 5xx, or a
        `retryable` 408, 425 or 429 (`_TRANSIENT_STATUSES`), each after a jittered
        backoff.

        Returns the 2xx response.
        """
        headers = await self._with_auth(headers)
        attempt = 0
        while True:
            attempt += 1
            error = await self._attempt(method, path, headers=headers, json=json, params=params)
            if isinstance(error, httpx2.Response):
                return error
            transient = isinstance(error, LiveApisTransportError) or (
                error.retryable
                and error.status is not None
                and (error.status >= 500 or error.status in _TRANSIENT_STATUSES)
            )
            if not transient or attempt >= self._max_attempts:
                raise error
            await self._sleep(random.uniform(0, self._backoff_base_s * 2 ** (attempt - 1)))

    async def _with_auth(self, headers: Mapping[str, str] | None) -> dict[str, str]:
        """`headers` plus the auth hook's, minted after the principal check has passed.

        The auth hook's headers win over a header of the same name in `headers`.

        Raises:
            LiveApisTransportError: the hook could not mint a token.
        """
        try:
            auth = await self._auth() if self._auth else {}
        except ApisAuthError as exc:
            raise LiveApisTransportError(detail=f"no dfo-apis ID token: {exc}") from exc
        return {**(headers or {}), **auth}

    async def _attempt(
        self,
        method: str,
        path: str,
        *,
        headers: Mapping[str, str],
        json: Any | None,
        params: Mapping[str, Any] | None,
    ) -> httpx2.Response | LiveApisError:
        try:
            response = await self._client.request(
                method, path, headers=headers, json=json, params=params
            )
        except httpx2.TransportError as exc:
            return LiveApisTransportError(detail=type(exc).__name__)
        except (httpx2.DecodingError, httpx2.TooManyRedirects) as exc:
            return LiveApisUnreadableAnswerError(detail=type(exc).__name__)
        return response if response.is_success else _error_from(response)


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
