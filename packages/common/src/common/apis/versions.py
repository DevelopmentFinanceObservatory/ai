"""The version routes of dfo-apis' `/v2` datasets, read once for every service.

A refused call raises the sender's `ApisCallError`. What these functions find wrong themselves is a
`VersionUnread`. Everything ends by the caller's `CallDeadline` and runs in the caller's task, so a
cancelled call leaves nothing running.
"""

from __future__ import annotations

import asyncio
import hashlib
import math
import posixpath
import re
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, Protocol
from urllib.parse import unquote

import httpx2

from common.apis.errors import ApisCallError
from common.apis.parsers import dataset_ref_id, segment
from common.apis.v2_problem import V2Problem, v2_problem
from common.http import default_sleep, stated_wait_s
from common.mcp.refusal import unparsed_detail
from common.service.call_limit import CallDeadline
from common.service.caller import signed_in

VERSIONS_ROUTE = "/v2/datasets/{id}/versions"
VERSION_ROUTE = "/v2/datasets/{id}/versions/{cv}"
ROWS_ROUTE = "/v2/datasets/{id}/versions/{cv}/data"
JOB_ROUTE = "/v2/jobs/{id}"
_DATASETS_PATH = "/v2/datasets/"
_DATASET_LINK_PATH = re.compile(r"/v2/datasets/(?:[A-Za-z0-9_-]+/)*[A-Za-z0-9_-]+")

# Between two job reads dfo-apis did not hold, and for a caller told of no other wait.
RETRY_AFTER_S = 5.0

# The longest `Prefer: wait` the version request and the job read take.
_MAX_WAIT_S = 60

# Added to the `Prefer: wait` for the read's timeout, so a hold never outlasts it.
_ANSWER_MARGIN_S = 5.0

# The least `Prefer: wait` a guest's build starts for.
GUEST_START_WAIT_S = 1

_STORAGE_GET_TIMEOUT_S = 30.0

type Sleep = Callable[[float], Awaitable[None]]


class ApisSender(Protocol):
    """Sends with its service's credentials and the headers that name the current caller."""

    @property
    def read_timeout_s(self) -> float: ...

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
        """`redirects` returns a 3xx unfollowed. Raises `ApisCallError` also when no answer arrived."""
        ...


class VersionUnread(Exception):  # noqa: N818 -- a read's outcome, not an error of this module
    """A version that could not be read, for a reason other than a refused call."""

    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(detail)


class AnswerUnusable(VersionUnread):
    """dfo-apis answered outside its contract, which no retry mends."""


class BuildFailed(VersionUnread):
    """The build job ended in `problem`, which keeps its code, cause and pointer."""

    def __init__(self, problem: V2Problem) -> None:
        self.problem = problem
        super().__init__(problem.detail or problem.code)


class StillBuilding(VersionUnread):
    """The same request sent again joins the job, or answers the version once it is built."""

    def __init__(
        self,
        *,
        job_id: str,
        status: str,
        retry_after_s: float,
        last_error: str | None = None,
        elapsed_s: float = 0.0,
    ) -> None:
        self.job_id = job_id
        self.status = status
        self.retry_after_s = retry_after_s
        self.last_error = last_error
        self.elapsed_s = elapsed_s
        super().__init__(f"the build job {job_id} is {status}")


class JobLost(VersionUnread):
    """The same request asks for the version again."""


class FileUnread(VersionUnread):
    """The file store did not serve a file, which a later read may."""


def json_object(response: httpx2.Response, *, what: str) -> dict[str, Any]:
    try:
        body = response.json()
    except ValueError as exc:
        raise AnswerUnusable(unparsed_detail(what, exc)) from exc
    if not isinstance(body, dict):
        raise AnswerUnusable(f"the {what} is not a JSON object")
    return body


def _location(response: httpx2.Response, *, what: str) -> str:
    location = response.headers.get("Location")
    if not location:
        raise AnswerUnusable(f"the {what} answered {response.status_code} with no Location")
    return location


def api_path(location: str, *, what: str) -> str:
    """Refuses a path elsewhere, so no call follows a link off the dfo-apis origin."""
    if not _DATASET_LINK_PATH.fullmatch(location.partition("?")[0]) or "#" in location:
        raise AnswerUnusable(f"the {what} named {location!r}, outside {_DATASETS_PATH}")
    return location


def wait_s(deadline: CallDeadline) -> int:
    """One second is kept back for the answer itself."""
    return max(0, min(_MAX_WAIT_S, math.floor(deadline.remaining() - 1.0)))


def _answer_timeout_s(sender: ApisSender, wait: int) -> float:
    return max(sender.read_timeout_s, wait + _ANSWER_MARGIN_S)


async def post_version_request(
    sender: ApisSender,
    dataset_id: str,
    *,
    wait: int,
    deadline: CallDeadline,
    background: bool = False,
) -> httpx2.Response:
    """Follows one 308. Without `background`, the body names no priority."""
    path = VERSIONS_ROUTE.format(id=segment(dataset_id))
    for _ in range(2):
        response = await sender.request(
            "POST",
            path,
            route=VERSIONS_ROUTE,
            json={"priority": "background"} if background else {},
            headers={"Prefer": f"wait={wait}"},
            timeout=_answer_timeout_s(sender, wait),
            retry=False,
            deadline=deadline,
            redirects=True,
        )
        if response.status_code == 308:
            path = api_path(_location(response, what="version request"), what="version request")
            continue
        if response.status_code in (200, 201, 202):
            return response
        raise AnswerUnusable(f"the version request answered {response.status_code}")
    raise AnswerUnusable("the version request redirected twice")


async def start_version(
    sender: ApisSender, dataset_id: str, *, deadline: CallDeadline, background: bool = False
) -> httpx2.Response:
    """dfo-apis refuses a guest `wait=0` and the background priority, and builds for one only where
    its request waits, so a guest's asks for `GUEST_START_WAIT_S`.
    """
    if signed_in(VERSIONS_ROUTE):
        return await post_version_request(
            sender, dataset_id, wait=0, deadline=deadline, background=background
        )
    return await post_version_request(
        sender, dataset_id, wait=GUEST_START_WAIT_S, deadline=deadline
    )


async def version_answered(
    sender: ApisSender,
    response: httpx2.Response,
    *,
    deadline: CallDeadline,
    follow_job: bool = True,
    sleep: Sleep = default_sleep,
) -> dict[str, Any]:
    """Raises `StillBuilding` when the job had not ended by `deadline`, or at all with `follow_job`
    false.
    """
    if response.status_code in (200, 201):
        return _answered_facts(response)
    job = json_object(response, what="version request's job")
    if not follow_job and job.get("done") is False:
        stated_s = stated_wait_s(response.headers)
        raise StillBuilding(
            job_id=_job_id(job),
            status=str(job["status"]),
            retry_after_s=RETRY_AFTER_S if stated_s is None else stated_s,
        )
    link = await _follow_job(sender, job, deadline=deadline, sleep=sleep)
    return await read_version_at(sender, link, deadline=deadline)


def _job_id(job: Mapping[str, Any]) -> str:
    job_id = job.get("id")
    if not isinstance(job_id, str):
        raise AnswerUnusable("the job names no id")
    return job_id


def _ended_job_link(job: Mapping[str, Any], *, job_id: str) -> str:
    """Raises `BuildFailed` when the job states a `problem` and no `result`."""
    result = job.get("result")
    if isinstance(result, Mapping):
        if (kind := result.get("kind")) != "version":
            raise AnswerUnusable(f"the ended job {job_id} built a {kind}, not a version")
        href = result.get("href")
        if not isinstance(href, str):
            raise AnswerUnusable(f"the ended job {job_id} links no version")
        return api_path(href, what=f"ended job {job_id}")
    if job.get("problem") is None:
        raise AnswerUnusable(f"the ended job {job_id} states no result or problem")
    problem = v2_problem(job.get("problem"))
    if problem is None:
        raise AnswerUnusable(f"the ended job {job_id} states a problem that is not one")
    raise BuildFailed(problem)


async def _follow_job(
    sender: ApisSender, job: Mapping[str, Any], *, deadline: CallDeadline, sleep: Sleep
) -> str:
    """Reads the job until it is done or `deadline` passes, when it raises `StillBuilding`.

    A read that fails is repeated while time is left. One that asks for a wait longer than
    `_pause_s` stops the call at once with that wait, and one no repeat can mend is raised as
    itself.
    """
    started = deadline.clock()
    last_error: str | None = None

    def still_building(job_id: str, status: object, *, retry_after_s: float) -> StillBuilding:
        return StillBuilding(
            job_id=job_id,
            status=str(status),
            retry_after_s=retry_after_s,
            last_error=last_error,
            elapsed_s=deadline.clock() - started,
        )

    while True:
        job_id, status, done = _job_id(job), job.get("status"), job.get("done")
        # Read by `done`, whatever the status, so a status this client does not list still works.
        if done is True:
            return _ended_job_link(job, job_id=job_id)
        if done is not False:
            raise AnswerUnusable(f"the job {job_id} states no done")
        wait = wait_s(deadline)
        if wait < 1:
            raise still_building(job_id, status, retry_after_s=RETRY_AFTER_S)
        try:
            response = await sender.request(
                "GET",
                JOB_ROUTE.format(id=segment(job_id)),
                route=JOB_ROUTE,
                headers={"Prefer": f"wait={wait}"},
                timeout=_answer_timeout_s(sender, wait),
                retry=False,
                deadline=deadline,
            )
        except ApisCallError as exc:
            problem = exc.problem
            if problem is not None and problem.code == "not_found":
                raise JobLost(
                    f"the build job {job_id} is no longer held; the same call "
                    "asks for the version again"
                ) from exc
            if not (exc.retryable if problem is None else problem.retryable):
                raise
            if problem is not None:
                last_error = problem.code
            elif exc.status is None:
                last_error = "a transport error"
            else:
                last_error = f"status {exc.status}"
            stated_s = exc.retry_after_s
            if stated_s is not None and stated_s > _pause_s(deadline):
                raise still_building(job_id, status, retry_after_s=stated_s) from exc
            await sleep(_pause_s(deadline))
            continue
        last_error = None
        if "Preference-Applied" not in response.headers:
            # dfo-apis answered at once, so the next read waits here instead.
            await sleep(_pause_s(deadline))
        job = {**json_object(response, what="job"), "id": job_id}


def _pause_s(deadline: CallDeadline) -> float:
    """Never past the last second of `deadline`."""
    return min(RETRY_AFTER_S, max(deadline.remaining() - 1.0, 0.0))


async def read_version(
    sender: ApisSender,
    dataset: str,
    cv: str,
    *,
    deadline: CallDeadline,
    allow_redirect: bool = True,
) -> dict[str, Any]:
    return await read_version_at(
        sender,
        VERSION_ROUTE.format(id=segment(dataset), cv=segment(cv)),
        deadline=deadline,
        allow_redirect=allow_redirect,
    )


async def read_version_at(
    sender: ApisSender, path: str, *, deadline: CallDeadline, allow_redirect: bool = True
) -> dict[str, Any]:
    """A pinned version's `cv_` answers 308 to its kept version, which is followed once."""
    for _ in range(2):
        response = await sender.request(
            "GET", path, route=VERSION_ROUTE, deadline=deadline, redirects=True
        )
        if response.status_code == 308:
            if not allow_redirect:
                raise AnswerUnusable(f"{VERSION_ROUTE} redirected a certified saved frame")
            path = api_path(_location(response, what=VERSION_ROUTE), what=VERSION_ROUTE)
            continue
        if response.is_success:
            return _answered_facts(response)
        raise AnswerUnusable(f"{VERSION_ROUTE} answered {response.status_code}")
    raise AnswerUnusable(f"{VERSION_ROUTE} redirected twice")


def _answered_facts(response: httpx2.Response) -> dict[str, Any]:
    """The facts must name the pair of the route that answered them, which a 308 may have changed."""
    facts = json_object(response, what="version facts")
    segments = [
        unquote(part) for part in response.request.url.path.removeprefix(_DATASETS_PATH).split("/")
    ]
    asked = {"dataset": segments[0]}
    if len(segments) == 3:
        asked["id"] = segments[2]
    answered = {"dataset": dataset_ref_id(facts.get("dataset"))}
    if "id" in asked:
        answered["id"] = facts.get("id")
    if answered != asked:
        raise AnswerUnusable(
            f"the version facts name {answered}, not the {asked} of the route that answered"
        )
    return facts


def canonical_format(facts: Mapping[str, Any]) -> str:
    """`parquet` beside a listed `frame` has names and extra columns and does not hash to
    `rows_sha256`.
    """
    files = facts.get("files")
    return "frame" if isinstance(files, Mapping) and "frame" in files else "parquet"


def file_link(facts: Mapping[str, Any], file_format: str, *, dataset: str, cv: str) -> str:
    files = facts.get("files")
    entry = files.get(file_format) if isinstance(files, Mapping) else None
    href = entry.get("href") if isinstance(entry, Mapping) else None
    if isinstance(href, str):
        return api_path(href, what=f"version facts' {file_format} link")
    return f"{ROWS_ROUTE.format(id=dataset, cv=cv)}?format={file_format}"


async def fetch_file(
    sender: ApisSender,
    link: str,
    *,
    deadline: CallDeadline,
    what: str = "Parquet file",
    budget_s: float | None = None,
    storage: httpx2.AsyncBaseTransport | None = None,
) -> bytes:
    """The signed storage URL is read with no dfo-apis credential. The whole read ends within
    `_STORAGE_GET_TIMEOUT_S`, `budget_s` and `deadline`, whichever is least, or raises
    `FileUnread`.
    """
    response = await sender.request(
        "GET", link, route=ROWS_ROUTE, retry=False, deadline=deadline, redirects=True
    )
    if response.status_code != 302:
        raise AnswerUnusable(f"the rows route answered {response.status_code}, not a file redirect")
    try:
        url = httpx2.URL(_location(response, what="rows route"))
    except httpx2.InvalidURL as exc:
        raise AnswerUnusable("the rows route named an invalid storage URL") from exc
    path = posixpath.normpath("/" + url.path.lstrip("/"))
    if (
        url.scheme not in ("http", "https")
        or not url.host
        or path == "/api"
        or path.startswith("/api/")
    ):
        raise AnswerUnusable("the rows route named an invalid storage URL")
    timeout = min(
        _STORAGE_GET_TIMEOUT_S,
        budget_s if budget_s is not None else _STORAGE_GET_TIMEOUT_S,
        max(deadline.remaining(), 0.0),
    )
    try:
        # `asyncio.timeout` bounds the whole GET, body included, where `httpx2.Timeout` bounds each
        # connect or read alone.
        async with (
            asyncio.timeout(timeout),
            httpx2.AsyncClient(transport=storage, timeout=httpx2.Timeout(timeout)) as store,
        ):
            stored = await store.get(url)
    except TimeoutError as exc:
        raise FileUnread(f"the version's {what} was not read within {timeout:.1f} s") from exc
    except httpx2.HTTPError as exc:
        raise FileUnread(f"the version's {what} could not be read: {exc}") from exc
    if not stored.is_success:
        raise FileUnread(f"the version's {what} answered {stored.status_code}")
    return stored.content


def check_file(data: bytes, facts: Mapping[str, Any], *, file_format: str) -> None:
    """Raises `AnswerUnusable` when `data` does not hash to the sha256 the facts name."""
    files = facts.get("files")
    entry = files.get(file_format) if isinstance(files, Mapping) else None
    sha256 = entry.get("sha256") if isinstance(entry, Mapping) else None
    if isinstance(sha256, str) and hashlib.sha256(data).hexdigest() != sha256:
        raise AnswerUnusable(
            f"the {file_format} file does not hash to the sha256 its version names"
        )
