"""The version routes of dfo-apis' `/v2` datasets, read once for every service.

`post_version_request` asks for a dataset's latest version (`POST
/v2/datasets/{id}/versions`, route 8), `version_answered` reads its answer to the version's
facts, following the build job a 202 names (route 12) to the version it built (route 10),
and `fetch_file` reads one of the version's files (route 11), a redirect to a signed storage
URL read with no dfo-apis credential.

Each call goes through an `ApisSender`, the client of the service that calls: data-mcp's
`UpstreamClient` or `common.apis.client.LiveApisClient`. The sender adds the caller headers
and credentials and raises `ApisCallError` for a call dfo-apis refused, which passes through
here with its problem. What these functions find wrong themselves is a `VersionUnread`.

Every request, wait and file read ends by the `CallDeadline` the caller passes, and all of
it runs in the caller's own task, so a cancelled call leaves nothing running.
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

# The wait between two job reads dfo-apis did not hold, and the one a caller is told before
# it repeats a call whose answer names none.
RETRY_AFTER_S = 5.0

# The longest `Prefer: wait` the version request and the job read take (RFC 7240 `wait`).
_MAX_WAIT_S = 60

# Seconds a read that asked dfo-apis to hold it `wait` seconds waits for the answer past
# that wait, so the hold never outlasts the read's own timeout (`_answer_timeout_s`).
_ANSWER_MARGIN_S = 5.0

# The least `Prefer: wait` a guest's build starts for (`start_version`).
GUEST_START_WAIT_S = 1

# Seconds the storage GET may take at most, within what the call's deadline leaves.
_STORAGE_GET_TIMEOUT_S = 30.0

type Sleep = Callable[[float], Awaitable[None]]


class ApisSender(Protocol):
    """A client that sends one dfo-apis call with its service's credentials and the headers
    that name the current caller."""

    @property
    def read_timeout_s(self) -> float:
        """The read timeout of a call that passes no `timeout`."""
        ...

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
        """The 2xx answer of `method path`, or with `redirects` a 3xx one, unfollowed.
        `route` is the path's template. The call ends by `deadline`, and is sent once when
        `retry` is false.

        Raises:
            ApisCallError: dfo-apis refused the call, or no answer arrived.
        """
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
    """The job `job_id` had not ended when the call stopped waiting. The same request sent
    again joins the job, or answers the version once it is built. `last_error` is the
    failure of the last job read, `None` where it answered."""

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
    """dfo-apis holds the build job no longer. The same request asks for the version again."""


class FileUnread(VersionUnread):
    """The store of a version's files did not serve one, which a later read may."""


def json_object(response: httpx2.Response, *, what: str) -> dict[str, Any]:
    """The JSON object `response` holds, which `what` names in the failure."""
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
    """`location`, a dfo-apis `/v2/datasets/` path a redirect or a link named, or a
    refusal for one elsewhere, so no call follows a link off the dfo-apis origin."""
    if not _DATASET_LINK_PATH.fullmatch(location.partition("?")[0]) or "#" in location:
        raise AnswerUnusable(f"the {what} named {location!r}, outside {_DATASETS_PATH}")
    return location


def wait_s(deadline: CallDeadline) -> int:
    """The whole seconds of `Prefer: wait` a request can ask for and still answer
    before `deadline`, one second kept back for the answer itself."""
    return max(0, min(_MAX_WAIT_S, math.floor(deadline.remaining() - 1.0)))


def _answer_timeout_s(sender: ApisSender, wait: int) -> float:
    """The read timeout of a request that asks dfo-apis to hold it `wait` seconds: the
    sender's own, or the wait and `_ANSWER_MARGIN_S` when that is longer, so a hold
    dfo-apis keeps to the end still answers inside the timeout."""
    return max(sender.read_timeout_s, wait + _ANSWER_MARGIN_S)


async def post_version_request(
    sender: ApisSender,
    dataset_id: str,
    *,
    wait: int,
    deadline: CallDeadline,
    background: bool = False,
) -> httpx2.Response:
    """The answer of the version request for `dataset_id` with `Prefer: wait=`: 200, 201 or
    202. With `background` its body asks for `priority: "background"`, and otherwise names
    no priority. Follows one 308."""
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
    """The version request for `dataset_id` whose build nobody waits for, answered as
    `post_version_request` answers it. An account's asks for `Prefer: wait=0`, and with
    `background` for that priority. dfo-apis refuses a guest both and builds for one only
    where its request waits, going on once the wait has ended, so a guest's asks for
    `GUEST_START_WAIT_S`."""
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
    """The facts the version request's `response` gives: its own on 200 or 201, else those
    of the version its job built, read at the link the job's `result.href` names.

    Raises:
        StillBuilding: The job had not ended by `deadline`, or at all with `follow_job`
            false.
        BuildFailed: The job ended in a problem.
        JobLost: dfo-apis holds the job no longer.
        AnswerUnusable: An answer is outside the contract.
        ApisCallError: dfo-apis refused a call.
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
    """The version route of the version an ended `job` built: its `result.href`.

    Raises:
        BuildFailed: The job states a `problem` and no `result`.
        AnswerUnusable: It states neither, a result of another `kind` than `version`, or a
            result with no link.
    """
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
    """The version route of the version `job` built (`_ended_job_link`), read through
    the job route until its `done` is true or `deadline` passes, when the call raises
    `StillBuilding`. A job read that fails is read again while time is left, and names its
    failure there. One that asks for a wait longer than `_pause_s` is not read again: the
    call stops at once with that wait. One no repeat can mend, such as a 4xx other than 408
    and 429, is raised as itself."""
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
        # A job is read by `done`, whatever its status: a status this client does not
        # list (`cancelled`, or one added later) ends or waits as `done` says.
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
    """The wait between two job reads dfo-apis did not hold, at most `RETRY_AFTER_S` and
    never past the last second of `deadline`."""
    return min(RETRY_AFTER_S, max(deadline.remaining() - 1.0, 0.0))


async def read_version(
    sender: ApisSender,
    dataset: str,
    cv: str,
    *,
    deadline: CallDeadline,
    allow_redirect: bool = True,
) -> dict[str, Any]:
    """The facts of the version `cv` of `dataset` (route 10, `read_version_at`)."""
    return await read_version_at(
        sender,
        VERSION_ROUTE.format(id=segment(dataset), cv=segment(cv)),
        deadline=deadline,
        allow_redirect=allow_redirect,
    )


async def read_version_at(
    sender: ApisSender, path: str, *, deadline: CallDeadline, allow_redirect: bool = True
) -> dict[str, Any]:
    """The facts of the version route `path` names. A pinned version's `cv_` answers 308
    to its kept version under that version's own dataset, which is followed once."""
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
    """The version facts `response` holds, once they name the pair of the route that
    answered them: the dataset of the version request's route (route 8), or the dataset
    and version of the version route (route 10). That route is the one asked for, or the
    one a 308 named, dfo-apis' mapping of an identity version 1 id or a pinned version.

    Raises:
        AnswerUnusable: The facts name another pair.
    """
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
    """The format of the file that holds the version's canonical frame: `frame` when the
    facts list it, where `parquet` has names and extra columns and does not hash to
    `rows_sha256`, else `parquet`."""
    files = facts.get("files")
    return "frame" if isinstance(files, Mapping) and "frame" in files else "parquet"


def file_link(facts: Mapping[str, Any], file_format: str, *, dataset: str, cv: str) -> str:
    """The rows route of the version's file in `file_format` (`frame`, `parquet`, `csv`): the
    link its facts name, or the route itself when they name none."""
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
    """The bytes of the version's file `what` names: the rows route answers 302 to a
    signed storage URL, which is read with no dfo-apis credential, through `storage` where
    given. The whole read ends within `_STORAGE_GET_TIMEOUT_S`, `budget_s` where given, and
    what `deadline` leaves, whichever is least.

    Raises:
        FileUnread: The store did not serve the file in that time.
        AnswerUnusable: The rows route answered no storage URL.
        ApisCallError: dfo-apis refused the call.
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
        # `asyncio.timeout` bounds the whole GET, the body's stream included, where
        # `httpx2.Timeout` bounds each connect or read alone.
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
    """Hold `data` to the sha256 the version's `facts` name for its `file_format` file.

    Raises:
        AnswerUnusable: It hashes to another.
    """
    files = facts.get("files")
    entry = files.get(file_format) if isinstance(files, Mapping) else None
    sha256 = entry.get("sha256") if isinstance(entry, Mapping) else None
    if isinstance(sha256, str) and hashlib.sha256(data).hexdigest() != sha256:
        raise AnswerUnusable(
            f"the {file_format} file does not hash to the sha256 its version names"
        )
