"""The process's shared dfo-apis client, and the version reads that name a frame through it.

The services of one process share one client, which closes when the last of them exits. Frames are
looked up only where a service has a durable store (`names_frames`): this process alone writes an
in-memory one, so a pair it has no record for is `FrameNotNamed`.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import logging
from collections.abc import AsyncGenerator
from dataclasses import dataclass

import httpx2

from common.apis.auth import ApisAuthError, apis_auth_provider
from common.apis.client import LiveApisClient
from common.apis.errors import RESPONSE_INVALID, LiveApisError, LiveApisTransportError
from common.apis.parsers import dataset_ref_id
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.mint_record import MintRecord
from common.service.call_limit import current_call_deadline

# The bound on one lookup's dfo-apis read, its retries included. With less than `MIN_LOOKUP_S` left
# of the call's deadline, no read is started.
LOOKUP_TIMEOUT_S = 8.0
MIN_LOOKUP_S = 0.5
_CONNECT_TIMEOUT_S = 2.0
_READ_TIMEOUT_S = 3.0
_MAX_ATTEMPTS = 2
_BACKOFF_BASE_S = 0.25
# No reader waits on a job, so it keeps the wait a rate limit names where a request gives up.
_JOB_READ_TIMEOUT_S = 30.0
_JOB_MAX_ATTEMPTS = 6
_JOB_BACKOFF_BASE_S = 3.0

# Can be a token that expired in flight, which the next call's fresh token mends.
_UNAUTHENTICATED = 401
_SERVER_ERROR = 500


@dataclass(frozen=True, kw_only=True)
class FrameNotNamed:
    """dfo-apis names no frame by the pair. `version` is set when the pair stands for a `/v2`
    dataset version, which has no mint record and which no version 1 route reads. `legacy` marks
    a stored trace of a version 1 rendering whose mint record is missing.
    """

    version: FrameRef | None = None
    legacy: bool = False


@dataclass(frozen=True, kw_only=True)
class NameUnread:
    """dfo-apis could not be read just now."""


@dataclass(frozen=True, kw_only=True)
class NameOutsideContract:
    """A misconfigured or older deployment, which no retry mends."""


@dataclass(frozen=True, kw_only=True)
class VersionUnverified:
    """The version route did not identify this pair. Where it sent the pair on to another address
    (`moved`), the pair may still stand for a `/v2` version.
    """

    exact_reference_needed: bool = False
    moved: bool = False


type NamedRecord = MintRecord | FrameNotNamed | NameUnread | NameOutsideContract


@dataclass
class _Installed:
    client: LiveApisClient | None = None
    base_url: str | None = None
    for_job: bool = False
    owners: int = 0
    names_frames: bool = False
    closed: bool = False


_installed = _Installed()
_swapped: contextvars.ContextVar[LiveApisClient | None] = contextvars.ContextVar(
    "record_lookup_swapped", default=None
)
_logger = logging.getLogger(__name__)


def install_record_lookup(
    *,
    base_url: str,
    names_frames: bool,
    caller_principal: str | None = None,
    live_refresh_principal: str | None = None,
    for_job: bool = False,
) -> None:
    """Install the process's dfo-apis client, unless one is already installed.

    Each service calls this once as it starts and `aclose_record_lookup` once on shutdown. A later
    install naming another `base_url` keeps the first client and logs a warning. `names_frames` is
    whether the caller serves a durable frame store. Without `caller_principal`, dfo-apis counts the
    calls of every visitor against one allowance. `for_job` makes the calls first-party and repeats
    them for longer. Raises `RuntimeError` when a client is installed for the other kind of process.
    """
    if _installed.client is not None and _installed.for_job is not for_job:
        raise RuntimeError("a job and a service cannot share one record lookup")
    if _installed.client is not None and _installed.base_url not in (None, base_url):
        _logger.warning(
            "record lookup already asks %s; the install for %s shares it",
            _installed.base_url,
            base_url,
        )
    if _installed.client is None:
        _installed.base_url, _installed.for_job = base_url, for_job
        _installed.client = LiveApisClient(
            base_url=base_url,
            caller_principal=caller_principal,
            live_refresh_principal=live_refresh_principal,
            first_party=for_job,
            auth=apis_auth_provider(base_url=base_url),
            connect_timeout_s=_CONNECT_TIMEOUT_S,
            read_timeout_s=_JOB_READ_TIMEOUT_S if for_job else _READ_TIMEOUT_S,
            max_attempts=_JOB_MAX_ATTEMPTS if for_job else _MAX_ATTEMPTS,
            backoff_base_s=_JOB_BACKOFF_BASE_S if for_job else _BACKOFF_BASE_S,
        )
    _installed.owners += 1
    _installed.names_frames = _installed.names_frames or names_frames
    _installed.closed = False


def record_lookup_owners() -> int:
    return _installed.owners


def set_record_lookup(client: LiveApisClient | None) -> None:
    """For tests: a client that no service holds, and that names frames."""
    _installed.client, _installed.owners, _installed.closed = client, 0, False
    _installed.for_job = False
    _installed.names_frames = client is not None
    _installed.base_url = None


@contextlib.asynccontextmanager
async def record_lookup_swapped(client: LiveApisClient) -> AsyncGenerator[LiveApisClient]:
    """Answer the lookup with `client` in the block and the tasks it starts there, and close it on
    exit. Concurrent blocks in other tasks each keep their client.
    """
    token = _swapped.set(client)
    try:
        yield client
    finally:
        _swapped.reset(token)
        await client.aclose()


def record_lookup_client() -> LiveApisClient | None:
    """Other reads of dfo-apis by the same process share it. `None` when no service installed one."""
    return _swapped.get() or _installed.client


def frame_lookup_client() -> LiveApisClient | None:
    """`None` where no service has the installed client name frames."""
    return _swapped.get() or (_installed.client if _installed.names_frames else None)


def record_lookup_held() -> bool:
    return record_lookup_client() is not None or _installed.closed


async def reset_record_lookup() -> None:
    """For tests: close and clear the client, whoever holds it."""
    client = _installed.client
    set_record_lookup(None)
    if client is not None:
        await client.aclose()


async def aclose_record_lookup() -> None:
    """Release one service's hold, and close the client with the last. A frame looked up after that
    answers `NameUnread` where the client named frames.
    """
    if _installed.owners > 1:
        _installed.owners -= 1
        return
    client = _installed.client
    _installed.client, _installed.owners = None, 0
    _installed.closed, _installed.names_frames = _installed.names_frames, False
    _installed.base_url = None
    if client is not None:
        await client.aclose()


async def served_version(
    ref: FrameRef, *, logger: logging.Logger
) -> FrameRef | NameUnread | VersionUnverified | None:
    """An ambiguous or malformed response is `VersionUnverified`, and selects no other reader."""
    client = frame_lookup_client()
    if client is None:
        return NameUnread() if _installed.closed else None
    deadline = current_call_deadline()
    budget = LOOKUP_TIMEOUT_S if deadline is None else min(LOOKUP_TIMEOUT_S, deadline.remaining())
    if budget < MIN_LOOKUP_S:
        logger.warning(
            "version %s/%s not asked: %.2fs of the call left",
            ref.spec_id,
            ref.content_version,
            budget,
        )
        return NameUnread()
    return await _read_version(client, ref, budget=budget, logger=logger)


async def _read_version(
    client: LiveApisClient,
    ref: FrameRef,
    *,
    budget: float,
    logger: logging.Logger,
) -> FrameRef | NameUnread | VersionUnverified | None:
    try:
        async with asyncio.timeout(budget):
            facts = await client.read_dataset_version(
                dataset_id=ref.spec_id, content_version=ref.content_version
            )
        if (dataset_ref_id(facts.get("dataset")), facts.get("id")) != (
            ref.spec_id,
            ref.content_version,
        ):
            raise LiveApisError(
                status=None,
                code=RESPONSE_INVALID,
                retryable=False,
                detail="The version response named a different frame.",
            )
        return ref
    except TimeoutError:
        logger.warning(
            "version %s/%s unread within %.1fs", ref.spec_id, ref.content_version, budget
        )
        return NameUnread()
    except LiveApisError as exc:
        return _version_refused(ref, exc, logger=logger)
    except Exception as exc:
        if isinstance(exc, httpx2.HTTPError | ApisAuthError) or (
            isinstance(exc, RuntimeError) and client.is_closed
        ):
            logger.warning(
                "version %s/%s unread: %s", ref.spec_id, ref.content_version, type(exc).__name__
            )
            return NameUnread()
        logger.exception("version %s/%s failed", ref.spec_id, ref.content_version)
        return VersionUnverified()


def _version_refused(
    ref: FrameRef, exc: LiveApisError, *, logger: logging.Logger
) -> FrameRef | NameUnread | VersionUnverified | None:
    if exc.status == 308 or (exc.status, exc.code) == (404, "version_unknown"):
        # The exact reference can prove a historical name. Neither reply permits a v1 read.
        return VersionUnverified(exact_reference_needed=True, moved=exc.status == 308)
    if exc.status == 410 and exc.code in {
        "version_expired",
        "version_withdrawn",
        "version_replaced",
    }:
        return ref
    if (
        isinstance(exc, LiveApisTransportError)
        or exc.retryable
        or exc.status == _UNAUTHENTICATED
        or (exc.status is not None and exc.status >= _SERVER_ERROR)
    ):
        logger.warning(
            "version %s/%s unread: status=%s code=%s",
            ref.spec_id,
            ref.content_version,
            exc.status,
            exc.code,
        )
        return NameUnread()
    logger.error(
        "version %s/%s refused: status=%s code=%s",
        ref.spec_id,
        ref.content_version,
        exc.status,
        exc.code,
    )
    return VersionUnverified()
