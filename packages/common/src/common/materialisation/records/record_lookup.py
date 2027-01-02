"""Shared client lifecycle and exact version reads for materialisation records.

Each service's lifespan installs the client (`install_record_lookup`), since the readers of
`/v2` definitions share it. The services of one process share one client, and it closes when
the last of them exits. Frames are looked up through it only where a service serves a
durable frame store (`names_frames`): an in-memory store is written by this process alone,
so every pair it holds no record for is `FrameNotNamed`, as with no client installed.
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

# The bound on the dfo-apis read of one lookup, its retries included, cut to what the
# call's deadline leaves. Under `MIN_LOOKUP_S` left, no read is started.
LOOKUP_TIMEOUT_S = 8.0
MIN_LOOKUP_S = 0.5
# The read's own deadlines and attempts within that bound.
_CONNECT_TIMEOUT_S = 2.0
_READ_TIMEOUT_S = 3.0
_MAX_ATTEMPTS = 2
_BACKOFF_BASE_S = 0.25
# A job's own: no reader waits on it, so it keeps the wait a rate limit names
# (`common.http.retry_pause_s`) where a request gives up.
_JOB_READ_TIMEOUT_S = 30.0
_JOB_MAX_ATTEMPTS = 6
_JOB_BACKOFF_BASE_S = 3.0

# The statuses that say dfo-apis refused this service's credentials. A 401 can be a
# held token that expired in flight, which the next call's fresh token mends.
_UNAUTHENTICATED = 401
_CREDENTIAL_STATUSES = frozenset({_UNAUTHENTICATED, 403})
# The first status of a dfo-apis failure, which says nothing of the frame.
_SERVER_ERROR = 500


@dataclass(frozen=True, kw_only=True)
class FrameNotNamed:
    """dfo-apis names no frame by the pair. `version` is the `/v2` dataset version the
    pair stands for, when it is one (`holder.frame_mint_record`): such a frame has no
    mint record, and no version 1 route reads it. `legacy` marks a stored trace of a
    version 1 rendering whose mint record is missing."""

    version: FrameRef | None = None
    legacy: bool = False


@dataclass(frozen=True, kw_only=True)
class FrameGone:
    """The file the frame was read from aged out or was replaced, so no read holds the
    frame's rows."""


@dataclass(frozen=True, kw_only=True)
class FrameRevoked:
    """The dataset version the frame was read from is taken down."""


@dataclass(frozen=True, kw_only=True)
class NameUnread:
    """dfo-apis could not be read just now."""


@dataclass(frozen=True, kw_only=True)
class NameOutsideContract:
    """dfo-apis answered outside the route's contract: a misconfigured or older
    deployment, which no retry mends."""


@dataclass(frozen=True, kw_only=True)
class VersionUnverified:
    """The version route did not identify this pair."""

    exact_reference_needed: bool = False


type NamedRecord = (
    MintRecord | FrameNotNamed | FrameGone | FrameRevoked | NameUnread | NameOutsideContract
)


@dataclass
class _Installed:
    """The process's lookup client, `None` until a service installs one, the dfo-apis
    origin it was installed for, whether a job holds it, how many services hold it, whether one of them has it name
    frames, and whether the last of them closed a client that did."""

    client: LiveApisClient | None = None
    base_url: str | None = None
    for_job: bool = False
    owners: int = 0
    names_frames: bool = False
    closed: bool = False


_installed = _Installed()
# The client `record_lookup_swapped` answers the lookup with in the current context.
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
    """Hold the process's dfo-apis client at `base_url`, with the Cloud Run ID token
    (`apis_auth_provider`), building it unless one is already installed. Each service
    calls it once as it starts and `aclose_record_lookup` once on shutdown; the services of
    one process share the first client, which closes when the last of them exits. A later
    install naming another `base_url` keeps the first client and logs a warning, since every
    read goes to the first origin.

    `names_frames` is whether the caller serves a durable frame store, so a pair with no
    record may be another process's: `named_record` and `served_version` ask dfo-apis once
    one caller states it, until the client closes.

    `caller_principal` is `DFO_CALLER_PRINCIPAL`, with which the client names the visitor
    each `/v2` call serves. Without it dfo-apis counts the calls of every visitor against
    one allowance, this service's address.

    `live_refresh_principal` is `LIVE_REFRESH_PRINCIPAL`, which the import of a version 1
    dataset needs (`LiveApisClient.import_dataset`). No other call of the lookup sends it.

    `for_job` is whether the process is a job, whose calls serve no visitor: the client
    makes them first-party (`LiveApisClient`) and repeats them for longer. A job shares its
    client with no service.

    Raises:
        RuntimeError: a client is installed for the other kind of process."""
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


def set_record_lookup(client: LiveApisClient | None) -> None:
    """Set (or clear) the lookup's client, held by no service and naming frames. Tests
    install one over a mock transport."""
    _installed.client, _installed.owners, _installed.closed = client, 0, False
    _installed.for_job = False
    _installed.names_frames = client is not None
    _installed.base_url = None


@contextlib.asynccontextmanager
async def record_lookup_swapped(client: LiveApisClient) -> AsyncGenerator[LiveApisClient]:
    """Answer the lookup with `client` inside the block, in the context the block runs
    in and the tasks it starts there. Concurrent blocks in other tasks each answer with
    their own client, and the installed client is untouched. On exit `client` is
    closed."""
    token = _swapped.set(client)
    try:
        yield client
    finally:
        _swapped.reset(token)
        await client.aclose()


def record_lookup_client() -> LiveApisClient | None:
    """The dfo-apis client the lookup asks: the one `record_lookup_swapped` holds in this
    context, else the installed one, `None` when no service installed one. Other reads of
    dfo-apis by the same process share it, such as a stored definition the process's own
    definition store misses."""
    return _swapped.get() or _installed.client


def frame_lookup_client() -> LiveApisClient | None:
    """The client a frame this process holds nothing of is looked up through: the swapped
    one, else the installed one where a service has it name frames, else `None`."""
    return _swapped.get() or (_installed.client if _installed.names_frames else None)


def frame_lookup_closed() -> bool:
    """Whether the last service holding a frame lookup closed it."""
    return _installed.closed


def record_lookup_held() -> bool:
    """Whether a lookup client is installed or swapped in, or the last service holding
    one closed it: the state `reset_record_lookup` clears."""
    return record_lookup_client() is not None or _installed.closed


async def reset_record_lookup() -> None:
    """Close the lookup's client, whoever holds it, and clear it as `set_record_lookup`
    does. Test suites run this between tests."""
    client = _installed.client
    set_record_lookup(None)
    if client is not None:
        await client.aclose()


async def aclose_record_lookup() -> None:
    """Release one service's hold of the lookup's client, closing and clearing it when
    none holds it any more. A frame looked up after that answers `NameUnread` where the
    client named frames."""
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
    ref: FrameRef, *, logger: logging.Logger, v2_enabled: bool = False
) -> FrameRef | NameUnread | VersionUnverified | None:
    """Read the version served under `ref`. With v2 enabled, an ambiguous or malformed
    response cannot select another reader. Rollback keeps the original lookup rules."""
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
    return await _read_version(client, ref, budget=budget, logger=logger, v2_enabled=v2_enabled)


async def _read_version(
    client: LiveApisClient,
    ref: FrameRef,
    *,
    budget: float,
    logger: logging.Logger,
    v2_enabled: bool,
) -> FrameRef | NameUnread | VersionUnverified | None:
    """What dfo-apis' version route answers of `ref` within `budget` seconds."""
    try:
        async with asyncio.timeout(budget):
            facts = await client.read_dataset_version(
                dataset_id=ref.spec_id, content_version=ref.content_version
            )
        if not v2_enabled:
            return FrameRef(spec_id=str(facts["dataset"]["id"]), content_version=str(facts["id"]))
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
        return _version_refused(ref, exc, logger=logger, v2_enabled=v2_enabled)
    except Exception as exc:
        if isinstance(exc, httpx2.HTTPError | ApisAuthError) or (
            isinstance(exc, RuntimeError) and client.is_closed
        ):
            logger.warning(
                "version %s/%s unread: %s", ref.spec_id, ref.content_version, type(exc).__name__
            )
            return NameUnread()
        logger.exception("version %s/%s failed", ref.spec_id, ref.content_version)
        return VersionUnverified() if v2_enabled else None


def _version_refused(
    ref: FrameRef, exc: LiveApisError, *, logger: logging.Logger, v2_enabled: bool
) -> FrameRef | NameUnread | VersionUnverified | None:
    """What a refused or failed version read says of `ref` (`served_version`)."""
    if v2_enabled and (exc.status == 308 or (exc.status, exc.code) == (404, "version_unknown")):
        # The exact reference can prove a historical name. Neither reply permits a v1 read.
        return VersionUnverified(exact_reference_needed=True)
    if (
        v2_enabled
        and exc.status == 410
        and exc.code
        in {
            "version_expired",
            "version_withdrawn",
            "version_replaced",
        }
    ):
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
    if v2_enabled or exc.code == RESPONSE_INVALID or exc.status in _CREDENTIAL_STATUSES:
        logger.error(
            "version %s/%s refused: status=%s code=%s",
            ref.spec_id,
            ref.content_version,
            exc.status,
            exc.code,
        )
    return VersionUnverified() if v2_enabled else None
