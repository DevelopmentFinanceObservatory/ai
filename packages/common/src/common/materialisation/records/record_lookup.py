"""Shared dfo-apis client for version lookups across the service lifespans.

The frame store checks a locally held version trace first. A durable store can also ask
`served_version` about a pair it does not hold. A v2 version with a withdrawal or expiry
still belongs to the v2 route, which can return its refusal. A record the store already
holds keeps its local format and can still be decoded.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import logging
from collections.abc import AsyncGenerator, Mapping
from dataclasses import dataclass
from typing import Any

import httpx2

from common.apis.auth import ApisAuthError, apis_auth_provider
from common.apis.client import (
    LiveApisClient,
)
from common.apis.errors import LiveApisError
from common.apis.models import RenderingName
from common.materialisation.frame_name import WITHOUT_PARTY_TOTALS, frame_ref_for
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.mint_record import DEFAULT_MINT_OPTIONS, MintRecord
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

# The rendering member apis marks a file whose graph metadata read failed with
# (`data_mcp.frames.register.complete_rendering`).
_METADATA_KEY = "metadata"
# The refusals the route documents for a pair no frame is named by: no row and no stored
# version's own pair, a row naming a version that is not stored, or an unregistered id.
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


type NamedRecord = (
    MintRecord | FrameNotNamed | FrameGone | FrameRevoked | NameUnread | NameOutsideContract
)


@dataclass
class _Installed:
    """The process's lookup client, `None` until a service installs one, the dfo-apis
    origin it was installed for, how many services hold it, whether one of them has it name
    frames, and whether the last of them closed a client that did."""

    client: LiveApisClient | None = None
    base_url: str | None = None
    owners: int = 0
    names_frames: bool = False
    closed: bool = False


_installed = _Installed()
# The client `record_lookup_swapped` answers the lookup with in the current context.
_swapped: contextvars.ContextVar[LiveApisClient | None] = contextvars.ContextVar(
    "record_lookup_swapped", default=None
)
_logger = logging.getLogger(__name__)


def install_record_lookup(*, base_url: str, names_frames: bool) -> None:
    """Hold the process's dfo-apis client at `base_url`, with the Cloud Run ID token
    (`apis_auth_provider`), building it unless one is already installed. Each service
    calls it once as it starts and `aclose_record_lookup` once on shutdown; the services of
    one process share the first client, which closes when the last of them exits. A later
    install naming another `base_url` keeps the first client and logs a warning, since every
    read goes to the first origin.

    `names_frames` is whether the caller serves a durable frame store, so a pair with no
    record may be another process's: `served_version` asks dfo-apis once
    one caller states it, until the client closes."""
    if _installed.client is not None and _installed.base_url not in (None, base_url):
        _logger.warning(
            "record lookup already asks %s; the install for %s shares it",
            _installed.base_url,
            base_url,
        )
    if _installed.client is None:
        _installed.base_url = base_url
        _installed.client = LiveApisClient(
            base_url=base_url,
            auth=apis_auth_provider(base_url=base_url),
            connect_timeout_s=_CONNECT_TIMEOUT_S,
            read_timeout_s=_READ_TIMEOUT_S,
            max_attempts=_MAX_ATTEMPTS,
            backoff_base_s=_BACKOFF_BASE_S,
        )
    _installed.owners += 1
    _installed.names_frames = _installed.names_frames or names_frames
    _installed.closed = False


def set_record_lookup(client: LiveApisClient | None) -> None:
    """Set (or clear) the lookup's client, held by no service and naming frames. Tests
    install one over a mock transport."""
    _installed.client, _installed.owners, _installed.closed = client, 0, False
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
    ref: FrameRef, *, logger: logging.Logger
) -> FrameRef | FrameNotNamed | NameUnread | None:
    """The `/v2` dataset version dfo-apis serves under the `spec_` pair `ref`, read from
    the version route (`LiveApisClient.read_dataset_version`). An explicit
    `dataset_not_carried_over` or pinned v1 redirect identifies a saved legacy pair. A refusal
    that identifies a v2 version still returns its reference, so the selected
    operation can report withdrawal or handle expiry. Any other failed or invalid
    version read returns `NameUnread`."""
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
    client: LiveApisClient, ref: FrameRef, *, budget: float, logger: logging.Logger
) -> FrameRef | FrameNotNamed | NameUnread | None:
    """What dfo-apis' version route answers of `ref` within `budget` seconds."""
    try:
        async with asyncio.timeout(budget):
            facts = await client.read_dataset_version(
                dataset_id=ref.spec_id, content_version=ref.content_version
            )
        if (facts["dataset"]["id"], facts["id"]) != (ref.spec_id, ref.content_version):
            logger.warning(
                "version %s/%s answered with another reference", ref.spec_id, ref.content_version
            )
            return NameUnread()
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
        return NameUnread()


def _version_refused(
    ref: FrameRef, exc: LiveApisError, *, logger: logging.Logger
) -> FrameRef | FrameNotNamed | NameUnread | None:
    """What a refused or failed version read says of `ref` (`served_version`)."""
    if exc.status == 308 or (exc.status, exc.code) == (410, "dataset_not_carried_over"):
        return FrameNotNamed(legacy=True)
    if (exc.status, exc.code) == (404, "version_unknown"):
        return None
    if exc.status == 410 and exc.code in {
        "version_expired",
        "version_withdrawn",
        "version_replaced",
    }:
        return ref
    logger.warning(
        "version %s/%s unread: status=%s code=%s",
        ref.spec_id,
        ref.content_version,
        exc.status,
        exc.code,
    )
    return NameUnread()


def _record_of(ref: FrameRef, name: RenderingName) -> MintRecord | None:
    """The mint record of `ref` `name` states, or `None` when a well-formed `name` names
    another frame: another Spec, or options that do not hash to `ref` by `frame_ref_for`.

    The options are the file's rendering without its `metadata` marker, the options
    `get_data` records for the same file and names the frame from. A version's own pair
    names no file and takes `DEFAULT_MINT_OPTIONS`, which name the version itself, so a
    name with no file rendering stands only for the version's own pair.

    Raises:
        ValueError: For a name outside the route's contract: `columns` that are not a
            list, `groupby` that is not a mapping, or values `frame_ref_for` or
            `MintRecord` refuse.
    """
    if name.spec_id != ref.spec_id:
        return None
    if name.artifact_rendering is None:
        options = dict(DEFAULT_MINT_OPTIONS)
    else:
        options = _complete(name.artifact_rendering)
    columns, groupby = options.get("columns", []), options.get("groupby")
    if not isinstance(columns, list) or not (groupby is None or isinstance(groupby, Mapping)):
        raise ValueError("the rendering's columns or groupby are outside the contract")
    try:
        dataset = FrameRef(spec_id=ref.spec_id, content_version=name.content_version)
        named = frame_ref_for(
            spec_id=ref.spec_id,
            content_version=name.content_version,
            columns=tuple(columns),
            groupby=groupby,
            without_party_totals=options.get(WITHOUT_PARTY_TOTALS) is True,
            enrichment_stamp=name.enrichment_stamp,
            artifact_digest=name.artifact_digest,
        )
        record = MintRecord(
            frame=ref,
            dataset=dataset,
            options=options,
            enrichment_stamp=name.enrichment_stamp,
            artifact_digest=name.artifact_digest,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"the rendering name is outside the contract: {exc}") from exc
    return record if named == ref else None


def _complete(rendering: Mapping[str, Any]) -> dict[str, Any]:
    """`rendering` without the member marking a failed graph metadata read, the
    rendering a request for the file sends (`data_mcp.frames.register.complete_rendering`)."""
    return {key: value for key, value in rendering.items() if key != _METADATA_KEY}
