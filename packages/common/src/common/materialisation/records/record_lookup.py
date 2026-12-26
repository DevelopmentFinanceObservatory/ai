"""The mint record of a frame the store holds none for, as dfo-apis names it.

dfo-apis writes a row naming the frame read from every data file a mint lists, before the
mint returns its manifest (dfo-apis `datasets_api.rendering_names`), and serves it at
`GET /api/datasets/{spec_id}/renderings/{content_version}` while the file it names is
still the servable file its dataset version links. The answer holds the dataset version
the file is linked under, the rendering members the name was computed from, the file's
digest and enrichment stamp, and the whole rendering the file was linked under
(`artifact_rendering`). A version's own pair answers with no file. So a frame reference
`get_data` returned resolves even when its own record write never reached the store.

`named_record` is the one fallback the record readers share, through
`holder.frame_mint_record` and `record_verdict.frame_verdict`. It resolves a store miss
and keeps nothing; `record_verdict.lookups_for_call` keeps a public call's reads. It
answers:

- a `MintRecord` with the dataset version the row names and, as `options`, the file's
  rendering without its `metadata` marker, the options `get_data` records for the same
  file (`scope` empty, `stat_var_count` `None`). A version's own pair takes the options a
  default `get_data` records (`DEFAULT_MINT_OPTIONS`), as `rendering.record_bare_read`
  writes them;
- `FrameNotNamed` when no row names the pair and it is no stored version's own pair, the
  row names a dataset version that is not stored, the id is not registered
  (`spec_not_found`), dfo-apis refuses the pair with any other 4xx code a retry does not
  mend, or a well-formed answer names another Spec or does not name the pair by
  `frame_ref_for`;
- `FrameGone` when the file the name holds aged out or a later render replaced it
  (`artifact_expired`), so the rows the frame held are no longer read anywhere;
- `FrameRevoked` when dfo-apis answers that the dataset version is taken down;
- `NameUnread` when dfo-apis could not be reached, timed out, failed (status 500 and
  up), refused the token (401, logged as an error, since a held token can expire in
  flight), or answered anything marked retryable (a bare 408, 429 or 5xx included),
  when the HTTP or auth layer raised (`httpx2.HTTPError`, `ApisAuthError`), when the
  call's deadline (`current_call_deadline`) leaves too little time to ask, or when the
  process has closed the lookup on shutdown. A retry may mend it.
- `NameOutsideContract`, logged as an error, when dfo-apis refused this service's
  credentials (403), answered any other 4xx with no problem code, answered a body
  outside the route's contract, one that does not decode or a redirect loop
  (`response_invalid`), or named a rendering no record can hold (`columns` that are no
  list, `groupby` that is no mapping, values `frame_ref_for` refuses), or when the
  lookup's own code raised, logged with the exception: a misconfigured or older
  dfo-apis, or a fault here, which no retry mends.
  The pair goes on as given, as a pair the store holds no record for and no lookup
  names does, and dfo-apis answers it there.

dfo-apis replaces a link's file in place once the old file has no servable location, and
keeps the old name row, so the route checks the file before it answers: the analysis
runner reads the file linked now, and an answer for a replaced file would hand the caller
another file's rows.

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
from collections.abc import AsyncGenerator, Mapping
from dataclasses import dataclass
from typing import Any

import httpx2

from common.apis.auth import ApisAuthError, apis_auth_provider
from common.apis.client import (
    ARTIFACT_EXPIRED,
    SNAPSHOT_REVOKED,
    SPEC_NOT_FOUND,
    LiveApisClient,
)
from common.apis.errors import (
    RESPONSE_INVALID,
    SNAPSHOT_NOT_FOUND,
    LiveApisError,
    LiveApisTransportError,
)
from common.apis.models import RenderingName
from common.apis.parsers import dataset_ref_id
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
_UNNAMED_CODES = frozenset({SNAPSHOT_NOT_FOUND, SPEC_NOT_FOUND})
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
    record may be another process's: `named_record` and `served_version` ask dfo-apis once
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


async def named_record(ref: FrameRef, *, logger: logging.Logger) -> NamedRecord:
    """The record of the `spec_` frame `ref` as dfo-apis names it now. See the module
    docstring. Failures are logged on `logger`, the caller's own."""
    client = frame_lookup_client()
    try:
        return await _looked_up(client, ref, logger=logger)
    except Exception as exc:
        if isinstance(exc, httpx2.HTTPError | ApisAuthError):
            # The HTTP or auth layer failed below the client's own mapping: a retry may
            # pass.
            logger.warning(
                "rendering name of %s/%s unread: %s",
                ref.spec_id,
                ref.content_version,
                type(exc).__name__,
            )
            return NameUnread()
        if isinstance(exc, RuntimeError) and client is not None and client.is_closed:
            # The process closed the client while the call ran, on its way down.
            logger.warning(
                "rendering name of %s/%s unread: the lookup closed",
                ref.spec_id,
                ref.content_version,
            )
            return NameUnread()
        # Broad on purpose: a lookup is a fallback, and a fault in its own code reads the
        # same on every retry, so the pair goes on as given and dfo-apis answers it.
        logger.exception("rendering name of %s/%s failed", ref.spec_id, ref.content_version)
        return NameOutsideContract()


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


async def _looked_up(
    client: LiveApisClient | None, ref: FrameRef, *, logger: logging.Logger
) -> NamedRecord:
    """`named_record` through `client` before its catch-all."""
    if client is None:
        # A process shutting down has closed the client it served with; a process
        # serving no durable store looks no frame up.
        return NameUnread() if _installed.closed else FrameNotNamed()
    deadline = current_call_deadline()
    budget = LOOKUP_TIMEOUT_S if deadline is None else min(LOOKUP_TIMEOUT_S, deadline.remaining())
    if budget < MIN_LOOKUP_S:
        logger.warning(
            "rendering name of %s/%s not asked: %.2fs of the call left",
            ref.spec_id,
            ref.content_version,
            budget,
        )
        return NameUnread()
    return await _read(client, ref, budget=budget, logger=logger)


async def _read(
    client: LiveApisClient, ref: FrameRef, *, budget: float, logger: logging.Logger
) -> NamedRecord:
    """What dfo-apis' rendering name answers of `ref` within `budget` seconds."""
    try:
        async with asyncio.timeout(budget):
            name = await client.read_rendering_name(
                spec_id=ref.spec_id, frame_version=ref.content_version
            )
    except TimeoutError:
        logger.warning(
            "rendering name of %s/%s unread within %.1fs", ref.spec_id, ref.content_version, budget
        )
        return NameUnread()
    except LiveApisError as exc:
        return _refused(ref, exc, logger=logger)
    if name is None:
        logger.info("no rendering name for %s/%s", ref.spec_id, ref.content_version)
        return FrameNotNamed()
    try:
        record = _record_of(ref, name)
    except ValueError as exc:
        logger.error(
            "rendering name of %s/%s outside the contract: %s",
            ref.spec_id,
            ref.content_version,
            exc,
        )
        return NameOutsideContract()
    if record is None:
        logger.warning("rendering name of %s/%s does not name it", ref.spec_id, ref.content_version)
        return FrameNotNamed()
    return record


def _refused(ref: FrameRef, exc: LiveApisError, *, logger: logging.Logger) -> NamedRecord:
    """What a refused or failed dfo-apis read says of the frame `ref`.

    A transport failure or any answer marked retryable, a bare 408, 429 or 5xx
    included, is unread for now. A failure no retry is marked to mend (status 500 and
    up, `identity_quarantined` among them) is unread too, logged as an error, and so is
    a refused token (401), which a held token that expired in flight earns and the next
    call's fresh token mends. A refusal of this service's credentials (403), an answer
    with no problem code or a body outside the contract is outside the contract, logged
    as an error, since an operator must see it.
    Any other refusal, a 4xx code, names no frame, so the pair goes on as given and
    dfo-apis refuses it there with its own code."""
    if exc.code == SNAPSHOT_REVOKED:
        return FrameRevoked()
    if exc.code == ARTIFACT_EXPIRED:
        logger.info("file of %s/%s is gone", ref.spec_id, ref.content_version)
        return FrameGone()
    if isinstance(exc, LiveApisTransportError) or exc.retryable:
        logger.warning(
            "rendering name of %s/%s unread: status=%s code=%s",
            ref.spec_id,
            ref.content_version,
            exc.status,
            exc.code,
        )
        return NameUnread()
    server_error = exc.status is not None and exc.status >= _SERVER_ERROR
    unread = server_error or exc.status == _UNAUTHENTICATED
    if server_error or exc.code in (None, RESPONSE_INVALID) or exc.status in _CREDENTIAL_STATUSES:
        logger.error(
            "rendering name of %s/%s refused: status=%s code=%s",
            ref.spec_id,
            ref.content_version,
            exc.status,
            exc.code,
        )
        return NameUnread() if unread else NameOutsideContract()
    if exc.code not in _UNNAMED_CODES:
        logger.warning(
            "rendering name of %s/%s refused %s; sending the pair as given",
            ref.spec_id,
            ref.content_version,
            exc.code,
        )
    return FrameNotNamed()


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
