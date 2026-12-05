"""Fetching a frame's parquet artifact from apis and checking its footer before it is read."""

from __future__ import annotations

import asyncio
import io
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

import httpx2
import pyarrow.parquet as pq
from dfo_analysis_engine.place_type import kind_column
from dfo_spec_kit.registry import FLOW_ROLE_AXES
from fastmcp.exceptions import ResourceError

from data_mcp.refusals.refusal import ToolRefusal
from data_mcp.upstream.holder import get_client

logger = logging.getLogger(__name__)

# The bare link GET has its own small retry budget (see `_fetch_artifact_bytes_uncapped`'s
# docstring): this hop is idempotent, so a handful of quick retries costs little and buys
# resilience against a transient GCS blip. `artifact_link` (the link lookup) is never
# wrapped in a second retry loop of its own -- it already retries internally against
# apis' snapshot route.
_ARTIFACT_GET_ATTEMPTS = 3
_ARTIFACT_GET_BACKOFF_S = 0.5  # short: this hop is idempotent and cheap
_ARTIFACT_GET_TIMEOUT_S = 30.0

# The status the download link answers once its artifact has aged out of the working tier
# and cannot render again (`artifact_expired`), or its version was taken down
# (`snapshot_revoked`). Neither changes on a retry.
_ARTIFACT_GONE_STATUS = 410

# Every role column apis reads as a party of a flow and gives a `{role}_party_kind` column when
# asked for the kinds: each graph role with a flow axis and each axis label. The roles come from
# dfo-spec-kit's `FLOW_ROLE_AXES`, so a role the kit adds is covered here with no edit. The tables
# data-mcp serves today spell their sides `PARTY_ROLES`, a subset of these.
FLOW_PARTY_ROLE_COLUMNS: frozenset[str] = frozenset(FLOW_ROLE_AXES) | frozenset(
    FLOW_ROLE_AXES.values()
)


@dataclass
class _FetchProgress:
    """How many bare GETs a fetch has actually made so far.

    Mutable and passed by reference from `materialise_and_register` down through
    `_fetch_artifact_bytes` into `_fetch_artifact_bytes_uncapped`, rather than returned
    alongside the fetched bytes: `_fetch_artifact_bytes`'s own return shape (`bytes | None`)
    is what `data_mcp`'s and `harness`'s own test suites monkeypatch directly, and a
    `TimeoutError` cancelling the fetch coroutine mid-flight would lose a plain return
    value along with the cancelled frame anyway.
    """

    attempts: int = 0


async def _fetch_artifact_bytes(
    *,
    subject_id: str,
    content_version: str,
    artifact_digest: str,
    link: str | None = None,
    transport: httpx2.AsyncBaseTransport | None,
    budget_s: float,
    progress: _FetchProgress,
) -> bytes | None:
    """Fetch one artifact's bytes under one wall-clock budget, or return `None`.
    `link` is the artifact's root-relative stable link when the caller has read it
    already, else `None`.

    A crossed deadline mid-sequence returns `None` (degraded), the same outcome as
    exhausting the GET attempts inside `_fetch_artifact_bytes_uncapped` -- never a raised
    `TimeoutError`. `progress.attempts` records the number of bare GET attempts actually
    made, whichever way this returns.
    """
    try:
        async with asyncio.timeout(budget_s):
            return await _fetch_artifact_bytes_uncapped(
                subject_id=subject_id,
                content_version=content_version,
                artifact_digest=artifact_digest,
                link=link,
                transport=transport,
                progress=progress,
            )
    except TimeoutError:
        logger.warning(
            "materialise_and_register: artifact fetch for %s/%s exceeded the %.1fs budget "
            "after %d GET attempt(s)",
            subject_id,
            content_version,
            budget_s,
            progress.attempts,
        )
        return None


async def _fetch_artifact_bytes_uncapped(
    *,
    subject_id: str,
    content_version: str,
    artifact_digest: str,
    link: str | None,
    transport: httpx2.AsyncBaseTransport | None,
    progress: _FetchProgress,
) -> bytes | None:
    """One `artifact_link` call for the artifact's download link, unless `link` is
    given -- that function already retries internally against apis' snapshot
    route, so it is called once here, never wrapped in a second retry loop -- then up
    to `_ARTIFACT_GET_ATTEMPTS` GETs on the link through `UpstreamClient.stream_link`,
    which sends the ID token to apis only and follows its 302 to a freshly signed
    object-store URL. An ID token that cannot be minted fails an attempt as a
    transport error does. A `410` from the link (`_ARTIFACT_GONE_STATUS`) ends the
    fetch at once, since retrying cannot bring the artifact back; any other GET
    failure retries the link, which signs a new URL each time. `progress` is
    incremented once per GET actually attempted, whatever its outcome.

    `artifact_link` is imported here, not at module level: `data_mcp.export.artifact_resource`
    itself imports `_SPEC_ID_PATTERN` from `data_mcp.get_data.tool`, which imports
    `materialise_and_register` from this module -- a module-level import here would be
    circular. Deferred to first call, well after both modules have finished loading.
    """
    from data_mcp.export.artifact_resource import artifact_link  # noqa: PLC0415

    if link is None:
        try:
            link = await artifact_link(subject_id, content_version, artifact_digest)
        except ResourceError as exc:
            logger.warning(
                "materialise_and_register: could not read the artifact link for %s/%s: %s",
                subject_id,
                content_version,
                exc,
            )
            return None

    logger.info(
        "materialise_and_register: fetching artifact bytes for %s/%s", subject_id, content_version
    )
    upstream = get_client()
    for attempt in range(1, _ARTIFACT_GET_ATTEMPTS + 1):
        try:
            async with upstream.stream_link(
                link, timeout_s=_ARTIFACT_GET_TIMEOUT_S, transport=transport
            ) as response:
                status = response.status_code
                body = await response.aread() if response.is_success else None
        except httpx2.TransportError as exc:
            progress.attempts += 1
            logger.warning(
                "materialise_and_register: GET attempt %d/%d for %s/%s failed: %s",
                attempt,
                _ARTIFACT_GET_ATTEMPTS,
                subject_id,
                content_version,
                exc,
            )
            if attempt < _ARTIFACT_GET_ATTEMPTS:
                await asyncio.sleep(_ARTIFACT_GET_BACKOFF_S)
            continue
        progress.attempts += 1
        if body is not None:
            return body
        if status == _ARTIFACT_GONE_STATUS:
            logger.warning(
                "materialise_and_register: the link for %s/%s answered %d; not retrying",
                subject_id,
                content_version,
                status,
            )
            return None
        logger.warning(
            "materialise_and_register: GET attempt %d/%d for %s/%s returned status %d",
            attempt,
            _ARTIFACT_GET_ATTEMPTS,
            subject_id,
            content_version,
            status,
        )
        if attempt < _ARTIFACT_GET_ATTEMPTS:
            await asyncio.sleep(_ARTIFACT_GET_BACKOFF_S)
    logger.warning(
        "materialise_and_register: exhausted %d GET attempt(s) for %s/%s",
        _ARTIFACT_GET_ATTEMPTS,
        subject_id,
        content_version,
    )
    return None


def _parquet_footer(data: bytes) -> tuple[int, tuple[str, ...]]:
    """The artifact's row count and column names, read from its own Parquet footer only --
    never materialising row data, so an oversized artifact is bounded before any row is
    actually parsed. Raises `pyarrow.ArrowException` for bytes that aren't a valid or
    complete Parquet file; the caller (`materialise_and_register`) maps that to a refusal
    rather than letting it escape."""
    parquet = pq.ParquetFile(io.BytesIO(data))
    return parquet.metadata.num_rows, tuple(parquet.schema_arrow.names)


def _kind_columns_refusal(columns: Sequence[str], *, frame: str) -> ToolRefusal | None:
    """The `upstream_response_unusable` of `frame`, which names where the frame came from,
    when its `columns` hold a flow party role (`FLOW_PARTY_ROLE_COLUMNS`) without its
    `{role}_party_kind` column: a frame that would serve every group total beside its
    parties. `None` when every flow party role column has its kinds."""
    held = set(columns)
    lacking = sorted(
        role for role in FLOW_PARTY_ROLE_COLUMNS & held if kind_column(role) not in held
    )
    if not lacking:
        return None
    return ToolRefusal.upstream_response_unusable(
        detail=f"{frame} lacks the party kind "
        f"columns for {' and '.join(lacking)}, so it would serve every group total beside its "
        "parties"
    )


_UTC_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_MICROSECONDS_PER_DAY = 86_400_000_000

# How many of each temporal type's stored integers make up one day.
_TICKS_PER_DAY = {"s": 86_400, "ms": 86_400_000, "us": 86_400_000_000, "ns": 86_400_000_000_000}
