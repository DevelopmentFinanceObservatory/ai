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
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import httpx2

from common.apis.auth import ApisAuthError
from common.apis.client import ARTIFACT_EXPIRED, SNAPSHOT_REVOKED, SPEC_NOT_FOUND
from common.apis.errors import (
    RESPONSE_INVALID,
    SNAPSHOT_NOT_FOUND,
    LiveApisError,
    LiveApisTransportError,
)
from common.apis.legacy.datasets import legacy_datasets
from common.apis.models import RenderingName
from common.materialisation.frame_name import WITHOUT_PARTY_TOTALS, frame_ref_for
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.mint_record import DEFAULT_MINT_OPTIONS, MintRecord
from common.materialisation.records.record_lookup import (
    _CREDENTIAL_STATUSES,
    _SERVER_ERROR,
    _UNAUTHENTICATED,
    LOOKUP_TIMEOUT_S,
    MIN_LOOKUP_S,
    FrameGone,
    FrameNotNamed,
    FrameRevoked,
    NamedRecord,
    NameOutsideContract,
    NameUnread,
    frame_lookup_client,
    frame_lookup_closed,
)
from common.service.call_limit import current_call_deadline

if TYPE_CHECKING:
    from common.apis.client import LiveApisClient

# The rendering member apis marks a file whose graph metadata read failed with
# (`data_mcp.frames.register.complete_rendering`).
_METADATA_KEY = "metadata"
# The refusals the route documents for a pair no frame is named by: no row and no stored
# version's own pair, a row naming a version that is not stored, or an unregistered id.
_UNNAMED_CODES = frozenset({SNAPSHOT_NOT_FOUND, SPEC_NOT_FOUND})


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


async def _looked_up(
    client: LiveApisClient | None, ref: FrameRef, *, logger: logging.Logger
) -> NamedRecord:
    """`named_record` through `client` before its catch-all."""
    if client is None:
        # A process shutting down has closed the client it served with; a process
        # serving no durable store looks no frame up.
        return NameUnread() if frame_lookup_closed() else FrameNotNamed()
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
            name = await legacy_datasets(client).read_rendering_name(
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
