"""Reads the `series-statistics/1` Parquet artifact a `get_data` mint carries for its
per-series figures.

`find_statistics_artifact` picks the one matching entry off a manifest's
`artifacts` list, by its `rendering` shape alone -- the same way
`data_mcp.frames.register.select_requested_artifact` already picks the frame
artifact off the same list. `fetch_series_statistics` then reads it: a
link lookup through `data_mcp.export.artifact_resource.artifact_link` (the same hop
`data_mcp.frames.register` uses), a streamed GET on that link through
`UpstreamClient.stream_link`, which sends the ID token to dfo-apis only and
follows its redirect to the object store without it, and that refuses once the
downloaded body exceeds `artifact.bytes` (the advertised size) rather than
buffering an oversized body in full, a check of the fetched
bytes against `artifact.artifact_digest` (the same check
`data_mcp.frames.register.verify_parse_and_register` runs before it trusts a
frame's bytes), and a read that checks the file's own `dfo.schema` metadata
and its series against the caller's own `expected_series` (the manifest's
`series_count`), since a schema match alone does not prove the artifact
carries the series the manifest promised. A manifest that carries the
artifact but no `series_count` has no count to check, so
`expected_series=None` skips that comparison alone.

A file holds a row per series, so its Parquet-metadata row count is checked
before a single column is read, unless the mint's estimates continue its
series (`continuing_method`, off the manifest's `trace.continuations`). A
continued series holds a row for its reported method and a row for the
continuing one and counts once, as apis' producer counts it
(`materialise.statistics.SeriesStatisticsFile`), so such a file's series are
counted from its rows (`_series_count`).

`fetch_series_statistics_table` returns the verified file as an Arrow table
in `SERIES_STATISTICS_ARROW_SCHEMA`, the producer's own schema
(`materialise.statistics.SERIES_STATISTICS_SCHEMA` in apis'
`dfo-data-tools`): every column cast to its type, every non-nullable field
free of nulls, and every `facet` a JSON object of the shape
`SeriesStatisticsModel.facet` accepts. `fetch_series_statistics` converts
that table into one `SeriesStatisticsModel` per row. A row costs about
7.4 KiB as models and about 0.3 KiB as Arrow at 25,000 CRS-shaped series, so
a caller that reads every series (`harness.pipeline.evidence`, the harness
process) takes the table, and `get_data/digest.py`, which renders at most
`STATISTICS_SERIES_CAP` series in full, takes the models. Both processes
have data-mcp's `data_mcp.upstream.holder` live, since the deployed topology runs
data-mcp in process in both (`upstream/holder.py`), so neither parses the Parquet bytes on its own.

The verified table is kept per process under `artifact.artifact_digest`, the
sha256 of its bytes, with the `expected_series` and `continuing` it was
checked against (`_TABLES`). A retrieval's `get_data` digest and the harness's
evidence check on the same mint therefore download and decode the artifact
once. Concurrent misses on one key through one link share one fetch and its
outcome, a failure included, and the fetch is bounded as a whole. Only a table that passed every check is kept, so a failure is
retried by the next call after it.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import logging
from collections import OrderedDict
from collections.abc import Callable, Coroutine, Mapping, Sequence
from typing import Any, NamedTuple

import httpx2
import pyarrow as pa
import pyarrow.parquet as pq
from common.service.call_limit import CallDeadline
from common.service.caller import current_surface, shared_work_context
from common.service.flight import FlightClosedError, SingleFlight
from common.service.lifecycle import LIFECYCLE
from dfo_frame_grammar.columnar import array_kernel, scalar_kernel
from pydantic import BaseModel, TypeAdapter, ValidationError

from data_mcp.get_data.manifest import (
    ArtifactEntry,
    Facet,
    Manifest,
    SeriesChangeModel,
    SeriesEntityModel,
    SeriesStatisticsModel,
    StatPointModel,
)
from data_mcp.upstream.holder import get_client

__all__ = [
    "SERIES_STATISTICS_ARROW_SCHEMA",
    "SERIES_STATISTICS_SCHEMA",
    "ContinuedSeries",
    "SeriesStatisticsSchemaError",
    "clear_series_statistics_cache",
    "continued_series",
    "continuing_method",
    "fetch_series_statistics",
    "fetch_series_statistics_table",
    "find_statistics_artifact",
    "series_index",
    "series_statistics_table",
]

logger = logging.getLogger(__name__)

# The Parquet file-level metadata key naming the schema this module decodes,
# and the one value it accepts -- see this repo's wire contract for
# `series-statistics/1`'s full column shape.
_SCHEMA_METADATA_KEY = b"dfo.schema"
SERIES_STATISTICS_SCHEMA = "series-statistics/1"

_ENTITY_TYPE = pa.struct(
    [pa.field("role", pa.string(), nullable=False), pa.field("ref", pa.string(), nullable=False)]
)

# The columns, types and nullability `series-statistics/1` carries, as apis'
# producer writes them. Nullable exactly where `SeriesStatisticsModel` accepts
# `None`: a series with one observation has no change.
SERIES_STATISTICS_ARROW_SCHEMA = pa.schema(
    [
        pa.field("stat_var", pa.string(), nullable=False),
        pa.field(
            "entities", pa.list_(pa.field("item", _ENTITY_TYPE, nullable=False)), nullable=False
        ),
        pa.field("facet", pa.string(), nullable=False),
        pa.field("observations", pa.int64(), nullable=False),
        pa.field("first_value", pa.float64(), nullable=False),
        pa.field("latest_value", pa.float64(), nullable=False),
        pa.field("minimum_value", pa.float64(), nullable=False),
        pa.field("maximum_value", pa.float64(), nullable=False),
        pa.field("first_period", pa.string(), nullable=False),
        pa.field("latest_period", pa.string(), nullable=False),
        pa.field("minimum_period", pa.string(), nullable=False),
        pa.field("maximum_period", pa.string(), nullable=False),
        pa.field("change_absolute", pa.float64(), nullable=True),
        pa.field("change_percent", pa.float64(), nullable=True),
    ]
)

# `SeriesStatisticsModel.facet`'s own type, checked once per distinct facet.
_FACET: TypeAdapter[Facet] = TypeAdapter(Facet)

# This hop's own timeout for the artifact GET. Unlike
# `data_mcp.frames.register`'s fetch, this one carries no retry loop of its
# own: a caller here (the digest, or the harness's evidence check) already
# degrades cleanly on any failure, so a single attempt is enough -- see each
# caller's own docstring for what "degrade" means there.
_FETCH_TIMEOUT_S = 30.0

# The bound on one whole fetch, link lookup, GET and read together. The hops'
# own timeouts bound each read off the wire, which a body trickling in under
# them never meets, and every caller missing the table waits on the one fetch.
_FLIGHT_TIMEOUT_S = 60.0

# The Arrow buffer bytes the verified tables `_TABLES` may hold in total. A
# 25,000-series CRS file is about 7.5 MiB as Arrow, so this keeps several of
# the largest and every small one a turn reads.
_TABLES_MAX_BYTES = 64 * 1024 * 1024


class _TableKey(NamedTuple):
    """What a verified table was read and checked under, which is the artifact's
    own content digest plus the two arguments `_read` checks the file against."""

    artifact_digest: str
    expected_series: int | None
    continuing: str | None


class _FlightKey(NamedTuple):
    """What one fetch reads: the table it verifies, the pair and transport it
    reads the link and the bytes through, and the surface its dfo-apis calls
    name (`common.service.caller.current_surface` of the request that started it)."""

    table: _TableKey
    subject_id: str
    content_version: str
    transport: httpx2.AsyncBaseTransport | None
    surface: str | None


def _log_failed_fetch(key: _FlightKey, exc: BaseException) -> None:
    """Log the failure of the fetch of `key` as it ends, since every caller may have
    given up on it by then."""
    logger.warning(
        "series statistics: the fetch of %s through %s/%s failed: %r",
        key.table.artifact_digest,
        key.subject_id,
        key.content_version,
        exc,
    )


class _VerifiedTables:
    """Verified tables, least recently used first, within `max_bytes` of Arrow buffers.

    A key names immutable bytes and a deterministic read of them, so an entry
    never goes stale. It is only evicted to stay under `max_bytes`. A table is
    sized by every buffer it references (`pa.Table.get_total_buffer_size`),
    so a slice counts the whole buffer it keeps alive. `fetched` hands every
    caller missing one table through one link the one fetch of it, so all of
    them share its outcome, a failure included.
    """

    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = max_bytes
        self._tables: OrderedDict[_TableKey, tuple[pa.Table, int]] = OrderedDict()
        self._held = 0
        self._flights: SingleFlight[_FlightKey, pa.Table] = SingleFlight(
            on_failure=_log_failed_fetch
        )

    def get(self, key: _TableKey) -> pa.Table | None:
        """The table kept under `key`, marked most recently used, or `None`."""
        entry = self._tables.get(key)
        if entry is None:
            return None
        self._tables.move_to_end(key)
        return entry[0]

    def put(self, key: _TableKey, table: pa.Table) -> None:
        """Keep `table` under `key`, evicting the least recently used past
        `max_bytes`. A table larger than the whole budget is not kept."""
        size = table.get_total_buffer_size()
        if size > self.max_bytes:
            return
        if (replaced := self._tables.pop(key, None)) is not None:
            self._held -= replaced[1]
        self._tables[key] = (table, size)
        self._held += size
        while self._held > self.max_bytes:
            _, (_, evicted) = self._tables.popitem(last=False)
            self._held -= evicted

    async def fetched(
        self,
        key: _FlightKey,
        fetch: Callable[[], Coroutine[Any, Any, pa.Table]],
        *,
        seconds: float | None,
    ) -> pa.Table:
        """The table the fetch of `key` in flight reads, started as `fetch()` when
        none is, waited for up to `seconds` (no bound for `None`). The fetch runs on
        past the wait, for the other callers missing the table.

        The fetch runs in `common.service.caller.shared_work_context`, since every
        caller missing the table joins it: its dfo-apis calls name no caller
        and no turn, whichever request started it. They name `key.surface`,
        and only requests of that surface join it: the harness's executor and
        Studio's `get_data` reads (`studio`) and the public `get_data` tool
        (`mcp`) each fetch through a flight of their own, so one surface's
        reads never log as another's.

        The fetch raises `TimeoutError` once it runs past `_FLIGHT_TIMEOUT_S`,
        and is forgotten once it ends, so the next miss after a failure
        fetches again. A failure is logged as it ends, since every caller
        may have given up on it by then. `fetch()` is called inside the flight, so a
        flight cancelled before it ran leaves no fetch coroutine unawaited.

        Raises:
            TimeoutError: `seconds` passed first, or the fetch ran past
                `_FLIGHT_TIMEOUT_S`. Also when `aclose` closed the fetches and
                `reopen` has not run, so no fetch starts, as for a deadline that
                passed before the fetch started, and when `aclose` or `clear` ended
                the fetch this caller waited on.
            BaseException: Whatever the fetch raised.
        """

        async def bounded() -> pa.Table:
            return await asyncio.wait_for(fetch(), _FLIGHT_TIMEOUT_S)

        try:
            return await self._flights.join(
                key,
                bounded,
                context=lambda: shared_work_context(surface=key.surface),
                seconds=seconds,
            )
        except FlightClosedError as exc:
            if exc.cancelled_work:
                raise TimeoutError(
                    "the statistics fetch ended at shutdown or a cache clear"
                ) from exc
            raise TimeoutError("the statistics fetches closed at shutdown") from exc

    def clear(self) -> None:
        """Forget every table, and cancel and forget every fetch in flight."""
        self._tables.clear()
        self._held = 0
        self._flights.cancel_all()

    async def aclose(self) -> None:
        """Close the fetches, cancel every fetch in flight and wait for each to end. The
        tables are kept, and no fetch starts until `reopen`."""
        await self._flights.aclose()

    def reopen(self) -> None:
        """Let fetches start again after `aclose`."""
        self._flights.reopen()


_TABLES = _VerifiedTables(_TABLES_MAX_BYTES)


async def aclose_statistics_fetches() -> None:
    """End every statistics fetch in flight, at shutdown, before the upstream client
    the fetches stream through closes (`data_mcp.server`), and start none until
    `reopen_statistics_fetches`."""
    await _TABLES.aclose()


def reopen_statistics_fetches() -> None:
    """Let statistics fetches start again after `aclose_statistics_fetches`. data-mcp's
    lifespan calls it as it starts, so a later lifespan in the same process fetches."""
    _TABLES.reopen()


def clear_series_statistics_cache() -> None:
    """Forget every verified table and cancel every fetch in flight, so the next
    read of each goes to the network."""
    _TABLES.clear()


class SeriesStatisticsSchemaError(ValueError):
    """The fetched artifact cannot be trusted or decoded as `series-statistics/1`.

    Covers a downloaded body that exceeds `artifact.bytes` -- by its
    advertised `Content-Length` or by what was actually streamed -- a
    `dfo.schema` metadata mismatch, a computed digest that does not match
    `artifact.artifact_digest`, a row whose `facet`, `entities`, or
    `observations` column does not decode into `SeriesStatisticsModel`'s
    shape, and a series count that does not match the caller's own
    `expected_series` -- every way this module's own reading can fail,
    folded into the one type its callers catch.
    """


class _Continuation(BaseModel):
    """One `trace.continuations` entry: the method whose estimates continue the
    mint's series past their end. Its `axis` and `periods` go unread."""

    method: str


_CONTINUATIONS = TypeAdapter(list[_Continuation])


def continuing_method(manifest: Manifest) -> str | None:
    """The method `manifest.trace.continuations` names, or `None` when it names
    none. A mint's one `measurementMethod` selection has at most one
    continuation, so the first entry is the one.

    Raises:
        pydantic.ValidationError: `continuations` is not a list of entries
            each naming a `method`.
    """
    continuations = _CONTINUATIONS.validate_python(manifest.trace.get("continuations", []))
    return next((entry.method for entry in continuations), None)


def find_statistics_artifact(manifest: Manifest) -> ArtifactEntry | None:
    """The one statistics artifact on a definition manifest, or `None`.

    Matches `rendering == {"statistics": "series"}` -- the shape the wire
    contract fixes for a definition's own statistics entry. `None` when no
    such entry exists, which a caller should expect only when
    `manifest.series_count` is itself `None` (an old record) -- the
    contract guarantees the entry is present, with zero rows if need be,
    whenever `series_count` is not `None`.
    """
    return next((a for a in manifest.artifacts if a.rendering == {"statistics": "series"}), None)


async def fetch_series_statistics(
    *,
    subject_id: str,
    content_version: str,
    artifact: ArtifactEntry,
    expected_series: int | None,
    continuing: str | None,
    transport: httpx2.AsyncBaseTransport | None = None,
    deadline: CallDeadline | None = None,
) -> list[SeriesStatisticsModel]:
    """`fetch_series_statistics_table`'s rows, one `SeriesStatisticsModel` each,
    in the file's own row order -- empty when `artifact` carries zero rows.

    Takes and raises what `fetch_series_statistics_table` does.
    """
    table = await fetch_series_statistics_table(
        subject_id=subject_id,
        content_version=content_version,
        artifact=artifact,
        expected_series=expected_series,
        continuing=continuing,
        transport=transport,
        deadline=deadline,
    )
    try:
        return [_row_to_model(row) for row in table.to_pylist()]
    except (ValueError, TypeError, KeyError, ValidationError) as exc:
        raise SeriesStatisticsSchemaError(
            f"a series-statistics/1 row failed to decode: {exc}"
        ) from exc


async def fetch_series_statistics_table(
    *,
    subject_id: str,
    content_version: str,
    artifact: ArtifactEntry,
    expected_series: int | None,
    continuing: str | None,
    transport: httpx2.AsyncBaseTransport | None = None,
    deadline: CallDeadline | None = None,
) -> pa.Table:
    """Fetch and read `artifact`'s `series-statistics/1` Parquet bytes, once per
    process for each artifact digest, series count and continuing method.

    Args:
        subject_id: The `spec_` id `artifact` was minted under.
        content_version: The `cv_` id naming the exact retrieval.
        artifact: The statistics entry itself, from `find_statistics_artifact`.
        expected_series: The series count the manifest that named `artifact`
            already promised (`manifest.series_count`) -- checked against the
            file's series once the fetch succeeds. `None` when the manifest
            carries the artifact but no `series_count` (apis mints an
            all-years definition that way): there is no count to check.
        continuing: The method continuing the mint's series
            (`continuing_method(manifest)`), whose rows count no series of
            their own beside a row of the series they continue; `None` when
            nothing continues them.
        transport: Only ever set by a test, exactly like
            `data_mcp.frames.register.materialise_and_register`'s own `transport`
            -- `None` (the default) means a real network GET.
        deadline: When set, the link lookup and the GET together must finish
            before it; `None` waits on the fetch's own bound alone
            (`_FLIGHT_TIMEOUT_S`).

    Returns:
        The file's rows in `SERIES_STATISTICS_ARROW_SCHEMA`, in its own row
        order -- empty when `artifact` carries zero rows. A table this
        process already verified under the same key is returned with no
        link lookup or GET.

    Raises:
        fastmcp.exceptions.ResourceError: `artifact_link` could not read the
            artifact's link off the snapshot route.
        SeriesStatisticsSchemaError: the downloaded body exceeds `artifact.bytes`
            (the advertised size), the fetched bytes do not hash to
            `artifact.artifact_digest`, the fetched file's `dfo.schema`
            metadata is not `series-statistics/1`, its series count does not
            match `expected_series`, or a column does not fit
            `SERIES_STATISTICS_ARROW_SCHEMA` or a facet `SeriesStatisticsModel`.
        httpx2.HTTPStatusError: the link answered with an error status, such
            as 410 `artifact_expired`, or its redirect target did.
        httpx2.TransportError: the GET itself failed, or no dfo-apis ID token
            could be minted for it.
        TimeoutError: `deadline` passed before the fetch started, which it
            then does not, or before the link lookup and the GET finished, or
            the fetch ran past `_FLIGHT_TIMEOUT_S`, or the fetches closed at
            shutdown (`aclose_statistics_fetches`), which starts none and ends the
            fetch a read waits on, or `clear_series_statistics_cache` ended that
            fetch. Also once the process lifecycle's gate has shut
            (`common.service.lifecycle.LIFECYCLE`), checked before any kept table is
            read.
    """
    if not LIFECYCLE.admitting:
        raise TimeoutError("the statistics fetches closed at shutdown")
    # Imported here, not at module level: `data_mcp.export.artifact_resource` imports
    # `data_mcp.get_data.tool`, which imports `data_mcp.frames.register`, which
    # would make a module-level import of `artifact_resource` here circular
    # the moment `data_mcp.get_data.tool` (or anything it imports) reaches for this
    # module -- the same deferred-import reasoning
    # `data_mcp.frames.fetch._fetch_artifact_bytes_uncapped` already gives
    # for its own `artifact_link` import.
    from data_mcp.export.artifact_resource import artifact_link  # noqa: PLC0415

    key = _TableKey(artifact.artifact_digest, expected_series, continuing)
    if (held := _TABLES.get(key)) is not None:
        return held

    async def fetch() -> pa.Table:
        link = await artifact_link(subject_id, content_version, artifact.artifact_digest)
        # `Accept-Encoding: identity` is what keeps `_read_bounded`'s cap exact.
        async with get_client().stream_link(
            link,
            timeout_s=_FETCH_TIMEOUT_S,
            headers={"Accept-Encoding": "identity"},
            transport=transport,
        ) as response:
            fetched = await _read_bounded(response, max_bytes=artifact.bytes)
        computed_digest = f"sha256:{hashlib.sha256(fetched).hexdigest()}"
        if computed_digest != artifact.artifact_digest:
            raise SeriesStatisticsSchemaError(
                "fetched artifact bytes do not hash to the advertised artifact_digest "
                f"{artifact.artifact_digest!r}; computed {computed_digest!r}"
            )
        table = _read(fetched, expected_series=expected_series, continuing=continuing)
        _TABLES.put(key, table)
        return table

    # A caller with no time left starts no fetch it could not wait for.
    if deadline is not None and deadline.remaining() <= 0:
        raise TimeoutError("the call's deadline passed before the statistics fetch started")
    # A miss joins the fetch in flight for its table through its own link, which
    # `_FLIGHT_TIMEOUT_S` bounds, and waits for it until its own deadline. Shielded,
    # so a caller giving up leaves the fetch to the others.
    return await _TABLES.fetched(
        _FlightKey(key, subject_id, content_version, transport, current_surface()),
        fetch,
        seconds=deadline.remaining() if deadline is not None else None,
    )


async def _read_bounded(response: httpx2.Response, *, max_bytes: int) -> bytes:
    """Read a streamed `response`'s body, refusing before it is buffered in full once
    it exceeds `max_bytes`.

    `artifact.bytes` is apis' own advertised size for the artifact the link
    names; a body that outgrows it is refused chunk by chunk, so an
    artifact whose advertised size understates what apis actually stored
    never gets fully read into memory here. The request must carry
    `Accept-Encoding: identity`, which keeps the response uncompressed, so a chunk
    `aiter_bytes` yields is never larger than the bytes read off the wire for it --
    with compression allowed, a small compressed read could decode into a chunk
    that alone exceeds `max_bytes`, checked only after it was already appended. A
    `Content-Length` over `max_bytes` is refused before any of the body is read at
    all.
    """
    response.raise_for_status()
    content_length = response.headers.get("Content-Length")
    if content_length is not None and int(content_length) > max_bytes:
        raise SeriesStatisticsSchemaError(
            f"the response declared Content-Length={content_length}, over the "
            f"artifact's advertised size of {max_bytes} byte(s)"
        )
    fetched = bytearray()
    async for chunk in response.aiter_bytes():
        if len(fetched) + len(chunk) > max_bytes:
            raise SeriesStatisticsSchemaError(
                f"downloaded body exceeded the artifact's advertised size of {max_bytes} byte(s)"
            )
        fetched += chunk
    return bytes(fetched)


def _read(data: bytes, *, expected_series: int | None, continuing: str | None) -> pa.Table:
    """Read `data` as a `series-statistics/1` Parquet file into a checked table.

    Checked against the file's own `dfo.schema` metadata, then, with nothing
    `continuing` the series, its Parquet-metadata row count against
    `expected_series`, before any column is read -- a caller trusting the
    wrong schema version or row count would otherwise misread every column
    silently, or pay to read rows a mismatched count already disqualifies,
    instead of refusing. `ParquetFile.metadata.num_rows` and `.schema_arrow`'s
    own key-value metadata both read off the file's footer, so both checks run
    without decompressing a single column. With a `continuing` method a
    series may hold two rows, so its series are counted from the rows read
    (`_series_count`) and checked against `expected_series` after them.

    The columns are then cast to `SERIES_STATISTICS_ARROW_SCHEMA`, which
    refuses a missing column, a value its type cannot hold (a fractional
    `observations`, say) and a null in a non-nullable top-level or struct
    field; a null `entities` element reads back from Parquet with null
    struct fields, so it is refused too. A `facet` that is not a JSON object
    of `SeriesStatisticsModel.facet`'s shape is checked here as well, once
    per distinct string. Every one of these is a
    `SeriesStatisticsSchemaError`, the one error type this module's callers
    catch, so a row that would fail to become a `SeriesStatisticsModel` fails
    the table the same way.
    """
    parquet_file = pq.ParquetFile(io.BytesIO(data))
    metadata = parquet_file.schema_arrow.metadata or {}
    raw_schema = metadata.get(_SCHEMA_METADATA_KEY)
    schema_name = raw_schema.decode("utf-8") if raw_schema is not None else None
    if schema_name != SERIES_STATISTICS_SCHEMA:
        raise SeriesStatisticsSchemaError(
            f"expected dfo.schema={SERIES_STATISTICS_SCHEMA!r} metadata, got {schema_name!r}"
        )
    num_rows = parquet_file.metadata.num_rows
    if expected_series is not None and continuing is None and num_rows != expected_series:
        raise SeriesStatisticsSchemaError(
            f"the series-statistics/1 artifact carries {num_rows} row(s), but "
            f"the manifest named {expected_series}"
        )
    try:
        # `pa.ArrowInvalid` and `json.JSONDecodeError` are both `ValueError`s.
        table = parquet_file.read(columns=SERIES_STATISTICS_ARROW_SCHEMA.names).cast(
            SERIES_STATISTICS_ARROW_SCHEMA
        )
        for facet in array_kernel("unique", table.column("facet").combine_chunks()).to_pylist():
            _FACET.validate_python(json.loads(facet))
    except (ValueError, TypeError, ValidationError) as exc:
        raise SeriesStatisticsSchemaError(
            f"the series-statistics/1 artifact does not fit its schema: {exc}"
        ) from exc
    if (
        expected_series is not None
        and continuing is not None
        and (series := _series_count(table, continuing=continuing)) != expected_series
    ):
        raise SeriesStatisticsSchemaError(
            f"the series-statistics/1 artifact carries {num_rows} row(s) holding "
            f"{series} series, but the manifest named {expected_series}"
        )
    return table


def _series_count(table: pa.Table, *, continuing: str) -> int:
    """The series `table`'s rows hold, counted as apis' producer counts them
    (`materialise.statistics._FiguresFold`, by `series_index`'s rule)."""
    count = scalar_kernel("count_distinct", series_index(table, continuing=continuing)).as_py()
    assert isinstance(count, int)
    return count


def series_index(table: pa.Table, *, continuing: str | None) -> pa.Array:
    """The series each row of `table` belongs to, as the position of its series'
    head row: a row of the `continuing` method belongs to the first row of
    another method holding the same variable, entities and facet apart from
    `measurementMethod`, as apis' producer folds them
    (`materialise.statistics._FiguresFold`). Every other row heads its own
    series, so with nothing `continuing` each row is its own.

    Computed on integer codes, one per distinct `stat_var`, entities list
    (its elements in order) and facet apart from its method, the facet read
    as JSON once per distinct string. `continued_series` applies the same
    rule to models through `_series_identity`.

    Raises:
        TypeError: a row's `facet` or `entities` is null.
        ValueError: a `facet` is not JSON.
        AttributeError: a `facet` is JSON but not an object.
    """
    rest_codes, methods = _facet_codes(_combined(table.column("facet")))
    entities = _combined(table.column("entities"))
    if entities.null_count:
        raise TypeError("a series-statistics row has null entities")
    positions = pa.array(range(table.num_rows), pa.int64())
    if continuing is None:
        return positions
    identity = _pair_codes(
        _pair_codes(_dense(_combined(table.column("stat_var"))), _entity_list_codes(entities)),
        rest_codes,
    )
    continues = array_kernel(
        "fill_null", array_kernel("equal", methods, pa.scalar(continuing, pa.string())), False
    )
    leads = (
        pa.table({"identity": identity, "row": positions})
        .filter(array_kernel("invert", continues))
        .group_by("identity", use_threads=False)
        .aggregate([("row", "min")])
    )
    lead = array_kernel(
        "take",
        leads.column("row_min").combine_chunks(),
        array_kernel("index_in", identity, value_set=leads.column("identity").combine_chunks()),
    )
    return array_kernel("if_else", continues, array_kernel("coalesce", lead, positions), positions)


def _facet_codes(facets: pa.Array) -> tuple[pa.Array, pa.Array]:
    """Per row of `facets`: a dense code for the facet apart from its
    `measurementMethod`, and that method (null when not a string), each
    decoded once per distinct facet string as `_series_identity` reads it."""
    if facets.null_count:
        raise TypeError("a series-statistics row has a null facet")
    encoded = array_kernel("dictionary_encode", facets)
    assert isinstance(encoded, pa.DictionaryArray)
    rests: list[str] = []
    methods: list[str | None] = []
    for text in encoded.dictionary.to_pylist():
        facet = json.loads(text)
        rest = {key: value for key, value in facet.items() if key != "measurementMethod"}
        rests.append(json.dumps(rest, sort_keys=True))
        method = facet.get("measurementMethod")
        methods.append(method if isinstance(method, str) else None)
    return (
        array_kernel("take", _dense(pa.array(rests, pa.string())), encoded.indices),
        array_kernel("take", pa.array(methods, pa.string()), encoded.indices),
    )


def _entity_list_codes(entities: pa.Array) -> pa.Array:
    """A dense code per entities list: lists share a code exactly when they hold
    equal elements, nulls included, in the same order.

    Pairs the list's length with its element at each position in turn, so a
    table of two-entity lists costs two passes.
    """
    assert isinstance(entities, pa.ListArray | pa.LargeListArray)
    elements = _struct_codes(entities.flatten())
    lengths = array_kernel("cast", array_kernel("list_value_length", entities), pa.int64())
    starts = array_kernel("subtract", array_kernel("cumulative_sum", lengths), lengths)
    codes = _dense(lengths)
    for position in range(scalar_kernel("max", lengths).as_py() or 0):
        offset = pa.scalar(position, pa.int64())
        at = array_kernel(
            "if_else",
            array_kernel("greater", lengths, offset),
            array_kernel("add", starts, offset),
            pa.scalar(None, pa.int64()),
        )
        codes = _pair_codes(codes, _dense(array_kernel("take", elements, at)))
    return codes


def _struct_codes(values: pa.Array) -> pa.Array:
    """A dense code per struct of `values`: equal codes for equal fields, with a
    null struct apart from one whose fields are all null."""
    assert isinstance(values, pa.StructArray)
    codes = _dense(array_kernel("is_valid", values))
    for field in values.flatten():
        codes = _pair_codes(codes, _dense(field))
    return codes


def _dense(values: pa.Array) -> pa.Array:
    """`values` as dense `int64` codes, null its own code."""
    encoded = array_kernel("dictionary_encode", values, null_encoding="encode")
    assert isinstance(encoded, pa.DictionaryArray)
    return array_kernel("cast", encoded.indices, pa.int64())


def _pair_codes(left: pa.Array, right: pa.Array) -> pa.Array:
    """A dense code per row for the pair of two dense code arrays, each
    below the row count, so the combined key stays inside `int64`."""
    if not len(right):
        return right
    width = pa.scalar(len(right), pa.int64())
    return _dense(array_kernel("add", array_kernel("multiply", left, width), right))


def _combined(values: pa.Array | pa.ChunkedArray) -> pa.Array:
    return values.combine_chunks() if isinstance(values, pa.ChunkedArray) else values


class ContinuedSeries(NamedTuple):
    """One series of a statistics file: its `reported` row, and the row of the
    method continuing it past its end, or `None` when nothing continues it."""

    reported: SeriesStatisticsModel
    estimates: SeriesStatisticsModel | None


def continued_series(
    rows: Sequence[SeriesStatisticsModel], *, continuing: str | None
) -> list[ContinuedSeries]:
    """`rows` as series, by `series_index`'s rule, in the order of their head rows."""
    heads = _series_heads(
        [
            _series_identity(
                row.stat_var,
                [{"role": entity.role, "ref": entity.ref} for entity in row.entities],
                row.facet,
            )
            for row in rows
        ],
        continuing=continuing,
    )
    estimates = {head: rows[index] for index, head in enumerate(heads) if head != index}
    return [
        ContinuedSeries(reported=row, estimates=estimates.get(index))
        for index, row in enumerate(rows)
        if heads[index] == index
    ]


def _series_heads(keys: Sequence[tuple[str, str | None]], *, continuing: str | None) -> list[int]:
    """The head row of each row's series, given each row's `_series_identity`
    (`continued_series`'s rule, which `series_index` computes on codes)."""
    leads: dict[str, int] = {}
    for index, (identity, method) in enumerate(keys):
        if continuing is None or method != continuing:
            leads.setdefault(identity, index)
    return [
        leads.get(identity, index) if continuing is not None and method == continuing else index
        for index, (identity, method) in enumerate(keys)
    ]


def _series_identity(
    stat_var: str, entities: Sequence[Mapping[str, str]], facet: Mapping[str, Any]
) -> tuple[str, str | None]:
    """A statistics row's series apart from its method, as a comparable string, and
    its `measurementMethod`."""
    rest = {key: value for key, value in facet.items() if key != "measurementMethod"}
    identity = json.dumps([stat_var, list(entities), rest], sort_keys=True)
    method = facet.get("measurementMethod")
    return identity, method if isinstance(method, str) else None


def series_statistics_table(series: Sequence[SeriesStatisticsModel]) -> pa.Table:
    """`series` as a `SERIES_STATISTICS_ARROW_SCHEMA` table, one row each: what
    `fetch_series_statistics_table` would read from an artifact holding them,
    for a caller that has the series and no artifact (a scripted run, a test).
    """
    return pa.Table.from_pylist(
        [
            {
                "stat_var": one.stat_var,
                "entities": [{"role": entity.role, "ref": entity.ref} for entity in one.entities],
                "facet": json.dumps(one.facet, sort_keys=True),
                "observations": one.observations,
                "first_value": one.first.value,
                "latest_value": one.latest.value,
                "minimum_value": one.minimum.value,
                "maximum_value": one.maximum.value,
                "first_period": one.first.period,
                "latest_period": one.latest.period,
                "minimum_period": one.minimum.period,
                "maximum_period": one.maximum.period,
                "change_absolute": one.change.absolute if one.change is not None else None,
                "change_percent": one.change.percent if one.change is not None else None,
            }
            for one in series
        ],
        schema=SERIES_STATISTICS_ARROW_SCHEMA,
    )


def _row_to_model(row: dict[str, Any]) -> SeriesStatisticsModel:
    change = None
    if row["change_absolute"] is not None:
        change = SeriesChangeModel(absolute=row["change_absolute"], percent=row["change_percent"])
    return SeriesStatisticsModel(
        stat_var=row["stat_var"],
        entities=[SeriesEntityModel(role=e["role"], ref=e["ref"]) for e in row["entities"]],
        facet=json.loads(row["facet"]),
        observations=row["observations"],
        first=StatPointModel(value=row["first_value"], period=row["first_period"]),
        latest=StatPointModel(value=row["latest_value"], period=row["latest_period"]),
        minimum=StatPointModel(value=row["minimum_value"], period=row["minimum_period"]),
        maximum=StatPointModel(value=row["maximum_value"], period=row["maximum_period"]),
        change=change,
    )
