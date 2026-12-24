"""Run a single-period public ranking on the dataset whose version the caller fetched."""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

import pyarrow as pa
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.record_verdict import RecordVerdict, Verdict, frame_verdict
from common.mcp.meta_keys import RESULT_CAVEATS_META_KEY
from common.mcp.refusal import RetryMode
from common.reading.figures import unit_reading
from common.service.call_limit import current_call_deadline
from data_mcp.get_data import version_path
from dfo_analysis_engine.vocabulary.place_type import IDENTITY_KEY_AXES, enrichment_role
from dfo_frame_grammar import STATUS_COLUMN, array_kernel, scalar_kernel, unit_codes
from dfo_frame_grammar.grammar import TIME_PERIOD_COLUMN, UNIT_COLUMN, VALUE_COLUMN
from fastmcp.tools.base import ToolResult
from mcp.types import TextContent

from harness.cards.charts.rows import FrameRows, FrameUnread, read_frame
from harness.public_mcp.catalogue import TopN
from harness.public_mcp.ops.answers import (
    REFUSING_VERDICTS,
    frame_not_held,
    record_refusal,
    refused_op,
)
from harness.public_mcp.ops.executor import OpExecutor, OpHandler, OpResult, op_result
from harness.public_mcp.ops.stated import PickRefusal, resolve

logger = logging.getLogger(__name__)

# The place role and every flow party role.
_RANK_ROLES = frozenset(IDENTITY_KEY_AXES)
_YEAR = re.compile(r"[1-9][0-9]{3}")
_MAX_LIMIT = 1000
# The name the derived dataset gives the fetched frame.
_INPUT = "data"
_DIGEST_ROWS = 25
_LATEST_USED = (
    "This ranking uses the latest version of the dataset, not the one the input frame holds, "
    "so its values can differ from that frame's."
)
type RankOp = Literal["rank", "top_n"]


@dataclass(frozen=True)
class _Rank:
    """The ranking a call asks for. `year` and `limit` are None where the call names none: the
    build reads the source's latest version, whose year and members can differ from the frame's."""

    role: str
    year: int | None
    limit: int | None
    ascending: bool

    def definition(self, source: FrameRef) -> dict[str, Any]:
        return {
            "inputs": {_INPUT: source.spec_id},
            "steps": [
                {
                    "as": "ranked",
                    "op": "rank",
                    "input": _INPUT,
                    "by": "value",
                    "order": "asc" if self.ascending else "desc",
                    "period": "latest" if self.year is None else self.year,
                    "limit": _MAX_LIMIT if self.limit is None else self.limit,
                }
            ],
        }


def rank_handler(op: RankOp, legacy: OpHandler) -> OpHandler:
    """Handle a native frame in the public step, preserving the old handler for legacy pairs."""

    async def handler(arguments: Mapping[str, Any], executor: OpExecutor) -> OpResult:
        frame = FrameRef.model_validate(arguments["frame_ref"])
        source = await _ranking_source(op, frame)
        if isinstance(source, OpResult):
            return source
        if source is None:
            return await legacy(arguments, executor)
        return await _native_rank(op, arguments, frame=frame, source=source)

    return handler


async def _ranking_source(op: RankOp, frame: FrameRef) -> FrameRef | OpResult | None:
    """The fixed native version or its refusal. None names the legacy path."""
    pair = frame.model_dump()
    # The API's legacy derived namespace is disjoint from native spec_/cv_ versions.
    if not (frame.spec_id.startswith("spec_") and frame.content_version.startswith("cv_")):
        legacy_derived = frame.spec_id.startswith("ops_") and frame.content_version.startswith(
            "ocv_"
        )
        return None if legacy_derived else frame_not_held(op, pair)
    verdict = await frame_verdict(frame.spec_id, frame.content_version, logger=logger)
    if verdict.verdict in REFUSING_VERDICTS:
        return record_refusal(op, pair, verdict)
    if verdict.verdict is Verdict.UNDECODABLE:
        return refused_op(
            op,
            code="frame_integrity_failed",
            retry_mode=RetryMode.DO_NOT_RETRY,
            message="The fetched frame record could not be decoded.",
            fix=pair,
        )
    if verdict.record is not None:
        return None
    source = verdict.version
    if source and source.spec_id == frame.spec_id and source.content_version.startswith("cv_"):
        return source
    return frame_not_held(op, pair)


async def _native_rank(
    op: RankOp, arguments: Mapping[str, Any], *, frame: FrameRef, source: FrameRef
) -> OpResult:
    role_words = [arguments["by"]] if op == "top_n" else arguments["rank_by"]
    if len(role_words) != 1 or any(
        arguments.get(name)
        for name in (
            "aggregation",
            "partition_by",
            "per_period",
            "unit",
            "place_level",
            "rolling",
            "anchor_key",
            "allow_sparse_breakdowns",
        )
    ):
        return _unsupported(op, "Choose one ranking column and one year without these options.")
    start, end = arguments.get("window_start"), arguments.get("window_end")
    if (start is not None or end is not None) and (
        not isinstance(start, str) or start != end or _YEAR.fullmatch(start) is None
    ):
        return _unsupported(op, "Give the same four-digit year for both window bounds.")
    limit = (
        arguments.get("n", TopN.model_fields["n"].default)
        if op == "top_n"
        else arguments.get("limit")
    )
    shape = await read_frame(
        frame.model_dump(),
        lambda held: _rank_shape(
            held,
            word=role_words[0],
            year=start,
            limit=limit,
            ascending=bool(arguments.get("ascending")),
        ),
    )
    if isinstance(shape, FrameUnread):
        return _unread(op, frame, shape)
    if isinstance(shape, str):
        return _unsupported(op, shape)

    deadline = current_call_deadline()
    assert deadline is not None  # run_steps owns the deadline for every step
    result = await version_path.read_derived_dataset(
        derive=shape.definition(source),
        read={_INPUT: source.content_version},
        deadline=deadline,
    )
    if isinstance(result, ToolResult):
        return op_result(op, result)
    return await _rank_result(op, rank=shape, result=result)


async def _rank_result(
    op: RankOp, *, rank: _Rank, result: version_path.DerivedDatasetRead
) -> OpResult:
    ref = result.ref
    digest = await read_frame(ref.model_dump(), lambda held: _rank_digest(op, held, rank))
    if isinstance(digest, FrameUnread):
        return _unread(op, ref, digest)
    if isinstance(digest, OpResult):
        return digest
    warnings = (
        *(_LATEST_USED for _ in result.version.moved),
        *(warning.detail for warning in result.version.warnings if warning.detail is not None),
    )
    content = [TextContent(type="text", text="\n".join((digest, *warnings)))]
    pair = ref.model_dump()
    return OpResult(
        op=op,
        content=content,
        frame_ref=pair,
        expansion=("rank",),
        meta={RESULT_CAVEATS_META_KEY: list(warnings)},
        structured_content={
            **pair,
            "role_keys": list(result.role_keys),
            "stat_var_count": result.stat_var_count,
        },
    )


def _rank_shape(
    held: FrameRows, *, word: str, year: str | None, limit: int | None, ascending: bool
) -> _Rank | str:
    """Accept inputs for which the API's whole-line rank represents one requested role."""
    table = held.frame.table
    roles = tuple(name for name in held.frame.columns if name in _RANK_ROLES)
    role = resolve(word, roles)
    if isinstance(role, PickRefusal):
        return role.message
    points = table.filter(array_kernel("is_valid", held.frame.column(VALUE_COLUMN)))
    named_year = year
    if year is None:
        periods = array_kernel("unique", points[TIME_PERIOD_COLUMN])
        year = periods[0].as_py() if len(periods) == 1 else None
        if not isinstance(year, str) or _YEAR.fullmatch(year) is None:
            return "Give one calendar year for a frame with more than one period."
    points = points.filter(array_kernel("equal", points[TIME_PERIOD_COLUMN].combine_chunks(), year))
    if not points.num_rows or points[role].null_count or _distinct(points, role) != points.num_rows:
        return f"Rank requires one value per {role} in {year}."
    ignored = {role, TIME_PERIOD_COLUMN, VALUE_COLUMN, STATUS_COLUMN}
    if not _finite(points[VALUE_COLUMN].combine_chunks()) or any(
        _distinct(points, column) > 1
        for column in points.column_names
        if column not in ignored and enrichment_role(column, roles=roles) is None
    ):
        return f"Use one comparable series with finite values across {role} in {year}."
    members = points.num_rows if limit is None else limit
    if type(members) is not int or not 1 <= members <= _MAX_LIMIT:
        return f"Choose a rank limit from 1 to {_MAX_LIMIT}."
    return _Rank(role, None if named_year is None else int(named_year), limit, ascending)


def _distinct(table: pa.Table, column: str) -> int:
    return len(unit_codes(table[column]).first_rows)


def _finite(values: pa.Array) -> bool:
    """Whether every value is present and finite."""
    return len(values) == 0 or (
        not values.null_count
        and bool(scalar_kernel("all", array_kernel("is_finite", values)).as_py())
    )


def _rank_digest(op: RankOp, held: FrameRows, rank: _Rank) -> str | OpResult:
    """The ranking `held` as text, or the refusal of one that is not what `rank` asked for."""
    frame = held.frame
    outside = _invalid_result(
        op, "The ranking returned rows outside the requested role, year or limit."
    )
    periods = frame.periods().cells
    if (
        rank.role not in frame.columns
        or not _finite(frame.column(VALUE_COLUMN))
        or len(periods) != 1
        or periods[0] != str(rank.year or periods[0])
    ):
        return outside
    members = frame.column(rank.role)
    units = frame.cells(UNIT_COLUMN).cells
    if members.null_count or len(frame.cells(rank.role).cells) != frame.num_rows or len(units) > 1:
        return outside
    if rank.limit is None and frame.num_rows >= _MAX_LIMIT:
        return _unsupported(
            op,
            f"The latest version of the dataset has {_MAX_LIMIT} or more members to rank. "
            "Give a limit.",
        )
    ranked = frame.table.select([rank.role, VALUE_COLUMN]).sort_by(
        [
            (VALUE_COLUMN, "ascending" if rank.ascending else "descending"),
            (rank.role, "ascending"),
        ]
    )
    ordered = ranked[VALUE_COLUMN]
    if (
        rank.limit is not None
        and ranked.num_rows > rank.limit
        and ordered[rank.limit - 1].as_py() != ordered[-1].as_py()
    ):
        return outside
    lines = [f"Ranked {ranked.num_rows} members by {rank.role} in {periods[0]}."]
    if units and (unit := unit_reading(units[0])).label:
        scale = f" in multiples of {unit.scale:g}" if unit.scale != 1 else ""
        lines.append(f"Unit: {unit.label}{scale}.")
    previous = None
    position = 0
    for offset, row in enumerate(ranked.slice(0, _DIGEST_ROWS).to_pylist(), 1):
        value = row[VALUE_COLUMN]
        if value != previous:
            position = offset
            previous = value
        lines.append(f"{position}. {row[rank.role]} · {value}")
    if ranked.num_rows > _DIGEST_ROWS:
        lines.append(f"The frame holds all {ranked.num_rows} ranked members.")
    return "\n".join(lines)


def _unsupported(op: RankOp, detail: str) -> OpResult:
    return refused_op(
        op,
        code="derived_input_unusable",
        retry_mode=RetryMode.CORRECT_AND_RETRY,
        message=detail,
        fix={},
    )


def _invalid_result(op: RankOp, detail: str) -> OpResult:
    return refused_op(
        op,
        code="upstream_error",
        retry_mode=RetryMode.DO_NOT_RETRY,
        message=detail,
        fix={},
    )


def _unread(op: RankOp, frame: FrameRef, unread: FrameUnread) -> OpResult:
    if unread.passes:
        return record_refusal(
            op,
            frame.model_dump(),
            RecordVerdict(verdict=Verdict.RETRY, service="frame-store"),
        )
    return frame_not_held(op, frame.model_dump())
