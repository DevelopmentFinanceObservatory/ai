"""The one client of dfo-apis' derived datasets: a calculation over stored datasets, built
and read through `/v2`.

`build_derived` posts a derive body to `POST /v2/datasets` (route 5), builds the dataset it
answers (`common.apis.versions`), and returns the version's facts as a `DerivedVersion`.
`derived_rows` reads the version's rows. A caller that keeps frames of its own, such as
data-mcp's frame store, fetches the file itself (`versions.fetch_file`), and one that also
requests the version itself posts with `post_derived` and reads the facts with
`derived_version`.

A saved input names an exact dataset and version. An input that names just a dataset
can move between the read and the build. `DerivedVersion.moved` names each such input.
The definition dfo-apis answers sorts
the steps' keys and fills in their defaults, so it is not held to the body posted.
"""

from __future__ import annotations

import asyncio
import io
import logging
from collections.abc import AsyncGenerator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from typing import Any

import httpx2
import pyarrow as pa
import pyarrow.parquet as pq
from dfo_frame_grammar import (
    TIME_PERIOD_COLUMN,
    UNIT_COLUMN,
    VALUE_COLUMN,
    Frame,
    FrameError,
    UnitCell,
    derive_columns,
    frame_sha256,
    unit_cells,
    unit_codes,
)

from common.apis.errors import ApisCallError
from common.apis.parsers import text
from common.apis.versions import (
    AnswerUnusable,
    ApisSender,
    Sleep,
    VersionUnread,
    canonical_format,
    check_file,
    fetch_file,
    file_link,
    json_object,
    post_version_request,
    read_version,
    version_answered,
    wait_s,
)
from common.http import default_sleep
from common.materialisation.frame_codec import frame_from_verified_parquet_bytes
from common.mcp.warning_text import model_detail
from common.reading.share_amounts import (
    AMOUNT_COLUMNS,
    ShareAmounts,
    ShareRow,
    amounts_of,
    stated_amounts,
)
from common.service.call_limit import CallDeadline
from common.service.row_budget import row_budget

logger = logging.getLogger(__name__)

DATASETS_ROUTE = "/v2/datasets"

# The warning of a step that left members out of its rows.
MEMBERS_LEFT_OUT = "members_left_out"
# The warning of a result calculated from a later version of its data than the caller read. It
# holds for one call, so a version's own warnings never state it.
DATASET_MOVED = "dataset_moved"

# The member of a derived version's facts that names the group totals its inputs were read
# without, empty where they held none.
PARTY_TOTALS_LEFT_OUT = "party_totals_left_out"

# How close to its deadline a call ends for want of time. A timer may fire a clock tick early.
_CLOCK_SLACK_S = 0.05

# The columns every frame may hold. Any other is a role, which keys the frame's lines.
_GRAMMAR_COLUMNS = frozenset(derive_columns((), reporting_organisation=True))


_NOT_IN_TIME = "dfo-apis did not build the calculation in time"


class BuildTimedOut(VersionUnread):
    """The call's deadline passed before dfo-apis answered."""


class RowsOverCeiling(VersionUnread):
    """The version holds more rows than the caller reads."""

    def __init__(self, *, rows: int, max_rows: int) -> None:
        self.rows = rows
        self.max_rows = max_rows
        super().__init__(f"the data holds {rows:,} rows, over the {max_rows:,} this service reads")


@dataclass(frozen=True, kw_only=True)
class InputVersion:
    """One input of a derived dataset: the version the build used, and the one the caller
    read, `None` where it named none. `build_derived` states `read` by the id dfo-apis has for
    it now, so an identity version 1 id mapped to the built version is no move."""

    name: str
    dataset_id: str
    built: str
    read: str | None

    @property
    def moved(self) -> bool:
        """Whether the build used another version than the caller read."""
        return self.read is not None and self.read != self.built


@dataclass(frozen=True, kw_only=True)
class DerivedWarning:
    """A warning of the version, its `detail` as a model reads it
    (`common.mcp.warning_text.model_detail`). `params` holds the values it names. `inputs`
    names the inputs of the calculation that carry the warning, which it passes on: the step
    and the input in `params` are then names in the definition of that input. Empty for a
    warning of the calculation's own build."""

    code: str
    severity: str | None
    detail: str | None
    params: Mapping[str, Any] = field(default_factory=dict)
    inputs: tuple[str, ...] = ()


@dataclass(frozen=True, kw_only=True)
class LabelledMember:
    id: str
    label: str | None


@dataclass(frozen=True, kw_only=True)
class MembersLeftOut:
    """The members one step left out of its rows (`MEMBERS_LEFT_OUT`). `kind` says why, such
    as `total` or `residual`."""

    kind: str | None
    step: str | None
    params: Mapping[str, Any]
    members: tuple[LabelledMember, ...]


@dataclass(frozen=True, kw_only=True)
class ResolvedPeriods:
    """What the relative periods of the steps resolved to: the latest `period`, the `rule`
    that chose it, the series `left_out` for holding no value there, each by its label and by
    its input, `None` for a pair of two inputs, and the start of each growth that states none (`starts`, by step)."""

    period: str | None
    rule: str | None
    left_out: tuple[tuple[str | None, str], ...]
    starts: Mapping[str, str]


@dataclass(frozen=True, kw_only=True)
class DerivedVersion:
    """A built version of a derived dataset. `members_left_out` is of its own steps, and none
    that an input passed on. `facts` is dfo-apis' whole answer, which holds
    the sentence, series, coverage and citation where it states them."""

    dataset_id: str
    version_id: str
    inputs: tuple[InputVersion, ...]
    warnings: tuple[DerivedWarning, ...]
    members_left_out: tuple[MembersLeftOut, ...]
    resolved_periods: ResolvedPeriods | None
    facts: Mapping[str, Any]

    @property
    def moved(self) -> tuple[InputVersion, ...]:
        """The inputs the build read at another version than the caller did."""
        return tuple(read for read in self.inputs if read.moved)


@dataclass(frozen=True, kw_only=True)
class DerivedRows:
    """The rows of a derived version. `keys` are the role columns, which with the variable
    and the period name a row, and `units` each distinct unit the rows hold, in row order,
    `None` standing for rows that have none."""

    frame: Frame
    columns: tuple[str, ...]
    keys: tuple[str, ...]
    units: tuple[UnitCell | None, ...]

    @property
    def unit(self) -> UnitCell | None:
        """The unit every row has, `None` where they differ or have none."""
        return self.units[0] if len(self.units) == 1 else None


@dataclass(frozen=True, kw_only=True)
class PostedDerive:
    """A stored calculation: its dataset, the dataset each of its inputs names in the
    stored definition, where dfo-apis has mapped a version 1 id to its own, and the steps
    that definition states, empty where it states none."""

    dataset_id: str
    inputs: Mapping[str, str]
    steps: tuple[Mapping[str, Any], ...] = ()


def reads_parties_alone(facts: Mapping[str, Any]) -> bool:
    """Whether the derived version with `facts` was computed without the group totals of each
    provider or recipient its inputs leave unstated. One computed over them does not state so,
    and its figures can count money twice."""
    return PARTY_TOTALS_LEFT_OUT in facts


async def build_derived(
    sender: ApisSender,
    derive: Mapping[str, Any],
    *,
    read: Mapping[str, str],
    deadline: CallDeadline,
    sleep: Sleep = default_sleep,
) -> DerivedVersion:
    """Post `derive` (`{inputs, steps}`) and build the latest version of the dataset it
    states. `read` holds, by input name, the version the caller read of each input.

    The version request waits for the build, and a job that outlasts it is followed, both
    until `deadline`. An input built at another version than the one read costs one more
    request, for the id dfo-apis has for the version read (`_mapped`).

    Raises:
        ValueError: An input is malformed, or `read` conflicts with the inputs.
        ApisCallError: dfo-apis refused a call. Its `problem` keeps the code, cause and
            pointer.
        BuildFailed: The build job ended in a problem, which it keeps the same way.
        StillBuilding: The build had not ended by `deadline`. The same call joins it.
        BuildTimedOut: `deadline` passed before dfo-apis answered.
        VersionUnread: Any other failure of `common.apis.versions`.
    """
    names = _derive_inputs(derive)
    if unknown := sorted(read.keys() - names):
        raise ValueError(f"read names inputs the calculation lacks: {', '.join(unknown)}")
    if any(
        isinstance(bound, Mapping) and name in read and read[name] != bound["version"]
        for name, bound in derive["inputs"].items()
    ):
        raise ValueError("a fixed input differs from the version read")
    try:
        async with asyncio.timeout(max(deadline.remaining(), 0.0)):
            posted = await post_derived(sender, derive, deadline=deadline)
            # dfo-apis refuses an anonymous caller a build it is not asked to wait for.
            if (wait := wait_s(deadline)) < 1:
                raise BuildTimedOut("too little of the call is left to build the calculation")
            response = await post_version_request(
                sender, posted.dataset_id, wait=wait, deadline=deadline
            )
            facts = await version_answered(sender, response, deadline=deadline, sleep=sleep)
    except TimeoutError as exc:
        raise BuildTimedOut(_NOT_IN_TIME) from exc
    except ApisCallError as exc:
        # The client bounds each call by the same deadline, so its timer can fire first.
        if exc.status is None and deadline.remaining() <= _CLOCK_SLACK_S:
            raise BuildTimedOut(_NOT_IN_TIME) from exc
        raise
    version = derived_version(facts, inputs=posted.inputs, read=read)
    for item in version.inputs:
        bound = derive["inputs"][item.name]
        if isinstance(bound, Mapping) and item.built != bound["version"]:
            raise AnswerUnusable("the calculation did not build the fixed input version")
    if not version.moved:
        return version
    inputs = [
        await _mapped(sender, each, bound, deadline=deadline)
        if isinstance(bound := derive["inputs"][each.name], str)
        else each
        for each in version.inputs
    ]
    return replace(version, inputs=tuple(inputs))


async def _mapped(
    sender: ApisSender, source: InputVersion, dataset_id: str, *, deadline: CallDeadline
) -> InputVersion:
    """`source` with the version read from `dataset_id` by the id dfo-apis has for it: the one
    its facts state, after any redirect to a kept version. The calculation is built by now, so
    a read dfo-apis does not answer leaves `source` as it is, and counts as a move."""
    if source.read is None or not source.moved:
        return source
    try:
        async with asyncio.timeout(max(deadline.remaining(), 0.0)):
            facts = await read_version(sender, dataset_id, source.read, deadline=deadline)
    except (ApisCallError, VersionUnread, TimeoutError):
        return source
    return replace(source, read=str(facts["id"]))


def _derive_inputs(derive: Mapping[str, Any]) -> frozenset[str]:
    inputs = derive.get("inputs")
    if not isinstance(inputs, Mapping) or not inputs:
        raise ValueError("a calculation needs at least one input")
    for name, bound in inputs.items():
        if isinstance(bound, str) and bound:
            continue
        if (
            isinstance(bound, Mapping)
            and set(bound) == {"dataset", "version"}
            and isinstance(bound["dataset"], str)
            and bool(bound["dataset"])
            and isinstance(bound["version"], str)
            and bool(bound["version"])
        ):
            continue
        raise ValueError(f"invalid input {name}")
    return frozenset(inputs)


async def post_derived(
    sender: ApisSender, derive: Mapping[str, Any], *, deadline: CallDeadline
) -> PostedDerive:
    """Post `derive`, which stores the dataset it states and builds nothing, for a caller
    that requests the version itself.

    Raises:
        ValueError: An input is malformed.
        ApisCallError: dfo-apis refused the calculation.
        AnswerUnusable: The answer is no derived dataset over those inputs.
    """
    _derive_inputs(derive)
    response = await sender.request(
        "POST",
        DATASETS_ROUTE,
        route=DATASETS_ROUTE,
        json={"derive": dict(derive)},
        retry=False,
        deadline=deadline,
    )
    dataset = json_object(response, what="derived dataset")
    dataset_id, definition = text(dataset.get("id")), dataset.get("definition")
    if dataset_id is None or dataset.get("kind") != "derived" or not isinstance(definition, dict):
        raise AnswerUnusable("the answer to the calculation is no derived dataset")
    stored = definition.get("inputs")
    stated = stored if isinstance(stored, dict) else {}
    datasets = {
        name: text(bound.get("dataset")) if isinstance(bound, dict) else text(bound)
        for name, bound in stated.items()
    }
    if (
        datasets.keys() != derive["inputs"].keys()
        or None in datasets.values()
        or any(
            (isinstance(bound, Mapping) and stated.get(name) != bound)
            or (isinstance(bound, str) and not isinstance(stated.get(name), str))
            for name, bound in derive["inputs"].items()
        )
    ):
        raise AnswerUnusable("the stored calculation has other inputs than the one posted")
    steps = definition.get("steps")
    return PostedDerive(
        dataset_id=dataset_id,
        inputs={name: bound for name, bound in datasets.items() if bound is not None},
        steps=tuple(steps) if isinstance(steps, list) else (),
    )


def derived_version(
    facts: Mapping[str, Any], *, inputs: Mapping[str, str], read: Mapping[str, str]
) -> DerivedVersion:
    """The version `facts` states, built over `inputs` (`PostedDerive.inputs`), where `read`
    holds, by input name, the version the caller read of each input.

    Raises:
        AnswerUnusable: The facts are outside the contract.
    """
    try:
        return _version(facts, datasets=inputs, read=read)
    except (AttributeError, KeyError, TypeError) as exc:
        raise AnswerUnusable("the version facts are outside the contract") from exc


def derivation_of(facts: Mapping[str, Any]) -> dict[str, Any] | None:
    """What the version `facts` states of a calculation says of how it was made, for its
    frame's trace (`common.materialisation.trace.MaterialisationTrace.derivation`). `None`
    for a version of a base dataset, which names no inputs."""
    if not facts.get("inputs"):
        return None
    stated = ("inputs", "data_built_at", "resolved_periods", "warnings")
    return {name: facts[name] for name in stated if facts.get(name)}


def _version(
    facts: Mapping[str, Any], *, datasets: Mapping[str, str], read: Mapping[str, str]
) -> DerivedVersion:
    version_id, built = text(facts.get("id")), facts.get("inputs")
    if version_id is None or not isinstance(built, Mapping) or built.keys() != datasets.keys():
        raise AnswerUnusable("the built version does not name the version of each input it read")
    warnings = tuple(
        DerivedWarning(
            code=str(entry["code"]),
            severity=text(entry.get("severity")),
            detail=model_detail(entry),
            params=entry.get("params") or {},
            inputs=tuple(map(str, entry.get("inputs") or ())),
        )
        for entry in facts.get("warnings") or ()
    )
    return DerivedVersion(
        dataset_id=str(facts["dataset"]["id"]),
        version_id=version_id,
        inputs=tuple(
            InputVersion(name=name, dataset_id=bound, built=str(built[name]), read=read.get(name))
            for name, bound in datasets.items()
        ),
        warnings=warnings,
        members_left_out=tuple(
            _left_out(warning.params)
            for warning in warnings
            if warning.code == MEMBERS_LEFT_OUT and not warning.inputs
        ),
        resolved_periods=_resolved_periods(facts.get("resolved_periods")),
        facts=facts,
    )


def _left_out(params: Mapping[str, Any]) -> MembersLeftOut:
    return MembersLeftOut(
        kind=text(params.get("kind")),
        step=text(params.get("step")),
        params=params,
        members=tuple(
            LabelledMember(id=str(member["id"]), label=text(member.get("label")))
            for member in params.get("members") or ()
        ),
    )


def _resolved_periods(stated: Mapping[str, Any] | None) -> ResolvedPeriods | None:
    if not stated:
        return None
    return ResolvedPeriods(
        period=text(stated.get("period")),
        rule=text(stated.get("rule")),
        left_out=tuple(
            (text(entry.get("input")), str(entry["label"]))
            for entry in stated.get("left_out") or ()
        ),
        starts=stated.get("from") or {},
    )


@asynccontextmanager
async def derived_rows(
    sender: ApisSender,
    version: DerivedVersion,
    *,
    max_rows: int,
    deadline: CallDeadline,
    storage: httpx2.AsyncBaseTransport | None = None,
) -> AsyncGenerator[DerivedRows]:
    """The rows of `version`, read from its canonical file and held to the digests its facts
    state. The rows are claimed from the process's row budget (`common.service.row_budget`)
    before they are decoded and until the block ends, so read them inside it. `storage`
    replaces the network for the file store's GET.

    Raises:
        RowsOverCeiling: The version holds more than `max_rows` rows.
        RowBudgetExhausted: The rows do not fit beside those other calls hold.
        FileUnread: The file store did not serve the file by `deadline`.
        AnswerUnusable: The file is not the version's frame.
        ApisCallError: dfo-apis refused the call.
    """
    facts = version.facts
    stated = (facts.get("coverage") or {}).get("rows")
    if type(stated) is int and stated > max_rows:
        raise RowsOverCeiling(rows=stated, max_rows=max_rows)
    file_format = canonical_format(facts)
    data = await fetch_file(
        sender,
        file_link(facts, file_format, dataset=version.dataset_id, cv=version.version_id),
        deadline=deadline,
        storage=storage,
    )
    check_file(data, facts, file_format=file_format)
    try:
        rows = pq.ParquetFile(io.BytesIO(data)).metadata.num_rows
    except pa.ArrowException as exc:
        raise AnswerUnusable(f"the version's file is no Parquet file: {exc}") from exc
    if rows > max_rows:
        raise RowsOverCeiling(rows=rows, max_rows=max_rows)
    with row_budget().claim(rows):
        try:
            frame = frame_from_verified_parquet_bytes(data)
            rows_sha256 = frame_sha256(frame)
        except (FrameError, pa.ArrowException, KeyError) as exc:
            raise AnswerUnusable(f"the version's file is no canonical frame: {exc}") from exc
        if rows_sha256 != facts.get("rows_sha256"):
            raise AnswerUnusable("the file's rows do not hash to the version's rows_sha256")
        unit = frame.table.column(UNIT_COLUMN)
        yield DerivedRows(
            frame=frame,
            columns=tuple(frame.columns),
            keys=tuple(name for name in frame.columns if name not in _GRAMMAR_COLUMNS),
            units=tuple(unit_cells(unit, unit_codes(unit))),
        )


async def share_amounts(
    sender: ApisSender,
    version: DerivedVersion,
    rows: DerivedRows,
    *,
    past_preview: bool,
    timeout_s: float,
    deadline: CallDeadline,
    storage: httpx2.AsyncBaseTransport | None = None,
) -> ShareAmounts | None:
    """The amounts each of the version's `rows` was divided from, `None` where they are not those
    of a share. The preview states them for the first rows, and the version's Parquet file, which
    has the frame's rows in its order, for all: with `past_preview` it is read where the preview
    stops short. The preview's stand where the file is not read within `timeout_s`."""
    facts = version.facts
    stated = stated_amounts(facts)
    if stated is None or stated.whole or not past_preview:
        return stated
    try:
        async with asyncio.timeout(timeout_s):
            link = file_link(facts, "parquet", dataset=version.dataset_id, cv=version.version_id)
            data = await fetch_file(sender, link, deadline=deadline, storage=storage)
        check_file(data, facts, file_format="parquet")
        cells = pq.read_table(io.BytesIO(data), columns=list(AMOUNT_COLUMNS))
        if cells.shape != (rows.frame.num_rows, len(AMOUNT_COLUMNS)):
            raise AnswerUnusable("the Parquet file does not have two amounts for each row")
    except (ApisCallError, VersionUnread, TimeoutError, pa.ArrowException):
        logger.warning("the amounts of %s were not read", version.dataset_id, exc_info=True)
        return stated
    pairs = zip(*(cells.column(name).to_pylist() for name in AMOUNT_COLUMNS), strict=True)
    points = zip(
        rows.frame.table.column(TIME_PERIOD_COLUMN).to_pylist(),
        rows.frame.table.column(VALUE_COLUMN).to_pylist(),
        strict=True,
    )
    return replace(
        stated,
        rows=tuple(
            ShareRow(period, value, amounts_of(pair))
            for (period, value), pair in zip(points, pairs, strict=True)
        ),
        whole=True,
    )
