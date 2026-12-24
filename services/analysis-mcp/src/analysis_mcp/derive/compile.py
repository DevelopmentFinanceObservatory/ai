"""Analysis verbs over `/v2` datasets, compiled to the one derived definition that computes
them.

`compile_derive` takes the verbs of one unit, an approved plan group or one `run_steps`
call, as a graph of op-specs, with the frames they read. It writes the
`{"derive": {"inputs", "steps"}}` body of `POST /v2/datasets` for one result of the unit, or
answers the first thing that stops it as a `DeriveRefusal`. It reads no data, sends no
request and reads no clock, so one graph always gives one body.

Each input is a bare dataset id. A dataset derived from it follows its later versions, and
the caller compares the versions it read with those the result records.

The definition is the one dfo-apis maps a stored version 1 recipe of the same calculation to
(`dfo_apis.datasets.analysis.builds.ops_decompile`), so both have one id. Inputs are named
`in0`, `in1` in the order a walk from the result first reads them, and steps `step0`,
`step1` with what a step reads before it. Every default is written out. A step two others
read is written once.

One verb is one step, except where `/v2` reads a verb's input another way:

- An op-spec entity narrows its side with a `filter` step for each column, and each predicate
  of a `filter` is a step.
- A `rank` over fewer columns than its input's lines have takes an `aggregate` first.
- `compare` pairs two sides on all their keys, so a side keyed by other columns than the call
  pairs on takes an `aggregate`. It holds one row for each group there, so it changes no
  value.
- dfo-apis decides how a `share` by a column matches its other side from that side's columns,
  and refuses a stated `match` that differs. A share of a total whose other side holds the
  column divides by an `aggregate` by period. A keyed share whose other side has the column
  for one member alone takes an `aggregate` by it.
- A frame read at a breakdown level is an `aggregate` by the role at that level, and one read
  summed over some of its series an `aggregate` by the others.

A verb whose form `/v2` has no step for is refused by the name `API_GAPS` gives it. A share, a
comparison or a join over keys that two sides name differently is among them, since `/v2`
would divide each key by one total in place of its partner's value.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Any, NoReturn

from common.materialisation.frame_ref import FrameRef
from dfo_analysis_engine.vocabulary.place_type import PlaceLevel
from dfo_analysis_engine.vocabulary.unit_refs import PERCENT_UNIT, RELATIVE_CHANGE_UNIT
from dfo_frame_grammar.grammar import TIME_PERIOD_COLUMN, VALUE_COLUMN, UnitCell
from dfo_spec_kit.identity import canonicalize

from analysis_mcp.derive.lines import PERIOD, Lines, column_word
from analysis_mcp.opspec.identity import OpSpecVariant
from analysis_mcp.opspec.models import (
    AggregateOpSpec,
    CompareOpSpec,
    FilterOpSpec,
    GrowthOpSpec,
    JoinOpSpec,
    QuotientOfOpSpec,
    RankOpSpec,
    ShareOfOpSpec,
    SumOfOpSpec,
)
from analysis_mcp.opspec.types import (
    AGGREGATIONS,
    CategoryMatchPredicate,
    OrderedThresholdPredicate,
    PlaceLevelPredicate,
    Predicate,
    RelativeYear,
    WindowRolling,
)

# The bounds of one derive (`x-input-bounds` of the `/v2` contract).
MAX_INPUTS = 8
MAX_STEPS = 20
MAX_DEPTH = 3
# The analysis nodes the steps may expand to, a step read twice counted twice
# (`dfo_apis.datasets.analysis.runner.requests.DEFAULT_MAX_NODES`).
MAX_NODES = 64

_COMPARISONS = {"gt": ">", "gte": ">=", "lt": "<", "lte": "<=", "eq": "=", "ne": "!="}

type Pair = tuple[str, str]
"""A frame reference as a key: its `spec_id` and `content_version`."""


class Reason(StrEnum):
    """Why a unit has no derived definition."""

    # Forms `/v2` has no step for (`API_GAPS`).
    AGGREGATE_OVER_PERIODS = "aggregate_over_periods"
    ALLOW_SPARSE = "allow_sparse"
    FILTER_RELATIVE_PERIOD = "filter_relative_period"
    PARTITION_BY = "partition_by"
    PLACE_LEVEL = "place_level"
    RANK_NO_LIMIT = "rank_no_limit"
    RANK_OVER_PERIODS = "rank_over_periods"
    RANK_PER_PERIOD = "rank_per_period"
    RENAMED_KEY = "renamed_key"
    SEVERAL_KEYS = "several_keys"
    # A frame or an argument the calculation cannot read as it is.
    AGGREGATION_UNKNOWN = "aggregation_unknown"
    BREAKDOWN_NOT_BASE = "breakdown_not_base"
    COLUMN_UNKNOWN = "column_unknown"
    FILTER_TYPE = "filter_type"
    FRAME_UNKNOWN = "frame_unknown"
    JOIN_WITH_ITSELF = "join_with_itself"
    NO_STEP = "no_step"
    PERIOD_NOT_YEAR = "period_not_year"
    ROLE_NOT_OPEN = "role_not_open"
    SEVERAL_SERIES = "several_series"
    SEVERAL_VERSIONS = "several_versions"
    SPAN_PERIODS = "span_periods"
    UNIT_PIN = "unit_pin"
    # The bounds of one derive.
    TOO_DEEP = "too_deep"
    TOO_MANY_INPUTS = "too_many_inputs"
    TOO_MANY_NODES = "too_many_nodes"
    TOO_MANY_STEPS = "too_many_steps"


API_GAPS: Mapping[Reason, str] = {
    Reason.AGGREGATE_OVER_PERIODS: "an aggregate that reduces several periods to one value",
    Reason.ALLOW_SPARSE: "an aggregate or a rank that allows empty breakdown cells",
    Reason.FILTER_RELATIVE_PERIOD: "a filter on a period counted from the latest one",
    Reason.PARTITION_BY: "a rank within each member of another column",
    Reason.PLACE_LEVEL: "a filter that keeps one level of place",
    Reason.RANK_NO_LIMIT: "a rank that keeps every member",
    Reason.RANK_OVER_PERIODS: (
        "a rank over several periods, other than a sum over the last periods to the latest"
    ),
    Reason.RANK_PER_PERIOD: "a rank of each period on its own",
    Reason.RENAMED_KEY: "a pairing of two sides that name their key columns differently",
    Reason.SEVERAL_KEYS: "a share or a join by several columns",
}
"""Each form `/v2` has no step for. A form dfo-apis gains leaves this table when the
compiler writes it."""


@dataclass(frozen=True, slots=True, kw_only=True)
class SourceFrame:
    """A frame a unit reads: the version of a `/v2` dataset, base or derived.

    `levels` is the breakdown it was read at, the level of each code system summed up to
    one, as `get_data` takes it. `summed` names the keys of `lines` it was read summed over,
    such as a slot bound to two sectors in a frame of their total. `depth` is 0 for a base dataset, and one more than its
    deepest input's for a derived one.
    """

    dataset_id: str
    version_id: str
    lines: Lines
    depth: int = 0
    levels: Mapping[str, int] = field(default_factory=dict)
    summed: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True, kw_only=True)
class VerbStep:
    """One verb of a unit. `ref` is the pair later steps name its result by, which can be
    any pair no frame of the unit has. `place_level` is the verb tool's argument of that
    name, which no op-spec holds."""

    ref: FrameRef
    op_spec: OpSpecVariant
    place_level: PlaceLevel | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class Derive:
    """The derived definition of one result, with the lines and the depth that a later unit
    reading its dataset states in its `SourceFrame`."""

    inputs: dict[str, str]
    steps: list[dict[str, Any]]
    lines: Lines
    depth: int

    @property
    def body(self) -> dict[str, Any]:
        """The body of `POST /v2/datasets`."""
        return {"derive": {"inputs": self.inputs, "steps": self.steps}}


@dataclass(frozen=True, slots=True, kw_only=True)
class DeriveRefusal:
    """Why a unit has no derived definition. `step` is the result of the verb that stops
    it, `None` for a bound the whole derive passes."""

    reason: Reason
    detail: str
    step: FrameRef | None = None


def compile_derive(
    steps: Sequence[VerbStep], *, frames: Mapping[Pair, SourceFrame], result: FrameRef
) -> Derive | DeriveRefusal:
    """The one derived definition that computes `result`.

    A unit with several results is one call for each: `/v2` refuses a step that the last one
    does not read, so only the verbs behind `result` are written, and only they can refuse.

    Args:
        steps: The unit's verbs, each after the verbs it reads.
        frames: The frames the unit reads, by the pair its op-specs name them by.
        result: The `ref` of the verb whose result is wanted.

    Raises:
        ValueError: `result` is no step's `ref`, or a pair names two steps, or a step and a
            frame.
    """
    pairs = [_pair(step.ref) for step in steps]
    if len(set(pairs)) != len(pairs) or not set(pairs).isdisjoint(frames):
        raise ValueError("a pair names two results of the unit, or a result and a frame")
    if _pair(result) not in pairs:
        raise ValueError(f"no step of the unit gives {result!r}")
    compiler = _Compiler(steps=steps, frames=frames, order={p: i for i, p in enumerate(pairs)})
    try:
        return compiler.derive(result)
    except _RefusedError as refused:
        return refused.refusal


class _RefusedError(Exception):
    def __init__(self, refusal: DeriveRefusal) -> None:
        super().__init__(refusal.detail)
        self.refusal = refusal


@dataclass(frozen=True, slots=True)
class _Node:
    """An input or a step by its name in the definition, with its lines. `frame` is the
    frame whose own sums (`SourceFrame.levels` and `summed`) are still to be written."""

    name: str
    lines: Lines
    frame: SourceFrame | None = None


@dataclass(kw_only=True)
class _Compiler:
    steps: Sequence[VerbStep]
    frames: Mapping[Pair, SourceFrame]
    order: Mapping[Pair, int]
    inputs: dict[str, str] = field(default_factory=dict)
    written: list[dict[str, Any]] = field(default_factory=list)
    # The name of each step by its content, and of each input by its dataset.
    by_content: dict[bytes, str] = field(default_factory=dict)
    by_dataset: dict[str, tuple[str, str]] = field(default_factory=dict)
    results: dict[int, _Node] = field(default_factory=dict)
    depth: int = 0
    # The verb being compiled, which a refusal names.
    at: VerbStep | None = None

    def derive(self, result: FrameRef) -> Derive:
        node = self.verb(self.order[_pair(result)])
        self.at = None
        if node.name in self.inputs:
            self.refuse(Reason.NO_STEP, "The calculation changes nothing in the frame it reads.")
        if len(self.inputs) > MAX_INPUTS:
            self.refuse(
                Reason.TOO_MANY_INPUTS,
                f"The calculation reads {len(self.inputs)} datasets, over the {MAX_INPUTS} "
                "one derived dataset takes.",
            )
        if len(self.written) > MAX_STEPS:
            self.refuse(
                Reason.TOO_MANY_STEPS,
                f"The calculation takes {len(self.written)} steps, over the {MAX_STEPS} one "
                "derived dataset takes.",
            )
        if (nodes := _expanded_nodes(self.written)) > MAX_NODES:
            self.refuse(
                Reason.TOO_MANY_NODES,
                f"The steps expand to {nodes} nodes, a step read twice counted twice, over the "
                f"{MAX_NODES} one derived dataset takes.",
            )
        return Derive(inputs=self.inputs, steps=self.written, lines=node.lines, depth=self.depth)

    def refuse(self, reason: Reason, detail: str | None = None) -> NoReturn:
        if detail is None:
            detail = f"/v2 has no form for {API_GAPS[reason]}."
        step = None if self.at is None else self.at.ref
        raise _RefusedError(DeriveRefusal(reason=reason, detail=detail, step=step))

    # --- What a verb reads -------------------------------------------------------------

    def verb(self, index: int) -> _Node:
        """The result of the step at `index`, compiled when first read."""
        if (known := self.results.get(index)) is not None:
            return known
        reader, self.at = self.at, self.steps[index]
        if self.at.place_level is not None:
            self.refuse(Reason.PLACE_LEVEL)
        node = self.compiled(self.at.op_spec, index)
        self.at = reader
        self.results[index] = node
        return node

    def source(self, ref: FrameRef, index: int) -> _Node:
        """What `ref` names in the step at `index`: an earlier step's result, or a frame,
        whose own sums are left for the reader to write."""
        pair = _pair(ref)
        earlier = self.order.get(pair)
        if earlier is not None and earlier < index:
            return self.verb(earlier)
        frame = self.frames.get(pair)
        if frame is None:
            self.refuse(
                Reason.FRAME_UNKNOWN,
                f"{ref.spec_id} is neither a frame of this calculation nor an earlier result.",
            )
        if frame.depth >= MAX_DEPTH:
            self.refuse(
                Reason.TOO_DEEP,
                f"{frame.dataset_id} is derived {frame.depth} deep, and derived datasets nest "
                f"to a depth of {MAX_DEPTH}.",
            )
        name, version = self.by_dataset.setdefault(
            frame.dataset_id, (f"in{len(self.inputs)}", frame.version_id)
        )
        if version != frame.version_id:
            self.refuse(
                Reason.SEVERAL_VERSIONS,
                f"The calculation reads two versions of {frame.dataset_id}, and an input "
                "follows one.",
            )
        self.inputs[name] = frame.dataset_id
        self.depth = max(self.depth, frame.depth + 1)
        return _Node(name, frame.lines, frame if frame.levels or frame.summed else None)

    def read(self, ref: FrameRef, index: int) -> _Node:
        """`source`, summed as its frame was read."""
        return self.as_read(self.source(ref, index))

    def as_read(self, node: _Node) -> _Node:
        """`node` summed as its frame was read, and `node` itself when it was not summed."""
        if node.frame is None:
            return node
        if node.lines.unbound:
            # The sum would add up the members of a column the definition does not name.
            self.refuse_unbound(node.lines.unbound)
        words = (node.lines.names - node.frame.summed) | set(node.frame.levels)
        return self.at_levels(node, words)

    def at_levels(self, node: _Node, words: Collection[str]) -> _Node:
        """`node` summed by `words`, each code system its frame was read at a level of rolled
        up to that level."""
        assert node.frame is not None
        if node.frame.levels and not node.lines.base:
            self.refuse(
                Reason.BREAKDOWN_NOT_BASE,
                f"{node.frame.dataset_id} is a derived dataset, and codes roll up to a level "
                "over a base dataset alone.",
            )
        return self.aggregated(node, words, operation="sum", levels=node.frame.levels)

    # --- The steps ---------------------------------------------------------------------

    def write(self, lines: Lines, **step: Any) -> _Node:
        """The step `step`, whose result has `lines`, written once however often it is read."""
        content = canonicalize(step)
        name = self.by_content.get(content)
        if name is None:
            name = self.by_content[content] = f"step{len(self.written)}"
            self.written.append({"as": name, **step})
        return _Node(name, lines)

    def aggregated(
        self,
        node: _Node,
        words: Collection[str],
        *,
        operation: str,
        levels: Mapping[str, int] | None = None,
    ) -> _Node:
        """An `aggregate` of `node` by `words` and period."""
        self.known(words, node.lines)
        levels = levels or {}
        by: list[str | dict[str, Any]] = [
            {"role": word, "level": levels[word]} if word in levels else word
            for word in sorted(words)
        ]
        keys = frozenset(words)
        lines = replace(
            node.lines,
            keys=keys,
            columns=frozenset(),
            unbound=frozenset(),
            single=keys - node.lines.members,
            base=False,
        )
        return self.write(
            lines, op="aggregate", input=node.name, by=by or [PERIOD], operation=operation
        )

    def reduced(self, node: _Node, words: Collection[str], *, operation: str) -> _Node:
        """`node` reduced by `operation` to one row for each group of `words` and period."""
        if operation not in AGGREGATIONS:
            self.refuse(
                Reason.AGGREGATION_UNKNOWN,
                f"{operation} is no aggregation. Use {_listed(AGGREGATIONS)}.",
            )
        if (frame := node.frame) is not None:
            if hidden := set(words) & frame.summed:
                self.refuse_unknown(hidden, node.lines.names - frame.summed)
            if operation == "sum" and set(frame.levels) <= set(words):
                return self.at_levels(node, words)
            node = self.as_read(node)
        return self.aggregated(node, words, operation=operation)

    def keyed_by(self, node: _Node, words: Collection[str]) -> _Node:
        """`node`, which has one row for each group of `words` and period, with `words` as its
        keys."""
        self.one_series_each(node.lines, words)
        if node.lines.keys == frozenset(words):
            return node
        return self.summed(node, words)

    def summed(self, node: _Node, words: Collection[str]) -> _Node:
        """`node` summed by `words` and period."""
        # The engine sums no rate, and the mean of one row is the row.
        one_row = not node.lines.members - set(words)
        operation = "mean" if node.lines.rate and one_row else "sum"
        return self.aggregated(node, words, operation=operation)

    def cut(self, node: _Node, word: str, codes: Iterable[str]) -> _Node:
        """`node` filtered to `codes` of the column `word`."""
        self.known([word], node.lines)
        kept = sorted(set(codes))
        lines = node.lines
        if len(kept) == 1:
            lines = replace(lines, single=lines.single | ({word} & lines.keys))
        return self.write(
            replace(lines, base=False),
            op="filter",
            input=node.name,
            where={"column": word, "in": kept},
        )

    # --- Checks ------------------------------------------------------------------------

    def known(self, words: Iterable[str], lines: Lines) -> None:
        """Refuse a word that names no column a step over `lines` may name."""
        missing = set(words) - lines.names
        if unbound := missing & lines.unbound:
            self.refuse_unbound(unbound)
        if missing:
            self.refuse_unknown(missing, lines.names)

    def refuse_unknown(self, words: Collection[str], names: Collection[str]) -> NoReturn:
        self.refuse(
            Reason.COLUMN_UNKNOWN,
            f"The frame has no role column {_listed(words)}. Its role columns: "
            f"{_listed(names) or 'none'}.",
        )

    def refuse_unbound(self, words: Collection[str]) -> NoReturn:
        self.refuse(
            Reason.ROLE_NOT_OPEN,
            f"The dataset's definition leaves {_listed(words)} unbound, so no step can name "
            "it. Open the role on the dataset first.",
        )

    def one_series_each(self, lines: Lines, words: Collection[str]) -> None:
        """Refuse a verb that takes one row for each group of `words` and period over lines
        that differ in another key."""
        if others := lines.members - set(words):
            self.refuse(
                Reason.SEVERAL_SERIES,
                f"The frame has several series for each group, which differ in "
                f"{_listed(others)}. Aggregate them or name one first.",
            )

    def in_unit(self, node: _Node, pin: UnitCell | None) -> None:
        """Refuse a unit pin that may cut rows: a derive reads each input in every unit it
        holds."""
        if pin is not None and pin != node.lines.unit:
            self.refuse(
                Reason.UNIT_PIN,
                "The calculation picks one unit of a frame that is not known to hold that unit "
                "alone. Set the unit on the dataset first.",
            )

    # --- The verbs ---------------------------------------------------------------------

    def compiled(  # noqa: PLR0911 -- one return for each verb
        self, op_spec: OpSpecVariant, index: int
    ) -> _Node:
        match op_spec:
            case AggregateOpSpec():
                return self.aggregate(op_spec, index)
            case RankOpSpec():
                return self.rank(op_spec, index)
            case GrowthOpSpec():
                return self.growth(op_spec, index)
            case ShareOfOpSpec() | QuotientOfOpSpec():
                return self.share(op_spec, index)
            case CompareOpSpec() | SumOfOpSpec():
                return self.compare(op_spec, index)
            case JoinOpSpec():
                return self.join(op_spec, index)
            case FilterOpSpec():
                return self.filter(op_spec, index)

    def aggregate(self, op_spec: AggregateOpSpec, index: int) -> _Node:
        if op_spec.allow_sparse_breakdowns:
            self.refuse(Reason.ALLOW_SPARSE)
        node = self.source(op_spec.frame_ref, index)
        self.in_unit(node, op_spec.unit)
        if TIME_PERIOD_COLUMN not in op_spec.group_by and not node.lines.one_period:
            self.refuse(Reason.AGGREGATE_OVER_PERIODS)
        words = {column_word(column) for column in op_spec.group_by} - {PERIOD}
        return self.reduced(node, words, operation=op_spec.aggregation)

    def rank(self, op_spec: RankOpSpec, index: int) -> _Node:
        if op_spec.per_period:
            self.refuse(Reason.RANK_PER_PERIOD)
        if op_spec.partition_by:
            self.refuse(Reason.PARTITION_BY)
        if op_spec.allow_sparse_breakdowns:
            self.refuse(Reason.ALLOW_SPARSE)
        if op_spec.limit is None:
            self.refuse(Reason.RANK_NO_LIMIT)
        node = self.source(op_spec.frame_ref, index)
        self.in_unit(node, op_spec.unit)
        period = self.rank_period(op_spec, node.lines)
        words = {column_word(column) for column in op_spec.rank_by}
        if op_spec.aggregation is not None and (
            node.frame is not None or node.lines.unbound or node.lines.members - words
        ):
            node = self.reduced(node, words, operation=op_spec.aggregation)
        else:
            node = self.read(op_spec.frame_ref, index)
            self.known(words, node.lines)
            self.one_series_each(node.lines, words)
        spans = node.lines.spans or (isinstance(period, dict) and "last" in period)
        return self.write(
            replace(
                node.lines,
                kind="span" if spans else node.lines.kind,
                spans=spans,
                one_period=True,
                base=False,
            ),
            op="rank",
            input=node.name,
            by="value",
            order="asc" if op_spec.ascending else "desc",
            limit=op_spec.limit,
            period=period,
        )

    def rank_period(self, op_spec: RankOpSpec, lines: Lines) -> object:
        """The one `period` of a `rank` step. A frame of one period, or of one span for each
        line, is ranked at `latest`."""
        start, end = self.window(op_spec.window_start, op_spec.window_end, op_spec.rolling)
        if lines.spans:
            if start is not None or lines.kind != "span":
                self.refuse(
                    Reason.SPAN_PERIODS,
                    "Each line of the frame is one figure for a span of years, so a rank over "
                    "it has no year to read.",
                )
            return "latest"
        if start is None:
            if not lines.one_period:
                self.refuse(Reason.RANK_OVER_PERIODS)
            return "latest"
        if start == end:
            return start
        first = _offset(start)
        if first is None or end != "latest" or op_spec.aggregation != "sum":
            self.refuse(Reason.RANK_OVER_PERIODS)
        return {"last": 1 - first}

    def growth(self, op_spec: GrowthOpSpec, index: int) -> _Node:
        node = self.read(op_spec.frame_ref, index)
        self.in_unit(node, op_spec.unit)
        words = {column_word(column) for column in op_spec.entity_by}
        self.known(words, node.lines)
        self.one_series_each(node.lines, words)
        if node.lines.spans:
            self.refuse(
                Reason.SPAN_PERIODS,
                "Each line of the frame is one figure for a span of years, so a growth over it "
                "has no two years to read.",
            )
        start, end = self.window(op_spec.window_start, op_spec.window_end, op_spec.rolling)
        relative = op_spec.change == "relative"
        return self.write(
            replace(
                node.lines,
                kind="span",
                spans=True,
                one_period=True,
                base=False,
                unit=RELATIVE_CHANGE_UNIT if relative else node.lines.unit,
                rate=node.lines.rate and not relative,
            ),
            op="growth",
            input=node.name,
            operation="relative" if relative else "difference",
            period={"from": start, "to": end},
        )

    def share(self, op_spec: ShareOfOpSpec | QuotientOfOpSpec, index: int) -> _Node:
        if len(op_spec.numerator_by) > 1:
            self.refuse(Reason.SEVERAL_KEYS)
        by = [column_word(column) for column in op_spec.numerator_by]
        keyed = bool(op_spec.denominator_by)
        self.same_names(op_spec.denominator_by)
        node = self.side(op_spec.frame_ref, op_spec.numerator_entity, op_spec.numerator_unit, index)
        self.known(by, node.lines)
        of = self.side(
            op_spec.denominator_frame_ref or op_spec.frame_ref,
            op_spec.denominator_entity,
            op_spec.denominator_unit,
            index,
        )
        step: dict[str, Any] = {}
        for word in by:
            if keyed:
                self.known(by, of.lines)
            # Without this step dfo-apis would read the other match from the side's columns.
            if (word in of.lines.names) if not keyed else (word not in of.lines.keys):
                of = self.summed(of, by if keyed else ())
            step = {"by": word, "match": "keyed" if keyed else "pooled"}
        quotient = isinstance(op_spec, QuotientOfOpSpec)
        keys = frozenset(by)
        return self.write(
            Lines(
                keys=keys,
                single=keys - node.lines.members,
                kind="ratio",
                spans=node.lines.spans or of.lines.spans,
                one_period=node.lines.one_period or of.lines.one_period,
                unit=None if quotient else PERCENT_UNIT,
                rate=quotient,
            ),
            op="share",
            input=node.name,
            of=of.name,
            operation="quotient" if quotient else "share",
            **step,
        )

    def compare(self, op_spec: CompareOpSpec | SumOfOpSpec, index: int) -> _Node:
        self.same_names(op_spec.on)
        left = (op_spec.frame_ref, op_spec.left_entity, op_spec.left_unit)
        right = (
            op_spec.right_frame_ref or op_spec.frame_ref,
            op_spec.right_entity,
            op_spec.right_unit,
        )
        # A difference is the right side less the left one.
        total = isinstance(op_spec, SumOfOpSpec)
        data, other = (left, right) if total else (right, left)
        words = {column_word(column) for column in op_spec.on}
        node = self.keyed_by(self.side(*data, index), words)
        of = self.keyed_by(self.side(*other, index), words)
        return self.write(
            replace(
                node.lines,
                columns=frozenset(),
                unbound=frozenset(),
                single=node.lines.single | of.lines.single,
                spans=node.lines.spans or of.lines.spans,
                one_period=node.lines.one_period or of.lines.one_period,
                base=False,
            ),
            op="compare",
            input=node.name,
            of=of.name,
            operation="sum" if total else "difference",
        )

    def join(self, op_spec: JoinOpSpec, index: int) -> _Node:
        self.same_names(op_spec.right_keys)
        node = self.side(op_spec.frame_ref, {}, op_spec.left_unit, index)
        of = self.side(op_spec.right_frame_ref, {}, op_spec.right_unit, index)
        if node.name == of.name:
            self.refuse(Reason.JOIN_WITH_ITSELF, "A join matches two different frames or results.")
        # With no key named, a join matches on every column both sides have.
        words = {column_word(column) for column in op_spec.join_keys} or (
            (node.lines.names | node.lines.unbound) & (of.lines.names | of.lines.unbound)
        )
        if not words:
            self.refuse(Reason.COLUMN_UNKNOWN, "The two frames share no role column to join by.")
        if len(words) > 1:
            self.refuse(Reason.SEVERAL_KEYS)
        self.known(words, node.lines)
        self.known(words, of.lines)
        (word,) = words
        keys = node.lines.keys | of.lines.keys
        return self.write(
            replace(
                node.lines,
                keys=keys,
                columns=node.lines.columns | of.lines.columns,
                unbound=node.lines.unbound | of.lines.unbound,
                single=keys - node.lines.members - of.lines.members,
                spans=node.lines.spans or of.lines.spans,
                one_period=node.lines.one_period or of.lines.one_period,
                base=False,
                unit=node.lines.unit if node.lines.unit == of.lines.unit else None,
                rate=node.lines.rate or of.lines.rate,
            ),
            op="join",
            input=node.name,
            of=of.name,
            by=word,
        )

    def side(
        self, ref: FrameRef, entity: Mapping[str, str], pin: UnitCell | None, index: int
    ) -> _Node:
        """One side of a two-sided verb, cut to the member `entity` names in each column."""
        node = self.read(ref, index)
        self.in_unit(node, pin)
        for word, code in sorted((column_word(column), code) for column, code in entity.items()):
            node = self.cut(node, word, [code])
        return node

    def same_names(self, columns: Mapping[str, str]) -> None:
        """Refuse a pairing of two columns a definition names by two words."""
        if any(column_word(one) != column_word(other) for one, other in columns.items()):
            self.refuse(Reason.RENAMED_KEY)

    def filter(self, op_spec: FilterOpSpec, index: int) -> _Node:
        node = self.read(op_spec.frame_ref, index)
        # In one order, whatever order the call wrote them in, so that one filter has one id.
        predicates = {
            canonicalize(predicate.model_dump(mode="json")): predicate
            for predicate in op_spec.predicates
        }
        for key in sorted(predicates):
            node = self.where(node, predicates[key])
        return node

    def where(self, node: _Node, predicate: Predicate) -> _Node:
        match predicate:
            case PlaceLevelPredicate():
                self.refuse(Reason.PLACE_LEVEL)
            case CategoryMatchPredicate(column=column, values=values):
                if column == VALUE_COLUMN:
                    self.refuse(Reason.FILTER_TYPE, "A value is compared with a number.")
                if column != TIME_PERIOD_COLUMN:
                    return self.cut(node, column_word(column), values)
                years = sorted(set(values))
                where: dict[str, Any] = {"column": PERIOD, "in": years}
                one_period = len(years) == 1
            case OrderedThresholdPredicate():
                where = self.threshold(predicate, node.lines)
                one_period = where["column"] == PERIOD and where["comparison"] == "="
        lines = replace(node.lines, base=False, one_period=node.lines.one_period or one_period)
        return self.write(lines, op="filter", input=node.name, where=where)

    def threshold(self, predicate: OrderedThresholdPredicate, lines: Lines) -> dict[str, Any]:
        value = predicate.value
        comparison = _COMPARISONS[predicate.op]
        if isinstance(value, RelativeYear) or predicate.rolling is not None:
            self.refuse(Reason.FILTER_RELATIVE_PERIOD)
        if predicate.column == TIME_PERIOD_COLUMN and isinstance(value, str):
            return {"column": PERIOD, "comparison": comparison, "value": self.year(value)}
        if predicate.column == VALUE_COLUMN and not isinstance(value, str):
            return {"column": VALUE_COLUMN, "comparison": comparison, "value": value}
        if predicate.column not in (TIME_PERIOD_COLUMN, VALUE_COLUMN):
            self.known([column_word(predicate.column)], lines)
        self.refuse(
            Reason.FILTER_TYPE,
            "A comparison reads the value against a number, or the period against a year.",
        )

    # --- Periods -----------------------------------------------------------------------

    def window(
        self,
        start: str | RelativeYear | None,
        end: str | RelativeYear | None,
        rolling: WindowRolling | None,
    ) -> tuple[object, object]:
        """A window's two bounds as a definition states them: a year as a number, a year
        relative to the latest as `latest` or `{"latest": k}`, `None` when unset.

        A rolling overlay's population is left out: dfo-apis counts the latest period over
        every series of every input a relative step reads."""
        references = (None, None) if rolling is None else (rolling.window_start, rolling.window_end)
        bounds: list[object] = []
        for literal, reference in zip((start, end), references, strict=True):
            relative = reference if reference is not None else literal
            if relative is None:
                bounds.append(None)
            elif isinstance(relative, str):
                bounds.append(self.year(relative))
            else:
                bounds.append({"latest": relative.offset} if relative.offset else "latest")
        return bounds[0], bounds[1]

    def year(self, period: str) -> int:
        """The four-digit year `period` is, from 1000."""
        if len(period) != 4 or not period.isdecimal() or period < "1000":
            self.refuse(Reason.PERIOD_NOT_YEAR, f"{period} is not a calendar year.")
        return int(period)


def _pair(ref: FrameRef) -> Pair:
    return (ref.spec_id, ref.content_version)


def _listed(words: Iterable[str]) -> str:
    return ", ".join(sorted(words))


def _offset(bound: object) -> int | None:
    """How far a relative bound lies from the latest period, `None` for a year."""
    if bound == "latest":
        return 0
    return bound["latest"] if isinstance(bound, dict) else None


def _expanded_nodes(steps: Sequence[Mapping[str, Any]]) -> int:
    """The nodes the last step expands to, a step read twice counted twice, as dfo-apis
    counts them (`dfo_apis.datasets.analysis.builds.lines.expanded_nodes`)."""
    sizes: dict[str, int] = {}
    for step in steps:
        reads = [step["input"], *([step["of"]] if "of" in step else [])]
        sizes[step["as"]] = 1 + sum(sizes.get(name, 1) for name in reads)
    return sizes[steps[-1]["as"]]


__all__ = [
    "API_GAPS",
    "Derive",
    "DeriveRefusal",
    "Reason",
    "SourceFrame",
    "VerbStep",
    "compile_derive",
]
