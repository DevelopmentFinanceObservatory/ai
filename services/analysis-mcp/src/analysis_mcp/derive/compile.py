"""Analysis verbs over `/v2` datasets, compiled to the one derived definition that computes them.

It reads no data, sends no request and reads no clock, so one graph always gives one body. The
definition must be the one dfo-apis maps a stored version 1 recipe of the same calculation to
(`dfo_apis.datasets.analysis.builds.ops_decompile`), so that both have one id. Step order and names,
and which defaults are written out, are part of that.

Derived datasets nest to a depth of `MAX_DEPTH`. A frame at that depth can be no input, so its steps
are written out over what it read.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, NoReturn

from common.materialisation.frame_ref import FrameRef
from dfo_analysis_engine.definition.lines import (
    FLOW_PARTIES,
    PARTY_WORDS,
    VALUE,
    Lines,
    barred,
    expanded_nodes,
    output_lines,
    step_lines,
)
from dfo_analysis_engine.definition.periods import PERIOD
from dfo_analysis_engine.definition.values import Use
from dfo_analysis_engine.vocabulary.place_type import (
    ATTRIBUTE_HEADERS,
    ATTRIBUTE_WORDS,
    TYPE_WORDS,
    TYPED_ROLES,
    PlaceLevel,
    enrichment_role,
)
from dfo_frame_grammar.grammar import (
    STAT_VAR_COLUMN,
    TIME_PERIOD_COLUMN,
    VALUE_COLUMN,
    ComposedUnit,
    UnitCell,
    UnitRequest,
)
from dfo_spec_kit.identity import canonicalize

from analysis_mcp.derive.lines import RowFacts, step_rows, step_word
from analysis_mcp.opspec.identity import OpSpecVariant
from analysis_mcp.opspec.models import (
    AggregateOpSpec,
    CompareOpSpec,
    FilterOpSpec,
    GrowthOpSpec,
    JoinOpSpec,
    LeaveOut,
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
    RollingRef,
    WindowRolling,
)

# The bounds of one derive (`x-input-bounds` of the `/v2` contract).
MAX_INPUTS = 8
MAX_STEPS = 20
MAX_DEPTH = 3
# A step read twice is counted twice
# (`dfo_apis.datasets.analysis.runner.requests.DEFAULT_MAX_NODES`).
MAX_NODES = 64
# `maxItems` of a step's `by`.
MAX_KEYS = 8

_COMPARISONS = {"gt": ">", "gte": ">=", "lt": "<", "lte": "<=", "eq": "=", "ne": "!="}

type Pair = tuple[str, str]


class Reason(StrEnum):
    """Why a unit has no derived definition."""

    LEAVE_OUT_ATTRIBUTE = "leave_out_attribute"
    PARTITION_EVERY_KEY = "partition_every_key"
    PARTY_ATTRIBUTE = "party_attribute"
    PERIOD_NOT_YEAR = "period_not_year"
    RANK_PER_SPAN = "rank_per_span"
    STAT_VAR = "stat_var"
    AGGREGATION_UNKNOWN = "aggregation_unknown"
    COLUMN_AMBIGUOUS = "column_ambiguous"
    COLUMN_UNKNOWN = "column_unknown"
    FILTER_TYPE = "filter_type"
    FRAME_UNKNOWN = "frame_unknown"
    JOIN_WITH_ITSELF = "join_with_itself"
    NO_STEP = "no_step"
    PAIRING_INCOMPLETE = "pairing_incomplete"
    POSITIONS = "positions"
    RATE_DIVIDED = "rate_divided"
    RATE_SUM = "rate_sum"
    ROLE_NOT_OPEN = "role_not_open"
    SEVERAL_PERIODS = "several_periods"
    SEVERAL_SERIES = "several_series"
    SEVERAL_VERSIONS = "several_versions"
    SPAN_PERIODS = "span_periods"
    UNIT_PIN = "unit_pin"
    TOO_DEEP = "too_deep"
    TOO_MANY_INPUTS = "too_many_inputs"
    TOO_MANY_KEYS = "too_many_keys"
    TOO_MANY_NODES = "too_many_nodes"
    TOO_MANY_STEPS = "too_many_steps"


API_GAPS: Mapping[Reason, tuple[str, str]] = {
    Reason.LEAVE_OUT_ATTRIBUTE: (
        "leaves out a class or type, and leave_out names parties or places themselves",
        "Keep the other classes or types with a filter first, a category_match on that column, "
        "and aggregate its result.",
    ),
    Reason.PARTITION_EVERY_KEY: (
        "ranks within groups of every key column, which leaves no line to rank",
        "Leave one of the columns out of partition_by.",
    ),
    Reason.PARTY_ATTRIBUTE: (
        "reads whether a party is a total or a whole group, the _party_kind and _party_whole "
        "columns",
        "Leave the column out: a sum leaves out each group total that it would count twice.",
    ),
    Reason.PERIOD_NOT_YEAR: (
        "reads a period that is not a calendar year",
        "Write each period as a year of four digits, such as 2020.",
    ),
    Reason.RANK_PER_SPAN: (
        "ranks each period of lines that hold one figure for a span of years",
        "Leave per_period out.",
    ),
    Reason.STAT_VAR: (
        "reads the statistical variable, the stat_var column",
        "Name the stat_var_ column of the breakdown that tells the measures apart, or call "
        "get_data for one measure at a time and pass its frame_ref.",
    ),
}


@dataclass(frozen=True, slots=True, kw_only=True)
class Definition:
    """What a derived frame was computed from: each input by its name, at the version the
    frame's own one was built from, and the steps."""

    inputs: Mapping[str, SourceFrame]
    steps: Sequence[Mapping[str, Any]]


@dataclass(frozen=True, slots=True, kw_only=True)
class SourceFrame:
    """`depth` is 0 for a base dataset, and one more than its deepest input's for a derived one.

    `definition` is that of a frame at `MAX_DEPTH`. It is `None` for a frame that can be an input,
    and for one whose definition fixes an input's version, which no bare dataset id states.
    """

    dataset_id: str
    version_id: str
    lines: Lines
    rows: RowFacts = field(default_factory=RowFacts)
    depth: int = 0
    definition: Definition | None = None
    fixed: bool = False


@dataclass(frozen=True, slots=True, kw_only=True)
class VerbStep:
    """`ref` can be any pair no frame of the unit has. No op-spec has `place_level`."""

    ref: FrameRef
    op_spec: OpSpecVariant
    place_level: PlaceLevel | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class Derive:
    """`versions` has several versions of an input where two frames written out were built from
    different ones. `within` names, for each input and step of a frame written out, that frame's
    dataset.
    """

    inputs: dict[str, str]
    steps: list[dict[str, Any]]
    lines: Lines
    rows: RowFacts
    depth: int
    sources: Mapping[str, SourceFrame]
    versions: Mapping[str, Collection[str]]
    within: Mapping[str, str]

    @property
    def body(self) -> dict[str, Any]:
        return {"derive": {"inputs": self.inputs, "steps": self.steps}}


@dataclass(frozen=True, slots=True, kw_only=True)
class DeriveRefusal:
    """`detail` is a `string.Template` whose fields are words of columns. It is empty where dfo-apis
    refuses the same step under a `cause`. `step` is `None` for a bound the whole derive passes.

    Under `ROLE_NOT_OPEN`, `columns` names the roles to open on `dataset_id`. Under
    `COLUMN_UNKNOWN`, it names each provider or recipient the frame of `dataset_id` lacks. Under
    `SEVERAL_SERIES`, `several_in` is the dataset of the side that has them.
    """

    reason: Reason
    detail: str = ""
    cause: str | None = None
    step: FrameRef | None = None
    columns: tuple[str, ...] = ()
    dataset_id: str | None = None
    not_opened: str | None = None
    several_in: str | None = None
    called: Mapping[str, str] = field(default_factory=dict)


def compile_derive(
    steps: Sequence[VerbStep], *, frames: Mapping[Pair, SourceFrame], result: FrameRef
) -> Derive | DeriveRefusal:
    """Each of `steps` is after the verbs it reads, and `result` is the `ref` of one of them. A unit
    with several results is one call for each: `/v2` refuses a step that the last one does not
    read, so only the verbs behind `result` are written.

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


# For a calculation past a bound of one derive. Not for one whose frames bring steps with them,
# which a second call over its result would bring again.
_SPLIT = "Make it in two calls, the second over the result of the first."
_START_NEARER = (
    "The steps behind the frames it reads count too. Start from data that get_data reads already "
    "summed, for the places and years needed, so that fewer steps stand behind each frame."
)


class _RefusedError(Exception):
    def __init__(self, refusal: DeriveRefusal) -> None:
        super().__init__(refusal.detail or refusal.cause)
        self.refusal = refusal


@dataclass(frozen=True, slots=True)
class _Node:
    """An input or a step by its name in the definition, with its lines and the facts of its
    rows."""

    name: str
    lines: Lines
    rows: RowFacts


@dataclass(kw_only=True)
class _Compiler:
    steps: Sequence[VerbStep]
    frames: Mapping[Pair, SourceFrame]
    order: Mapping[Pair, int]
    inputs: dict[str, str] = field(default_factory=dict)
    written: list[dict[str, Any]] = field(default_factory=list)
    called: dict[str, str] = field(default_factory=dict)
    by_content: dict[bytes, str] = field(default_factory=dict)
    by_dataset: dict[str, str] = field(default_factory=dict)
    sources: dict[str, SourceFrame] = field(default_factory=dict)
    versions: dict[str, set[str]] = field(default_factory=dict)
    named: dict[str, str] = field(default_factory=dict)
    ends: dict[str, str] = field(default_factory=dict)
    within: dict[str, str] = field(default_factory=dict)
    lines: dict[str, Lines] = field(default_factory=dict)
    rows: dict[str, RowFacts] = field(default_factory=dict)
    results: dict[int, _Node] = field(default_factory=dict)
    depth: int = 0
    at: VerbStep | None = None

    def derive(self, result: FrameRef) -> Derive:
        node = self.verb(self.order[_pair(result)])
        self.at = None
        if node.name in self.inputs:
            self.refuse(
                Reason.NO_STEP,
                "The calculation changes nothing in the frame it reads. Use that frame as it is.",
            )
        if len(self.inputs) > MAX_INPUTS:
            self.refuse(
                Reason.TOO_MANY_INPUTS,
                f"The calculation reads {len(self.inputs)} datasets, over the {MAX_INPUTS} "
                f"one derived dataset takes. {self.shorter}",
            )
        if len(self.written) > MAX_STEPS:
            self.refuse(
                Reason.TOO_MANY_STEPS,
                f"The calculation takes {len(self.written)} steps, over the {MAX_STEPS} one "
                f"derived dataset takes. {self.shorter}",
            )
        if (nodes := expanded_nodes(self.written)) > MAX_NODES:
            self.refuse(
                Reason.TOO_MANY_NODES,
                f"The steps expand to {nodes} nodes, a step read twice counted twice, over the "
                f"{MAX_NODES} one derived dataset takes. {self.shorter}",
            )
        return Derive(
            inputs=self.inputs,
            steps=self.written,
            lines=output_lines({"steps": self.written}, self.lines),
            rows=node.rows,
            depth=self.depth,
            sources=self.sources,
            versions=self.versions,
            within=self.within,
        )

    @property
    def shorter(self) -> str:
        return _START_NEARER if self.within else _SPLIT

    def refuse(
        self,
        reason: Reason,
        detail: str | None = None,
        *,
        cause: str | None = None,
        columns: Collection[str] = (),
        dataset_id: str | None = None,
        several_in: str | None = None,
    ) -> NoReturn:
        if detail is None and cause is None:
            gap, edit = API_GAPS[reason]
            detail = f"No calculation {gap}. {edit}"
        step = None if self.at is None else self.at.ref
        raise _RefusedError(
            DeriveRefusal(
                reason=reason,
                detail=detail or "",
                cause=cause,
                step=step,
                columns=tuple(sorted(columns)),
                dataset_id=dataset_id,
                several_in=several_in,
                called=self.called,
            )
        )

    def verb(self, index: int) -> _Node:
        if (known := self.results.get(index)) is not None:
            return known
        reader, self.at = self.at, self.steps[index]
        node = self.compiled(self.at.op_spec, index)
        self.at = reader
        self.results[index] = node
        return node

    def source(self, ref: FrameRef, index: int) -> _Node:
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
        if self.named.setdefault(frame.dataset_id, frame.version_id) != frame.version_id:
            self.refuse(
                Reason.SEVERAL_VERSIONS,
                f"The calculation reads two versions of {frame.dataset_id}, and one calculation "
                f"reads one. Call get_data on {frame.dataset_id}, repeat the steps made on the "
                "older version over the frame it gives, and pass those results.",
            )
        if frame.fixed and frame.depth >= MAX_DEPTH:
            self.refuse(
                Reason.TOO_DEEP,
                "The fixed saved frame cannot be expanded without changing its version.",
            )
        node = self.input(frame) if frame.depth < MAX_DEPTH else self.written_out(frame)
        self.ends[node.name] = frame.dataset_id
        return node

    def input(self, frame: SourceFrame) -> _Node:
        name = self.by_dataset.setdefault(frame.dataset_id, f"in{len(self.inputs)}")
        if name in self.sources and self.sources[name].fixed != frame.fixed:
            self.refuse(
                Reason.SEVERAL_VERSIONS,
                "A calculation cannot mix a fixed saved frame and the latest version of the same dataset.",
            )
        self.inputs[name] = frame.dataset_id
        self.sources.setdefault(name, frame)
        self.versions.setdefault(name, set()).add(frame.version_id)
        self.depth = max(self.depth, frame.depth + 1)
        self.lines.setdefault(name, frame.lines)
        self.rows.setdefault(name, frame.rows)
        return self.node(name)

    def written_out(self, frame: SourceFrame) -> _Node:
        if frame.definition is None:
            self.refuse(
                Reason.TOO_DEEP,
                f"{frame.dataset_id} is derived {frame.depth} deep, over data fixed to one "
                f"version, and derived datasets nest to a depth of {MAX_DEPTH}. Pass the frame "
                "of an earlier step, and calculate from it.",
            )
        nodes = {name: self.input(read) for name, read in frame.definition.inputs.items()}
        for step in frame.definition.steps:
            reads = {side: nodes[step[side]].name for side in ("input", "of") if side in step}
            members = {name: value for name, value in step.items() if name != "as"}
            nodes[step["as"]] = self.write(**members | reads)
        for node in nodes.values():
            self.within.setdefault(node.name, frame.dataset_id)
        end = nodes[frame.definition.steps[-1]["as"]]
        self.within[end.name] = frame.dataset_id
        return end

    def node(self, name: str) -> _Node:
        return _Node(name, self.lines[name], self.rows[name])

    def write(self, **step: Any) -> _Node:
        content = canonicalize(step)
        name = self.by_content.get(content)
        if name is None:
            self.usable(step)
            name = self.by_content[content] = f"step{len(self.written)}"
            self.written.append({"as": name, **step})
            self.lines[name] = step_lines(step, self.lines)
            self.rows[name] = step_rows(step, self.rows)
        return self.node(name)

    def aggregated(
        self,
        node: _Node,
        words: Collection[str],
        *,
        operation: str,
        **options: Any,
    ) -> _Node:
        """Grouped by period too, unless `options` state `period: "all"`."""
        self.known(words, node, described=True)
        by = sorted(words)
        if not by and "period" not in options:
            by = [PERIOD]
        return self.write(op="aggregate", input=node.name, by=by, operation=operation, **options)

    def reduced(
        self, node: _Node, words: Collection[str], *, operation: str, **options: Any
    ) -> _Node:
        if operation not in AGGREGATIONS:
            self.refuse(
                Reason.AGGREGATION_UNKNOWN,
                f"{operation} is no aggregation. Use {_listed(AGGREGATIONS)}.",
            )
        return self.aggregated(node, words, operation=operation, **options)

    def keyed_by(self, node: _Node, words: Collection[str]) -> _Node:
        """`compare` pairs two sides on all their keys, so a side with another key needs this
        `aggregate`.
        """
        self.known(words, node, described=True)
        self.one_series_each(node, words)
        if node.lines.keys <= set(words) <= node.lines.names:
            return node
        operation = _of_one_row(node, op="aggregate", by=sorted(words))
        # Each group has one row, and dfo-apis requires a coverage floor only of a step that adds
        # rows.
        return self.aggregated(node, words, operation=operation)

    def with_columns(self, node: _Node, words: Collection[str]) -> _Node:
        """A class or type is a column only of an `aggregate` by it. Each line keeps its value."""
        self.known(words, node, described=True)
        if node.lines.names.issuperset(words):
            return node
        if node.rows.unbound:
            self.refuse_unbound(node.rows.unbound, node)
        return self.keyed_by(node, node.lines.keys.union(words))

    def windowed(self, node: _Node, start: object, end: object) -> _Node:
        if start == end:
            return self.kept(node, column=PERIOD, comparison="=", value=start)
        node = self.kept(node, column=PERIOD, comparison=">=", value=start)
        return self.kept(node, column=PERIOD, comparison="<=", value=end)

    def cut(self, node: _Node, word: str, codes: Iterable[str]) -> _Node:
        self.known([word], node, described=True)
        return self.kept(node, column=word, **{"in": sorted(set(codes))})

    def kept(self, node: _Node, **where: Any) -> _Node:
        return self.write(op="filter", input=node.name, where=where)

    def at_level(self, node: _Node, columns: Sequence[str]) -> _Node:
        """The level is of the first of `columns` that is a place or a party, else of the one that
        the first type among them describes, else of the place.
        """
        assert self.at is not None
        if (level := self.at.place_level) is None:
            return node
        words = [step_word(column) for column in columns]
        named = [word for word in words if word in PARTY_WORDS]
        typed = [TYPE_WORDS[word] for word in words if word in TYPE_WORDS]
        return self.level_kept(node, next(iter([*named, *typed]), "place"), level)

    def level_kept(
        self, node: _Node, word: str, level: PlaceLevel, *, strict: bool = False
    ) -> _Node:
        self.known([word], node)
        stated = {"strict": True} if strict else {}
        return self.kept(node, column=word, place_level=str(level), **stated)

    def words(self, columns: Collection[str]) -> list[str]:
        words = [self.word(column) for column in columns]
        if len(set(words)) != len(words):
            self.refuse(
                Reason.COLUMN_AMBIGUOUS,
                f"Two of the columns {_listed(columns)} are one column of the dataset. Name one "
                "of them.",
            )
        return words

    def word(self, column: str) -> str:
        if column == STAT_VAR_COLUMN:
            self.refuse(Reason.STAT_VAR)
        described = enrichment_role(column, roles=TYPED_ROLES) is not None
        if described and column not in ATTRIBUTE_HEADERS:
            self.refuse(Reason.PARTY_ATTRIBUTE)
        word = step_word(column)
        if word != PERIOD:
            self.called[word] = column
        return word

    def pairs(self, columns: Mapping[str, str]) -> dict[str, str]:
        if len(columns) > MAX_KEYS:
            self.refuse(
                Reason.TOO_MANY_KEYS,
                f"The step pairs its sides by {len(columns)} columns, over the {MAX_KEYS} one "
                "step takes. Name fewer.",
            )
        return dict(zip(self.words(columns), self.words(list(columns.values())), strict=True))

    def known(self, words: Iterable[str], node: _Node, *, described: bool = False) -> None:
        missing = set(words) - node.lines.names
        if described:
            missing -= node.lines.attributes
        if unbound := _parties(missing) & node.rows.unbound:
            self.refuse_unbound(unbound, node)
        if missing:
            self.refuse_unknown(missing, node)

    def refuse_unknown(self, words: Collection[str], node: _Node) -> NoReturn:
        origin = self.origin(node)
        held = self.node(origin)
        # A party the frame has is one an earlier step of the call added up.
        lacking = FLOW_PARTIES.intersection(_parties(words)) - held.lines.names - held.rows.unbound
        self.refuse(
            Reason.COLUMN_UNKNOWN,
            f"The frame has no role column {_columns(words)}. Its role columns: "
            f"{_columns(node.lines.names) or 'none'}.",
            columns=lacking,
            dataset_id=self.ends[origin] if lacking else None,
        )

    def origin(self, node: _Node) -> str:
        """The input or step with the rows of the frame that the first side of `node` leads back to."""
        name, inputs = node.name, {step["as"]: step["input"] for step in self.written}
        while name not in self.ends:
            name = inputs[name]
        return name

    def refuse_unbound(self, words: Collection[str], node: _Node) -> NoReturn:
        # Only a step that keeps its input's columns leaves one unbound, so the column is that of
        # the dataset the inputs lead back to.
        self.refuse(
            Reason.ROLE_NOT_OPEN,
            f"The dataset's definition leaves {_columns(words)} unbound, so no step can name it.",
            columns=words,
            dataset_id=self.ends[self.origin(node)],
        )

    def one_series_each(self, node: _Node, words: Collection[str]) -> None:
        """For a verb that takes one row for each group of `words` and period."""
        lines = node.lines
        if others := lines.keys - lines.one_member - set(words):
            self.refuse(
                Reason.SEVERAL_SERIES,
                f"The frame has several series for each group, which differ in "
                f"{_columns(others)}. Aggregate them or name one first.",
                several_in=self.ends[self.origin(node)],
            )

    def in_unit(self, node: _Node, pin: UnitCell | None) -> None:
        """The pin may cut rows: a derive reads each input in every unit it has."""
        if pin is not None and not _same_unit(pin, node.rows.unit):
            self.refuse(
                Reason.UNIT_PIN,
                "The calculation picks one unit of a frame that is not known to hold that unit "
                "alone. Set the unit on the dataset, and read the dataset that gives.",
            )

    def usable(self, step: Mapping[str, Any]) -> None:
        """By the rule, and under the cause, dfo-apis refuses the step by."""
        found = {side: barred(step, side, self.lines) for side in ("input", "of") if side in step}
        if any(uses and self.lines[step[side]].ordinal for side, uses in found.items()):
            self.refuse(Reason.POSITIONS, cause="derived_input_ordinal")
        uses = frozenset[Use]().union(*found.values())
        if Use.DIVIDE in uses:
            self.refuse(Reason.RATE_DIVIDED, cause="quotient_of_side_unit_unsupported")
        if uses:
            self.refuse(Reason.RATE_SUM, cause="composed_unit_sum_unsupported")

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
        options: dict[str, Any] = {"allow_sparse": True} if op_spec.allow_sparse_breakdowns else {}
        node = self.source(op_spec.frame_ref, index)
        self.in_unit(node, op_spec.unit)
        node = self.at_level(node, op_spec.group_by)
        words = set(self.words(op_spec.group_by)) - {PERIOD}
        if TIME_PERIOD_COLUMN not in op_spec.group_by:
            options["period"] = "all"
        if op_spec.leave_out:
            options["leave_out"] = self.left_out(node, op_spec.leave_out)
        return self.reduced(node, words, operation=op_spec.aggregation, **options)

    def left_out(self, node: _Node, entries: Iterable[LeaveOut]) -> list[dict[str, Any]]:
        """By name alone: dfo-apis works out what each member covers."""
        members: dict[str, set[str]] = {}
        for entry in entries:
            members.setdefault(self.word(entry.column), set()).update(entry.values)
        if not ATTRIBUTE_WORDS.keys().isdisjoint(members):
            self.refuse(Reason.LEAVE_OUT_ATTRIBUTE)
        self.known(members, node)
        return [{"column": word, "values": sorted(members[word])} for word in sorted(members)]

    def rank(self, op_spec: RankOpSpec, index: int) -> _Node:
        options: dict[str, Any] = {"allow_sparse": True} if op_spec.allow_sparse_breakdowns else {}
        ranked = (*op_spec.rank_by, *op_spec.partition_by)
        words = self.words(ranked)
        node = self.source(op_spec.frame_ref, index)
        self.in_unit(node, op_spec.unit)
        # Said before what else the rank lacks, since no edit of the call ranks positions.
        self.usable({"op": "rank", "input": node.name})
        node = self.at_level(node, ranked)
        window = self.window(op_spec.window_start, op_spec.window_end, op_spec.rolling)
        if op_spec.per_period:
            node, step = self.per_period(node, op_spec, words, window)
        else:
            node, step = self.over_periods(node, op_spec, words, window)
        if op_spec.partition_by:
            within = sorted(words[len(op_spec.rank_by) :])
            if node.lines.keys <= set(within):
                self.refuse(Reason.PARTITION_EVERY_KEY)
            step["partition_by"] = within
        return self.write(
            op="rank",
            input=node.name,
            by=VALUE,
            order="asc" if op_spec.ascending else "desc",
            limit="all" if op_spec.limit is None else op_spec.limit,
            **step,
            **options,
        )

    def per_period(
        self,
        node: _Node,
        op_spec: RankOpSpec,
        words: Collection[str],
        window: tuple[object, object],
    ) -> tuple[_Node, dict[str, Any]]:
        if node.lines.spans:
            self.refuse(Reason.RANK_PER_SPAN)
        start, end = window
        period = "all" if start is None else _span(start, end)
        # `/v2` ranks one year with no `per_period`, which gives amounts alone. So a position within
        # one year is a rank of each year over a filter to that year.
        one = start is not None and start == end
        if start is not None and (one or self.reduces(node, op_spec, words)):
            node = self.windowed(node, start, end)
        node = self.ranked_lines(node, op_spec, words)
        if one:
            period = "all"
        step: dict[str, Any] = {"period": period, "per_period": True}
        if op_spec.limit is None:
            step["output"] = "position"
        return node, step

    def over_periods(
        self,
        node: _Node,
        op_spec: RankOpSpec,
        words: Collection[str],
        window: tuple[object, object],
    ) -> tuple[_Node, dict[str, Any]]:
        """A mean over several years is one mean over every row, so its `aggregate` spans the years
        too. The filter to the rank's years comes first, so that dfo-apis counts those years
        alone when it says how many of the combinations have a figure.
        """
        start, end = window
        if node.lines.spans:
            if start is not None:
                self.refuse_span("rank")
            node = self.ranked_lines(node, op_spec, words)
            # A ratio of two spans is one figure for each line too, which `/v2` reads as years.
            return node, {"period": "latest"} if node.lines.kind == "span" else _all_years(node)
        reduces = self.reduces(node, op_spec, words)
        if reduces and start is not None:
            node = self.windowed(node, start, end)
        if start is not None and start == end:
            return self.ranked_lines(node, op_spec, words), {"period": start}
        if op_spec.aggregation is None:
            if not node.lines.one_period:
                self.refuse(
                    Reason.SEVERAL_PERIODS,
                    "The frame may hold several years for each line, and the rank names neither "
                    "a year nor how to reduce them. Name one of the two.",
                )
            return self.ranked_lines(node, op_spec, words), _all_years(node)
        if op_spec.aggregation == "mean" and reduces:
            node = self.reduced(node, words, operation="mean", period="all", allow_sparse=True)
            return node, {"period": "latest"}
        node = self.ranked_lines(node, op_spec, words)
        step = {"period": "all" if start is None else _span(start, end)}
        # A sum is the default, which a definition leaves out.
        return node, step if op_spec.aggregation == "sum" else {
            **step,
            "operation": op_spec.aggregation,
        }

    def reduces(self, node: _Node, op_spec: RankOpSpec, words: Collection[str]) -> bool:
        return op_spec.aggregation is not None and bool(
            node.rows.unbound or node.lines.keys - node.lines.one_member - set(words)
        )

    def ranked_lines(
        self,
        node: _Node,
        op_spec: RankOpSpec,
        words: Collection[str],
    ) -> _Node:
        """The `aggregate` states `allow_sparse` because no call asks for it, and dfo-apis serves
        the `rank` itself at any share. It still warns with how many combinations have a figure.
        The one a call asks for keeps the floor unless the call lifts it.
        """
        if op_spec.aggregation is not None and (
            op_spec.aggregation not in AGGREGATIONS or self.reduces(node, op_spec, words)
        ):
            return self.reduced(node, words, operation=op_spec.aggregation, allow_sparse=True)
        self.known(words, node, described=True)
        self.one_series_each(node, words)
        return self.with_columns(node, words)

    def refuse_span(self, verb: str) -> NoReturn:
        self.refuse(
            Reason.SPAN_PERIODS,
            f"Each line of the frame is one figure for a span of years, so a {verb} over it has "
            "no year to read. Pass the frame it was made from, which holds the years.",
        )

    def growth(self, op_spec: GrowthOpSpec, index: int) -> _Node:
        node = self.source(op_spec.frame_ref, index)
        self.in_unit(node, op_spec.unit)
        words = self.words(op_spec.entity_by)
        self.known(words, node, described=True)
        self.one_series_each(node, words)
        if node.lines.spans:
            self.refuse_span("growth")
        node = self.with_columns(node, words)
        operation = "relative" if op_spec.change == "relative" else "difference"
        step = {"op": "growth", "input": node.name, "operation": operation}
        self.usable(step)
        start, end = self.window(op_spec.window_start, op_spec.window_end, op_spec.rolling)
        return self.write(**step, period={"from": start, "to": end})

    def share(self, op_spec: ShareOfOpSpec | QuotientOfOpSpec, index: int) -> _Node:
        columns, partners = op_spec.numerator_by, op_spec.denominator_by
        if partners and (missing := set(columns) - set(partners)):
            self.refuse(
                Reason.PAIRING_INCOMPLETE,
                f"The share pairs {_listed(missing)} with no column of its other side. Name one "
                "for it in denominator_by.",
            )
        pairs = self.pairs({column: partners.get(column, column) for column in columns})
        node = self.side(
            op_spec.frame_ref,
            op_spec.numerator_entity,
            op_spec.numerator_unit,
            index,
            keys=columns,
        )
        of = self.side(
            op_spec.denominator_frame_ref or op_spec.frame_ref,
            op_spec.denominator_entity,
            op_spec.denominator_unit,
            index,
            keys=[partners[column] for column in columns] if partners else (),
        )
        node = self.summed_by(node, pairs)
        if partners:
            of = self.summed_by(of, pairs.values())
        # Stated, since dfo-apis reads a share with no `match` from the other side's columns.
        step = {"by": _by(pairs), "match": "keyed" if partners else "pooled"} if pairs else {}
        return self.write(
            op="share",
            input=node.name,
            of=of.name,
            operation="quotient" if isinstance(op_spec, QuotientOfOpSpec) else "share",
            **step,
        )

    def summed_by(self, node: _Node, words: Collection[str]) -> _Node:
        """A share adds up its rows by `words` itself, except by a class or type."""
        self.known(words, node, described=True)
        if node.lines.names.issuperset(words):
            return node
        if node.rows.unbound or node.lines.keys - node.lines.one_member - set(words):
            return self.reduced(node, words, operation="sum", allow_sparse=True)
        return self.with_columns(node, words)

    def compare(self, op_spec: CompareOpSpec | SumOfOpSpec, index: int) -> _Node:
        left = (op_spec.frame_ref, op_spec.left_entity, op_spec.left_unit)
        right = (
            op_spec.right_frame_ref or op_spec.frame_ref,
            op_spec.right_entity,
            op_spec.right_unit,
        )
        # A difference is the right side less the left one.
        total = isinstance(op_spec, SumOfOpSpec)
        data, other = (left, right) if total else (right, left)
        pairs = self.pairs(op_spec.on)
        node = self.keyed_by(self.side(*data, index), pairs.keys())
        of = self.keyed_by(self.side(*other, index), pairs.values())
        # Left out, `by` is every key of two sides that name the same ones.
        default = node.lines.keys == of.lines.keys == pairs.keys() == set(pairs.values())
        step = {} if default and _same_names(pairs) else {"by": _by(pairs)}
        return self.write(
            op="compare",
            input=node.name,
            of=of.name,
            operation="sum" if total else "difference",
            **step,
        )

    def join(self, op_spec: JoinOpSpec, index: int) -> _Node:
        node = self.side(op_spec.frame_ref, {}, op_spec.left_unit, index)
        of = self.side(op_spec.right_frame_ref, {}, op_spec.right_unit, index)
        if node.name == of.name:
            self.refuse(
                Reason.JOIN_WITH_ITSELF,
                "A join matches two different frames or results. "
                "Pass another frame as right_frame_ref.",
            )
        keys = op_spec.join_keys
        # With no key named, a join matches on every column both sides have.
        shared = (node.lines.names | node.rows.unbound) & (of.lines.names | of.rows.unbound)
        pairs = self.pairs(
            {key: op_spec.right_keys.get(key, key) for key in keys or sorted(shared)}
        )
        if not pairs:
            self.refuse(Reason.COLUMN_UNKNOWN, cause="join_no_common_key_columns")
        sides = (node, pairs.keys()), (of, pairs.values())
        if not ATTRIBUTE_WORDS.keys().isdisjoint([*pairs, *pairs.values()]):
            for side, words in sides:
                self.known(words, side, described=True)
                self.one_series_each(side, words)
        node, of = (self.with_columns(side, words) for side, words in sides)
        return self.write(op="join", input=node.name, of=of.name, by=_by(pairs))

    def side(
        self,
        ref: FrameRef,
        entity: Mapping[str, str],
        pin: UnitCell | None,
        index: int,
        *,
        keys: Sequence[str] = (),
    ) -> _Node:
        node = self.source(ref, index)
        self.in_unit(node, pin)
        node = self.at_level(node, keys)
        for word, code in sorted(zip(self.words(entity), entity.values(), strict=True)):
            node = self.cut(node, word, [code])
        return node

    def filter(self, op_spec: FilterOpSpec, index: int) -> _Node:
        node = self.source(op_spec.frame_ref, index)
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
            case PlaceLevelPredicate(column=column, level=level, strict=strict):
                word = step_word(column.removesuffix("_type"))
                if word not in PARTY_WORDS:
                    self.refuse(
                        Reason.FILTER_TYPE,
                        f"{column} is no place's or party's type. "
                        "Name the members to keep with a category_match.",
                    )
                return self.level_kept(node, word, level, strict=strict)
            case CategoryMatchPredicate(column=column, values=values):
                if column == VALUE_COLUMN:
                    self.refuse(
                        Reason.FILTER_TYPE,
                        "A value is compared with a number. Use an ordered_threshold.",
                    )
                if column == TIME_PERIOD_COLUMN:
                    return self.kept(node, column=PERIOD, **{"in": sorted(set(values))})
                return self.cut(node, self.word(column), values)
            case OrderedThresholdPredicate():
                return self.kept(node, **self.threshold(predicate, node))

    def threshold(self, predicate: OrderedThresholdPredicate, node: _Node) -> dict[str, Any]:
        column, value = predicate.column, predicate.value
        comparison = _COMPARISONS[predicate.op]
        if column == TIME_PERIOD_COLUMN and isinstance(value, str | RelativeYear):
            bound = self.bound(value, predicate.rolling)
            return {"column": PERIOD, "comparison": comparison, "value": bound}
        if column == VALUE_COLUMN and isinstance(value, int | float):
            return {"column": VALUE, "comparison": comparison, "value": value}
        if column not in (TIME_PERIOD_COLUMN, VALUE_COLUMN):
            self.known([self.word(column)], node, described=True)
        self.refuse(
            Reason.FILTER_TYPE,
            "A comparison reads the value against a number, or the period against a year.",
        )

    def window(
        self,
        start: str | RelativeYear | None,
        end: str | RelativeYear | None,
        rolling: WindowRolling | None,
    ) -> tuple[object, object]:
        """A rolling overlay's population is left out: dfo-apis counts the latest period over every
        series.
        """
        if start is None or end is None:
            return None, None
        overlay = (None, None) if rolling is None else (rolling.window_start, rolling.window_end)
        return self.bound(start, overlay[0]), self.bound(end, overlay[1])

    def bound(self, literal: str | RelativeYear, reference: RollingRef | None) -> object:
        """A year as a number, or `latest` or `{"latest": k}`. `reference` makes a literal one
        relative.
        """
        relative = literal if reference is None else reference
        if isinstance(relative, str):
            return self.year(relative)
        return {"latest": relative.offset} if relative.offset else "latest"

    def year(self, period: str) -> int:
        if len(period) != 4 or not period.isdecimal() or period < "1000":
            self.refuse(Reason.PERIOD_NOT_YEAR)
        return int(period)


def _pair(ref: FrameRef) -> Pair:
    return (ref.spec_id, ref.content_version)


def _listed(words: Iterable[str]) -> str:
    return ", ".join(sorted(words))


def _parties(words: Iterable[str]) -> frozenset[str]:
    """Each class or type is replaced by the party or place it is of."""
    return frozenset(ATTRIBUTE_WORDS.get(word, word) for word in words)


def _columns(words: Iterable[str]) -> str:
    return ", ".join(f"${{{word}}}" for word in sorted(words))


def _span(start: object, end: object) -> dict[str, object]:
    if isinstance(start, dict) and end == "latest":
        return {"last": 1 - start["latest"]}
    return {"from": start, "to": end}


def _all_years(node: _Node) -> dict[str, Any]:
    operation = _of_one_row(node, op="rank", period="all")
    return {"period": "all", **({} if operation == "sum" else {"operation": operation})}


def _of_one_row(node: _Node, **step: Any) -> str:
    """A sum, or a mean over values that have no sum. Where the definition does not say what the
    values are, the unit does: the build adds up none of one measure per another, a single one
    included.
    """
    step = {**step, "input": node.name, "operation": "sum"}
    no_sum = barred(step, "input", {node.name: node.lines})
    return "mean" if no_sum or isinstance(node.rows.unit, ComposedUnit) else "sum"


def _by(pairs: Mapping[str, str]) -> str | list[str] | dict[str, str]:
    if not _same_names(pairs):
        return dict(sorted(pairs.items()))
    words = sorted(pairs)
    return words[0] if len(words) == 1 else words


def _same_names(pairs: Mapping[str, str]) -> bool:
    return all(one == other for one, other in pairs.items())


def _same_unit(pin: UnitCell, unit: UnitCell | None) -> bool:
    """A frame's cell may add how it was made, which a definition does not state."""
    if isinstance(pin, UnitRequest) and isinstance(unit, UnitRequest):
        return (pin.currency, pin.prices, pin.base_year) == (
            unit.currency,
            unit.prices,
            unit.base_year,
        )
    return pin == unit


__all__ = [
    "API_GAPS",
    "Definition",
    "Derive",
    "DeriveRefusal",
    "Reason",
    "SourceFrame",
    "VerbStep",
    "compile_derive",
]
