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
`step1` with what a step reads before it. A step is written as the canonical form states it,
which writes out some defaults and leaves others unsaid. A step two others read is written once.

One verb is one step, except where `/v2` reads a verb's input another way:

- An op-spec entity narrows its side with a `filter` step for each column, and each predicate
  of a `filter` is a step. A verb's `place_level` is a `filter` step under each side it reads.
- A `rank` over fewer columns than its input's lines have takes an `aggregate` first. Its mean
  over several years is one mean over every row, so that `aggregate` spans the years too. A
  `filter` to the rank's own years comes before it, so that dfo-apis counts those years alone
  when it says how many of the combinations have a figure.
- An `aggregate` the compiler adds under a `rank` states `allow_sparse`.
  No call asks for that step, and dfo-apis serves the `rank` itself at any share. It adds up the
  same rows either way, and warns `combinations_missing` with how many have a figure. The
  `aggregate` a call asks for keeps the floor unless the call lifts it.
- `compare` pairs two sides on all their keys, so a side with a key the call does not pair on
  takes an `aggregate`. It holds one row for each group there, so it changes no value, and
  dfo-apis holds it to no floor.
- The class or type of a party or place is a column only of an `aggregate` by it. A `rank`,
  `growth`, `share` or `compare` that names one reads an `aggregate` by it and by the columns that
  tell the lines apart, and a `share` the sum by its own columns. A `join` by one matches two sides
  with one line for each group, such as two sums by class. dfo-apis then leaves out the group
  totals that the lines of that `aggregate` may overlap.
- A rank position within one year is a `filter` to that year under a `rank` of each year.

Derived datasets nest to a depth of `MAX_DEPTH`. A frame at that depth is no input of another
one, so the definition holds that frame's own steps and reads what the frame read. Any other
frame is an input, and its build is used again.

`README.md` beside this module says what the caller passes for each frame and where it reads it.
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

# The bounds of one derive (`x-input-bounds` of the `/v2` contract, which the tests compare).
MAX_INPUTS = 8
MAX_STEPS = 20
MAX_DEPTH = 3
# The analysis nodes the steps may expand to, a step read twice counted twice
# (`dfo_apis.datasets.analysis.runner.requests.DEFAULT_MAX_NODES`).
MAX_NODES = 64
# The columns one step may pair its sides by (`maxItems` of a step's `by`).
MAX_KEYS = 8

_COMPARISONS = {"gt": ">", "gte": ">=", "lt": "<", "lte": "<=", "eq": "=", "ne": "!="}

# A frame key holds its spec_id and content_version.
type Pair = tuple[str, str]


class Reason(StrEnum):
    """Why a unit has no derived definition."""

    # Forms `/v2` has no step for (`API_GAPS`).
    LEAVE_OUT_ATTRIBUTE = "leave_out_attribute"
    PARTITION_EVERY_KEY = "partition_every_key"
    PARTY_ATTRIBUTE = "party_attribute"
    PERIOD_NOT_YEAR = "period_not_year"
    RANK_PER_SPAN = "rank_per_span"
    STAT_VAR = "stat_var"
    # A frame or an argument the calculation cannot read as it is.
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
    # The bounds of one derive.
    TOO_DEEP = "too_deep"
    TOO_MANY_INPUTS = "too_many_inputs"
    TOO_MANY_KEYS = "too_many_keys"
    TOO_MANY_NODES = "too_many_nodes"
    TOO_MANY_STEPS = "too_many_steps"


# For each unsupported operation, give the edit that a v2 calculation can use.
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
    """A frame a unit reads: the version of a `/v2` dataset, base or derived.

    A sum or a breakdown `get_data` read is a derived dataset. `depth` is 0 for a base
    dataset, and one more than its deepest input's for a derived one. `definition` is that of a
    frame at `MAX_DEPTH`, and `None` for one that can be an input, or that a definition fixes an
    input's version of, which no bare dataset id states.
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
    """One verb of a unit. `ref` is the pair later steps name its result by, which can be
    any pair no frame of the unit has. `place_level` is the argument of that name the
    `aggregate`, `rank` and `share_of` tools take, which no op-spec holds."""

    ref: FrameRef
    op_spec: OpSpecVariant
    place_level: PlaceLevel | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class Derive:
    """The derived definition of one result, with the lines, the facts of the rows
    and the depth that a later unit reading its dataset states in its `SourceFrame`.

    `sources` holds the frame of each input by the input's name, and `versions` every version
    of it that was read: one, or several where two frames written out were built from
    different ones. `within` names, for each input and step of a frame written out, that
    frame's dataset."""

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
        """The body of `POST /v2/datasets`."""
        return {"derive": {"inputs": self.inputs, "steps": self.steps}}


@dataclass(frozen=True, slots=True, kw_only=True)
class DeriveRefusal:
    """Why a unit has no derived definition. `detail` is a `string.Template` whose fields are the
    words of columns, which the frame's own columns fill. It is empty where dfo-apis refuses the
    same step under a `cause`, whose words (`common.reading.v2_refusals`) then say why. `step` is the result of the verb that stops
    it, `None` for a bound the whole derive passes. Under `ROLE_NOT_OPEN`, `columns` names the
    roles to open, `dataset_id` the dataset to open them on, and `not_opened` why dfo-apis did
    not. Under `COLUMN_UNKNOWN`, `columns` names each provider or recipient that the frame of
    `dataset_id` lacks. They are empty otherwise. Under `SEVERAL_SERIES`, `several_in` is the
    dataset of the side that has them. `called` is the frame column the call names each word by."""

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


# The edit of a calculation past a bound of one derive, and of one whose frames bring steps of
# their own, which a second call over its result would bring again.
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
    # The column the call names each word by, but for the period, a common noun in a refusal.
    called: dict[str, str] = field(default_factory=dict)
    # The name of each step by its content, and of each input by its dataset.
    by_content: dict[bytes, str] = field(default_factory=dict)
    by_dataset: dict[str, str] = field(default_factory=dict)
    # The frame and the versions of each input by its name.
    sources: dict[str, SourceFrame] = field(default_factory=dict)
    versions: dict[str, set[str]] = field(default_factory=dict)
    # The version of each dataset the unit itself names, and the dataset by the name of the
    # input or step that gives its rows.
    named: dict[str, str] = field(default_factory=dict)
    ends: dict[str, str] = field(default_factory=dict)
    within: dict[str, str] = field(default_factory=dict)
    # The lines of each input and step by its name, and the facts of its rows.
    lines: dict[str, Lines] = field(default_factory=dict)
    rows: dict[str, RowFacts] = field(default_factory=dict)
    results: dict[int, _Node] = field(default_factory=dict)
    depth: int = 0
    # The verb being compiled, which a refusal names.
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
        """The edit that brings the calculation within the bounds of one derive."""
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

    # --- What a verb reads -------------------------------------------------------------

    def verb(self, index: int) -> _Node:
        """The result of the step at `index`, compiled when first read."""
        if (known := self.results.get(index)) is not None:
            return known
        reader, self.at = self.at, self.steps[index]
        node = self.compiled(self.at.op_spec, index)
        self.at = reader
        self.results[index] = node
        return node

    def source(self, ref: FrameRef, index: int) -> _Node:
        """What `ref` names in the step at `index`: an earlier step's result, or a frame."""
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
        """The input that reads `frame`, one for each dataset."""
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
        """The last step of `frame`, whose own steps are written over what it read."""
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

    # --- The steps ---------------------------------------------------------------------

    def write(self, **step: Any) -> _Node:
        """The step `step`, written once however often it is read."""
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
        """An `aggregate` of `node` by `words`, and by period unless `options` state
        `period: "all"`."""
        self.known(words, node, described=True)
        by = sorted(words)
        if not by and "period" not in options:
            by = [PERIOD]
        return self.write(op="aggregate", input=node.name, by=by, operation=operation, **options)

    def reduced(
        self, node: _Node, words: Collection[str], *, operation: str, **options: Any
    ) -> _Node:
        """`node` reduced by `operation` to one row for each group of `words`, and of period
        unless `options` state `period: "all"`."""
        if operation not in AGGREGATIONS:
            self.refuse(
                Reason.AGGREGATION_UNKNOWN,
                f"{operation} is no aggregation. Use {_listed(AGGREGATIONS)}.",
            )
        return self.aggregated(node, words, operation=operation, **options)

    def keyed_by(self, node: _Node, words: Collection[str]) -> _Node:
        """`node`, which has one row for each group of `words` and period, with no key outside
        `words`."""
        self.known(words, node, described=True)
        self.one_series_each(node, words)
        if node.lines.keys <= set(words) <= node.lines.names:
            return node
        operation = _of_one_row(node, op="aggregate", by=sorted(words))
        # Each group has one row, and dfo-apis holds only a step that adds rows to a coverage floor.
        return self.aggregated(node, words, operation=operation)

    def with_columns(self, node: _Node, words: Collection[str]) -> _Node:
        """`node` with each class and type among `words` as a column of its lines, each of which
        keeps its value."""
        self.known(words, node, described=True)
        if node.lines.names.issuperset(words):
            return node
        if node.rows.unbound:
            self.refuse_unbound(node.rows.unbound, node)
        return self.keyed_by(node, node.lines.keys.union(words))

    def windowed(self, node: _Node, start: object, end: object) -> _Node:
        """`node` filtered to the periods from `start` to `end`."""
        if start == end:
            return self.kept(node, column=PERIOD, comparison="=", value=start)
        node = self.kept(node, column=PERIOD, comparison=">=", value=start)
        return self.kept(node, column=PERIOD, comparison="<=", value=end)

    def cut(self, node: _Node, word: str, codes: Iterable[str]) -> _Node:
        """`node` filtered to `codes` of the column `word`."""
        self.known([word], node, described=True)
        return self.kept(node, column=word, **{"in": sorted(set(codes))})

    def kept(self, node: _Node, **where: Any) -> _Node:
        """`node` filtered to the rows `where` keeps."""
        return self.write(op="filter", input=node.name, where=where)

    def at_level(self, node: _Node, columns: Sequence[str]) -> _Node:
        """`node` cut to the verb's own `place_level`, when it states one. The level is of the
        first of `columns` that holds a place or a party, else of the one that the first type among
        them describes, and of the place when there is neither."""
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
        """`node` filtered to the places of `word` at `level`. `strict` refuses a place whose
        level is not known."""
        self.known([word], node)
        stated = {"strict": True} if strict else {}
        return self.kept(node, column=word, place_level=str(level), **stated)

    # --- Columns -----------------------------------------------------------------------

    def words(self, columns: Collection[str]) -> list[str]:
        """The word of each of `columns`, in their order."""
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
        """The word of the `of` column each word of an `input` column pairs with."""
        if len(columns) > MAX_KEYS:
            self.refuse(
                Reason.TOO_MANY_KEYS,
                f"The step pairs its sides by {len(columns)} columns, over the {MAX_KEYS} one "
                "step takes. Name fewer.",
            )
        return dict(zip(self.words(columns), self.words(list(columns.values())), strict=True))

    # --- Checks ------------------------------------------------------------------------

    def known(self, words: Iterable[str], node: _Node, *, described: bool = False) -> None:
        """Refuse a word that names no column a step over `node` may name. With `described` it may
        name the class or type of a party or place of `node`."""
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
        """The input or step with the rows of the frame that the first side of `node` leads
        back to."""
        name, inputs = node.name, {step["as"]: step["input"] for step in self.written}
        while name not in self.ends:
            name = inputs[name]
        return name

    def refuse_unbound(self, words: Collection[str], node: _Node) -> NoReturn:
        # Only a step that keeps its input's columns leaves one unbound, so the column is that
        # of the dataset the inputs lead back to.
        self.refuse(
            Reason.ROLE_NOT_OPEN,
            f"The dataset's definition leaves {_columns(words)} unbound, so no step can name it.",
            columns=words,
            dataset_id=self.ends[self.origin(node)],
        )

    def one_series_each(self, node: _Node, words: Collection[str]) -> None:
        """Refuse a verb that takes one row for each group of `words` and period over a node
        whose lines differ in another key."""
        lines = node.lines
        if others := lines.keys - lines.one_member - set(words):
            self.refuse(
                Reason.SEVERAL_SERIES,
                f"The frame has several series for each group, which differ in "
                f"{_columns(others)}. Aggregate them or name one first.",
                several_in=self.ends[self.origin(node)],
            )

    def in_unit(self, node: _Node, pin: UnitCell | None) -> None:
        """Refuse a unit pin that may cut rows. The unit is the input dataset's own, bound in
        its definition, and a derive reads each input in every unit it holds."""
        if pin is not None and not _same_unit(pin, node.rows.unit):
            self.refuse(
                Reason.UNIT_PIN,
                "The calculation picks one unit of a frame that is not known to hold that unit "
                "alone. Set the unit on the dataset, and read the dataset that gives.",
            )

    def usable(self, step: Mapping[str, Any]) -> None:
        """Refuse a `step` that does with the values it reads what they may not be used for, by
        the rule and under the cause dfo-apis refuses it by."""
        found = {side: barred(step, side, self.lines) for side in ("input", "of") if side in step}
        if any(uses and self.lines[step[side]].ordinal for side, uses in found.items()):
            self.refuse(Reason.POSITIONS, cause="derived_input_ordinal")
        uses = frozenset[Use]().union(*found.values())
        if Use.DIVIDE in uses:
            self.refuse(Reason.RATE_DIVIDED, cause="quotient_of_side_unit_unsupported")
        if uses:
            self.refuse(Reason.RATE_SUM, cause="composed_unit_sum_unsupported")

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
        """The members of `entries` a sum of `node` leaves out, each column once, by name alone:
        dfo-apis works out what each of them covers."""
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
        """What a rank of each period on its own reads, and its members for the periods."""
        if node.lines.spans:
            self.refuse(Reason.RANK_PER_SPAN)
        start, end = window
        period = "all" if start is None else _span(start, end)
        # `/v2` ranks one year with no `per_period`, which gives amounts alone.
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
        """What one rank over a window reads, and its members for the periods: the year, the
        span and how each line's years become one value."""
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
        """Whether a rank by `words` reduces several rows of `node` for one period."""
        return op_spec.aggregation is not None and bool(
            node.rows.unbound or node.lines.keys - node.lines.one_member - set(words)
        )

    def ranked_lines(
        self,
        node: _Node,
        op_spec: RankOpSpec,
        words: Collection[str],
    ) -> _Node:
        """`node` with one line for each group of `words`."""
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
        """A side of a share by `words`, which adds up its rows by them itself, but for a class or
        type."""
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
        """One side of a two-sided verb keyed by `keys`, cut to the member `entity` names in
        each column."""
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

    # --- Periods -----------------------------------------------------------------------

    def window(
        self,
        start: str | RelativeYear | None,
        end: str | RelativeYear | None,
        rolling: WindowRolling | None,
    ) -> tuple[object, object]:
        """A window's two bounds (`bound`), `None` when it has none.

        A rolling overlay's population is left out: dfo-apis counts the latest period over
        every series of every input a relative step reads."""
        if start is None or end is None:
            return None, None
        overlay = (None, None) if rolling is None else (rolling.window_start, rolling.window_end)
        return self.bound(start, overlay[0]), self.bound(end, overlay[1])

    def bound(self, literal: str | RelativeYear, reference: RollingRef | None) -> object:
        """A period as a definition states it: a year as a number, and a year relative to the
        latest, which `reference` makes of a literal one, as `latest` or `{"latest": k}`."""
        relative = literal if reference is None else reference
        if isinstance(relative, str):
            return self.year(relative)
        return {"latest": relative.offset} if relative.offset else "latest"

    def year(self, period: str) -> int:
        """The four-digit year `period` is, from 1000."""
        if len(period) != 4 or not period.isdecimal() or period < "1000":
            self.refuse(Reason.PERIOD_NOT_YEAR)
        return int(period)


def _pair(ref: FrameRef) -> Pair:
    return (ref.spec_id, ref.content_version)


def _listed(words: Iterable[str]) -> str:
    return ", ".join(sorted(words))


def _parties(words: Iterable[str]) -> frozenset[str]:
    """`words`, with the party or place that each class or type among them is of."""
    return frozenset(ATTRIBUTE_WORDS.get(word, word) for word in words)


def _columns(words: Iterable[str]) -> str:
    """`words` as the fields of a refusal's `detail` that stand for the frame's columns."""
    return ", ".join(f"${{{word}}}" for word in sorted(words))


def _span(start: object, end: object) -> dict[str, object]:
    """The span of years from `start` to `end`: `{"last": n}` for the last ones."""
    if isinstance(start, dict) and end == "latest":
        return {"last": 1 - start["latest"]}
    return {"from": start, "to": end}


def _all_years(node: _Node) -> dict[str, Any]:
    """The periods of a rank over every year of `node`, which has one row for each line and is
    ranked by that row's own value. A sum is the default, which a definition leaves out."""
    operation = _of_one_row(node, op="rank", period="all")
    return {"period": "all", **({} if operation == "sum" else {"operation": operation})}


def _of_one_row(node: _Node, **step: Any) -> str:
    """The operation by which `step` gives the value of each single row of `node`: a sum, or a
    mean over values that have no sum. Where the definition does not say what the values are, the
    unit does: the build adds up none of one measure per another, a single one included."""
    step = {**step, "input": node.name, "operation": "sum"}
    no_sum = barred(step, "input", {node.name: node.lines})
    return "mean" if no_sum or isinstance(node.rows.unit, ComposedUnit) else "sum"


def _by(pairs: Mapping[str, str]) -> str | list[str] | dict[str, str]:
    """`pairs` as a definition writes them: a name, a sorted list of names the sides share, or
    a map from the input's columns to the other side's."""
    if not _same_names(pairs):
        return dict(sorted(pairs.items()))
    words = sorted(pairs)
    return words[0] if len(words) == 1 else words


def _same_names(pairs: Mapping[str, str]) -> bool:
    return all(one == other for one, other in pairs.items())


def _same_unit(pin: UnitCell, unit: UnitCell | None) -> bool:
    """Whether `pin` names `unit`. A definition states a conversion by its currency, prices and
    base year, and a frame's cell may add how it was made."""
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
