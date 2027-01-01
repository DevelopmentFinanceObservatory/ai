"""What a verb over `/v2` frames answers: its `VerbResult` and its digest, read from the
version dfo-apis built and its rows.

The version's facts state the years, the warnings, the members a step left out, those with a
figure in one of two years compared alone (`one_year_members`), and the inputs it read; the rows state the keys, values and unit.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, NamedTuple

import pyarrow as pa
from common.apis.derive import DATASET_MOVED, DerivedRows, DerivedVersion, reads_parties_alone
from common.apis.versions import AnswerUnusable
from common.materialisation.frame_ref import FrameRef
from common.mcp.warning_audience import ONE_YEAR_MEMBERS, for_model
from common.reading.breakdown_labels import NO_LABELS, Cell, CellLabels
from common.reading.figures import UnitReading
from common.reading.share_amounts import AMOUNT_COLUMNS, Amounts, ShareAmounts, amounts_of
from common.reading.version_notes import (
    moved_note,
    series_lines,
    unstated_side_note,
    version_heading,
)
from dfo_analysis_engine.definition.lines import FLOW_PARTIES
from dfo_analysis_engine.definition.values import Values
from dfo_analysis_engine.run.artifact import Interval, Observation, Time
from dfo_client_contract.analysis_summary import LIST_CAP
from dfo_frame_grammar import mint_content_version, unit_cells, unit_codes
from dfo_frame_grammar.grammar import (
    STAT_VAR_COLUMN,
    TIME_PERIOD_COLUMN,
    UNIT_COLUMN,
    VALUE_COLUMN,
    UnitCell,
)
from pydantic import ValidationError

from analysis_mcp.derive.lines import step_word
from analysis_mcp.derive.positions import Member
from analysis_mcp.derive.refusals import SIDES, CallWords, frame_arguments
from analysis_mcp.digest.one_year import one_year_cells, one_year_warning
from analysis_mcp.digest.shared import (
    cell_label,
    counted,
    counts_only,
    cut_list_sentence,
    key_text,
    ordinal_text,
    printed,
    result_warnings_block,
    span_text,
    unit_of,
    unit_sentence,
)
from analysis_mcp.opspec.identity import OpSpecVariant
from analysis_mcp.opspec.models import (
    CompareOpSpec,
    GrowthOpSpec,
    QuotientOfOpSpec,
    RankOpSpec,
    ShareOfOpSpec,
    SumOfOpSpec,
)
from analysis_mcp.opspec.types import Verb
from analysis_mcp.summary.one_year import OneYearMembers
from analysis_mcp.summary.result import AnalysisWarning, VerbResult

# The longest caution a digest prints. A warning that two members overlap names both of them
# before it says what follows.
_CAUTION_CHARS = 600

# The kinds of `members_left_out` that count keys one side of a step has and the other has no
# value to pair with.
_UNMATCHED = frozenset({"unmatched", "period_unmatched", "zero_denominator"})


@dataclass(frozen=True, slots=True)
class _Row:
    key: tuple[Cell, ...]
    period: str
    value: float
    unit: UnitCell | None
    # The two amounts a row of a share was divided from.
    amounts: Amounts | None = None


class DerivedDigest(NamedTuple):
    """A digest's `text`, and the `[start, end)` lines of it that a reader short of room drops
    one by one, the last first (`common.mcp.meta_keys.DIGEST_LIST_LINES_META_KEY`). A list of one
    line is the figure itself, so it is none of them."""

    text: str
    list_lines: tuple[tuple[int, int], ...]


@dataclass(frozen=True, kw_only=True)
class DerivedAnswer:
    """The answer of a call. `rows` are the ones the digest can list, in the order it lists
    them, `units` each distinct unit of the result, and `caveats` what a reader of the figures must
    know beside them. `carried` are the role columns of the result that tell no row apart, by
    its definition (`Lines.held_to_one`)."""

    result: VerbResult
    op_spec: OpSpecVariant
    version: DerivedVersion
    rows: tuple[_Row, ...]
    units: tuple[UnitReading, ...]
    periods: tuple[str, str] | None
    positions: bool
    # Whether each value is a move between two rank positions, and the positions of each
    # member that are known.
    places: bool
    caveats: tuple[str, ...]
    moves: Mapping[Member, tuple[int, int]] = field(default_factory=dict)
    carried: tuple[str, ...] = ()
    # The version of each dataset the call names, by the dataset's id.
    read: Mapping[str, str] = field(default_factory=dict)
    # The amounts behind each row of a share.
    amounts: ShareAmounts | None = None
    # What the version states of the members behind each change with a figure in one of its two
    # years alone, until `stating_one_year` words them.
    one_year_members: tuple[OneYearMembers, ...] = ()

    @property
    def ref(self) -> FrameRef:
        return FrameRef(spec_id=self.result.spec_id, content_version=self.result.content_version)

    @property
    def cells(self) -> list[Cell]:
        """The cells the digest names, those of the one-year statement first, so that a cut in
        how many labels are read leaves it named."""
        named = [cell for entity in _entities(self.op_spec) for cell in entity]
        rows = (cell for row in self.rows for cell in row.key)
        return [*one_year_cells(self.one_year_members), *named, *rows]

    @property
    def kept_by_limit(self) -> bool:
        return isinstance(self.op_spec, RankOpSpec) and self.op_spec.limit is not None

    def read_version(self, dataset_id: str) -> str | None:
        """The version of `dataset_id` the result was built from, or the one the call read of a
        dataset whose steps the calculation holds."""
        return next(
            (read.built for read in self.version.inputs if read.dataset_id == dataset_id),
            self.read.get(dataset_id),
        )

    def stating_one_year(self, labels: CellLabels) -> DerivedAnswer:
        """The answer with its `one_year_members` worded as the first of its warnings and
        caveats (`one_year_warning`), each member by its label in `labels`, so that its result and
        its digest state one text."""
        token = cell_label.set(labels.label)
        try:
            own = one_year_warning(self.one_year_members, role_keys=self.result.role_keys)
        finally:
            cell_label.reset(token)
        if own is None:
            return replace(self, one_year_members=())
        # dfo-apis words the same members in a warning of the calculation's own build. One that
        # an input passes on is about other members.
        said = {
            each.detail
            for each in self.version.warnings
            if each.code == own.code and not each.inputs
        }
        others = (each for each in self.result.warnings if each.message not in said)
        return replace(
            self,
            result=self.result.model_copy(update={"warnings": (own, *others)}),
            caveats=(own.message, *(each for each in self.caveats if each not in said)),
            one_year_members=(),
        )

    def digest(self, labels: CellLabels = NO_LABELS) -> str:
        """The answer as text, its cells read as `labels` names them."""
        return self.written(labels).text

    def written(self, labels: CellLabels = NO_LABELS) -> DerivedDigest:
        """The digest with where its list lines sit."""
        if self.one_year_members:
            return self.stating_one_year(labels).written(labels)
        token = cell_label.set(labels.label)
        try:
            lines = self._figure_lines()
            figures = "\n".join(lines) if lines else self._no_figures()
            head = [text for text in (self._heading(), unit_sentence(self.units)) if text]
            note = None if self.amounts is None or not lines else self.amounts.unit_note
            sections = [*head, figures, note, self._latest()]
            if self.caveats:
                sections.append(result_warnings_block(self.caveats, limit=self._caution_chars))
        finally:
            cell_label.reset(token)
        if isinstance(cited := self.version.facts.get("cite_as"), str):
            sections.append(f"Cite this result as {cited}")
        text = "\n\n".join(section for section in sections if section)
        start = len("".join(f"{section}\n\n" for section in head).splitlines())
        runs = tuple((start + at, start + at + 1) for at in range(len(lines)))
        return DerivedDigest(text, runs if len(runs) > 1 else ())

    def _heading(self) -> str:
        if heading := version_heading(self.version.facts):
            return "\n\n".join(heading)
        size = counted(self.result.rows, ("row", "rows"))
        years = "" if self.periods is None else f", {span_text(*self.periods)}"
        return f"The result has {size}{years}."

    def _figure_lines(self) -> list[str]:
        """The lines that state the result's figures, its rows or its series, none where it has
        too many of both. A caller that asks for lists as counts (`counts_only`) hands the digest
        to a writer who may have no card to read a figure from, so it gets them too: a result over
        several periods by its series, which take the fewest lines, and the caller cuts the lines
        to its own bound (`DerivedDigest.list_lines`)."""
        by_series = counts_only() and self._by_period and not isinstance(self.op_spec, RankOpSpec)
        if by_series and (lines := self._series_lines()):
            return lines
        if not self.rows:
            return self._series_lines()
        lines = self._row_lines()
        if len(self.rows) < self.result.rows:
            more = self.result.rows - len(self.rows)
            lines.append(f"  ... and {counted(more, ('row', 'rows'))} more.")
        return lines

    def _no_figures(self) -> str:
        if not self.result.rows:
            return "No row is left. Widen the call, or read other data."
        return cut_list_sentence(
            self.result.rows,
            ("row", "rows"),
            columns=self.result.role_keys or (),
            by_period=self._by_period,
        )

    @property
    def _caution_chars(self) -> int:
        """The longest caution the digest prints. The one-year statement, which words at most
        `common.reading.one_year.MAX_STATED` changes, prints whole."""
        own = (len(each.message) for each in self.result.warnings if each.code == ONE_YEAR_MEMBERS)
        return max(_CAUTION_CHARS, *own, 0)

    @property
    def _by_period(self) -> bool:
        return self.periods is not None and self.periods[0] != self.periods[1]

    def _row_lines(self) -> list[str]:
        by_unit: dict[UnitCell | None, list[float]] = {}
        for row in self.rows:
            by_unit.setdefault(row.unit, []).append(row.value)
        readings = {cell: unit_of(cell) for cell in by_unit}
        texts = {cell: printed(values, unit=readings[cell]) for cell, values in by_unit.items()}
        several = len({row.period for row in self.rows}) > 1
        lines = []
        for row in self.rows:
            named = [key_text(row.key)] if row.key else []
            if several or not named:
                named.append(row.period.replace("/", " to "))
            if self.places:
                value = _places_text(row.value, self._move(row))
            else:
                value = f"rank {row.value:.0f}" if self.positions else texts[row.unit][row.value]
            if self.amounts is not None and row.amounts is not None:
                value += f" ({self.amounts.text(row.amounts)})"
            unit = readings[row.unit]
            if len(self.units) > 1 and not _reads_whole(unit):
                value += f" ({unit.label})"
            lines.append(f"  - {', '.join(named)}: {value}")
        return lines

    def _move(self, row: _Row) -> tuple[int, int] | None:
        held = dict(row.key)
        member = tuple(held.get(name) for name in self.result.role_keys or ())
        return self.moves.get((*member, row.period))

    def _series_lines(self) -> list[str]:
        """One line for each series the facts state whole, by its first, latest, lowest and
        highest values, or none when they state more than a list holds."""
        if self.positions or self.places:
            return []
        lines = series_lines(
            self.version.facts,
            cap=LIST_CAP,
            unit=self.units[0],
            relative=self.op_spec.verb is not Verb.COMPARE,
            amounts=self.amounts,
        )
        return [f"  - {line}" for line in lines]

    def _latest(self) -> str | None:
        """The year the call's relative years were counted from, and how many series have no
        value for it."""
        resolved = self.version.resolved_periods
        if resolved is None or resolved.period is None:
            return None
        text = (
            f"The latest year is {resolved.period}, the last one at least half of the series have."
            if resolved.rule == "half1"
            else f"The latest year is {resolved.period}."
        )
        if resolved.left_out:
            count = counted(len(resolved.left_out), ("series", "series"))
            verb = "has" if len(resolved.left_out) == 1 else "have"
            text += f" {count} {verb} no value for it."
        return text


def _reads_whole(unit: UnitReading) -> bool:
    """Whether a figure printed in `unit` says all of it, where a money unit's price basis or
    another unit's name is left out."""
    if unit.kind == "money":
        return unit.label == unit.currency_noun
    return unit.kind in ("percent", "relative_change") or not unit.label


def moves_places(words: CallWords) -> bool:
    """Whether the call of `words` gives the change of rank positions, in places."""
    return (
        words.derive.lines.ordinal
        and isinstance(words.op_spec, GrowthOpSpec)
        and words.op_spec.change == "absolute"
    )


def lists_past_preview(version: DerivedVersion, words: CallWords) -> bool:
    """Whether the digest can name a row that the preview of `version` does not reach: the head of
    a ranking, or the latest year of a series among few enough to list."""
    total = version.facts.get("series_total")
    return isinstance(words.op_spec, RankOpSpec) or (type(total) is int and total <= LIST_CAP)


def answer_of(
    version: DerivedVersion,
    rows: DerivedRows,
    *,
    words: CallWords,
    moves: Mapping[Member, tuple[int, int]] | None = None,
    amounts: ShareAmounts | None = None,
) -> DerivedAnswer:
    """The answer of the call of `words`, from the `version` it built, whose warnings are in
    dfo-apis' words for a reader, and that version's `rows`. `moves` holds the two positions of each member whose change of position is known
    by them (`analysis_mcp.derive.positions`), and `amounts` those behind each row of a share."""
    op_spec, lines = words.op_spec, words.derive.lines
    table = rows.frame.table
    count = table.num_rows
    labels = sorted(table.column(TIME_PERIOD_COLUMN).unique().to_pylist())
    periods = (labels[0].split("/")[0], labels[-1].split("/")[-1]) if labels else None
    stat_vars = len(table.column(STAT_VAR_COLUMN).unique())
    time: Time | None = None
    if periods is not None:
        spans = any("/" in label for label in labels)
        time = (
            Interval(start=periods[0], end=periods[1], contiguous=None) if spans else Observation()
        )
    dropped, right_dropped = _dropped(version, words=words)
    warnings = (
        *_moved(version),
        *(
            AnalysisWarning(
                code=warning.code,
                severity=warning.severity or "warn",
                message=warning.detail or warning.code,
            )
            for warning in version.warnings
        ),
    )
    result = VerbResult(
        spec_id=version.dataset_id,
        content_version=version.version_id,
        frame_content_version=mint_content_version(frame_sha256=str(version.facts["rows_sha256"])),
        rows=count,
        role_keys=rows.keys,
        stat_var_count=stat_vars,
        dropped_key_count=dropped,
        right_dropped_key_count=right_dropped,
        exclusions=None,
        time=time,
        warnings=warnings,
    )
    # A difference of positions is a number of places, and no place itself.
    positions = lines.values is Values.POSITIONS
    keys = (STAT_VAR_COLUMN, *rows.keys) if stat_vars > 1 else rows.keys
    return DerivedAnswer(
        result=result,
        op_spec=op_spec,
        version=version,
        rows=_listed_rows(
            _with_amounts(table, amounts), keys, op_spec=op_spec, positions=positions
        ),
        units=tuple(unit_of(cell) for cell in rows.units) or (unit_of(None),),
        periods=periods,
        positions=positions,
        places=moves_places(words),
        moves=moves or {},
        amounts=amounts,
        carried=tuple(column for column in rows.keys if step_word(column) in lines.held_to_one),
        read={
            source.frame.dataset_id: source.frame.version_id for source in words.sources.values()
        },
        caveats=(*_unstated(version, words), *(each.message for each in for_model(warnings))),
        one_year_members=_one_year_members(version, words),
    )


def _one_year_members(version: DerivedVersion, words: CallWords) -> tuple[OneYearMembers, ...]:
    """The `one_year_members` of `version`, each with the frame whose totals it compares. Empty
    where dfo-apis states none, or does not know them.

    Raises:
        AnswerUnusable: The facts are outside the contract.
    """
    try:
        return tuple(
            OneYearMembers.model_validate({**entry, "frame": _compared(entry, version, words)})
            for entry in version.facts.get("one_year_members") or ()
        )
    except (KeyError, TypeError, ValidationError) as exc:
        raise AnswerUnusable("the version's one_year_members are outside the contract") from exc


def _compared(entry: Mapping[str, Any], version: DerivedVersion, words: CallWords) -> FrameRef:
    """The frame of the totals that `entry` compares, by the pair the call names it by. Totals
    that are a step of the calculation have no frame of their own, so theirs is the first one
    they add up. An input the build read at another version than the call is at that version,
    which has the figures stated, and the result's own pair stands for a frame whose steps were
    calculated again from later data."""
    derive = words.derive
    datasets = {**derive.inputs, **derive.within}
    name = entry["step"] if entry["step"] in datasets else entry["inputs"][0]
    built = next((each for each in version.inputs if each.name == name), None)
    if built is not None and built.moved:
        return FrameRef(spec_id=built.dataset_id, content_version=built.built)
    if built is not None or not version.moved:
        for argument, ref in frame_arguments(words.op_spec).items():
            source = words.sources.get(argument)
            if source is not None and source.frame.dataset_id == datasets.get(name):
                return ref
    if built is not None:
        return FrameRef(spec_id=built.dataset_id, content_version=built.built)
    return FrameRef(spec_id=version.dataset_id, content_version=version.version_id)


def _unstated(version: DerivedVersion, words: CallWords) -> list[str]:
    """What the figures cover on each side of the flow that an input's definition says nothing
    of and the calculation keeps no column for."""
    if not reads_parties_alone(version.facts):
        return []
    inputs = [source.frame.rows.unbound for source in words.sources.values()]
    notes = []
    for word in sorted(FLOW_PARTIES - words.derive.rows.unbound):
        if not any(word in unbound for unbound in inputs):
            continue
        one_side = not all(word in unbound for unbound in inputs)
        notes.append(unstated_side_note(word, one_side=one_side))
    return notes


def _with_amounts(table: pa.Table, amounts: ShareAmounts | None) -> pa.Table:
    """`table` with the amounts of each row beside it, so that a ranking orders both."""
    if amounts is None:
        return table
    stated = [row.amounts for row in amounts.rows]
    stated += [None] * (table.num_rows - len(stated))
    for side, name in enumerate(AMOUNT_COLUMNS):
        cells = [None if pair is None else pair[side] for pair in stated]
        table = table.append_column(name, pa.array(cells, pa.float64()))
    return table


def _listed_rows(
    table: pa.Table, keys: Sequence[str], *, op_spec: OpSpecVariant, positions: bool
) -> tuple[_Row, ...]:
    """The rows a digest lists: all of them where a list holds them, else the first of one
    ranking, else none. A ranking's rows come in rank order, within each period and group it
    ranks apart; the rows of a version do not."""
    apart: tuple[str, ...] = ()
    if isinstance(op_spec, RankOpSpec):
        period = (TIME_PERIOD_COLUMN,) if op_spec.per_period else ()
        apart = (*period, *(key for key in keys if key in op_spec.partition_by))
        ascending = op_spec.ascending or positions
        order = [(name, "ascending") for name in apart]
        table = table.sort_by([*order, (VALUE_COLUMN, "ascending" if ascending else "descending")])
        if not apart:
            table = table.slice(0, LIST_CAP)
    if table.num_rows > LIST_CAP:
        return ()
    names = [*keys, TIME_PERIOD_COLUMN, VALUE_COLUMN]
    names += [name for name in AMOUNT_COLUMNS if name in table.column_names]
    column = table.column(UNIT_COLUMN)
    codes = unit_codes(column)
    cells = unit_cells(column, codes)
    return tuple(
        _Row(
            tuple((key, row[key]) for key in keys if row[key] is not None),
            row[TIME_PERIOD_COLUMN],
            row[VALUE_COLUMN],
            cells[code],
            amounts_of([row.get(name) for name in AMOUNT_COLUMNS]),
        )
        for row, code in zip(table.select(names).to_pylist(), codes.codes.to_pylist(), strict=True)
    )


def _dropped(version: DerivedVersion, *, words: CallWords) -> tuple[int, int]:
    """How many keys of the call's `frame_ref`, and of its other frame, its last step left out
    for want of a match."""
    last, verb = words.derive.steps[-1], words.op_spec.verb
    if verb not in SIDES:
        return 0, 0
    counts = {last["input"]: 0, last["of"]: 0}
    for left_out in version.members_left_out:
        side = left_out.params.get("input")
        if left_out.kind in _UNMATCHED and left_out.step == last["as"] and side in counts:
            named = left_out.params.get("combinations") or left_out.members
            counts[side] += int(left_out.params.get("count") or len(named))
    data, other = counts[last["input"]], counts[last["of"]]
    if verb is Verb.COMPARE:
        # A difference is the right side less the left, which `frame_ref` names.
        return other, data
    return data, 0 if verb in (Verb.SHARE_OF, Verb.QUOTIENT_OF) else other


def _places_text(change: float, move: tuple[int, int] | None) -> str:
    """A change of rank position in words, since a negative number for an improvement
    misreads, with the two positions of `move` where they are known."""
    if not change:
        return (
            "no change of place" if move is None else f"no change of place, {ordinal_text(move[0])}"
        )
    direction = "better" if change < 0 else "worse"
    places = f"{counted(abs(round(change)), ('place', 'places'))} {direction}"
    return (
        places
        if move is None
        else f"{places}, from {ordinal_text(move[0])} to {ordinal_text(move[1])}"
    )


def _moved(version: DerivedVersion) -> tuple[AnalysisWarning, ...]:
    """The warning that `version` was built from later data than its caller read. It is a fact
    of this call, so the version's stored warnings do not hold it. A card and a later step
    repeat its words, which hold for them too."""
    if not version.moved:
        return ()
    return (AnalysisWarning(code=DATASET_MOVED, severity="warn", message=moved_note()),)


def _entities(op_spec: OpSpecVariant) -> tuple[tuple[Cell, ...], ...]:
    """The members each side of a two-sided verb is narrowed to, its `frame_ref` side first."""
    match op_spec:
        case CompareOpSpec() | SumOfOpSpec():
            sides = (op_spec.left_entity, op_spec.right_entity)
        case ShareOfOpSpec() | QuotientOfOpSpec():
            sides = (op_spec.numerator_entity, op_spec.denominator_entity)
        case _:
            return ()
    return tuple(tuple(entity.items()) for entity in sides)
