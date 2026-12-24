"""What a verb over `/v2` frames answers: its `VerbResult` and its digest, read from the
version dfo-apis built and its rows.

The version's facts state the years, the warnings, the members a step left out and the inputs
it read; the rows state the keys, values and unit. Names a fact takes from the posted
definition are written as the call's own (`CallWords.text`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import pyarrow as pa
from common.apis.derive import MEMBERS_LEFT_OUT, DerivedRows, DerivedVersion
from common.materialisation.frame_ref import FrameRef
from common.mcp.warning_audience import for_model
from common.reading.breakdown_labels import NO_LABELS, Cell, CellLabels
from common.reading.figures import SeriesPoint, UnitReading, series_summary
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

from analysis_mcp.derive.gaps import UNMATCHED, Gap
from analysis_mcp.derive.refusals import SIDES, CallWords
from analysis_mcp.digest.shared import (
    cell_label,
    column_nouns,
    counted,
    counts_only,
    cut_list_sentence,
    key_text,
    listed,
    printed,
    result_warnings_block,
    sentence_case,
    span_text,
    unit_of,
    unit_sentence,
    whole_ranking_kept,
)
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
from analysis_mcp.opspec.types import Verb
from analysis_mcp.summary.result import AnalysisWarning, VerbResult

# The longest caution a digest prints. A warning that two members overlap names both of them
# before it says what follows.
_CAUTION_CHARS = 600


@dataclass(frozen=True, slots=True)
class _Row:
    key: tuple[Cell, ...]
    period: str
    value: float
    unit: UnitCell | None


@dataclass(frozen=True, kw_only=True)
class DerivedAnswer:
    """The answer of a call. `rows` are the ones the digest can list, in the order it lists
    them, `units` each distinct unit of the result, and `caveats` and `gaps` what a reader of the
    figures must know beside them."""

    result: VerbResult
    op_spec: OpSpecVariant
    version: DerivedVersion
    rows: tuple[_Row, ...]
    units: tuple[UnitReading, ...]
    periods: tuple[str, str] | None
    positions: bool
    # Whether each value is a move between two rank positions.
    places: bool
    caveats: tuple[str, ...]
    gaps: tuple[Gap, ...] = ()

    @property
    def ref(self) -> FrameRef:
        return FrameRef(spec_id=self.result.spec_id, content_version=self.result.content_version)

    @property
    def cells(self) -> list[Cell]:
        """The cells the digest names."""
        named = [cell for entity in _entities(self.op_spec) for cell in entity]
        left_out = [cell for gap in self.gaps for member in gap.shown for cell in member]
        return [*named, *(cell for row in self.rows for cell in row.key), *left_out]

    @property
    def kept_by_limit(self) -> bool:
        return isinstance(self.op_spec, RankOpSpec) and self.op_spec.limit is not None

    def read_version(self, dataset_id: str) -> str | None:
        """The version of the input `dataset_id` the result was built from."""
        return next(
            (read.built for read in self.version.inputs if read.dataset_id == dataset_id), None
        )

    def digest(self, labels: CellLabels = NO_LABELS) -> str:
        """The answer as text, its cells read as `labels` names them."""
        token = cell_label.set(labels.label)
        try:
            sections = [self._heading(), unit_sentence(self.units), self._list(), self._latest()]
            if cautions := [*self.caveats, *(gap.text for gap in self.gaps)]:
                sections.append(result_warnings_block(cautions, limit=_CAUTION_CHARS))
        finally:
            cell_label.reset(token)
        if isinstance(cited := self.version.facts.get("cite_as"), str):
            sections.append(f"Cite this result as {cited}")
        return "\n\n".join(section for section in sections if section)

    def _heading(self) -> str:
        if isinstance(sentence := self.version.facts.get("sentence"), str) and sentence:
            return sentence
        size = counted(self.result.rows, ("row", "rows"))
        years = "" if self.periods is None else f", {span_text(*self.periods)}"
        return f"{_calculation(self.op_spec)}: {size}{years}."

    def _list(self) -> str | None:
        if not self.result.rows:
            return "No row is left. Widen the call, or read other data."
        if self.rows:
            lines = self._row_lines()
            ranking = self.kept_by_limit and whole_ranking_kept(self.result.rows, lines)
            if len(self.rows) < self.result.rows:
                more = self.result.rows - len(self.rows)
                lines.append(f"  ... and {counted(more, ('row', 'rows'))} more.")
        else:
            lines, ranking = self._series_lines(), False
        if lines and (ranking or not counts_only()):
            return "\n".join(lines)
        return cut_list_sentence(
            self.result.rows,
            ("row", "rows"),
            columns=self.result.role_keys or (),
            by_period=self.periods is not None and self.periods[0] != self.periods[1],
        )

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
                value = _places_text(row.value)
            else:
                value = f"rank {row.value:.0f}" if self.positions else texts[row.unit][row.value]
            unit = readings[row.unit]
            if len(self.units) > 1 and not _reads_whole(unit):
                value += f" ({unit.label})"
            lines.append(f"  - {', '.join(named)}: {value}")
        return lines

    def _series_lines(self) -> list[str]:
        """One line for each series the facts state whole, by its first, latest, lowest and
        highest values, or none when they state more than a list holds."""
        facts = self.version.facts
        series = facts.get("series") or []
        if self.positions or self.places or not 0 < len(series) <= LIST_CAP:
            return []
        if facts.get("series_total") != len(series):
            return []
        lines = []
        for entry in series:
            first, latest, lowest, highest = (
                SeriesPoint(str(entry[name]["period"]), float(entry[name]["value"]))
                for name in ("first", "latest", "lowest", "highest")
            )
            label, unit = entry.get("label"), self.units[0]
            if len(self.units) > 1:
                # The facts name a series' unit by its label alone.
                label = ", ".join(text for text in (label, entry.get("unit")) if text)
                unit = unit_of(None)
            text = series_summary(
                first=first,
                latest=latest,
                lowest=lowest,
                highest=highest,
                unit=unit,
                label=label,
                relative=self.op_spec.verb is not Verb.COMPARE,
            )
            lines.append(f"  - {text}")
        return lines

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


def answer_of(
    version: DerivedVersion, rows: DerivedRows, *, words: CallWords, gaps: Sequence[Gap] = ()
) -> DerivedAnswer:
    """The answer of the call of `words`, from the `version` it built and that version's
    `rows`. `gaps` is what the version leaves out and does not state."""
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
    warnings = tuple(
        AnalysisWarning(
            code=warning.code,
            severity=warning.severity or "warn",
            message=words.text(warning.detail or warning.code, params=warning.params),
        )
        for warning in version.warnings
    )
    found = tuple(
        AnalysisWarning(code=MEMBERS_LEFT_OUT, severity="warn", message=gap.text) for gap in gaps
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
        warnings=(*warnings, *found),
    )
    # A difference of positions is a number of places, and no place itself.
    positions = lines.positions and not lines.combined
    keys = (STAT_VAR_COLUMN, *rows.keys) if stat_vars > 1 else rows.keys
    return DerivedAnswer(
        result=result,
        op_spec=op_spec,
        version=version,
        rows=_listed_rows(table, keys, op_spec=op_spec, positions=positions),
        units=tuple(unit_of(cell) for cell in rows.units) or (unit_of(None),),
        periods=periods,
        positions=positions,
        places=lines.positions
        and isinstance(op_spec, GrowthOpSpec)
        and op_spec.change == "absolute",
        caveats=(*_moved(version), *(warning.message for warning in for_model(warnings))),
        gaps=tuple(gaps),
    )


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
    column = table.column(UNIT_COLUMN)
    codes = unit_codes(column)
    cells = unit_cells(column, codes)
    return tuple(
        _Row(
            tuple((key, row[key]) for key in keys if row[key] is not None),
            row[TIME_PERIOD_COLUMN],
            row[VALUE_COLUMN],
            cells[code],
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
        if left_out.kind in UNMATCHED and left_out.step == last["as"] and side in counts:
            named = left_out.params.get("combinations") or left_out.members
            counts[side] += int(left_out.params.get("count") or len(named))
    data, other = counts[last["input"]], counts[last["of"]]
    if verb is Verb.COMPARE:
        # A difference is the right side less the left, which `frame_ref` names.
        return other, data
    return data, 0 if verb in (Verb.SHARE_OF, Verb.QUOTIENT_OF) else other


def _places_text(change: float) -> str:
    """A move of `change` rank positions in words, since a negative number for an improvement
    misreads."""
    if not change:
        return "no change of place"
    direction = "better" if change < 0 else "worse"
    return f"{counted(abs(round(change)), ('place', 'places'))} {direction}"


def _moved(version: DerivedVersion) -> list[str]:
    return [
        f"The data of {read.dataset_id} changed after it was read: this result uses its version "
        f"{read.built} in place of {read.read}."
        for read in version.moved
    ]


def _calculation(op_spec: OpSpecVariant) -> str:
    """The calculation in a few words, for a version that states no sentence."""
    match op_spec:
        case AggregateOpSpec(group_by=columns):
            return f"{op_spec.aggregation.capitalize()}{_by(columns)}"
        case RankOpSpec():
            head = "Ranking" if op_spec.limit is None else f"First {op_spec.limit:,}"
            order = "lowest first" if op_spec.ascending else "highest first"
            return f"{head}{_by((*op_spec.rank_by, *op_spec.partition_by))}, {order}"
        case GrowthOpSpec():
            head = "Relative change" if op_spec.change == "relative" else "Change"
            return f"{head}{_by(op_spec.entity_by)}"
        case JoinOpSpec(join_keys=columns):
            return f"Rows both sides have{_by(columns)}"
        case FilterOpSpec():
            return "Rows the filter keeps"
    left, right = (
        key_text(entity) if entity else f"the {side}"
        for entity, side in zip(_entities(op_spec), _SIDE_NAMES[op_spec.verb], strict=True)
    )
    match op_spec:
        case CompareOpSpec(on=columns):
            text = f"{right} less {left}"
        case SumOfOpSpec(on=columns):
            text = f"{left} plus {right}"
        case ShareOfOpSpec(numerator_by=columns):
            text = f"{left} as a share of {right}"
        case QuotientOfOpSpec(numerator_by=columns):
            text = f"{left} divided by {right}"
    return sentence_case(f"{text}{_by(list(columns))}")


# What the first and second entity of a two-sided verb narrow (`_entities`).
_SIDE_NAMES = {
    Verb.COMPARE: ("left side", "right side"),
    Verb.SUM_OF: ("left side", "right side"),
    Verb.SHARE_OF: ("numerator", "denominator"),
    Verb.QUOTIENT_OF: ("numerator", "denominator"),
}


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


def _by(columns: Sequence[str]) -> str:
    return f" by {listed([column_nouns(column)[0] for column in columns])}" if columns else ""
