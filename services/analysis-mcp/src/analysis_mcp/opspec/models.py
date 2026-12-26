"""The op-spec schema: the closed verb set every toolkit tool call expands into.

Nine verbs, closed at the `Verb` enum: `aggregate`, `compare`, `growth`,
`rank`, `share_of`, `join`, `filter`, `sum_of`, and `quotient_of`. Each verb is
its own pydantic model carrying `frame_ref` plus that verb's keyword-only
parameters. There is no single "parameters" bag, because every model sets
`extra="forbid"` and pydantic's `BaseModel.__init__` refuses positional
arguments. `OpSpec` unions the nine, discriminated on `verb`, so a verb outside
the closed set, a positional call or an unknown key refuses at parse time,
before an engine runs.

Per-verb parameter content is minimal here: each verb's correctness policy
(aggregate's null-skip rule, share_of's coverage-match rule, and so on)
belongs to that verb's implementation. This schema fixes the outer shape: the
verb field, the keyword-only, no-positional, no-unknown-key discipline, and
the one piece of parameter vocabulary shared across verbs, `filter`'s
row-value predicates, closed to `OrderedThresholdPredicate`,
`CategoryMatchPredicate` and `PlaceLevelPredicate`.

`frame_ref` is `common.materialisation.frame_ref.FrameRef`: one pair type,
`{spec_id, content_version}`, naming either a Datasets snapshot or a prior
toolkit result (see that model for the two families it accepts). A tool
declares each frame argument as `FrameRefArgument`, whose `content_version` is
optional.

A period can be stated as rolling. The op-spec keeps the literal period
(`window_start`, `window_end`, a threshold's `value`), which is all an engine
reads, and a `rolling` overlay beside it says how that literal follows the
latest period of the data: `RollingRef` on a window bound of `growth` or
`rank` (`WindowRolling`) and on a `time_period` threshold of `filter`. The
overlay is hashed with the literals, so a rolling call and a fixed call over
the same periods compute the same rows under different `ops_` ids. Nothing in
this module reads a frame. Whoever builds the call resolves the latest period
and writes the literals.

A window bound or a `time_period` threshold may instead be a `RelativeYear`,
`{anchor: "latest", offset: n}`, in place of the year. Such a call states no
overlay: dfo-apis' runner takes the populations from the call's recipe tree,
fills the year from its one latest year and stores the overlay with the
recipe. Only the runner computes it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Annotated, Any, Literal, Self, TypedDict

from common.materialisation.frame_ref import FrameRef
from dfo_analysis_engine.spec.hashed_fields import HASHED_WHEN_SET
from dfo_analysis_engine.spec.rolling import ANCHOR_KEY_PATTERN
from dfo_frame_grammar.grammar import ComposedUnit as ComposedUnitCell
from dfo_frame_grammar.grammar import StatVarPart as StatVarPartCell
from dfo_frame_grammar.grammar import UnitCell, UnitRequest, unit_cell_from_json
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PlainSerializer,
    PlainValidator,
    WithJsonSchema,
    field_validator,
    model_validator,
    with_config,
)

from analysis_mcp.opspec.types import (
    MAX_AGGREGATION_NAME_CHARS,
    MAX_CATEGORY_VALUE_CHARS,
    MAX_COLUMN_NAME_CHARS,
    MAX_RANK_LIMIT,
    ConvertedUnit,
    FilterRolling,
    OrderedThresholdPredicate,
    Predicate,
    Verb,
    WindowRolling,
    WindowYear,
    check_window_rolling,
    window_order,
)
from analysis_mcp.opspec.units import unit_json

# A composed pin as a tool's input schema advertises it. A caller copies one
# from a `unit_heterogeneous` refusal and never writes one, so the schema
# states where the object comes from and `_parse_pinned_unit` holds its shape.
_ComposedUnitPin = Annotated[
    dict[str, object],
    WithJsonSchema(
        {
            "type": "object",
            "description": ("A composed unit's object, as a unit_heterogeneous refusal lists it."),
        }
    ),
]


def _parse_pinned_unit(value: object) -> UnitCell:
    """A unit pin as the engines compare it against a frame's `unit` cells:
    a unit ref stays a string, a converted-unit object becomes the
    `UnitRequest` a converted cell holds, and a composed-unit object the
    `ComposedUnit` a composed cell holds. `unit_cell_from_json` decides
    which objects are units, the same check a frame's own cells pass, so a
    pin and a cell can never disagree on the shape."""
    if isinstance(value, (UnitRequest, ComposedUnitCell)):
        return value
    if isinstance(value, str):
        if len(value) > MAX_COLUMN_NAME_CHARS:
            raise ValueError(f"a unit ref has at most {MAX_COLUMN_NAME_CHARS} characters")
        return value
    if isinstance(value, Mapping):
        unit = unit_cell_from_json(value)
        assert unit is not None
        if isinstance(unit, ComposedUnitCell):
            for part in (unit.numerator, unit.denominator):
                ref = part.stat_var if isinstance(part, StatVarPartCell) else part
                if isinstance(ref, str) and len(ref) > MAX_COLUMN_NAME_CHARS:
                    raise ValueError(
                        f"a composed unit's ref has at most {MAX_COLUMN_NAME_CHARS} characters"
                    )
        return unit
    raise ValueError(
        "a unit pin is a unit ref string, a converted-unit object or a composed-unit object"
    )


# A verb's unit pin: a unit ref, a converted unit, or a composed unit. Each
# form is exactly what a `unit_heterogeneous` refusal's `fix["units"]` lists,
# and the op-spec dumps a converted or composed unit as that same object.
PinnedUnit = Annotated[
    UnitCell,
    PlainValidator(
        _parse_pinned_unit,
        json_schema_input_type=Annotated[str, Field(max_length=MAX_COLUMN_NAME_CHARS)]
        | ConvertedUnit
        | _ComposedUnitPin,
    ),
    PlainSerializer(unit_json),
]


class _OpSpecBase(BaseModel):
    """Fields every verb's op-spec carries."""

    model_config = ConfigDict(extra="forbid")

    frame_ref: FrameRef


_LeftOutColumn = Annotated[
    str,
    Field(
        min_length=1,
        max_length=MAX_COLUMN_NAME_CHARS,
        description="The column the members are on, such as origin, destination or crsPurpose.",
    ),
]
_LeftOutValues = Annotated[
    tuple[Annotated[str, Field(min_length=1, max_length=MAX_CATEGORY_VALUE_CHARS)], ...],
    Field(min_length=1, description="The members: dcids, or a sector's code or label."),
]


@with_config(ConfigDict(extra="forbid"))
class LeaveOutArgument(TypedDict):
    """Members of one column a sum leaves out."""

    column: _LeftOutColumn
    values: _LeftOutValues


class LeftOutCoverage(BaseModel):
    """What one name left out covers: the cells `refs` left out besides its own, whether it
    is a `group`, whose members those are, and the codes of a sector the data holds and
    the graph says nothing of (`unstated`)."""

    model_config = ConfigDict(extra="forbid")

    refs: tuple[str, ...]
    group: Annotated[bool, HASHED_WHEN_SET] = False
    unstated: Annotated[tuple[str, ...], HASHED_WHEN_SET] = ()


class LeaveOut(BaseModel):
    """Members of one column a sum leaves out, as an op-spec holds them.

    `covered` states what each of `values` covers. dfo-apis fills it when it computes
    the sum and refuses a request stating it, so a stored op-spec holds it and a
    call's arguments (`LeaveOutArgument`, `tool_arguments`) do not.
    """

    model_config = ConfigDict(extra="forbid")

    column: _LeftOutColumn
    values: _LeftOutValues
    covered: Annotated[dict[str, LeftOutCoverage] | None, HASHED_WHEN_SET] = Field(
        default=None, exclude_if=lambda covered: covered is None
    )


class AggregateOpSpec(_OpSpecBase):
    """`aggregate`'s own reduction parameters.

    `aggregation` is deliberately a plain, length-bounded `str` rather than a
    pydantic `Literal`. The closed vocabulary (`AGGREGATIONS`) is enforced
    by dfo-apis' analysis runner, so a caller naming an aggregation outside
    the closed set reaches the runner's `operation_uncovered` refusal, with the vocabulary listed in `fix`,
    rather than a generic pydantic schema error indistinguishable from a
    malformed request.

    `unit` disambiguates a heterogeneous input frame. Left `None`, aggregate
    refuses over more than one distinct unit (`unit_heterogeneous`, with the
    candidate units in the refusal's `fix["units"]`). A retry supplying one
    of those values here, a unit ref or the object of a converted or
    composed unit, pins the aggregate to that unit's rows.

    `allow_sparse_breakdowns`, left `False`, counts every `group_by` column in
    the coverage grid. Set, the runner leaves the `stat_var_<axis>` columns a
    summed breakdown keeps out of the grid, so a breakdown cell no row fills
    counts as no gap. Every other column, `stat_var` included, still counts.
    The reduction reads only the rows present either way, so an empty cell
    adds nothing to a sum and is left out of a mean, a min and a max.

    `leave_out` names members a sum adds up without, on columns it adds across.
    It is left out of a dump while empty.
    """

    verb: Literal[Verb.AGGREGATE] = Verb.AGGREGATE
    group_by: tuple[Annotated[str, Field(min_length=1, max_length=MAX_COLUMN_NAME_CHARS)], ...] = ()
    aggregation: str = Field(min_length=1, max_length=MAX_AGGREGATION_NAME_CHARS)
    unit: PinnedUnit | None = None
    allow_sparse_breakdowns: Annotated[bool, HASHED_WHEN_SET] = False
    leave_out: Annotated[tuple[LeaveOut, ...], HASHED_WHEN_SET] = Field(
        default=(), exclude_if=lambda left_out: not left_out
    )

    @model_validator(mode="after")
    def _leaves_out_of_a_pooled_sum(self) -> Self:
        """Refuse `leave_out` under another reduction, or on a column `group_by` keeps."""
        if self.leave_out and self.aggregation != "sum":
            raise ValueError("leave_out takes aggregation sum only")
        if grouped := [one.column for one in self.leave_out if one.column in self.group_by]:
            raise ValueError(
                f"leave_out names {grouped}, which group_by keeps apart; name a column the "
                "sum adds across"
            )
        return self


_Column = Annotated[str, Field(min_length=1, max_length=MAX_COLUMN_NAME_CHARS)]


class PairingInvalidError(ValueError):
    """An `on` that pairs no columns member by member: a list naming a column
    twice or holding something other than a column name, or a mapping pairing
    two columns with one or holding something other than column names."""


def _listed_columns(columns: Sequence[object]) -> dict[str, str]:
    """A list `on` as a mapping: it names each column on both sides, so it is the
    mapping of each column to itself, and both spellings hash alike."""
    if not all(isinstance(column, str) for column in columns):
        raise PairingInvalidError(f"on lists something other than a column name: {list(columns)}")
    if len(set(columns)) != len(columns):
        raise PairingInvalidError(f"on names a column twice: {list(columns)}")
    return {column: column for column in columns if isinstance(column, str)}


def _listed_pairing(value: object) -> object:
    """`on` as a mapping where it has one reading: `None` (an `on` left null, as
    one left out) is no pairing, and a list is read as a mapping (`_listed_columns`).
    Anything else is returned as given, for the field's type and
    `_one_other_column_each` to check."""
    if value is None:
        return {}
    return _listed_columns(value) if isinstance(value, list | tuple) else value


def _one_partner_each(on: Mapping[Any, Any]) -> dict[str, str]:
    """`on` as a dict, refused when a key or value is not a column name or two
    of its columns pair with one column."""
    if not all(isinstance(column, str) for pair in on.items() for column in pair):
        raise PairingInvalidError(f"on maps something other than column names: {dict(on)}")
    partners = list(on.values())
    if len(set(partners)) != len(partners):
        raise PairingInvalidError(f"on pairs two columns with one column: {dict(on)}")
    return dict(on)


class _SlicePairOpSpec(_OpSpecBase):
    """The two-slice parameters `compare` and `sum_of` share.

    Each side is a *slice*: `frame_ref` (the base class's
    field) plus `left_entity`, a `{role_column: value}` binding narrowing it
    to one entity's own time series -- empty when `frame_ref` already names
    exactly one entity. `right_frame_ref` names the other side; left `None`,
    the other side is a *second slice of the same frame_ref* (`right_entity`
    then does the narrowing), which is what makes "two frame_refs" and "two
    slices of one frame" the same shape with one field left unset rather
    than two different op-specs.

    `left_unit`/`right_unit` pin each side's unit independently, the same
    disambiguation-retry shape `AggregateOpSpec.unit` uses -- one side's
    heterogeneous unit refusal never blocks resolving the other.

    `on` pairs the two sides member by member, as dfo-apis'
    `dfo_analysis_engine.paired_verbs.paired` computes it. It maps each member column
    of the call's `data` side to the column of its `other` side holding the
    same entities, as `{"destination": "observationAbout"}`, or lists columns
    both sides name alike, which it stores as each column mapped to itself.
    `data` is `sum_of`'s `frame_ref` and `compare`'s `right_frame_ref` side, so
    a call gives `data` plus or minus `other`. Two `data` columns paired with
    one `other` column refuse, named by the left and right sides. An empty `on`
    leaves each side one series and stays out of the hash preimage
    (`HASHED_WHEN_SET`), so an empty `on` and no `on` field give the same hash.
    """

    right_frame_ref: FrameRef | None = None
    left_entity: dict[
        Annotated[str, Field(max_length=MAX_COLUMN_NAME_CHARS)],
        Annotated[str, Field(max_length=MAX_CATEGORY_VALUE_CHARS)],
    ] = Field(default_factory=dict)
    right_entity: dict[
        Annotated[str, Field(max_length=MAX_COLUMN_NAME_CHARS)],
        Annotated[str, Field(max_length=MAX_CATEGORY_VALUE_CHARS)],
    ] = Field(default_factory=dict)
    left_unit: PinnedUnit | None = None
    right_unit: PinnedUnit | None = None
    on: Annotated[
        dict[_Column, _Column],
        BeforeValidator(
            _listed_pairing, json_schema_input_type=dict[_Column, _Column] | list[_Column]
        ),
        HASHED_WHEN_SET,
    ] = Field(default_factory=dict)

    @field_validator("on")
    @classmethod
    def _one_other_column_each(cls, on: dict[str, str]) -> dict[str, str]:
        """Refuse two columns of `data` paired with one column of `other`, naming
        each by its side: `data` is a `compare`'s right side and a `sum_of`'s left."""
        paired = list(on.values())
        if len(set(paired)) != len(paired):
            data, other = ("right", "left") if issubclass(cls, CompareOpSpec) else ("left", "right")
            raise ValueError(f"on pairs two {data}-side columns with one {other}-side column")
        return on


class CompareOpSpec(_SlicePairOpSpec):
    """`compare`'s parameters: two slices, compared over their intersected periods."""

    verb: Literal[Verb.COMPARE] = Verb.COMPARE


class SumOfOpSpec(_SlicePairOpSpec):
    """`sum_of`'s parameters: two slices, added over their intersected periods."""

    verb: Literal[Verb.SUM_OF] = Verb.SUM_OF


class GrowthOpSpec(_OpSpecBase):
    """`growth`'s own endpoint policy parameters.

    `window_start`/`window_end` are whole calendar years (`YYYY`) -- the
    endpoint policy (`dfo_analysis_engine.verbs.growth`'s own docstring) reads each
    entity's rows in those two years and counts coverage over the integer
    calendar span between them, so both are pinned to that
    format at the schema layer rather than the general `time_period` grammar
    (which also allows `YYYY-MM`/`YYYY-MM-DD`).

    `entity_by` names the role column(s) identifying each entity whose own
    growth rate is computed -- the same "grouping columns" shape
    `AggregateOpSpec.group_by` uses, empty meaning the whole frame is one
    entity's own series.

    `change` picks the arithmetic: `relative` (the default) computes
    `(value_end - value_start) / value_start`, undefined -- and refused --
    over a zero or sign-crossing base; `absolute` computes
    `value_end - value_start` directly, defined over any base including
    zero or a sign crossing (`dfo_analysis_engine.verbs.growth`'s own docstring).
    A `Literal` rather than `AggregateOpSpec.aggregation`'s open,
    engine-enforced `str`: the vocabulary is fixed at two members forever,
    so there is no retry-friendlier engine refusal being traded away by
    catching an unknown mode at the schema layer instead.

    `rolling` says which of the two years follow the latest period
    (`WindowRolling`). The years stay literal and keep the ordering rule.
    A bound may instead be a `RelativeYear`, which the runner fills; two
    relative bounds keep the ordering rule by their offsets.
    """

    verb: Literal[Verb.GROWTH] = Verb.GROWTH
    window_start: WindowYear
    window_end: WindowYear
    entity_by: tuple[
        Annotated[str, Field(min_length=1, max_length=MAX_COLUMN_NAME_CHARS)], ...
    ] = ()
    unit: PinnedUnit | None = None
    change: Literal["relative", "absolute"] = "relative"
    rolling: Annotated[WindowRolling | None, HASHED_WHEN_SET] = None

    @model_validator(mode="after")
    def _window_is_ordered(self) -> GrowthOpSpec:
        order = window_order(self.window_start, self.window_end)
        if order is not None and order <= 0:
            raise ValueError("window_end must be a later year than window_start")
        return self

    @model_validator(mode="after")
    def _rolling_agrees_with_the_window(self) -> GrowthOpSpec:
        check_window_rolling(
            self.rolling, window_start=self.window_start, window_end=self.window_end
        )
        return self


class RankOpSpec(_OpSpecBase):
    """`rank`'s own coverage-floor parameters.

    `rank_by` names the role column(s) identifying each ranked entity --
    required and non-empty, since ranking with no entity-identifying column
    would rank a single, undifferentiated row. `aggregation`, left `None`,
    ranks each entity's own single already-present value directly; set to
    one of `AGGREGATIONS`, it reduces each
    entity's rows first (optionally windowed by `window_start`/`window_end`,
    which -- like `GrowthOpSpec`'s own fields -- must both be set or both be
    `None`) via the aggregate engine before ranking the reduced values.

    `per_period`, left `False` (the default), collapses the window into one
    ranking, one row per entity. Set to
    `True`, the window's periods stay apart: each period is ranked on its
    own, and the output carries one row per entity per period whose own
    `value` is that entity's rank *position* in that period, not the
    measured value the collapsing mode emits (`dfo_analysis_engine.verbs.rank`'s
    own module docstring). `aggregation` still means "reduce to one value
    before ranking", now per (entity, period) cell rather than per entity,
    needed only when a cell carries more than one row.

    `limit`, left `None`, keeps every ranked entity. Set, it keeps every
    entity whose rank number is at most `limit`, within each period under
    `per_period`; a value shared at the boundary keeps every entity that
    shares it. A limited per-period ranking's `value` is the measured value,
    not the rank position.

    `rolling` says which of the window's years follow the latest period
    (`WindowRolling`), and names only a bound that is set. A bound may
    instead be a `RelativeYear`, as on `GrowthOpSpec`.

    `partition_by`, left empty, ranks every entity in one ranking. Set, it
    names the role columns of each partition: the entities sharing a
    partition's values are ranked among themselves, with their own rank
    numbers, ties and `limit`. It names no column `rank_by` names.

    `allow_sparse_breakdowns` is `AggregateOpSpec`'s, over the grid of
    `partition_by` and `rank_by`.
    """

    verb: Literal[Verb.RANK] = Verb.RANK
    rank_by: tuple[Annotated[str, Field(min_length=1, max_length=MAX_COLUMN_NAME_CHARS)], ...] = (
        Field(min_length=1)
    )
    aggregation: str | None = Field(default=None, max_length=MAX_AGGREGATION_NAME_CHARS)
    window_start: WindowYear | None = None
    window_end: WindowYear | None = None
    unit: PinnedUnit | None = None
    ascending: bool = False
    per_period: bool = False
    limit: Annotated[int | None, HASHED_WHEN_SET] = Field(default=None, ge=1, le=MAX_RANK_LIMIT)
    rolling: Annotated[WindowRolling | None, HASHED_WHEN_SET] = None
    partition_by: Annotated[
        tuple[Annotated[str, Field(min_length=1, max_length=MAX_COLUMN_NAME_CHARS)], ...],
        HASHED_WHEN_SET,
    ] = ()
    allow_sparse_breakdowns: Annotated[bool, HASHED_WHEN_SET] = False

    @model_validator(mode="after")
    def _partition_is_apart_from_the_ranked(self) -> RankOpSpec:
        if shared := sorted(set(self.partition_by) & set(self.rank_by)):
            raise ValueError(f"partition_by names columns rank_by names too: {shared}")
        return self

    @model_validator(mode="after")
    def _window_bounds_are_paired(self) -> RankOpSpec:
        if (self.window_start is None) != (self.window_end is None):
            raise ValueError("window_start and window_end must both be set, or both be None")
        order = window_order(self.window_start, self.window_end)
        if order is not None and order < 0:
            raise ValueError("window_end must not be earlier than window_start")
        return self

    @model_validator(mode="after")
    def _rolling_agrees_with_the_window(self) -> RankOpSpec:
        check_window_rolling(
            self.rolling, window_start=self.window_start, window_end=self.window_end
        )
        return self


class _TwoSidedOpSpec(_OpSpecBase):
    """The numerator/denominator parameters `share_of` and `quotient_of`
    share: two slices, each narrowed and unit-pinned on its own, and the
    columns that key the result. `ShareOfOpSpec`'s docstring describes each
    field.
    """

    denominator_frame_ref: FrameRef | None = None
    numerator_entity: dict[
        Annotated[str, Field(max_length=MAX_COLUMN_NAME_CHARS)],
        Annotated[str, Field(max_length=MAX_CATEGORY_VALUE_CHARS)],
    ] = Field(default_factory=dict)
    denominator_entity: dict[
        Annotated[str, Field(max_length=MAX_COLUMN_NAME_CHARS)],
        Annotated[str, Field(max_length=MAX_CATEGORY_VALUE_CHARS)],
    ] = Field(default_factory=dict)
    numerator_unit: PinnedUnit | None = None
    denominator_unit: PinnedUnit | None = None
    numerator_by: tuple[
        Annotated[str, Field(min_length=1, max_length=MAX_COLUMN_NAME_CHARS)], ...
    ] = ()
    denominator_by: dict[
        Annotated[str, Field(min_length=1, max_length=MAX_COLUMN_NAME_CHARS)],
        Annotated[str, Field(min_length=1, max_length=MAX_COLUMN_NAME_CHARS)],
    ] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _denominator_by_keys_are_known(self) -> Self:
        """Every `denominator_by` key must be a column `numerator_by` itself
        names -- a key outside `numerator_by` names nothing this call could
        ever key its output by.
        """
        unknown = sorted(set(self.denominator_by) - set(self.numerator_by))
        if unknown:
            raise ValueError(
                f"denominator_by names column(s) numerator_by does not carry: {unknown}. "
                f"numerator_by: {list(self.numerator_by)}."
            )
        return self


class ShareOfOpSpec(_TwoSidedOpSpec):
    """`share_of`'s own numerator/denominator parameters.

    Mirrors `CompareOpSpec`'s two-side shape exactly, renamed left/right to
    numerator/denominator: `frame_ref` (the base class's field) is the
    numerator's own slice, `denominator_frame_ref` left `None` means "the
    other side is a second slice of the same frame_ref" (the same "two
    frame_refs, or two slices of one frame" unification `CompareOpSpec`'s
    own docstring explains). `numerator_entity`/`denominator_entity` narrow
    each side; empty binds nothing, and -- unlike `compare`'s ambiguous-
    slice refusal -- more than one row per period on a side is not an
    error here, it is summed (`dfo_analysis_engine.paired_verbs.share_of`'s own
    docstring: "fsum for any summed side").

    `numerator_unit`/`denominator_unit` pin each side's unit independently,
    the same disambiguation-retry shape `CompareOpSpec.left_unit`/
    `right_unit` use.

    `numerator_by` names role column(s), on the numerator's own frame, to
    key the output by -- one row per (key, period) instead of one row per
    period. `denominator_by` pairs each `numerator_by` column with the
    denominator's own column carrying that same role, **by name, never by
    position**: `analysis_mcp.opspec.identity._normalise_parameters` sorts every
    array-shaped field, so two independently sorted column lists would
    silently pair the wrong columns whenever the two sides' own
    alphabetical orders disagree. `denominator_by` is a JSON
    object precisely so JCS sorts its *members*, not the pairing itself --
    the same reason `numerator_entity`/`denominator_entity` need no
    canonicalisation of their own beyond key order.
    `denominator_by` left empty means a pooled denominator, the total every
    numerator key divides by; when non-empty it must name every
    `numerator_by` column -- a partial mapping is refused at the engine
    (`ShareOfKeyUnknownError`), not here.
    """

    verb: Literal[Verb.SHARE_OF] = Verb.SHARE_OF


class QuotientOfOpSpec(_TwoSidedOpSpec):
    """`quotient_of`'s parameters: `ShareOfOpSpec`'s two slices and keying,
    divided per key and period over the periods each key shares with its
    denominator (`dfo_analysis_engine.paired_verbs.quotient_of`).

    A non-empty `denominator_by` names every `numerator_by` column. A
    partial mapping pairs the columns it leaves out with nothing, so it is
    refused here and never reaches the engine.
    """

    verb: Literal[Verb.QUOTIENT_OF] = Verb.QUOTIENT_OF

    @model_validator(mode="after")
    def _denominator_by_is_total(self) -> Self:
        missing = sorted(set(self.numerator_by) - set(self.denominator_by))
        if self.denominator_by and missing:
            raise ValueError(
                f"denominator_by leaves out numerator_by column(s): {missing}. Name the "
                "denominator's column for each, or leave denominator_by empty to divide "
                "every key by one pooled denominator."
            )
        return self


class JoinOpSpec(_OpSpecBase):
    """`join`'s own key parameters.

    Unlike `compare`/`share_of`, `join` always needs two genuinely distinct
    frames -- there is no "two slices of one frame_ref" reading of joining a
    frame with itself, so `right_frame_ref` (the frame joined against
    `frame_ref`, the left side) is required rather than defaulting to
    `None`.

    `join_keys` names the role columns to match rows on, beyond the
    `time_period` every join also matches on implicitly
    (`dfo_analysis_engine.verbs.join`'s own docstring). Left empty (the default),
    the engine auto-detects the role columns both frames declare in common;
    a non-empty tuple pins the key list explicitly instead of relying on
    that auto-detection. The key list stays minimal and closed: no facet
    or unit column may be named here, only a role column present on both
    sides, or, under `right_keys`, a left column and its right counterpart.

    `right_keys` pairs each `join_keys` column with the right frame's own
    column holding the same entities, by name, as `denominator_by` does for
    `numerator_by`: `{"observationAbout": "destination"}` matches a WHO
    series' Kenya with a CRS series' Kenya by value, and the output's key
    column takes the left name. Left empty, each `join_keys` column keys
    both sides under its own name. When non-empty it names every
    `join_keys` column and nothing else. A partial mapping pairs the columns
    it leaves out with nothing, so it is refused here.

    `left_unit`/`right_unit` pin each side's unit independently, the same
    shape `CompareOpSpec.left_unit`/`right_unit` use.
    """

    verb: Literal[Verb.JOIN] = Verb.JOIN
    right_frame_ref: FrameRef
    join_keys: tuple[
        Annotated[str, Field(min_length=1, max_length=MAX_COLUMN_NAME_CHARS)], ...
    ] = ()
    right_keys: Annotated[
        dict[
            Annotated[str, Field(min_length=1, max_length=MAX_COLUMN_NAME_CHARS)],
            Annotated[str, Field(min_length=1, max_length=MAX_COLUMN_NAME_CHARS)],
        ],
        HASHED_WHEN_SET,
    ] = Field(default_factory=dict)
    left_unit: PinnedUnit | None = None
    right_unit: PinnedUnit | None = None

    @model_validator(mode="after")
    def _right_keys_name_every_join_key(self) -> Self:
        unknown = sorted(set(self.right_keys) - set(self.join_keys))
        if unknown:
            raise ValueError(
                f"right_keys names column(s) join_keys does not carry: {unknown}. "
                f"join_keys: {list(self.join_keys)}."
            )
        missing = sorted(set(self.join_keys) - set(self.right_keys))
        if self.right_keys and missing:
            raise ValueError(
                f"right_keys leaves out join_keys column(s): {missing}. Name the right "
                "frame's column for each, or leave right_keys empty to match every key "
                "under its own name."
            )
        return self


class FilterOpSpec(_OpSpecBase):
    """Row-value predicates only.

    `filter` operates on a frame the materialisation library has already
    narrowed by entity, window, and facet scope. Narrowing that scope is
    Datasets-door input that this verb's parameters cannot express. This
    schema enforces that boundary structurally. `predicates` accepts only the
    closed `Predicate` vocabulary, so a role, a window, or a facet binding has
    no field to occupy even if a caller tried to supply one.

    A rolling threshold carries its own `RollingRef`. `rolling` holds the
    populations the latest period is taken over (`FilterRolling`), and is set
    exactly when a threshold is rolling. Every rolling threshold of one filter
    stands for the same latest period.
    """

    verb: Literal[Verb.FILTER] = Verb.FILTER
    predicates: tuple[Predicate, ...] = ()
    rolling: Annotated[FilterRolling | None, HASHED_WHEN_SET] = None

    @model_validator(mode="after")
    def _rolling_thresholds_share_one_anchor(self) -> FilterOpSpec:
        anchors = {
            anchor
            for predicate in self.predicates
            if isinstance(predicate, OrderedThresholdPredicate)
            and (anchor := predicate.implied_anchor()) is not None
        }
        if self.rolling is not None and not anchors:
            raise ValueError("rolling is set, but no predicate is rolling")
        if self.rolling is None and anchors:
            raise ValueError("a predicate is rolling, but rolling states no population")
        if len(anchors) > 1:
            raise ValueError(
                "the rolling predicates disagree with their offsets: "
                f"they imply the latest periods {sorted(anchors)}"
            )
        return self


class _AnchorKeyUse(BaseModel):
    """One call's `anchor_key` beside whether its op-spec is rolling."""

    anchor_key: Annotated[str, Field(pattern=ANCHOR_KEY_PATTERN)] | None
    rolling: bool

    @model_validator(mode="after")
    def _key_accompanies_a_rolling_call(self) -> _AnchorKeyUse:
        if self.rolling and self.anchor_key is None:
            raise ValueError("a rolling call needs an anchor_key")
        if not self.rolling and self.anchor_key is not None:
            raise ValueError("anchor_key is set, but the call is not rolling")
        return self


def with_anchor_key[T: GrowthOpSpec | RankOpSpec | FilterOpSpec](
    op_spec: T, anchor_key: str | None
) -> T:
    """`op_spec`, once `anchor_key` is checked against it.

    An anchor key names the stored record of the latest period a rolling
    call's literals were written from. It is a handle beside the op-spec, so
    two calls that differ only in their key share one `ops_` id.

    Raises:
        pydantic.ValidationError: the key is malformed, is missing from a
            rolling call, or is given to a fixed one.
    """
    _AnchorKeyUse(anchor_key=anchor_key, rolling=op_spec.rolling is not None)
    return op_spec


OpSpec = Annotated[
    AggregateOpSpec
    | CompareOpSpec
    | GrowthOpSpec
    | RankOpSpec
    | ShareOfOpSpec
    | JoinOpSpec
    | FilterOpSpec
    | SumOfOpSpec
    | QuotientOfOpSpec,
    Field(discriminator="verb"),
]


def turn_on(on: Mapping[str, str]) -> dict[str, str]:
    """`on` with each column paired to its partner the other way round.

    `CompareOpSpec.on` holds each right-side (`data`) column against its left-side
    partner; the `compare` tool's `on` runs left side first. The turn is its own
    inverse, so one function reads both directions.

    Raises:
        PairingInvalidError: `on` pairs two columns with one column, which a turned
            mapping cannot hold.
    """
    return {right: left for left, right in _one_partner_each(on).items()}


def compare_op_spec(arguments: Mapping[str, Any]) -> CompareOpSpec | SumOfOpSpec:
    """The op-spec a `compare` tool call's `arguments` state: `compare`'s, or
    `sum_of`'s under `operation="sum"`.

    The tool's `on` runs from the left side to the right under either operation,
    as `sum_of`'s does, so the sum is validated first and a bad `on` refuses as the
    tool's sides name it. A difference takes that `on` turned (`turn_on`).

    Raises:
        pydantic.ValidationError: `arguments` state no valid op-spec.
    """
    fields = {name: value for name, value in arguments.items() if name not in ("verb", "operation")}
    summed = SumOfOpSpec.model_validate(fields)
    if arguments.get("operation", "difference") == "sum":
        return summed
    return CompareOpSpec.model_validate({**fields, "on": turn_on(summed.on)})


def tool_arguments(verb: str, parameters: Mapping[str, Any]) -> dict[str, Any]:
    """A stored op-spec's `parameters` as the arguments `verb`'s tool takes: a
    `compare`'s `on` turned back to the tool's direction (`turn_on`), an
    `aggregate`'s `leave_out` without the coverage dfo-apis filled in
    (`LeaveOut.covered`), so a group goes by its members when it is sent, and every
    other parameter as stored. A stored `sum_of` came from either tool's sum and
    replays through the `sum_of` tool, whose `on` is its op-spec's."""
    if verb == Verb.COMPARE and (on := parameters.get("on")):
        return {**parameters, "on": turn_on(on)}
    if left_out := parameters.get("leave_out"):
        named = [{"column": one["column"], "values": one["values"]} for one in left_out]
        return {**parameters, "leave_out": named}
    return dict(parameters)
