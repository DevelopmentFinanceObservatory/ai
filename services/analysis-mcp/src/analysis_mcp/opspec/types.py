"""The op-spec vocabulary: verb names, limits, relative-year and population types, predicates and filter and window rolling."""

from __future__ import annotations

import math
import unicodedata
from collections.abc import Mapping
from enum import StrEnum
from typing import Annotated, Literal, NotRequired, TypedDict

from dfo_analysis_engine.spec.hashed_fields import HASHED_WHEN_SET
from dfo_analysis_engine.spec.rolling import (
    canonical_bindings,
    canonical_keys,
    canonical_levels,
    canonical_strict_levels,
    population_order,
)
from dfo_analysis_engine.vocabulary.place_type import PlaceLevel
from dfo_frame_grammar import shift_period
from dfo_frame_grammar.grammar import TIME_PERIOD_COLUMN, DeflationBasis, validate_time_period
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    SerializerFunctionWrapHandler,
    Tag,
    WithJsonSchema,
    field_validator,
    model_serializer,
    model_validator,
    with_config,
)

MAX_COLUMN_NAME_CHARS = 200
MAX_CATEGORY_VALUE_CHARS = 500
MAX_AGGREGATION_NAME_CHARS = 64
# The longest period the frame grammar accepts is a day-grain span,
# YYYY-MM-DD/YYYY-MM-DD, so an interval operand at any grain reaches the
# filter's typed interval refusal.
_MAX_ORDERED_THRESHOLD_STRING_CHARS = 21
MAX_RANK_LIMIT = 1000
# The members one entry of `leave_out` names at most, as dfo-apis takes them.
MAX_LEFT_OUT_VALUES = 100

# The closed aggregation vocabulary of `aggregate` and `rank`.
# `AggregateOpSpec.aggregation` is a plain `str`, not a pydantic `Literal`, so a
# value outside this tuple reaches dfo-apis' analysis runner, which refuses it
# `operation_uncovered` with the vocabulary in `fix`, rather than a generic schema
# error.
AGGREGATIONS: tuple[str, ...] = ("sum", "mean", "max", "min")

# What the `aggregate` and `rank` tools tell a caller about `allow_sparse_breakdowns`.
ALLOW_SPARSE_BREAKDOWNS_DESCRIPTION = (
    "True stops empty cells of a breakdown column (stat_var_<axis>, such as "
    "stat_var_crsPurpose) from failing the coverage check. Set it for a flow that adds up, "
    "such as aid by purpose, or when a coverage_insufficient refusal names it. "
    "Empty cells are not read as 0: each aggregation reads only the rows present, so 100 "
    "for one purpose in a year and no row for it the next averages 100, not 50. "
    "Recipients, donors, years and stat_var still count every missing cell."
)
# What the `aggregate` tool tells a caller about `leave_out`.
LEAVE_OUT_DESCRIPTION = (
    "Members a sum adds up without: aid from every donor but the United States is "
    '[{"column": "origin", "values": ["country/USA"]}]. Takes aggregation sum only, on a column '
    "the frame holds member by member; where group_by names it too, every other member keeps "
    "its own row. A donor takes its agencies with it, a sector its sub-sectors, and a group "
    "its current members, in every year. "
    "Use this, not a difference of two totals."
)
# The furthest a rolling period can sit behind the latest one, since the frame
# grammar's years run from 0000 to 9999.
MIN_ROLLING_OFFSET = -9999


class Verb(StrEnum):
    """The closed verb set of nine. No synonym, no free-text escape hatch."""

    AGGREGATE = "aggregate"
    COMPARE = "compare"
    GROWTH = "growth"
    RANK = "rank"
    SHARE_OF = "share_of"
    JOIN = "join"
    FILTER = "filter"
    SUM_OF = "sum_of"
    QUOTIENT_OF = "quotient_of"


@with_config(ConfigDict(extra="forbid"))
class FrameRefArgument(TypedDict):
    """A frame argument as a tool declares it: `spec_id`, and `content_version`
    when the caller holds it (`verbs.frame_ref_incomplete`)."""

    spec_id: str
    content_version: NotRequired[str]


class RollingRef(BaseModel):
    """A period stated relative to the latest period of the data.

    `anchor` names the reference period; `latest` is the only one. `offset`
    counts whole periods from it, 0 for the latest period itself and -5 for
    five periods earlier. `rule` names how the latest period is chosen:
    `half1`, the value of `dfo_frame_grammar.ANCHOR_RULE`, is the newest
    period at least half of the series hold. Another rule is another string
    here, and so another `ops_` id.
    """

    model_config = ConfigDict(extra="forbid")

    anchor: Literal["latest"]
    offset: int = Field(strict=True, ge=MIN_ROLLING_OFFSET, le=0)
    rule: Literal["half1"]


class RelativeYear(BaseModel):
    """A year given as its distance from the latest year of the data: 0 for
    the latest year itself, -9 for nine years before it. The runner resolves
    it under `RollingRef`'s `half1` rule."""

    model_config = ConfigDict(extra="forbid")

    anchor: Literal["latest"]
    offset: int = Field(strict=True, ge=MIN_ROLLING_OFFSET, le=0)


# A `RelativeYear` as a tool lists it.
_RELATIVE_YEAR_SCHEMA = {
    "type": "object",
    "properties": {
        "anchor": {"const": "latest"},
        "offset": {"type": "integer", "maximum": 0},
    },
    "required": ["anchor", "offset"],
    "additionalProperties": False,
}
ListedRelativeYear = Annotated[RelativeYear, WithJsonSchema(_RELATIVE_YEAR_SCHEMA)]
Year = Annotated[str, Field(pattern=r"^[0-9]{4}$")]
# A window bound: a calendar year, or one relative to the latest.
WindowYear = Year | ListedRelativeYear


class RootPopulation(BaseModel):
    """The series of one root dataset that count towards the latest period.

    `spec_id` names the dataset, with no `content_version`, so the value
    holds on newer data. `bindings` narrows its series, each column to the
    values kept; empty keeps every series. `levels` holds a place-type column,
    such as `observationAbout_type`, to one level of place, such as `Country`,
    as a `place_level` predicate does; it is written only when set.
    """

    model_config = ConfigDict(extra="forbid")

    spec_id: str = Field(pattern=r"^spec_[0-9a-f]{32}$")
    bindings: Annotated[
        dict[
            Annotated[str, Field(min_length=1, max_length=MAX_COLUMN_NAME_CHARS)],
            Annotated[
                tuple[
                    Annotated[str, Field(min_length=1, max_length=MAX_CATEGORY_VALUE_CHARS)], ...
                ],
                Field(min_length=1),
            ],
        ],
        AfterValidator(canonical_bindings),
    ] = Field(default_factory=dict)
    levels: Annotated[
        dict[Annotated[str, Field(min_length=1, max_length=MAX_COLUMN_NAME_CHARS)], PlaceLevel],
        AfterValidator(canonical_levels),
        HASHED_WHEN_SET,
    ] = Field(default_factory=dict)
    strict_levels: Annotated[
        tuple[Annotated[str, Field(min_length=1, max_length=MAX_COLUMN_NAME_CHARS)], ...],
        AfterValidator(canonical_strict_levels),
        HASHED_WHEN_SET,
    ] = ()

    @model_validator(mode="after")
    def _strict_levels_are_held(self) -> RootPopulation:
        unknown = sorted(set(self.strict_levels) - set(self.levels))
        if unknown:
            raise ValueError(f"strict_levels name columns without a level: {unknown!r}")
        return self

    @model_serializer(mode="wrap")
    def _without_unset_levels(self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        """Leave `levels` out of every dump while it is empty, so a population
        without one is spelled, ordered and compared as `{spec_id, bindings}` alone."""
        dumped = handler(self)
        if not dumped["levels"]:
            del dumped["levels"]
        if not dumped["strict_levels"]:
            del dumped["strict_levels"]
        return dumped


class PairingPopulation(BaseModel):
    """The series a keyed verb (`share_of` with `denominator_by`, `join` with
    `join_keys`, `compare` or `sum_of` with `on`) pairs key by key.

    `pair` holds the populations of the verb's two sides, `frame_ref` side
    first, each flat or pairing. `keys` maps each key column of the `frame_ref`
    side's frame to the other side's column holding the same entities, as the
    verb's own arguments state them. A `compare`'s `on` runs the other way, so
    its keys are `on` turned.
    """

    model_config = ConfigDict(extra="forbid")

    # The advertised schema gives a side's populations as plain objects, since a
    # recursive schema keeps every tool schema that holds a population from
    # being inlined. The compiler writes the value, and validation holds its shape.
    pair: Annotated[
        tuple[Populations, Populations],
        WithJsonSchema(
            {
                "type": "array",
                "minItems": 2,
                "maxItems": 2,
                "items": {"type": "array", "minItems": 1, "items": {"type": "object"}},
                "description": "The populations of the left side, then of the right side.",
            }
        ),
    ]
    keys: Annotated[
        dict[
            Annotated[str, Field(min_length=1, max_length=MAX_COLUMN_NAME_CHARS)],
            Annotated[str, Field(min_length=1, max_length=MAX_COLUMN_NAME_CHARS)],
        ],
        Field(min_length=1),
        AfterValidator(canonical_keys),
    ]


def _population_kind(value: object) -> str:
    """`pair` for a pairing population, as a JSON object or a model, else `root`."""
    if isinstance(value, PairingPopulation) or (isinstance(value, Mapping) and "pair" in value):
        return "pair"
    return "root"


Population = Annotated[
    Annotated[RootPopulation, Tag("root")] | Annotated[PairingPopulation, Tag("pair")],
    Discriminator(_population_kind),
]


def _canonical_populations(populations: tuple[Population, ...]) -> tuple[Population, ...]:
    """`populations` in its one spelling: flat entries
    ordered by `spec_id`, then pairings, each by its RFC 8785 bytes, with an
    entry stated twice kept once."""
    keyed = {
        population_order(population.model_dump(mode="json")): population
        for population in populations
    }
    return tuple(keyed[key] for key in sorted(keyed))


# The populations the latest period is taken over: one `RootPopulation` for
# each root dataset of the recipe a rolling call belongs to, and one
# `PairingPopulation` for each keyed verb whose two sides both count. The
# caller builds it, since a call on one branch of a recipe cannot see the other
# roots, and every rolling call of one recipe carries the same value.
# `_canonical_populations` gives it one spelling, so the same populations hash
# the same however they were listed.
Populations = Annotated[
    tuple[Population, ...], Field(min_length=1), AfterValidator(_canonical_populations)
]
PairingPopulation.model_rebuild()


class WindowRolling(BaseModel):
    """Which bounds of a `growth` or `rank` window are rolling.

    `window_start` and `window_end` each hold the `RollingRef` governing the
    op-spec's literal of the same name, and at least one is set. `population`
    lists the populations the latest period is taken over.
    """

    model_config = ConfigDict(extra="forbid")

    window_start: Annotated[RollingRef | None, HASHED_WHEN_SET] = None
    window_end: Annotated[RollingRef | None, HASHED_WHEN_SET] = None
    population: Populations

    @model_validator(mode="after")
    def _names_a_rolling_bound(self) -> WindowRolling:
        if self.window_start is None and self.window_end is None:
            raise ValueError("rolling must name window_start, window_end, or both")
        return self


class FilterRolling(BaseModel):
    """The populations the latest period is taken over, for a `filter` whose
    predicates hold a rolling threshold."""

    model_config = ConfigDict(extra="forbid")

    population: Populations


def _implied_anchor(literal: str, ref: RollingRef) -> str:
    """The latest period `literal` stands for under `ref`: `literal` moved
    forward by the periods `ref.offset` puts it behind. `shift_period` refuses
    a span, and a day at any offset but 0."""
    return shift_period(literal, -ref.offset)


def check_window_rolling(
    rolling: WindowRolling | None,
    *,
    window_start: str | RelativeYear | None,
    window_end: str | RelativeYear | None,
) -> None:
    """Refuse an overlay on a bound the op-spec does not state, and two rolling
    bounds whose literals are not the same latest period at their offsets:
    `window_start` must be `shift_period(window_end, start.offset - end.offset)`."""
    if rolling is None:
        return
    anchors: set[str] = set()
    for name, literal, ref in (
        ("window_start", window_start, rolling.window_start),
        ("window_end", window_end, rolling.window_end),
    ):
        if ref is None:
            continue
        if literal is None:
            raise ValueError(f"rolling.{name} is set, but {name} is not")
        if isinstance(literal, RelativeYear):
            raise ValueError(f"rolling.{name} is set, but {name} is already relative")
        anchors.add(_implied_anchor(literal, ref))
    if len(anchors) > 1:
        raise ValueError(
            "window_start and window_end disagree with their rolling offsets: "
            f"they imply the latest periods {sorted(anchors)}"
        )


def window_order(start: str | RelativeYear | None, end: str | RelativeYear | None) -> int | None:
    """How many years `end` lies after `start`, `None` when that is unknown here:
    a bound is unset, or one is a year and the other relative."""
    if isinstance(start, RelativeYear) and isinstance(end, RelativeYear):
        return end.offset - start.offset
    if isinstance(start, str) and isinstance(end, str):
        return int(end) - int(start)
    return None


class OrderedThresholdPredicate(BaseModel):
    """`column <op> value` over an ordered column, `op` one of gt, gte, lt, lte, eq or
    ne: `{"column": "value", "op": "gte", "value": 1_000_000}`, or
    `{"column": "time_period", "op": "gte", "value": "2015"}`, comparing the period
    string lexically against `time_period`'s own zero-padded `YYYY`/`YYYY-MM`/
    `YYYY-MM-DD` forms, which sort in true chronological order at every grain. A
    coarser period
    compares at its own start, not its own span, so a `"2015"` row satisfies
    `gt "2014"` but fails `gte "2015-06"`.

    `value` is a number against the numeric `value` column, or a string
    against `time_period` or any other column. A string against
    `time_period` must be a well-formed period string, checked here ahead
    of the engine; a string against any other column passes op-spec
    validation unchecked and reaches the engine's own type check instead.
    A `RelativeYear` is a `time_period` threshold the runner fills.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["ordered_threshold"] = "ordered_threshold"
    column: str = Field(min_length=1, max_length=MAX_COLUMN_NAME_CHARS)
    op: Literal["gt", "gte", "lt", "lte", "eq", "ne"]
    value: (
        float
        | Annotated[str, Field(max_length=_MAX_ORDERED_THRESHOLD_STRING_CHARS)]
        | ListedRelativeYear
    )
    # On the predicate because `analysis_mcp.opspec.identity` reorders predicates, so
    # nothing outside one could address it.
    rolling: Annotated[
        RollingRef | None,
        HASHED_WHEN_SET,
        Field(
            description=(
                "Marks a time_period threshold as following the latest period of the data, "
                "{anchor: 'latest', offset: 0, rule: 'half1'}, with offset counting whole "
                "periods back: value stays the literal period the comparison runs on."
            )
        ),
    ] = None

    @model_validator(mode="after")
    def _validate_value(self) -> OrderedThresholdPredicate:
        """A numeric operand must be finite. A string operand against
        `time_period` must be a well-formed period string; a string operand
        against any other column passes through unchecked here."""
        if isinstance(self.value, RelativeYear):
            if self.column != TIME_PERIOD_COLUMN or self.rolling is not None:
                raise ValueError(
                    f"a relative year is a {TIME_PERIOD_COLUMN} threshold's value, with no rolling"
                )
        elif isinstance(self.value, str):
            if self.column == TIME_PERIOD_COLUMN:
                validate_time_period(self.value)
        elif not math.isfinite(self.value):
            raise ValueError("value must be a finite number")
        return self

    @model_validator(mode="after")
    def _rolling_governs_a_period(self) -> OrderedThresholdPredicate:
        self.implied_anchor()
        return self

    def implied_anchor(self) -> str | None:
        """The latest period a rolling threshold's `value` stands for, `None`
        when the threshold is fixed.

        Raises:
            ValueError: `rolling` is set on a column other than `time_period`,
                over a numeric `value`, or over a period that cannot roll by
                `rolling.offset`.
        """
        if self.rolling is None:
            return None
        if self.column != TIME_PERIOD_COLUMN or not isinstance(self.value, str):
            raise ValueError(
                f"rolling is legal only on a {TIME_PERIOD_COLUMN} threshold "
                "whose value is a period string"
            )
        return _implied_anchor(self.value, self.rolling)


class CategoryMatchPredicate(BaseModel):
    """`column in values`, over a closed, caller-supplied set of category values."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["category_match"] = "category_match"
    column: str = Field(min_length=1, max_length=MAX_COLUMN_NAME_CHARS)
    values: tuple[Annotated[str, Field(min_length=1, max_length=MAX_CATEGORY_VALUE_CHARS)], ...] = (
        Field(min_length=1)
    )

    @field_validator("values")
    @classmethod
    def _normalise_values(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        """NFC-normalise every value, the same normalisation `Frame.build`
        already applies to every cell it stores. `run_filter` matches a
        `category_match` verbatim against already-NFC cells, and
        `analysis_mcp.opspec.identity` separately NFC-normalises this same field
        before hashing -- normalising here, at construction, is the one
        place that feeds both, so an NFD- and an NFC-spelled predicate carry
        identical values into each.
        """
        return tuple(unicodedata.normalize("NFC", value) for value in values)


class PlaceLevelPredicate(BaseModel):
    """`column`, a place's type enrichment, names a place at `level`.

    Reads a `{role}_type` column such as a frame's `observationAbout_type`
    column (`Country`, `AdministrativeArea1,State`): a place sits
    at each of its types, except that one carrying a Eurostat NUTS type is not
    at `Country`. `level="Country"` keeps every country and territory and
    leaves out Åland (`nuts/FI2`), whose figures Finland's include.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["place_level"] = "place_level"
    column: str = Field(min_length=1, max_length=MAX_COLUMN_NAME_CHARS)
    level: PlaceLevel
    strict: Annotated[bool, HASHED_WHEN_SET] = False


# The closed predicate vocabulary: a row-value predicate is one of these
# shapes, discriminated on `kind`, and nothing else. Scope-narrowing
# predicates (roles, windows, facet bindings) are out of this grammar
# entirely. They are Datasets-door input, and a verb's own parameters
# cannot express them (see `FilterOpSpec`'s docstring).
Predicate = Annotated[
    OrderedThresholdPredicate | CategoryMatchPredicate | PlaceLevelPredicate,
    Field(discriminator="kind"),
]


@with_config(ConfigDict(extra="forbid"))
class ConvertedUnit(TypedDict):
    """A converted unit, as `get_data` writes it into a frame's `unit` cells:
    `currency` is an upper-case ISO 4217 code, `prices` is `current` or
    `constant`, and `base_year` is present exactly when prices are constant.
    `deflation_basis` names whose prices deflated a constant-price amount and
    is valid only at constant prices."""

    currency: Annotated[str, Field(pattern=r"^[A-Z]{3}$")]
    prices: Literal["current", "constant"]
    base_year: NotRequired[int]
    deflation_basis: NotRequired[DeflationBasis]
