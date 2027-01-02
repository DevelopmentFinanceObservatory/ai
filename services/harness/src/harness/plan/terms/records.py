"""Value types every plan record is built from, kept below the plan, operations and workflow."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Sequence
from enum import StrEnum
from typing import Annotated, Literal, NamedTuple, override

from common.reading.lists import joined
from dfo_analysis_engine.spec.hashed_fields import HASHED_WHEN_SET
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    GetJsonSchemaHandler,
    JsonValue,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic.json_schema import JsonSchemaValue
from pydantic_core import CoreSchema


def _strip_titles(schema: JsonSchemaValue) -> None:
    """Remove the titles pydantic writes, which tell a model nothing the property names do not.

    Pydantic runs it over each definition before `$defs` is assembled, so nothing reads a title
    back.
    """
    if isinstance(schema, dict):
        schema.pop("title", None)
        for value in schema.values():
            _strip_titles(value)
    elif isinstance(schema, list):
        for value in schema:
            _strip_titles(value)


# Lower-case, so a reference compares exactly.
MAX_IDENTIFIER_CHARS = 64
Identifier = Annotated[str, Field(pattern=rf"^[a-z][a-z0-9_]{{0,{MAX_IDENTIFIER_CHARS - 1}}}$")]

# The brief renders names and roles in full, which these limits bound. The entity count is the 50
# names `get_data` takes per call (`_MAX_ENTITY_NAMES` in `data_mcp/get_data/tool.py`), so a plan
# can state any requirement the tool can carry out.
MAX_ENTITY_NAME_CHARS = 200
MAX_ENTITY_ROLE_CHARS = 100
MAX_ENTITIES = 50

# A division gives a figure for each member of one role dimension, or of a flow's giver and receiver
# as a pair of phrases.
RolePhrase = Annotated[str, Field(min_length=1, max_length=MAX_ENTITY_ROLE_CHARS)]
KeyPhrases = RolePhrase | tuple[RolePhrase, RolePhrase]


def key_phrases(axis: str | Sequence[str] | None) -> tuple[str, ...]:
    if axis is None:
        return ()
    return (axis,) if isinstance(axis, str) else tuple(axis)


def share_denominator_axis(
    axis: KeyPhrases | None, denominator_axis: KeyPhrases | None, scope: DenominatorScope | None
) -> KeyPhrases | None:
    """What a share keys its denominator by, `None` where every key divides by one total."""
    return (denominator_axis or axis) if scope is DenominatorScope.PER_AXIS else None


def check_denominator_axis(
    axis: KeyPhrases | None, denominator_axis: KeyPhrases | None, *, matched: bool = True
) -> None:
    """Raise `ValueError` for a `denominator_axis` that pairs with no `axis`, or over one total."""
    paired = len(key_phrases(denominator_axis))
    if paired and (paired != len(key_phrases(axis)) or not matched):
        raise ValueError(
            "denominator_axis names the denominator's role for the entities axis keys the "
            "numerator by, so it is stated only with axis and names one role for each of its "
            "own, and by a share only with denominator_scope 'per_axis'"
        )


Year = Annotated[int, Field(ge=1900, le=2100)]

MAX_LISTED_YEARS = MAX_ENTITIES

# A question past 100 places asks for a listing rather than a ranking.
MAX_RANK_LIMIT = 100
RankLimit = Annotated[int, Field(ge=1, le=MAX_RANK_LIMIT)]

# A hash of the definition's canonical identity, which makes it stable enough to approve.
SpecId = Annotated[str, Field(pattern=r"^spec_[0-9a-f]{32}$")]

OptionStatus = Literal["available", "partial", "unavailable"]


class StrictModel(BaseModel):
    """A frozen record that rejects fields it does not declare.

    Every part of a plan is one, so that a plan's own JSON schema is the whole
    of what a model reads to write one, and carries nothing the model cannot
    act on. A revision is a value that `harness.plan.model.plan.plan_revision` hashes, so
    nothing may change in place and nothing may ride along unnamed.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, json_schema_extra=_strip_titles)


def rejected_fields(errors: Iterable[ValidationError]) -> list[str]:
    """The fields `errors` reject, each as its dotted path without list indices, sorted and named
    once.

    A path never has the value, so it may be logged for stored state whose content may not.
    """
    return sorted(
        {
            ".".join(part for part in error["loc"] if isinstance(part, str))
            for exc in errors
            for error in exc.errors(include_input=False, include_url=False)
        }
    )


def warn_left_out(
    logger: logging.Logger,
    state_key: str,
    errors: Sequence[ValidationError],
    *,
    entries: int = 1,
    detail: str = "",
    counts: Sequence[int] = (),
) -> None:
    """Log that a reader left `entries` stored entries out of `state_key`, with no stored value.

    `detail` is a `%d` format that breaks `entries` down, filled from `counts`.
    """
    noun = "entry" if entries == 1 else "entries"
    breakdown = f" ({detail})" if detail else ""
    logger.warning(
        f"%s: left out %d stored {noun}{breakdown} whose shape is not the current one; "
        "rejected fields: %s",
        state_key,
        entries,
        *counts,
        ", ".join(rejected_fields(errors)),
    )


class TaggedModel(StrictModel):
    """A `StrictModel` whose JSON schema lists its `kind` tag as required.

    Each member of a discriminated union declares `kind` with a default, so
    code constructing one gets the tag for free. Pydantic drops a defaulted
    field from the schema's `required`, though, and a discriminated union
    genuinely needs its tag: a model proposing from that schema omits `kind`
    and gets `union_tag_not_found` back.
    """

    @classmethod
    @override
    def __get_pydantic_json_schema__(
        cls, core_schema: CoreSchema, handler: GetJsonSchemaHandler, /
    ) -> JsonSchemaValue:
        json_schema = handler(core_schema)
        schema = handler.resolve_ref_schema(json_schema)
        if "kind" in schema.get("properties", {}):
            others = [name for name in schema.get("required", []) if name != "kind"]
            schema["required"] = ["kind", *others]
        return json_schema


class Period(StrictModel):
    """An inclusive range of calendar years."""

    start: Year = Field(description="The first year this period covers.")
    end: Year = Field(description="The last year this period covers.")

    @model_validator(mode="after")
    def _ends_no_earlier_than_it_starts(self) -> Period:
        if self.end < self.start:
            raise ValueError(f"period ends ({self.end}) before it starts ({self.start})")
        return self

    def covers(self, other: Period) -> bool:
        return self.start <= other.start and other.end <= self.end

    def overlaps(self, other: Period) -> bool:
        return self.start <= other.end and other.start <= self.end


# Shared by requirements and operations, so their fields compare without a translation table.


class TitlelessEnum(StrEnum):
    """A `StrEnum` whose JSON schema omits pydantic's title for it.

    `GenerateJsonSchema.enum_schema` opens an enum's schema with the class name
    as a `title`, which a model's `json_schema_extra` cannot reach. Every enum the
    planner's schema reaches inherits this, in this module, `harness.plan.model.plan` and
    `harness.plan.terms.workflow`, so the key naming the enum in `$defs` is the only place
    its name appears.
    """

    @classmethod
    def __get_pydantic_json_schema__(
        cls, core_schema: CoreSchema, handler: GetJsonSchemaHandler, /
    ) -> JsonSchemaValue:
        json_schema = handler(core_schema)
        json_schema.pop("title", None)
        return json_schema


class Reduction(TitlelessEnum):
    """How analysis-mcp collapses several observations into one figure.

    `sum` and `mean` total or average the values in a group, and `max` and
    `min` take the extreme.
    """

    SUM = "sum"
    MEAN = "mean"
    MAX = "max"
    MIN = "min"


class GroupBy(TitlelessEnum):
    """A column an aggregate groups by: `period` by year, `entity` by entity."""

    PERIOD = "period"
    ENTITY = "entity"
    BREAKDOWN = "breakdown"


class BreakdownDimension(TitlelessEnum):
    """A hierarchical classification a retrieval can break its total down by.

    `sector` is the OECD CRS purpose codes.
    """

    SECTOR = "sector"


class Breakdown(StrictModel):
    """One classification a retrieval keeps, its codes rolled up to one level."""

    dimension: BreakdownDimension = Field(
        description="The classification. `sector` is the OECD CRS purpose codes."
    )
    level: int = Field(
        ge=0,
        description="The level codes roll up to: 0 is the top (the ten sector groups).",
    )


class StatVarReading(TitlelessEnum):
    """How a retrieval reads a source that binds a family of StatVars.

    `sum` reads the family as one series, its members summed by apis at
    retrieval. `separate` keeps one series per member StatVar.
    """

    SUM = "sum"
    SEPARATE = "separate"


class RankDirection(TitlelessEnum):
    """Which end of a ranking comes first: `highest_first` ranks the largest value 1st, `lowest_first` the smallest."""

    HIGHEST_FIRST = "highest_first"
    LOWEST_FIRST = "lowest_first"


class RankAmong(TitlelessEnum):
    """Who a rank compares an entity against.

    `named` ranks exactly the entities the upstream requirement names on the
    axis, the visible list a filter has narrowed to. `population` ranks every
    entity the retrieved definition holds on the axis, with the named entities
    as the focus.
    """

    NAMED = "named"
    POPULATION = "population"


class GrowthChange(TitlelessEnum):
    """How a growth reads the difference between two endpoint values.

    `relative` divides by the start value, so a share moving 10% to 15% reads
    +50%. `absolute` subtracts, in the input's own unit, so the same move reads
    +5 percentage points.
    """

    RELATIVE = "relative"
    ABSOLUTE = "absolute"


class DenominatorScope(TitlelessEnum):
    """Whose total a keyed `share_of` divides by.

    `per_axis` divides each key by that same key's own denominator value, a
    donor's share of its own total. `pooled` divides every key by one
    denominator value summed across the whole population, a creditor's lending
    over one GDP series.
    """

    PER_AXIS = "per_axis"
    POOLED = "pooled"


# A relative period stands beside a calendar year, which stays on the record as the reading at
# planning time. Every rule that compares years reads that year.

# The span `Year` allows.
MIN_ROLLING_OFFSET = -200


class RollingIssue(TitlelessEnum):
    """Why a plan's rolling periods cannot be recorded, as `RollingPlanError` names it."""

    # The dataset read has a closed end, or cannot be retrieved with an open one.
    NEEDS_OPEN_PERIOD = "rolling_needs_open_period"
    # Rolling years a run reads from one newest year imply different ones, or one the data lacks.
    YEARS_DISAGREE = "rolling_years_disagree"
    # Newer data leaves no year between a rolling first year and a fixed last one, or takes a growth
    # window's endpoint out of its input.
    YEARS_RUN_OUT = "rolling_years_run_out"
    # A two-sided step has a side open to each series' newest year, over which the newest year of
    # the other side is not resolved.
    SIDE_UNANCHORED = "rolling_side_unanchored"
    # A filter's `ne` follows the newest data, or removes a year from years newer data moves.
    EXCLUSION_ROLLS = "rolling_exclusion"
    # The dataset's whole history holds more rows than one frame may.
    FRAME_TOO_LARGE = "rolling_frame_too_large"


class OpenPeriodFault(TitlelessEnum):
    """Which part of `RollingIssue.NEEDS_OPEN_PERIOD` holds."""

    DATASET_CLOSED = "dataset_closed"
    # The dataset is pinned to no definition on record, so a search over its stated years finds it.
    NO_SOURCE_ON_RECORD = "no_source_on_record"
    FIRST_YEAR_UNKNOWN = "first_year_unknown"
    # The read over no window did not complete, or states no first year.
    FIRST_YEAR_READ_FAILED = "first_year_read_failed"


class RollingPlanError(ValueError):
    """A plan rule refused a rolling period.

    `requirement_ids` are the requirements to change. `spec_id` is the pinned dataset whose first
    year is missing.
    """

    def __init__(
        self,
        issue: RollingIssue,
        message: str,
        *,
        requirement_ids: Sequence[str],
        fault: OpenPeriodFault | None = None,
        spec_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.issue = issue
        self.requirement_ids = tuple(requirement_ids)
        self.fault = fault
        self.spec_id = spec_id


class RequirementRefusedError(ValueError):
    def __init__(self, message: str, *, requirement_ids: Sequence[str]) -> None:
        super().__init__(message)
        self.requirement_ids = tuple(requirement_ids)


class SideReadWholeError(RequirementRefusedError):
    """A step reads a side whole over every member of a party nobody named.

    `dataset_id` is the dataset requirement that reads each member of `party`.
    """

    def __init__(
        self, message: str, *, requirement_ids: Sequence[str], party: str, dataset_id: str
    ) -> None:
        super().__init__(message, requirement_ids=requirement_ids)
        self.party = party
        self.dataset_id = dataset_id


class RelativePeriod(StrictModel):
    """A year stated against the newest year the data holds."""

    anchor: Literal["latest"] = Field(
        default="latest",
        description="Always 'latest': the newest year the data holds.",
    )
    offset: int = Field(
        ge=MIN_ROLLING_OFFSET,
        le=0,
        strict=True,
        description="Years back from the newest: 0 is the newest year, -5 five years before it.",
    )

    def latest_implied_by(self, year: int) -> int:
        return year - self.offset


class RollingWindow(StrictModel):
    """Which ends of a window of years follow the newest data, and how far back each sits."""

    window_start: RelativePeriod | None = Field(
        default=None,
        description="The start as a relative period; unset for a fixed year.",
    )
    window_end: RelativePeriod | None = Field(
        default=None,
        description="The end as a relative period; unset for a fixed year.",
    )

    @model_validator(mode="after")
    def _names_a_bound(self) -> RollingWindow:
        if self.window_start is None and self.window_end is None:
            raise ValueError(
                "a rolling window names window_start, window_end or both; leave `rolling` "
                "unset for a window of fixed years"
            )
        return self


def check_rolling_window(
    rolling: RollingWindow | None,
    *,
    window_start: int | None,
    window_end: int | None,
    error: Callable[[str], Exception],
) -> None:
    """Raise `error(fault)` when `rolling` names a bound of a window that states no years."""
    if rolling is not None and (window_start is None or window_end is None):
        raise error("its `rolling` names a bound of a window it does not state")


ThresholdOp = Literal["gt", "gte", "lt", "lte", "eq", "ne"]


class ValueThreshold(TaggedModel):
    """Keep rows whose value compares to `value` under `op`."""

    kind: Literal["value_threshold"] = Field(
        default="value_threshold", description="Tags this predicate as a value threshold."
    )
    op: ThresholdOp = Field(
        description="How a row's value compares to `value`: gt, gte, lt, lte, eq or ne."
    )
    value: float = Field(description="The value a row's value is compared against.")


class PeriodThreshold(TaggedModel):
    """Keep rows whose year compares to `year` under `op`."""

    kind: Literal["period_threshold"] = Field(
        default="period_threshold", description="Tags this predicate as a period threshold."
    )
    op: ThresholdOp = Field(
        description="How a row's year compares to `year`: gt, gte, lt, lte, eq or ne."
    )
    year: Year = Field(description="The year a row's year is compared against.")
    rolling: Annotated[RelativePeriod | None, HASHED_WHEN_SET] = Field(
        default=None,
        description=(
            "Set when `year` follows the newest data; `year` still states the year. Needs "
            "`period_end_open` on the dataset requirement read."
        ),
    )

    @model_validator(mode="after")
    def _keeps_the_newest_year_reachable(self) -> PeriodThreshold:
        """Refuse `gt` at offset 0, which keeps only the years after the newest.

        The run's newest year is the newest at least half the series have, so later years belong to
        the few series past it, or to none. Offsets are 0 or less, so no other bound sets such a
        first year.
        """
        if self.op == "gt" and self.rolling is not None and self.rolling.offset == 0:
            raise ValueError(
                "op `gt` with `rolling` at offset 0 keeps only the years after the newest year, "
                "which most series do not hold; keep the newest year on with op `gte` at offset 0"
            )
        return self


class PeriodIn(TaggedModel):
    """Keep rows whose year is one of `years`, held sorted and once each."""

    kind: Literal["period_in"] = Field(
        default="period_in", description="Tags this predicate as a set of years."
    )
    years: tuple[Year, ...] = Field(
        min_length=1,
        max_length=MAX_LISTED_YEARS,
        description="The years a row's year has to be one of, to survive.",
    )

    @field_validator("years")
    @classmethod
    def _sorted_once(cls, years: tuple[int, ...]) -> tuple[int, ...]:
        """In order and each once, so one set states one predicate."""
        return tuple(sorted(set(years)))


class EntityIn(TaggedModel):
    """Keep rows whose entity name is one of `names`."""

    kind: Literal["entity_in"] = Field(
        default="entity_in", description="Tags this predicate as an entity membership filter."
    )
    names: tuple[Annotated[str, Field(max_length=MAX_ENTITY_NAME_CHARS)], ...] = Field(
        min_length=1,
        max_length=MAX_ENTITIES,
        description="The entity names a row's entity has to be one of, to survive.",
    )
    role: str | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_ENTITY_ROLE_CHARS,
        description="Narrows the match to entities of this role, for an input carrying more than one.",
    )


class LeftOut(StrictModel):
    """One party, group or sector a sum leaves out of a side its input holds, or one party
    a filter keeps of a side read member by member (`MemberIn`).

    `name` is the question's own name for it and `role` the side it is on: a party role,
    `country` for the places a measure is about, or a breakdown's dimension such as
    `sector`. A group stands for its current members, in every year. `dcid` is the graph
    node the user picked where the name fits several. A step naming several of the nodes one
    name fits holds one of these for each.
    """

    name: str = Field(min_length=1, max_length=MAX_ENTITY_NAME_CHARS)
    role: str = Field(min_length=1, max_length=MAX_ENTITY_ROLE_CHARS)
    dcid: Annotated[str | None, HASHED_WHEN_SET] = Field(
        default=None, min_length=1, max_length=200, exclude_if=lambda dcid: dcid is None
    )


class MemberIn(TaggedModel):
    """Keep the rows of `members`, parties of one side the input reads member by member and
    no requirement names. Each names its side and resolves as a left-out one does, to the
    graph node the rows hold. A name the user picked several nodes for is a member once for
    each of them."""

    kind: Literal["member_in"] = Field(
        default="member_in", description="Tags this predicate as one on members of an open side."
    )
    members: tuple[LeftOut, ...] = Field(
        min_length=1, max_length=MAX_ENTITIES, description="The members kept, all on one side."
    )

    @model_validator(mode="after")
    def _members_of_one_side(self) -> MemberIn:
        if len({one.role for one in self.members}) > 1:
            raise ValueError("a `member_in` predicate keeps members of one side")
        if len({(one.name, one.dcid) for one in self.members}) < len(self.members):
            raise ValueError("a `member_in` predicate names each member once")
        return self

    @property
    def role(self) -> str:
        return self.members[0].role

    @property
    def names(self) -> tuple[str, ...]:
        """The question's name for each member, once where it stands for several nodes."""
        return tuple(dict.fromkeys(one.name for one in self.members))


class PlaceType(TitlelessEnum):
    """A level of place, named by its Data Commons type.

    A requirement that names no place retrieves every place with data at
    every level: the world, UN regions (`UNGeoRegion`), World Bank groups
    (`ProvisionalNode`), countries and their subdivisions. Regions and
    groups contain one another, so their types name no level. A place is at
    a level when this type is one of its types, except that a place
    carrying a Eurostat NUTS type is not a country.
    """

    COUNTRY = "Country"
    CONTINENT = "Continent"
    ADMINISTRATIVE_AREA_1 = "AdministrativeArea1"
    ADMINISTRATIVE_AREA_2 = "AdministrativeArea2"
    CITY = "City"
    EUROSTAT_NUTS_1 = "EurostatNUTS1"
    EUROSTAT_NUTS_2 = "EurostatNUTS2"
    EUROSTAT_NUTS_3 = "EurostatNUTS3"


class PlaceLevel(TaggedModel):
    """Keep rows whose role's entities are at `level`."""

    kind: Literal["place_level"] = Field(
        default="place_level", description="Tags this predicate as a level of place."
    )
    level: PlaceType = Field(
        description=(
            "The one level of place to keep, by Data Commons type: 'Country', 'Continent', "
            "'AdministrativeArea1' (states, provinces), 'AdministrativeArea2' (districts, "
            "counties), 'City', or 'EurostatNUTS1' to 'EurostatNUTS3'. A requirement that "
            "names no place retrieves every place with data at every level: the world, UN "
            "regions ('UNGeoRegion'), World Bank groups ('ProvisionalNode'), countries and "
            "their subdivisions. Regions and groups contain one another, so their types name "
            "no level. A place is at a level when this type is one of its types, except that "
            "a place carrying a Eurostat NUTS type is not a country."
        )
    )
    role: Annotated[str | None, HASHED_WHEN_SET] = Field(
        default=None,
        min_length=1,
        max_length=MAX_ENTITY_ROLE_CHARS,
        description=(
            "The role whose entities' types this keeps. Omit only when the input has one "
            "resolvable entity role; old place filters omit it."
        ),
    )
    strict: Annotated[bool, HASHED_WHEN_SET] = Field(
        default=False,
        description=(
            "Refuse if any entity on this role has unknown typing. New country-population "
            "filters set this true; omitted legacy filters retain their exclude-unknown policy."
        ),
    )


Predicate = Annotated[
    ValueThreshold | PeriodThreshold | PeriodIn | EntityIn | MemberIn | PlaceLevel,
    Field(discriminator="kind"),
]


# Defined here because a `Workflow` has the findings it was approved with, and cannot import the
# compiler.


class Severity(TitlelessEnum):
    """How a finding bears on the requirement."""

    ERROR = "error"
    WARNING = "warning"
    INFO = "info"


class EvidenceIssueCode(TitlelessEnum):
    """What `check_evidence` found, or the compiler let through (`Workflow.warnings`)."""

    NO_DATA_AT_SOURCE = "no_data_at_source"
    DATA_UNVERIFIED = "data_unverified"
    IDENTITY_UNVERIFIED = "identity_unverified"
    ENTITY_MISSING = "entity_missing"
    ENTITY_NO_SERIES = "entity_no_series"
    ENTITY_UNVERIFIED = "entity_unverified"
    ENTITY_ROLE_AMBIGUOUS = "entity_role_ambiguous"
    ENTITY_ROLE_MISMATCH = "entity_role_mismatch"
    ENTITY_ROLE_UNVERIFIED = "entity_role_unverified"
    GROUP_READ_AS_TOTAL = "group_read_as_total"
    GROUP_READ_AS_ENTITY = "group_read_as_entity"
    OPEN_AXIS_UNRESOLVED = "open_axis_unresolved"
    WINDOW_SHORT = "window_short"
    PERIOD_UNVERIFIED = "period_unverified"
    SCOPE_ENTITIES_UNBOUND = "scope_entities_unbound"
    SCOPE_ENTITIES_WIDER = "scope_entities_wider"
    SCOPE_WINDOW_SHORT = "scope_window_short"
    UNIT_MATCHES = "unit_matches"
    UNIT_MISMATCH = "unit_mismatch"
    UNIT_UNVERIFIED = "unit_unverified"
    UNIT_PRICE_BASIS_MISMATCH = "unit_price_basis_mismatch"
    UNIT_PRICE_BASIS_UNVERIFIED = "unit_price_basis_unverified"
    SOURCE_PIN_MISMATCH = "source_pin_mismatch"
    SOURCE_MISMATCH = "source_mismatch"
    SOURCE_UNVERIFIED = "source_unverified"
    SOURCE_DRIFT = "source_drift"
    # No check reports these two codes. Saved sessions may have them, so the members stay for those
    # to load.
    STAT_VAR_MEMBERSHIP_DRIFT = "stat_var_membership_drift"
    STAT_VAR_FAMILY_MOVED = "stat_var_family_moved"
    # No check reports this code. Saved sessions may have it, so the member stays for those to load.
    SOURCE_SUBSTITUTED = "source_substituted"
    ROWS_EMPTY = "rows_empty"
    STATISTICS_UNAVAILABLE = "statistics_unavailable"
    COVERAGE_GAPS = "coverage_gaps"
    GRAIN_AMBIGUOUS = "grain_ambiguous"
    # The compiler cannot show the sum's sides apart. dfo-apis decides when it builds the sum.
    SUM_OVERLAP_UNDECIDED = "sum_overlap_undecided"


class SeriesEntity(StrictModel):
    """One entity of a retrieved series, as its statistics name it.

    `role` and `ref` are the series' own; `label` is the name the approved
    source gives `ref`, `None` where it gives none.
    """

    role: str = Field(description="The series' role column for this entity.")
    ref: str = Field(description="The entity's value in that column.")
    label: str | None = Field(
        default=None, description="The approved source's name for `ref`, when it names one."
    )


class EvidenceIssue(StrictModel):
    """One finding about one requirement."""

    code: EvidenceIssueCode = Field(description="What `check_evidence` found.")
    severity: Severity = Field(
        description="How this finding bears on the requirement: error, warning or info."
    )
    requirement_id: Identifier = Field(description="The requirement this finding is about.")
    detail: str = Field(description="A human-readable explanation of this finding.")
    found: JsonValue = Field(
        default=None,
        description="What was actually found, when this finding compares an expectation to an observation.",
    )
    required: JsonValue = Field(
        default=None,
        description="What was required, when this finding compares an expectation to an observation.",
    )
    # Left out of a dump while unset, as `entities` and `magnitude` are, so stored findings are
    # unchanged.
    stat_var: Annotated[str | None, HASHED_WHEN_SET] = Field(
        default=None,
        exclude_if=lambda stat_var: stat_var is None,
        description=(
            "The StatVar of the one retrieved series a `window_short` or `coverage_gaps` "
            "finding is about."
        ),
    )
    entities: Annotated[tuple[SeriesEntity, ...], HASHED_WHEN_SET] = Field(
        default=(),
        exclude_if=lambda entities: not entities,
        description=(
            "The entities of the one retrieved series a `window_short` or `coverage_gaps` "
            "finding is about."
        ),
    )
    magnitude: Annotated[float | None, HASHED_WHEN_SET] = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description=(
            "The largest absolute value the one retrieved series a `window_short` or "
            "`coverage_gaps` finding is about holds in any period, which ranks the series "
            "an answer names."
        ),
    )


class ResolvedSourceMention(StrictModel):
    """The source constraint Search resolved for the part producing a source."""

    text: str | None = None
    ref: str | None = None
    polarity: Literal["include", "exclude"] = "include"


class SourceNameCandidate(StrictModel):
    """An admitted source reference offered for ambiguous source wording.

    `kind` is what the reference names (a provenance, a catalogue dataset or a
    publishing source), where Search states it; a route 4 answer states none, and it is
    left out of a dump while unset.
    """

    ref: str
    label: str
    kind: str | None = Field(default=None, exclude_if=lambda kind: kind is None)


class AmbiguousSourceReading(StrictModel):
    """One ambiguous wording and the source references Search offers for it."""

    text: str
    candidates: tuple[SourceNameCandidate, ...]


class EntityCandidate(StrictModel):
    """A graph node Search offers for ambiguous entity wording: its dcid and label.

    `restate_as` is set when the candidate is a group's own node on a row
    asked for its members: Search's option posts the group's registered name
    with `members` and no dcid, since a pinned group node cannot ask for its
    members, so the entity states that name in place of the `ref`. It is left
    out of a dump while unset.

    `pick` is the id an ask offers the candidate under, naming the
    requirement and the reading as well as the candidate (`entity_pick`). The
    referral holding the reading fills it (`AmbiguousEntityReading.picked_under`),
    and it is left out of a dump while unset.

    The candidate that is all of a reading's others at once
    (`AmbiguousEntityReading.with_all`) has every one of their nodes as its `ref`.
    """

    ref: str
    label: str
    restate_as: str | None = Field(default=None, exclude_if=lambda name: name is None)
    pick: str = Field(default="", exclude_if=lambda pick: not pick)


class EntityKey(StrictModel):
    """A requirement entity as `(name, role)`, the entity an ambiguous reading is about."""

    name: str
    role: str | None = None


_PICK_SEPARATOR = "|"


def entity_pick(requirement_id: str, entity: EntityKey, choice: str) -> str:
    """The id an ask offers a candidate under, such as "flows|donor|Congo|country/COD".

    It names the requirement, the role and the name, so an answer says which entity was settled and
    a later referral offers the same ids for the same readings. `choice` is the candidate's node,
    several of them, or the group name it is restated as.
    """
    return _PICK_SEPARATOR.join((requirement_id, entity.role or "", entity.name, choice))


class PickedEntity(NamedTuple):
    """What an id of `entity_pick` names, with several `choices` where the user picked all of them."""

    requirement_id: str
    entity: EntityKey
    choices: tuple[str, ...]


def picked_entity(pick: str) -> PickedEntity | None:
    match pick.split(_PICK_SEPARATOR):
        case [requirement_id, role, name, choice, *more]:
            entity = EntityKey(name=name, role=role or None)
            return PickedEntity(requirement_id, entity, (choice, *more))
    return None


class AmbiguousEntityReading(StrictModel):
    """One requirement entity whose words Search cannot tie to one graph node,
    with the nodes it offers.

    Each reading is one decision. Discovery sends rows by text alone, so rows
    written alike share one identity and one Search group: "aid from Congo to
    Congo" is one group, read as two readings, one per end.

    `member` marks a name a sum leaves out or a filter keeps, whose picked nodes the server
    writes on it. It is left out of a dump while unset.
    """

    text: str
    candidates: tuple[EntityCandidate, ...]
    entity: EntityKey
    member: bool = Field(default=False, exclude_if=lambda member: not member)

    def with_all(self) -> AmbiguousEntityReading:
        """This reading with one more candidate, all of its others at once, where it has several.

        Only a name a sum leaves out or a filter keeps takes it: a read's party is one node a name.
        """
        if len(self.candidates) < 2:
            return self
        number = len(self.candidates)
        every = EntityCandidate(
            ref=_PICK_SEPARATOR.join(candidate.ref for candidate in self.candidates),
            label=f"{'Both' if number == 2 else f'All {number}'}: "
            f"{joined([candidate.label for candidate in self.candidates], oxford=False)}",
        )
        return self.model_copy(update={"candidates": (*self.candidates, every)})

    def picked_under(self, requirement_id: str) -> AmbiguousEntityReading:
        return self.model_copy(
            update={
                "candidates": tuple(
                    candidate.model_copy(
                        update={
                            "pick": entity_pick(
                                requirement_id, self.entity, candidate.restate_as or candidate.ref
                            )
                        }
                    )
                    for candidate in self.candidates
                )
            }
        )
