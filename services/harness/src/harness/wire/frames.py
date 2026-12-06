"""The studio v1 wire contract: every frame and request that crosses HTTP.

These models are the enforced half of `docs/studio-contract-v1.md` -- the
prose doc explains the protocol; this module is what the server actually
validates and emits, and the two ship together. Deltas the repo doc
indexes that change a shape are marked on the field they touch.

Five request kinds arrive over POST, discriminated on `kind`
(`STUDIO_REQUEST_ADAPTER`): `turn.request`, `interrupt.response`,
`composition.mutate`, `turn.cancel`, `turn.resume`. `GET /api/studio/state`
answers `ConversationRead`. Thirteen frame types leave over SSE,
discriminated on `event` (`STUDIO_FRAME_ADAPTER`): message.delta,
message.complete, plan.proposed, plan.versioned, plan.approved,
activity.step, component.created, component.revised, composition.updated,
elicitation.request, suggestions, error, done.

Every model forbids unknown members, mirroring the schemas'
`additionalProperties: false`, so a frame the contract doesn't describe
fails loudly at the boundary. The deliberate openings are objects another
contract owns, referenced by name so the two cannot drift:
`ComponentCreated.payload` / `ComponentRevised.payload` is the platform's
Presentation contract, `FactSummary.unit` is that contract's unit slot, forwarded
whole when it is an object, and `SeedSpec` reads the Search API's Spec block,
keeping the members a seed hands over and dropping the rest.
`TurnRequest.seed_spec` holds its items unparsed. Each is read as a `Seed` on
its own (`harness.seeds.seeds_slot`),
so one bad seed fails its own step rather than the request.

`conversation_id` is delta 5: the frontend client mints the conversation
identifier and sends `Authorization: Bearer <token>` alongside it. The bearer
token itself travels in the header, never in these bodies -- see
`harness.auth`.
"""

from __future__ import annotations

import json
import logging
from enum import StrEnum
from typing import Annotated, Any, Literal, TypedDict, cast, get_args

from common.mcp.refusal import RetryMode
from dfo_analysis_engine.place_type import PartyClass
from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    JsonValue,
    SerializerFunctionWrapHandler,
    TypeAdapter,
    ValidationError,
    ValidationInfo,
    ValidatorFunctionWrapHandler,
    WrapValidator,
    model_serializer,
    model_validator,
)
from pydantic.json_schema import WithJsonSchema
from pydantic_core import PydanticCustomError

logger = logging.getLogger(__name__)


class _WireModel(BaseModel):
    """Base for every wire shape: unknown members are refused, mirroring the
    contract schemas' `additionalProperties: false`."""

    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------
# Shared shapes the studio frames use
# ---------------------------------------------------------------------------


class SpecRef(_WireModel):
    """The canonical query reference: `spec_id` names a definition and is
    stable for it; `content_version` pins the materialised numbers. Both are
    needed -- a reference pinned only by `spec_id` silently changes under a
    refresh."""

    spec_id: str
    content_version: str


class Source(_WireModel):
    """One data source. Licence lives per source because a mixed-source card
    carries mixed rights."""

    id: str
    name: str
    licence: str
    publisher: str | None = None
    url: str | None = None
    retrieved: str | None = None


class HeldPeriod(_WireModel):
    """A run of periods a source marks partial or projected. `served` is true
    when the card's data includes them and false when the read held them back.
    `start` equals `end` for one period. `share` and `basis` state how much of
    the `against` period a partial run holds so far."""

    status: Literal["partial", "projected"]
    start: str
    end: str
    served: bool
    source_name: str | None = None
    share: float | None = None
    basis: Literal["value", "series"] | None = None
    against: str | None = None


class Freshness(_WireModel):
    """`data_through` is the latest reported (non-projected) year of the
    card's data, which a card drawing projected years only does not hold."""

    data_through: str
    last_refreshed: str
    partial_period: bool
    next_expected: str | None = None
    held: list[HeldPeriod] = Field(default_factory=list)


class WarningSeverity(StrEnum):
    INFO = "info"
    WARN = "warn"
    DEGRADED = "degraded"


class WireWarning(_WireModel):
    """A structured qualification passed through from a source, the analysis
    layer or the resolver. `part_index` or `spec_id` is set when it attaches
    to one conjunction part or one returned spec."""

    code: str
    severity: WarningSeverity
    message: str
    part_index: int | None = Field(default=None, ge=0)
    spec_id: str | None = None


class Provenance(_WireModel):
    """Mandatory on every card. Travels inside the payload so displaying it
    never needs a second fetch."""

    inputs: list[SpecRef] = Field(min_length=1)
    sources: list[Source] = Field(min_length=1)
    freshness: Freshness
    warnings: list[WireWarning]
    generated_at: str
    citation: str
    execution_ref: str | None = None
    refreshed_from: int | None = None


# A unit named in words: the unit's graph name, or its ref where the graph has
# none.
UnitName = Annotated[str, Field(min_length=1, max_length=200)]

# The unit slot of a card's fact summary: a name, or the platform's unit object
# forwarded as it is. The Presentation contract owns the object's members, and
# the platform validates them, so a member it adds never stops a card.
type Unit = UnitName | dict[str, JsonValue]


class Attribution(_WireModel):
    """The always-visible source line, e.g. "OECD DAC · 4 indicators".
    Rendered on every card regardless of source count."""

    label: str
    source_count: int = Field(ge=1)
    indicator_count: int = Field(ge=1)
    source_detail_url: str | None = None


class ErrorCode(StrEnum):
    """The platform's shared error grammar -- the codes the Presentation
    surface refuses with (verified live against the hosted dev deployment)
    -- plus `cancelled`, a studio-side code for a turn aborted by
    POST /api/studio/cancel."""

    SCHEMA_INVALID = "schema_invalid"
    BINDING_INVALID = "binding_invalid"
    CONSTRAINT_VIOLATION = "constraint_violation"
    UNSUPPORTED_COMPONENT_TYPE = "unsupported_component_type"
    UNSUPPORTED_VERSION = "unsupported_version"
    EDIT_CONFLICT = "edit_conflict"
    NOT_FOUND = "not_found"
    RESOURCE_EXHAUSTED = "resource_exhausted"
    TRANSIENT_UNAVAILABLE = "transient_unavailable"
    RATE_LIMITED = "rate_limited"
    CANCELLED = "cancelled"
    CAPABILITY_UNAVAILABLE = "capability_unavailable"


class ToolError(_WireModel):
    """Machine behaviour keys on `error`/`retry`/`constraint_id`/`pointer`;
    `detail` and `fix` are display text."""

    error: ErrorCode
    retry: RetryMode
    detail: str
    constraint_id: str | None = None
    pointer: str | None = None
    fix: str | None = None
    retry_after_seconds: int | None = Field(default=None, ge=0)


class ComponentType(StrEnum):
    """Closed per catalogue release. A type the renderer does not know
    renders as the unsupported state for its own block."""

    STAT_CARD = "stat_card"
    LINE_CHART = "line_chart"
    BAR_CHART = "bar_chart"
    SCATTER_CHART = "scatter_chart"
    TABLE = "table"
    NOTE_USER = "note_user"
    NOTE_NARRATION = "note_narration"
    SOURCE_CARD = "source_card"


# ---------------------------------------------------------------------------
# fact_summary -- the bounded set of facts narration may cite
# ---------------------------------------------------------------------------


class Window(_WireModel):
    start: str
    end: str


class SeriesChange(_WireModel):
    from_period: str
    to_period: str
    absolute: float | None = None
    percent: float | None = None


class FactSeries(_WireModel):
    id: str
    label: str
    point_count: int = Field(ge=0)
    coordinates: dict[str, str] | None = None
    first: float | None = None
    first_period: str | None = None
    last: float | None = None
    last_period: str | None = None
    change: SeriesChange | None = None


class SeriesTruncated(_WireModel):
    showing: int = Field(ge=0)
    total: int = Field(ge=0)


class AppliedDefault(_WireModel):
    """A choice the platform made where the card's intent left one open: a
    bar chart that listed no values draws every value of its one varying
    dimension. `pointer` is the JSON Pointer to the intent field the default
    fills; `detail` says what was chosen and how to narrow it."""

    pointer: str
    detail: str


class FactSummary(_WireModel):
    """What the chat chip and the More Info panel render, and the only facts
    narration may cite. Closed on purpose: anything repeated on every
    response stacks near-identical copies in the model's context, only the
    newest of them true."""

    component_id: str
    revision: int = Field(ge=1)
    series: list[FactSeries]
    attribution: Attribution
    window: Window | None = None
    unit: Unit | None = None
    series_truncated: SeriesTruncated | None = None
    countries: list[str] | None = None
    defaults: list[AppliedDefault] = Field(default_factory=list)
    # Set on a `component.created` or `component.revised` frame alone, from
    # the platform's write reply (`STREAM_PERIOD_KEY`): whether the card's
    # span stays as published or moves with newer data, the first and last
    # period of the window the card draws, in the frame's grain, that grain,
    # and for a window of the latest N periods that count. Absent where the
    # reply stated none, and on every stored card.
    period_mode: Literal["fixed", "rolling"] | None = None
    period_start: str | None = None
    period_end: str | None = None
    latest_periods: int | None = Field(default=None, ge=1)
    period_grain: Literal["year", "month", "day"] | None = None


# ---------------------------------------------------------------------------
# Composition -- the server-owned canvas state
# ---------------------------------------------------------------------------


class LayoutHintType(StrEnum):
    ROW = "row"
    COMPARISON = "comparison"


class LayoutHint(_WireModel):
    """Flat visual grouping over contiguous member blocks. `comparison`
    additionally aligns scales and units across members and is refused over
    members whose units are not comparable."""

    type: LayoutHintType
    members: list[str] = Field(min_length=2)


class CompositionActor(StrEnum):
    USER = "user"
    MODEL = "model"


class CardMeta(_WireModel):
    """Presentation-only card fields the platform intent cannot hold
    (Edit Card's subtitle/description/axis labels/style). Owned by the
    harness manifest; never sent to the platform."""

    subtitle: str | None = None
    description: str | None = None
    x_label: str | None = None
    y_label: str | None = None
    # Deliberately open (like the component payload): style is a
    # client-defined, unversioned extension bag the harness stores verbatim
    # and never interprets.
    style: dict[str, Any] | None = None


class CompositionBlock(_WireModel):
    component_id: str
    revision: int = Field(ge=1)
    type: ComponentType
    title: str
    pinned: bool | None = None
    meta: CardMeta | None = None


class CompositionCounts(_WireModel):
    """Server-computed so the All / Stats / Tables / Charts filter chips
    cannot disagree with the manifest they filter."""

    all: int = Field(ge=0)
    stats: int = Field(ge=0)
    charts: int = Field(ge=0)
    tables: int = Field(ge=0)
    notes: int = Field(ge=0)


class CompositionManifest(_WireModel):
    """The authoritative canvas state. The front end holds no layout state of
    its own; every structural change mints a revision stamped with its
    actor."""

    composition_id: str
    revision: int = Field(ge=1)
    actor: CompositionActor
    blocks: list[CompositionBlock]
    counts: CompositionCounts
    layout_hints: list[LayoutHint] | None = None


# ---------------------------------------------------------------------------
# Requests -- discriminated on `kind`
# ---------------------------------------------------------------------------


class ComponentRefIntent(StrEnum):
    FOLLOW_UP = "follow_up"
    EDIT = "edit"


class ComponentRef(_WireModel):
    """Card context for "Ask follow up" and agent-driven "Edit Card", so the
    harness can scope the turn to one card."""

    component_id: str
    revision: int = Field(ge=1)
    intent: ComponentRefIntent


class Surface(StrEnum):
    """Where the turn is asked from. On the download surface the orchestrator
    fetches once and plans nothing (`harness.graph.state.DOWNLOAD_BUDGETS`)."""

    STUDIO = "studio"
    DOWNLOAD = "download"
    EMBED = "embed"


class PromptSource(StrEnum):
    """Where a turn's question text came from when the user did not type it
    (`TurnRequest.prompt_source`): `example`, a Studio landing example;
    `availability`, the button asking what data is available;
    `search_example`, a Search example handed over to the Studio."""

    EXAMPLE = "example"
    AVAILABILITY = "availability"
    SEARCH_EXAMPLE = "search_example"


def _known_prompt_source(value: object) -> PromptSource | None:
    """`value` as a `PromptSource`, or None for anything else, so a value the
    harness does not know leaves the turn untagged and the request standing."""
    known = {source.value for source in PromptSource}
    return PromptSource(value) if isinstance(value, str) and value in known else None


# A Search API resolution has at most six parts, and a Studio handoff seeds
# one per definite part.
MAX_SEEDS = 6

# The largest Spec block a seed may carry, in bytes of compact JSON. The dev
# Search API's blocks for CRS flows measure 300 to 420 KB, most of it the 200
# stat_var items the block lists and its trace; a population block, 42 KB.
MAX_SEED_SPEC_BYTES = 1_048_576

# The largest `/api/studio/turn` body the route reads (`harness.studio.routes`'s
# `_BoundedTurnRoute`): six seeds at the cap, and room for the rest of the
# request.
MAX_TURN_REQUEST_BYTES = MAX_SEEDS * MAX_SEED_SPEC_BYTES + 65_536

# The most characters of the user's own words an interrupt carries: an amendment
# (`InterruptResponse.payload`) or a free-text answer (`TextAnswer.text`). The planner's
# brief reads the first 2,000 characters of each (`harness.plan.model.plan.MAX_QUESTION_CHARS`,
# cut by `harness.agents.planner.prompt.brief.render_brief`), so this leaves room for any amendment
# a person types.
MAX_INTERRUPT_TEXT_CHARS = 16_000

# The validation context key under which an interrupt `/interrupt` stored is rebuilt
# (`harness.studio.routes._answer_again`). `MAX_INTERRUPT_TEXT_CHARS` holds for a request's
# own words, and a stored answer is carried whole, whatever its length.
STORED_INTERRUPT = "stored_interrupt"

# The most free-text answers one interrupt carries: one per question of an
# elicitation (`ElicitationRequest.questions`).
_MAX_TEXT_ANSWERS = 3

# The largest `/api/studio/interrupt` body the route reads (`harness.studio.routes`'s
# `_BoundedInterruptRoute`): room for a free-text answer to each question at the cap,
# each character escaped as a JSON surrogate pair at worst (12 bytes), and for the
# rest of the request.
MAX_INTERRUPT_REQUEST_BYTES = _MAX_TEXT_ANSWERS * MAX_INTERRUPT_TEXT_CHARS * 12 + 65_536


def _within_word_cap(value: str | None, info: ValidationInfo) -> str | None:
    """`value`, refused `string_too_long` past `MAX_INTERRUPT_TEXT_CHARS` unless it is
    rebuilt from what `/interrupt` stored (`STORED_INTERRUPT`)."""
    stored = isinstance(info.context, dict) and info.context.get(STORED_INTERRUPT) is True
    if value is not None and len(value) > MAX_INTERRUPT_TEXT_CHARS and not stored:
        raise PydanticCustomError(
            "string_too_long",
            "String should have at most {max_length} characters",
            {"max_length": MAX_INTERRUPT_TEXT_CHARS},
        )
    return value


# The user's own words in an interrupt: an amendment or a free-text answer. The schema
# states the cap, which `_within_word_cap` applies.
UserWords = Annotated[
    str,
    AfterValidator(_within_word_cap),
    WithJsonSchema({"type": "string", "maxLength": MAX_INTERRUPT_TEXT_CHARS}),
]

# The most `client_features` values a request may declare. A client names the
# question forms it renders, a handful; one this release does not know is ignored
# (`declared_features`), so the cap leaves room for later forms.
MAX_CLIENT_FEATURES = 16

# The bounds on what the harness reads of a seed and of Search's answer for
# it. A seed comes from a browser, and Search's answer for its identity goes
# on into session state, tool results and the planner's brief, so each member
# is held to what the Search API can serve. A seed past one is refused whole
# (`SeedSpec`, `Seed`), and so is an answer past one (`SpecBlock`).
#
# The operations one part carries, and the length of an operation's phrase.
# The Search API's request model takes at most eight operations on a part,
# each with a phrase of at most 200 characters, and echoes no more.
MAX_SEED_OPERATIONS = 8
MAX_OPERATION_PHRASE_CHARS = 200
# The sentence Search renders for a part. Search states no cap on it. The
# longest recorded is 324 characters, for a 40-character question; 2,000 is
# the most a whole query may hold (apis `search.engine.config`'s
# `max_query_chars`).
MAX_SEED_SENTENCE_CHARS = 2_000
# The entities a block resolves: an identity binds at most 1,024 refs under
# one role (apis `search.models.identity`), which a region's members can
# reach. The most recorded is 2.
MAX_SEED_ENTITIES = 1_024
# Any other string the harness reads: a dcid, a role, a label, a kind. The
# longest StatVar dcid recorded is 133 characters and Search's own longest
# text cap on a part is 200 (`_PARSED_MAX_VARIABLE_TEXT_CHARS`).
MAX_SEED_TEXT_CHARS = 256
# Any other list the harness reads: a block's slots (15 recorded), its
# coverage dimensions (3), its role facts (1), and an item's slot values (3)
# and constraint properties (2).
MAX_SEED_LIST_ITEMS = 64
# The roles an identity binds entities under: apis `search.models.identity`
# caps the `entities` mapping at 16 keys.
MAX_SEED_ROLES = 16
# A count or a year the harness prints: a whole number of at most 12 digits.
MAX_SEED_COUNT = 10**12


def _seed_text(path: str, value: object, cap: int = MAX_SEED_TEXT_CHARS) -> None:
    """Refuse a string member of a seed past `cap` characters; any other type is its reader's to judge."""
    if isinstance(value, str) and len(value) > cap:
        raise ValueError(f"{path} is {len(value):,} characters, past the cap of {cap:,}")


def _seed_items(path: str, value: object, cap: int = MAX_SEED_LIST_ITEMS) -> list[Any]:
    """The items of a list member of a seed, refused past `cap`; empty for any other type."""
    if not isinstance(value, list):
        return []
    if len(value) > cap:
        raise ValueError(f"{path} holds {len(value):,} items, past the cap of {cap:,}")
    return value


def _seed_count(path: str, value: object) -> None:
    """Refuse a whole-number member of a seed past `MAX_SEED_COUNT` either way."""
    if isinstance(value, int) and abs(value) > MAX_SEED_COUNT:
        raise ValueError(f"{path} is a number past the cap of {MAX_SEED_COUNT:,}")


def _seed_mapping(value: object) -> dict[str, Any]:
    return cast(dict[str, Any], value) if isinstance(value, dict) else {}


class SeedDefinition(_WireModel):
    """A Spec's canonical definition, `{schema_version, spec_id, identity}`,
    exactly as the Search API serialises it. `identity` must hash to
    `spec_id`; data-mcp checks that before it stores the definition
    (`data_mcp.definition_writes.caller_definition`)."""

    schema_version: Literal[1]
    spec_id: str = Field(max_length=MAX_SEED_TEXT_CHARS)
    identity: dict[str, Any]

    @model_validator(mode="after")
    def _what_the_harness_reads_is_bounded(self) -> SeedDefinition:
        """Hold the identity members a search reading states to their bounds.

        `harness.tool_contracts` reads `requested_window` and lists the
        `entities` roles and the `shape` kind. The identity as a whole is
        bounded where it is stored
        (`data_mcp.definitions.writes.MAX_IDENTITY_BYTES`).
        """
        window = _seed_mapping(self.identity.get("requested_window"))
        _seed_text("definition.identity.requested_window.kind", window.get("kind"))
        for key in ("start_year", "end_year"):
            year = window.get(key)
            if year is not None and (isinstance(year, bool) or not isinstance(year, int)):
                raise ValueError(f"definition.identity.requested_window.{key} is not a year")
            _seed_count(f"definition.identity.requested_window.{key}", year)
        roles = _seed_mapping(self.identity.get("entities"))
        if len(roles) > MAX_SEED_ROLES:
            raise ValueError(
                f"definition.identity.entities names {len(roles):,} roles, "
                f"past the cap of {MAX_SEED_ROLES:,}"
            )
        for role in roles:
            _seed_text("definition.identity.entities", role)
        shape = _seed_mapping(self.identity.get("shape"))
        _seed_text("definition.identity.shape.kind", shape.get("kind"))
        return self


def check_resolved_bounds(resolved: dict[str, Any]) -> None:
    """Hold every member of a Spec block's `resolved` that the harness reads to its bound.

    The members are the ones `compiler.sources.source_from_spec_block`,
    `harness.tool_contracts.graph_envelope` and the search readings
    (`harness.turn_records.SearchReading`) take: the sentence, the entities,
    the unit and provenance, the coverage, the member counts, the slots, the
    open entity axes and the headline. A member of another type than Search
    serves is left to its reader, which refuses or ignores it.

    Raises:
        ValueError: Naming the first member past its bound.
    """
    _seed_text(
        "resolved.rendered_sentence", resolved.get("rendered_sentence"), MAX_SEED_SENTENCE_CHARS
    )
    _seed_text("resolved.confidence", resolved.get("confidence"))
    for index, entity in enumerate(
        _seed_items("resolved.entities", resolved.get("entities"), MAX_SEED_ENTITIES)
    ):
        for key, value in _seed_mapping(entity).items():
            _seed_text(f"resolved.entities[{index}].{key}", value)
    facets = _seed_mapping(resolved.get("facets"))
    for facet in ("unit", "provenance"):
        for key in ("ref", "label"):
            _seed_text(f"resolved.facets.{facet}.{key}", _seed_mapping(facets.get(facet)).get(key))
    coverage = _seed_mapping(resolved.get("coverage"))
    _seed_text("resolved.coverage.kind", coverage.get("kind"))
    for key, value in _seed_mapping(coverage.get("window")).items():
        _seed_count(f"resolved.coverage.window.{key}", value)
    for index, dimension in enumerate(
        _seed_items("resolved.coverage.dimensions", coverage.get("dimensions"))
    ):
        _seed_text(
            f"resolved.coverage.dimensions[{index}].label", _seed_mapping(dimension).get("label")
        )
        _seed_count(
            f"resolved.coverage.dimensions[{index}].count", _seed_mapping(dimension).get("count")
        )
    stat_vars = _seed_mapping(resolved.get("stat_vars"))
    for key in ("member_count", "served_count"):
        _seed_count(f"resolved.stat_vars.{key}", stat_vars.get(key))
    shape = _seed_mapping(resolved.get("shape"))
    _seed_text("resolved.shape.member_digest", shape.get("member_digest"))
    _seed_count("resolved.shape.member_count", shape.get("member_count"))
    for index, slot in enumerate(_seed_items("resolved.slots", resolved.get("slots"))):
        prop = _seed_mapping(_seed_mapping(_seed_mapping(slot).get("key")).get("property"))
        _seed_text(f"resolved.slots[{index}].key.property.ref", prop.get("ref"))
    for key in ("inapplicable_slots", "unresolved_slots"):
        for value in _seed_items(f"resolved.{key}", resolved.get(key)):
            _seed_text(f"resolved.{key}", value)
    for index, fact in enumerate(
        _seed_items("resolved.role_axis_facts", resolved.get("role_axis_facts"))
    ):
        _seed_text(f"resolved.role_axis_facts[{index}].role", _seed_mapping(fact).get("role"))
        _seed_count(
            f"resolved.role_axis_facts[{index}].member_count",
            _seed_mapping(fact).get("member_count"),
        )
    _seed_text("resolved.scope.axis", _seed_mapping(resolved.get("scope")).get("axis"))
    for key, value in _seed_mapping(resolved.get("headline")).items():
        _seed_count(f"resolved.headline.{key}", value)


def _check_names_its_spec(definition: SeedDefinition, spec_id: str) -> None:
    if definition.spec_id != spec_id:
        raise ValueError(f"the definition names {definition.spec_id!r}, the spec {spec_id!r}")


class SpecBlock(BaseModel):
    """One definite part's Spec block as the Search API serves it, open to
    the Spec's other members.

    `harness.graph`'s `seed` node reads Search's own answer for each seed's
    identity as one and stores it as a definite search part
    (`harness.graph.state.store_search`).
    Each member of `resolved` the harness reads is held to its own bound
    (`check_resolved_bounds`).
    """

    model_config = ConfigDict(extra="allow")

    spec_id: str = Field(max_length=MAX_SEED_TEXT_CHARS)
    definition: SeedDefinition
    resolved: dict[str, Any]

    @model_validator(mode="after")
    def _the_definition_names_this_spec(self) -> SpecBlock:
        _check_names_its_spec(self.definition, self.spec_id)
        return self

    @model_validator(mode="after")
    def _what_the_harness_reads_is_bounded(self) -> SpecBlock:
        check_resolved_bounds(self.resolved)
        return self


# The most code points a set's name may span, as apis bounds `EntityGroup.label`.
MAX_SEED_GROUP_LABEL_CHARS = 120


# The most classes a whole total's `whole_of` or its side's `side_classes` names: every
# `dfo_analysis_engine.place_type.PartyClass`.
MAX_SEED_PARTY_CLASSES = len(get_args(PartyClass))

# The most members a set's `members` lists, and residual labels its `left_out` names,
# as apis bounds `EntityGroup.members` and `EntityGroup.left_out`.
MAX_SEED_GROUP_MEMBERS = 1024
MAX_SEED_GROUP_LEFT_OUT = 64

# The most characters a set's dcid may span, its `ref`, `entity_type`, `total`,
# `group_id` and each of its `members`, as apis bounds every identity string
# (`search.models.identity.IdentityString`).
MAX_SEED_GROUP_DCID_CHARS = 1024

# One dcid a set names or lists.
SeedGroupDcid = Annotated[str, Field(max_length=MAX_SEED_GROUP_DCID_CHARS)]


def _unposted(default: object) -> WrapValidator:
    """Read a set's field a resubmit does not post, `default` with a warning where
    it does not parse, so the field and not the set is lost."""

    def read(value: object, handler: ValidatorFunctionWrapHandler, info: ValidationInfo) -> object:
        try:
            return handler(value)
        except ValidationError as exc:
            logger.warning(
                "seed set field dropped: field=%s errors=%s",
                info.field_name,
                sorted({error["type"] for error in exc.errors()}),
            )
            return default

    return WrapValidator(read)


class SeedEntityGroup(BaseModel):
    """A set a seed's places were asked for as (`resolved.entity_groups`), as Search served it.

    The members are apis' `EntityGroup` fields, and any other key is refused,
    so a block from an older Search wire fails rather than losing its `ref`.
    The seed's resubmit (`harness.seeds.resolve_seed`) posts each set's `label`
    and its `ref` or `group_id` on its role (`compiler.sources.wire_groups`), and
    those are held as `compiler.sources.block_wire_groups` reads them, each to the
    bound apis sets on it: a set failing one is not one Search would take.
    Every other field is read to its own type and bound and falls back to its
    default where it does not parse (`_unposted`), since the set posts the same
    without it; a residual label in `left_out`, which apis does not bound, is
    held only by the seed's byte cap (`MAX_SEED_SPEC_BYTES`).
    """

    model_config = ConfigDict(extra="forbid")

    label: str = Field(min_length=1, max_length=MAX_SEED_GROUP_LABEL_CHARS)
    ref: SeedGroupDcid | None = Field(default=None, min_length=1)
    group_id: SeedGroupDcid | None = Field(
        default=None,
        min_length=1,
        exclude_if=lambda group_id: group_id is None,
    )
    entity_type: Annotated[SeedGroupDcid | None, _unposted(None)] = Field(
        default=None, exclude_if=lambda entity_type: entity_type is None
    )
    total: Annotated[SeedGroupDcid | None, _unposted(None)] = Field(
        default=None, exclude_if=lambda total: total is None
    )
    whole_of: Annotated[tuple[PartyClass, ...], _unposted(())] = Field(
        default=(), max_length=MAX_SEED_PARTY_CLASSES, exclude_if=lambda classes: not classes
    )
    side_classes: Annotated[tuple[PartyClass, ...], _unposted(())] = Field(
        default=(), max_length=MAX_SEED_PARTY_CLASSES, exclude_if=lambda classes: not classes
    )
    members: Annotated[tuple[SeedGroupDcid, ...], _unposted(())] = Field(
        default=(), max_length=MAX_SEED_GROUP_MEMBERS, exclude_if=lambda members: not members
    )
    holds_multilaterals: Annotated[bool | None, _unposted(None)] = Field(
        default=None, exclude_if=lambda holds: holds is None
    )
    left_out: Annotated[tuple[str, ...] | None, _unposted(None)] = Field(
        default=None,
        max_length=MAX_SEED_GROUP_LEFT_OUT,
        exclude_if=lambda labels: labels is None,
    )
    sum_differs: Annotated[bool, _unposted(False)] = Field(
        default=False, exclude_if=lambda differs: not differs
    )


class SeedSpec(BaseModel):
    """What a seed hands over of one definite part's Spec block: the spec_id,
    the definition, and the sets its places were asked for as.

    The website posts the block as Search served it. `entity_groups` is read
    from its `resolved.entity_groups`, so the seed's resubmit posts the sets
    beside the identity and Search, which keeps only a set the graph
    confirms, names them again. Only a set on a role the identity binds, whose
    posted name and node Search would take, is kept; any other is dropped and
    the seed stands without it, as `compiler.sources` drops a nameless one. A set
    carrying a key `SeedEntityGroup` does not know refuses the seed. Every other member, the rest of `resolved`
    among them, is dropped as the block is read, so nothing
    in the harness reads it from the browser: `harness.graph`'s `seed` node
    takes it from Search's own answer for the identity (`SpecBlock`), and
    Search derives the population from the identity. A seed posted before
    Search stopped listing members, whose `resolved.stat_vars.items` names
    them, reads the same. The block is bounded at `MAX_SEED_SPEC_BYTES` as
    posted; the identity's own bound is data-mcp's
    (`data_mcp.definition_writes.MAX_IDENTITY_BYTES`).
    """

    model_config = ConfigDict(extra="ignore")

    spec_id: str = Field(max_length=MAX_SEED_TEXT_CHARS)
    definition: SeedDefinition
    entity_groups: dict[str, SeedEntityGroup] | None = Field(
        default=None, exclude_if=lambda groups: groups is None
    )

    @model_validator(mode="before")
    @classmethod
    def _groups_from_resolved(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        resolved = data.get("resolved")
        raw = data.get(
            "entity_groups", resolved.get("entity_groups") if isinstance(resolved, dict) else None
        )
        definition = data.get("definition")
        identity = definition.get("identity") if isinstance(definition, dict) else None
        entities = identity.get("entities") if isinstance(identity, dict) else None
        bound = set(entities) if isinstance(entities, dict) else set()
        groups: dict[str, SeedEntityGroup] = {}
        for role, group in (raw if isinstance(raw, dict) else {}).items():
            if role not in bound or len(groups) >= MAX_SEED_ROLES:
                continue
            try:
                groups[role] = SeedEntityGroup.model_validate(group)
            except ValidationError as exc:
                unknown = [e["loc"][0] for e in exc.errors() if e["type"] == "extra_forbidden"]
                if unknown:
                    raise ValueError(
                        f"resolved.entity_groups.{role} carries unknown keys {unknown}"
                    ) from exc
                # Only the fields a resubmit posts can fail a set (`SeedEntityGroup`),
                # each to apis' bound, so a set failing here is one Search would not
                # take on a resubmit; the seed stands without it.
                label = group.get("label") if isinstance(group, dict) else None
                logger.warning(
                    "seed set dropped: role=%s label=%r errors=%s",
                    role,
                    label[:MAX_SEED_GROUP_LABEL_CHARS] if isinstance(label, str) else None,
                    sorted({error["type"] for error in exc.errors()}),
                )
                continue
        return {**data, "entity_groups": groups or None}

    @model_validator(mode="before")
    @classmethod
    def _within_the_size_cap(cls, data: Any) -> Any:
        size = len(json.dumps(data, separators=(",", ":"), default=str).encode())
        if size > MAX_SEED_SPEC_BYTES:
            raise ValueError(
                f"the seed's spec block is {size:,} bytes, past the "
                f"{MAX_SEED_SPEC_BYTES:,}-byte cap on one seed"
            )
        return data

    @model_validator(mode="after")
    def _the_definition_names_this_spec(self) -> SeedSpec:
        _check_names_its_spec(self.definition, self.spec_id)
        return self


class OperationVerb(StrEnum):
    """The analysis a Search question asked for that Search itself does not do."""

    RANK = "rank"
    AGGREGATE = "aggregate"
    GROWTH = "growth"
    SHARE_OF = "share_of"
    EXPLAIN = "explain"
    FORECAST = "forecast"
    REPORT = "report"


class OperationAxis(StrEnum):
    """The dimension an operation runs over."""

    PLACE = "place"
    ORIGIN = "origin"
    DESTINATION = "destination"
    CATEGORY = "category"
    YEAR = "year"


# The bounds the Search API sets on a forecast's `target_year`.
MIN_TARGET_YEAR = 1000
MAX_TARGET_YEAR = 2200


class SeedOperation(_WireModel):
    """An operation on a seed's data, the Search API's `Operation`: `phrase`
    is the question's own words for it, `over` its axis when it has one, and
    `target_year` the year a forecast projects to when the question names one."""

    verb: OperationVerb
    phrase: str = Field(min_length=1, max_length=MAX_OPERATION_PHRASE_CHARS)
    over: OperationAxis | None = None
    target_year: int | None = Field(
        default=None, strict=True, ge=MIN_TARGET_YEAR, le=MAX_TARGET_YEAR
    )

    @model_validator(mode="after")
    def _a_target_year_is_a_forecast_s(self) -> SeedOperation:
        """Search sets `target_year` on a forecast alone, and refuses it on any other verb."""
        if self.target_year is not None and self.verb is not OperationVerb.FORECAST:
            raise ValueError("target_year is set only on a forecast")
        return self


class Seed(_WireModel):
    """A Search result handed to Studio: what the harness takes of the Spec
    the user saw (`SeedSpec`), and the operations the question asked of it."""

    spec: SeedSpec
    operations: list[SeedOperation] = Field(default_factory=list, max_length=MAX_SEED_OPERATIONS)


class UnitPrices(StrEnum):
    CURRENT = "current"
    CONSTANT = "constant"


def _base_year_goes_with_constant(prices: UnitPrices, base_year: int | None) -> None:
    if (prices is UnitPrices.CONSTANT) != (base_year is not None):
        raise ValueError("base_year is set when prices is constant, and only then")


class UnitCurrency(_WireModel):
    """One currency a unit offer lists. `name` is the noun Search uses
    ("US dollars"); `prices` are the bases it serves; the base-year bounds
    are set together, and only when `constant` is among `prices`."""

    code: str = Field(min_length=1)
    name: str = Field(min_length=1)
    prices: list[UnitPrices] = Field(min_length=1)
    base_year_min: int | None = None
    base_year_max: int | None = None

    @model_validator(mode="after")
    def _base_year_bounds_go_together(self) -> UnitCurrency:
        if (self.base_year_min is None) != (self.base_year_max is None):
            raise ValueError("base_year_min and base_year_max are set together")
        if self.base_year_min is None or self.base_year_max is None:
            return self
        if UnitPrices.CONSTANT not in self.prices:
            raise ValueError("base-year bounds need constant among prices")
        if self.base_year_min > self.base_year_max:
            raise ValueError("base_year_min exceeds base_year_max")
        return self


class UnitChoice(_WireModel):
    """A chosen unit: currency code, price basis, and the base year when
    the basis is constant (and only then)."""

    currency: str = Field(min_length=1)
    prices: UnitPrices
    base_year: int | None = None

    @model_validator(mode="after")
    def _base_year_iff_constant(self) -> UnitChoice:
        _base_year_goes_with_constant(self.prices, self.base_year)
        return self


class UnitOffer(_WireModel):
    """The units a question or a card offers: every offered currency, the
    codes listed before "Change to any currency" (`presets`), and the unit
    the chips start on. Whether `start` and the presets lie inside
    `currencies` is the route's check, not the wire's."""

    currencies: list[UnitCurrency] = Field(min_length=1)
    presets: list[str]
    start: UnitChoice


class UnitChange(_WireModel):
    """Set on a `component.created` frame whose card reads from one
    convertible spec: that spec and the offer the card's unit can move
    within. `offer.start` is the card's current unit."""

    spec_id: str = Field(min_length=1)
    offer: UnitOffer


class WindowOffer(_WireModel):
    """The years a card can change to: the first and last year it draws
    (`start_year`, `end_year`, equal on a card showing one year) and the
    first and last year its data holds (`first_year`, `last_year`), with the
    years between those two that hold no data (`missing_years`, absent when
    none is missing or the source states none). `single` is true on a card
    that shows one value per series, such as a key number, whose years change
    one at a time. `start_year` and `end_year` both name the one year it
    draws, and a change names one year as both bounds. Absent on every other
    card."""

    start_year: int
    end_year: int
    first_year: int
    last_year: int
    missing_years: list[int] | None = None
    single: Literal[True] | None = None

    @model_validator(mode="after")
    def _a_single_offer_names_one_year(self) -> WindowOffer:
        if self.single and self.start_year != self.end_year:
            raise ValueError("a single window names the one year the card draws")
        return self


class PlaceOption(_WireModel):
    """One place a card can show: `id`, the entity's ref as Search states it,
    which `apply_change` names, and its `label`."""

    id: str = Field(min_length=1)
    label: str


class RoleLabel(_WireModel):
    """What the served data calls one and several of a role's places, such
    as `debtor` and `debtors`, in the data's own words and case. The data
    may name one form only, so either member may be absent, never both."""

    singular: str | None = Field(default=None, min_length=1)
    plural: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _names_one_form(self) -> RoleLabel:
        if self.singular is None and self.plural is None:
            raise ValueError("a role label names its singular, its plural or both")
        return self


class PlacesOffer(_WireModel):
    """A role of a card whose places can change: the role (`role`, as the
    card's spec names it, such as `observationAbout`, `origin` or
    `destination`), the places it shows now (`chosen`), and whether it takes
    several at once (`multiple`, true where the role's places are the card's
    series; false where the card shows one place and a change swaps it). The
    places it can change to are read on demand (`PlacesOptions`).

    `max` is the most places the card can draw for the role, from the
    chart's own limit (`harness.chart_binding.chart_draws`): 1 where
    `multiple` is false. A change naming more is refused before any fetch.
    A card stored before it was kept has none.

    `label` is what the card's served data calls the role's places
    (`RoleLabel`), read from its retrieval's coverage; absent where the data
    names none."""

    role: str = Field(min_length=1)
    multiple: bool
    chosen: list[PlaceOption] = Field(min_length=1)
    max: int | None = Field(default=None, ge=1)
    label: RoleLabel | None = None


class PlacesOptions(_WireModel):
    """The answer of `GET /api/studio/places`: the places role `role` of card
    `component_id` can change to, in label order, at most 300, `truncated`
    when Search listed more. `chosen` places may be among them."""

    component_id: str
    role: str
    options: list[PlaceOption]
    truncated: bool


class CardChanges(_WireModel):
    """Set on a `component.created` or `component.revised` frame, and on a
    stored card, whose card draws one retrieval's own frame: the spec the
    card reads (`spec_id`, the one `apply_change` names) and each change it
    offers besides its unit: other years (`window`) and other places, one
    entry per role (`places`).
    A member is absent when the card cannot change that axis."""

    spec_id: str = Field(min_length=1)
    window: WindowOffer | None = None
    places: list[PlacesOffer] | None = None


class WindowChange(_WireModel):
    """Draw the card over the years `start_year` to `end_year`, both kept, or
    over one year when they are equal."""

    kind: Literal["window"]
    start_year: int
    end_year: int

    @model_validator(mode="after")
    def _a_range(self) -> WindowChange:
        if self.end_year < self.start_year:
            raise ValueError("end_year must not come before start_year")
        return self


class PlacesChange(_WireModel):
    """Show the places `entities`, ids from the card's `PlacesOffer`, in role `role`."""

    kind: Literal["places"]
    role: str = Field(min_length=1)
    entities: list[Annotated[str, Field(min_length=1)]] = Field(min_length=1, max_length=50)


type CardChange = Annotated[WindowChange | PlacesChange, Field(discriminator="kind")]


class ApplyChange(_WireModel):
    """A card's change of years or places, with no message text: the card
    (`component_id`) and the spec its `card_changes` names (`spec_id`), and
    the change (`change`). The route refuses it 422 with pointer
    `/apply_change`: `scope_choice_stale` when the card is off the canvas or
    reads another spec, `change_not_offered` for a value outside the card's
    offer or the one it shows, and `change_no_data` for years the card's data
    holds none of. Every change replaces the card under a new id, so the
    card's id is what tells a stale request."""

    component_id: str = Field(min_length=1)
    spec_id: str = Field(min_length=1)
    change: CardChange


class ApplyUnit(_WireModel):
    """A card's unit change, with no message text: the conversation turn
    that drew the card as the client counts it (`turn`, from 1), the card
    (`component_id`), the spec its `unit_change` names (`spec_id`) and the
    unit it moves to. The route refuses it 422 `scope_choice_stale` when the
    card is off the canvas or its `provenance.inputs[0]` names another spec,
    and 422 `unit_not_offered` for a unit outside the card's offer or the
    one it already shows; each refusal's pointer starts `/apply_unit`.
    `turn` decides nothing."""

    component_id: str = Field(min_length=1)
    spec_id: str = Field(min_length=1)
    turn: int = Field(ge=1)
    unit: UnitChoice


class ApplyChoice(_WireModel):
    """A suggestion chip the user clicked (`ApplyChoiceSuggestion`), echoed
    whole: the choice, the option it moves to, the conversation turn
    whose answer offered the chip (`turn`, from 1), and the spec_id of the
    reading it switches (`spec_id`). The route refuses it 422
    `scope_choice_stale` when a later turn answered, or when the choice's
    newest reading is no longer `spec_id`, or for a count chip when the part
    reads a count other than that of `spec_id`."""

    choice_id: str = Field(min_length=1)
    option_id: str = Field(min_length=1)
    turn: int = Field(ge=1)
    spec_id: str = Field(min_length=1)


class ClientFeature(StrEnum):
    """A question form a client declares it renders (`TurnRequest.client_features`,
    `InterruptResponse.client_features`): `unit_question`, a question whose
    `input` is `unit`; `multi_select`, one whose `input` is `multi_select`."""

    UNIT_QUESTION = "unit_question"
    MULTI_SELECT = "multi_select"


def declared_features(values: list[str]) -> frozenset[ClientFeature]:
    """The features among `values` this release knows; an unknown value is ignored."""
    known = {feature.value for feature in ClientFeature}
    return frozenset(ClientFeature(value) for value in values if value in known)


class TurnRequest(_WireModel):
    """POST /api/studio/turn -- start or continue a turn.

    `surface` is optional with default "studio" (delta 6: doc 1 requires it,
    doc 2's fixtures omit it; resolved in favour of the lenient parse).

    `seed_spec` carries the Search results a "... in Studio" action hands
    over, one per definite part. Each item is parsed as a `Seed` before the
    turn's session is created (`harness.seeds.seeds_slot`), and the session
    keeps the `Seed` alone, so one the harness cannot use fails its own step
    in the turn and leaves the request standing. A seeded request
    cannot also edit a card: the edit route runs no graph, so its seeds
    would go unread.

    `seed_spec` also takes one `{spec_id, content_version}` reference, the
    shape the member was reserved with. A reference carries no Spec block,
    so it seeds nothing: the turn runs from the question, as it did while
    the member was reserved, and the `seed` node reports the unused
    reference as a failed step.

    `apply_choice` carries a chip's choice, option, answer turn and reading,
    with no message text: the turn applies the option to the reading the
    answer used, with no
    search (`harness.graph.switch.apply_stored_choice`). It cannot come with
    a message, seeds or a card reference. `apply_unit` is the same for a
    card's unit change (`ApplyUnit`), and `apply_change` for a change of its
    years or places (`ApplyChange`). A request carries exactly one of
    `message`, `apply_choice`, `apply_unit` and `apply_change`.

    `client_features` names the question forms the client renders
    (`ClientFeature`); a value the harness does not know is ignored. The
    conversation keeps the set the latest request carrying the field
    declared, and every question the turn asks, before and after a resume,
    takes the forms it holds. A request without the field leaves the set
    as it was, empty on a new conversation. A unit question becomes a `single_select` over whole units when
    `unit_question` is missing, a `multi_select` one a `single_select` when
    `multi_select` is missing (`harness.studio_translate._asked_question`).

    `prompt_source` names where the question text came from when the user
    did not type it (`PromptSource`). A value the harness does not know is
    dropped, as an absent one. The turn's `studio.turn` line and Langfuse
    trace carry it (`harness.studio_state.TurnUsage.prompt_source`).

    `after_turn` is a precondition: the index of the turn this request
    follows, as a state read reports it (0 before the first turn). The
    request is refused 409 `edit_conflict` with `constraint_id`
    `turn_moved` when the conversation's latest turn is another, checked
    under the row lock every turn's claim takes, so of two pages sending the
    same follow-up after turn N at most one begins a turn.

    `hold_removals` asks the stream to hold the `composition.updated` of a
    card removal until the first of three points in the segment: right
    after the next `make_charts` running line that announces a card in
    `coming`, ahead of the next card that lands from any step, or the
    segment's end. Absent or false, the update goes out as the removal's
    answer is translated, ahead of the removal's closing line. It applies
    to the stream this request opens, and `InterruptResponse` and
    `ResumeRequest` carry it the same way.
    """

    kind: Literal["turn.request"]
    schema_version: Literal[1]
    conversation_id: str
    message: str = ""
    surface: Surface = Surface.STUDIO
    component_ref: ComponentRef | None = None
    seed_spec: (
        Annotated[list[dict[str, Any]], Field(min_length=1, max_length=MAX_SEEDS)] | SpecRef | None
    ) = None
    # False: components are still created (and stream as component.created)
    # but are NOT appended to the composition; the client adds them later
    # with a composition.mutate "add" op (the Auto-add toggle).
    auto_add: bool = True
    apply_choice: ApplyChoice | None = None
    apply_unit: ApplyUnit | None = None
    apply_change: ApplyChange | None = None
    after_turn: int | None = Field(default=None, ge=0)
    client_features: list[str] | None = Field(default=None, max_length=MAX_CLIENT_FEATURES)
    prompt_source: Annotated[
        PromptSource | None,
        BeforeValidator(_known_prompt_source),
        WithJsonSchema({"enum": [*(source.value for source in PromptSource), None]}),
    ] = None
    hold_removals: bool = Field(default=False, strict=True)

    @model_validator(mode="after")
    def _a_chip_comes_alone(self) -> TurnRequest:
        """Refuse a request with none of `message`, `apply_choice`,
        `apply_unit` and `apply_change`, two of the three chips together, and
        a chip beside message text, seeds or a card reference."""
        chips = [
            name
            for name, value in (
                ("apply_choice", self.apply_choice),
                ("apply_unit", self.apply_unit),
                ("apply_change", self.apply_change),
            )
            if value is not None
        ]
        if not chips:
            if "message" not in self.model_fields_set:
                raise ValueError(
                    "turn.request requires message, apply_choice, apply_unit or apply_change"
                )
            return self
        if len(chips) > 1:
            raise ValueError(f"{' and '.join(chips)} do not come together")
        stated = [
            name
            for name, value in (
                ("message", self.message),
                ("seed_spec", self.seed_spec),
                ("component_ref", self.component_ref),
            )
            if value
        ]
        if stated:
            raise ValueError(f"{chips[0]} does not take {', '.join(stated)}")
        return self

    @model_validator(mode="after")
    def _seeds_start_a_turn_not_an_edit(self) -> TurnRequest:
        if (
            isinstance(self.seed_spec, list)
            and self.component_ref is not None
            and self.component_ref.intent is ComponentRefIntent.EDIT
        ):
            raise ValueError("seed_spec starts a turn from Search and cannot edit a card")
        return self


class InterruptDecision(StrEnum):
    APPROVE = "approve"
    AMEND = "amend"
    REJECT = "reject"
    ANSWER = "answer"
    # Elicitation only, and only when the frame set `skippable`. The user
    # dismisses the whole pause and no question is answered. The orchestrator's
    # ask closes the turn. The planner's ask counts it as the user declining
    # to choose, and the planner plans on without a pick of theirs.
    SKIP = "skip"
    # Plan only. The user moves one scope choice to another of its options;
    # the plan is revised in code and offered again. It approves nothing.
    SWITCH = "switch"


class OptionAnswer(_WireModel):
    """The user picked one of the question's offered options."""

    kind: Literal["option"]
    option_id: str


class TextAnswer(_WireModel):
    """The user answered in their own words (`allow_free_text`)."""

    kind: Literal["text"]
    text: Annotated[
        str,
        Field(min_length=1),
        AfterValidator(_within_word_cap),
        WithJsonSchema({"type": "string", "minLength": 1, "maxLength": MAX_INTERRUPT_TEXT_CHARS}),
    ]


class SkippedAnswer(_WireModel):
    """The user left this one question to the agent (`skippable` on the
    question). The pause still resumes as answered."""

    kind: Literal["skipped"]


class OptionsAnswer(_WireModel):
    """The user ticked one or more of a multi-select question's options."""

    kind: Literal["options"]
    option_ids: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def _option_ids_are_unique(self) -> OptionsAnswer:
        if len(set(self.option_ids)) != len(self.option_ids):
            raise ValueError(f"option ids repeat: {self.option_ids}")
        return self


class UnitAnswer(_WireModel):
    """The user's unit for a unit question: `UnitChoice` with a `kind`."""

    kind: Literal["unit"]
    currency: str = Field(min_length=1)
    prices: UnitPrices
    base_year: int | None = None

    @model_validator(mode="after")
    def _base_year_iff_constant(self) -> UnitAnswer:
        _base_year_goes_with_constant(self.prices, self.base_year)
        return self


ElicitationAnswer = Annotated[
    OptionAnswer | OptionsAnswer | UnitAnswer | TextAnswer | SkippedAnswer,
    Field(discriminator="kind"),
]


class InterruptResponse(_WireModel):
    """POST /api/studio/interrupt -- resumes a paused turn.

    `interrupt_id` is echoed verbatim from the frame that paused the run; it
    is opaque (delta 7 -- the fixtures' literal `"approve"` is a sample
    value). An elicitation's `answer` carries `answers`, one entry per
    question id of the frame, exactly. `payload` carries the amendment text
    for a plan's `amend`. Both are absent for approve, reject, skip and
    switch. A plan's `switch` carries `choice_id` (a `PlanDecision.choice_id`),
    `option_id` (one of that decision's options) and `plan_revision` (the
    `PlanProposed.revision` the user saw), all three. A switch of a row
    offering a unit (`PlanDecision.unit`) may also carry `unit`, the unit
    picked, with `option_id` naming it as `harness.unit_offer.unit_option_id`
    does. The harness checks that the row's offer holds it. An `approve` may carry
    `plan_revision` alone, and is refused when it is not the paused plan's;
    without one it approves the paused plan, as older clients do. Every
    other decision carries none of them. `client_features` is
    `TurnRequest.client_features`: when present, it replaces the set the
    conversation keeps for the questions the resumed turn asks next. The response to this
    POST is a NEW SSE stream continuing the same turn (delta 1).
    """

    kind: Literal["interrupt.response"]
    schema_version: Literal[1]
    conversation_id: str
    interrupt_id: str
    decision: InterruptDecision
    # The amendment text of a plan's `amend`. An elicitation opened before
    # the frame carried `questions` also takes its one answer here: an
    # offered option id, or free text.
    payload: UserWords | None = None
    # An elicitation's `answer`: each question id of the frame to its answer.
    answers: dict[str, ElicitationAnswer] | None = None
    # A plan's `switch`: the scope choice or planner decision, the option it
    # moves to, and the revision of the plan the user switched on. An `approve` may carry the
    # revision alone.
    choice_id: str | None = Field(default=None, min_length=1)
    option_id: str | None = Field(default=None, min_length=1)
    plan_revision: str | None = Field(default=None, min_length=1)
    # A `switch` of a row offering a unit: the unit the user picked.
    unit: UnitChoice | None = None
    client_features: list[str] | None = Field(default=None, max_length=MAX_CLIENT_FEATURES)
    # Whether the stream holds a removal's canvas update (`TurnRequest`).
    hold_removals: bool = Field(default=False, strict=True)

    @model_validator(mode="after")
    def _switch_members_come_with_switch(self) -> InterruptResponse:
        """Refuse a `switch` missing one of its three members, and any other
        decision carrying one or a `unit`, save an `approve`'s `plan_revision`."""
        members = {
            "choice_id": self.choice_id,
            "option_id": self.option_id,
            "plan_revision": self.plan_revision,
        }
        if self.decision is InterruptDecision.SWITCH:
            missing = [name for name, value in members.items() if value is None]
            if missing:
                raise ValueError(f"decision 'switch' requires {', '.join(missing)}")
            return self
        members["unit"] = self.unit
        if self.decision is InterruptDecision.APPROVE:
            del members["plan_revision"]
        stated = [name for name, value in members.items() if value is not None]
        if stated:
            raise ValueError(f"decision {self.decision.value!r} does not take {', '.join(stated)}")
        return self


class MutationOp(StrEnum):
    ADD = "add"
    REORDER = "reorder"
    REMOVE = "remove"
    PIN = "pin"
    UNPIN = "unpin"
    SET_LAYOUT_HINTS = "set_layout_hints"
    SET_CARD_META = "set_card_meta"


class AddOp(_WireModel):
    """Append a block for a component this conversation already streamed
    (delta 11); the server rebuilds revision/type/title from what it sent."""

    op: Literal[MutationOp.ADD]
    component_id: str


class ReorderOp(_WireModel):
    op: Literal[MutationOp.REORDER]
    order: list[str] = Field(min_length=1)


class RemoveOp(_WireModel):
    op: Literal[MutationOp.REMOVE]
    component_id: str


class PinOp(_WireModel):
    op: Literal[MutationOp.PIN]
    component_id: str


class UnpinOp(_WireModel):
    op: Literal[MutationOp.UNPIN]
    component_id: str


class SetLayoutHintsOp(_WireModel):
    """Replaces the manifest's layout hints; null clears them."""

    op: Literal[MutationOp.SET_LAYOUT_HINTS]
    layout_hints: list[LayoutHint] | None = None


class SetCardMetaOp(_WireModel):
    """Delta 13: presentation-only card fields the platform intent cannot
    hold; harness-owned, client-rendered."""

    op: Literal[MutationOp.SET_CARD_META]
    component_id: str
    meta: CardMeta


# Discriminated on `op`, so each operation carries exactly its own fields --
# an `add` without `component_id`, or a `pin` smuggling `order`, is refused
# at the boundary.
MutationOperation = Annotated[
    AddOp | ReorderOp | RemoveOp | PinOp | UnpinOp | SetLayoutHintsOp | SetCardMetaOp,
    Field(discriminator="op"),
]


# The largest `/api/studio/composition` body the route reads (`harness.studio.routes`'s
# `_BoundedCompositionRoute`): 1 MiB. The largest request a client sends removes or
# pins blocks of one canvas, an operation per block. A `remove` or `pin` names one
# component id in about 60 bytes of JSON, so the cap holds about 17,000 of them.
MAX_COMPOSITION_REQUEST_BYTES = 1_048_576


class CompositionMutation(_WireModel):
    """POST /api/studio/composition -- Pin to Canvas, Reorder, Remove.
    Returns the new manifest. Removing a block does not delete the component.

    `conversation_id` is a delta-5 addition to the composition's own
    `composition_id`: every studio request names its conversation
    so the server can locate its session without a composition index.
    A stale `expected_revision` is refused with `edit_conflict` and nothing
    applies.
    """

    kind: Literal["composition.mutate"]
    schema_version: Literal[1]
    conversation_id: str
    # Optional (delta 11): omitted targets the conversation's current
    # composition -- and, for `add` ops, bootstraps an empty one when the
    # conversation has no canvas yet (auto_add=false's first component).
    composition_id: str | None = None
    operations: list[MutationOperation] = Field(min_length=1)
    expected_revision: int | None = Field(default=None, ge=1)


# The largest `/api/studio/cancel` and `/api/studio/resume` bodies the routes read
# (`harness.studio.routes`'s `_BoundedCancelRoute` and `_BoundedResumeRoute`): 4 KiB. Each
# request is its kind, its schema version, a conversation id and a turn index,
# optional on a cancel, about 100 bytes.
MAX_CANCEL_REQUEST_BYTES = 4_096
MAX_RESUME_REQUEST_BYTES = 4_096

# The largest turn index a `turn.cancel` may name: Postgres's `int`, which the
# store compares it with (`harness.studio.store.store.StudioStore.request_cancel`).
MAX_TURN_INDEX = 2**31 - 1


class CancelRequest(_WireModel):
    """POST /api/studio/cancel -- abort the conversation's in-flight
    segment (the Stop button). Idempotent: cancelling an idle conversation
    answers 204 and leaves it as it was, as does a Stop naming the latest
    turn once it has closed. The aborted stream, if still open, ends with a
    stream-fatal `error` frame ("cancelled").

    `turn_index`, when given, is the turn the Stop is for: the index the
    stream's `x-dfo-turn-index` header named. When the conversation's latest
    turn is another, the route answers 200 with a `CancelSkipped` and the
    conversation stays as it was. Without it, the Stop is for whatever turn
    the conversation runs."""

    kind: Literal["turn.cancel"]
    schema_version: Literal[1]
    conversation_id: str
    turn_index: int | None = Field(default=None, ge=1, le=MAX_TURN_INDEX)


class CancelSkipped(_WireModel):
    """POST /api/studio/cancel's 200 answer to a Stop whose `turn_index` is
    not the conversation's latest turn, which leaves the conversation as it
    was. `code` is `turn_moved`, and `turn_index` is the conversation's
    latest turn, 0 before its first."""

    code: Literal["turn_moved"]
    turn_index: int = Field(ge=0)


class ResumeRequest(_WireModel):
    """POST /api/studio/resume -- carry on the conversation's open turn
    `turn_index` when it is running and no segment holds it: one whose
    client left while it ran. The response is a NEW SSE stream continuing
    the turn from where it stopped."""

    kind: Literal["turn.resume"]
    schema_version: Literal[1]
    conversation_id: str
    turn_index: int = Field(ge=1)
    # Whether the stream holds a removal's canvas update (`TurnRequest`).
    hold_removals: bool = Field(default=False, strict=True)


StudioRequest = Annotated[
    TurnRequest | InterruptResponse | CompositionMutation | CancelRequest | ResumeRequest,
    Field(discriminator="kind"),
]

STUDIO_REQUEST_ADAPTER: TypeAdapter[StudioRequest] = TypeAdapter(StudioRequest)


# ---------------------------------------------------------------------------
# Frames -- discriminated on `event`
# ---------------------------------------------------------------------------


class MessageDelta(_WireModel):
    """Append to the streaming assistant message."""

    event: Literal["message.delta"]
    seq: int = Field(ge=0)
    text: str


class MessageComplete(_WireModel):
    """Final text for the turn's message."""

    event: Literal["message.complete"]
    seq: int = Field(ge=0)
    text: str


class PlanStep(_WireModel):
    """A human label -- the executable tool calls stay server-side."""

    id: str
    label: str
    description: str | None = None
    # Delta 17: the tool arguments backing this step, for a client that wants
    # to show more than the label. Optional; a step without it renders as it
    # did before v1.2.
    args: dict[str, Any] | None = None
    # Delta 22 (v1.7): true on the one step whose result answers the user's
    # question; at most one step of a plan carries it.
    gives_answer: bool | None = None


class DecisionResolvedBy(StrEnum):
    DEFAULT = "default"
    USER = "user"


class PlanDecisionOption(_WireModel):
    """One option of a switchable choice on the plan card: `reason` says, in a
    reader's words, why a partial or unavailable option is limited, and
    `years` are the years a partial option covers. A planner decision's
    options are all available, with neither."""

    option_id: str
    label: str
    status: Literal["available", "partial", "unavailable"]
    reason: str | None = None
    years: list[tuple[int, int]] | None = None


# What a plan decision settles, where the harness knows it: the unit (a unit
# question's row, or a decision fixing the unit or its price basis), the years
# (`window`, the word `apply_change` and `card_change` use), the places, a
# scope choice's axis, or how pinned sources' flows are counted.
type DecisionKind = Literal[
    "unit", "window", "places", "sector", "region", "measure_basis", "provider", "count"
]


class PlanDecision(_WireModel):
    """One choice made on the user's behalf, with its alternatives and a
    one-line reason -- what makes the plan reviewable.

    A decision the user can switch carries its row's id (`choice_id`), its
    active option (`active_option_id`) and every option (`options`), all
    three together. A decision stating how Search counted a source has
    `choice_id` `"<requirement id>:<axis>"` (`harness.plan_display.
    choice_id`), the same on every plan of the conversation that shows the
    choice, switches included. A planner decision that settles requirement
    fields (`harness.plan_display.switchable_decision`) has `choice_id`
    `"decision/<slot>"` and option ids derived from each option's label
    (`harness.plan_display.decision_option_id`), the same on every plan
    that offers that label. The decision stating how pinned sources' flows
    are counted has `choice_id` `"<requirement id>:count"`
    (`harness.plan_display.count_choice_id`), one row for every source
    counted the same way, and its options' ids derived the same way.
    The decision stating the whole unit a unit question's answer holds its
    parts to has `choice_id` `"decision/user_unit_<lead part>"` and `unit`,
    the units its parts convert into with `start` the unit they are in now;
    its `options` are whole units (`harness.unit_offer.row_units`), each
    id naming its unit (`harness.unit_offer.unit_option_id`), so a client
    that renders no unit picker switches between them. A decision without
    `choice_id` cannot be switched, and only one with `choice_id` carries
    `unit`.

    `step_ids` are the ids of the plan's steps (`PlanStep.id`) the decision
    applies to: those carrying out a requirement that cites it and every
    step reading their results (`harness.plan_display.decision_steps`). A
    decision no requirement cites applies to the whole plan and names every
    step. A replan reuses step ids, so a step is named by the plan's
    `plan_version_id` and its id together.

    `kind` says what the decision settles (`DecisionKind`), so a client can
    tell it from a row a card shows for the same axis; absent where the
    harness does not know.
    """

    id: str
    question: str
    chosen: str
    reason: str
    resolved_by: DecisionResolvedBy
    alternatives: list[str] | None = None
    choice_id: str | None = None
    active_option_id: str | None = None
    options: list[PlanDecisionOption] | None = None
    unit: UnitOffer | None = None
    step_ids: list[str] | None = None
    kind: DecisionKind | None = None

    @model_validator(mode="after")
    def _scope_members_come_together(self) -> PlanDecision:
        """Refuse a scope choice missing one of its three members, a `unit`
        on a decision without them, or an active option not among the options."""
        members = (self.choice_id, self.active_option_id, self.options)
        if all(member is None for member in members):
            if self.unit is not None:
                raise ValueError("unit is set only with choice_id")
            return self
        if any(member is None for member in members):
            raise ValueError("choice_id, active_option_id and options are set together")
        assert self.options is not None
        if self.active_option_id not in {option.option_id for option in self.options}:
            raise ValueError(f"active option {self.active_option_id!r} is not among the options")
        return self


class PlanAction(StrEnum):
    APPROVE = "approve"
    AMEND = "amend"
    REJECT = "reject"
    # Listed only when some decision has a `choice_id` with an option other
    # than its active one that is available or partial: a scope choice or a
    # planner decision.
    SWITCH = "switch"


class PlanMoved(_WireModel):
    """A scope choice a switch moved besides the one the user switched:
    the option it held (`from_label`), the one it holds now (`to_label`)
    and why, as a sentence."""

    choice_id: str
    from_label: str
    to_label: str
    reason: str


class PlanRequirement(_WireModel):
    """One piece of evidence the plan needs, in words -- `sentence` is
    composed by `harness.plan_display`, never assembled client-side, so the
    plan card and the model's own narration say the same thing."""

    id: str
    kind: str  # "dataset" | "aggregate" | "growth" | ...
    sentence: str
    decision_ids: list[str] = []


class PlanOperation(_WireModel):
    """One computed step of the plan, in words."""

    id: str
    kind: str
    sentence: str
    requirement_id: str | None = None


class PlanAsk(_WireModel):
    """One output the user asked for and how the plan accounts for it:
    `answered_by` names the `PlanStep` ids whose results answer it, and
    `declined` says in words why the plan does not compute it, the user's
    amendment having removed it included. An ask answered in part carries
    both, with `not_computed` naming the part declined in the user's
    words."""

    ask: str
    answered_by: list[str] = []
    declined: str | None = None
    not_computed: str | None = None


class PlanSwitchFailed(_WireModel):
    """A switch that did not apply: `choice_id` and `option_id` name the
    option the user picked, `code` is the refusal's code, `reason` says,
    in a reader's words, why it failed, and `retryable` whether the same
    switch can succeed if asked again. A switch the user stopped carries
    `code` `switch_cancelled` and `retryable` true (delta 23)."""

    choice_id: str
    option_id: str
    code: str
    reason: str
    retryable: bool = False


class PlanProposed(_WireModel):
    """The plan awaiting approval. The run is genuinely paused: nothing is
    computed until an interrupt.response arrives (the plan's data may
    already be loading), and this frame is terminal for its SSE response
    (delta 1 -- resume arrives as a new stream from POST
    /api/studio/interrupt)."""

    event: Literal["plan.proposed"]
    seq: int = Field(ge=0)
    interrupt_id: str
    plan_version_id: str
    version: int = Field(ge=1)
    title: str
    steps: list[PlanStep]
    actions: list[PlanAction]
    decisions: list[PlanDecision] | None = None
    # Delta 17 (v1.2): additive only -- `steps` and `version` keep their
    # existing shape. `revision` is the plan's approval key, a string
    # distinct from the integer `version`; `requirements` and `operations`
    # are the evidence requirements and computed steps behind the plan.
    revision: str | None = None
    requirements: list[PlanRequirement] | None = None
    operations: list[PlanOperation] | None = None
    # Delta 20 (v1.5): the outputs the user asked for, in the order the
    # brief lists them; absent when the plan was given none.
    asks: list[PlanAsk] | None = None
    # On the plan a switch offers: each other scope choice the switch moved.
    moved: list[PlanMoved] | None = None
    # Delta 22 (v1.7): one plain sentence saying what is counted, for whom,
    # when and from which source; `switch_failed` is set on the plan
    # re-offered after a switch that did not apply.
    summary: str | None = None
    switch_failed: PlanSwitchFailed | None = None
    # Delta 23 (v1.8): the plan's decisions that qualify the answer, one
    # reader sentence each, which `plan.approved` carries once it is approved.
    caveats: list[str] = []
    # True on a plan card that starts a new plan after an earlier plan in the
    # same turn (a second `plan` call). Left out of a dump while unset or false,
    # and left out of a stored pending card (`harness.turn.conversation.state`), so a stored
    # card reads as before.
    new_plan: bool | None = Field(default=None, exclude_if=lambda new_plan: not new_plan)


class PlanRevisionStaleError(ToolError):
    """The 409 `plan_revision_stale` body of POST /api/studio/interrupt: a
    ToolError plus `current_plan`, the `plan.proposed` frame the stream sent
    for the plan now awaiting an answer, exactly as sent (its `seq`
    included). The client replaces the card the user answered with it.
    Absent only for a pause stored before cards were kept."""

    current_plan: PlanProposed | None = None


class PlanVersioned(_WireModel):
    """A new plan version replaces the card `supersedes` names. Re-render the
    plan card from the fresh plan.proposed that follows.

    An amendment raises `version`. A plan drafted again because the one
    awaiting approval could not be read carries `version` 1, which can be
    lower than the version it supersedes.
    """

    event: Literal["plan.versioned"]
    seq: int = Field(ge=0)
    plan_version_id: str
    version: int = Field(ge=1)
    supersedes: str
    changed: list[str] | None = None


class PlanApprovedStep(_WireModel):
    """One step of the approved plan: its id (`PlanStep.id`, the
    `plan_step_id` its `activity.step` lines carry), its label, and whether
    its result answers the user's question. A replan reuses step ids, so a
    step is named by the plan's `plan_version_id` and its `id` together."""

    # A `plan.approved` stored before steps carried ids has none.
    id: str | None = None
    label: str
    gives_answer: bool | None = None


class PlanApprovedChoice(_WireModel):
    """One choice of the approved plan: its id (`choice_id`, the id the plan
    card's `PlanDecision.choice_id` carries, `"decision/<slot>"` for a
    planner decision), its short name (`question`), the option label it holds
    (`chosen`) and, when a switch of the turn changed it, the label it held
    on the card the user first switched from (`changed_from`), and the ids
    of the plan steps it applies to (`step_ids`, as `PlanDecision.step_ids`
    states them), and what it settles (`kind`, as `PlanDecision.kind`)."""

    # Delta 24 (v1.9): a `plan.approved` stored before it has no `choice_id`.
    choice_id: str
    question: str
    chosen: str
    changed_from: str | None = None
    # A `plan.approved` stored before choices named their steps has none.
    step_ids: list[str] | None = None
    # As `PlanDecision.kind`; absent from a `plan.approved` stored before it.
    kind: DecisionKind | None = None


class PlanApproved(_WireModel):
    """The plan the user approved. Emitted once, on the approve answer to
    POST /api/studio/interrupt, before the first frame of the resumed run
    (delta 22). The client attaches it to the message that stream
    produces. `caveats` are the plan's decisions that qualify the answer,
    such as a share whose two sides count different providers, each one
    sentence for a reader, as the approved card stated them (delta 23)."""

    event: Literal["plan.approved"]
    seq: int = Field(ge=0)
    plan_version_id: str
    version: int = Field(ge=1)
    revision: str | None = None
    title: str
    summary: str | None = None
    steps: list[PlanApprovedStep]
    choices: list[PlanApprovedChoice]
    caveats: list[str] = []


class StepStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETE = "complete"
    FAILED = "failed"
    SKIPPED = "skipped"


class StepProduced(_WireModel):
    component_id: str
    revision: int = Field(ge=1)


class StepProgress(_WireModel):
    completed: int = Field(ge=0)
    total: int = Field(ge=1)


class ComingCard(_WireModel):
    """A card a running step may draw, for the page to hold a place for:
    `placeholder_id`, `"<step_id>.<entry>"` with the entry's index in the
    call's `charts`, which the card's `created_from.placeholder_id` names
    when it lands; the card's `type`, which is the type that lands; and its
    `title` as the call asked it, which the card's own can extend (with the
    period `make_charts` adds, for one)."""

    placeholder_id: str = Field(min_length=1)
    type: Literal["line_chart", "bar_chart", "stat_card", "table"]
    title: str


class ActivityStep(_WireModel):
    """One execution step -- the only progress channel (Activity tab and the
    "2/3 complete" line). A step-scoped failure surfaces here as
    `status: "failed"`, with a `detail` of one sentence for the user: the
    one `harness.sentences` has for the failure's code. The refusal's own
    text is written for the agent and stays in the trace. The run continues
    where the graph allows (delta 4); a stream-fatal problem is an `error`
    frame instead, whose `detail` is such a sentence too. When a later try
    of the same step succeeds in the turn, a `complete` frame on the failed
    step's `step_id` settles it."""

    event: Literal["activity.step"]
    seq: int = Field(ge=0)
    step_id: str
    label: str
    status: StepStatus
    detail: str | None = None
    tool: str | None = None
    duration_ms: int | None = None
    produced: StepProduced | None = None
    progress: StepProgress | None = None
    # On a `make_charts` line's running frame only: the cards the call may
    # draw, one per chart it asks for up to the most one call draws
    # (`harness.cards.charts.binding.MAX_CHARTS_PER_CALL`), in its order
    # (`ComingCard`). A placeholder ends when a card names it, when this line
    # closes, or when the stream ends.
    coming: list[ComingCard] | None = Field(default=None, min_length=1)
    # The plan this line runs a step of and that step (`PlanStep.id`), both
    # or neither; absent on a line outside a plan. A replan reuses step ids,
    # so a step is named by the two together.
    plan_version_id: str | None = None
    plan_step_id: str | None = None


class CreatedFrom(_WireModel):
    """The step and message that produced this card, for Activity-trace
    linking and "Ask follow up".

    `plan_version_id` and `plan_step_id` name the plan and the plan step
    (`PlanStep.id`) whose result the card draws, both or neither: a card
    drawn from a frame no plan step produced names no plan. A replan reuses
    step ids, so a step is named by the two together. A card that takes
    another's slot (`ComponentCreated.replaces`) keeps the plan of the card
    it replaced.

    `placeholder_id` names the `ComingCard` of the running `make_charts`
    line this card fills, absent on a card no such line announced."""

    step_id: str
    message_seq: int | None = Field(default=None, ge=0)
    plan_version_id: str | None = None
    plan_step_id: str | None = None
    placeholder_id: str | None = Field(default=None, min_length=1)


class PlanLink(TypedDict):
    """The plan and plan step a card's frame came from, as `CreatedFrom`
    names them; stored with the card's entry and in the turn's map of plan
    frames (`harness.studio_state`)."""

    plan_version_id: str
    plan_step_id: str


class ComponentCreated(_WireModel):
    """A component was created. `payload` is the platform's resolved
    Presentation revision, deliberately opaque here -- pass it to the
    renderer untouched."""

    event: Literal["component.created"]
    seq: int = Field(ge=0)
    component_id: str
    revision: int = Field(ge=1)
    type: ComponentType
    catalog_version: str
    min_catalog_version: str
    payload: dict[str, Any]
    fact_summary: FactSummary
    provenance: Provenance
    created_from: CreatedFrom | None = None
    # Set only when the card reads from one convertible spec.
    unit_change: UnitChange | None = None
    # Set only when the card draws one retrieval's own frame and can change
    # its years or places.
    card_changes: CardChanges | None = None
    # The card this one took the canvas slot of (a unit change, or an Edit Card
    # rebuild): the new card holds that card's block, pin, card meta and layout
    # hint membership, and the old card leaves the canvas.
    replaces: str | None = None


# The key of an assembled `write_component` card (`harness.studio.clients.executor`) under
# which the platform's period members ride (`period_mode`, `period_start`,
# `period_end`, `latest_periods`, `period_grain`). `component_created` and `component_revised` move them into
# the frame's `fact_summary`; no stored entry, digest or model view reads the
# key, so they reach the website on the live frame alone.
STREAM_PERIOD_KEY = "stream_period"


def _frame_fact_summary(component: dict[str, Any]) -> Any:
    """`component`'s `fact_summary` with the members under `STREAM_PERIOD_KEY`
    added, or as it is when it holds none or is no mapping."""
    summary = component.get("fact_summary")
    period = component.get(STREAM_PERIOD_KEY)
    if isinstance(summary, dict) and isinstance(period, dict):
        return {**summary, **period}
    return summary


def component_created(
    component: dict[str, Any],
    *,
    step_id: str,
    plan: PlanLink | None = None,
    placeholder_id: str | None = None,
) -> ComponentCreated:
    """The `component.created` frame for `component` (a `write_component`
    result's own `component` member), with `seq` 0 until the caller stamps it.
    `step_id` is the step that produced it, `plan` the plan step its frame
    came from and `placeholder_id` the `ComingCard` it fills, unless the
    component names its own `created_from`. The members under
    `STREAM_PERIOD_KEY` move into the frame's `fact_summary`.

    Raises:
        ValidationError: `component` does not satisfy the contract above.
    """
    return ComponentCreated.model_validate(
        {
            **{key: value for key, value in component.items() if key != STREAM_PERIOD_KEY},
            "fact_summary": _frame_fact_summary(component),
            "event": "component.created",
            "seq": 0,
            "created_from": component.get("created_from")
            or {
                "step_id": step_id,
                **(plan or {}),
                **({"placeholder_id": placeholder_id} if placeholder_id else {}),
            },
        }
    )


def component_fault(component: dict[str, Any]) -> ValidationError | None:
    """The `ValidationError` that keeps `component` from satisfying the
    `component.created` wire contract above, the full model, or `None` when it
    satisfies it. `stored_card_fault` calls this for a create, and
    `harness.mcp_client` refuses a write whose card it names;
    `harness.studio_translate`'s `_record_frames` builds the same frame again
    at drain time.

    `event`, `seq` and `created_from` are not the writer's to give, and the
    real `created_from` (the step that produced the component) is only known
    at drain time, so a stand-in step fills it here (`component_created`).
    """
    try:
        component_created(component, step_id="_")
    except ValidationError as fault:
        return fault
    return None


def log_unreadable_card(
    log: logging.Logger,
    component: dict[str, Any],
    fault: ValidationError,
    *,
    where: str,
    frame: str | None = None,
) -> None:
    """Log, at ERROR, a stored card that fails the component contract. The
    platform stored it, so nothing refused the write, and the harness cannot read
    what was stored. `log` is the caller's logger. The log names the card,
    `where` it was met and each faulty member, and leaves `input` out so
    payload values stay out."""
    log.error(
        "%s: stored card %s revision %s%s fails the component contract: %s",
        where,
        component.get("component_id"),
        component.get("revision"),
        f" (frame {frame})" if frame else "",
        [(error["loc"], error["type"]) for error in fault.errors(include_input=False)],
    )


class ComponentRevised(_WireModel):
    """Same component_id, incremented revision. `payload` may be omitted when
    only presentation fields changed -- apply `changed` against the revision
    you hold.

    `card_changes` is set on a revise in place through Edit Card: the years
    and places the revised card offers, in `component.created`'s shape, or
    `null` when it offers neither, including a revised card that cannot be
    read as one that offers changes. It is absent on other revises. The
    frame carries no `unit_change`, since a revise keeps the card's spec, its
    sum and the Search block its unit offer reads."""

    event: Literal["component.revised"]
    seq: int = Field(ge=0)
    component_id: str
    revision: int = Field(ge=2)
    changed: list[str] = Field(min_length=1)
    fact_summary: FactSummary
    payload: dict[str, Any] | None = None
    card_changes: CardChanges | None = None

    @model_serializer(mode="wrap")
    def _keeps_no_offers(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        # The stream drops `None` members, and a set `card_changes` of `None`
        # says the revised card offers nothing, which absence does not.
        dumped = handler(self)
        if "card_changes" in self.model_fields_set and self.card_changes is None:
            dumped["card_changes"] = None
        return dumped


def component_revised(
    component: dict[str, Any], component_id: str, patch: dict[str, Any]
) -> ComponentRevised:
    """The `component.revised` frame for a revise of `component_id` (a
    `write_component` result's own `component` member) by `patch`, with `seq`
    0 until the caller stamps it. The card needs only the members this frame
    carries. The members under `STREAM_PERIOD_KEY` move into the frame's
    `fact_summary`.

    Raises:
        ValidationError: the stored card cannot fill them.
    """
    return ComponentRevised.model_validate(
        {
            "event": "component.revised",
            "seq": 0,
            "component_id": component_id,
            "revision": component.get("revision"),
            "changed": sorted(patch),
            "fact_summary": _frame_fact_summary(component),
            "payload": component.get("payload"),
        }
    )


def stored_card_fault(
    component: dict[str, Any], *, revised_by: dict[str, Any] | None = None
) -> ValidationError | None:
    """The `ValidationError` that keeps the frame a `write_component` call
    emits from being built from `component`, or `None` when it can be. A
    create (`revised_by` is `None`) emits `component.created`
    (`component_fault`). A revise emits `component.revised`
    (`component_revised`), whose `changed` names the members of the patch
    `revised_by`. A revise the platform answered as a no-op returns the
    revision the card already held, which is `1` for a card never revised, so
    the revision is not judged here, since a no-op carries no frame.
    """
    if revised_by is None:
        return component_fault(component)
    revision = component.get("revision")
    judged = {**component, "revision": max(revision, 2)} if isinstance(revision, int) else component
    try:
        component_revised(judged, str(component.get("component_id")), revised_by)
    except ValidationError as fault:
        return fault
    return None


class CompositionUpdated(_WireModel):
    event: Literal["composition.updated"]
    seq: int = Field(ge=0)
    manifest: CompositionManifest


class ElicitationInput(StrEnum):
    SINGLE_SELECT = "single_select"
    MULTI_SELECT = "multi_select"
    TEXT = "text"
    UNIT = "unit"


class ElicitationOption(_WireModel):
    id: str
    label: str
    description: str | None = None
    # Set on at most one option of a question: the candidate the planner's
    # ask favours, when it favours one. The question's `rationale` is the
    # planner's reason.
    recommended: bool = False


class ElicitationQuestion(_WireModel):
    """One question of an elicitation. `id` is the key its answer comes back
    under; option ids are scoped to their question."""

    id: str
    question: str
    input: ElicitationInput
    options: list[ElicitationOption] | None = None
    # An open-ended answer alongside the options.
    allow_free_text: bool = False
    # A per-question "you choose". The answer is `{"kind": "skipped"}` and
    # the pause still resumes as answered.
    skippable: bool = False
    # Why the `recommended` option (if any) is recommended, as the planner
    # wrote it for the person settling the choice. `None` when no option is
    # recommended.
    rationale: str | None = None
    # The unit question's offer: set when `input` is `unit`, and only then.
    # Such a question has no `options` and takes no free text.
    unit: UnitOffer | None = None

    @model_validator(mode="after")
    def _unit_goes_with_unit_input(self) -> ElicitationQuestion:
        if (self.input is ElicitationInput.UNIT) != (self.unit is not None):
            raise ValueError("unit is set when input is unit, and only then")
        if self.unit is not None and (self.options is not None or self.allow_free_text):
            raise ValueError("a unit question has no options and no free text")
        return self


class ElicitationRequest(_WireModel):
    """One to three clarifying questions in one pause. Pauses the run
    exactly as plan.proposed does (terminal frame, delta 1); answer with
    `decision: "answer"` and `answers` keyed by question id."""

    event: Literal["elicitation.request"]
    seq: int = Field(ge=0)
    interrupt_id: str
    questions: list[ElicitationQuestion] = Field(min_length=1, max_length=3)
    # The whole pause may be dismissed with `decision: "skip"`.
    skippable: bool = False

    @model_validator(mode="after")
    def _question_ids_are_unique(self) -> ElicitationRequest:
        ids = [question.id for question in self.questions]
        if len(set(ids)) != len(ids):
            raise ValueError(f"question ids repeat: {ids}")
        return self


class SuggestionItem(_WireModel):
    """A chip that sends `prompt` as the user's next message."""

    label: str
    prompt: str


class ApplyChoiceSuggestion(_WireModel):
    """A chip that moves one choice of the answer's readings to another
    option: a click sends a `TurnRequest` with `apply_choice {choice_id,
    option_id, turn, spec_id}` and no message. A scope chip moves a scope
    choice (`choice_id` `"<spec_id>:<axis>"`). A count chip
    (`harness.turn_records.count_choice_id`, `choice_id`
    `"<spec_id>:count"`) switches the part to another count Search offered,
    whose spec_id is `option_id`. `label` is the option's label, such as
    "health, CRS 120 alone" on the sector axis, "including imputed
    multilateral" on the provider axis or "net disbursements" for another
    count, after the part's name (`harness.turn_records.part_name`) and a
    colon when the answer's chips span several parts. The client builds the
    chip's action text from it. `turn` is the conversation turn whose answer
    offers the chip, counted from 1, and `spec_id` the reading the chip
    switches."""

    kind: Literal["apply_choice"]
    label: str
    choice_id: str
    option_id: str
    turn: int
    spec_id: str


class Suggestions(_WireModel):
    """Follow-up chips. First, one `SuggestionItem` asking for the projected
    years a card the turn drew left out, where one left any out
    (`harness.turn_records.projection_chip`). Then, for readings the answer
    used with scope choices or other counts, one `ApplyChoiceSuggestion` per
    other option or count Search can serve
    (`harness.turn_records.scope_chips`). Empty when there are neither."""

    event: Literal["suggestions"]
    seq: int = Field(ge=0)
    items: list[SuggestionItem | ApplyChoiceSuggestion]


class ErrorFrame(_WireModel):
    """Stream-fatal (delta 4): `done` does not follow this frame. A
    recoverable, step-scoped failure is an activity.step with
    `status: "failed"` instead."""

    event: Literal["error"]
    seq: int = Field(ge=0)
    error: ToolError


class Done(_WireModel):
    """Turn complete. `composition` is the conversation's current manifest,
    absent when the conversation has no canvas yet. Emitted exactly once per
    turn, on the segment that finishes it -- an interrupted segment ends
    with its pausing frame instead.

    `new_question` is set when the user's `amend` text on a plan card asked
    a different question: the turn ends with the plan set aside unapproved,
    and the client sends the text as the conversation's next
    `turn.request`."""

    event: Literal["done"]
    seq: int = Field(ge=0)
    trace_id: str
    composition: CompositionManifest | None = None
    new_question: str | None = None


StudioFrame = Annotated[
    MessageDelta
    | MessageComplete
    | PlanProposed
    | PlanVersioned
    | PlanApproved
    | ActivityStep
    | ComponentCreated
    | ComponentRevised
    | CompositionUpdated
    | ElicitationRequest
    | Suggestions
    | ErrorFrame
    | Done,
    Field(discriminator="event"),
]

STUDIO_FRAME_ADAPTER: TypeAdapter[StudioFrame] = TypeAdapter(StudioFrame)


# ---------------------------------------------------------------------------
# The conversation-state read -- GET /api/studio/state
# ---------------------------------------------------------------------------


class TurnStatusName(StrEnum):
    """Where a turn stands. `running` and `paused` are open. The rest are
    closed."""

    RUNNING = "running"
    PAUSED = "paused"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"
    ABANDONED = "abandoned"


class TurnState(_WireModel):
    """The conversation's latest turn. `user_message` is what the user asked
    it, as `ClosedTurn.user_message` words it. `lease_live` says a segment
    holds the turn now, on some instance; `retry_after_seconds` is then the
    most the lease has left, and is absent otherwise. A `running` turn with
    no live lease is carried on by `POST /api/studio/resume`. `approved`
    holds the `plan.approved` frame of each plan the open turn approved,
    one per plan revision, each with the `seq` it was first sent with. It
    is absent when the open turn approved none, and on a closed turn, whose
    `ClosedTurn.approved` holds them."""

    index: int = Field(ge=1)
    status: TurnStatusName
    trace_id: str
    user_message: str
    approved: list[PlanApproved] | None = None
    card_change: CardChangeMark | None = None
    lease_live: bool
    retry_after_seconds: int | None = Field(default=None, ge=0)


class StoredCard(_WireModel):
    """A card a closed turn made or changed, as the conversation stores it:
    its type, title, revision and the `fact_summary` its
    `component.created` or `component.revised` frame carried. The stored
    card holds no `payload` or `provenance`. The component id reads the
    resolved revision from the presentation platform.

    `unit_change`, `card_changes` and `replaces` have `ComponentCreated`'s
    names and shapes. `unit_change` and `card_changes` are the card's offers
    now, as `apply_unit` and `apply_change` read them from what the
    conversation keeps with the card, set while the card is on the canvas.
    `replaces` names the card whose canvas slot this one took, on the closed
    turn that swapped it in. A card an earlier release stored carries no
    `replaces`.

    `plan_version_id` and `plan_step_id` are the plan and plan step its
    `component.created` named in `created_from` (`CreatedFrom`), both or
    neither, so a page that missed the stream links the card to the turn's
    approved plan."""

    component_id: str
    type: str
    title: str
    revision: int = Field(ge=1)
    fact_summary: FactSummary | None = None
    unit_change: UnitChange | None = None
    card_changes: CardChanges | None = None
    replaces: str | None = None
    plan_version_id: str | None = None
    plan_step_id: str | None = None


class CardChangeMark(_WireModel):
    """On a state read's turn, a turn that changed a card in place
    (`apply_unit` or `apply_change`): the card the request named
    (`component_id`, the one the change replaced), what changed (`kind`), and
    for a change of places the role (`role`)."""

    component_id: str
    kind: Literal["unit", "window", "places"]
    role: str | None = None


class ClosedTurn(_WireModel):
    """One closed turn: the user's message as the turn recorded it (an
    amendment or an answer adds a `(then: ...)` line), the reply the turn
    closed on (empty when it closed with none), the ids of the cards it
    made or changed with each one's stored card (`cards`, in the same order,
    leaving out an id the conversation holds no card for), the
    `plan.approved` frame of each plan the turn approved, one per plan
    revision (`approved`, absent when it approved none), and the code it closed on when it did not end
    cleanly. `new_question` is set on a turn the user ended by typing a
    different question on its plan card (`Done.new_question`): the client
    sends it as the next turn when it holds no later one."""

    turn_index: int = Field(ge=1)
    user_message: str
    reply: str
    component_ids: list[str]
    cards: list[StoredCard] = Field(default_factory=list)
    approved: list[PlanApproved] | None = None
    error: str | None = None
    new_question: str | None = None
    card_change: CardChangeMark | None = None


class PendingPause(_WireModel):
    """The open pause of a paused turn: the `interrupt_id` an
    `interrupt.response` answers, its kind, and the frames the pause was sent
    as, in order, its `plan.proposed` or `elicitation.request` last. Each
    frame keeps the `seq` it went out with. A pause stored before its
    frames were kept reads as a `running` turn with no pause, which
    `POST /api/studio/resume` sends again."""

    interrupt_id: str
    kind: Literal["plan", "elicitation"]
    frames: list[StudioFrame]


class ConversationRead(_WireModel):
    """GET /api/studio/state -- the conversation as stored. `turn` is absent
    before the first turn. `closed_since` lists the closed turns after the
    request's `since`, oldest first, at most `MAX_CLOSED_SINCE`, and
    `closed_total` is how many closed turns the conversation holds, the
    index of its last: a client reads again with `since` set to the last
    turn it got until it holds `closed_total`. `pause` is the open pause
    when the turn is paused, and absent otherwise. `manifest` is the
    canvas, absent when the conversation has none."""

    conversation_id: str
    turn: TurnState | None = None
    closed_since: list[ClosedTurn]
    closed_total: int = Field(ge=0)
    pause: PendingPause | None = None
    manifest: CompositionManifest | None = None


# The most closed turns one state read returns. A client that needs more
# reads again from the last one it got, up to `ConversationRead.closed_total`.
# Each closed turn carries its cards, so the cap bounds the body.
MAX_CLOSED_SINCE = 3

# The response header on every Studio stream (`/turn`, `/interrupt`,
# `/resume`) naming the index of the turn the stream carries, the
# `turn.index` a state read reports for it.
TURN_INDEX_HEADER = "x-dfo-turn-index"
