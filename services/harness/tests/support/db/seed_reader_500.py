"""A frozen copy of the seed reader of the release before `/v2` Studio. A rollback reads stored
seeds slots with this code. Do not edit it to follow the live reader.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from enum import StrEnum
from typing import Annotated, Any, Literal, cast, get_args

from common.apis.identity_view import engine_view, identity_window, window_key
from data_mcp.definitions.edits import IdentityUnusable, caller_definition
from data_mcp.definitions.identity import IdentityMismatch
from dfo_analysis_engine.vocabulary.place_type import PartyClass
from harness.wire.base import WireModel
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    ValidationInfo,
    ValidatorFunctionWrapHandler,
    WrapValidator,
    model_validator,
)

MAX_SEED_SPEC_BYTES = 1_048_576

logger = logging.getLogger(__name__)

# The bounds on what the harness reads of a seed, which a browser sends, and of Search's answer for
# it. Both reach session state, tool results and the planner's brief, so one past a bound is refused
# whole. The Search API takes at most eight operations on a part, each phrase at most 200
# characters.
MAX_SEED_OPERATIONS = 8
MAX_OPERATION_PHRASE_CHARS = 200
# Search states no cap on a part's sentence; 2,000 is the most a whole query may have.
MAX_SEED_SENTENCE_CHARS = 2_000
MAX_SEED_ENTITIES = 1_024
MAX_SEED_TEXT_CHARS = 256
MAX_SEED_LIST_ITEMS = 64
MAX_SEED_ROLES = 16
MAX_SEED_COUNT = 10**12


def _seed_text(path: str, value: object, cap: int = MAX_SEED_TEXT_CHARS) -> None:
    if isinstance(value, str) and len(value) > cap:
        raise ValueError(f"{path} is {len(value):,} characters, past the cap of {cap:,}")


def _seed_items(path: str, value: object, cap: int = MAX_SEED_LIST_ITEMS) -> list[Any]:
    if not isinstance(value, list):
        return []
    if len(value) > cap:
        raise ValueError(f"{path} holds {len(value):,} items, past the cap of {cap:,}")
    return value


def _seed_count(path: str, value: object) -> None:
    if isinstance(value, int) and abs(value) > MAX_SEED_COUNT:
        raise ValueError(f"{path} is a number past the cap of {MAX_SEED_COUNT:,}")


def _seed_mapping(value: object) -> dict[str, Any]:
    return cast(dict[str, Any], value) if isinstance(value, dict) else {}


class SeedDefinition(WireModel):
    """A Spec's canonical definition, `{schema_version, spec_id, identity}`,
    exactly as the Search API serialises it. `identity` must hash to
    `spec_id`; data-mcp checks that before it stores the definition
    (`data_mcp.definitions.edits.caller_definition`)."""

    schema_version: Literal[1]
    spec_id: str = Field(max_length=MAX_SEED_TEXT_CHARS)
    identity: dict[str, Any]

    @model_validator(mode="after")
    def _what_the_harness_reads_is_bounded(self) -> SeedDefinition:
        at = f"definition.identity.{window_key(self.identity)}"
        window = _seed_mapping(identity_window(self.identity))
        _seed_text(f"{at}.kind", window.get("kind"))
        for key in ("start_year", "end_year"):
            year = window.get(key)
            if year is not None and (isinstance(year, bool) or not isinstance(year, int)):
                raise ValueError(f"{at}.{key} is not a year")
            _seed_count(f"{at}.{key}", year)
        roles = _seed_mapping(engine_view(self.identity).get("entities"))
        if len(roles) > MAX_SEED_ROLES:
            raise ValueError(
                f"definition.identity.entities names {len(roles):,} roles, "
                f"past the cap of {MAX_SEED_ROLES:,}"
            )
        for role in roles:
            _seed_text("definition.identity.entities", role)
        shape = _seed_mapping(engine_view(self.identity).get("shape"))
        _seed_text("definition.identity.shape.kind", shape.get("kind"))
        return self


def check_resolved_bounds(resolved: dict[str, Any]) -> None:
    """Refuse a Spec block's `resolved` with a member the harness reads past its bound. A member of
    another type than Search serves is left to its reader.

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
    (`harness.turn.slots.searches.store_search`).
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


MAX_SEED_GROUP_LABEL_CHARS = 120


MAX_SEED_PARTY_CLASSES = len(get_args(PartyClass))

MAX_SEED_GROUP_MEMBERS = 1024
MAX_SEED_GROUP_LEFT_OUT = 64

MAX_SEED_GROUP_DCID_CHARS = 1024

SeedGroupDcid = Annotated[str, Field(max_length=MAX_SEED_GROUP_DCID_CHARS)]


def _unposted(default: object) -> WrapValidator:
    """Read a set's field a resubmit does not post, or `default` with a warning, so the field and
    not the set is lost.
    """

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
    The seed's resubmit (`harness.graph.seeds.resolve_seed`) posts each set's `label`
    and its `ref` or `group_id` on its role (`harness.plan.search.groups.wire_groups`), and
    those are held as `harness.plan.search.groups.block_wire_groups` reads them, each to the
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
    the seed stands without it, as `harness.plan.search.groups` drops a nameless one. A set
    carrying a key `SeedEntityGroup` does not know refuses the seed. Every other member, the rest of `resolved`
    among them, is dropped as the block is read, so nothing
    in the harness reads it from the browser: `harness.graph`'s `seed` node
    takes it from Search's own answer for the identity (`SpecBlock`), and
    Search derives the population from the identity. A seed posted before
    Search stopped listing members, whose `resolved.stat_vars.items` names
    them, reads the same. The block is bounded at `MAX_SEED_SPEC_BYTES` as
    posted; the identity's own bound is data-mcp's
    (`data_mcp.definitions.edits.MAX_IDENTITY_BYTES`).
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
        entities = engine_view(identity).get("entities") if isinstance(identity, dict) else None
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
                # Only the fields a resubmit posts can fail a set, each to apis' bound, so Search
                # would not take this one on a resubmit. The seed stands without it.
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


MIN_TARGET_YEAR = 1000
MAX_TARGET_YEAR = 2200


class SeedOperation(WireModel):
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
        if self.target_year is not None and self.verb is not OperationVerb.FORECAST:
            raise ValueError("target_year is set only on a forecast")
        return self


class Seed(WireModel):
    """A Search result handed to Studio: what the harness takes of the Spec
    the user saw (`SeedSpec`), and the operations the question asked of it."""

    spec: SeedSpec
    operations: list[SeedOperation] = Field(default_factory=list, max_length=MAX_SEED_OPERATIONS)


@dataclass(frozen=True, slots=True)
class SeedRefusal:
    code: str
    detail: str


# The member of a seeds-slot entry that stands in for a seed that could not be taken: its
# `SeedRefusal` as `{"code", "detail"}`.
_SEED_REFUSED = "refused"


def read_seed(index: int, item: object) -> Seed | SeedRefusal:
    try:
        seed = Seed.model_validate(item)
        caller_definition(seed.spec.definition.model_dump(mode="json"))
    except ValidationError as exc:
        error = exc.errors()[0]
        where = "/".join(str(part) for part in error["loc"])
        detail = f"seed {index} cannot be used: {where + ': ' if where else ''}{error['msg']}"
        return SeedRefusal(code="seed_invalid", detail=detail)
    except IdentityMismatch as exc:
        return SeedRefusal(code="identity_mismatch", detail=str(exc))
    except IdentityUnusable as exc:
        return SeedRefusal(code="seed_invalid", detail=f"seed {index} cannot be used: {exc}")
    return seed


def slot_seed(index: int, entry: Any) -> Seed | SeedRefusal:
    refused = entry.get(_SEED_REFUSED) if isinstance(entry, dict) else None
    if isinstance(refused, dict):
        return SeedRefusal(code=refused["code"], detail=refused["detail"])
    return read_seed(index, entry)
