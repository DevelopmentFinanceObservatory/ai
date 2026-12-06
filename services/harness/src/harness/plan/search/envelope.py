"""Reads a `search` result into the sources a plan can select.

data-mcp's `search` answers with an envelope carrying one entry in `parts` per
part asked, and each part's own `status` says what it found: one reading
(`definite`), several (`candidates`), none (`no_data`), or an ask it cannot
serve (`unsupported`). Discovery asks one part per call, so
`outcome_from_envelope` reads that one part into a `DiscoveryOutcome`, and each
spec block it carries into a `SelectedSource`, the record a `RetrieveOperation`
is compiled against and a workflow keeps.

The envelope is untrusted input from another service. A block that does not
carry what a source needs raises `ValueError`, for the caller to report. What
it merely leaves out -- `has_data`, a `definition.identity`, a series window
-- is read as unknown (`None`), never as fine: data-mcp's own digest reads
those fields with no default, and an optimistic default here would disagree
with the producer.
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Iterable, Mapping, Sequence
from enum import StrEnum
from typing import Any, NamedTuple, cast

from common.canonical import canonical_digest
from dfo_analysis_engine.place_type import FLOW_ROLE_COLUMNS, IDENTITY_KEY_AXES, PartyClass
from pydantic import JsonValue, TypeAdapter

from harness.plan.terms.parties import Party, flow_side, role_party
from harness.plan.terms.records import (
    AmbiguousEntityReading,
    AmbiguousSourceReading,
    EntityCandidate,
    EntityKey,
    Period,
    ResolvedSourceMention,
    StatVarReading,
    StrictModel,
)
from harness.plan.terms.workflow import (
    BoundEntity,
    ElectedMeasure,
    MeasureAlternative,
    OpenAxis,
    OpenEntityAxis,
    ReadingSetBy,
    ResolvedEntity,
    ResolvedGroup,
    SelectedSource,
)

logger = logging.getLogger(__name__)

# The `coverage.kind` under which `search` reports a real series window.
EXACT_COVERAGE = "exact"

# The `resolved.facets.provenance.account` of a table of the flows a provider
# reports, as the OECD and ONE aid tables are.
PROVIDER_ACCOUNT = "provider"

# The `shape.kind` of an identity that describes its StatVars by schema and
# slot bindings, where a pinned one names them.
DESCRIBED_SHAPE_KIND = "statvar_schema"


class DiscoveryStatus(StrEnum):
    """What a `search` call found, in the envelope's own terms."""

    DEFINITE = "definite"
    CANDIDATES = "candidates"
    NO_DATA = "no_data"
    UNSUPPORTED = "unsupported"


# The code a warning that states none carries, on the wire and in every record
# of what search said.
UNSPECIFIED_WARNING_CODE = "unspecified"


def warning_code(warning: Mapping[Any, object]) -> str:
    """The `code` of a search `warning`, `UNSPECIFIED_WARNING_CODE` when it states none.

    The one place a warning's code is read, so a warning the digest puts on
    the wire, a stored reading keeps, and a pin is judged on carries the same
    code.
    """
    return str(warning.get("code") or UNSPECIFIED_WARNING_CODE)


class PartWarning(StrictModel):
    """One warning `search` attached to its answer.

    `code` and `severity` are plain strings, not closed sets: they come from
    another service, and an unknown value must not fail the whole envelope.
    `spec_id` is set when the warning speaks about one spec block.
    """

    code: str
    severity: str
    message: str
    spec_id: str | None = None


# The `no_data` reasons (`NoDataReason` in apis' `search.models.vocab`)
# that refuse a `source_code` itself, whatever dataset is pinned to the
# requirement stating it.
SOURCE_CODE_REFUSALS = frozenset(
    {"source_code_shares_variable", "source_code_not_held", "source_code_ambiguous"}
)


class DiscoveryOutcome(StrictModel):
    """One `search` call's answer: its status, the sources it names, and why.

    `sources` holds one entry per spec block the part carries: the single
    reading of a `definite` answer, every candidate of a `candidates` one,
    and the nearest real series a `no_data` answer offers instead. `detail`
    is the envelope's own explanation for `no_data` and `unsupported`. `reason`
    is `no_data`'s own closed reason code (`NoDataReason` in apis'
    `search.models.vocab`, e.g. `"no_observations"`), kept as a plain string
    rather than a closed set of our own: the vocabulary belongs to another
    service, and a value it does not yet recognise is still data to carry,
    not a reason to fail the whole envelope. `None` for every status but
    `no_data`. `warnings` are the envelope's request-level
    `diagnostics.warnings` followed by the part's own -- the one upstream
    signal that a role or time phrase was dropped from the search. Discovery
    sends one part per call, so a request-level warning bears on it.
    `ambiguous_sources` and `ambiguous_entities` are a `no_data` answer's
    choices between source references and between graph nodes. `blocks`
    holds the spec block each of `sources` is read from, in the same order,
    with the part's bound refs and source mentions under `_bound_refs` and
    `_resolved_sources`, so `source_from_spec_block` reads each back as the
    source it gave.
    """

    status: DiscoveryStatus
    sources: tuple[SelectedSource, ...] = ()
    blocks: tuple[dict[str, Any], ...] = ()
    detail: str | None = None
    reason: str | None = None
    warnings: tuple[PartWarning, ...] = ()
    ambiguous_sources: tuple[AmbiguousSourceReading, ...] = ()
    ambiguous_entities: tuple[AmbiguousEntityReading, ...] = ()


def resolved_source_mentions(part: Mapping[str, object]) -> tuple[ResolvedSourceMention, ...]:
    """The source constraints a part applied, excluding explicitly dropped wording."""
    dropped = [
        str(warning.get("message") or "").casefold()
        for warning in _sequence(part.get("warnings"))
        if warning.get("code") == "query_qualifier_dropped"
    ]
    mentions = (
        ResolvedSourceMention.model_validate(mention)
        for mention in _sequence(_mapping(part.get("restatement")).get("sources"))
    )
    return tuple(
        mention
        for mention in mentions
        if not any((mention.text or mention.ref or "").casefold() in message for message in dropped)
    )


def source_constraint_matches(
    mentions: Sequence[ResolvedSourceMention], *, text: str, ref: str | None, exclude: bool
) -> bool:
    """Whether Search confirmed this wording, polarity and optional chosen reference."""
    return any(
        " ".join((mention.text or "").casefold().split()) == " ".join(text.casefold().split())
        and (mention.polarity == "exclude") == exclude
        and (ref is None or mention.ref == ref)
        for mention in mentions
    )


def bound_refs(part: Mapping[str, object]) -> tuple[BoundEntity, ...]:
    """The refs Search bound for each entity row of `part`, one `BoundEntity` per row, in row order.

    Search states one `entity_refs` entry per `restatement.entities` row,
    at the row's position: the row's text and the refs it finally bound.
    "G7" binds `GroupOfSeven`, whatever label Search gives the set. Each
    entry is kept with its row's identity (`dcid`, else `name`, else
    `text`) and `role_text`, so two rows written "Congo" pinned to
    `country/COD` and to `country/COG` stay two entities. A row bound to
    nothing, being ambiguous, not held or not found, states no refs and is
    left out, and so is every row of a part whose `entity_refs` does not
    hold one entry per row, as a Search that predates the field or states
    one entry per text answers. Such a name is matched by label or through
    the graph's resolve door.
    """
    rows = _sequence(_mapping(part.get("restatement")).get("entities"))
    entries = _sequence(part.get("entity_refs"))
    if len(entries) != len(rows):
        return ()
    bound: list[BoundEntity] = []
    for row, entry in zip(rows, entries, strict=True):
        text, refs = _text(row.get("text")), _strings(entry.get("refs"))
        if text is None or not refs:
            continue
        identity = _text(row.get("dcid")) or _text(row.get("name")) or text
        bound.append(
            BoundEntity(
                identity=identity,
                text=text,
                role=_text(row.get("role_text")),
                refs=tuple(dict.fromkeys(refs)),
            )
        )
    return tuple(bound)


def outcome_from_envelope(
    envelope: Mapping[str, object], *, entities: Sequence[EntityKey] = ()
) -> DiscoveryOutcome:
    """Read a single-part `search` envelope into a `DiscoveryOutcome`.

    `entities` keys the entity rows the part was sent with, in row order. A
    `no_data` answer's `ambiguous_entities` names each reading's entity by
    them.

    Raises:
        ValueError: If the envelope does not carry exactly one part, the part's
            status is not one `search` documents, a `definite` part names no
            spec, a spec block it carries is not usable as a source, or an
            ambiguous group of a `no_data` part is malformed or pins no row of
            `entities`.
    """
    parts = _sequence(envelope.get("parts"))
    if len(parts) != 1:
        raise ValueError(f"search answered {len(parts)} parts; discovery asks one part per call")
    part = parts[0]
    raw_status = part.get("status")
    try:
        status = DiscoveryStatus(str(raw_status))
    except ValueError as exc:
        raise ValueError(f"search answered with an unrecognised status {raw_status!r}") from exc
    warnings = _warnings(envelope, part)
    constraints = {
        "_bound_refs": [row.model_dump(mode="json") for row in bound_refs(part)],
        "_resolved_sources": [
            mention.model_dump(mode="json") for mention in resolved_source_mentions(part)
        ],
    }

    def constrained(specs: Sequence[Mapping[str, object]]) -> tuple[dict[str, Any], ...]:
        """`specs`, each with the part's bound refs and source mentions. A spec
        that states either key where the part states none keeps its own: the
        record a wordless resolve copied from the block it was compiled from
        (`translator.discovery.resolve_definition_at`)."""
        return tuple(
            {
                **spec,
                **{key: rows for key, rows in constraints.items() if rows or not spec.get(key)},
            }
            for spec in specs
        )

    if status is DiscoveryStatus.DEFINITE:
        spec = _mapping(part.get("spec"))
        if not spec:
            raise ValueError("a definite search part names no spec")
        blocks = constrained([spec])
        return DiscoveryOutcome(
            status=status, sources=_sources(blocks), blocks=blocks, warnings=warnings
        )
    if status is DiscoveryStatus.CANDIDATES:
        blocks = constrained(_sequence(_mapping(part.get("candidates")).get("specs")))
        return DiscoveryOutcome(
            status=status, sources=_sources(blocks), blocks=blocks, warnings=warnings
        )
    if status is DiscoveryStatus.NO_DATA:
        no_data = _mapping(part.get("no_data"))
        nearest = tuple(
            dict(block) for block in _sequence(no_data.get("nearest_real")) if "spec_id" in block
        )
        reason = _text(no_data.get("reason"))
        return DiscoveryOutcome(
            status=status,
            sources=_sources(nearest),
            blocks=nearest,
            detail=reason,
            reason=reason,
            warnings=warnings,
            ambiguous_sources=tuple(
                AmbiguousSourceReading.model_validate(group)
                for group in _sequence(no_data.get("ambiguous_sources"))
            ),
            ambiguous_entities=ambiguous_entities(no_data, entities=entities),
        )
    unsupported = _mapping(part.get("unsupported"))
    detail = " ".join(
        part
        for part in (_text(unsupported.get("detail")), _text(unsupported.get("pointer")))
        if part
    )
    return DiscoveryOutcome(status=status, detail=detail or None, warnings=warnings)


def ambiguous_entities(
    no_data: Mapping[str, object], *, entities: Sequence[EntityKey]
) -> tuple[AmbiguousEntityReading, ...]:
    """Read a `no_data` block's `ambiguous_entities` groups, one reading per entity a group pins.

    `entities` keys the rows the part was sent with, in row order. Each
    option settling group `g` (`entity_choice == g`) is the sent part with
    the group's rows pinned to one candidate, and every option pins the same
    rows that resolved to one node. The group's rows are therefore the
    positions where its options' rows differ, read with no matching of text
    or role. A group pinning two rows gives two readings with its
    candidates, one per entity, since each entity is its own choice.

    A group's candidates are those whose option the planner can restate. An
    option posting the candidate's ref as the `dcid` of every row the group
    covers is stated by that ref as each covered entity's `dcid`. A row asked
    for its members takes a group's own node by the group's registered name,
    posted as the row's `text` with `members` and no dcid, since a pin cannot
    ask for a group's members; that candidate is kept with the name as its
    `restate_as`. Such an option carries no ref, so it is the candidate's by
    the `label` Search gives the option, the candidate's name. A candidate
    Search gives no option, a group node with no registered name, is no
    choice Search can replay and is left out.

    Raises:
        ValueError: If a group or candidate is malformed, or a group has fewer
            than two options holding one row per sent entity, its options
            differ in no row, an option pins no one candidate by dcid or by a
            group's name, or fewer than two of its candidates have an option.
    """
    options = _sequence(no_data.get("options"))
    readings: list[AmbiguousEntityReading] = []
    for index, group in enumerate(_sequence(no_data.get("ambiguous_entities"))):
        settling = [option for option in options if option.get("entity_choice") == index]
        rows = [_option_rows(option) for option in settling]
        if len(rows) < 2 or any(len(option_rows) != len(entities) for option_rows in rows):
            raise ValueError(
                f"search's ambiguous entity group {index} has {len(rows)} option(s), not two or "
                f"more each holding the {len(entities)} entity row(s) discovery sent"
            )
        positions = [
            position
            for position in range(len(entities))
            if any(option_rows[position] != rows[0][position] for option_rows in rows)
        ]
        if not positions:
            raise ValueError(f"search's ambiguous entity group {index} pins no entity row")
        stated = [
            EntityCandidate.model_validate(
                {"ref": candidate.get("ref"), "label": candidate.get("label")}
            )
            for candidate in _sequence(group.get("candidates"))
        ]
        posted: set[str] = set()
        named: list[tuple[object, str | None]] = []
        for option, option_rows in zip(settling, rows, strict=True):
            covered = [option_rows[position] for position in positions]
            dcids = {row.get("dcid") for row in covered}
            if len(dcids) == 1 and isinstance(dcid := dcids.pop(), str):
                posted.add(dcid)
            else:
                named.append((option.get("label"), _members_name(covered)))
        restated: dict[str, str] = {}
        for label, name in named:
            owners = [candidate for candidate in stated if candidate.label == label]
            if name is None or len(owners) != 1 or owners[0].ref in posted or label in restated:
                raise ValueError(
                    f"search's ambiguous entity group {index} has an option, {label!r}, that "
                    "pins no one candidate by dcid or by a group's name"
                )
            restated[owners[0].label] = name
        candidates = [
            candidate.model_copy(update={"restate_as": restated[candidate.label]})
            if candidate.ref not in posted
            else candidate
            for candidate in stated
            if candidate.ref in posted or candidate.label in restated
        ]
        if len(candidates) < 2:
            raise ValueError(
                f"search's ambiguous entity group {index} offers {len(candidates)} candidate(s) "
                "whose option pins every row it covers by dcid or by a group's name, not two "
                "or more"
            )
        readings.extend(
            AmbiguousEntityReading.model_validate(
                {"text": group.get("text"), "candidates": candidates, "entity": entities[position]}
            )
            for position in positions
        )
    return tuple(readings)


def _members_name(rows: Sequence[Mapping[str, object]]) -> str | None:
    """The group name `rows` all post asking for its members with no dcid, else `None`."""
    if any(row.get("dcid") is not None or row.get("members") is not True for row in rows):
        return None
    names = {_text(row.get("text")) for row in rows}
    return names.pop() if len(names) == 1 else None


def _option_rows(option: Mapping[str, object]) -> list[Mapping[str, object]]:
    """The entity rows of an option's one-part `data_query`."""
    parts = _sequence(_mapping(option.get("data_query")).get("parts"))
    return _sequence(parts[0].get("entities")) if len(parts) == 1 else []


def source_from_spec_block(block: Mapping[str, object]) -> SelectedSource:
    """Read one spec block of a `search` envelope into a `SelectedSource`.

    Takes the block's `spec_id`, what it `resolved` -- sentence, confidence,
    coverage, the counts of its members and how many it serves, whether the
    mint adds them by a declared composite (`sums_components`) or splices them
    by years (`splices_components`), the label,
    size and digest of the binding its `shape` states, the concept it counts
    and the tables it is published in, entities and the named
    sets it binds, the measure it elected and the others it offers, the entity
    axes it leaves open, unit (or that it varies per series), provenance and
    its account, the publisher codes it is exactly (`exact_codes`), the
    axes its family varies along -- and the identity document of its
    `definition` sidecar when the envelope carries one. A `shape` without
    `member_count` or `member_digest` leaves them `None`, and a
    `served_count` Search states as null (membership not settled) leaves it
    `None`.
    `coverage.window` is a series window only when `coverage.kind` is
    `exact`; a `breadth` or `bare` coverage carries none.
    The block's `_bound_refs`, the rows of the part that carried it
    (`bound_refs`, written by `harness.tool_contracts.resolver_digest`),
    are the source's `bound_refs`; a block without them binds none.

    Raises:
        ValueError: If the block lacks a usable `spec_id`, an entity it
            resolves lacks its role, value or label, or its `_bound_refs`
            are not a list of `BoundEntity` rows.
    """
    resolved = _mapping(block.get("resolved"))
    coverage = _mapping(resolved.get("coverage"))
    coverage_kind = _text(coverage.get("kind"))
    facets = _mapping(resolved.get("facets"))
    unit = _mapping(facets.get("unit"))
    provenance = _mapping(facets.get("provenance"))
    shape = _mapping(resolved.get("shape"))
    stat_vars = _mapping(resolved.get("stat_vars"))
    try:
        return SelectedSource(
            spec_id=str(block.get("spec_id")),
            sentence=_text(resolved.get("rendered_sentence")) or "",
            confidence=_text(resolved.get("confidence")),
            has_data=_flag(coverage.get("has_data")),
            measure_label=_text(shape.get("label")),
            concept_label=block_concept_label(block),
            published_tables=_text(resolved.get("published_tables")),
            elected_measure=_elected_measure(resolved),
            stat_var_member_count=_count(stat_vars.get("member_count")),
            stat_var_member_count_exact=_flag(stat_vars.get("member_count_exact")),
            served_count=_count(stat_vars.get("served_count")),
            sums_components=True if stat_vars.get("sums_components") is True else None,
            splices_components=True if stat_vars.get("splices_components") is True else None,
            shape_member_count=_count(shape.get("member_count")),
            shape_member_digest=_text(shape.get("member_digest")),
            entities=tuple(_entity(entity) for entity in _sequence(resolved.get("entities"))),
            groups=_groups(_mapping(resolved.get("entity_groups"))),
            bound_refs=_BOUND_ENTITIES.validate_python(block.get("_bound_refs", ())),
            open_entity_axes=open_entity_axes_of(resolved),
            provider_counted=_provider_counted(resolved),
            unit_ref=_text(unit.get("ref")),
            unit_label=_text(unit.get("label")),
            unit_per_series=True if unit.get("selection") == "per_series" else None,
            resolved_sources=tuple(
                ResolvedSourceMention.model_validate(mention)
                for mention in _sequence(block.get("_resolved_sources"))
            ),
            provenance_ref=_text(provenance.get("ref")),
            provenance_label=_text(provenance.get("label")),
            provenance_account=_text(provenance.get("account")),
            exact_codes=_exact_codes(stat_vars),
            coverage_kind=coverage_kind,
            coverage_window=(
                _window(_mapping(coverage.get("window")))
                if coverage_kind == EXACT_COVERAGE
                else None
            ),
            identity=_identity(_mapping(block.get("definition")).get("identity")),
            open_axes=_open_axes(resolved),
            slot_codes=slot_codes(resolved),
        )
    except ValueError as exc:
        # pydantic's ValidationError is a ValueError too, so one clause covers
        # a malformed field and a missing one alike.
        raise ValueError(f"the spec block is not usable as a source: {exc}") from exc


def readable_source(block: Mapping[str, object]) -> SelectedSource | None:
    """The source `block` states (`source_from_spec_block`), `None` with a warning
    logged where it is not usable as one, for a caller that names or labels by the
    source and falls back to other words without it."""
    try:
        return source_from_spec_block(block)
    except ValueError as exc:
        logger.warning("spec block %s is not readable as a source: %s", block.get("spec_id"), exc)
        return None


def _exact_codes(stat_vars: Mapping[str, object]) -> tuple[str, ...]:
    """The publisher codes `resolved.stat_vars.source_codes` states with `exact` true, stripped and upper-cased, in wire order.

    Only a JSON `true` counts: an entry without `exact`, or with any other
    value, proves nothing about the dataset.
    """
    codes = (
        _text(entry.get("code"))
        for entry in _sequence(stat_vars.get("source_codes"))
        if entry.get("exact") is True
    )
    return tuple(dict.fromkeys(code.strip().upper() for code in codes if code and code.strip()))


def _count(value: object) -> int | None:
    """`value` as a count, or `None` when it is not a whole number of zero or more.

    A JSON `true` is no count of one, though Python reads `bool` as an `int`.
    """
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _open_axes(resolved: Mapping[str, object]) -> tuple[OpenAxis, ...]:
    """The slots `resolved.slots` leaves open, each with whether the family sums over it.

    A slot with no constraint property (the place, time window or source)
    names no StatVar member, and one listed in `inapplicable_slots` is
    declared by none of the resolved StatVars, so neither is an axis. A slot
    is closed only when bound to one value whose code system admitted no
    descendants (`expansion` absent); an unbound or set binding, an expanded
    value, and a binding kind this reader does not know are open. An open
    slot is summable when it says so (`summable`, read as false when
    absent) and is not listed in `unresolved_slots`, where some member
    carries a value apis could not decode and so could not sum.
    """
    inapplicable = set(_strings(resolved.get("inapplicable_slots")))
    unresolved = set(_strings(resolved.get("unresolved_slots")))
    axes: list[OpenAxis] = []
    for slot in _sequence(resolved.get("slots")):
        prop = _text(_mapping(_mapping(slot.get("key")).get("property")).get("ref"))
        if prop is None or prop in inapplicable:
            continue
        binding_kind = _mapping(slot.get("binding")).get("kind")
        expanded = bool(_sequence_of_any(_mapping(slot.get("expansion")).get("added")))
        if binding_kind == "value" and not expanded:
            continue
        axes.append(
            OpenAxis(
                property=prop, summable=slot.get("summable") is True and prop not in unresolved
            )
        )
    return tuple(axes)


def slot_codes(resolved: Mapping[str, object]) -> dict[str, tuple[str, ...] | None] | None:
    """The codes each slot of `resolved.slots` admits, by constraint property.

    A `value` binding admits its ref and every code its `expansion` added;
    Search states an expansion only when the walk added a code, so a value
    without one admits its ref alone. A `set` binding admits each of its
    values' refs and the codes its expansion added, and maps to `None` when
    it states no expansion, since nothing says its values admit no
    descendants and its codes are unknown. An unbound slot, and one with no
    constraint property (the place, time window or source), is left out.
    `None` when `resolved` lists no slots, or a slot carries a binding kind
    this reader does not know or a value without a ref.
    """
    slots = _sequence(resolved.get("slots"))
    if not slots:
        return None
    codes: dict[str, tuple[str, ...] | None] = {}
    for slot in slots:
        prop = _text(_mapping(_mapping(slot.get("key")).get("property")).get("ref"))
        binding = _mapping(slot.get("binding"))
        if prop is None or binding.get("kind") == "unbound":
            continue
        match binding.get("kind"):
            case "value":
                values = [binding.get("value")]
            case "set":
                values = _sequence_of_any(binding.get("values"))
            case _:
                return None
        added = _sequence_of_any(_mapping(slot.get("expansion")).get("added"))
        refs = [_text(_mapping(_mapping(value).get("ref")).get("ref")) for value in values]
        refs += [_text(_mapping(code).get("ref")) for code in added]
        if not values or None in refs:
            return None
        if binding.get("kind") == "set" and not added:
            codes[prop] = None
            continue
        codes[prop] = tuple(sorted({ref for ref in refs if ref is not None}))
    return codes


# The dcid prefix of a country. A country holds no other country, so two
# country refs that differ name rows that never meet.
_COUNTRY_PREFIX = "country/"


def entity_scopes_disjoint(left: SelectedSource, right: SelectedSource) -> bool:
    """Whether the entities two sources bind keep their rows apart.

    They do when a role both sources bind names only countries on each side,
    with no country in common: ODA to Kenya and ODA to Uganda bind
    `destination` to two countries, so no row of one is a row of the other,
    whatever StatVars they share. A role only one side binds, one a side
    leaves open, and one bound to anything but countries (a region holds
    countries) proves nothing.
    """
    for role in {entity.role for entity in left.entities} & {
        entity.role for entity in right.entities
    }:
        if countries_apart(
            *(
                {entity.ref for entity in source.entities if entity.role == role}
                for source in (left, right)
            )
        ):
            return True
    return False


def is_country(ref: str) -> bool:
    """Whether the resolved party `ref` is a country: its dcid is under `country/`,
    as Search's own catalogue counts countries. Search's `entity_type` is the
    graph's type of the node and is absent where the graph states none, so it is
    not read."""
    return ref.startswith(_COUNTRY_PREFIX)


def party_class(ref: str) -> PartyClass | None:
    """The class of party (`PartyClass`) the resolved party `ref` is of, where its ref
    shows it: `official` for a country (`is_country`), since Search's code index
    classes a private provider by its OECD private donor code, none of which names a
    country, and every other party it does not total or count as a residual as
    official. `None` for any other party, whose class only Search's index states."""
    return "official" if is_country(ref) else None


def countries_apart(left: Collection[str], right: Collection[str]) -> bool:
    """Whether two sets of entity refs bound on one role name rows that never meet:
    both name countries alone (`is_country`), at least one each, and none in
    common. A region holds countries, so a ref that is no country proves nothing."""
    return (
        bool(left)
        and bool(right)
        and all(is_country(ref) for ref in (*left, *right))
        and set(left).isdisjoint(right)
    )


class FamilyOverlap(StrEnum):
    """What two described StatVar families share, as their identities show it."""

    DISJOINT = "disjoint"
    NESTED = "nested"
    UNDECIDED = "undecided"


def family_overlap(left: SelectedSource, right: SelectedSource) -> FamilyOverlap:
    """Whether two sources' described identities can bind a StatVar in common.

    A StatVar has one population type, measured property, stat type,
    measurement qualifier and denominator, which a described identity's
    `shape` pins, and one code on each constraint property, which a member
    carries from the codes its family's slot admits (`slot_codes`). So two
    families are `DISJOINT` when a shape field differs as both state it, or
    when a property both bind to stated codes admits no code in common.
    Health and education aid bind `crsPurpose` to two subtrees of the code
    index that share no code. They are `DISJOINT` too when one binds a
    property its own identity lists and the other's does not, since a member
    carries a code only on a property its family's schema lists. DAC2a aid
    binds `dac2aAidType`, which no IDS debt family lists, so no StatVar is
    both. A bound slot no identity lists, a where-classed constraint such as
    `comparisonRegion`, proves nothing (`_binds_unlisted`).

    A shape field differs only when both sides state it as a dcid string, or
    both as `{"ref": dcid}`, and the dcids differ. A field one side leaves out
    proves nothing, since a sparse shape omits what a draft never filled. A
    denominator stated as `{"unresolved": true}` proves nothing either. One
    family is written that way while its denominator node is provisional, and
    as `{"ref": dcid}` once the graph confirms it.

    Two families are `NESTED` when their shapes state every field concretely
    (a dcid string or `{"ref": dcid}`) and identically, and one binds every
    property the other binds, each to codes the other admits. A family holds
    every member of a family narrower than it, as all sectors holds health.
    Two identities that each pin one StatVar (`pinned_stat_var`) are `NESTED`
    when they pin the same one and `DISJOINT` otherwise.

    Everything else is `UNDECIDED`. That covers a side with no described shape
    or no `slot_codes`, a property bound to codes not stated (a `None` entry)
    where the verdict would rest on it, two families that each bind a property
    the other leaves open or whose identity lists no slots, and two that would
    nest but whose shapes differ in a field one side leaves out, leaves
    unresolved, or spells another way, since the open fields may name
    different nodes.
    """
    pinned = [pinned_stat_var(source.identity) for source in (left, right)]
    if pinned[0] is not None and pinned[1] is not None:
        return FamilyOverlap.NESTED if pinned[0] == pinned[1] else FamilyOverlap.DISJOINT
    return _described_overlap(left, right)


def _described_overlap(left: SelectedSource, right: SelectedSource) -> FamilyOverlap:
    """`family_overlap` for two sources that do not both pin a StatVar."""
    left_shape, right_shape = _described_shape(left), _described_shape(right)
    if left_shape is None or right_shape is None:
        return FamilyOverlap.UNDECIDED
    if any(
        _states_apart(left_shape.get(field), right_shape.get(field))
        for field in left_shape.keys() & right_shape.keys()
    ):
        return FamilyOverlap.DISJOINT
    if left.slot_codes is None or right.slot_codes is None:
        return FamilyOverlap.UNDECIDED
    if (
        any(
            codes is not None
            and (other := right.slot_codes.get(prop)) is not None
            and set(codes).isdisjoint(other)
            for prop, codes in left.slot_codes.items()
        )
        or _binds_unlisted(left, right)
        or _binds_unlisted(right, left)
    ):
        return FamilyOverlap.DISJOINT
    nested = _holds(left.slot_codes, right.slot_codes) or _holds(right.slot_codes, left.slot_codes)
    if nested and _same_shape(left_shape, right_shape):
        return FamilyOverlap.NESTED
    return FamilyOverlap.UNDECIDED


def _binds_unlisted(source: SelectedSource, other: SelectedSource) -> bool:
    """Whether `source` binds a property both identities could list and `other`'s does not.

    An identity lists the what and how slots alone: apis leaves every when,
    where and source slot out, a constraint property classed `where` such as
    `comparisonRegion` included (`search.engine.spec_id._EXCLUDED_SLOT_AXES`).
    So only a property `source`'s own identity lists counts, and a slot
    missing from both identities never reads as a binding difference.
    Proves nothing when either identity states no slot list.
    """
    own, listed = _listed_properties(source), _listed_properties(other)
    if own is None or listed is None:
        return False
    return any(prop in own and prop not in listed for prop in source.slot_codes or {})


def bound_codes(source: SelectedSource, prop: str) -> tuple[str, ...]:
    """The codes `source`'s identity binds `prop` to, in identity order.

    A `value` binding names one code and a `set` binding each of its refs, once;
    an unbound property, one the identity does not list, and a source with
    no identity name none. These are the codes the question named, before
    the code index widened them to their descendants (`slot_codes`).
    """
    slots = (source.identity or {}).get("slots")
    for slot in slots if isinstance(slots, list) else ():
        if not isinstance(slot, Mapping) or slot.get("property") != prop:
            continue
        binding = _mapping(slot.get("binding"))
        match binding.get("state"):
            case "value":
                refs: Sequence[object] = [binding.get("ref")]
            case "set":
                refs = _sequence_of_any(binding.get("refs"))
            case _:
                refs = []
        return tuple(dict.fromkeys(ref for ref in refs if isinstance(ref, str) and ref))
    return ()


def _listed_properties(source: SelectedSource) -> set[object] | None:
    """The properties `source`'s identity lists a slot for, or `None` when it lists none."""
    slots = (source.identity or {}).get("slots")
    if not isinstance(slots, list):
        return None
    return {slot.get("property") for slot in slots if isinstance(slot, Mapping)}


def _same_shape(left: Mapping[str, object], right: Mapping[str, object]) -> bool:
    """Whether two shapes state every field, and state it identically.

    A field is stated as a dcid string or `{"ref": dcid}`. An absent field or
    an `{"unresolved": true}` denominator leaves the StatVars it admits open.
    """
    return left.keys() == right.keys() and all(
        _stated(value) and value == right[field] for field, value in left.items()
    )


def _stated(value: object) -> bool:
    """Whether a shape field's value names one dcid: a string or `{"ref": dcid}`."""
    return isinstance(value, str) or isinstance(_mapping(value).get("ref"), str)


def _states_apart(left: object, right: object) -> bool:
    """Whether two values of one shape field are both stated and differ.

    Both must be dcid strings, or both `{"ref": dcid}`. An `{"unresolved":
    true}` denominator, an absent field, or a value spelled differently on
    each side gives nothing to compare.
    """
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        left, right = _mapping(left).get("ref"), _mapping(right).get("ref")
    return isinstance(left, str) and isinstance(right, str) and left != right


def _described_shape(source: SelectedSource) -> Mapping[str, object] | None:
    """`source`'s identity `shape` when it describes a family by schema; `None` otherwise."""
    shape = _mapping((source.identity or {}).get("shape"))
    return shape if shape.get("kind") == DESCRIBED_SHAPE_KIND else None


def _holds(
    wider: Mapping[str, tuple[str, ...] | None], narrower: Mapping[str, tuple[str, ...] | None]
) -> bool:
    """Whether every property `wider` binds is bound in `narrower` to codes `wider` admits.

    A property either side binds to codes not stated proves nothing.
    """
    return all(
        codes is not None and (inner := narrower.get(prop)) is not None and set(inner) <= set(codes)
        for prop, codes in wider.items()
    )


def pinned_stat_var(identity: Mapping[str, object] | None) -> str | None:
    """The one StatVar dcid `identity` pins (`shape.kind` `stat_var`), or `None` for any other identity.

    A described identity (`statvar_schema`) names its members by schema and
    slots, so no dcid can be read from it.
    """
    shape = (identity or {}).get("shape")
    if not isinstance(shape, Mapping) or shape.get("kind") != "stat_var":
        return None
    dcid = shape.get("id")
    return dcid if isinstance(dcid, str) and dcid else None


def is_family(source: SelectedSource) -> bool:
    """Whether a retrieval of `source` holds a family of StatVars.

    A source is one StatVar exactly when `search` states it serves one
    (`served_count`), which it states only once the membership settled. Any
    other count, and a membership `search` did not settle, read as a family:
    the mint elects the members, and a family reading of one series serves
    the same frame.
    """
    return source.served_count != 1


def cuts_party_totals(source: SelectedSource) -> bool:
    """Whether a retrieval of `source` leaves out party totals: a flow role column is
    among its stated or open entity axes (`get_data`'s `without_party_totals`)."""
    axes = {entity.role for entity in source.entities}
    axes.update(axis.column for axis in source.open_entity_axes or ())
    return bool(axes & FLOW_ROLE_COLUMNS.keys())


def stat_var_count(source: SelectedSource) -> int:
    """How many StatVars `source` holds: `served_count` once settled, else the members `search` confirmed."""
    if source.served_count is not None:
        return source.served_count
    return source.stat_var_member_count or 0


def stat_var_count_is_floor(source: SelectedSource) -> bool:
    """Whether `stat_var_count(source)` is a floor: no served count, and `search` states its confirmed members as one."""
    return source.served_count is None and source.stat_var_member_count_exact is False


def member_digest(dcids: Iterable[str]) -> str:
    """Lowercase SHA-256 hex of the RFC 8785 canonical JSON of the sorted `dcids`.

    The digest `search` states as `resolved.shape.member_digest` (apis
    `statvar_members.digest.member_digest`). Callers pass bare dcids, without
    the `dcid:` prefix.
    """
    return canonical_digest(sorted(dcids))


def default_reading(source: SelectedSource) -> StatVarReading:
    """How a family is read when the plan does not say: summed when every open axis is summable.

    A family with no open axis has nothing to sum over, so it reads
    separately, unless apis's mint adds its members by a declared composite
    (`sums_components`), as it adds DAC2a's bilateral and imputed multilateral
    lines, or splices them by years (`splices_components`), as it serves the
    ONE headline series: those members are parts of one figure, whatever its
    slots bind. A family with any open axis apis may not sum over (a sex, a
    netting basis) reads separately either way, since its members are
    different measures.
    """
    if not all(axis.summable for axis in source.open_axes):
        return StatVarReading.SEPARATE
    if source.open_axes or source.sums_components or source.splices_components:
        return StatVarReading.SUM
    return StatVarReading.SEPARATE


def stat_var_reading_of(
    source: SelectedSource, requested: StatVarReading | None
) -> StatVarReading | None:
    """How a retrieval of `source` reads its StatVars, `requested` the requirement's reading.

    A source binding one StatVar has no reading. A family takes `requested`
    when it states one, and `default_reading` otherwise.
    """
    if not is_family(source):
        return None
    return requested if requested is not None else default_reading(source)


def stat_var_reading(source: SelectedSource, requested: StatVarReading | None) -> SelectedSource:
    """`source` stating how its retrieval reads it (`stat_var_reading_of`), and who
    said so: the plan where it stated the reading, the rule where `default_reading`
    settled it."""
    reading = stat_var_reading_of(source, requested)
    set_by = (
        None
        if reading is None
        else ReadingSetBy.PLAN
        if requested is not None
        else ReadingSetBy.RULE
    )
    return source.model_copy(
        update={"stat_var_reading": reading, "stat_var_reading_set_by": set_by}
    )


def open_entity_axes_of(resolved: Mapping[str, object]) -> tuple[OpenEntityAxis, ...]:
    """The entity axes a spec block's `resolved` leaves open, one per column, sorted by column.

    Two fields state one: `scope` lists every member of the axis `search`
    defaulted for a part that named no entity on it (the one member `Earth`
    for a worldwide total), and each `role_axis_facts` entry counts the members of
    a flow side the part left open. A count either field cannot state, such
    as a `members` that is not a list, is `None`, never 0. When both state
    one column, the fact's count wins on a flow side (`FLOW_ROLE_COLUMNS`),
    since `search` counts its parties there and leaves out the group totals
    the scope lists, which a flow retrieval does not return; on the place
    axis the scope's count wins, since it lists the members it counts. A
    column a `resolved.entities` entry binds is not open. Never
    raises: `harness.tool_contracts` reads the search envelope with it
    too, where a malformed field must not fail the digest.
    """
    bound = {_text(entity.get("role")) for entity in _sequence(resolved.get("entities"))}
    counts: dict[str, int | None] = {}
    for fact in _sequence(resolved.get("role_axis_facts")):
        if (role := _text(fact.get("role"))) is not None:
            counts[role] = _count(fact.get("member_count"))
    scope = _mapping(resolved.get("scope"))
    if (axis := _text(scope.get("axis"))) is not None and (
        axis not in FLOW_ROLE_COLUMNS or counts.get(axis) is None
    ):
        members = scope.get("members")
        counts[axis] = len(members) if isinstance(members, list) else None
    return tuple(
        OpenEntityAxis(column=column, member_count=count)
        for column, count in sorted(counts.items())
        if column not in bound
    )


def _entity(entity: Mapping[str, object]) -> ResolvedEntity:
    role, ref = _text(entity.get("role")), _text(entity.get("ref"))
    if role is None or ref is None:
        raise ValueError(f"a resolved entity lacks its role or ref: {dict(entity)!r}")
    return ResolvedEntity(role=role, ref=ref, label=_text(entity.get("label")) or ref)


def _groups(groups: Mapping[str, object]) -> tuple[ResolvedGroup, ...]:
    """The named sets `resolved.entity_groups` states, each keyed by the role column it fills.

    A group stating no name names nothing a requirement can ask for, so it is
    left out rather than failing the block. `group_id` is the membership
    registry's id for a set the graph holds no node for. `total` is the published total
    party the role binds for the set, absent or `null` when it binds members.
    `whole_of` is the classes of party a whole-population total holds, or a
    union of such totals, absent for any other set. `side_classes` is the
    classes of party, totals aside, the dataset publishes on such a set's side,
    absent for any other set and from a Search that predates it. `members` are
    the parties a bound total holds where Search lists them. `left_out` and
    `sum_differs` are, for a set read as its members, the residuals its
    published total counts that the members leave out, which Search sends only
    where there are some, and whether the source publishes its own figure for
    it, which Search sends only where it does.
    `holds_multilaterals` is whether a donor set read as a total or a whole
    population holds a multilateral organisation, absent where Search states
    nothing. A class outside
    `dfo_analysis_engine.place_type.PartyClass` fails the block.
    """
    found = []
    for role, raw in groups.items():
        group = _mapping(raw)
        if (label := _text(group.get("label"))) is not None:
            found.append(
                ResolvedGroup(
                    role=role,
                    label=label,
                    ref=_text(group.get("ref")),
                    group_id=_text(group.get("group_id")),
                    total=_text(group.get("total")),
                    whole_of=_party_classes(group.get("whole_of")),
                    side_classes=_party_classes(group.get("side_classes")),
                    members=tuple(_strings(group.get("members"))),
                    left_out=tuple(_strings(group.get("left_out"))),
                    sum_differs=_flag(group.get("sum_differs")) is True,
                    holds_multilaterals=_flag(group.get("holds_multilaterals")),
                )
            )
    return tuple(found)


def _elected_measure(resolved: Mapping[str, object]) -> ElectedMeasure | None:
    """The measure `resolved.measure_label` names, with each of `resolved.alternative_measures`.

    `None` when the block states no measure label. An alternative whose
    `definition` names no spec id, or that states no label or axis, offers
    nothing to switch to and is left out of the source's alternatives.
    """
    label = _text(resolved.get("measure_label"))
    if label is None:
        return None
    alternatives = []
    for raw in _sequence(resolved.get("alternative_measures")):
        spec_id = _text(_mapping(raw.get("definition")).get("spec_id"))
        alternative_label = _text(raw.get("label"))
        axis = _text(raw.get("axis"))
        if spec_id is not None and alternative_label is not None and axis is not None:
            alternatives.append(
                MeasureAlternative(
                    spec_id=spec_id,
                    label=alternative_label,
                    axis=axis,
                    identity=_identity(_mapping(raw.get("definition")).get("identity")),
                )
            )
    return ElectedMeasure(label=label, alternatives=tuple(alternatives))


def measure_named_by_query(block: Mapping[str, object]) -> bool:
    """Whether the query's own words chose the measure a spec block's search elected.

    They did when, for each other count of the flow the block offers
    (`ElectedMeasure.other_counts`, the options
    `submission.service.measure_choices` offers), every measure axis on
    which that count's `measure_axis_values` differ from the block's own
    has its `resolved.trace.slot_filters` entries all of provenance
    `text_recognized`. An axis both counts agree on does not matter, so
    "gross ODA" names gross over net though the engine elected the flow
    type. A block stating no measure, no other count or no axis values, an
    offered count stating no axis values, and a differing axis with no
    filter or another provenance (`measure_elected`, `declared_default`,
    `binder`) mean the words did not name it.
    """
    resolved = _mapping(block.get("resolved"))
    elected = _elected_measure(resolved)
    offered = {alternative.spec_id for alternative in elected.other_counts()} if elected else set()
    ours = _axis_values(resolved.get("measure_axis_values"))
    if not offered or not ours:
        return False
    provenances: dict[str, set[object]] = {}
    for entry in _sequence(_mapping(resolved.get("trace")).get("slot_filters")):
        axis = _text(_mapping(_mapping(entry.get("key")).get("property")).get("ref"))
        if axis is not None:
            provenances.setdefault(axis, set()).add(entry.get("provenance"))
    named = {axis for axis, found in provenances.items() if found == {_TEXT_RECOGNIZED}}
    for alternative in _sequence(resolved.get("alternative_measures")):
        if _text(_mapping(alternative.get("definition")).get("spec_id")) not in offered:
            continue
        theirs = _axis_values(alternative.get("measure_axis_values"))
        differing = {
            axis for axis in ours.keys() | theirs.keys() if ours.get(axis) != theirs.get(axis)
        }
        if not theirs or not differing <= named:
            return False
    return True


# The slot filter provenance of a value the query's own text named.
_TEXT_RECOGNIZED = "text_recognized"


def _axis_values(values: object) -> dict[str, str | None]:
    """A `measure_axis_values` list as the value dcid on each axis property."""
    return {
        axis: _text(_mapping(entry.get("value")).get("ref"))
        for entry in _sequence(values)
        if (axis := _text(entry.get("axis"))) is not None
    }


def block_concept_label(block: Mapping[str, object] | None) -> str | None:
    """What Search says a spec block's series count (`resolved.concept_label`), `None`
    when it states none (`SelectedSource.concept_label`)."""
    return _text(_mapping(_mapping(block).get("resolved")).get("concept_label"))


def block_groups(block: Mapping[str, object]) -> tuple[ResolvedGroup, ...]:
    """The named sets a spec block's `resolved.entity_groups` states (`SelectedSource.groups`).

    Raises:
        ValueError: When a set it reads is not readable, as one naming a class
            of party outside `PartyClass`.
    """
    return _groups(_mapping(_mapping(block.get("resolved")).get("entity_groups")))


def block_group(block: Mapping[str, object], role: str) -> ResolvedGroup | None:
    """The named set a spec block's `resolved.entity_groups` states on the role column
    `role` (`block_groups`), `None` where it states none there or the set names nothing.
    A set on another role is not read, so one there that is not readable does not
    hide this one.

    Raises:
        ValueError: When the set on `role` is not readable, as one naming a class
            of party outside `PartyClass`.
    """
    groups = _mapping(_mapping(block.get("resolved")).get("entity_groups"))
    if role not in groups:
        return None
    return next(iter(_groups({role: groups[role]})), None)


def block_wire_groups(
    block: Mapping[str, object], *, leaving_out: str | None = None
) -> tuple[ResolvedGroup, ...]:
    """The named sets a spec block's `resolved.entity_groups` states, each holding only
    what a resubmit posts of it (`wire_groups`): its role, `label`, `ref` and
    `group_id`, skipping the set on the role column `leaving_out`. Every other field
    keeps its default and is not read, so a set naming a class of party outside
    `PartyClass` still reads here. A set stating no label is skipped, as
    `block_groups` skips it: it names nothing a resubmit can post. What this
    returns is for `wire_groups` alone.

    Raises:
        ValueError: When a labelled set's posted identity is not readable:
            `entity_groups` is not an object, or a set is not one, or states a `ref`
            or `group_id` that is not text. A resubmit posted without that set can
            bind another population.
    """
    raw = _mapping(block.get("resolved")).get("entity_groups")
    if raw is None:
        return ()
    if not isinstance(raw, Mapping):
        raise ValueError(f"entity_groups is not an object: {raw!r}")
    found = []
    for role, held in cast(Mapping[str, object], raw).items():
        if role == leaving_out:
            continue
        if not isinstance(held, Mapping):
            raise ValueError(f"the set on {role!r} is not an object: {held!r}")
        group = cast(Mapping[str, object], held)
        if (label := _text(group.get("label"))) is None:
            continue
        found.append(
            ResolvedGroup(
                role=role,
                label=label,
                ref=_optional_text(group, "ref", role=role),
                group_id=_optional_text(group, "group_id", role=role),
            )
        )
    return tuple(found)


def _provider_counted(resolved: Mapping[str, object]) -> str | None:
    """The label of the provider option `resolved`, a spec block's `resolved`, counts:
    the active option of its provider scope choice (`scope_choices.choices`), `None`
    where it states none."""
    for choice in _sequence(_mapping(resolved.get("scope_choices")).get("choices")):
        if not isinstance(choice, Mapping) or choice.get("axis") != "provider":
            continue
        active = _text(choice.get("active"))
        for option in _sequence(choice.get("options")):
            if isinstance(option, Mapping) and _text(option.get("option_id")) == active:
                return _text(option.get("label"))
    return None


def readable_wire_groups(
    block: Mapping[str, object], *, leaving_out: str | None = None
) -> tuple[ResolvedGroup, ...] | None:
    """What a resubmit posts of each named set `block` states (`block_wire_groups`),
    skipping the set on the role column `leaving_out`, `None` with a warning logged
    where that is not readable. A caller refuses the resubmit on `None`, since a
    definition posted without its sets can bind another population."""
    try:
        return block_wire_groups(block, leaving_out=leaving_out)
    except ValueError as exc:
        logger.warning("posted named sets of %s are not readable: %s", block.get("spec_id"), exc)
        return None


def _optional_text(group: Mapping[str, object], key: str, *, role: str) -> str | None:
    """`group[key]`, `None` where it is absent, null or empty, as `_groups` reads it,
    `group` the set on `role`.

    Raises:
        ValueError: When it is anything but text.
    """
    value = group.get(key)
    if value is not None and not isinstance(value, str):
        raise ValueError(f"the set on {role!r} states a {key} that is not text: {value!r}")
    return _text(value)


def readable_groups(block: Mapping[str, object]) -> tuple[ResolvedGroup, ...] | None:
    """The named sets `block` states (`block_groups`), `None` with a warning logged
    where they are not readable, as a set naming a class of party outside
    `PartyClass`, for a caller that reads them and goes on without. A resubmit
    posts only each set's identity (`readable_wire_groups`) and refuses where that is
    not readable, since a definition posted without its sets can bind another
    population."""
    try:
        return block_groups(block)
    except ValueError as exc:
        logger.warning("named sets of %s are not readable: %s", block.get("spec_id"), exc)
        return None


# The role column a whole over every donor or recipient leaves open, by
# `harness.plan.model.plan.WholeOf.axis`. A part and its whole are checked for containment on
# these columns alone (`parties_outside`).
WHOLE_COLUMNS: Mapping[str, str] = {"donor": "origin", "recipient": "destination"}

# The prefix of the axis an identity key outside `IDENTITY_KEY_AXES` names (`identity_side`).
_DECLARED_ROLE_AXIS = "role:"

# A total holding a whole population can leave out this class of party and still
# hold every party a part names. A residual names no party (`dfo_analysis_engine.place_type`).
_NOT_A_PARTY_CLASS = "residual"


class WholeSide(NamedTuple):
    """What one dataset of a whole binds on one role column, for `parties_outside`.

    `bound` are the parties it binds there, none where it leaves the column open.
    `group` is the named set Search states there (`ResolvedGroup`), `None` where it
    states none, and `readable` is false where it states one this release cannot
    read (`block_group`).
    """

    bound: tuple[str, ...]
    group: ResolvedGroup | None = None
    readable: bool = True


def identity_side(key: str) -> str:
    """The axis a role column or a key of an identity's `entities` names
    (`dfo_analysis_engine.place_type.IDENTITY_KEY_AXES`), so `origin`, `financingProvider` and
    `creditor` are one axis. A key outside that table, such as a role dfo-apis
    declares as `reporter`, is an axis of its own, `role:reporter`, compared only
    with parties resolved under that same role. dfo-apis spells a role in letters,
    digits and underscores alone, so the colon keeps a declared role named `place`
    off the place axis."""
    return IDENTITY_KEY_AXES.get(key) or f"{_DECLARED_ROLE_AXIS}{key}"


def open_side_column(axes: Iterable[OpenEntityAxis] | None, role: str) -> str | None:
    """The role column of `axes`, the entity axes a spec block leaves open
    (`open_entity_axes_of`, `SelectedSource.open_entity_axes`), on the side of the
    flow `role` names, one row per party there; `None` where none is open there,
    the block binding that side to a total, or where `role` names no side.

    A whole (`planner.plan.WholeOf`) opening that side reads it open where Search
    leaves it so, as the CRS does over every donor, and an aggregate sums it
    (`planner.plan.WholeSum`). Admission reads the axes off Search's block for the
    whole's pin (`submission.service._whole_sums`), `compile_whole` holds them to
    Search's statement that it summed the side
    (`planner.source_reads._whole_fault`), and the compiler and the whole's coverage
    read them off the source the plan retrieves the whole from
    (`compiler.compile._Build._check_whole_sum`, `planner.plan.whole_on_source`),
    which every answer for the whole's spec_id states, whole request or not. Axes
    that were never read (`None`, a source recorded without the field) say
    nothing of the side, and each reader decides what that means.
    """
    side = flow_side(role)
    if side is None:
        return None
    return next((axis.column for axis in axes or () if flow_side(axis.column) == side), None)


def source_whole_side(source: SelectedSource, column: str) -> WholeSide | None:
    """What `source` binds on the role column `column`: the parties its definition's
    identity binds on that axis (`identity_side`) and the named set it states there.
    `None` where it records no identity, so nothing says what it binds."""
    if source.identity is None:
        return None
    entities = source.identity.get("entities")
    side = identity_side(column)
    bound: list[str] = []
    if isinstance(entities, Mapping):
        for key, refs in entities.items():
            if identity_side(str(key)) != side or not isinstance(refs, list):
                continue
            bound.extend(ref for ref in refs if isinstance(ref, str) and ref not in bound)
    group = next((group for group in source.groups if group.role == column), None)
    return WholeSide(bound=tuple(bound), group=group)


def stated_parties(source: SelectedSource, *, opened: Party | None = None) -> set[str]:
    """The parties `source` states, on every column outside the side `opened`:
    each entity's ref, and each set's ref, published total and registry id."""
    held: set[str] = {
        entity.ref
        for entity in source.entities
        if opened is None or role_party(entity.role) != opened
    }
    for group in source.groups:
        if opened is None or role_party(group.role) != opened:
            held.update(key for key in (group.ref, group.total, group.group_id) if key)
    return held


def with_origin_showing_keys(
    block: Mapping[str, Any], *, origin: Mapping[str, Any]
) -> dict[str, Any]:
    """`block`, a spec block Search answered for an identity with no words, with
    the record of the search that served `origin`, the block it was compiled from.

    A compile, scope switch or unit read posts `origin`'s identity and named sets
    with no words, so its block states no `_bound_refs` and no `_resolved_sources`,
    the two keys that say which refs a search's words named and which source
    constraints it confirmed (`planner.plan.standing_block`). Without them a pin of
    the compiled block names a set by its label alone, which need not be the
    user's words. This copies them from `origin`:

    - a row of `origin`'s `_bound_refs` is carried when the entities it names
      that `origin` binds are the entities it names that `block` binds, and
      there is at least one (`_still_names`). A set's ref, published total and
      registry id count for nothing here: a switch posts `origin`'s sets back
      to Search (`wire_groups`), so `block` states them whatever members it
      binds. A row naming a set by those alone is carried when `block` binds,
      on the set's role column, exactly the members `origin` binds there. A
      switch that keeps the parties keeps every row; one that rebinds a side
      drops that side's rows, and a set's name falls to its label.
    - `origin`'s `_resolved_sources` are carried when `origin` states a
      provenance and `block` states the same one, so a source confirmed for
      one dataset is not read as confirmed for another, or for a block whose
      dataset nobody confirmed.

    A key `block` already states, or a block either side of which is not readable
    as a source (`readable_source`), is left as it is.
    """
    carried = dict(block)
    if carried.get("_bound_refs") and carried.get("_resolved_sources"):
        return carried
    named, compiled = readable_source(origin), readable_source(block)
    if named is None or compiled is None:
        return carried
    if not carried.get("_bound_refs"):
        rows = [row for row in named.bound_refs if _still_names(row, named, compiled)]
        if rows:
            carried["_bound_refs"] = [row.model_dump(mode="json") for row in rows]
    if (
        not carried.get("_resolved_sources")
        and named.resolved_sources
        and named.provenance_ref is not None
        and named.provenance_ref == compiled.provenance_ref
    ):
        carried["_resolved_sources"] = [
            mention.model_dump(mode="json") for mention in named.resolved_sources
        ]
    return carried


def _still_names(row: BoundEntity, origin: SelectedSource, block: SelectedSource) -> bool:
    """Whether `row`, a row of the search that served `origin`, names on `block`
    what it names on `origin` (`with_origin_showing_keys`).

    The entities it names are compared, `origin`'s and `block`'s own, each with
    its role column: equal and not empty. A row naming none, only a set's ref, published total or registry
    id, names each such set `origin` states: `block` has to state the set on the
    same role column and bind there exactly the members `origin` binds, and
    `origin` has to bind at least one.
    """
    named = _named_on_roles(origin, row)
    if named:
        return named == _named_on_roles(block, row)
    groups = [
        group
        for group in origin.groups
        if {group.ref, group.total, group.group_id}.intersection(row.refs)
    ]
    return bool(groups) and all(_same_members(group, origin, block) for group in groups)


def _named_on_roles(source: SelectedSource, row: BoundEntity) -> set[tuple[str, str]]:
    """The (role column, ref) pairs of `source`'s entities that `row` names."""
    return {(entity.role, entity.ref) for entity in source.entities if entity.ref in row.refs}


def _same_members(group: ResolvedGroup, origin: SelectedSource, block: SelectedSource) -> bool:
    """Whether `block` states `group`, a set of `origin`, on its role column, by
    the same ref, total or registry id, and binds there exactly the entities
    `origin` binds, at least one."""
    keys = {group.ref, group.total, group.group_id} - {None}
    if not any(
        other.role == group.role and keys.intersection((other.ref, other.total, other.group_id))
        for other in block.groups
    ):
        return False
    members = {entity.ref for entity in origin.entities if entity.role == group.role}
    return bool(members) and members == {
        entity.ref for entity in block.entities if entity.role == group.role
    }


def named_by_part(
    whole: SelectedSource, part: SelectedSource, *, opened: Party | None
) -> SelectedSource:
    """`whole`, a source Search answered with no words, viewed with the name facts of
    `part`, a source of the same parties Search answered in words, on the parties
    `whole` keeps.

    `whole` is a derived whole's source, viewed with its part's for each reader
    (`compiler.compile.sources_named_by_parts`), or a pin's source resolved again by
    its identity and stored with the rows of the search that found it
    (`translator.discovery._recorded_source`, `translator.discovery._licensed_outcome`).

    A source holds two kinds of fact: the parties its dataset binds (`entities`,
    `groups`), which belong to its spec_id, and which ref a request's words mean
    (`bound_refs`, `entity_refs`), which belong to a search's wording. A whole
    takes its names from its part and its dataset from a request with no words
    (`planner.source_reads.compile_whole`), so its own source states the parties
    and its part's states the names. The view keeps `whole`'s parties and adds,
    after its own, each row of `part.bound_refs` and each `part.entity_refs` entry
    with a ref among the parties `whole` states (an entity's ref, a set's ref,
    published total or registry id) on a column outside the side `opened`, the side
    the whole widens (`planner.plan.whole_side`). The whole's own facts take
    precedence: a part row whose identity or words a row of the whole's binds, and a
    part entry for a name the whole's `entity_refs` holds, are not carried. A part's
    name for a party the whole does not state, as on the side it opens or a side
    Search rebinds to other parties, is not carried either, and reads on the whole's
    own source alone.
    """
    held = stated_parties(whole, opened=opened)
    bound = {key.casefold() for row in whole.bound_refs for key in (row.identity, row.text)}
    rows = [*whole.bound_refs]
    rows.extend(
        row
        for row in part.bound_refs
        if row.identity.casefold() not in bound
        and row.text.casefold() not in bound
        and held.intersection(row.refs)
    )
    refs = {name: ref for name, ref in part.entity_refs.items() if ref in held}
    return whole.model_copy(
        update={"bound_refs": tuple(rows), "entity_refs": {**refs, **whole.entity_refs}}
    )


class Containment(NamedTuple):
    """The parties a part names on a role column that a whole shows are outside it
    (`outside`), and those nothing shows are inside or outside (`unshown`)
    (`parties_outside`)."""

    outside: tuple[str, ...] = ()
    unshown: tuple[str, ...] = ()


def _side_holds(  # noqa: PLR0911 -- one return per way a dataset shows what it holds
    whole: WholeSide, party: str, *, bound_is_exact: bool
) -> bool | None:
    """Whether the dataset `whole` describes holds `party` on its column, `None` where
    nothing shows it (`parties_outside`)."""
    if not whole.bound or party in whole.bound:
        return True
    if not whole.readable:
        return None
    group = whole.group
    if group is None:
        return False if bound_is_exact else None
    if party in group.members:
        return True
    if group.whole_of:
        if (held := party_class(party)) is not None:
            return held in group.whole_of
        classes = set(group.side_classes) - {_NOT_A_PARTY_CLASS}
        return True if classes and classes <= set(group.whole_of) else None
    if group.members or group.total not in whole.bound:
        return False
    return None


def parties_outside(
    named: Iterable[str],
    whole: Sequence[WholeSide],
    *,
    part_group: ResolvedGroup | None,
    part_readable: bool = True,
    bound_is_exact: bool,
) -> Containment:
    """Whether a whole holds each party of `named`, the parties a part binds on one
    role column. `whole` is each dataset the whole reads on that column, and the
    whole holds a party one of them holds. `part_group` is the part's named set on
    the column, and `part_readable` false where it states one this release cannot
    read.

    A dataset binding nothing on the column counts every party its dataset holds
    there, so it holds every party the part names. One binding parties there holds
    those it binds, and of a total it binds, the members Search lists for the group
    naming it on the column (`ResolvedGroup.members`, DAC countries' total). A total
    holding a whole population (`ResolvedGroup.whole_of`) holds every party of its
    classes and no other. It holds the part's party where its ref shows it is of
    one (`party_class`, a country official), and not where its ref shows another.
    It holds a party whose ref shows no class where its classes are every class the
    side publishes (`ResolvedGroup.side_classes`), residuals aside. Where the side
    publishes another class, or Search states no classes for the side but
    residuals, nothing here says which class that party is, so it is unshown. Any
    other party is outside where Search lists the members of the total the dataset
    binds there or reads its group as members, and unshown where the total it binds
    states neither its members nor a whole class. Where the dataset states no group
    there, a party it does not bind is outside where `bound_is_exact` says what it
    binds is all it holds, as for a whole compiled from the part's own dataset, and
    unshown otherwise, since a bound region holds countries no group lists. Where
    its group is not readable, every party it does not bind is unshown.

    A party of the part no dataset of the whole holds is read through the part's
    own group where it is that group's total (the G7's). The whole holds that party
    where it holds every member Search lists for the group, does not where one is
    outside, and nothing shows it does where Search lists no members, or the part's
    group is not readable.
    """

    def holds(party: str) -> bool | None:
        each = [_side_holds(side, party, bound_is_exact=bound_is_exact) for side in whole]
        if True in each:
            return True
        return False if each and all(held is False for held in each) else None

    outside: list[str] = []
    unshown: list[str] = []
    for party in named:
        held = holds(party)
        if held:
            continue
        if not part_readable:
            # The party may be the total of a group nothing here reads.
            held = None
        elif part_group is not None and party == part_group.total:
            each = [holds(member) for member in part_group.members]
            if not each:
                held = None
            elif all(each):
                continue
            else:
                held = False if False in each else None
        (outside if held is False else unshown).append(party)
    return Containment(outside=tuple(outside), unshown=tuple(unshown))


def alternative_definitions(block: Mapping[str, object]) -> dict[str, dict[str, JsonValue]]:
    """The identity of each measure a spec block's `resolved.alternative_measures` offers, by spec_id.

    Each is the block's own identity with its measure axes swapped, over the
    same places and years. An entry whose `definition` states no spec_id or
    identity is left out.
    """
    definitions: dict[str, dict[str, JsonValue]] = {}
    for alternative in _sequence(_mapping(block.get("resolved")).get("alternative_measures")):
        definition = _mapping(alternative.get("definition"))
        spec_id = _text(definition.get("spec_id"))
        identity = _identity(definition.get("identity"))
        if spec_id is not None and identity is not None:
            definitions[spec_id] = identity
    return definitions


# What a whole-population total holds, by flow side and class of party.
_WHOLE_OF_HOLDS: dict[tuple[str, PartyClass], str] = {
    ("origin", "official"): "all official donors",
    ("origin", "private"): "private donors",
    ("destination", "official"): "every recipient country",
    ("destination", "residual"): "aid the source allocates to no single country",
}


def _whole_scope(group: ResolvedGroup) -> str:
    """What `group`'s whole-population total holds, and on the donor side the private
    donors it leaves out when the source publishes some there (`side_classes`). A group
    without `side_classes` says nothing it leaves out, since nothing says what the side
    holds."""
    held = " and ".join(_WHOLE_OF_HOLDS.get((group.role, cls), cls) for cls in group.whole_of)
    if (
        group.role == "origin"
        and "private" in group.side_classes
        and "private" not in group.whole_of
    ):
        return f"{held} (private donors are outside it)"
    return held


def _whole_reading(group: ResolvedGroup, labels: Mapping[str, str]) -> str:
    """The sentence saying `group` is read as the source's total for a whole population."""
    scope = _whole_scope(group)
    if group.total is None:
        return (
            f"The figure for {group.label} adds up the totals the source publishes for "
            f"{scope}, not its members' figures."
        )
    party = labels.get(group.total, group.total)
    subject = (
        group.label if party.casefold() == group.label.casefold() else f"{group.label} are {party}"
    )
    return (
        f"The figures for {subject}, the total the source publishes for {scope}, "
        "not its members' figures added up."
    )


def total_reading(group: ResolvedGroup, labels: Mapping[str, str]) -> str | None:
    """The sentence saying `group` is read as its published total, or `None` when it binds members.

    `labels` maps a ref to its label, so the total party is named as the
    source names it ("Africa, Total") where that differs from the set's
    own name. A group with `whole_of` is read as the source's total for a
    whole population ("Official Donors, Total, the total the source publishes
    for all official donors (private donors are outside it)" where the source
    publishes private donors), or as the sum of such totals when it names no
    single party.
    """
    if group.whole_of:
        return _whole_reading(group, labels)
    if group.total is None:
        return None
    party = labels.get(group.total, group.total)
    named = "" if party.casefold() == group.label.casefold() else f" ({party})"
    return (
        f"The figures for {group.label} are the total the source publishes for the group "
        f"as a whole{named}, not its members' figures added up."
    )


class MembersAnswer(StrEnum):
    """How an answer reads a group bound as its members (`members_reading`).

    `EACH` keeps the column the group sits on, so each member keeps its own
    figure. `SUMMED` adds the members up into one figure, and `COMBINED`
    folds them into one by some other operation, or by one the plan does
    not show is a sum.
    """

    EACH = "each"
    SUMMED = "summed"
    COMBINED = "combined"


def members_reading(group: ResolvedGroup, *, answer: MembersAnswer | None) -> str | None:
    """The sentence saying an answer reads `group` as its members, or `None` when it binds the total.

    `answer` is how the answer reads the members, `None` when the column
    the group sits on is not known. An answer combining the members leaves
    out the residuals Search says the group's total counts beside them
    (`ResolvedGroup.left_out`, "Africa, unallocated by country (DAC)"), named
    as Search names them (`_left_out`). Where Search names none, as for a
    set with no published total, the sentence names none.
    Where Search says the source publishes its own figure for the group
    (`ResolvedGroup.sum_differs`), a second sentence says that figure can
    differ, after every answer's sentence but `EACH`'s, so the residuals' list
    ends with the first.
    """
    if group.reads_total:
        return None
    published = (
        f" The source publishes its own figure for {group.label}, "
        "which can differ from one built from its members."
        if group.sum_differs
        else ""
    )
    if answer is None:
        return f"The figures for {group.label} come from its members' figures.{published}"
    if answer is MembersAnswer.EACH:
        return f"The figures for {group.label} are its members' figures, each on its own."
    built = "adds up" if answer is MembersAnswer.SUMMED else "is computed from"
    return (
        f"The figure for {group.label} {built} its members' figures{_left_out(group)}.{published}"
    )


def _left_out(group: ResolvedGroup) -> str:
    """The clause naming what `group`'s members leave out of its published total,
    empty where Search names nothing left out (`ResolvedGroup.left_out`).

    On the recipient side the residuals are the money the data allocates to no
    single country ("Africa, unallocated by country (DAC)"); on any other side
    they are named as what the group's total counts beside its members.
    """
    if not group.left_out:
        return ""
    what = (
        "what the data allocates to no single country"
        if group.role == "destination"
        else f"what the source's total for {group.label} counts beside them"
    )
    return f" and leaves out {what}: " + "; ".join(group.left_out)


def wire_groups(groups: Sequence[ResolvedGroup]) -> dict[str, dict[str, str]]:
    """`groups` as `resolved.entity_groups` states them, keyed by role column,
    for a resubmit to post beside the identity they stand for (`_groups`).

    `total` is not posted. Search recomputes it from what the role binds,
    and a server that predates the field refuses it. `group_id` is posted
    where set: a set the graph holds no node for, read as its members, is
    kept only through it, with the total its dataset publishes for it.
    """
    return {
        group.role: {
            "label": group.label,
            **({"ref": group.ref} if group.ref else {}),
            **({"group_id": group.group_id} if group.group_id else {}),
        }
        for group in groups
    }


def _sources(blocks: Sequence[Mapping[str, object]]) -> tuple[SelectedSource, ...]:
    return tuple(source_from_spec_block(block) for block in blocks)


def _warnings(
    envelope: Mapping[str, object], part: Mapping[str, object]
) -> tuple[PartWarning, ...]:
    """The request-level warnings, then the part's own, in the order stated."""
    request_level = _sequence(_mapping(envelope.get("diagnostics")).get("warnings"))
    return tuple(
        _warning(warning) for warning in (*request_level, *_sequence(part.get("warnings")))
    )


def _warning(warning: Mapping[str, object]) -> PartWarning:
    # A field the producer left out reads as empty rather than failing the
    # envelope: the warning's presence is the signal, its wording is detail.
    return PartWarning(
        code=warning_code(warning),
        severity=_text(warning.get("severity")) or "",
        message=_text(warning.get("message")) or "",
        spec_id=_text(warning.get("spec_id")),
    )


def _flag(value: object) -> bool | None:
    return value if isinstance(value, bool) else None


def _window(window: Mapping[str, object]) -> Period | None:
    start, end = window.get("start_year"), window.get("end_year")
    if isinstance(start, int) and isinstance(end, int):
        return Period(start=start, end=end)
    return None


def _mapping(value: object) -> Mapping[str, object]:
    return cast(Mapping[str, object], value) if isinstance(value, Mapping) else {}


def _identity(value: object) -> dict[str, JsonValue] | None:
    """The envelope's identity document as the JSON object it is; `None` when there is none."""
    if not isinstance(value, Mapping):
        return None
    return cast(dict[str, JsonValue], dict(cast(Mapping[str, object], value)))


def _sequence(value: object) -> list[Mapping[str, object]]:
    if not isinstance(value, Sequence) or isinstance(value, str):
        return []
    return [cast(Mapping[str, object], item) for item in value if isinstance(item, Mapping)]


def _sequence_of_any(value: object) -> list[object]:
    if not isinstance(value, Sequence) or isinstance(value, str):
        return []
    return list(value)


def _strings(value: object) -> list[str]:
    return [item for item in _sequence_of_any(value) if isinstance(item, str)]


_PARTY_CLASSES: TypeAdapter[tuple[PartyClass, ...]] = TypeAdapter(tuple[PartyClass, ...])
_BOUND_ENTITIES: TypeAdapter[tuple[BoundEntity, ...]] = TypeAdapter(tuple[BoundEntity, ...])


def _party_classes(value: object) -> tuple[PartyClass, ...]:
    """The classes of party `value` lists, none when it lists none.

    Raises:
        pydantic.ValidationError: When it lists a class outside `PartyClass`.
    """
    return _PARTY_CLASSES.validate_python(_strings(value))


def _text(value: object) -> str | None:
    return value if isinstance(value, str) and value else None
