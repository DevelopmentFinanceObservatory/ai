"""Read a `/v2` answer of data-mcp's `search` into the sources a plan can select."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import Any, TypeIs

from common.apis.held_back import HeldBack, held_back_runs_of
from common.apis.identity_view import identity_window
from common.mcp.search_gap import Gap, part_gap
from common.mcp.warning_audience import split_withheld
from common.reading.lists import joined
from pydantic import ValidationError

from harness.plan.search.envelope import (
    ANSWER_ENTRY_KEY,
    EXACT_COVERAGE,
    PROVIDER_ACCOUNT,
    DiscoveryOutcome,
    DiscoveryStatus,
    PartWarning,
    source_from_spec_block,
    warning_code,
)
from harness.plan.search.families import definition_slot_codes
from harness.plan.search.groups import (
    answer_groups,
    mapping,
    name_column,
    sequence,
    strings,
    text,
)
from harness.plan.terms.parties import flow_side
from harness.plan.terms.records import (
    AmbiguousEntityReading,
    AmbiguousSourceReading,
    EntityCandidate,
    EntityKey,
    Period,
    ResolvedSourceMention,
    SourceNameCandidate,
)
from harness.plan.terms.workflow import (
    BoundEntity,
    ElectedMeasure,
    MeasureAlternative,
    OpenAxis,
    OpenEntityAxis,
    ResolvedEntity,
    SelectedSource,
    UnitInForce,
)

_ENTITY_KINDS = frozenset({"provider", "recipient", "place", "creditor", "debtor"})
_ROLE_COLUMNS = {"provider": "origin", "recipient": "destination", "place": "observationAbout"}
_ASKED_SOURCE_ORIGINS = {"asked": "include", "excluded": "exclude"}


UNRESOLVED_REFUSALS = frozenset(
    {
        "source_not_resolved",
        "source_ambiguous",
        "source_code_not_held",
        "source_code_ambiguous",
        "source_code_shares_variable",
        "entity_not_resolved",
        "entity_ambiguous",
        "entity_set_too_large",
        "entity_role_not_admitted",
        "variable_not_resolved",
        "role_not_resolved",
        "unit_not_resolved",
        "timed_out",
    }
)
"""The `no_data` codes of a part whose words the answer could not read, or whose read timed out.
Every other `no_data` code read the words and found no data for them.
"""


def words_unread(part: Mapping[str, object]) -> bool:
    status = part.get("status")
    code = mapping(part.get("refusal")).get("code")
    return status == "unsupported" or (status == "no_data" and code in UNRESOLVED_REFUSALS)


def served_years(part: Mapping[str, object]) -> tuple[int, int] | None:
    coverage = mapping(part.get("coverage"))
    start, end = coverage.get("from"), coverage.get("to")
    return (start, end) if whole(start) and whole(end) else None


def years_beside(part: Mapping[str, object], definition: Mapping[str, Any]) -> str | None:
    """A line counting the members with data in the latest year `part` serves and the years around
    it.
    """
    if (identity_window(definition) or {}).get("kind") != "latest":
        return None
    served = served_years(part)
    recent = sequence(mapping(part.get("coverage")).get("recent_years"))
    sides = [side for side in ("providers", "recipients") if any(side in year for year in recent)]
    if served is None or len(sides) != 1:
        return None
    (side,) = sides
    counts = {
        year["year"]: year[side]
        for year in recent
        if whole(year.get("year")) and whole(year.get(side))
    }
    if served[1] not in counts or len(set(counts.values())) < 2:
        return None
    (newest, count), *others = [
        (f"{year} (served)" if year == served[1] else str(year), held)
        for year, held in counts.items()
    ]
    stated = [f"{count:,} {side} have data for {newest}"]
    return "years: " + ", ".join([*stated, *(f"{held:,} for {year}" for year, held in others)])


def dataset_id(entry: Mapping[str, object]) -> str | None:
    return text(mapping(entry.get("dataset")).get("id"))


def entry_sentence(entry: Mapping[str, object]) -> str | None:
    return text(entry.get("sentence")) or text(entry.get("label"))


def offered_entries(part: Mapping[str, object]) -> list[Mapping[str, Any]]:
    status = part.get("status")
    if status == "candidates":
        offered = sequence(part.get("candidates"))
    elif status == "no_data":
        offered = [
            alternative
            for alternative in sequence(part.get("alternatives"))
            if alternative.get("relation") == "nearest"
        ]
    else:
        offered = []
    return [entry for entry in offered if dataset_id(entry)]


def source_mentions(
    part: Mapping[str, object], *, sent: Sequence[Mapping[str, object]] = ()
) -> list[dict[str, str]]:
    """The sources `part` was asked for or to leave out, as `ResolvedSourceMention` rows.

    The words of `sent` win over the answer's label, so a source the user called "DAC" stays "DAC".
    """
    mentions = []
    for name in sequence(part.get("names")):
        polarity = _ASKED_SOURCE_ORIGINS.get(str(name.get("origin")))
        if name.get("kind") != "source" or polarity is None:
            continue
        label, node = text(name.get("label")), text(name.get("node"))
        mention = {"text": _sent_source(polarity, node, label, sent) or label, "ref": node}
        mentions.append({**{k: v for k, v in mention.items() if v}, "polarity": polarity})
    return mentions


def _sent_source(
    polarity: str, node: str | None, label: str | None, sent: Sequence[Mapping[str, object]]
) -> str | None:
    """The words a source name was asked as, `None` when no row or several fit."""
    rows = [
        row
        for row in sent
        if text(row.get("text"))
        and ("exclude" if row.get("exclude") is True else "include") == polarity
    ]
    for fitting in (
        [row for row in rows if node is not None and text(row.get("ref")) == node],
        rows,
        [row for row in rows if label and str(row.get("text")).casefold() == label.casefold()],
    ):
        if len(fitting) == 1:
            return text(fitting[0].get("text"))
    return None


def _entities(part: Mapping[str, object]) -> list[dict[str, str]]:
    """The parties and places `part` serves, each once by column, node and label.

    A group read as its published total is one party at the total's node.
    """
    names = sequence(part.get("names"))
    expanded = {text(name.get("member_of")) for name in names} - {None}
    totalled = {
        group
        for name in names
        if (group := text(name.get("total_of"))) is not None and group != text(name.get("node"))
    }
    entities: dict[tuple[str, str], dict[str, str]] = {}
    for name in names:
        column = name_column(name, names)
        node = text(name.get("node"))
        if name.get("kind") not in _ENTITY_KINDS or not column or node is None:
            continue
        if node in expanded | totalled or text(name.get("total_of")) in expanded:
            continue
        if name.get("origin") not in ("asked", "served", "assumed"):
            continue
        label = text(name.get("label")) or node
        entities.setdefault((column, node), {"role": column, "ref": node, "label": label})
    return list(entities.values())


def provider_reported(part: Mapping[str, object]) -> bool:
    return any(
        name.get("kind") == "source" and name.get("origin") == "provider_reported"
        for name in sequence(part.get("names"))
    )


def bound_rows(
    part: Mapping[str, object], *, sent: Sequence[Mapping[str, object]] = ()
) -> tuple[BoundEntity, ...]:
    """The parties and places the question's words named that `part` bound, in the part's order.

    A name paired with a row of `sent` takes that row's words and role, and any other its label. A
    set named one by one has its words at its first member's node, so "Ghana and Kenya" would be
    read as Ghana's name, and its label is used instead.
    """
    if not sent:
        return ()
    names = sequence(part.get("names"))
    rows = []
    for name in names:
        node = text(name.get("node"))
        kind = text(name.get("kind"))
        if name.get("origin") != "asked" or kind not in _ENTITY_KINDS or node is None:
            continue
        members = (
            member
            for other in names
            if text(other.get("member_of")) == node and (member := text(other.get("node")))
        )
        words = text(name.get("label")) or node
        row = _sent_row(kind, node, (words,), sent)
        rows.append(
            BoundEntity(
                identity=(text(row.get("name")) if row else None) or node,
                text=(text(row.get("text")) if row else None) or words,
                role=text(row.get("role")) if row else None,
                refs=tuple(dict.fromkeys((node, *members))),
            )
        )
    return tuple(rows)


def _sent_row(
    kind: str, node: str, words: Sequence[str | None], sent: Sequence[Mapping[str, object]]
) -> Mapping[str, object] | None:
    """The row of `sent` a name was asked as, `None` when no row or several fit.

    The answer's names come in no order and state no row, so the node, role or words have to match
    one alone.
    """
    rows = [row for row in sent if text(row.get("text"))]
    fitting = [row for row in rows if _role_fits(text(row.get("role")), kind)]
    stated = {word.casefold() for word in words if word}

    def said(row: Mapping[str, object]) -> bool:
        return any(
            (value := text(row.get(key))) is not None and value.casefold() in stated
            for key in ("text", "name")
        )

    for candidates in (
        [row for row in rows if node in (text(row.get("node")), text(row.get("dcid")))],
        fitting,
        [row for row in fitting if said(row)],
        [row for row in rows if said(row)],
    ):
        if len(candidates) == 1:
            return candidates[0]
    return None


def _role_fits(role: str | None, kind: str) -> bool:
    """Whether an entity row with `role` can be a name of `kind`."""
    if role is None or role.casefold() == kind:
        return True
    side = flow_side(role)
    return side is not None and side == flow_side(kind)


# What the part reads ranks before what was asked, since a part lists the asked source beside the
# one it serves.
_ORIGIN_RANK = {"served": 0, "provider_reported": 0, "asked": 2}


def _facet_labels(part: Mapping[str, object], kind: str) -> dict[str, str]:
    """The nodes `part` names under `kind`, sorted, since the answer's names come in no order.

    Nodes the question only asked for come last, and one it left out never.
    """
    ranked: dict[int, dict[str, str]] = {}
    for name in sequence(part.get("names")):
        node, origin = text(name.get("node")), name.get("origin")
        if origin == "excluded" or name.get("kind") != kind or node is None:
            continue
        labels = ranked.setdefault(_ORIGIN_RANK.get(str(origin), 1), {})
        label = text(name.get("label")) or node
        labels[node] = min(label, labels.get(node, label))
    return dict(sorted(ranked[min(ranked)].items())) if ranked else {}


def named_facet(part: Mapping[str, object], kind: str) -> dict[str, str] | None:
    """The one node `part` names under `kind`, `None` when it names several.

    Picking one of several sources would credit it with another's figures.
    """
    labels = _facet_labels(part, kind)
    if len(labels) != 1:
        return None
    ((node, label),) = labels.items()
    return {"ref": node, "label": label}


def joined_sources(part: Mapping[str, object]) -> str | None:
    served = [
        name
        for name in sequence(part.get("names"))
        if name.get("origin") in ("served", "provider_reported")
    ]
    labels = _facet_labels({"names": served}, "source")
    return joined(list(dict.fromkeys(labels.values()))) if len(labels) > 1 else None


def source_of_answer(
    part: Mapping[str, object],
    *,
    definition: Mapping[str, Any] | None = None,
    sent: Sequence[Mapping[str, object]] = (),
    sent_sources: Sequence[Mapping[str, object]] = (),
) -> SelectedSource:
    """`part`, an answered `/v2` part, as the source a plan selects.

    `definition` is the stored one, since the answer states none.

    Raises:
        ValueError: `part` names no usable dataset id, or `definition` binds a slot no reader reads.
    """
    fields: dict[str, Any] = {
        "spec_id": dataset_id(part),
        "sentence": entry_sentence(part) or "",
        **_own_source_fields(part, sent_sources=sent_sources),
        "bound_refs": bound_rows(part, sent=sent),
    }
    if definition is not None:
        fields["identity"] = dict(definition)
        fields["open_entity_axes"] = _open_entity_axes(
            part, definition, bound={entity.role for entity in fields["entities"]}
        )
        fields["slot_codes"] = definition_slot_codes(definition, part)
        fields["years_beside"] = years_beside(part, definition)
    return _selected_source(fields)


def source_of_offered_entry(
    entry: Mapping[str, object], *, definition: Mapping[str, Any] | None = None
) -> SelectedSource:
    """`entry`, a candidate or alternative, as a source: its dataset and sentence are all it states.

    Raises:
        ValueError: `entry` names no usable dataset id.
    """
    fields: dict[str, Any] = {"spec_id": dataset_id(entry), "sentence": entry_sentence(entry) or ""}
    if definition is not None:
        fields["identity"] = dict(definition)
    return _selected_source(fields)


def _selected_source(fields: dict[str, Any]) -> SelectedSource:
    try:
        return SelectedSource(has_data=fields.pop("has_data", None), **fields)
    except ValidationError as exc:
        raise ValueError(f"the /v2 entry is not usable as a source: {exc}") from exc


def _own_source_fields(
    part: Mapping[str, object], *, sent_sources: Sequence[Mapping[str, object]] = ()
) -> dict[str, Any]:
    coverage = mapping(part.get("coverage"))
    members = mapping(part.get("members"))
    unit, provenance = named_facet(part, "unit"), named_facet(part, "source")
    kind = text(coverage.get("kind"))
    years = served_years(part)
    rows = coverage.get("rows")
    warned = {warning_code(warning) for warning in sequence(part.get("warnings"))}
    return {
        "sums_components": True if "sums_components" in warned else None,
        "splices_components": True if "splices_components" in warned else None,
        "has_data": rows > 0 if whole(rows) else None,
        "coverage_kind": kind,
        "coverage_window": (
            Period(start=years[0], end=years[1]) if years and kind == EXACT_COVERAGE else None
        ),
        "stat_var_member_count": members.get("count") if whole(members.get("count")) else None,
        "served_count": members.get("served") if whole(members.get("served")) else None,
        "open_axes": tuple(
            OpenAxis(
                property=prop,
                summable=axis.get("summable") is True,
                bound=axis.get("bound") is True,
            )
            for axis in sequence(part.get("open_axes"))
            if (prop := text(axis.get("axis")))
        ),
        "stat_var_member_count_exact": (
            members.get("exact") if isinstance(members.get("exact"), bool) else None
        ),
        "entities": tuple(ResolvedEntity(**entity) for entity in _entities(part)),
        "groups": answer_groups(part),
        "unit_ref": unit["ref"] if unit else None,
        "unit_label": unit["label"] if unit else None,
        "unit_in_force": unit_in_force(part),
        "provenance_ref": provenance["ref"] if provenance else None,
        "provenance_label": provenance["label"] if provenance else None,
        "published_tables": joined_sources(part),
        "provenance_account": PROVIDER_ACCOUNT if provider_reported(part) else None,
        "exact_codes": answer_exact_codes(part),
        "resolved_sources": tuple(
            ResolvedSourceMention.model_validate(mention)
            for mention in source_mentions(part, sent=sent_sources)
        ),
        "measure_label": measure_label(part),
        "concept_label": concept_label(part),
        "elected_measure": elected_measure_of(part),
        "provider_counted": next(
            (
                text(alternative.get("label"))
                for alternative in sequence(part.get("alternatives"))
                if alternative.get("relation") == "scope"
                and alternative.get("axis") == "flow_scope"
                and alternative.get("active") is True
            ),
            None,
        ),
    }


def part_entity_roles(part: Mapping[str, object]) -> tuple[str, ...]:
    return tuple(sorted({entity["role"] for entity in _entities(part)}))


def part_open_entity_axes(
    part: Mapping[str, object], definition: Mapping[str, Any] | None
) -> tuple[OpenEntityAxis, ...]:
    """The entity axes `part` leaves open, sorted by column, each with the members it counts on it."""
    bound = set(part_entity_roles(part))
    if definition is not None:
        return _open_entity_axes(part, definition, bound=bound)
    counts: dict[str, int | None] = {}
    for axis in sequence(part.get("entity_axes")):
        column = _ROLE_COLUMNS.get(str(axis.get("role")))
        if column is not None and column not in bound:
            members = axis.get("members")
            counts[column] = members if whole(members) else None
    return tuple(
        OpenEntityAxis(column=column, member_count=count)
        for column, count in sorted(counts.items())
    )


def role_column(role: str) -> str:
    """The role column `role` fills. One dfo-apis declares for a dataset is its column's name."""
    return _ROLE_COLUMNS.get(role, role)


def _open_entity_axes(
    part: Mapping[str, object], definition: Mapping[str, Any], *, bound: Collection[str]
) -> tuple[OpenEntityAxis, ...]:
    """The entity axes `part` leaves open, each with the members it counts on it.

    A role in neither `roles` nor `open_roles` is the total over it only where the part names a
    published one. Otherwise, as for the CRS over providers, the part serves one series per entity,
    so it is open. `open_roles` never lists the place axis.
    """
    counts: dict[str, int | None] = {}
    for axis in sequence(part.get("entity_axes")):
        if (column := _ROLE_COLUMNS.get(str(axis.get("role")))) is not None:
            members = axis.get("members")
            counts[column] = members if whole(members) else None
    roles = definition.get("roles")
    held = {role_column(str(role)) for role in roles} if isinstance(roles, Mapping) else set()
    columns = {axis.column for axis in definition_open_axes(definition, bound=bound)}
    columns |= set(counts) - held - set(bound)
    return tuple(
        OpenEntityAxis(column=column, member_count=counts.get(column)) for column in sorted(columns)
    )


def definition_open_axes(
    definition: Mapping[str, Any], *, bound: Collection[str] = ()
) -> tuple[OpenEntityAxis, ...]:
    """The entity axes `definition` asks for member by member, less those a part's names bind."""
    columns = {role_column(role) for role in strings(definition.get("open_roles"))}
    return tuple(OpenEntityAxis(column=column) for column in sorted(columns - set(bound)))


def block_source(
    block: Mapping[str, Any], *, definition: Mapping[str, Any] | None = None
) -> SelectedSource:
    """The source `block` states.

    Raises:
        ValueError: The block does not read as a source.
    """
    part = block.get(ANSWER_ENTRY_KEY)
    if not isinstance(part, Mapping) or part.get("status") is None:
        return source_from_spec_block(block)
    return source_from_spec_block(block, definition=definition)


def answer_exact_codes(part: Mapping[str, object]) -> tuple[str, ...]:
    """The publisher codes `part` states as `exact`. Any other code proves nothing about the
    dataset.
    """
    codes = (
        text(name.get("text"))
        for name in sequence(part.get("names"))
        if name.get("kind") == "code" and name.get("exact") is True
    )
    return tuple(dict.fromkeys(code.strip().upper() for code in codes if code and code.strip()))


def measure_label(part: Mapping[str, object]) -> str | None:
    names = [
        name
        for name in sequence(part.get("names"))
        if name.get("kind") == "measure"
        and name.get("origin") != "excluded"
        and text(name.get("label"))
    ]
    held = [name for name in names if text(name.get("node"))] or names
    labels = {text(name.get("label")) for name in held}
    return labels.pop() if len(labels) == 1 else None


_COUNTED_HOW = frozenset({"how:financialFlowType", "how:nettingBasis"})


def concept_label(part: Mapping[str, object]) -> str | None:
    """What the dataset counts within its measure, in words.

    Slot names come before a scope option's concept, which may name a grouping by one of its members
    ("health" for "health and population policy").
    """
    labels = {
        label
        for name in sequence(part.get("names"))
        if name.get("kind") == "slot"
        and name.get("origin") != "excluded"
        and name.get("about") not in _COUNTED_HOW
        and (label := text(name.get("label")))
    }
    if labels:
        return ", ".join(sorted(labels))
    return next(
        (
            concept
            for alternative in sequence(part.get("alternatives"))
            if alternative.get("relation") == "scope"
            and alternative.get("active") is True
            and (concept := text(alternative.get("concept")))
        ),
        None,
    )


def measure_alternatives(part: Mapping[str, object]) -> tuple[MeasureAlternative, ...]:
    return tuple(
        MeasureAlternative(spec_id=spec_id, label=alt_label, axis=axis)
        for alternative in sequence(part.get("alternatives"))
        if alternative.get("relation") == "measure"
        and (spec_id := dataset_id(alternative))
        and (alt_label := text(alternative.get("label")))
        and (axis := text(alternative.get("axis")))
    )


def elected_measure_of(part: Mapping[str, object]) -> ElectedMeasure | None:
    label = measure_label(part)
    if label is None:
        return None
    return ElectedMeasure(label=label, alternatives=measure_alternatives(part))


def entry_block(entry: Mapping[str, object]) -> dict[str, Any]:
    block: dict[str, Any] = {"spec_id": dataset_id(entry), ANSWER_ENTRY_KEY: dict(entry)}
    if mentions := source_mentions(entry):
        block["_resolved_sources"] = mentions
    return block


def whole(value: object) -> TypeIs[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def part_warnings(
    answer: Mapping[str, object], part: Mapping[str, object]
) -> list[Mapping[str, Any]]:
    return [*sequence(answer.get("warnings")), *sequence(part.get("warnings"))]


def answered_gap(answer: Mapping[str, object], part: Mapping[str, object]) -> Gap:
    own, _ = split_withheld(part_warnings(answer, part), offered_entries(part))
    code = text(mapping(part.get("refusal")).get("code"))
    return part_gap(code, [warning_code(warning) for warning in own])


def outcome_from_answer(
    answer: Mapping[str, object],
    *,
    entities: Sequence[EntityKey] = (),
    request: Mapping[str, object] | None = None,
) -> DiscoveryOutcome:
    """Read a single-part `/v2` answer into a `DiscoveryOutcome`.

    Raises:
        ValueError: The answer does not have one part of a documented status, or a `definite` part
            names no dataset.
    """
    parts = sequence(answer.get("parts"))
    if len(parts) != 1:
        raise ValueError(f"search answered {len(parts)} parts; discovery asks one part per call")
    part = parts[0]
    raw_status = part.get("status")
    try:
        status = DiscoveryStatus(str(raw_status))
    except ValueError as exc:
        raise ValueError(f"search answered with an unrecognised status {raw_status!r}") from exc
    offered = offered_entries(part)
    own, withheld = split_withheld(part_warnings(answer, part), offered)
    stated = [(warning, dataset_id(warning)) for warning in own]
    stated += [(w, dataset_id(e)) for e, w in zip(offered, withheld, strict=True) if w]
    warnings = tuple(
        PartWarning(
            code=warning_code(warning),
            severity=text(warning.get("severity")) or "",
            message=text(warning.get("detail")) or "",
            spec_id=spec_id,
        )
        for warning, spec_id in stated
    )
    if status is DiscoveryStatus.DEFINITE:
        if dataset_id(part) is None:
            raise ValueError("a definite search part names no dataset")
        asked = request or {}
        source = source_of_answer(
            part,
            sent=sequence(asked.get("entities")),
            sent_sources=sequence(asked.get("sources")),
        )
        read: tuple[SelectedSource, ...] = (source,)
        blocks: tuple[dict[str, Any], ...] = (_with_asked(entry_block(part), source),)
    else:
        read = tuple(source_of_offered_entry(entry) for entry in offered)
        blocks = tuple(entry_block(entry) for entry in offered)
    refusal = mapping(part.get("refusal"))
    code = text(refusal.get("code"))
    no_data = status is DiscoveryStatus.NO_DATA
    return DiscoveryOutcome(
        status=status,
        sources=read,
        blocks=blocks,
        detail=text(refusal.get("detail")) or code,
        reason=code if no_data else None,
        gap=answered_gap(answer, part) if no_data else None,
        warnings=warnings,
        ambiguous_sources=(
            ambiguous_source_readings(refusal) if no_data and code in SOURCE_AMBIGUITY_CODES else ()
        ),
        ambiguous_entities=(
            ambiguous_entity_readings(refusal, entities=entities)
            if no_data and code == ENTITY_AMBIGUITY
            else ()
        ),
    )


def _with_asked(block: dict[str, Any], source: SelectedSource) -> dict[str, Any]:
    if source.bound_refs:
        block["_bound_refs"] = [row.model_dump(mode="json") for row in source.bound_refs]
    if source.resolved_sources:
        block["_resolved_sources"] = [
            mention.model_dump(mode="json", exclude_none=True)
            for mention in source.resolved_sources
        ]
    return block


SOURCE_AMBIGUITY_CODES = frozenset({"source_ambiguous", "source_code_ambiguous"})
ENTITY_AMBIGUITY = "entity_ambiguous"


def _edit_asks(refusal: Mapping[str, object]) -> list[tuple[str, Mapping[str, Any]]]:
    asks = []
    for alternative in sequence(refusal.get("alternatives")):
        parts = sequence(mapping(alternative.get("ask")).get("parts"))
        label = text(alternative.get("label"))
        if alternative.get("relation") == "edit" and label and len(parts) == 1:
            asks.append((label, parts[0]))
    return asks


def ambiguous_entity_readings(
    refusal: Mapping[str, object], *, entities: Sequence[EntityKey]
) -> tuple[AmbiguousEntityReading, ...]:
    """The readings of each entity an `entity_ambiguous` refusal could not tie to one graph node.

    A row is known by its position, so two written alike stay two. One with the same node in every
    alternative was pinned by the ask, and gives no reading.
    """
    rows: dict[int, dict[str, str]] = {}
    for label, ask in _edit_asks(refusal):
        for position, row in enumerate(sequence(ask.get("entities"))):
            if position < len(entities) and (node := text(row.get("node"))):
                rows.setdefault(position, {}).setdefault(node, label)
    return tuple(
        AmbiguousEntityReading(
            text=entities[position].name,
            entity=entities[position],
            candidates=tuple(
                EntityCandidate(ref=node, label=label) for node, label in nodes.items()
            ),
        )
        for position, nodes in sorted(rows.items())
        if len(nodes) > 1
    )


def ambiguous_source_readings(refusal: Mapping[str, object]) -> tuple[AmbiguousSourceReading, ...]:
    """The readings of each source wording, or publisher code, a refusal could not tie to one
    source.

    A mention is known by its wording and whether it is excluded. One with a single node in every
    alternative was pinned by the ask, and gives no reading.
    """
    wordings: dict[tuple[str, bool], dict[str, str]] = {}
    for label, ask in _edit_asks(refusal):
        for mention in sequence(ask.get("sources")):
            wording = text(mention.get("text")) or text(ask.get("code"))
            if wording and (node := text(mention.get("node"))):
                key = (wording, mention.get("exclude") is True)
                wordings.setdefault(key, {}).setdefault(node, label)
    return tuple(
        AmbiguousSourceReading(
            text=wording,
            candidates=tuple(
                SourceNameCandidate(ref=node, label=label) for node, label in nodes.items()
            ),
        )
        for (wording, _), nodes in wordings.items()
        if len(nodes) > 1
    )


def pin_block_held_back(block: Mapping[str, Any] | None) -> tuple[HeldBack, ...]:
    """The runs of years the part in `block` states its sources hold back. An unreadable run is
    dropped.
    """
    part = (block or {}).get(ANSWER_ENTRY_KEY)
    coverage = part.get("coverage") if isinstance(part, Mapping) else None
    spec_id = (block or {}).get("spec_id")
    return held_back_runs_of(
        coverage if isinstance(coverage, Mapping) else {},
        label=spec_id if isinstance(spec_id, str) else None,
    )


def unit_in_force(part: Mapping[str, object]) -> UnitInForce | None:
    """The unit `part` is served in, `None` where it does not state it."""
    active = next(
        (
            alternative
            for alternative in sequence(part.get("alternatives"))
            if alternative.get("relation") == "scope"
            and alternative.get("axis") == "unit"
            and alternative.get("active") is True
        ),
        None,
    )
    stated = mapping(mapping(active.get("params")).get("unit")) if active is not None else {}
    if not stated:
        return None
    try:
        return UnitInForce.model_validate(
            {key: stated[key] for key in ("currency", "prices", "base_year") if key in stated}
        )
    except ValidationError:
        return None
