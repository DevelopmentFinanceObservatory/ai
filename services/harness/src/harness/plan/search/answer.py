"""Reads a `/v2` answer of data-mcp's `search` into the sources a plan can select.

data-mcp's `search` answers with dfo-apis' route 4 answer under `SEARCH_ANSWER_META_KEY`: one entry in `parts` per part asked, each with
its own `status`, a `definite` part naming its `dataset`, a `candidates` part its
`candidates`, and a `no_data` or `unsupported` part its `refusal`. `source_of_answer`
reads a part, and `source_of_offered_entry` one entry it offers, as a `SelectedSource` from the answer's own
members and the dataset's stored definition, and `outcome_from_answer` reads the one
part discovery asks into a `DiscoveryOutcome`, with the readings of an ambiguous
entity or source its refusal offers (`ambiguous_entity_readings`,
`ambiguous_source_readings`). `words_unread`
and `served_years` read a part's refusal and coverage.

`spec_block_view` puts a `/v2` part, and `offered_block_view` a candidate or
alternative it offers, in the resolve envelope's block shape
for the readers of stored blocks (the orchestrator's searches, fetch, pins and cards)
until they read the part itself. It copies only what the answer states and keeps the
`/v2` entry whole under `ANSWER_ENTRY_KEY`; every member of the block the answer has
no counterpart for, `definition.identity` and the scope choices among them, is left
out, which those readers read as unknown.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import Any, TypeIs

from common.apis.held_back import HeldBack, held_back_runs_of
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

# The `/v2` name kinds that name a party or a place, whose `about` names the column.
_ENTITY_KINDS = frozenset({"provider", "recipient", "place", "creditor", "debtor"})
# The role column each public entity role of a part's `entity_axes` names.
_ROLE_COLUMNS = {"provider": "origin", "recipient": "destination", "place": "observationAbout"}
# The name origins of a source the part was asked for, and of one it was asked to leave out.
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
"""The route 4 refusal codes of a `no_data` part whose words the answer could not read:
a source, code, entity, role, unit or variable it resolved to nothing or to several, and
a read cut off by its deadline. The contract's problem registry gives each `in_answer`
with action `fix`, or `retry` for `timed_out`. Every other `no_data` refusal read the
words and found no data for them."""


def words_unread(part: Mapping[str, object]) -> bool:
    """Whether `part` refused an ask it could not read: `unsupported`, or `no_data` with
    a refusal in `UNRESOLVED_REFUSALS`."""
    status = part.get("status")
    code = mapping(part.get("refusal")).get("code")
    return status == "unsupported" or (status == "no_data" and code in UNRESOLVED_REFUSALS)


def served_years(part: Mapping[str, object]) -> tuple[int, int] | None:
    """The first and last years `part`'s coverage states it serves; `None` when it
    states either not as a whole year."""
    coverage = mapping(part.get("coverage"))
    start, end = coverage.get("from"), coverage.get("to")
    return (start, end) if whole(start) and whole(end) else None


def dataset_id(entry: Mapping[str, object]) -> str | None:
    """The id of the dataset a `/v2` part, candidate or alternative names."""
    return text(mapping(entry.get("dataset")).get("id"))


def entry_sentence(entry: Mapping[str, object]) -> str | None:
    """The sentence a `/v2` part or candidate states, else an alternative's label."""
    return text(entry.get("sentence")) or text(entry.get("label"))


def offered_entries(part: Mapping[str, object]) -> list[Mapping[str, Any]]:
    """The entries `part` offers in place of one dataset, each naming its dataset: a
    `candidates` part's candidates, a `no_data` part's nearest alternatives, and none on
    any other status."""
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
    """The sources `part`'s names say it was asked for or asked to leave out, each as a
    `ResolvedSourceMention` row: the words the search sent for it as `text`
    (`_sent_source`), else its label, its node as `ref`, and its polarity.

    `sent` are the source rows the part was asked with (`text`, and `ref` and
    `exclude` where stated), so a source the user called "DAC" keeps "DAC" where the
    answer labels it "OECD DAC2a"."""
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
    """The words of the row of `sent` a source name of `polarity` was asked as: the one
    row of that polarity stating its `node` as `ref`, else the one row of that polarity,
    else the one whose words are its `label`, case-folded. `None` when no row or several
    fit, since the answer's names come in no order and state no row."""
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
    """The parties and places `part`'s names say it serves, each once by the column it
    fills (`name_column`), its node and its label; asked names stand for served ones.
    A group the part reads as its members (a node a name's `member_of` states) is no
    party it serves; its members are. A group read as the total its dataset publishes
    (`total_of`) is one party, the total at the total's own node."""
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
    """Whether the source `part` serves is a table of the provider's own report of its
    flows: a `source` name of origin `provider_reported`, as the OECD and ONE aid tables
    are named."""
    return any(
        name.get("kind") == "source" and name.get("origin") == "provider_reported"
        for name in sequence(part.get("names"))
    )


def bound_rows(
    part: Mapping[str, object], *, sent: Sequence[Mapping[str, object]] = ()
) -> tuple[BoundEntity, ...]:
    """The parties and places the question's words named that `part` bound, one
    `BoundEntity` per name of origin `asked` stating a node, in the part's order, its
    refs the node followed, for a set the part reads as its members, by each name whose
    `member_of` is that node. A name of a kind that is no party or place, and every
    name the answer assumed, served or the question left out, is no row.

    `sent` are the entity rows the part was asked with, in row order, each as a search
    request states it: `text`, and `name`, `role` and the node it pins (`node`, or
    `dcid` as data-mcp's `search` takes it) where stated. A name paired with a row
    (`_sent_row`) takes the row's words as its text and the row's role: "G7" for the
    set the answer names "Group of Seven". Its identity is the `name` the row states,
    else the name's node. A name no row is paired with takes its label, the words that
    name it. A token's words are no name's: a set the question named one by one holds
    its words at its first member's node, "Ghana and Kenya" at Ghana's, and that
    member's label is its own name, "Ghana", even where the member is a group. A part
    asked with no entity rows, as an answer to an identity or an edit is, states no
    words of the asker's and binds no rows, so a block compiled from another keeps that
    block's rows (`harness.plan.search.envelope.with_origin_showing_keys`).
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
    """The row of `sent` a name of `kind` at `node`, stated in `words`, was asked as:
    the one row pinning `node`, else the one row whose role fits `kind` (`_role_fits`),
    else the one row, of those or of all, whose text or name is one of `words`,
    case-folded. `None` when no row or several fit, since the answer's names come in no
    order and state no row."""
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
    """Whether an entity row sent with `role`, `None` when unstated, can be a name of
    `kind`: an unstated role fits every kind, and a stated one fits its own kind and a
    kind on its side of the flow (`flow_side`)."""
    if role is None or role.casefold() == kind:
        return True
    side = flow_side(role)
    return side is not None and side == flow_side(kind)


# A name's origin ranks it among the names of one kind: what the part reads before what
# the question asked, since a part lists the asked source beside the one it serves.
_ORIGIN_RANK = {"served": 0, "provider_reported": 0, "asked": 2}


def _facet_labels(part: Mapping[str, object], kind: str) -> dict[str, str]:
    """The nodes `part` names under `kind`, each with its label, sorted by node: those it
    serves or reports from the provider, else those of any other origin, and those the
    question asked only when no other is named. A node the part was asked to leave out is
    none of them. The answer's names come in no order, so none stands before another."""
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
    """The `ref` and `label` of the one node `part` names under `kind` (`_facet_labels`),
    `None` when it names none or several, since picking one of several sources would credit
    it with another's figures."""
    labels = _facet_labels(part, kind)
    if len(labels) != 1:
        return None
    ((node, label),) = labels.items()
    return {"ref": node, "label": label}


def joined_sources(part: Mapping[str, object]) -> str | None:
    """The labels of the sources `part` serves or reports from the provider, joined in the
    order of their nodes ("OECD DAC1 and OECD DAC2a"), where it serves several and so names
    no single one (`named_facet`); `None` otherwise. A source the part was only asked for
    is none of them."""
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
    """`part`, an answered `/v2` part, as the source a plan selects, read from the
    answer's own members.

    The source is the dataset `part` names, with its sentence, its coverage (`kind`, and the served years as `coverage_window` on an
    `exact` coverage), whether it has rows, its members' count, its parties and places,
    the named sets it reads as their members (`answer_groups`), unit and source from
    its names, with the source's account where it is the provider's own report
    (`provider_reported`), the publisher codes it is exactly
    (`answer_exact_codes`), the sources it was asked for or to leave out, and the
    measure it serves with the other measures it offers (`elected_measure`), and the
    label of the provider option its scope alternatives hold active (`provider_counted`).
    Its `measure_label` is the label of its measure name (`measure_label`), and its
    `concept_label` what the dataset counts within that measure (`concept_label`).
    Its warnings say
    where the mint sums or splices the series' components (`sums_components`,
    `splices_components`). The answer states no definition: `definition`, the one
    dfo-apis stores for the dataset
    (`harness.plan.search.dataset_definition.read_dataset_definition`), is the source's
    `identity` when given, the roles it asks for member by member, and those the part
    counts entities on that it binds none of, are the part's open entity axes
    (`_open_entity_axes`), each with the members the part counts on it (`entity_axes`), and
    the codes each slot it binds admits are its `slot_codes`
    (`harness.plan.search.families.definition_slot_codes`).
    `sent` are the entity rows the part was asked with, in row order; the part's
    `bound_refs` are the rows it bound for them (`bound_rows`). A part asked with no
    words, as an answer to an identity is, binds none. `sent_sources` are the source
    rows it was asked with, whose words its source mentions keep (`source_mentions`).

    Raises:
        ValueError: If `part` names no dataset id a source takes, or `definition` binds
            a slot in a form no reader reads (`families.UnreadSlotBindingError`), which
            every caller reads as a part no source can be read from.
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
    return _selected_source(fields)


def source_of_offered_entry(
    entry: Mapping[str, object], *, definition: Mapping[str, Any] | None = None
) -> SelectedSource:
    """`entry`, a candidate or alternative a `/v2` part offers, as the source a plan
    selects: the dataset it names with its sentence, the only things an offered entry
    states. `definition`, the one dfo-apis stores for the dataset, is the source's
    `identity` when given.

    Raises:
        ValueError: If `entry` names no dataset id a source takes.
    """
    fields: dict[str, Any] = {"spec_id": dataset_id(entry), "sentence": entry_sentence(entry) or ""}
    if definition is not None:
        fields["identity"] = dict(definition)
    return _selected_source(fields)


def _selected_source(fields: dict[str, Any]) -> SelectedSource:
    """`fields` as a `SelectedSource`, its `has_data` read where stated.

    Raises:
        ValueError: If the fields do not validate as a source.
    """
    try:
        return SelectedSource(has_data=fields.pop("has_data", None), **fields)
    except ValidationError as exc:
        raise ValueError(f"the /v2 entry is not usable as a source: {exc}") from exc


def _own_source_fields(
    part: Mapping[str, object], *, sent_sources: Sequence[Mapping[str, object]] = ()
) -> dict[str, Any]:
    """What a `/v2` part states of its own dataset, as `SelectedSource` fields."""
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
    """The role columns `part`, a definite `/v2` part, binds parties or places on
    (`origin`, `destination`, `observationAbout`), sorted."""
    return tuple(sorted({entity["role"] for entity in _entities(part)}))


def part_open_entity_axes(
    part: Mapping[str, object], definition: Mapping[str, Any] | None
) -> tuple[OpenEntityAxis, ...]:
    """The entity axes `part`, a definite `/v2` part, leaves open, sorted by column,
    each with the members the part's `entity_axes` count on it (`None` where they count
    none). Read with `definition`, its dataset's stored definition, they are the roles
    the definition asks for member by member and those the part counts entities on
    that the definition binds none of (`_open_entity_axes`), as `source_of_answer`
    reads them; with no definition read, the roles the part's `entity_axes` count. A
    column the part's names bind (`part_entity_roles`) is not open."""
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
    """The role column the public entity role `role` of a `/v2` definition or part fills
    (`_ROLE_COLUMNS`); a role outside that table, one dfo-apis declares for a dataset of
    its own, is a column of its own name."""
    return _ROLE_COLUMNS.get(role, role)


def _open_entity_axes(
    part: Mapping[str, object], definition: Mapping[str, Any], *, bound: Collection[str]
) -> tuple[OpenEntityAxis, ...]:
    """The entity axes `part` leaves open, each with the members the part's
    `entity_axes` count on it, `None` where it counts none: the roles `definition` asks
    for member by member (`definition_open_axes`), and each role the part counts
    entities on (`entity_axes`) that neither the definition's `roles` nor the part's
    names bind. A role in neither `roles` nor `open_roles` reads as the total over it
    only where the dataset publishes one, which the part then names; where it
    publishes none, as the CRS publishes no total over providers, and on the place
    axis, which `open_roles` never lists, the part counts the role's entities and
    serves one series each."""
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
    """The entity axes a `/v2` dataset whose stored definition is `definition` leaves
    open: each public role its `open_roles` asks for member by member, as the role
    column it fills (`_ROLE_COLUMNS`), sorted, with no member count, which the
    definition does not state. A role outside that table, one dfo-apis declares for a
    dataset of its own, is a column of its own name. A column a part's names bind
    (`bound`) is not open. A role in neither `roles` nor `open_roles` reads as the total
    over that role, so it is bound to that total and not open."""
    columns = {role_column(role) for role in strings(definition.get("open_roles"))}
    return tuple(OpenEntityAxis(column=column) for column in sorted(columns - set(bound)))


def block_source(
    block: Mapping[str, Any], *, definition: Mapping[str, Any] | None = None
) -> SelectedSource:
    """The source `block`, a held spec block, states (`source_from_spec_block`): for a
    block keeping a `/v2` part (`ANSWER_ENTRY_KEY`, an entry stating its `status`), the
    part read with the definition dfo-apis stores for its dataset, with the rows of the
    search that carried it (`_bound_refs`, which `harness.pipeline.answer_digest`
    writes) as its `bound_refs`; for a block keeping an entry the part offers, its
    dataset and sentence.

    Raises:
        ValueError: If the block does not read as a source.
    """
    part = block.get(ANSWER_ENTRY_KEY)
    if not isinstance(part, Mapping) or part.get("status") is None:
        return source_from_spec_block(block)
    return source_from_spec_block(block, definition=definition)


def answer_exact_codes(part: Mapping[str, object]) -> tuple[str, ...]:
    """The publisher codes `part`'s code names state with `exact` true, stripped and
    upper-cased, in answer order, as the resolve route's `exact_codes` reads them. A code
    name with any other `exact` proves nothing about the dataset."""
    codes = (
        text(name.get("text"))
        for name in sequence(part.get("names"))
        if name.get("kind") == "code" and name.get("exact") is True
    )
    return tuple(dict.fromkeys(code.strip().upper() for code in codes if code and code.strip()))


def measure_label(part: Mapping[str, object]) -> str | None:
    """The label of the measure `part` serves: the one label its `measure` names that state
    a node hold, else the one its `measure` names hold. `None` when no name states the
    measure, or several labels are left. A part that serves another measure than the one
    asked names the asked one too, with no node, and its names come in no order."""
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


# What a `slot` name is `about` where it says how a flow is counted: at which stage, and
# net or gross.
_COUNTED_HOW = frozenset({"how:financialFlowType", "how:nettingBasis"})


def concept_label(part: Mapping[str, object]) -> str | None:
    """What the dataset `part` serves counts within its measure, in words: the labels of
    its `slot` names, which name every code the dataset binds ("health and population
    policy, programme, and reproductive health"), else the concept an active scope option
    states. The names come first, since an option's concept may name a grouping by one of
    its members ("health" for both). The stage of a flow and its netting are left out: they
    are how it is counted, which the measure says. `None` when the part states neither."""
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
    """Each `measure` alternative `part` offers, another measure on the axis it names,
    in the part's order. An alternative naming no axis or dataset offers nothing to
    switch to and is left out."""
    return tuple(
        MeasureAlternative(spec_id=spec_id, label=alt_label, axis=axis)
        for alternative in sequence(part.get("alternatives"))
        if alternative.get("relation") == "measure"
        and (spec_id := dataset_id(alternative))
        and (alt_label := text(alternative.get("label")))
        and (axis := text(alternative.get("axis")))
    )


def elected_measure_of(part: Mapping[str, object]) -> ElectedMeasure | None:
    """The measure `part` serves (`measure_label`), with each `measure` alternative it
    offers as another measure (`measure_alternatives`); `None` when no name states the
    measure."""
    label = measure_label(part)
    if label is None:
        return None
    return ElectedMeasure(label=label, alternatives=measure_alternatives(part))


def spec_block_view(part: Mapping[str, object]) -> dict[str, Any]:
    """`part`, an answered `/v2` part, in the resolve envelope's spec block shape, for
    the readers that read blocks.

    The block holds the dataset id as `spec_id`, the sentence as
    `resolved.rendered_sentence`, the part's coverage (`kind`, the served years as
    `window`, and `has_data` from its row count), its members' count, its parties and
    places, unit and source from its names, and the sources it was asked for or to leave
    out under `_resolved_sources`. `part` is kept whole under `ANSWER_ENTRY_KEY`.
    """
    block = _block_view(part, _part_facts(part))
    if mentions := source_mentions(part):
        block["_resolved_sources"] = mentions
    return block


def offered_block_view(entry: Mapping[str, object]) -> dict[str, Any]:
    """`entry`, a candidate or alternative a `/v2` part offers, in the resolve envelope's
    spec block shape: the dataset id as `spec_id` and the sentence as
    `resolved.rendered_sentence`, the only things an offered entry states, with `entry`
    kept whole under `ANSWER_ENTRY_KEY`."""
    return _block_view(entry, {})


def _block_view(entry: Mapping[str, object], facts: Mapping[str, Any]) -> dict[str, Any]:
    """`entry` in the resolve envelope's spec block shape, its `resolved` holding the
    sentence and then `facts`."""
    resolved: dict[str, Any] = {}
    if sentence := entry_sentence(entry):
        resolved["rendered_sentence"] = sentence
    resolved.update(facts)
    return {"spec_id": dataset_id(entry), "resolved": resolved, ANSWER_ENTRY_KEY: dict(entry)}


def _part_facts(part: Mapping[str, object]) -> dict[str, Any]:
    """What a `/v2` part states of its own dataset, under the resolve envelope's keys."""
    facts: dict[str, Any] = {}
    coverage = mapping(part.get("coverage"))
    if coverage:
        read: dict[str, Any] = {}
        if kind := text(coverage.get("kind")):
            read["kind"] = kind
        start, end = coverage.get("from"), coverage.get("to")
        if whole(start) and whole(end):
            read["window"] = {"start_year": start, "end_year": end}
        if whole(rows := coverage.get("rows")):
            read["has_data"] = rows > 0
        facts["coverage"] = read
    members = mapping(part.get("members"))
    if whole(member_count := members.get("count")):
        facts["stat_vars"] = {
            "member_count": member_count,
            "member_count_exact": members.get("exact") is not False,
        }
    if entities := _entities(part):
        facts["entities"] = entities
    facets = {
        key: facet
        for key, kind in (("unit", "unit"), ("provenance", "source"))
        if (facet := named_facet(part, kind)) is not None
    }
    if facets:
        facts["facets"] = facets
    return facts


def whole(value: object) -> TypeIs[int]:
    """Whether `value` is a whole number; a JSON `true` is none."""
    return isinstance(value, int) and not isinstance(value, bool)


def part_warnings(
    answer: Mapping[str, object], part: Mapping[str, object]
) -> list[Mapping[str, Any]]:
    """The answer's own warnings, then `part`'s, as the answer states them."""
    return [*sequence(answer.get("warnings")), *sequence(part.get("warnings"))]


def answered_gap(answer: Mapping[str, object], part: Mapping[str, object]) -> Gap:
    """Why `part` of `answer` has no series (`common.mcp.search_gap.part_gap`), read from
    its refusal and the warnings that concern the part itself."""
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

    A `definite` part is one source, a `candidates` part one per candidate and a
    `no_data` part one per nearest alternative, each read from the answer
    (`source_of_answer`, `source_of_offered_entry`), beside its block
    (`spec_block_view`, `offered_block_view`) for the readers that read blocks. A
    `no_data` or `unsupported` part's refusal code is the outcome's `reason` (`no_data`
    only), its detail the outcome's `detail`, and why it has no series the outcome's `gap`
    (`answered_gap`, `no_data` only). Each warning names the dataset it is about
    as its `spec_id`, and the part's are followed by those that an offered entry's figures
    are withheld (`common.mcp.warning_audience.split_withheld`). A `no_data` part refused
    `entity_ambiguous` states its readings as `ambiguous_entities`
    (`ambiguous_entity_readings`, each about the one of `entities`, the entity rows the
    part was asked with in row order, at its row), and one refused `source_ambiguous`
    or `source_code_ambiguous` as `ambiguous_sources` (`ambiguous_source_readings`).
    `request` is the search part the answer answers, where the caller sent one: a
    `definite` source binds the rows its part bound for the request's `entities`
    (`bound_rows`), and its source mentions keep the words of the request's `sources`
    (`source_mentions`); its block holds both, under `_bound_refs` and
    `_resolved_sources`.

    Raises:
        ValueError: If the answer does not carry exactly one part, the part's status is
            not one `search` documents, or a `definite` part names no dataset.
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
        blocks: tuple[dict[str, Any], ...] = (_with_asked(spec_block_view(part), source),)
    else:
        read = tuple(source_of_offered_entry(entry) for entry in offered)
        blocks = tuple(offered_block_view(entry) for entry in offered)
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
    """`block` holding what `source`, read from the same entry, kept of the words sent:
    its rows under `_bound_refs` and its source mentions under `_resolved_sources`, as
    `harness.plan.search.envelope.source_from_spec_block` reads them; a key `source`
    holds none of is left as it is."""
    if source.bound_refs:
        block["_bound_refs"] = [row.model_dump(mode="json") for row in source.bound_refs]
    if source.resolved_sources:
        block["_resolved_sources"] = [
            mention.model_dump(mode="json", exclude_none=True)
            for mention in source.resolved_sources
        ]
    return block


# The refusal codes of a part whose source wording, or publisher code, several sources
# answer, and of one whose entity wording several graph nodes answer.
SOURCE_AMBIGUITY_CODES = frozenset({"source_ambiguous", "source_code_ambiguous"})
ENTITY_AMBIGUITY = "entity_ambiguous"


def _edit_asks(refusal: Mapping[str, object]) -> list[tuple[str, Mapping[str, Any]]]:
    """Each `edit` alternative of `refusal` that re-asks one part, as its label and
    that part, in the refusal's order. An edit stating no label or no one part offers
    no reading and is left out."""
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
    """The readings of each entity an `entity_ambiguous` refusal could not tie to one
    graph node, from its `edit` alternatives.

    Each alternative re-asks the part with one entity row set to one `node`, labelled
    by that reading. A row is known by its position, so two rows written alike stay two
    ("aid from Congo to Congo"), and the row at position `i` is `entities[i]`, the
    requirement entity sent there. A row's candidates are the distinct nodes the
    alternatives set on it, in their order, each labelled by the first alternative
    setting it. A row holding one node in every alternative is an entity the ask pinned,
    which the alternatives echo, and a row past `entities` is no requirement entity;
    neither gives a reading.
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
    """The readings of each source wording, or publisher code, a `source_ambiguous` or
    `source_code_ambiguous` refusal could not tie to one source, from its `edit`
    alternatives.

    Each alternative re-asks the part with one source `node` on the mention of a
    wording, labelled by that source. A mention stating no `text` is the part's
    publisher `code` read as one source, and is known by that code. A mention is known
    by its wording and whether it is excluded, so an excluded source the alternatives
    echo stays apart from the included one they vary. A wording's candidates are the
    distinct nodes the alternatives set on it, in their order; one holding one node in
    every alternative is a source the ask pinned and gives no reading. The answer states
    no kind of reference, so each candidate's `kind` is unset.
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
    """The runs of years the `/v2` part the spec `block` keeps states its sources hold
    back or served (`coverage.held_back_runs`), each a partly reported run where it says
    `partial` and a projected one otherwise; empty for no block, a block keeping no part,
    or no runs. A run that does not read as one is dropped with a warning."""
    part = (block or {}).get(ANSWER_ENTRY_KEY)
    coverage = part.get("coverage") if isinstance(part, Mapping) else None
    spec_id = (block or {}).get("spec_id")
    return held_back_runs_of(
        coverage if isinstance(coverage, Mapping) else {},
        label=spec_id if isinstance(spec_id, str) else None,
    )


def unit_in_force(part: Mapping[str, object]) -> UnitInForce | None:
    """The unit `part`, a `/v2` part, is served in, as the active option of its unit
    axis states it on `params.unit` (dfo-apis' unit in force): `currency`, `prices` and,
    at constant prices, `base_year`. `None` where the part leaves it unstated: a part
    with no other unit lists no unit option, and an active option labelled by its own
    name, a served unit whose currency or price basis the part does not state, or by
    another definition, states no `params.unit`. A stated unit that is not one reads
    as none."""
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
