"""Reads a `/v2` answer of data-mcp's `search` into the sources a plan can select.

data-mcp's `search` answers with dfo-apis' route 4 answer under `SEARCH_ANSWER_META_KEY`: one entry in `parts` per part asked, each with
its own `status`, a `definite` part naming its `dataset`, a `candidates` part its
`candidates`, and a `no_data` or `unsupported` part its `refusal`. `source_of_answer`
reads a part, or one entry it offers, as a `SelectedSource` from the answer's own
members and the dataset's stored definition, and `outcome_from_answer` reads the one
part discovery asks into a `DiscoveryOutcome`. `words_unread`
and `served_years` read a part's refusal and coverage.

`spec_block_view` puts a `/v2` part or candidate in the resolve envelope's block shape
for the readers of stored blocks (the orchestrator's searches, fetch, pins and cards)
until they read the part itself. It copies only what the answer states and keeps the
`/v2` entry whole under `ANSWER_ENTRY_KEY`; every member of the block the answer has
no counterpart for, `definition.identity` and the scope choices among them, is left
out, which those readers read as unknown.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import Any, TypeIs

from common.apis.held_back import HeldBack, valid_entries
from pydantic import ValidationError

from harness.plan.search.envelope import (
    ANSWER_ENTRY_KEY,
    EXACT_COVERAGE,
    DiscoveryOutcome,
    DiscoveryStatus,
    PartWarning,
    source_from_spec_block,
    warning_code,
)
from harness.plan.search.groups import (
    answer_groups,
    mapping,
    name_column,
    sequence,
    strings,
    text,
)
from harness.plan.terms.records import Period, ResolvedSourceMention
from harness.plan.terms.workflow import (
    ElectedMeasure,
    MeasureAlternative,
    OpenAxis,
    OpenEntityAxis,
    ResolvedEntity,
    SelectedSource,
)

# The `/v2` name kinds that name a party or a place, whose `about` names the column.
_ENTITY_KINDS = frozenset({"provider", "recipient", "place", "creditor", "debtor"})
# The role column each public entity role of a part's `entity_axes` names.
_ROLE_COLUMNS = {"provider": "origin", "recipient": "destination", "place": "observationAbout"}
# The name roles of a source the part was asked for, and of one it was asked to leave out.
_ASKED_SOURCE_ROLES = {"asked": "include", "excluded": "exclude"}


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


def source_mentions(part: Mapping[str, object]) -> list[dict[str, str]]:
    """The sources `part`'s names say it was asked for or asked to leave out, each as a
    `ResolvedSourceMention` row: its label as `text`, its node as `ref`, and its
    polarity."""
    mentions = []
    for name in sequence(part.get("names")):
        polarity = _ASKED_SOURCE_ROLES.get(str(name.get("role")))
        if name.get("kind") != "source" or polarity is None:
            continue
        mention = {"text": text(name.get("label")), "ref": text(name.get("node"))}
        mentions.append({**{k: v for k, v in mention.items() if v}, "polarity": polarity})
    return mentions


def _entities(part: Mapping[str, object]) -> list[dict[str, str]]:
    """The parties and places `part`'s names say it serves, each by the column it
    fills (`name_column`), its node and its label; asked names stand for served ones.
    A group the part reads as its members (a node a name's `member_of` states) is no
    party it serves; its members are. A name stating `total_of` is the total its
    dataset publishes for a group (`answer_groups`), and is left out likewise."""
    entities = []
    names = sequence(part.get("names"))
    expanded = {text(name.get("member_of")) for name in names} - {None}
    for name in names:
        column = name_column(name, names)
        node = text(name.get("node"))
        if name.get("kind") not in _ENTITY_KINDS or not column or node is None:
            continue
        if node in expanded or text(name.get("total_of")) is not None:
            continue
        if name.get("role") not in ("asked", "served", "assumed"):
            continue
        entities.append({"role": column, "ref": node, "label": text(name.get("label")) or node})
    return entities


def named_facet(part: Mapping[str, object], kind: str) -> dict[str, str] | None:
    """The `ref` and `label` of the first name of `kind` in `part` that names a node
    the part was not asked to leave out."""
    for name in sequence(part.get("names")):
        if name.get("role") == "excluded":
            continue
        if name.get("kind") == kind and (node := text(name.get("node"))):
            return {"ref": node, "label": text(name.get("label")) or node}
    return None


def source_of_answer(
    entry: Mapping[str, object],
    *,
    part: Mapping[str, object],
    definition: Mapping[str, Any] | None = None,
) -> SelectedSource:
    """`entry`, a `/v2` part or one entry it offers, as the source a plan selects, read
    from the answer's own members.

    The source is the dataset `entry` names, with its sentence. For `part` itself it
    also holds its coverage (`kind`, and the served years as `coverage_window` on an
    `exact` coverage), whether it has rows, its members' count, its parties and places,
    the named sets it reads as their members (`answer_groups`), unit and source from
    its names, the publisher codes it is exactly
    (`answer_exact_codes`), the sources it was asked for or to leave out, and the
    measure it serves with the other measures it offers (`elected_measure`), and the
    label of the provider option its scope alternatives hold active (`provider_counted`). A
    candidate or alternative states only its dataset and sentence. Its warnings say
    where the mint sums or splices the series' components (`sums_components`,
    `splices_components`). The answer states no definition: `definition`, the one
    dfo-apis stores for the dataset
    (`harness.plan.search.dataset_definition.read_dataset_definition`), is the source's
    `identity` when given, and the roles it asks for member by member are the part's
    open entity axes, each with the members the part counts on it (`entity_axes`).

    Raises:
        ValueError: If `entry` names no dataset id a source takes.
    """
    spec_id = dataset_id(entry)
    fields: dict[str, Any] = {"spec_id": spec_id, "sentence": entry_sentence(entry) or ""}
    if entry is part:
        fields.update(_own_source_fields(part))
    if definition is not None:
        fields["identity"] = dict(definition)
    if entry is part and definition is not None:
        fields["open_entity_axes"] = _open_entity_axes(
            part, definition, bound={entity.role for entity in fields["entities"]}
        )
    try:
        return SelectedSource(has_data=fields.pop("has_data", None), **fields)
    except ValidationError as exc:
        raise ValueError(f"the /v2 entry is not usable as a source: {exc}") from exc


def _own_source_fields(part: Mapping[str, object]) -> dict[str, Any]:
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
            OpenAxis(property=prop, summable=axis.get("summable") is True)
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
        "provenance_ref": provenance["ref"] if provenance else None,
        "provenance_label": provenance["label"] if provenance else None,
        "exact_codes": answer_exact_codes(part),
        "resolved_sources": tuple(
            ResolvedSourceMention.model_validate(mention) for mention in source_mentions(part)
        ),
        "elected_measure": elected_measure_of(part),
        "provider_counted": next(
            (
                text(alternative.get("label"))
                for alternative in sequence(part.get("alternatives"))
                if alternative.get("relation") == "scope"
                and alternative.get("axis") == "provider"
                and alternative.get("active") is True
            ),
            None,
        ),
    }


def _open_entity_axes(
    part: Mapping[str, object], definition: Mapping[str, Any], *, bound: Collection[str]
) -> tuple[OpenEntityAxis, ...]:
    """The entity axes `part` leaves open: the roles `definition` asks for member by
    member (`definition_open_axes`), each with the members the part's `entity_axes`
    count on it, `None` where it counts none."""
    counts = {
        column: members
        for axis in sequence(part.get("entity_axes"))
        if (column := _ROLE_COLUMNS.get(str(axis.get("role"))))
        and whole(members := axis.get("members"))
    }
    return tuple(
        axis.model_copy(update={"member_count": counts.get(axis.column)})
        for axis in definition_open_axes(definition, bound=bound)
    )


def definition_open_axes(
    definition: Mapping[str, Any], *, bound: Collection[str] = ()
) -> tuple[OpenEntityAxis, ...]:
    """The entity axes a `/v2` dataset whose stored definition is `definition` leaves
    open: each role its `open_roles` asks for member by member, by column, sorted, with
    no member count, which the definition does not state. A role a part's names bind
    (`bound`) is not open. A role in neither `roles` nor `open_roles` reads as the total
    over that role, so it is bound to that total and not open."""
    roles = set(strings(definition.get("open_roles")))
    return tuple(OpenEntityAxis(column=role) for role in sorted(roles - set(bound)))


def block_source(
    block: Mapping[str, Any], *, definition: Mapping[str, Any] | None = None
) -> SelectedSource:
    """The source `block`, a held spec block, states: for a block keeping a `/v2` part
    (`ANSWER_ENTRY_KEY`, an entry stating its `status`), the part read with the
    definition dfo-apis stores for its dataset (`source_of_answer`); for a block keeping
    an entry the part offers, its dataset and sentence (`source_from_spec_block`).

    Raises:
        ValueError: If the block does not read as a source.
    """
    part = block.get(ANSWER_ENTRY_KEY)
    if not isinstance(part, Mapping) or part.get("status") is None:
        return source_from_spec_block(block)
    return source_of_answer(part, part=part, definition=definition)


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
    """The label of `part`'s `measure` name, the measure it serves; `None` when no name
    states the measure."""
    return next(
        (
            text(name.get("label"))
            for name in sequence(part.get("names"))
            if name.get("kind") == "measure" and name.get("role") != "excluded"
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


def spec_block_view(entry: Mapping[str, object], *, part: Mapping[str, object]) -> dict[str, Any]:
    """`entry`, a `/v2` part or one entry it offers, in the resolve envelope's spec block
    shape, for the readers that read blocks.

    The block holds the dataset id as `spec_id`, the sentence as
    `resolved.rendered_sentence`, and, for `part` itself, its coverage (`kind`, the
    served years as `window`, and `has_data` from its row count), its members' count,
    its parties and places, unit and source from its names, and the sources it was asked
    for or to leave out under `_resolved_sources`. A candidate or alternative states only
    its dataset and sentence. `entry` is kept whole under `ANSWER_ENTRY_KEY`.
    """
    resolved: dict[str, Any] = {}
    if sentence := entry_sentence(entry):
        resolved["rendered_sentence"] = sentence
    block: dict[str, Any] = {"spec_id": dataset_id(entry), "resolved": resolved}
    if entry is part:
        resolved.update(_part_facts(part))
        if mentions := source_mentions(part):
            block["_resolved_sources"] = mentions
    block[ANSWER_ENTRY_KEY] = dict(entry)
    return block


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


def outcome_from_answer(answer: Mapping[str, object]) -> DiscoveryOutcome:
    """Read a single-part `/v2` answer into a `DiscoveryOutcome`.

    A `definite` part is one source, a `candidates` part one per candidate and a
    `no_data` part one per nearest alternative, each read from the answer
    (`source_of_answer`), beside its block (`spec_block_view`) for the readers that
    read blocks. A
    `no_data` or `unsupported` part's refusal code is the outcome's `reason` (`no_data`
    only) and its detail the outcome's `detail`.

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
    warnings = tuple(
        PartWarning(
            code=warning_code(warning),
            severity=text(warning.get("severity")) or "",
            message=text(warning.get("detail")) or "",
        )
        for warning in part_warnings(answer, part)
    )
    if status is DiscoveryStatus.DEFINITE:
        if dataset_id(part) is None:
            raise ValueError("a definite search part names no dataset")
        entries: Sequence[Mapping[str, Any]] = [part]
    else:
        entries = offered_entries(part)
    blocks = tuple(spec_block_view(entry, part=part) for entry in entries)
    sources = tuple(source_of_answer(entry, part=part) for entry in entries)
    refusal = mapping(part.get("refusal"))
    return DiscoveryOutcome(
        status=status,
        sources=sources,
        blocks=blocks,
        detail=text(refusal.get("detail")) or text(refusal.get("code")),
        reason=text(refusal.get("code")) if status is DiscoveryStatus.NO_DATA else None,
        warnings=warnings,
    )


def pin_block_held_back(block: Mapping[str, Any] | None) -> tuple[HeldBack, ...]:
    """The runs of years the `/v2` part the spec `block` keeps states its sources hold
    back or served (`coverage.held_back_runs`), each a partly reported run where it says
    `partial` and a projected one otherwise; empty for no block, a block keeping no part,
    or no runs. A run that does not read as one is dropped with a warning."""
    part = (block or {}).get(ANSWER_ENTRY_KEY)
    coverage = part.get("coverage") if isinstance(part, Mapping) else None
    runs = coverage.get("held_back_runs") if isinstance(coverage, Mapping) else None
    if not isinstance(runs, list):
        return ()
    spec_id = (block or {}).get("spec_id")
    return tuple(
        valid_entries(
            HeldBack,
            (
                {**run, "kind": "partial" if run.get("partial") else "projected"}
                for run in runs
                if isinstance(run, Mapping)
            ),
            field="held_back_runs",
            label=spec_id if isinstance(spec_id, str) else None,
        )
    )
