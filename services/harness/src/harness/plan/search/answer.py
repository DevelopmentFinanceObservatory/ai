"""Reads a `/v2` answer of data-mcp's `search` into the sources a plan can select.

With data-mcp's `search_reads_v2_answer` on, `search` answers with dfo-apis' route 4
answer under `SEARCH_ANSWER_META_KEY`: one entry in `parts` per part asked, each with
its own `status`, a `definite` part naming its `dataset`, a `candidates` part its
`candidates`, and a `no_data` or `unsupported` part its `refusal`. `outcome_from_answer`
reads the one part discovery asks into a `DiscoveryOutcome`, as `outcome_from_envelope`
reads a resolve envelope.

The planner and the pins read a source's block in the resolve envelope's shape.
`spec_block_view` is the one place a `/v2` part or candidate is put in that shape: it
copies only what the `/v2` answer states (the dataset id, the sentence, the coverage,
the members and the names) and keeps the `/v2` entry whole under `ANSWER_ENTRY_KEY`.
Every member of the block the answer has no counterpart for, `definition.identity`
and the scope choices among them, is left out, which those readers read as unknown.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, TypeIs

from harness.plan.search.envelope import (
    DiscoveryOutcome,
    DiscoveryStatus,
    PartWarning,
    source_from_spec_block,
    warning_code,
)
from harness.plan.search.groups import mapping, sequence, text

ANSWER_ENTRY_KEY = "_answer_entry"
"""The block key `spec_block_view` keeps the `/v2` part or candidate under, whole."""

# The `/v2` name kinds that name a party or a place, whose `about` names the column.
_ENTITY_KINDS = frozenset({"provider", "recipient", "place", "creditor", "debtor"})
# The name roles of a source the part was asked for, and of one it was asked to leave out.
_ASKED_SOURCE_ROLES = {"asked": "include", "excluded": "exclude"}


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
    """The parties and places `part`'s names say it serves, each by the column its
    `about` names, its node and its label; asked names stand for served ones."""
    entities = []
    for name in sequence(part.get("names")):
        column = (text(name.get("about")) or "").partition(":")[0]
        node = text(name.get("node"))
        if name.get("kind") not in _ENTITY_KINDS or not column or node is None:
            continue
        if name.get("role") not in ("asked", "served", "assumed"):
            continue
        entities.append({"role": column, "ref": node, "label": text(name.get("label")) or node})
    return entities


def _facet(part: Mapping[str, object], kind: str) -> dict[str, str] | None:
    """The `ref` and `label` of the first name of `kind` in `part` that names a node
    the part was not asked to leave out."""
    for name in sequence(part.get("names")):
        if name.get("role") == "excluded":
            continue
        if name.get("kind") == kind and (node := text(name.get("node"))):
            return {"ref": node, "label": text(name.get("label")) or node}
    return None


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
        if (facet := _facet(part, kind)) is not None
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
    `no_data` part one per nearest alternative, each read from its block
    (`spec_block_view`) as `source_from_spec_block` reads a resolve envelope's. A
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
    sources = tuple(source_from_spec_block(block) for block in blocks)
    refusal = mapping(part.get("refusal"))
    return DiscoveryOutcome(
        status=status,
        sources=sources,
        blocks=blocks,
        detail=text(refusal.get("detail")) or text(refusal.get("code")),
        reason=text(refusal.get("code")) if status is DiscoveryStatus.NO_DATA else None,
        warnings=warnings,
    )
