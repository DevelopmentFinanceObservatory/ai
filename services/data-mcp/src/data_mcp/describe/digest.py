"""Renders `describe`'s node outcomes into the model-facing digest.

On a call with no unheld dcid, this digest is the entire model-facing
surface. The harness reads `structuredContent` in code, so a model only
ever sees this digest. `harness.pipeline.translation.discovery.definitions.fetch_definitions` reads
a
`describe` answer's `nodes` for one line per variable
(`data_mcp.upstream.nodes.variable_text`). On a call with at least one unheld
dcid, the tool renders this same digest as a preamble ahead of the refusal
message, so what resolved still reaches the model even though the call as a
whole is an error.

Every node renders its heading (`label (ref)`), its description when it has one,
and the lines of its kind's block. A node other than a StatVar also names its kind
and the gaps the node door names; a StatVar's heading and description say what it
measures. `render_describe_digest` is the public entry point.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from common.reading.role_nouns import MEMBER_NOUNS, role_nouns

from data_mcp.upstream.graph_wire import (
    AggregateNode,
    CodeNode,
    CodeSystemNode,
    ContinentalUnionNode,
    ContinentNode,
    CountryNode,
    DatasetNode,
    GroupNode,
    MembershipBlock,
    NotHeldEntry,
    OrganisationNode,
    OtherNode,
    PlaceBlock,
    PlaceOtherNode,
    ProvenanceNode,
    SourceBlock,
    SourceNode,
    StatVarNode,
    SubregionNode,
    UnitNode,
)
from data_mcp.upstream.nodes import HeldNode, NodeOutcome, definition_line, node_name

# A list (containment, sources) of at most this many references is named in full; a
# longer one is counted. The node door bounds none of them.
_LIST_CAP = 8


def render_describe_digest(*, dcids: Sequence[str], outcomes: Mapping[str, NodeOutcome]) -> str:
    """Render `outcomes` into the model-facing digest, one block per dcid in `dcids`' order.

    Args:
        dcids: The dcids this call was asked to describe, in request order --
            duplicates included, so a dcid asked for twice renders its block
            twice, matching what the caller asked for.
        outcomes: dcid -> `NodeOutcome`, as `data_mcp.upstream.nodes.describe_nodes` returns it.

    Returns:
        One block per dcid, shaped by its node kind, followed by a single
        trailing note naming every dcid this deployment's graph does not
        hold, if any.
    """
    blocks: list[str] = []
    not_held: list[str] = []
    for dcid in dcids:
        outcome = outcomes[dcid]
        if isinstance(outcome, NotHeldEntry):
            if dcid not in not_held:
                not_held.append(dcid)
            continue
        blocks.append(_render_node(outcome))
    if not_held:
        blocks.append(f"Not held by this deployment's graph: {', '.join(not_held)}.")
    return "\n\n".join(blocks)


def _render_node(node: HeldNode) -> str:
    heading = f"{node.label} ({node.ref})" if node.label else node.ref
    stat_var = isinstance(node, StatVarNode)
    lines = [heading] if stat_var else [heading, f"kind: {node.kind}"]
    if node.description:
        lines.append(node.description)
    lines.extend(_block_lines(node))
    return "\n".join(lines)


def _known(label: str, value: object) -> list[str]:
    """The line `label: value`, or none when the graph records no `value`: a field it
    does not record is left out."""
    return [] if value is None or value == "" else [f"{label}: {value}"]


def _block_lines(node: HeldNode) -> list[str]:
    match node:
        case StatVarNode():
            lines = _stat_var_lines(node)
        case (
            SourceNode(source=block) | DatasetNode(dataset=block) | ProvenanceNode(provenance=block)
        ):
            lines = _source_lines(block)
        case (
            CountryNode(country=place)
            | ContinentNode(continent=place)
            | SubregionNode(subregion=place)
            | ContinentalUnionNode(continental_union=place)
            | PlaceOtherNode(place_other=place)
        ):
            lines = _place_lines(place)
        case GroupNode():
            lines = _membership_lines(node.group)
        case OrganisationNode(organisation=party) | AggregateNode(aggregate=party):
            lines = _known("roles it can fill", ", ".join(party.roles or ()))
        case CodeSystemNode(code_system=system):
            lines = [
                f"codes of the {system.plain_name} property ({system.property}): {system.code_count}"
            ]
        case CodeNode(code=code):
            system = f" of {node_name(code.code_system)}" if code.code_system else ""
            parent = node_name(code.parent) if code.parent else "none"
            lines = [f"code {code.code}{system} ({code.property})", f"parent: {parent}"]
        case UnitNode(unit=unit):
            lines = [f"unit class: {unit.unit_class}", f"currency: {unit.currency_noun or 'none'}"]
        case OtherNode():
            lines = _other_lines(node)
    return lines


def _stat_var_lines(node: StatVarNode) -> list[str]:
    definition = node.stat_var.definition
    lines = [] if node.description else [line] if (line := definition_line(definition)) else []
    lines.append(f"roles: {', '.join(_role_noun(role) for role in definition.roles)}")
    if definition.source_indicator_codes:
        lines.append(f"source indicator codes: {', '.join(definition.source_indicator_codes)}")
    availability = node.stat_var.availability
    if availability is None:
        return lines
    summary = availability.summary
    first, last = summary.first_year, summary.last_year
    if first and last:
        lines.append(f"years held: {first} to {last}")
    elif first or last:
        lines.append(f"years held: from {first}" if first else f"years held: up to {last}")
    names = [entry.source.label or entry.source.ref for entry in availability.sources]
    if len(names) == 1 and summary.sources == 1:
        lines.append(f"source: {names[0]}")
    elif names and len(names) == summary.sources and len(names) <= _LIST_CAP:
        lines.append(f"sources: {', '.join(names)}")
    elif summary.sources:
        lines.append(f"sources: {summary.sources:,}")
    return lines


def _role_noun(role: str) -> str:
    """The noun a role's members are called by, or the role itself where no noun is
    known."""
    noun, _ = role_nouns(role)
    return role if noun == MEMBER_NOUNS[0] else noun


def _source_lines(block: SourceBlock) -> list[str]:
    freshness = block.freshness
    release = freshness.release_frequency_label or freshness.release_frequency
    licence = " ".join(
        part
        for part in (block.license, f"({block.license_type})" if block.license_type else None)
        if part
    )
    timing = " · ".join(
        part
        for part in (
            f"release {release}" if release else None,
            f"refresh {freshness.refresh_type}" if freshness.refresh_type else None,
        )
        if part
    )
    lines = [
        *_known("publisher", node_name(block.publisher) if block.publisher else None),
        *_known("licence", licence),
        *_known("freshness", timing),
        *_known("url", block.url),
    ]
    if block.data_commons is not None:
        lines.append(f"served by: {block.data_commons.label}")
    return lines


def _place_lines(place: PlaceBlock) -> list[str]:
    names = [node_name(ref) for ref in place.contained_in]
    lines = _known("contained in", _joined_or_counted(names, noun="places"))
    if place.membership is not None:
        lines.extend(_membership_lines(place.membership))
    return lines


def _membership_lines(membership: MembershipBlock) -> list[str]:
    countries = next((p.count for p in membership.projections if p.projection == "countries"), None)
    return [
        f"membership: {membership.authority.name}",
        *_known("member countries", countries),
    ]


def _other_lines(node: OtherNode) -> list[str]:
    lines = _known("types", ", ".join(node.types))
    if node.types and all(t.endswith("Enum") for t in node.types):
        # A node whose every type is a classification enum, e.g.
        # `GeographicalIndicatorEnum`, labels a category a variable can bind
        # to. A caller who read it out of another digest more likely meant a
        # place.
        lines.append(
            "This is a classification value, not necessarily the entity you meant. "
            "A place resolves through search."
        )
    return lines


def _joined_or_counted(items: Sequence[str], *, noun: str) -> str:
    """`items` comma-joined when there are at most `_LIST_CAP`, else counted as `noun`."""
    if len(items) <= _LIST_CAP:
        return ", ".join(items)
    return f"{len(items):,} {noun}"
