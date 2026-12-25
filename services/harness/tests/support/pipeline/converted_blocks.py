"""Version 1 spec blocks recorded from dev Search, as Studio reads them once a stored
conversation holding them is converted (`harness.turn.conversation.store.convert`).

The conversion asks route 5 for the dataset each version 1 identity imports to and
route 4 to describe it, and keeps the described part's block
(`harness.plan.search.answer.spec_block_view`) with the old block's record of the
search that served it. `converted_block` builds that block offline: the definition
`stored_definition` reads off the block, which keeps each role the block leaves open
as an open role, with the slots its identity binds, under the id `minted_id` gives it, and the part route 4 describes it
with, stating what the version 1 block states of its dataset. `converted_source` is
the source a plan selects from that block and definition.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from harness.db import version_1
from harness.plan.search.answer import block_source, spec_block_view
from harness.plan.state.plan_slots import PinSource
from harness.plan.state.standing import SHOWING_KEYS
from harness.plan.terms.workflow import SelectedSource

from ..agents.route5_wholes import minted_id, stored_definition

# The `/v2` name kind of a party or place filling each role column.
_KIND = {"origin": "provider", "destination": "recipient", "observationAbout": "place"}
# The public role of each role column a part's `entity_axes` counts on.
_PUBLIC_ROLE = {"origin": "provider", "destination": "recipient", "observationAbout": "place"}


def imported(block: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    """The id and definition of the `/v2` dataset the identity of `block`, a version 1
    spec block, imports to: `stored_definition`'s definition, with each slot the
    identity binds under `shape.slots` (`_slots`), under the id `minted_id` gives it."""
    definition = stored_definition(block)
    if slots := _slots(block):
        definition["shape"] = {**definition["shape"], "slots": slots}
    return minted_id(definition), definition


def _slots(block: Mapping[str, Any]) -> dict[str, Any]:
    """The slots the version 1 identity of `block` lists, by property, as a `/v2`
    definition states them: a `value` binding as its node, a `set` binding as
    `{"set": [...]}`, and an unbound one as `None`."""
    identity = (block.get("definition") or {}).get("identity")
    slots: dict[str, Any] = {}
    for slot in (identity.get("slots") if isinstance(identity, Mapping) else None) or ():
        binding = slot.get("binding") or {}
        match binding.get("state"):
            case "value":
                slots[slot["property"]] = binding.get("ref")
            case "set":
                slots[slot["property"]] = {"set": list(binding.get("refs") or ())}
            case _:
                slots[slot["property"]] = None
    return slots


def open_axis(axis: str, *, summable: bool, bound: bool = False) -> dict[str, Any]:
    """The `open_axes` entry of a `/v2` part for `axis`, listing no value: a version 1 block
    states which axes its family varies along and none of the values, and the harness reads
    the axis, whether it sums, and whether the definition binds it. A part states `bound`
    only where it is true."""
    entry = {"axis": axis, "values": [], "distinct": 0, "unstated": 0, "summable": summable}
    return entry | ({"bound": True} if bound else {})


def described_part(block: Mapping[str, Any]) -> dict[str, Any]:
    """The `/v2` part route 4 describes the dataset `block`, a version 1 spec block,
    imports to (`imported`) with: its sentence, coverage, members, the axes its family
    varies along with whether each sums, whether its mint sums or splices its components,
    the members it counts on each entity axis it
    leaves open, the parties and places it serves and the named sets it reads as their
    members, its unit and its source, as the version 1 block states them."""
    dataset, _ = imported(block)
    read = version_1.source(block)
    names: list[dict[str, Any]] = []
    members_of: dict[str, str] = {}
    totals: set[str] = set()
    for group in read.groups:
        node = group.ref or group.group_id
        if node is None:
            continue
        name = {
            "kind": _KIND.get(group.role, "place"),
            "about": f"{group.role}:",
            "node": group.total or node,
            "label": group.label,
            "origin": "asked",
        }
        if group.total is not None:
            # The set's published total stands for it, read as the total of `node`.
            names.append(name | {"total_of": node})
            totals.add(group.total)
            continue
        names.append(name)
        # A set whose members the block does not list binds every entity on its role.
        members = group.members or tuple(
            entity.ref for entity in read.entities if entity.role == group.role
        )
        members_of |= dict.fromkeys(members, node)
    for entity in read.entities:
        if entity.ref in totals:
            continue
        name = {
            "kind": _KIND.get(entity.role, "place"),
            "node": entity.ref,
            "label": entity.label or entity.ref,
            "origin": "served",
        }
        if (group_node := members_of.get(entity.ref)) is not None:
            name["member_of"] = group_node
        else:
            name["about"] = f"{entity.role}:{entity.ref}"
        names.append(name)
    for kind, ref, label in (
        ("unit", read.unit_ref, read.unit_label),
        ("source", read.provenance_ref, read.provenance_label),
    ):
        if ref:
            names.append({"kind": kind, "node": ref, "label": label or ref, "origin": "served"})
    window = read.coverage_window
    part: dict[str, Any] = {
        "index": 0,
        "status": "definite",
        "dataset": {"id": dataset, "href": f"/v2/datasets/{dataset}"},
        "sentence": read.sentence,
        "coverage": {
            "kind": read.coverage_kind or "exact",
            **({"from": window.start, "to": window.end} if window is not None else {}),
            "rows": 1 if read.has_data is not False else 0,
        },
        "members": {
            key: value
            for key, value in (
                ("count", read.stat_var_member_count),
                ("served", read.served_count),
                ("exact", read.stat_var_member_count_exact),
            )
            if value is not None
        },
        "open_axes": [open_axis(axis.property, summable=axis.summable) for axis in read.open_axes],
        "entity_axes": [
            {"role": _PUBLIC_ROLE[axis.column], "members": axis.member_count}
            for axis in read.open_entity_axes
            if axis.column in _PUBLIC_ROLE and axis.member_count is not None
        ],
        "names": names,
        "alternatives": [],
        "warnings": [
            {"code": code, "severity": "info"}
            for code, held in (
                ("sums_components", read.sums_components),
                ("splices_components", read.splices_components),
            )
            if held
        ],
    }
    return part


def converted_block(block: Mapping[str, Any]) -> dict[str, Any]:
    """The block a converted conversation holds for `block`, a version 1 spec block: the
    block of the part route 4 describes its imported dataset with (`described_part`),
    keeping the old block's record of the search that served it (`SHOWING_KEYS`)."""
    part = described_part(block)
    converted = spec_block_view(part)
    for key in SHOWING_KEYS:
        if key in block:
            converted[key] = block[key]
    return converted


def converted_source(block: Mapping[str, Any]) -> SelectedSource:
    """The source a plan selects from the converted `block` (`converted_block`) with the
    definition route 6 stores for its imported dataset (`imported`), its rows the ones
    the old block's search bound."""
    converted = converted_block(block)
    _, definition = imported(block)
    source = block_source(converted, definition=definition)
    return source.model_copy(update={"bound_refs": version_1.source(block).bound_refs})


def converted_pin(block: Mapping[str, Any], *, settled: bool = True) -> PinSource:
    """The pin source of the dataset `block`, a version 1 spec block, imports to: its
    converted block (`converted_block`), the part route 4 describes it with
    (`described_part`) and the definition route 6 stores for it (`imported`). A plan
    pins it by the converted block's spec_id."""
    _, definition = imported(block)
    return PinSource(
        block=converted_block(block),
        answer=described_part(block),
        definition=definition,
        settled=settled,
    )
