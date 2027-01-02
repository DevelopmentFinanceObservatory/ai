"""Version 1 spec blocks recorded from dev Search, as Studio reads them once a stored conversation
is converted (`harness.turn.conversation.store.convert`), built offline.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from harness.db import version_1
from harness.plan.search.answer import block_source, entry_block
from harness.plan.state.plan_slots import PinSource
from harness.plan.state.standing import SHOWING_KEYS
from harness.plan.terms.workflow import SelectedSource

from ..agents.route5_wholes import minted_id, stored_definition

_KIND = {"origin": "provider", "destination": "recipient", "observationAbout": "place"}
_PUBLIC_ROLE = {"origin": "provider", "destination": "recipient", "observationAbout": "place"}


def imported(block: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    definition = stored_definition(block)
    if slots := _slots(block):
        definition["shape"] = {**definition["shape"], "slots": slots}
    return minted_id(definition), definition


def _slots(block: Mapping[str, Any]) -> dict[str, Any]:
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
    """The `open_axes` entry for `axis`, with no values, since a version 1 block states none. A part
    states `bound` only where it is true.
    """
    entry = {"axis": axis, "values": [], "distinct": 0, "unstated": 0, "summable": summable}
    return entry | ({"bound": True} if bound else {})


def described_part(block: Mapping[str, Any]) -> dict[str, Any]:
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
    part = described_part(block)
    converted = entry_block(part)
    for key in SHOWING_KEYS:
        if key in block:
            converted[key] = block[key]
    return converted


def converted_source(block: Mapping[str, Any]) -> SelectedSource:
    converted = converted_block(block)
    _, definition = imported(block)
    source = block_source(converted, definition=definition)
    return source.model_copy(update={"bound_refs": version_1.source(block).bound_refs})


def converted_pin(block: Mapping[str, Any], *, settled: bool = True) -> PinSource:
    _, definition = imported(block)
    return PinSource(
        block=converted_block(block),
        answer=described_part(block),
        definition=definition,
        settled=settled,
    )
