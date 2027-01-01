from __future__ import annotations

import copy
from typing import Any

from data_mcp.definitions.identity import canonicalize, spec_id_for
from testkit import identity_v2
from testkit.harness.data_mcp_definitions import StubDataset, described_part

from ..cards.turn_records import (
    switchable_scope,
)


def _hashed_scope() -> dict[str, Any]:
    """The scope's base is under the spec_id its identity hashes to, so data-mcp takes it as posted."""
    scope = switchable_scope()
    base = spec_id_for(canonicalize(scope["base"]["identity"]))
    scope["id"] = scope["base"]["spec_id"] = base
    for choice in scope["choices"]:
        choice["id"] = f"{base}:{choice['axis']}"
    return scope


def _switched_answer(scope: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Search's answer for `scope` switched to CRS 120 and 130. Grant equivalents become the basis,
    since gross is out of reach beside the switch.
    """
    switched = copy.deepcopy(scope)
    identity = copy.deepcopy(scope["base"]["identity"])
    identity["slots"] = [s for s in identity["slots"] if s["property"] != "nettingBasis"]
    identity["shape"]["measured_property"] = "grantEquivalent"
    spec_id = spec_id_for(canonicalize(identity))
    sector, _, basis = switched["choices"]
    sector["active"] = "sector:120+130"
    basis["active"] = "measure_basis:grant_equivalent"
    basis["options"][0]["availability"] = {
        "status": "unavailable",
        "code": "conflicts_with",
        "detail": {"entry": "sector:120+130"},
    }
    switched["entries"] = [
        switched["entries"][1],
        {
            "axis": "sector",
            "option_id": "sector:120+130",
            "provenance": "explicit",
            "concept": "health",
            "origin": {"kind": "choice", "choice_id": sector["id"]},
        },
    ]
    switched["compiled"] = {"spec_id": spec_id, "identity": identity, "components": []}
    block = {
        "spec_id": spec_id,
        "sentence": "US health aid to Africa",
        "definition": {"schema_version": 1, "spec_id": spec_id, "identity": identity},
        "resolved": {"scope_choices": switched},
    }
    envelope = {
        "schema_version": 1,
        "status": "definite",
        "parts": [{"status": "definite", "variable_text": scope["id"], "spec": block}],
    }
    return spec_id, envelope


_AFRICA_TOTAL = {"label": "Africa", "ref": "africa", "total": "DACAfricaTotal"}
# A class of party outside `PartyClass`: the set does not read, but what a resubmit posts of it
# does.
_AFRICA_UNKNOWN_CLASS = {"label": "Africa", "ref": "africa", "whole_of": ["sovereign_fund"]}
# A registry id that is not text, so what a resubmit posts of the set does not read.
_AFRICA_UNPOSTABLE = {"label": "Africa", "ref": "africa", "group_id": 7}


def _alternatives(
    scope: dict[str, Any], *, dataset_id: str, active: dict[str, str]
) -> list[dict[str, Any]]:
    listed: list[dict[str, Any]] = []
    for choice in scope["choices"]:
        for option in choice["options"]:
            on = option["option_id"] == active.get(choice["axis"], choice["active"])
            available = option["availability"]["status"] == "available"
            entry: dict[str, Any] = {
                "relation": "scope",
                "axis": choice["axis"],
                "id": option["option_id"],
                "label": option["label"],
                "active": on,
                "available": available,
            }
            if on:
                entry["settled_by"] = "asked"
            elif available:
                entry["edit"] = {"base": dataset_id, "options": [option["option_id"]]}
            if not available and (code := option["availability"].get("code")):
                entry["reason"] = code
            listed.append(entry)
    return listed


def switch_datasets(scope: dict[str, Any]) -> tuple[StubDataset, StubDataset]:
    """The dataset `scope` compiles, and the one route 5 stores for its edit to CRS 120 and 130,
    counted in grant equivalents since gross is out of reach beside the switch.
    """
    pin = scope["compiled"]["spec_id"]
    new_pin, envelope = _switched_answer(scope)
    sentence = "US health aid to Africa"
    base = described_part(pin, sentence)
    base["alternatives"] = _alternatives(scope, dataset_id=pin, active={})
    switched = described_part(new_pin, sentence)
    switched["alternatives"] = _alternatives(
        envelope["parts"][0]["spec"]["resolved"]["scope_choices"],
        dataset_id=new_pin,
        active={"sector": "sector:120+130", "measure_basis": "measure_basis:grant_equivalent"},
    )
    edit = {"base": pin, "options": ["sector:120+130"]}
    return (
        StubDataset(part=base, definition=identity_v2.made()),
        StubDataset(part=switched, definition=identity_v2.made(), made_by=(edit,)),
    )
