"""A version 1 search reading holding a scope record, as a conversation stored before
Studio read `/v2` answers keeps it, and a dfo-apis that imports and describes its dataset.

The record is Search's for DAC2a aid counted bilateral plus imputed multilateral, as
the question's words asked (`provider:inclusive`, settled `explicit`), on net
disbursements by default (`measure_basis:net`, settled `default`). The imported
dataset's part lists the same options, each active one settled `held`, as a describe
states it.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

from harness.db.price_key_rewrite import StoredValues
from testkit.harness.data_mcp_definitions import SearchStub, StubDataset, recorded_import

_BLOCK: Final[dict[str, Any]] = json.loads(
    (Path(__file__).parents[2] / "fixtures/agents/dac2a_inclusive_spec_block.json").read_text()
)
V1_SCOPED: Final = str(_BLOCK["spec_id"])


def v1_scope() -> dict[str, Any]:
    """The version 1 scope record a reading of `V1_SCOPED` stored."""
    return copy.deepcopy(_BLOCK["resolved"]["scope_choices"])


def v1_scoped_reading() -> dict[str, Any]:
    """A stored reading of `V1_SCOPED` holding its version 1 scope record."""
    return {
        "text": "aid including imputed multilateral",
        "status": "definite",
        "spec_id": V1_SCOPED,
        "sentence": f"The reading of {V1_SCOPED}",
        "scope": v1_scope(),
    }


def v1_scoped_values() -> StoredValues:
    """A conversation holding one closed turn that read `V1_SCOPED`: its reading, and a
    plan source whose `aligned_basis` holds the same scope record."""
    record = {
        "user": "Aid to Kenya including imputed multilateral?",
        "assistant": "Here it is.",
        "readings": [v1_scoped_reading()],
        "specs": {V1_SCOPED: copy.deepcopy(_BLOCK)},
        "identities": {V1_SCOPED: {"identity": _BLOCK["definition"]["identity"]}},
        "plans": [
            {
                "sources": [
                    {
                        "spec_id": V1_SCOPED,
                        "aligned_basis": {"name": "aid", "scope": v1_scope()},
                    }
                ]
            }
        ],
        "price_decisions": {},
    }
    return StoredValues(
        turn_state={"turn_index": 1, "turn_recorded": True},
        turns=(record,),
        components={},
        open_turn=(),
    )


def scoped_part(part: Mapping[str, Any], active: Mapping[str, str]) -> dict[str, Any]:
    """`part`, a described part, listing the record's options, each option `active` names
    for its axis, else the record's active one, active and `held`."""
    choices = v1_scope()["choices"]
    actives = {choice["axis"]: active.get(choice["axis"], choice["active"]) for choice in choices}
    return {
        **part,
        "alternatives": [
            {
                "relation": "scope",
                "axis": choice["axis"],
                "id": option["option_id"],
                "label": option["label"],
                "active": option["option_id"] == actives[choice["axis"]],
                "available": option["availability"]["status"] != "unavailable",
            }
            | ({"settled_by": "held"} if option["option_id"] == actives[choice["axis"]] else {})
            for choice in choices
            for option in choice["options"]
        ],
    }


def scope_search(also: Mapping[str, StubDataset] | None = None) -> SearchStub:
    """A dfo-apis importing `V1_SCOPED` to the dataset its recorded answer names, whose
    described part lists the record's options, each active one `held`, and each version
    1 id of `also` to the dataset given there."""
    imported = recorded_import(_BLOCK["definition"]["identity"])
    assert isinstance(imported, StubDataset)
    part = scoped_part(imported.part, {})
    return SearchStub(
        imports={
            V1_SCOPED: StubDataset(part=part, definition=imported.definition),
            **(also or {}),
        }
    )
