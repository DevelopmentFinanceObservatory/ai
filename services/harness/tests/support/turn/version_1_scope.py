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


def scope_search() -> SearchStub:
    """A dfo-apis importing `V1_SCOPED` to the dataset its recorded answer names, whose
    described part lists the record's options, each active one `held`."""
    imported = recorded_import(_BLOCK["definition"]["identity"])
    assert isinstance(imported, StubDataset)
    part = {
        **imported.part,
        "alternatives": [
            {
                "relation": "scope",
                "axis": choice["axis"],
                "id": option["option_id"],
                "label": option["label"],
                "active": option["option_id"] == choice["active"],
                "available": option["availability"]["status"] != "unavailable",
            }
            | ({"settled_by": "held"} if option["option_id"] == choice["active"] else {})
            for choice in v1_scope()["choices"]
            for option in choice["options"]
        ],
    }
    return SearchStub(imports={V1_SCOPED: StubDataset(part=part, definition=imported.definition)})
