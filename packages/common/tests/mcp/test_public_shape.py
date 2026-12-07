"""`common.mcp.public_shape.PublicShape.parameters`."""

from __future__ import annotations

import pytest
from common.mcp.public_shape import PublicShape

_SCHEMA = {
    "type": "object",
    "properties": {
        "parts": {
            "type": "array",
            "description": "Parts, cut ...",
            "items": {
                "type": "object",
                "properties": {
                    "entities": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {"members": {"type": "boolean", "description": "cut;"}},
                        },
                    },
                    "hidden": {"type": "string"},
                },
                "required": ["hidden"],
            },
        }
    },
}


def test_fields_describe_properties_through_array_items() -> None:
    shape = PublicShape(
        hidden=frozenset({"hidden"}),
        fields={"parts": "Parts.", "parts.entities.members": "true for each member."},
    )

    listed = shape.parameters(_SCHEMA)

    parts = listed["properties"]["parts"]
    assert parts["description"] == "Parts."
    entity = parts["items"]["properties"]["entities"]["items"]
    assert entity["properties"]["members"]["description"] == "true for each member."
    assert "hidden" not in parts["items"]["properties"]
    # The schema the child declares is left as it was.
    assert _SCHEMA["properties"]["parts"]["description"] == "Parts, cut ..."


@pytest.mark.parametrize("path", ["parts.entities.member", "parts.hidden", "scope"])
def test_a_field_path_the_schema_lacks_raises(path: str) -> None:
    shape = PublicShape(hidden=frozenset({"hidden"}), fields={path: "text."})

    with pytest.raises(ValueError, match=path):
        shape.parameters(_SCHEMA)
