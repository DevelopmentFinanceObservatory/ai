"""Input schemas as Gemini reads them.

Gemini drops a description that sits beside a `$ref`, so a schema goes to it with
every local `#/$defs/...` reference replaced by the definition it names.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

_PREFIX = "#/$defs/"


def inline_defs(schema: Mapping[str, Any]) -> dict[str, Any]:
    """`schema` with each `$ref` into its own `$defs` replaced by that definition,
    and `$defs` removed. A key beside a `$ref` overrides the definition's own.

    Raises:
        ValueError: A definition refers to itself, directly or through others, or a
            `$ref` names a definition the schema lacks or points outside `$defs`.
    """
    defs = schema.get("$defs") or {}

    def resolve(node: Any, seen: tuple[str, ...]) -> Any:
        if isinstance(node, list):
            return [resolve(item, seen) for item in node]
        if not isinstance(node, Mapping):
            return node
        out: dict[str, Any] = {}
        if (ref := node.get("$ref")) is not None:
            if (
                not isinstance(ref, str)
                or not ref.startswith(_PREFIX)
                or ref[len(_PREFIX) :] not in defs
            ):
                raise ValueError(f"cannot inline $ref {ref!r}")
            name = ref[len(_PREFIX) :]
            if name in seen:
                raise ValueError(f"$defs/{name} is recursive")
            out.update(resolve(defs[name], (*seen, name)))
        for key, value in node.items():
            if key not in {"$ref", "$defs"}:
                out[key] = resolve(value, seen)
        return out

    return resolve(schema, ())
