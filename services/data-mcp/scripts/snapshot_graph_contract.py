"""Extract the Graph v2 routes and their dependencies from a served OpenAPI document."""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from typing import Any

_PREFIX = "/v2/graph/"
_COMPONENT = "#/components/"


def _references(document: object) -> Iterator[str]:
    if isinstance(document, dict):
        for key, value in document.items():
            if key == "$ref" and isinstance(value, str) and value.startswith(_COMPONENT):
                yield value
            else:
                yield from _references(value)
    elif isinstance(document, list):
        for item in document:
            yield from _references(item)


def snapshot(document: dict[str, Any]) -> dict[str, Any]:
    """Retain the Graph paths and only the component definitions they reference."""
    paths = {
        path: operation for path, operation in document["paths"].items() if path.startswith(_PREFIX)
    }
    if not paths:
        raise ValueError("the OpenAPI document has no Graph v2 routes")
    components: dict[str, dict[str, Any]] = {}

    def add(ref: str) -> None:
        kind, name, *_ = ref.removeprefix(_COMPONENT).split("/")
        group = components.setdefault(kind, {})
        if name in group:
            return
        definition = document["components"][kind][name]
        group[name] = definition
        for child in _references(definition):
            add(child)

    for ref in _references(paths):
        add(ref)
    return {
        "openapi": document["openapi"],
        "info": document["info"],
        "paths": paths,
        "components": components,
    }


if __name__ == "__main__":
    print(json.dumps(snapshot(json.load(sys.stdin)), indent=2, sort_keys=True))
