"""The input schema a tool declares, cut to what a model reads, since a client pays for it every
turn.

An optional property with `default: null` loses its null branch, since absent means null there.
Others keep it, as in a presentation patch, where omitting a field keeps the stored value and null
clears it. A sentence of seven words or more is kept once. Definitions are inlined, since Gemini and
Codex drop a description beside a `$ref`.

FastMCP parses a call against the function signature, so a call the schema no longer shows still
parses.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Callable, Iterator
from typing import Any

from fastmcp.tools import Tool
from fastmcp.utilities.json_schema import dereference_refs

type Schema = dict[str, Any]

_NULL: Schema = {"type": "null"}

_SENTENCE_BREAK = re.compile(r"(?<!\be\.g\.)(?<!\bi\.e\.)(?<=[.!?])\s+")
_MIN_WORDS = 7


def declared_tool(tool: Tool) -> Tool:
    tool.parameters = declared_schema(tool.parameters, description=tool.description or "")
    return tool


def declared_schema(schema: Schema, *, description: str) -> Schema:
    """Raises `ValueError` for a `$ref` outside the document, to a missing definition or a recursive
    one.
    """
    for pointer, node in _nodes(schema):
        ref = node.get("$ref")
        if isinstance(ref, str) and not ref.startswith("#"):
            raise ValueError(f"{pointer or '/'} refers outside the schema: $ref {ref!r}")
    result = dereference_refs(copy.deepcopy(schema))
    for pointer, node in _nodes(result):
        if left := sorted({"$ref", "$defs"} & node.keys()):
            raise ValueError(f"{pointer or '/'} keeps {' and '.join(left)} after inlining")
    _walk(result, _drop_comment_and_empty_required)
    _post_order(result, _collapse_optional_nullables)
    _drop_repeated_sentences(result, description=description)
    return result


def _nodes(node: Any, pointer: str = "") -> Iterator[tuple[str, Schema]]:
    if isinstance(node, dict):
        yield pointer, node
        for key, value in node.items():
            yield from _nodes(value, f"{pointer}/{_escaped(str(key))}")
    elif isinstance(node, list):
        for index, item in enumerate(node):
            yield from _nodes(item, f"{pointer}/{index}")


def _escaped(token: str) -> str:
    return token.replace("~", "~0").replace("/", "~1")


def _walk(node: Any, visit: Callable[[Schema], None]) -> None:
    """Parents before children."""
    if isinstance(node, dict):
        visit(node)
        for value in list(node.values()):
            _walk(value, visit)
    elif isinstance(node, list):
        for item in node:
            _walk(item, visit)


def _post_order(node: Any, visit: Callable[[Schema], None]) -> None:
    """Children before parents."""
    if isinstance(node, dict):
        for value in list(node.values()):
            _post_order(value, visit)
        visit(node)
    elif isinstance(node, list):
        for item in node:
            _post_order(item, visit)


def _drop_comment_and_empty_required(node: Schema) -> None:
    node.pop("$comment", None)
    if node.get("required") == []:
        del node["required"]


def _collapse_optional_nullables(node: Schema) -> None:
    """A required property keeps its null branch, since the caller has to be able to send null. So
    does one with no default or another one, where null and omission differ.
    """
    properties = node.get("properties")
    if not isinstance(properties, dict):
        return
    required = set(node.get("required", ()))
    for name, prop in properties.items():
        if (
            name not in required
            and isinstance(prop, dict)
            and isinstance(prop.get("anyOf"), list)
            and _NULL in prop["anyOf"]
            and "default" in prop
            and prop["default"] is None
        ):
            properties[name] = _without_null(prop)


def _without_null(prop: Schema) -> Schema:
    """The property's description wins over its branch's, which is the docstring of a shared type."""
    branches = [branch for branch in prop["anyOf"] if branch != _NULL]
    outer = {key: value for key, value in prop.items() if key not in ("anyOf", "default")}
    if len(branches) > 1:
        return {**outer, "anyOf": branches}
    return {**branches[0], **outer}


def _sentences(text: str) -> list[str]:
    return _SENTENCE_BREAK.split(text.strip())


def _normalised(sentence: str) -> str:
    return " ".join(sentence.split())


def _drop_repeated_sentences(schema: Schema, *, description: str) -> None:
    """A schema description that loses a sentence is rejoined with single spaces."""
    seen = {
        _normalised(sentence)
        for sentence in _sentences(description)
        if len(sentence.split()) >= _MIN_WORDS
    }

    def visit(node: Schema) -> None:
        text = node.get("description")
        if not isinstance(text, str):
            return
        kept: list[str] = []
        for sentence in _sentences(text):
            key = _normalised(sentence)
            if len(sentence.split()) >= _MIN_WORDS:
                if key in seen:
                    continue
                seen.add(key)
            kept.append(sentence)
        if not kept:
            del node["description"]
        elif len(kept) < len(_sentences(text)):
            node["description"] = " ".join(_normalised(sentence) for sentence in kept)

    _walk(schema, visit)
