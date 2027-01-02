"""The function declaration Gemini is sent for each orchestrator tool.

A tool's name, docstring and parameters other than `call` make the declaration. The texts of
`HYDROGEN_PARAM_DESCRIPTIONS`, then of `minimal_surface`, replace its descriptions; names, types,
enums, required fields and structure stay as built. The declarations are pinned byte for byte by the
requests in `tests/fixtures/agents/orchestrator_requests`.
"""

from __future__ import annotations

import copy
import inspect
import logging
from types import FunctionType
from typing import TYPE_CHECKING, Annotated, Any, get_origin, get_type_hints

from google.genai import types
from pydantic import create_model
from pydantic.fields import FieldInfo
from pydantic_core import PydanticUndefined

from harness.agents.orchestrator.minimal_surface import (
    MINIMAL_FULL_PATHS,
    MINIMAL_PARAM_DESCRIPTIONS,
    MINIMAL_TOOL_DESCRIPTIONS,
)
from harness.cards.charts import limits as model_facing_limits
from harness.tools.texts import HYDROGEN_PARAM_DESCRIPTIONS

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping

logger = logging.getLogger(__name__)

CALL_PARAMETER = "call"

_KEPT_FULL: set[str] = set()

_KEPT_BUILT: set[str] = set()


def tool_declaration(tool: FunctionType) -> types.FunctionDeclaration:
    """The declaration of `tool`, with the admitted release's chart limits stated.

    A wrapper made with `functools.wraps` declares the function it wraps.

    Raises:
        TypeError: A parameter is positional-only, `*args` or `**kwargs`, which no model call
            can fill by name.
        RuntimeError: No release is admitted.
    """
    declaration = unstated_declaration(tool)
    return model_facing_limits.state(declaration, model_facing_limits.limits())


def unstated_declaration(tool: FunctionType) -> types.FunctionDeclaration:
    """`tool_declaration` with the chart limit tokens left in place, which takes no admitted
    release.
    """
    return _minimal(_hydrogen(_built(tool)))


def _built(tool: FunctionType) -> types.FunctionDeclaration:
    name = tool.__name__
    declaration = types.FunctionDeclaration(name=name, description=inspect.getdoc(tool) or None)
    fields = _fields(tool)
    if fields:
        declaration.parameters_json_schema = create_model(
            f"{name}Params", **fields
        ).model_json_schema()
    return declaration


def _hydrogen(declaration: types.FunctionDeclaration) -> types.FunctionDeclaration:
    name = declaration.name or ""
    schema = declaration.parameters_json_schema
    texts = HYDROGEN_PARAM_DESCRIPTIONS.get(name)
    if texts and isinstance(schema, dict):
        schema = copy.deepcopy(schema)
        _describe(schema, "", texts, schema.get("$defs", {}), name, set(), set(), partial=True)
    return declaration.model_copy(update={"parameters_json_schema": schema})


def _minimal(declaration: types.FunctionDeclaration) -> types.FunctionDeclaration:
    name = declaration.name or ""
    description = MINIMAL_TOOL_DESCRIPTIONS.get(name)
    if description is None:
        _keep_full(name)
        description = declaration.description
    schema = declaration.parameters_json_schema
    if isinstance(schema, dict):
        schema = copy.deepcopy(schema)
        texts = MINIMAL_PARAM_DESCRIPTIONS.get(name, {})
        kept = MINIMAL_FULL_PATHS.get(name, frozenset())
        _describe(schema, "", texts, schema.get("$defs", {}), name, set(), set(), kept=kept)
    return declaration.model_copy(
        update={"description": description, "parameters_json_schema": schema}
    )


def described_declaration(
    name: str,
    *,
    description: str,
    fields: Mapping[str, Any],
    texts: Mapping[str, str],
    kept: Collection[str] = (),
) -> types.FunctionDeclaration:
    """The declaration of a tool whose parameters are `fields`, as `pydantic.create_model` takes
    them, with `texts` keyed by dotted path. A tool another agent offers under the same
    parameters and texts declares the schema the orchestrator serves. A path `texts` lacks keeps
    its built text, logged unless `kept` names it.
    """
    declaration = types.FunctionDeclaration(name=name, description=description)
    if fields:
        schema = create_model(f"{name}Params", **fields).model_json_schema()
        _describe(
            schema,
            "",
            texts,
            schema.get("$defs", {}),
            name,
            set(),
            set(),
            kept=kept,
            on_missing=_keep_built,
        )
        declaration.parameters_json_schema = schema
    return declaration


def described_paths(declaration: types.FunctionDeclaration) -> set[str]:
    schema = copy.deepcopy(declaration.parameters_json_schema)
    found: set[str] = set()
    if isinstance(schema, dict):
        _describe(schema, "", None, schema.get("$defs", {}), declaration.name or "", set(), found)
    return found


def _describe(
    node: Any,
    path: str,
    texts: Mapping[str, str] | None,
    defs: Mapping[str, Any],
    tool: str,
    seen: set[tuple[str, str]],
    found: set[str],
    *,
    partial: bool = False,
    kept: Collection[str] = (),
    on_missing: Callable[[str], None] | None = None,
) -> None:
    """Replace each description under `node` with `texts[path]` and collect the paths in `found`;
    with `texts` None, only collect.

    `items`, `anyOf`, `oneOf`, `allOf` and a `$ref`'s definition keep the path, so a model's
    docstring takes the text of the property that has it. No description is added where none is, as
    one beside a bare `$ref` never reaches Gemini.
    """
    if not isinstance(node, dict):
        return
    if "description" in node and path:
        found.add(path)
        if texts is not None and path in texts:
            node["description"] = texts[path]
        elif texts is not None and not partial and path not in kept:
            (on_missing or _keep_full)(f"{tool}:{path}")
    for key, value in node.items():
        if key == "properties" and isinstance(value, dict):
            for child, schema in value.items():
                _describe(
                    schema,
                    f"{path}.{child}" if path else child,
                    texts,
                    defs,
                    tool,
                    seen,
                    found,
                    partial=partial,
                    kept=kept,
                    on_missing=on_missing,
                )
        elif key == "items":
            _describe(
                value,
                path,
                texts,
                defs,
                tool,
                seen,
                found,
                partial=partial,
                kept=kept,
                on_missing=on_missing,
            )
        elif key in ("anyOf", "oneOf", "allOf") and isinstance(value, list):
            for schema in value:
                _describe(
                    schema,
                    path,
                    texts,
                    defs,
                    tool,
                    seen,
                    found,
                    partial=partial,
                    kept=kept,
                    on_missing=on_missing,
                )
        elif key == "$ref" and isinstance(value, str):
            target = value.rsplit("/", 1)[-1]
            if (target, path) not in seen and target in defs:
                seen.add((target, path))
                _describe(
                    defs[target],
                    path,
                    texts,
                    defs,
                    tool,
                    seen,
                    found,
                    partial=partial,
                    kept=kept,
                    on_missing=on_missing,
                )


def _keep_full(where: str) -> None:
    if where not in _KEPT_FULL:
        _KEPT_FULL.add(where)
        logger.warning("minimal tool descriptions: none for %s, so the full text stays", where)


def _keep_built(where: str) -> None:
    if where not in _KEPT_BUILT:
        _KEPT_BUILT.add(where)
        logger.warning("shared tool texts: none for %s, so the built text stays", where)


def _fields(tool: FunctionType) -> dict[str, Any]:
    hints = get_type_hints(tool, include_extras=True)
    fields: dict[str, Any] = {}
    for name, parameter in inspect.signature(tool).parameters.items():
        if name == CALL_PARAMETER:
            continue
        if parameter.kind not in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY):
            raise TypeError(f"{tool.__name__}: parameter {name} cannot be sent by name")
        annotation = hints.get(name, Any)
        default = (
            PydanticUndefined if parameter.default is inspect.Parameter.empty else parameter.default
        )
        if get_origin(annotation) is Annotated:
            info = FieldInfo.from_annotation(annotation)
            info.default = default
            fields[name] = (info.annotation, info)
        else:
            fields[name] = (annotation, default)
    return fields


__all__ = [
    "CALL_PARAMETER",
    "described_declaration",
    "described_paths",
    "tool_declaration",
    "unstated_declaration",
]
