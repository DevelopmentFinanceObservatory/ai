from __future__ import annotations

import ast
import importlib
import inspect
import pkgutil
from types import ModuleType

import presentation_mcp

_CODE_KEYWORD = {"Refusal": "error", "PlatformError": "code"}


def presentation_refusal_codes(*classes: str) -> set[str]:
    """Every code presentation-mcp states, read from its source: each literal or module constant
    passed to a `Refusal` or `PlatformError`. A code relayed from an apis problem document is
    left out.
    """
    modules = [
        importlib.import_module(found.name)
        for found in pkgutil.walk_packages(presentation_mcp.__path__, "presentation_mcp.")
    ]
    return {
        code
        for module in modules
        for name in classes or _CODE_KEYWORD
        for code in _stated_codes(module, name, _CODE_KEYWORD[name])
    }


def _stated_codes(module: ModuleType, callee: str, keyword: str) -> set[str]:
    stated = {
        _constant(argument.value, module)
        for call in ast.walk(ast.parse(inspect.getsource(module)))
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == callee
        for argument in call.keywords
        if argument.arg == keyword
    }
    return {code for code in stated if isinstance(code, str)}


def _constant(value: ast.expr, module: ModuleType) -> object:
    match value:
        case ast.Constant():
            return value.value
        case ast.Name():
            return getattr(module, value.id, None)
        case _:
            return None
