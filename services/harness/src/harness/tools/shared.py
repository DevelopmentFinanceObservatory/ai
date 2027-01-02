"""The shapes of `ask_user` and `get_skill`, for every harness agent that offers them.

`get_skill`'s parameters are read from data-mcp's tool, so a change there reaches every declaration.
Its bounds are left to data-mcp, which checks every call, since Gemini does not hold a call to the
declared bounds.
"""

from __future__ import annotations

import inspect
from typing import Any, get_type_hints

from data_mcp.skills.tool import get_skill as _data_mcp_get_skill
from pydantic.fields import FieldInfo
from pydantic_core import PydanticUndefined

from harness.plan.texts import (
    GET_SKILL_PARAM_DESCRIPTIONS,
)
from harness.turn.slots.asks import AskQuestion


def ask_user_fields() -> dict[str, tuple[Any, FieldInfo]]:
    return {"questions": (list[AskQuestion], FieldInfo(annotation=list[AskQuestion]))}


def get_skill_fields() -> dict[str, tuple[Any, FieldInfo]]:
    """`get_skill`'s parameters as data-mcp types and defaults them, with the harness's texts and no
    bounds.

    Raises:
        KeyError: data-mcp's tool has a parameter this module states no text for.
    """
    hints = get_type_hints(_data_mcp_get_skill, include_extras=True)
    fields: dict[str, tuple[Any, FieldInfo]] = {}
    for name, parameter in inspect.signature(_data_mcp_get_skill).parameters.items():
        annotation = FieldInfo.from_annotation(hints[name]).annotation
        default = (
            PydanticUndefined if parameter.default is inspect.Parameter.empty else parameter.default
        )
        fields[name] = (
            annotation,
            FieldInfo(
                annotation=annotation,
                default=default,
                description=GET_SKILL_PARAM_DESCRIPTIONS[name],
            ),
        )
    return fields


__all__ = [
    "ask_user_fields",
    "get_skill_fields",
]
