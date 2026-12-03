"""The shapes of `ask_user` and `get_skill`, for every harness agent that offers them.

The minimal-surface texts (`harness.shared_tool_texts`) and the parameter
shapes are stated once here, and each agent supplies only the body: Studio's
orchestrator serves the texts through `orchestrator.minimal_surface`, and a
second agent builds its declaration from `ask_user_fields` and
`get_skill_fields` with `orchestrator.declarations.described_declaration`. The
orchestrator's full-surface texts stay in `harness.orchestrator_tools`.

`ask_user`'s parameters are `AskQuestion` and `AskOption`
(`harness.graph.state`), the models a pause stores as `PendingAsk`.
`get_skill`'s parameters are read from data-mcp's tool
(`data_mcp.get_skill_tool.get_skill`), the call every body ends in, so a
parameter added, renamed, retyped or re-defaulted there reaches every
declaration (`get_skill_fields`). Its length and offset bounds stay on
data-mcp's side, which checks every call: a declaration carries types,
defaults and texts, and Gemini does not hold a call to the declared bounds.
The public `/mcp` `get_skill` keeps data-mcp's own description.
"""

from __future__ import annotations

import inspect
from typing import Any, get_type_hints

from data_mcp.get_skill_tool import get_skill as _data_mcp_get_skill
from pydantic.fields import FieldInfo
from pydantic_core import PydanticUndefined

from harness.graph.state import AskOption, AskQuestion
from harness.shared_tool_texts import (
    ASK_USER_DESCRIPTION,
    ASK_USER_NAME,
    ASK_USER_PARAM_DESCRIPTIONS,
    GET_SKILL_DESCRIPTION,
    GET_SKILL_NAME,
    GET_SKILL_PARAM_DESCRIPTIONS,
)


def ask_user_fields() -> dict[str, tuple[Any, FieldInfo]]:
    """`ask_user`'s parameter as `pydantic.create_model` takes it."""
    return {"questions": (list[AskQuestion], FieldInfo(annotation=list[AskQuestion]))}


def get_skill_fields() -> dict[str, tuple[Any, FieldInfo]]:
    """`get_skill`'s parameters as `pydantic.create_model` takes them, in
    data-mcp's order: each one's type and default from data-mcp's tool, and
    its text from `GET_SKILL_PARAM_DESCRIPTIONS`, with no bounds.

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
    "ASK_USER_DESCRIPTION",
    "ASK_USER_NAME",
    "ASK_USER_PARAM_DESCRIPTIONS",
    "GET_SKILL_DESCRIPTION",
    "GET_SKILL_NAME",
    "GET_SKILL_PARAM_DESCRIPTIONS",
    "AskOption",
    "AskQuestion",
    "ask_user_fields",
    "get_skill_fields",
]
