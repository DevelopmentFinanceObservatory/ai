"""The minimal planner's three tool declarations: `plan`, `ask_user` and `get_skill`.

`plan` takes the draft program (`harness.agents.planner.draft.model.Draft`) as two flat lists, with
no `$ref` and no `anyOf`: `reads`, each read of a reading or of a measure, and `steps`,
each computing from a read or an earlier step, which states the `op` and the `of`
every op takes. Its description carries the read forms and the op signatures, and a
property whose name does not say what it holds a text of ten words or fewer; the
instruction says how a step marks its asks. The server checks which fields each op
takes (`harness.agents.planner.draft.lower.lower`). `removed_asks` numbers the asks a change of a
plan removes, and `new_question` marks a change that asks a different question, sent
with nothing else.

`ask_user` and `get_skill` are built from `harness.tools.shared` through the walk the
orchestrator's served declarations take
(`harness.agents.orchestrator.declarations.described_declaration`), so this module states no text
for them and the two agents declare the same schema.
"""

from __future__ import annotations

from typing import Any

from google.genai import types

from harness.agents.orchestrator.declarations import described_declaration
from harness.agents.planner.draft.model import Op
from harness.plan.texts import (
    ASK_USER_DESCRIPTION,
    ASK_USER_NAME,
    ASK_USER_PARAM_DESCRIPTIONS,
    GET_SKILL_DESCRIPTION,
    GET_SKILL_NAME,
    GET_SKILL_PARAM_DESCRIPTIONS,
)
from harness.tools.shared import ask_user_fields, get_skill_fields

PLAN_NAME = "plan"
# The outcome of a call answered after an earlier call of its response ended the run,
# which runs nothing and which the model never reads (`harness.agents.planner.run`).
NOT_RUN = "not_run"

PLAN_DESCRIPTION = """\
Record the program. Returns ok, or every problem with its fix.
read(spec, last?, from?, to?): a reading, by its id
read(measure, who?, across?, last?, from?, to?, unit?, code?, source?): where no reading fits
aggregate(of, by?, how=sum, without?): total or average per period, by at most one side; for one share \
of named parties "together" or "combined", total them first with by=none
  how: also mean, or max or min for the highest or lowest, which names its year
  without: names a sum leaves out, a group by its own name, of a side read member by member; with by of
  that side, it lists the others; use it, not a total minus another
top_n(of, by, n=10, how=largest, per_period?, last?, from?, to?): n=0 keeps the whole ranking
share_of_total(of, over): the read's share of the whole of one side
share_of(of, per, how, over: side|none): how=share when of is part of per, a percentage; ratio for two measures
change_over(of, from?, to?, change=relative)
compare(of, with, how=difference): difference or sum of two results
join(of, with)
filter(of, keep): named members, a place level, or a threshold
last=5, alone, is the latest five years. A period is "2019" or "latest"; in change_over \
also "5 years before latest"."""


def _text(description: str) -> dict[str, Any]:
    return {"type": "string", "description": description}


def _texts(description: str) -> dict[str, Any]:
    return {"type": "array", "items": {"type": "string"}, "description": description}


_PARTY: dict[str, Any] = {
    "type": "object",
    "properties": {
        "name": _text("As the question names it."),
        "role": _text("donor, recipient, creditor or debtor."),
        "members": {"type": "boolean", "description": "True to read each member."},
    },
    "required": ["name"],
}

_LEFT_OUT: dict[str, Any] = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "role": _text("Its side, as donor or sector."),
    },
    "required": ["name", "role"],
}

_UNIT: dict[str, Any] = {
    "type": "object",
    "description": "Unit the question states.",
    "properties": {
        "currency": _text("e.g. USD."),
        "prices": {
            "type": "string",
            "enum": ["current", "constant"],
            "description": "Price basis.",
        },
        "base_year": {"type": "integer", "description": "For constant prices."},
    },
    "required": ["currency", "prices"],
}

_ASK: dict[str, Any] = {"type": "array", "items": {"type": "integer"}}

_PICKED: dict[str, Any] = {
    "type": "object",
    "description": "The user's picks; keep as sent.",
    "properties": {
        "n": {"type": "integer"},
        "years": {"type": "string", "enum": ["sum", "mean"]},
        "scope": {"type": "string", "enum": ["pooled", "per_axis"]},
    },
}

_READ: dict[str, Any] = {
    "type": "object",
    "properties": {
        "id": {"type": "string"},
        "ask": _ASK,
        "spec": _text("A reading's id."),
        "measure": _text("What is measured."),
        "who": {"type": "array", "items": _PARTY, "description": "Parties it names."},
        "across": _texts("Sides read member by member."),
        "unit": _UNIT,
        "code": _text("Series code the question names."),
        "source": _text("Publisher the question names."),
        "from": _text("First period."),
        "to": _text("Last period."),
        "last": {"type": "integer", "description": "Latest years to take."},
    },
    "required": ["id"],
}

_STEP: dict[str, Any] = {
    "type": "object",
    "properties": {
        "id": {"type": "string"},
        "op": {
            "type": "string",
            "enum": [op.value for op in Op if op is not Op.READ],
        },
        "ask": _ASK,
        "of": _text("Step it computes from."),
        "with": _text("Second step it uses."),
        "per": _text("Step it divides by."),
        "by": _text("Side it groups or ranks by."),
        "over": _text("Side the whole spans."),
        "without": {"type": "array", "items": _LEFT_OUT},
        "n": {"type": "integer", "description": "How many to keep."},
        "per_period": {"type": "boolean", "description": "True to rank each period apart."},
        "from": _text("First period."),
        "to": _text("Last period."),
        "last": {"type": "integer", "description": "Latest years to take."},
        "how": _text("The variant its signature lists."),
        "change": _text("relative or absolute."),
        "keep": _texts("What it keeps."),
        "picked": _PICKED,
    },
    "required": ["id", "op", "of"],
}

PLAN_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "reads": {"type": "array", "items": _READ},
        "steps": {"type": "array", "items": _STEP},
        "declined": {
            "type": "array",
            "description": "Asks no step answers.",
            "items": {
                "type": "object",
                "properties": {
                    "ask": {"type": "integer", "description": "The ask's number."},
                    "why": _text("Why."),
                },
                "required": ["ask", "why"],
            },
        },
        "removed_asks": {
            "type": "array",
            "items": {"type": "integer"},
            "description": "Asks the user's change removes.",
        },
        "new_question": {
            "type": "boolean",
            "description": "True when the change asks a different question; send nothing else.",
        },
    },
}


def plan_declaration() -> types.FunctionDeclaration:
    """The `plan` tool's declaration."""
    return types.FunctionDeclaration(
        name=PLAN_NAME, description=PLAN_DESCRIPTION, parameters_json_schema=PLAN_PARAMETERS
    )


def ask_user_declaration() -> types.FunctionDeclaration:
    """`ask_user` as `harness.tools.shared` states it, the orchestrator's own parameters."""
    return described_declaration(
        ASK_USER_NAME,
        description=ASK_USER_DESCRIPTION,
        fields=ask_user_fields(),
        texts=ASK_USER_PARAM_DESCRIPTIONS,
    )


def get_skill_declaration() -> types.FunctionDeclaration:
    """`get_skill` as `harness.tools.shared` states it, data-mcp's parameters."""
    return described_declaration(
        GET_SKILL_NAME,
        description=GET_SKILL_DESCRIPTION,
        fields=get_skill_fields(),
        texts=GET_SKILL_PARAM_DESCRIPTIONS,
    )


def declarations() -> list[types.FunctionDeclaration]:
    """The three declarations the minimal planner sends, in a fixed order."""
    return [plan_declaration(), ask_user_declaration(), get_skill_declaration()]


__all__ = [
    "NOT_RUN",
    "PLAN_DESCRIPTION",
    "PLAN_NAME",
    "PLAN_PARAMETERS",
    "ask_user_declaration",
    "declarations",
    "get_skill_declaration",
    "plan_declaration",
]
