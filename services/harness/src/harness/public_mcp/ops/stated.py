"""The words of a macro's call, the call it sends and the refusal it answers instead.

- `resolve` turns a word into a column, and is the only reader of
  `harness.public_mcp.ops.roles.ROLE_WORDS`: a word equal to a column is that column, a role
  word is its first candidate among the columns, and any other word refuses
  `role_unresolved`, listing the columns.
- `PickedCall` is a call a macro sends, and `PickRefusal` why it sends none
  (`harness.public_mcp.tools.steps.version_calls`).
- `facts_unavailable` is the refusal over a frame that holds no dataset version, for which
  no call can be worked out. It names the verb to call directly (`fix.verb`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from common.mcp.echoed_text import quoted_value
from common.reading.lists import joined
from common.reading.role_nouns import MEMBER_NOUNS, role_nouns

from harness.public_mcp.codes import PublicCode
from harness.public_mcp.ops.roles import ROLE_WORDS

type Verb = Literal["rank", "growth", "aggregate", "share_of"]

TIME_PERIOD = "time_period"
ROLE_UNRESOLVED = "role_unresolved"
MOVE_UNSTATED = "move_unstated"


@dataclass(frozen=True, kw_only=True)
class PickedCall:
    """One call a macro sends: the analysis verb and every argument but the frame."""

    verb: Verb
    arguments: dict[str, Any]


@dataclass(frozen=True, kw_only=True)
class PickRefusal:
    """Why a macro sends no call: the refusal `code`, a `message` and its `fix`. A
    corrected call mends it."""

    code: PublicCode
    message: str
    fix: dict[str, Any] = field(default_factory=dict)


def resolve(word: str, columns: Sequence[str]) -> str | PickRefusal:
    """The one of `columns` `word` names: itself when it is one, else a role word's first
    candidate among them (`ROLE_WORDS`), else the `role_unresolved` refusal listing
    `columns`."""
    if word in columns:
        return word
    for column in ROLE_WORDS.get(word.strip().lower(), ()):
        if column in columns:
            return column
    named = [_column_words(column) for column in columns]
    listed = f" Name {joined(named, conjunction='or')}." if columns else " This frame has none."
    return PickRefusal(
        code=ROLE_UNRESOLVED,
        message=f"{quoted_value(word)} names none of the columns this call can be over." + listed,
        fix={"columns": list(columns)},
    )


def _column_words(column: str) -> str:
    """`column` as a model reads it: the noun of its role with the key it passes back,
    such as "the provider (financingProvider)", else the key alone."""
    if column == TIME_PERIOD:
        return f"the period ({column})"
    if (nouns := role_nouns(column)) != MEMBER_NOUNS:
        return f"the {nouns[0]} ({column})"
    return column


def facts_unavailable(verb: str) -> PickRefusal:
    """The refusal over a frame that holds no dataset version, naming `verb`, the verb
    to call directly, and where its arguments are listed. The macro prefixes its name."""
    return PickRefusal(
        code="facts_unavailable",
        message=f"Which call to make cannot be worked out for this frame. Call {verb} "
        f"directly; describe op:{verb} lists the arguments it takes.",
        fix={"verb": verb},
    )
