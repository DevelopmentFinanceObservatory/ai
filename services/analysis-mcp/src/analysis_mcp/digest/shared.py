"""How a verb's digest words its cells, counts, units, lists and caveats.

A model only ever sees the digest, so all it needs to act on has to be in this text.
"""

from __future__ import annotations

from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Literal

from common.mcp.echoed_text import MAX_LABEL_CHARS, capped_text, truncate_value
from common.reading.breakdown_labels import NO_LABELS
from common.reading.figures import (
    UnitReading,
    printed_operands,
)
from common.reading.lists import joined
from common.reading.role_nouns import MEMBER_NOUNS, role_nouns
from pydantic import BaseModel, ConfigDict, ValidationError

cell_label: ContextVar[Callable[[str, str], str | None]] = ContextVar(
    "cell_label", default=NO_LABELS.label
)


class DigestLists(BaseModel):
    """How a caller asks a digest to print its lists, sent on a verb call's request
    `_meta` under `common.mcp.meta_keys.DIGEST_LISTS_META_KEY`. `lines="counts"` states
    a result over several periods by its series, which take the fewest lines
    (`analysis_mcp.derive.answer.DerivedAnswer`)."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    lines: Literal["counts", "all"] = "all"

    @classmethod
    def of(cls, stated: object) -> DigestLists | None:
        """`None` for no value or for one outside this shape."""
        if not isinstance(stated, Mapping):
            return None
        try:
            return cls.model_validate(stated)
        except ValidationError:
            return None


_digest_lists: ContextVar[DigestLists | None] = ContextVar("digest_lists", default=None)


@contextmanager
def listing(lists: DigestLists | None) -> Generator[None]:
    token = _digest_lists.set(lists)
    try:
        yield
    finally:
        _digest_lists.reset(token)


def counts_only() -> bool:
    lists = _digest_lists.get()
    return lists is not None and lists.lines == "counts"


RESULT_WARNINGS_HEADING = "warnings:"
RESULT_WARNING_BULLET = "  - "

_stated_caveats: ContextVar[list[str] | None] = ContextVar("stated_caveats", default=None)


def result_warnings_block(warnings: Sequence[str], *, limit: int = MAX_LABEL_CHARS) -> str:
    lines = [capped_text(warning, limit=limit) for warning in warnings]
    if (stated := _stated_caveats.get()) is not None:
        stated[:] = lines
    return "\n".join(
        [RESULT_WARNINGS_HEADING, *(f"{RESULT_WARNING_BULLET}{line}" for line in lines)]
    )


@contextmanager
def stating_caveats() -> Generator[list[str]]:
    """Filled as the digest renders, so that a `run_steps` step line can name the caveats of a step
    whose digest the answer leaves out.
    """
    stated: list[str] = []
    token = _stated_caveats.set(stated)
    try:
        yield stated
    finally:
        _stated_caveats.reset(token)


def cell_name(column: str, value: str) -> str:
    label = cell_label.get()(column, value)
    return truncate_value(value if label is None else label)


def key_text(key: Sequence[tuple[str, str]]) -> str:
    if not key:
        return "all rows"
    return separated([cell_name(column, value) for column, value in key])


def separated(texts: Sequence[str]) -> str:
    """Semicolons when a text has a comma, so a label such as "Gavi, the Vaccine Alliance" reads as
    one.
    """
    return ("; " if any("," in text for text in texts) else ", ").join(texts)


_PERIOD_COLUMN = "time_period"
_STAT_VAR_COLUMN = "stat_var"


def column_nouns(column: str) -> tuple[str, str]:
    if column == _STAT_VAR_COLUMN:
        return "measure", "measures"
    if column == _PERIOD_COLUMN:
        return "period", "periods"
    nouns = role_nouns(column)
    if nouns != MEMBER_NOUNS:
        return nouns
    return f"{column} value", f"{column} values"


def counted(count: int, nouns: tuple[str, str]) -> str:
    return f"{count:,} {nouns[count != 1]}"


def span_text(first: str, last: str) -> str:
    return first if first == last else f"{first} to {last}"


def cut_list_sentence(
    count: int, nouns: tuple[str, str], *, columns: Sequence[str], by_period: bool = False
) -> str:
    axes = [column_nouns(column)[0] for column in columns if column != _PERIOD_COLUMN]
    if by_period or _PERIOD_COLUMN in columns:
        axes.append("period")
    head = f"{counted(count, nouns)}, by {joined(axes)}" if axes else counted(count, nouns)
    return f"{head}. top_n ranks them and chart draws them."


def unit_sentence(units: Sequence[UnitReading]) -> str | None:
    """A symbol alone leaves out a price basis or a composed unit's denominator."""
    labels = list(
        dict.fromkeys(
            truncate_value(unit.label)
            for unit in units
            if unit.label
            and (
                unit.kind in ("other", "rate")
                or (unit.kind == "money" and unit.label != unit.currency_noun)
            )
        )
    )
    return f"Values are in {joined(labels)}." if labels else None


# The start of a digest's first line that a `run_steps` step line shows.
LEAD_CHARS = 200


def printed(values: Sequence[float], *, unit: UnitReading) -> dict[float, str]:
    """Printed as one set of operands: values within ten times of the largest share its precision."""
    unique = list(dict.fromkeys(values))
    shown = printed_operands(unique, unit=unit).operands
    return {value: figure.text for value, figure in zip(unique, shown, strict=True)}


def ordinal_text(value: float) -> str:
    number = int(value)
    suffix = (
        "th"
        if 10 <= number % 100 <= 20
        else {1: "st", 2: "nd", 3: "rd"}.get(number % 10, "th")  # codespell:ignore
    )
    return f"{number}{suffix}"
