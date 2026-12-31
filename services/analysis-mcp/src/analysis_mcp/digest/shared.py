"""How a verb's digest words its cells, counts, units, lists and caveats.

The harness reads `structuredContent` in code, so a model only ever sees the digest
(`analysis_mcp.derive.answer`). The harness's step runner keeps it as its step's
`StepRecord.digest`, and `harness.graph` carries that into `narrate`'s `step_summaries`.
Everything the model needs to act on has to be in this text: the computed numbers, what is
missing and the caveats. The result's own `{spec_id, content_version}` pair rides in
`structuredContent` (`analysis_mcp.summary.result.VerbResult`), and a `run_steps` answer
prints it once per returned block.

Every number prints through `common.reading.figures`, its unit inside the figure. Every
cell reads as its label alone where one was read, else as its value (`key_text`). A list
too long to print is stated as its count and what it varies by (`cut_list_sentence`).

Studio's verb calls ask for lists as counts (`DigestLists`, read from the request's
`_meta` by `analysis_mcp.runner.pipeline`).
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

# The label `cell_name` names a cell by, set while a digest renders.
cell_label: ContextVar[Callable[[str, str], str | None]] = ContextVar(
    "cell_label", default=NO_LABELS.label
)


# ----------------------------------------------------------------------------
# How lists print


class DigestLists(BaseModel):
    """How a caller asks a digest to print its lists, sent on a verb call's request
    `_meta` under `common.mcp.meta_keys.DIGEST_LISTS_META_KEY`. `lines="counts"` states
    a result over several periods by its series, which take the fewest lines
    (`analysis_mcp.derive.answer.DerivedAnswer`)."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    lines: Literal["counts", "all"] = "all"

    @classmethod
    def of(cls, stated: object) -> DigestLists | None:
        """`stated`, a request's `_meta` value, as `DigestLists`; `None` for none or
        for one outside this shape."""
        if not isinstance(stated, Mapping):
            return None
        try:
            return cls.model_validate(stated)
        except ValidationError:
            return None


_digest_lists: ContextVar[DigestLists | None] = ContextVar("digest_lists", default=None)


@contextmanager
def listing(lists: DigestLists | None) -> Generator[None]:
    """Render the digests within the block with their lists as `lists` asks."""
    token = _digest_lists.set(lists)
    try:
        yield
    finally:
        _digest_lists.reset(token)


def counts_only() -> bool:
    """Whether the caller asked for lists as counts."""
    lists = _digest_lists.get()
    return lists is not None and lists.lines == "counts"


# ----------------------------------------------------------------------------
# Caveats


# The heading of the section listing the caveats a verb's result states
# (`result_warnings_block`).
RESULT_WARNINGS_HEADING = "warnings:"
RESULT_WARNING_BULLET = "  - "

# The caveats the digest rendering now lists (`stating_caveats`), `None` outside one.
_stated_caveats: ContextVar[list[str] | None] = ContextVar("stated_caveats", default=None)


def result_warnings_block(warnings: Sequence[str], *, limit: int = MAX_LABEL_CHARS) -> str:
    """The section of a digest listing `warnings`, the caveats a verb's result states,
    such as a facet `compare` chose on its own, each on one line, capped at `limit`
    characters (`capped_text`). Inside `stating_caveats` the lines it lists are its caveats."""
    lines = [capped_text(warning, limit=limit) for warning in warnings]
    if (stated := _stated_caveats.get()) is not None:
        stated[:] = lines
    return "\n".join(
        [RESULT_WARNINGS_HEADING, *(f"{RESULT_WARNING_BULLET}{line}" for line in lines)]
    )


@contextmanager
def stating_caveats() -> Generator[list[str]]:
    """The caveats the digest rendered within the block lists under its `warnings:`
    heading, as `result_warnings_block` writes them, filled as it renders: the analysis
    runner carries them in `_meta` (`common.mcp.meta_keys.RESULT_CAVEATS_META_KEY`), so
    a `run_steps` step line names them for a step whose digest the answer leaves out."""
    stated: list[str] = []
    token = _stated_caveats.set(stated)
    try:
        yield stated
    finally:
        _stated_caveats.reset(token)


# ----------------------------------------------------------------------------
# Cells, nouns and counts


def cell_name(column: str, value: str) -> str:
    """The text of the cell `value` of `column`: its label alone where one was read
    (`cell_label`), else the value, escaped and capped."""
    label = cell_label.get()(column, value)
    return truncate_value(value if label is None else label)


def key_text(key: Sequence[tuple[str, str]]) -> str:
    """An entity or group key as its cells' labels (`cell_name`), `separated`. An empty key
    reads "all rows"."""
    if not key:
        return "all rows"
    return separated([cell_name(column, value) for column, value in key])


def separated(texts: Sequence[str]) -> str:
    """`texts` joined by commas, or by semicolons when one of them holds a comma, so a
    label such as "Gavi, the Vaccine Alliance" reads as one."""
    return ("; " if any("," in text for text in texts) else ", ").join(texts)


_PERIOD_COLUMN = "time_period"
_STAT_VAR_COLUMN = "stat_var"


def column_nouns(column: str) -> tuple[str, str]:
    """The singular and plural nouns a key column's members are called by: `period`
    for the period, `measure` for the StatVar, a flow role's nouns (`role_nouns`:
    `provider` for an origin role, `recipient` for a destination role, `place` for
    `observationAbout`), else the column's values under the name the call gave it."""
    if column == _STAT_VAR_COLUMN:
        return "measure", "measures"
    if column == _PERIOD_COLUMN:
        return "period", "periods"
    nouns = role_nouns(column)
    if nouns != MEMBER_NOUNS:
        return nouns
    return f"{column} value", f"{column} values"


def counted(count: int, nouns: tuple[str, str]) -> str:
    """`3 providers`, or `1 provider`."""
    return f"{count:,} {nouns[count != 1]}"


def span_text(first: str, last: str) -> str:
    """`2010 to 2023`, or the one period."""
    return first if first == last else f"{first} to {last}"


def cut_list_sentence(
    count: int, nouns: tuple[str, str], *, columns: Sequence[str], by_period: bool = False
) -> str:
    """The sentence a list too long to print reads as: its count, what it varies by, and
    the calls that show it."""
    axes = [column_nouns(column)[0] for column in columns if column != _PERIOD_COLUMN]
    if by_period or _PERIOD_COLUMN in columns:
        axes.append("period")
    head = f"{counted(count, nouns)}, by {joined(axes)}" if axes else counted(count, nouns)
    return f"{head}. top_n ranks them and chart draws them."


# ----------------------------------------------------------------------------
# Units


def unit_sentence(units: Sequence[UnitReading]) -> str | None:
    """`Values are in constant 2020 prices, euros.`: the units whose figures do not
    carry their whole reading, a money unit's price basis or a composed unit's
    denominator, which a symbol alone leaves out. `None` when every figure reads whole."""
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


# The most characters of a digest's first line a `run_steps` step line shows
# (`harness.public_mcp.tools.steps.run`), so a header puts what must reach it within them.
LEAD_CHARS = 200


def printed(values: Sequence[float], *, unit: UnitReading) -> dict[float, str]:
    """Each of `values` as text, printed together as one set of operands
    (`printed_operands`), keyed by the value: a list read side by side, whose values
    within ten times of the largest share its precision."""
    unique = list(dict.fromkeys(values))
    shown = printed_operands(unique, unit=unit).operands
    return {value: figure.text for value, figure in zip(unique, shown, strict=True)}


def ordinal_text(value: float) -> str:
    """`12th`, `1st`, `22nd`: a rank position as an ordinal."""
    number = int(value)
    suffix = (
        "th"
        if 10 <= number % 100 <= 20
        else {1: "st", 2: "nd", 3: "rd"}.get(number % 10, "th")  # codespell:ignore
    )
    return f"{number}{suffix}"
