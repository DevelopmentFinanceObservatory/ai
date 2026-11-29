"""The move facts dfo-apis states over a frame, as far as the `Next:` line reads them.

dfo-apis states `move_facts` (`dfo_analysis_engine.engine.move_facts.MoveFacts`) on a
mint manifest and on an analysis verb summary. The line reads two of them:
`additive_across_entities`, for a verb result whose values its parameters do not settle
(`analysis_mcp.output_shape`), and `periods.complete_through`: the last period before the first one the frame serves
partly reported or projected, its last period when it serves none, and `None` when its
first period is partial or its version states no partial periods. `get_data`
(`data_mcp.frame_facts`) and the analysis verbs (`analysis_mcp.output_shape`) end a
`rank` or `growth` call there (`complete_years`).

The facts only feed that line, so a value outside the contract reads as absent with
one warning (`LineOnly`), and the call answers as it would without it. Every model
ignores fields it does not read.
"""

from __future__ import annotations

import logging
import re
from typing import Annotated

from pydantic import (
    BaseModel,
    ConfigDict,
    ValidationError,
    ValidationInfo,
    ValidatorFunctionWrapHandler,
    WrapValidator,
)

logger = logging.getLogger(__name__)

# A calendar year in ASCII digits: `str.isdigit` and Python's `\d` also pass `²⁰²⁴`,
# which `int` refuses, and `٢٠٢٤`. Arrow's regex kernels take the same pattern.
CALENDAR_YEAR = re.compile(r"[0-9]{4}")


def _line_only(absent: object) -> WrapValidator:
    """A validator that reads a field as it is stated, or as `absent` with one warning
    when it is outside the contract."""

    def read(value: object, handler: ValidatorFunctionWrapHandler, info: ValidationInfo) -> object:
        try:
            return handler(value)
        except ValidationError:
            logger.warning(
                "dfo-apis stated %s outside the contract; read as absent", info.field_name
            )
            return absent

    return WrapValidator(read)


# A field that only feeds the `Next:` line. The line is advice on a call that already
# answered, so a malformed value leaves the line without it and the call answers as it
# did before the field was read.
LineOnly = _line_only(None)


class MovePeriods(BaseModel):
    """The periods a frame holds, of which the line keeps `complete_through`. `None`
    leaves no period complete."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    complete_through: Annotated[str | None, LineOnly] = None


class MoveFacts(BaseModel):
    """The move facts over a frame that its `Next:` line reads. `additive_across_entities`
    is whether a sum over the frame's entities is a total, `None` where no source says.
    Each field is read apart, so `periods` outside the contract reads as `MovePeriods()`
    and leaves `additive_across_entities` as stated."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    periods: Annotated[MovePeriods, _line_only(MovePeriods())] = MovePeriods()
    additive_across_entities: Annotated[bool | None, LineOnly] = None


def complete_years(
    first: int, last: int, move_facts: MoveFacts | None
) -> tuple[str, str] | tuple[None, None]:
    """The first and last year a `rank` or `growth` call over the years `first` to
    `last` spans: `last` cut at `move_facts.periods.complete_through`, or `(None, None)`
    when no move facts are stated, `complete_through` is no calendar year, or it falls
    before `first`."""
    through = move_facts.periods.complete_through if move_facts is not None else None
    if through is None or not calendar_year(through):
        return None, None
    cut = min(last, int(through))
    return (str(first), str(cut)) if cut >= first else (None, None)


def calendar_year(period: str) -> bool:
    """Whether `period` is a calendar year (`CALENDAR_YEAR`), such as `2024`."""
    return CALENDAR_YEAR.fullmatch(period) is not None
