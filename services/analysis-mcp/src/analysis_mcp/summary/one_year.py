"""The `one_year_members` of dfo-apis' analysis answer: for each change between two
years and each role its totals pool, the members with a figure in one of the two years
alone. The answer states amounts; `analysis_mcp.digest.one_year` decides which of them
a reader is told of."""

from __future__ import annotations

from typing import Annotated, Self

from common.materialisation.frame_ref import FrameRef
from dfo_frame_grammar.grammar import UnitCell, unit_cell_from_json
from pydantic import BaseModel, ConfigDict, Field, PlainValidator, model_validator

# A unit cell read from its pin form.
type Unit = Annotated[UnitCell | None, PlainValidator(unit_cell_from_json)]


class _Stated(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)


class MemberFigure(_Stated):
    """One member and its amount in the one year it has a figure for."""

    member: str
    amount: float


class YearFigures(_Stated):
    """The members with a figure in this year and none in the other: how many, what
    they add up to, and the largest of them, largest first."""

    count: int = Field(ge=0)
    amount: float
    largest: tuple[MemberFigure, ...]

    @model_validator(mode="after")
    def _names_a_counted_member(self) -> Self:
        if self.count and not self.largest:
            raise ValueError("a year with members names none of them")
        return self


class OneYearGroup(_Stated):
    """One change, of the entity `key` names or, with an empty `key`, of the one total."""

    key: dict[str, str]
    value_start: float
    value_end: float
    start_only: YearFigures
    end_only: YearFigures


class OneYearMembers(_Stated):
    """One change and one pooled role, `frame` being the totals it compares. `groups` come
    with the largest effect on their own change first, and each of the `groups_omitted` has
    an effect no larger than the last one's. `groups_compared` is how many groups the change
    has in the answer, those with no such member included, None where the answer does not
    say, and `end_is_latest` is false where it does not know. Two roles of one change count
    the same rows, so their amounts do not add. `step` is the name of those totals in a
    calculation of several steps, which has two of them over one frame."""

    frame: FrameRef
    step: str = ""
    window_start: str
    window_end: str
    end_is_latest: bool = False
    role: str
    unit: Unit = None
    groups: tuple[OneYearGroup, ...]
    groups_omitted: int = Field(ge=0)
    groups_compared: int | None = Field(default=None, ge=0)
