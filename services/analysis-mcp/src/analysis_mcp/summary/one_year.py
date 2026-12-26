"""The `one_year_members` of dfo-apis' analysis answer: for each change between two
years and each role its totals pool, the members with a figure in one of the two years
alone. The answer states amounts; `analysis_mcp.digest.one_year` decides which of them
a reader is told of."""

from __future__ import annotations

from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from analysis_mcp.summary.models import Unit


class _Stated(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)


class ChangeFrame(_Stated):
    """The frame of totals a change reads."""

    spec_id: str
    content_version: str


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
    """One change and one pooled role. `groups` come with the largest effect on their own
    change first, and each of the `groups_omitted` has an effect no larger than the last
    one's. Two roles of one change count the same rows, so their amounts do not add."""

    frame: ChangeFrame
    window_start: str
    window_end: str
    end_is_latest: bool
    role: str
    unit: Unit = None
    groups: tuple[OneYearGroup, ...]
    groups_omitted: int = Field(ge=0)
