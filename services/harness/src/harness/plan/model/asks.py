from __future__ import annotations

from typing import Annotated

from dfo_analysis_engine.spec.hashed_fields import HASHED_WHEN_SET
from pydantic import Field, field_validator, model_validator

from harness.plan.model.requirements import MAX_PLAN_ASKS
from harness.plan.model.text import MAX_ASK_CHARS, MAX_HELD_REQUIREMENTS
from harness.plan.terms.parties import (
    BREAKDOWN_WORDS,
    PARTY_ROLES,
    BreakdownWord,
    PartyRole,
    without_repeated_country,
    words_for_one_party,
)
from harness.plan.terms.records import Period, StrictModel


class ServedYears(StrictModel):
    """The years the results answering one ask, known by its words, covered in the first version
    of the plan to answer it. Two asks of the same words share a record holding the years of both."""

    ask: str = Field(min_length=1, max_length=MAX_ASK_CHARS)
    # At most one for each requirement the plan holds: each result covers one period.
    periods: tuple[Period, ...] = Field(max_length=MAX_HELD_REQUIREMENTS)


class AskBreakdown(StrictModel):
    """The parties one ask the brief lists breaks its answer down by, and those it totals across.

    `by` holds one word for each side of the flow: one ask is one output,
    whose flow has one giving and one receiving party, so two words for one
    side (`harness.plan.terms.parties.words_for_one_party`) are two outputs and are
    rejected. `country` names the places of a measure with no flow, or the
    receiving party of one that has a flow, so it is dropped beside a receiving
    word (`harness.plan.terms.parties.without_repeated_country`). `over` may hold several words for one side, as a total of aid
    and debt from every donor and creditor does: a total sums each away. At
    least one of them names a party.
    """

    ask: int = Field(ge=0, lt=MAX_PLAN_ASKS)
    # Parties the answer lists one by one: the words `search` takes as `open_roles`, and `country`.
    by: tuple[BreakdownWord, ...] = Field(
        default=(),
        max_length=len(BREAKDOWN_WORDS),
    )
    # Parties the answer totals across into one figure.
    over: Annotated[tuple[PartyRole, ...], HASHED_WHEN_SET] = Field(
        default=(),
        max_length=len(PARTY_ROLES),
    )

    @field_validator("by")
    @classmethod
    def _one_word_per_party(cls, by: tuple[BreakdownWord, ...]) -> tuple[BreakdownWord, ...]:
        """Reject two words for one side of the flow, and drop `country` beside a receiving one."""
        if shared := words_for_one_party(by):
            raise ValueError(
                f"{', '.join(shared)} name one side of a flow: an ask breaks down by one "
                "party on each side"
            )
        return without_repeated_country(by)

    @model_validator(mode="after")
    def _names_a_party(self) -> AskBreakdown:
        if not self.by and not self.over:
            raise ValueError("an ask breakdown names at least one party in `by` or `over`")
        return self
