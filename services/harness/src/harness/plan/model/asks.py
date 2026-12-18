from __future__ import annotations

from typing import Annotated

from dfo_analysis_engine.spec.hashed_fields import HASHED_WHEN_SET
from pydantic import Field, field_validator, model_validator

from harness.plan.model.requirements import MAX_PLAN_ASKS
from harness.plan.terms.parties import PARTY_ROLES, PartyRole, words_for_one_party
from harness.plan.terms.records import StrictModel


class AskBreakdown(StrictModel):
    """The parties one ask the brief lists breaks its answer down by, and those it totals across.

    `by` holds one word for each side of the flow: one ask is one output,
    whose flow has one giving and one receiving party, so two words for one
    side (`harness.plan.terms.parties.words_for_one_party`) are two outputs and are
    rejected. `over` may hold several words for one side, as a total of aid
    and debt from every donor and creditor does: a total sums each away. At
    least one of them names a party.
    """

    ask: int = Field(ge=0, lt=MAX_PLAN_ASKS)
    # Parties the answer lists one by one, as `search` takes `open_roles`.
    by: tuple[PartyRole, ...] = Field(
        default=(),
        max_length=len(PARTY_ROLES),
    )
    # Parties the answer totals across into one figure.
    over: Annotated[tuple[PartyRole, ...], HASHED_WHEN_SET] = Field(
        default=(),
        max_length=len(PARTY_ROLES),
    )

    @field_validator("by")
    @classmethod
    def _one_word_per_party(cls, by: tuple[PartyRole, ...]) -> tuple[PartyRole, ...]:
        """Reject two words for one side of the flow."""
        if shared := words_for_one_party(by):
            raise ValueError(
                f"{', '.join(shared)} name one side of a flow: an ask breaks down by one "
                "party on each side"
            )
        return by

    @model_validator(mode="after")
    def _names_a_party(self) -> AskBreakdown:
        if not self.by and not self.over:
            raise ValueError("an ask breakdown names at least one party in `by` or `over`")
        return self
