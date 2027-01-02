"""Search's scope entries and the words for its scope reason codes.

A scope entry is an option asked for on one axis of a part. It must match the shape of `Entry` in
dfo-apis' `search.models.scope`.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

# The parsed door's limits.
MAX_USER_MESSAGE_CHARS = 4000
MAX_ENTRY_ID_CHARS = 200
MAX_CARRIED_ENTRIES = 16

ScopeAxis = Literal["sector", "region", "measure_basis", "flow_scope"]

# The user's words, a choice carried from earlier in the conversation, or Search's default.
ChoiceProvenance = Literal["explicit", "carried", "default"]

ScopeReasonCode = Literal[
    "provider_not_offered",
    "imputed_coverage",
    "basis_not_published",
    "residuals_need_summed_region",
    "conflicts_with",
    "carried_choice_not_applied",
    "stated_choice_not_applied",
    "option_not_covered",
    "contributions_counted",
]

# "<axis>:<value>", such as `sector:120+130` or `measure_basis:gross`. One option has one id on
# every part.
OptionId = Annotated[
    str,
    Field(
        pattern=r"^(sector|region|measure_basis|flow_scope):[A-Za-z0-9_+]+$",
        max_length=MAX_ENTRY_ID_CHARS,
    ),
]


class TextOrigin(BaseModel):
    """The words of the user's message an explicit entry was read from."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["text"] = "text"
    text: str = Field(max_length=MAX_USER_MESSAGE_CHARS)
    start: int = Field(ge=0)
    end: int = Field(ge=0)


class ChoiceOrigin(BaseModel):
    """The scope choice an entry was switched or carried from."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["choice"] = "choice"
    choice_id: str = Field(min_length=1, max_length=MAX_ENTRY_ID_CHARS)


class ScopeEntry(BaseModel):
    """One explicit or carried entry: an option asked for on one axis.

    `concept` is the concept the entry was made for ("health"), so a carried
    entry attaches only to a part asking for that concept; `None` when the
    axis has no concept. `origin` is where the entry came from.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    axis: ScopeAxis
    option_id: OptionId
    provenance: Literal["explicit", "carried"]
    concept: str | None = Field(default=None, min_length=1, max_length=MAX_ENTRY_ID_CHARS)
    origin: Annotated[TextOrigin | ChoiceOrigin, Field(discriminator="kind")]


REASON_COPY: dict[str, str] = {
    "provider_not_offered": "imputed multilateral aid is not offered for this question",
    "imputed_coverage": "imputed multilateral aid covers only some years",
    "basis_not_published": "this basis is not published for these figures",
    "residuals_need_summed_region": "regional buckets apply only to a summed region",
    "conflicts_with": "it conflicts with another choice",
    "carried_choice_not_applied": "an earlier choice did not apply here",
    "stated_choice_not_applied": "the option you asked for is not available here",
    "option_not_covered": "the data holds no series for this option",
    "contributions_counted": (
        "this total already counts core contributions to multilaterals as the donor's aid, "
        "in place of an imputed share of their spending"
    ),
}
