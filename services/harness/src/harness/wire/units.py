"""Studio wire card-change types: unit, window and place offers and the changes a reader applies."""

from __future__ import annotations

from enum import StrEnum
from itertools import pairwise
from typing import Annotated, Literal

from pydantic import ConfigDict, Field, model_validator

from harness.wire.base import WireModel


class UnitPrices(StrEnum):
    CURRENT = "current"
    CONSTANT = "constant"


def base_year_goes_with_constant(prices: UnitPrices, base_year: int | None) -> None:
    if (prices is UnitPrices.CONSTANT) != (base_year is not None):
        raise ValueError("base_year is set when prices is constant, and only then")


class BaseYearSpan(WireModel):
    """Consecutive base years, `from` the first and `to` the last, both included."""

    model_config = ConfigDict(extra="forbid", serialize_by_alias=True)

    first: int = Field(alias="from")
    last: int = Field(alias="to")

    @model_validator(mode="after")
    def _runs_forward(self) -> BaseYearSpan:
        if self.first > self.last:
            raise ValueError("from exceeds to")
        return self


class UnitCurrency(WireModel):
    """One currency a unit offer lists. `name` is the noun Search uses
    ("US dollars"); `prices` are the bases it serves; `base_years` are the
    base years constant prices can state, in spans, earliest first, set when
    `constant` is among `prices`, and only then. A year between two spans
    has no exchange rate or deflator, so no unit can state it."""

    code: str = Field(min_length=1)
    name: str = Field(min_length=1)
    prices: list[UnitPrices] = Field(min_length=1)
    base_years: list[BaseYearSpan] | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _base_years_go_with_constant(self) -> UnitCurrency:
        if (self.base_years is not None) != (UnitPrices.CONSTANT in self.prices):
            raise ValueError("base_years is set when constant is among prices, and only then")
        spans = self.base_years or []
        if any(later.first <= earlier.last for earlier, later in pairwise(spans)):
            raise ValueError("base_years ascend and do not overlap")
        return self


class UnitChoice(WireModel):
    """A chosen unit: currency code, price basis, and the base year when
    the basis is constant (and only then)."""

    currency: str = Field(min_length=1)
    prices: UnitPrices
    base_year: int | None = None

    @model_validator(mode="after")
    def _base_year_iff_constant(self) -> UnitChoice:
        base_year_goes_with_constant(self.prices, self.base_year)
        return self


class UnitOffer(WireModel):
    """The units a question or a card offers: every offered currency, the
    codes listed before "Change to any currency" (`presets`), and the unit
    the chips start on. Whether `start` and the presets lie inside
    `currencies` is the route's check, not the wire's."""

    currencies: list[UnitCurrency] = Field(min_length=1)
    presets: list[str]
    start: UnitChoice


class UnitChange(WireModel):
    """Set on a `component.created` frame whose card reads from one
    convertible spec: that spec and the offer the card's unit can move
    within. `offer.start` is the card's current unit."""

    spec_id: str = Field(min_length=1)
    offer: UnitOffer


class WindowOffer(WireModel):
    """The years a card can change to: the first and last year it draws
    (`start_year`, `end_year`, equal on a card showing one year) and the
    first and last year its data holds (`first_year`, `last_year`), with the
    years between those two that hold no data (`missing_years`, absent when
    none is missing or the source states none). `single` is true on a card
    that shows one value per series, such as a key number, whose years change
    one at a time. `start_year` and `end_year` both name the one year it
    draws, and a change names one year as both bounds. Absent on every other
    card."""

    start_year: int
    end_year: int
    first_year: int
    last_year: int
    missing_years: list[int] | None = None
    single: Literal[True] | None = None

    @model_validator(mode="after")
    def _a_single_offer_names_one_year(self) -> WindowOffer:
        if self.single and self.start_year != self.end_year:
            raise ValueError("a single window names the one year the card draws")
        return self


class PlaceOption(WireModel):
    """One place a card can show: `id`, the entity's ref as Search states it,
    which `apply_change` names, and its `label`."""

    id: str = Field(min_length=1)
    label: str


class RoleLabel(WireModel):
    """What the served data calls one and several of a role's places, such
    as `debtor` and `debtors`, in the data's own words and case. The data
    may name one form only, so either member may be absent, never both."""

    singular: str | None = Field(default=None, min_length=1)
    plural: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _names_one_form(self) -> RoleLabel:
        if self.singular is None and self.plural is None:
            raise ValueError("a role label names its singular, its plural or both")
        return self


class PlacesOffer(WireModel):
    """A role of a card whose places can change: the role (`role`, as the
    card's spec names it, such as `observationAbout`, `origin` or
    `destination`), the places it shows now (`chosen`), and whether it takes
    several at once (`multiple`, true where the role's places are the card's
    series; false where the card shows one place and a change swaps it). The
    places it can change to are read on demand (`PlacesOptions`).

    `max` is the most places the card can draw for the role, from the
    chart's own limit (`harness.cards.charts.binding.chart_draws`): 1 where
    `multiple` is false. A change naming more is refused before any fetch.
    A card stored before it was kept has none.

    `label` is what the card's served data calls the role's places
    (`RoleLabel`), read from its retrieval's coverage; absent where the data
    names none."""

    role: str = Field(min_length=1)
    multiple: bool
    chosen: list[PlaceOption] = Field(min_length=1)
    max: int | None = Field(default=None, ge=1)
    label: RoleLabel | None = None


class PlacesOptions(WireModel):
    """The answer of `GET /api/studio/places`: the places role `role` of card
    `component_id` can change to, in label order, at most 300, `truncated`
    when route 7 listed more. `chosen` places may be among them."""

    component_id: str
    role: str
    options: list[PlaceOption]
    truncated: bool


class CardChanges(WireModel):
    """Set on a `component.created` or `component.revised` frame, and on a
    stored card, whose card draws one retrieval's own frame: the spec the
    card reads (`spec_id`, the one `apply_change` names) and each change it
    offers besides its unit: other years (`window`) and other places, one
    entry per role (`places`).
    A member is absent when the card cannot change that axis."""

    spec_id: str = Field(min_length=1)
    window: WindowOffer | None = None
    places: list[PlacesOffer] | None = None


class WindowChange(WireModel):
    """Draw the card over the years `start_year` to `end_year`, both kept, or
    over one year when they are equal."""

    kind: Literal["window"]
    start_year: int
    end_year: int

    @model_validator(mode="after")
    def _a_range(self) -> WindowChange:
        if self.end_year < self.start_year:
            raise ValueError("end_year must not come before start_year")
        return self


class PlacesChange(WireModel):
    """Show the places `entities`, ids from the card's `PlacesOffer`, in role `role`."""

    kind: Literal["places"]
    role: str = Field(min_length=1)
    entities: list[Annotated[str, Field(min_length=1)]] = Field(min_length=1, max_length=50)


type CardChange = Annotated[WindowChange | PlacesChange, Field(discriminator="kind")]


class ApplyChange(WireModel):
    """A card's change of years or places, with no message text: the card
    (`component_id`) and the spec its `card_changes` names (`spec_id`), and
    the change (`change`). The route refuses it 422 with pointer
    `/apply_change`: `scope_choice_stale` when the card is off the canvas or
    reads another spec, `change_not_offered` for a value outside the card's
    offer or the one it shows, and `change_no_data` for years the card's data
    holds none of. Every change replaces the card under a new id, so the
    card's id is what tells a stale request."""

    component_id: str = Field(min_length=1)
    spec_id: str = Field(min_length=1)
    change: CardChange


class ApplyUnit(WireModel):
    """A card's unit change, with no message text: the conversation turn
    that drew the card as the client counts it (`turn`, from 1), the card
    (`component_id`), the spec its `unit_change` names (`spec_id`) and the
    unit it moves to. The route refuses it 422 `scope_choice_stale` when the
    card is off the canvas or its `provenance.inputs[0]` names another spec,
    and 422 `unit_not_offered` for a unit outside the card's offer or the
    one it already shows; each refusal's pointer starts `/apply_unit`.
    `turn` decides nothing."""

    component_id: str = Field(min_length=1)
    spec_id: str = Field(min_length=1)
    turn: int = Field(ge=1)
    unit: UnitChoice


class ApplyChoice(WireModel):
    """A suggestion chip the user clicked (`ApplyChoiceSuggestion`), echoed
    whole: the choice, the option it moves to, the conversation turn
    whose answer offered the chip (`turn`, from 1), and the spec_id of the
    reading it switches (`spec_id`). The route refuses it 422
    `scope_choice_stale` when a later turn answered, or when the choice's
    newest reading is no longer `spec_id`, or for a count chip when the part
    reads a count other than that of `spec_id`."""

    choice_id: str = Field(min_length=1)
    option_id: str = Field(min_length=1)
    turn: int = Field(ge=1)
    spec_id: str = Field(min_length=1)
