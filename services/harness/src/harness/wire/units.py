"""Studio wire card-change types: unit, window and place offers and the changes a reader applies."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import Field, model_validator

from harness.wire.base import _WireModel


class UnitPrices(StrEnum):
    CURRENT = "current"
    CONSTANT = "constant"


def _base_year_goes_with_constant(prices: UnitPrices, base_year: int | None) -> None:
    if (prices is UnitPrices.CONSTANT) != (base_year is not None):
        raise ValueError("base_year is set when prices is constant, and only then")


class UnitCurrency(_WireModel):
    """One currency a unit offer lists. `name` is the noun Search uses
    ("US dollars"); `prices` are the bases it serves; the base-year bounds
    are set together, and only when `constant` is among `prices`."""

    code: str = Field(min_length=1)
    name: str = Field(min_length=1)
    prices: list[UnitPrices] = Field(min_length=1)
    base_year_min: int | None = None
    base_year_max: int | None = None

    @model_validator(mode="after")
    def _base_year_bounds_go_together(self) -> UnitCurrency:
        if (self.base_year_min is None) != (self.base_year_max is None):
            raise ValueError("base_year_min and base_year_max are set together")
        if self.base_year_min is None or self.base_year_max is None:
            return self
        if UnitPrices.CONSTANT not in self.prices:
            raise ValueError("base-year bounds need constant among prices")
        if self.base_year_min > self.base_year_max:
            raise ValueError("base_year_min exceeds base_year_max")
        return self


class UnitChoice(_WireModel):
    """A chosen unit: currency code, price basis, and the base year when
    the basis is constant (and only then)."""

    currency: str = Field(min_length=1)
    prices: UnitPrices
    base_year: int | None = None

    @model_validator(mode="after")
    def _base_year_iff_constant(self) -> UnitChoice:
        _base_year_goes_with_constant(self.prices, self.base_year)
        return self


class UnitOffer(_WireModel):
    """The units a question or a card offers: every offered currency, the
    codes listed before "Change to any currency" (`presets`), and the unit
    the chips start on. Whether `start` and the presets lie inside
    `currencies` is the route's check, not the wire's."""

    currencies: list[UnitCurrency] = Field(min_length=1)
    presets: list[str]
    start: UnitChoice


class UnitChange(_WireModel):
    """Set on a `component.created` frame whose card reads from one
    convertible spec: that spec and the offer the card's unit can move
    within. `offer.start` is the card's current unit."""

    spec_id: str = Field(min_length=1)
    offer: UnitOffer


class WindowOffer(_WireModel):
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


class PlaceOption(_WireModel):
    """One place a card can show: `id`, the entity's ref as Search states it,
    which `apply_change` names, and its `label`."""

    id: str = Field(min_length=1)
    label: str


class RoleLabel(_WireModel):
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


class PlacesOffer(_WireModel):
    """A role of a card whose places can change: the role (`role`, as the
    card's spec names it, such as `observationAbout`, `origin` or
    `destination`), the places it shows now (`chosen`), and whether it takes
    several at once (`multiple`, true where the role's places are the card's
    series; false where the card shows one place and a change swaps it). The
    places it can change to are read on demand (`PlacesOptions`).

    `max` is the most places the card can draw for the role, from the
    chart's own limit (`harness.chart_binding.chart_draws`): 1 where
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


class PlacesOptions(_WireModel):
    """The answer of `GET /api/studio/places`: the places role `role` of card
    `component_id` can change to, in label order, at most 300, `truncated`
    when Search listed more. `chosen` places may be among them."""

    component_id: str
    role: str
    options: list[PlaceOption]
    truncated: bool


class CardChanges(_WireModel):
    """Set on a `component.created` or `component.revised` frame, and on a
    stored card, whose card draws one retrieval's own frame: the spec the
    card reads (`spec_id`, the one `apply_change` names) and each change it
    offers besides its unit: other years (`window`) and other places, one
    entry per role (`places`).
    A member is absent when the card cannot change that axis."""

    spec_id: str = Field(min_length=1)
    window: WindowOffer | None = None
    places: list[PlacesOffer] | None = None


class WindowChange(_WireModel):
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


class PlacesChange(_WireModel):
    """Show the places `entities`, ids from the card's `PlacesOffer`, in role `role`."""

    kind: Literal["places"]
    role: str = Field(min_length=1)
    entities: list[Annotated[str, Field(min_length=1)]] = Field(min_length=1, max_length=50)


type CardChange = Annotated[WindowChange | PlacesChange, Field(discriminator="kind")]


class ApplyChange(_WireModel):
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


class ApplyUnit(_WireModel):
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


class ApplyChoice(_WireModel):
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
