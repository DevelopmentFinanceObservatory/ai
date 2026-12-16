"""What the readers of a held spec block read of the `/v2` part it keeps.

Every spec block the harness holds keeps a route 4 part, or an entry the part offers,
whole under `harness.plan.search.envelope.ANSWER_ENTRY_KEY`
(`harness.plan.search.answer.spec_block_view`): Search's answers keep it, and a
stored conversation's older readings are converted to it once, at load
(`harness.turn.conversation.store.convert`). The readers of a block's counts, units,
members and currencies read them here, off the part, through the part's own readers
(`harness.plan.search.answer`, `harness.plan.search.alternatives`):

- the other counts the part offers, its `measure` alternatives (`measure_offers`), and
  the block each one is read as (`count_block`);
- the units it lists on its unit axis, each other one with the ready route 5 edit
  storing the dataset in it (`unit_options`), and the unit it is served in
  (`served_unit_facts`);
- the variables a build of its dataset serves (`served_members`);
- route 7's currencies of its dataset, which the conversation holds by dataset id and
  no block holds (`dataset_currencies`);
- the parties and places it serves (`served_places`), the years its coverage spans
  (`served_span`), and the rows of its names the question's words bound
  (`asked_rows`).

A block keeping no part reads as stating none of these.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, NamedTuple

from harness.plan.search.alternatives import UnitAlternative, answered_part, unit_alternatives
from harness.plan.search.answer import (
    dataset_id,
    measure_alternatives,
    measure_label,
    named_facet,
    served_years,
    source_of_answer,
    spec_block_view,
    whole,
)
from harness.plan.search.dataset_definition import CurrencyOption, HeldCurrencies
from harness.plan.search.groups import mapping, sequence, text
from harness.plan.terms.workflow import BoundEntity, MeasureAlternative, ResolvedEntity


def measure_offers(block: Mapping[str, Any] | None) -> tuple[MeasureAlternative, ...]:
    """The other measures the part `block` keeps offers (`measure_alternatives`), each
    by its dataset, label and the axis it differs on, in the part's order."""
    part = answered_part(block)
    return measure_alternatives(part) if part is not None else ()


def served_measure(block: Mapping[str, Any] | None) -> str | None:
    """The label of the measure the part `block` keeps serves (`measure_label`)."""
    part = answered_part(block)
    return measure_label(part) if part is not None else None


def count_block(block: Mapping[str, Any] | None, count: str) -> dict[str, Any] | None:
    """The block of `count`, another count the part `block` keeps offers: its `measure`
    alternative on the `what` axis naming `count`'s dataset, as a block states it
    (`spec_block_view`). `None` when the part offers none."""
    part = answered_part(block)
    if part is None:
        return None
    for alternative in sequence(part.get("alternatives")):
        if (
            alternative.get("relation") == "measure"
            and alternative.get("axis") == "what"
            and dataset_id(alternative) == count
        ):
            return spec_block_view(alternative, part=part)
    return None


def unit_options(block: Mapping[str, Any] | None) -> tuple[UnitAlternative, ...]:
    """The units the part `block` keeps lists on its unit axis (`unit_alternatives`):
    the unit it is served in, active, then each other unit with the ready route 5 edit
    storing its dataset in it. A part with no other unit lists none."""
    part = answered_part(block)
    return unit_alternatives(part) if part is not None else ()


class ServedUnitFacts(NamedTuple):
    """What the part a block keeps states of the unit it is served in: `stated`, the
    unit its active unit option's `params.unit` states (`currency`, `prices`, and
    `base_year` at constant prices), and `node`, the unit node its `unit` name names;
    each `None` where the part states none."""

    stated: dict[str, Any] | None
    node: str | None


def served_unit_facts(block: Mapping[str, Any] | None) -> ServedUnitFacts:
    """What the part `block` keeps states of the unit it is served in
    (`ServedUnitFacts`)."""
    part = answered_part(block)
    if part is None:
        return ServedUnitFacts(None, None)
    active = next((option for option in unit_alternatives(part) if option.active), None)
    stated = (
        {key: value for key, value in active.unit.items() if key != "noun"}
        if active is not None and active.unit
        else None
    )
    named = named_facet(part, "unit")
    return ServedUnitFacts(stated or None, named["ref"] if named is not None else None)


def served_members(block: Mapping[str, Any] | None) -> int | None:
    """How many variables a build of the dataset of the part `block` keeps serves, its
    `members.served`; `None` where the part does not settle it."""
    part = answered_part(block)
    served = mapping(part.get("members")).get("served") if part is not None else None
    return served if whole(served) else None


def dataset_currencies(
    block: Mapping[str, Any] | None, currencies: HeldCurrencies
) -> Mapping[str, CurrencyOption] | None:
    """The currencies dfo-apis converts the dataset of `block` to, as `currencies`, the
    conversation's held map of route 7's currencies, holds them under the block's
    spec_id, by code in route 7's order; `None` when it holds none."""
    spec_id = (block or {}).get("spec_id")
    return currencies.get(spec_id) if isinstance(spec_id, str) else None


def prices_bound(block: Mapping[str, Any] | None) -> bool:
    """Whether the question's words fixed the price basis of the part `block` keeps, as
    "in current dollars" or "in constant 2015 dollars" do: the active option of its unit
    axis is `settled_by` `asked`. A currency alone leaves the basis open, its unit
    `assumed`, or `held` on a described dataset; a block keeping no part states none."""
    part = answered_part(block)
    if part is None:
        return False
    return any(
        alternative.get("relation") == "scope"
        and alternative.get("axis") == "unit"
        and alternative.get("active") is True
        and alternative.get("settled_by") == "asked"
        for alternative in sequence(part.get("alternatives"))
    )


# The `/v2` name kinds that name a party or a place.
_PLACE_KINDS = frozenset({"provider", "recipient", "place", "creditor", "debtor"})


def served_places(block: Mapping[str, Any] | None) -> tuple[ResolvedEntity, ...]:
    """The parties and places the part `block` keeps says it serves, each by the
    column it fills, its node and its label, in the part's order, as
    `harness.plan.search.answer.source_of_answer` reads them; none for a block keeping
    no part, or one naming no dataset."""
    part = answered_part(block)
    if part is None:
        return ()
    try:
        return source_of_answer(part, part=part).entities
    except ValueError:
        return ()


def served_span(block: Mapping[str, Any] | None) -> tuple[int, int] | None:
    """The first and last years the coverage of the part `block` keeps states it
    serves (`served_years`); `None` where it states either not as a whole year. A
    part states no years between them it holds nothing for."""
    part = answered_part(block)
    return served_years(part) if part is not None else None


def asked_rows(block: Mapping[str, Any] | None) -> tuple[BoundEntity, ...]:
    """The parties and places the question's words named that the part `block` keeps
    bound, one `BoundEntity` per name of role `asked` stating a node, in the part's
    order: its node as its identity, its label as its text, and its node as its ref,
    followed, for a set the part reads as its members, by each name whose
    `member_of` is that node. A name of a kind that is no party or place, and every
    name the answer assumed or the question left out, is no row."""
    part = answered_part(block)
    if part is None:
        return ()
    names = sequence(part.get("names"))
    rows = []
    for name in names:
        node = text(name.get("node"))
        if name.get("role") != "asked" or name.get("kind") not in _PLACE_KINDS or node is None:
            continue
        members = (
            member
            for other in names
            if text(other.get("member_of")) == node and (member := text(other.get("node")))
        )
        rows.append(
            BoundEntity(
                identity=node,
                text=text(name.get("label")) or node,
                refs=tuple(dict.fromkeys((node, *members))),
            )
        )
    return tuple(rows)
