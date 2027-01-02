"""What the readers of a held spec block read of the `/v2` part it keeps.

A block keeping no part reads as stating none of these. Route 7's currencies are in the conversation
by dataset id, and no block has them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

from harness.plan.search.alternatives import UnitAlternative, answered_part, unit_alternatives
from harness.plan.search.answer import (
    bound_rows,
    dataset_id,
    entry_block,
    measure_alternatives,
    measure_label,
    named_facet,
    served_years,
    source_of_answer,
    unit_in_force,
    whole,
    years_beside,
)
from harness.plan.search.dataset_definition import CurrencyOption, HeldCurrencies
from harness.plan.search.groups import mapping, sequence, sequence_of_any
from harness.plan.terms.workflow import BoundEntity, MeasureAlternative, ResolvedEntity


def measure_offers(block: Mapping[str, Any] | None) -> tuple[MeasureAlternative, ...]:
    part = answered_part(block)
    return measure_alternatives(part) if part is not None else ()


def served_measure(block: Mapping[str, Any] | None) -> str | None:
    part = answered_part(block)
    return measure_label(part) if part is not None else None


def count_block(block: Mapping[str, Any] | None, count: str) -> dict[str, Any] | None:
    """The block of `count`, another measure the part offers, `None` when it does not offer it."""
    part = answered_part(block)
    if part is None:
        return None
    for alternative in sequence(part.get("alternatives")):
        if (
            alternative.get("relation") == "measure"
            and alternative.get("axis") == "what"
            and dataset_id(alternative) == count
        ):
            return entry_block(alternative)
    return None


def unit_options(block: Mapping[str, Any] | None) -> tuple[UnitAlternative, ...]:
    """The units the part lists, the active one first. A part with no other unit lists none."""
    part = answered_part(block)
    return unit_alternatives(part) if part is not None else ()


class ServedUnitFacts(NamedTuple):
    """`stated` is the unit in force (`currency`, `prices`, `base_year`), and `node` its unit node."""

    stated: dict[str, Any] | None
    node: str | None


def served_unit_facts(block: Mapping[str, Any] | None) -> ServedUnitFacts:
    part = answered_part(block)
    if part is None:
        return ServedUnitFacts(None, None)
    stated = unit_in_force(part)
    named = named_facet(part, "unit")
    return ServedUnitFacts(
        stated.model_dump(exclude_none=True) if stated is not None else None,
        named["ref"] if named is not None else None,
    )


def unit_label(block: Mapping[str, Any] | None) -> str | None:
    """The unit in Search's words, which name whose prices deflated a converted amount."""
    part = answered_part(block)
    named = named_facet(part, "unit") if part is not None else None
    return named.get("label") if named is not None else None


def dataset_currencies(
    block: Mapping[str, Any] | None, currencies: HeldCurrencies
) -> Mapping[str, CurrencyOption] | None:
    """The currencies dfo-apis converts the block's dataset to, by code, `None` when none were read."""
    spec_id = (block or {}).get("spec_id")
    return currencies.get(spec_id) if isinstance(spec_id, str) else None


def prices_bound(block: Mapping[str, Any] | None) -> bool:
    """Whether the question's words fixed the price basis, as "in current dollars" does.

    A currency alone leaves the basis open, its unit `assumed`, or `held` on a described dataset.
    """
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


def heading(block: Mapping[str, Any] | None) -> str | None:
    """What the part measures and of whom, in Search's words, its years and unit left out."""
    words: list[str] = []
    for token in sequence((answered_part(block) or {}).get("tokens")):
        if token.get("segment") != "heading" or token.get("about") == "when:":
            break
        words.append(str(token.get("text") or ""))
    return "".join(words).rstrip(" ,.") or None


def prices_assumed(block: Mapping[str, Any] | None) -> bool:
    """Whether the prices are neither the user's nor an edit's."""
    return any(
        alternative.get("axis") == "unit"
        and alternative.get("active") is True
        and alternative.get("settled_by") == "assumed"
        for alternative in sequence((answered_part(block) or {}).get("alternatives"))
    )


def served_places(block: Mapping[str, Any] | None) -> tuple[ResolvedEntity, ...]:
    part = answered_part(block)
    if part is None:
        return ()
    try:
        return source_of_answer(part).entities
    except ValueError:
        return ()


def served_span(block: Mapping[str, Any] | None) -> tuple[int, int] | None:
    part = answered_part(block)
    return served_years(part) if part is not None else None


def years_with_data(block: Mapping[str, Any] | None) -> tuple[int, int, list[int]] | None:
    """The first and last years with data, whatever window the part reads, and the gaps between
    them.

    A part that does not know its gaps states none. `None` for a part stored before dfo-apis stated
    these years.
    """
    part = answered_part(block)
    coverage = mapping(part.get("coverage")) if part is not None else {}
    held = mapping(coverage.get("years_with_data"))
    first, last = held.get("from"), held.get("to")
    if not (whole(first) and whole(last)):
        return None
    return first, last, [year for year in sequence_of_any(held.get("gap_years")) if whole(year)]


def block_years_beside(
    block: Mapping[str, Any] | None, *, definition: Mapping[str, Any] | None
) -> str | None:
    part = answered_part(block)
    return years_beside(part, definition) if part is not None and definition is not None else None


def asked_rows(
    block: Mapping[str, Any] | None, *, sent: Sequence[Mapping[str, object]] = ()
) -> tuple[BoundEntity, ...]:
    """The parties and places the question's words named that the part bound, none without `sent`."""
    part = answered_part(block)
    return bound_rows(part, sent=sent) if part is not None else ()
