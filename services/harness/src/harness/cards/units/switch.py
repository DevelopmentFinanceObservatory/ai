"""Re-resolving a part in another unit through Search, in code.

A unit is a currency, a price basis and, for constant prices, a base year.
`resubmit_unit` posts the route 5 edit that stores the part's dataset in that unit
(`harness.cards.units.series.read_unit_edit`): the ready edit route 7 states for it,
else the ready edit of the unit alternative the part's `/v2` answer lists in it, else
`{base, set: {unit}}`. data-mcp's
`resolve_definition` posts it and describes the stored dataset on route 4
(`harness.cards.units.series.edited_part`), and the part in that unit is read from that
answer under the dataset id dfo-apis names. The harness builds no identity.

A Search refusal comes back as a `UnitRefused` value.

`scope_years` reads, the same way, the years a dataset holds over other places than
its Search block names: route 5 stores the dataset with those places set
(`{base, set: {roles}}`) and route 4 states its coverage, which a card whose places
changed offers.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from harness.cards.records.text import SearchReading
from harness.cards.units.card import definition_role
from harness.cards.units.changes import years_held
from harness.cards.units.series import edited_part, read_unit_edit
from harness.pipeline.surface.tool_surface import ToolSurface
from harness.pipeline.translation.discovery.deadline import DefinitionNotResolvedError
from harness.pipeline.translation.discovery.pins import (
    PartNotResolvedError,
    engine_refusal,
    resolved_spec,
)
from harness.plan.search.dataset_definition import HeldCurrencies

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class UnitResubmitted:
    """The part Search answered for the identity in the new unit, and its spec block."""

    spec_id: str
    part: Mapping[str, Any]
    spec: Mapping[str, Any]


@dataclass(frozen=True)
class UnitRefused:
    """A unit Search did not serve: `code` is its refusal's code (`None` when it states none), `reason`
    why, in words a reader is told, and `retryable` whether the same call can succeed if made again."""

    code: str | None
    reason: str
    retryable: bool


async def resubmit_unit(
    surface: ToolSurface,
    *,
    reading: SearchReading | None,
    block: Mapping[str, Any],
    unit: Mapping[str, Any],
    label: str,
    currencies: HeldCurrencies,
    facets: Mapping[str, str] | None = None,
) -> UnitResubmitted | UnitRefused:
    """Resolve the part `block` and `reading` stand for in `unit`, named `label` in a refusal.

    `facets` are the facets the card was drawn with, by axis
    (`harness.cards.units.card.UnitCard.facets`). Each but the unit is set on the
    edit posted, so the part in the new unit counts what the card counted.

    `unit` is `{"currency": "EUR", "prices": "constant", "base_year": 2024}`. The edit
    is `read_unit_edit` of `block`, the part's spec block, or of the reading's dataset where
    no block is on record, with `currencies`, the conversation's held route 7 currencies
    by dataset, and the new spec_id the one route 5 stored.

    Returns:
        `UnitResubmitted` for a definite part, else `UnitRefused`.
    """
    held = dict(block)
    if not held.get("spec_id") and reading is not None and reading.spec_id:
        logger.info("unit read has no origin block, so it edits the reading's dataset: %s", label)
        held["spec_id"] = reading.spec_id
    try:
        edit = await read_unit_edit(held, unit, currencies=currencies, facets=facets)
    except ValueError as exc:
        return UnitRefused(
            code=None, reason=f"That unit is not one Search states: {exc}.", retryable=False
        )
    try:
        part = await edited_part(surface, edit)
    except DefinitionNotResolvedError as exc:
        logger.info("unit not resolved: %s code=%s: %s", label, exc.code, exc)
        if exc.retryable or exc.not_issued:
            return UnitRefused(
                code=exc.code,
                reason=f"Search could not serve {label} in that unit just now.",
                retryable=True,
            )
        return UnitRefused(code=exc.code, reason=_unserved(label, exc), retryable=False)
    try:
        spec = resolved_spec(part)
    except PartNotResolvedError as exc:
        reason = (
            _unserved(label, exc)
            if engine_refusal(exc)
            else f"Search holds no data for {label} in that unit."
        )
        return UnitRefused(code=None, reason=reason, retryable=False)
    return UnitResubmitted(spec_id=str(spec["spec_id"]), part=part, spec=spec)


def _unserved(label: str, error: DefinitionNotResolvedError | PartNotResolvedError) -> str:
    """That Search cannot serve `label` in the unit asked for, with the engine's reason where
    `error` states one (`engine_refusal`)."""
    why = engine_refusal(error)
    return f"Search cannot serve {label} in that unit.{f' {why}' if why else ''}"


async def scope_years(
    surface: ToolSurface, *, base: str, roles: Mapping[str, list[str]]
) -> tuple[int, int, tuple[int, ...]] | None:
    """The first and last year Search holds data for the dataset `base` over `roles`, the
    places a card's scope names by role, and the years between with none, as Search
    states them: route 5 stores `{base, set: {roles}}`, each role under the noun the
    `/v2` definition names it by (`harness.cards.units.card.definition_role`), and
    route 4 describes it
    (`harness.cards.units.series.edited_part`), read as
    `harness.cards.units.changes.years_held` reads a block. `None` when Search refuses,
    answers no definite part, or states no years."""
    posted = {definition_role(role): list(refs) for role, refs in roles.items()}
    edit = {"base": base, "set": {"roles": posted}}
    try:
        # Read for its years alone; its block is never held.
        spec = resolved_spec(await edited_part(surface, edit))
    except DefinitionNotResolvedError as exc:
        logger.info("years over the card's places not read: code=%s: %s", exc.code, exc)
        return None
    except PartNotResolvedError as exc:
        logger.info("years over the card's places not read: %s", exc)
        return None
    held = years_held(spec)
    if held is None:
        return None
    start, end, gaps = held
    return start, end, tuple(gaps)
