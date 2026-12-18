"""Re-resolving a part in another unit through Search, in code.

A unit is a currency, a price basis and, for constant prices, a base year.
`resubmit_unit` states it on the part's identity (`data_mcp.definitions.writes.unit_identity`)
and posts the edited identity through data-mcp's `resolve_definition`
(`harness.pipeline.translation.discovery.resolution.resolve_definition`), as a scope switch posts
(`harness.graph.nodes.switch`). Search answers with the part in that unit under its
own spec_id.

The identity edited is the reading's stored scope base, posted with the
scope's entries, when the reading holds scope choices: a resubmit of the
compiled identity alone would answer a part with no scope choices. Otherwise
it is the identity of the block the part was read from.

A Search refusal comes back as a `UnitRefused` value, as does a version 2
identity, whose edit only Search can make (`data_mcp.definitions.writes.EditNeedsServer`).

`scope_years` reads, the same way, the years a spec holds over other places
than its Search block names, with the facets and window the card reads,
which a card whose places changed offers. The window edit of a version 2 identity goes
to its one handler, `data_mcp.definitions.writes.unapplied_window`.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from common.apis.identity_view import engine_view, identity_window, with_window
from data_mcp.definitions.writes import (
    Copy,
    EditNeedsServer,
    Same,
    edit_of,
    unit_identity,
    window_edit,
)

from harness.cards.records.text import SearchReading
from harness.cards.units.changes import years_held
from harness.pipeline.surface.tool_surface import ToolSurface
from harness.pipeline.translation.discovery.deadline import DefinitionNotResolvedError
from harness.pipeline.translation.discovery.resolution import resolve_definition
from harness.plan.search.groups import readable_wire_groups
from harness.plan.terms.workflow import ResolvedGroup

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class UnitResubmitted:
    """The part Search answered for the identity in the new unit, and its spec block."""

    spec_id: str
    part: Mapping[str, Any]
    spec: Mapping[str, Any]


@dataclass(frozen=True)
class UnitRefused:
    """A unit Search did not serve: `code` is its refusal's code (`None` when it states none), `reason` one sentence
    saying why, and `retryable` whether the same call can succeed if made again."""

    code: str | None
    reason: str
    retryable: bool


def _groups(
    reading: SearchReading | None, block: Mapping[str, Any]
) -> tuple[ResolvedGroup, ...] | None:
    """The named sets a resubmit posts beside the part: the block's where they read, else the reading's, `None` when neither reads."""
    groups = readable_wire_groups(block)
    if groups:
        return groups
    stored_stands = (
        reading is not None
        and not reading.entity_groups_unreadable
        and (groups is not None or bool(reading.entity_groups))
    )
    if stored_stands and reading is not None:
        return reading.entity_groups
    return groups


async def resubmit_unit(
    surface: ToolSurface,
    *,
    reading: SearchReading | None,
    block: Mapping[str, Any],
    unit: Mapping[str, Any],
    label: str,
    facets: Mapping[str, str] | None = None,
) -> UnitResubmitted | UnitRefused:
    """Resolve the part `block` and `reading` stand for in `unit`, named `label` in a refusal.

    `facets` are the facets the card was drawn with, by axis
    (`harness.cards.units.card.UnitCard.facets`). Each but the unit is bound on the
    identity posted, so the part in the new unit counts what the card counted.

    `unit` is `{"currency": "EUR", "prices": "constant", "base_year": 2024}`
    (`unit_identity`). The part is posted with its named sets, so Search names
    them again. The new spec_id is the one Search's answer states, since an
    answer compiled from scope entries is minted under its own. Its spec
    states the rows and source constraints of the search that served `block`
    where they still name its parties
    (`harness.pipeline.translation.discovery.resolution.resolve_definition_at`); an empty `block`
    gives none, which is logged.

    Returns:
        `UnitResubmitted` for a definite part, else `UnitRefused`.
    """
    scope = reading.scope if reading is not None else None
    if scope is not None and scope.choices:
        base, entries = scope.base.identity, scope.entries
    else:
        definition = block.get("definition")
        base = definition.get("identity") if isinstance(definition, Mapping) else None
        entries = ()
    groups = _groups(reading, block)
    if isinstance(base, Mapping) and facets:
        base = _bound(base, {axis: ref for axis, ref in facets.items() if axis != "unit"})
    if not isinstance(base, Mapping) or groups is None:
        return UnitRefused(
            code=None, reason=f"Search's record of {label} could not be read.", retryable=False
        )
    try:
        spec_id, identity = unit_identity(base, unit)
    except ValueError as exc:
        reason = (
            f"Search cannot restate {label} in another unit."
            if isinstance(exc, EditNeedsServer)
            else f"That unit is not one Search states: {exc}."
        )
        return UnitRefused(code=None, reason=reason, retryable=False)
    try:
        if not block:
            logger.info("unit read has no origin block, so it carries no search rows: %s", label)
        part = await resolve_definition(
            surface,
            spec_id=spec_id,
            identity=identity,
            named_by=block,
            groups=groups,
            scope_entries=[entry.model_dump(mode="json", exclude_none=True) for entry in entries],
        )
    except DefinitionNotResolvedError as exc:
        logger.info("unit not resolved: %s code=%s: %s", label, exc.code, exc)
        if exc.retryable or exc.not_issued:
            return UnitRefused(
                code=exc.code,
                reason=f"Search could not serve {label} in that unit just now.",
                retryable=True,
            )
        return UnitRefused(
            code=exc.code, reason=f"Search cannot serve {label} in that unit.", retryable=False
        )
    spec = part.get("spec") if part.get("status") == "definite" else None
    if not isinstance(spec, Mapping) or not spec.get("spec_id"):
        return UnitRefused(
            code=None, reason=f"Search holds no data for {label} in that unit.", retryable=False
        )
    return UnitResubmitted(spec_id=str(spec["spec_id"]), part=part, spec=spec)


def _bound(identity: Mapping[str, Any], facets: Mapping[str, str]) -> dict[str, Any]:
    """`identity` with each facet of `facets`, a ref by axis, bound as a value."""
    return {
        **identity,
        "facets": {
            **(engine_view(identity).get("facets") or {}),
            **{axis: {"state": "value", "ref": ref} for axis, ref in facets.items()},
        },
    }


async def scope_years(
    surface: ToolSurface,
    *,
    spec_id: str,
    base: Mapping[str, Any],
    identity: Mapping[str, Any],
) -> tuple[int, int, tuple[int, ...]] | None:
    """The first and last year Search holds data for `identity`, the card's spec
    `spec_id` (whose identity is `base`) over the places, facets and window its scope
    reads (`harness.cards.units.changes.years_identity`), and the years between with none,
    as Search states them (`resolve_definition`, read as
    `harness.cards.units.changes.years_held` reads a block): one Search read. `None`
    when Search refuses, or states no years. An `identity` that differs from `base` in
    its window alone is the window edit `data_mcp.definitions.writes.window_edit`
    gives, so one already over `base`'s years reads `spec_id` itself; any other is
    the edit `edit_of` gives.

    Raises:
        WindowEditNeedsServer: If `identity` is a version 2 identity other than `base`,
            whose edit only Search can make
            (`data_mcp.definitions.writes.unapplied_window`).
    """
    own = identity_window(identity)
    edit: Same | Copy
    if own is None or with_window(identity, identity_window(base)) != dict(base):
        edit = edit_of(identity)
    else:
        edit = window_edit(base, own)
    match edit:
        case Same():
            scoped = dict(base)
        case Copy():
            spec_id, scoped = edit.spec_id, edit.identity
    try:
        # Read for its years alone; its block is never held.
        part = await resolve_definition(surface, spec_id=spec_id, identity=scoped, named_by=None)
    except DefinitionNotResolvedError as exc:
        logger.info("years over the card's places not read: code=%s: %s", exc.code, exc)
        return None
    spec = part.get("spec") if part.get("status") == "definite" else None
    held = years_held(spec) if isinstance(spec, Mapping) else None
    if held is None:
        return None
    start, end, gaps = held
    return start, end, tuple(gaps)
