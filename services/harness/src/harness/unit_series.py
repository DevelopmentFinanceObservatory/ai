"""The series that serves a part in another unit, resolved through Search in one call.

A `fetch` of a part whose prices default to constant prices
(`harness.turn_records.price_default`) calls `get_data` with another series:
the part in that unit. `serve_in_unit` resolves that series and hands back
its spec_id, its block and the `get_data` scope that fetches it, together, so
nothing downstream looks a series block up by id.

The series identity is the part's compiled identity (`definition.identity`,
which `get_data` of the part mints from), or on the `sibling` route the
constant reading's identity Search offered beside it. A scope's facets
replace that identity's facets whole, as `get_data` replaces a definition's
(`datasets_api.surgery.apply_scope_surgery` in dfo-apis), and then the unit
is stated. No reading and no scope entries are posted, so Search answers the
identity posted, and its answer is accepted only under the spec_id that
identity hashes to. The `get_data` scope keeps the entities and window and
drops the facets, which the identity already binds.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from compiler.sources import readable_wire_groups
from compiler.surface import ToolSurface
from data_mcp.definition_store import canonicalize, spec_id_for
from data_mcp.definition_writes import unit_identity
from planner.plan import scope_unread
from translator.discovery import (
    DefinitionNotResolvedError,
    PartNotResolvedError,
    resolve_definition,
    resolved_spec,
)

from harness.unit_offer import served_unit, unit_offer, unit_phrase, unit_words
from harness.wire import UnitChoice

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Served:
    """The series that serves a part in a unit: `spec_id`, Search's `block`
    for it, and `scope`, the `get_data` scope that fetches it (entities and
    window, never facets), `None` when the fetch states none."""

    spec_id: str
    block: Mapping[str, Any]
    scope: dict[str, Any] | None


@dataclass(frozen=True)
class Refused:
    """No series serves the part in the unit: `reason`, one sentence, and
    `retryable`, whether the same resolve can succeed if made again."""

    reason: str
    retryable: bool


def series_scope(scope: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """`scope`, a `get_data` scope, without its facets, which the series
    identity binds; `None` when nothing else is left."""
    kept = {member: value for member, value in (scope or {}).items() if member != "facets"}
    return kept or None


def series_identity(
    identity: Mapping[str, Any],
    *,
    facets: Mapping[str, Any] | None,
    unit: UnitChoice | Mapping[str, Any],
) -> tuple[str, dict[str, Any]]:
    """`identity` with `facets`, a scope's facets by axis, each `{"ref": ...}`,
    in place of its own when given, and the unit stated: `unit` as a request
    (`data_mcp.definition_writes.unit_identity`), or, given as a facet
    binding, that binding. Returns the spec_id it hashes to and the identity.

    Raises:
        ValueError: If `unit` is not a unit Search states.
    """
    edited = dict(identity)
    if facets is not None:
        edited["facets"] = {
            axis: {"state": "value", "ref": facet["ref"]} for axis, facet in facets.items()
        }
    if isinstance(unit, UnitChoice):
        return unit_identity(edited, unit.model_dump(mode="json", exclude_none=True))
    edited["facets"] = {**(edited.get("facets") or {}), "unit": dict(unit)}
    return spec_id_for(canonicalize(edited)), edited


def is_sibling(block: Mapping[str, Any], spec_id: str) -> bool:
    """Whether `spec_id` is a reading `block`'s `resolved.alternative_measures`
    offers beside the part, as the `sibling` route of `serve_in_unit` reads one."""
    return _sibling_identity(block, spec_id) is not None


def _sibling_identity(block: Mapping[str, Any], spec_id: str) -> Mapping[str, Any] | None:
    """The identity of `spec_id` among `block`'s `resolved.alternative_measures`."""
    for alternative in (block.get("resolved") or {}).get("alternative_measures") or ():
        definition = alternative.get("definition") if isinstance(alternative, Mapping) else None
        if isinstance(definition, Mapping) and definition.get("spec_id") == spec_id:
            identity = definition.get("identity")
            return identity if isinstance(identity, Mapping) else None
    return None


async def serve_in_unit(
    surface: ToolSurface,
    *,
    part_block: Mapping[str, Any],
    unit: UnitChoice,
    scope: Mapping[str, Any] | None,
    sibling: str | None = None,
) -> Served | Refused:
    """The series that serves the part `part_block` stands for in `unit`,
    fetched over `scope`, the `get_data` scope the part's fetch sends.

    The identity posted is the part's compiled identity, or with `sibling`
    the identity of that constant reading among the part's
    `resolved.alternative_measures`, with the scope's facets in place of its
    own and the unit stated (`series_identity`): `unit` as a request, or the
    sibling's own unit binding. The part's named sets are posted beside it,
    and no scope entries. The block is Search's own part's, marked
    `scope_unread` as any block a resolve posting no entries is.

    Returns:
        `Served` when Search answers that identity under the spec_id it
        hashes to; else `Refused`, `retryable` when Search or data-mcp could
        not be reached. A call the turn had no time left to make
        (`not_issued`) is not retryable.
    """
    definition = part_block.get("definition")
    identity = definition.get("identity") if isinstance(definition, Mapping) else None
    stated: UnitChoice | Mapping[str, Any] = unit
    if sibling is not None:
        identity = _sibling_identity(part_block, sibling)
        stated = ((identity or {}).get("facets") or {}).get("unit") or {}
    groups = readable_wire_groups(part_block)
    if not isinstance(identity, Mapping) or not stated or groups is None:
        return Refused("Search's record of the part could not be read.", retryable=False)
    facets = scope.get("facets") if scope is not None else None
    try:
        spec_id, posted = series_identity(identity, facets=facets, unit=stated)
    except ValueError as exc:
        return Refused(f"That unit is not one Search states: {exc}.", retryable=False)
    try:
        part = await resolve_definition(surface, spec_id=spec_id, identity=posted, groups=groups)
        block = scope_unread(resolved_spec(part, spec_id=spec_id))
    except DefinitionNotResolvedError as exc:
        logger.info("series in unit not resolved: %s code=%s: %s", spec_id, exc.code, exc)
        # A call the turn had no time left to make is not retried: the part
        # is served as searched.
        if exc.retryable and not exc.not_issued:
            return Refused("Search could not be reached just now.", retryable=True)
        return Refused(str(exc), retryable=False)
    except PartNotResolvedError as exc:
        logger.info("series in unit answered as another dataset: %s: %s", spec_id, exc)
        return Refused("Search answered another dataset for it.", retryable=False)
    return Served(spec_id, block, series_scope(scope))


def default_entry(block: Mapping[str, Any], unit: UnitChoice) -> dict[str, Any]:
    """The `unit_served` entry of a series serving the part `block` reads in
    `unit` by default. The series' spec_id is left out: no surface the model
    reads names a default's series."""
    return {
        "unit": unit.model_dump(mode="json", exclude_none=True),
        "label": unit_words(unit, unit_offer([block])),
        "source": "default",
    }


def refused_entry(block: Mapping[str, Any], unit: UnitChoice, reason: str) -> dict[str, Any]:
    """The `unit_served` entry of a part served as searched because no series
    served it in `unit`, the default: the unit `block` is served in, the
    source `default_refused`, and why."""
    offer = unit_offer([block])
    served = served_unit(block)
    return {
        "unit": served.model_dump(mode="json", exclude_none=True) if served else None,
        "label": unit_words(served, offer) if served else None,
        "source": "default_refused",
        "reason": f"Search did not serve {unit_phrase(unit, offer)}: {reason}",
    }
