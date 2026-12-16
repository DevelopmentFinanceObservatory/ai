"""The series that serves a part in another unit, resolved through Search in one call.

A `fetch` of a part whose prices default to constant prices
(`harness.cards.units.prices.price_default`) calls `get_data` with another series:
the part in that unit. `resolve_series` resolves that series and hands back
its spec_id, its block, the `get_data` scope that fetches it and the link
that ties it to its part, together. A series already linked is fetched by
its spec_id alone, and resolved again only on a `RESOLVE_AGAIN` refusal.
`series_args` makes the `get_data` arguments of a series, for `fetch` and for
a card change alike.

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

from common.apis.identity_view import engine_view
from data_mcp.definitions.writes import EditNeedsServer, edited_spec_id, unit_identity
from data_mcp.refusals.codes import ToolErrorCode

from harness.cards.units.offer import served_unit, unit_offer, unit_phrase, unit_words
from harness.pipeline.surface.tool_surface import ToolSurface
from harness.pipeline.translation.discovery.deadline import DefinitionNotResolvedError
from harness.pipeline.translation.discovery.pins import (
    PartFault,
    PartNotResolvedError,
    resolved_spec,
)
from harness.pipeline.translation.discovery.resolution import resolve_definition
from harness.plan.search.groups import readable_wire_groups
from harness.plan.state.plan_slots import scope_unread
from harness.wire.units import UnitChoice

logger = logging.getLogger(__name__)

# The `get_data` refusal codes naming a series whose definition data-mcp does
# not hold or that has gone stale, which a fresh resolve mends: the series is
# resolved again once, and fetched again.
RESOLVE_AGAIN = frozenset(
    {
        ToolErrorCode.DEFINITION_NOT_HELD.value,
        ToolErrorCode.UPSTREAM_VERSION_CHANGED.value,
        ToolErrorCode.FRAME_UNAVAILABLE.value,
    }
)

# The `get_data` refusal codes that name the series a part is read through
# rather than the scope the read asked for: its definition cannot be
# exported, a facet its identity binds (the unit among them) is not served
# or not elected, or its frame failed its integrity check. A decided part refused
# under one of them is not served in its unit (`unit_not_served`); any
# other refusal is the part's own (`harness.turn.price_gate.serve_part`).
SERIES_REFUSALS = frozenset(
    {
        ToolErrorCode.SPEC_NOT_EXPORTABLE.value,
        ToolErrorCode.FACET_NOT_AVAILABLE.value,
        ToolErrorCode.DEFAULT_FACET_UNDEFINED.value,
        ToolErrorCode.FRAME_INTEGRITY_FAILED.value,
    }
)


# Why no series serves a part, by how Search's answer for its identity fell short.
PART_FAULTS = {
    PartFault.NOT_DEFINITE: "Search did not answer it with one dataset.",
    PartFault.ANOTHER_DATASET: "Search answered another dataset for it.",
    PartFault.NO_DEFINITION: "Search answered it with no definition.",
}


@dataclass(frozen=True)
class Served:
    """The series that serves a part in a unit: `spec_id`; Search's `block`
    for it where this call resolved it, `None` for a series fetched by its
    link; `scope`, the `get_data` scope that fetches it, its entities and
    window alone since the identity binds the facets, `None` when the fetch
    states none; and `link`, the
    series' entry in the conversation's `unit_defaults`
    (`harness.turn.slots.keys.ORCHESTRATOR_UNIT_DEFAULTS_KEY`):
    `{"part", "unit", "sibling", "facets"}`, the part it stands for, the unit, the
    constant reading it was read as on the `sibling` route (`None` on the
    `unit_request` route) and the scope's facets it was resolved with."""

    spec_id: str
    block: Mapping[str, Any] | None
    scope: dict[str, Any] | None
    link: Mapping[str, Any]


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


def facet_ref(facet: Any) -> str:
    """The ref a scope facet binds: `{"ref": ...}`'s, or the facet itself
    given as a string."""
    if isinstance(facet, Mapping) and isinstance(facet.get("ref"), str):
        return facet["ref"]
    return str(facet)


def ref_facets(facets: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """A scope's `facets`, each as `{"ref": ...}` (`facet_ref`); `None` for
    none."""
    if not facets:
        return None
    return {axis: {"ref": facet_ref(facet)} for axis, facet in facets.items()}


def series_identity(
    identity: Mapping[str, Any],
    *,
    facets: Mapping[str, Any] | None,
    unit: UnitChoice | Mapping[str, Any],
) -> tuple[str, dict[str, Any]]:
    """`identity` with `facets`, a scope's facets by axis, each `{"ref": ...}`
    or the ref itself as a string (`facet_ref`), in place of its own when
    given, and the unit stated: `unit` as a request
    (`data_mcp.definitions.writes.unit_identity`), or, given as a facet
    binding, that binding. Returns the spec_id it hashes to and the identity.

    Raises:
        ValueError: If `unit` is not a unit Search states.
        EditNeedsServer: If `identity` is a version 2 identity, a `ValueError`.
    """
    edited = dict(identity)
    if facets is not None:
        edited["facets"] = {
            axis: {"state": "value", "ref": facet_ref(facet)} for axis, facet in facets.items()
        }
    if isinstance(unit, UnitChoice):
        return unit_identity(edited, unit.model_dump(mode="json", exclude_none=True))
    edited["facets"] = {**(edited.get("facets") or {}), "unit": dict(unit)}
    return edited_spec_id(edited), edited


def sibling_identity(block: Mapping[str, Any], spec_id: str) -> Mapping[str, Any] | None:
    """The identity of `spec_id` among `block`'s `resolved.alternative_measures`."""
    for alternative in (block.get("resolved") or {}).get("alternative_measures") or ():
        definition = alternative.get("definition") if isinstance(alternative, Mapping) else None
        if isinstance(definition, Mapping) and definition.get("spec_id") == spec_id:
            identity = definition.get("identity")
            return identity if isinstance(identity, Mapping) else None
    return None


async def resolve_series(
    surface: ToolSurface,
    *,
    part: str,
    part_block: Mapping[str, Any],
    unit: UnitChoice,
    scope: Mapping[str, Any] | None,
    sibling: str | None = None,
) -> Served | Refused:
    """The series that serves `part`, whose block is `part_block`, in `unit`,
    fetched over `scope`, a `get_data` scope, and the link that ties it to
    `part` (`Served.link`).

    The identity posted is the part's compiled identity, or with `sibling`
    the identity of that constant reading among the part's
    `resolved.alternative_measures`, with the scope's facets in place of its
    own and the unit stated (`series_identity`): `unit` as a request, or the
    sibling's own unit binding. The part's named sets are posted beside it,
    and no scope entries. The block is Search's own part's, marked
    `scope_unread` as any block a resolve posting no entries is, with the
    rows and source constraints of the search that served `part_block`
    where they still name its parties
    (`harness.pipeline.translation.discovery.resolution.resolve_definition_at`).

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
        identity = sibling_identity(part_block, sibling)
        stated = (engine_view(identity or {}).get("facets") or {}).get("unit") or {}
    groups = readable_wire_groups(part_block)
    if not isinstance(identity, Mapping) or not stated or groups is None:
        return Refused("Search's record of the part could not be read.", retryable=False)
    facets = scope.get("facets") if scope is not None else None
    try:
        spec_id, posted = series_identity(identity, facets=facets, unit=stated)
    except ValueError as exc:
        reason = (
            "Search cannot restate the part in another unit."
            if isinstance(exc, EditNeedsServer)
            else f"That unit is not one Search states: {exc}."
        )
        return Refused(reason, retryable=False)
    try:
        resolved = await resolve_definition(
            surface, spec_id=spec_id, identity=posted, named_by=part_block, groups=groups
        )
        block = scope_unread(resolved_spec(resolved, spec_id=spec_id))
    except DefinitionNotResolvedError as exc:
        logger.info("series in unit not resolved: %s code=%s: %s", spec_id, exc.code, exc)
        # A call the turn had no time left to make is not retried.
        if exc.retryable and not exc.not_issued:
            return Refused("Search could not be reached just now.", retryable=True)
        return Refused(str(exc), retryable=False)
    except PartNotResolvedError as exc:
        logger.info("series in unit not answered as itself: %s: %s", spec_id, exc)
        return Refused(PART_FAULTS[exc.fault], retryable=False)
    link = {
        "part": part,
        "unit": unit.model_dump(mode="json", exclude_none=True),
        "sibling": sibling,
        "facets": ref_facets(facets),
    }
    return Served(spec_id, block, series_scope(scope), link)


def series_args(served: Served, args: Mapping[str, Any]) -> dict[str, Any]:
    """The `get_data` arguments that fetch `served` as `args`, the part's
    arguments, fetch the part: its spec_id and scope, which binds no facets,
    in place of the part's, the rest kept."""
    kept = {key: value for key, value in args.items() if key not in ("spec_id", "scope")}
    return {
        "spec_id": served.spec_id,
        **kept,
        **({"scope": dict(served.scope)} if served.scope else {}),
    }


def default_entry(block: Mapping[str, Any], unit: UnitChoice) -> dict[str, Any]:
    """The `unit_served` entry of a series serving the part `block` reads in
    `unit` by default. It leaves the series' spec_id out, as every surface
    the model reads does."""
    return {
        "unit": unit.model_dump(mode="json", exclude_none=True),
        "label": unit_words(unit, unit_offer([block])),
        "source": "default",
    }


def refused_entry(block: Mapping[str, Any], unit: UnitChoice, reason: str) -> dict[str, Any]:
    """The `unit_served` entry of a part served as searched because no series
    served it in `unit`, the default, for `reason` (`searched_entry`)."""
    return searched_entry(
        block, f"Search did not serve {unit_phrase(unit, unit_offer([block]))}: {reason}"
    )


def searched_entry(block: Mapping[str, Any], reason: str) -> dict[str, Any]:
    """The `unit_served` entry of a part served as searched where the default
    would serve another unit: the unit `block` is served in, the source
    `default_refused`, and `reason`, a sentence."""
    served = served_unit(block)
    return {
        "unit": served.model_dump(mode="json", exclude_none=True) if served else None,
        "label": unit_words(served, unit_offer([block])) if served else None,
        "source": "default_refused",
        "reason": reason,
    }
