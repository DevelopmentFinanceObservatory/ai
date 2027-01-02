"""The series that serves a part in another unit, resolved through Search in one call.

A `fetch` of a part whose prices default to constant prices
(`harness.cards.units.prices.price_default`) calls `get_data` with another series:
the part in that unit. `resolve_series` resolves that series and hands back
its spec_id, its block, the `get_data` scope that fetches it and the link
that ties it to its part, together. A series already linked is fetched by
its spec_id alone, and resolved again only on a `RESOLVE_AGAIN` refusal.
`series_args` makes the `get_data` arguments of a series, for `fetch` and for
a card change alike.

The series is a dataset dfo-apis stores for a route 5 edit of the part's dataset
(`read_unit_edit`): the ready edit route 7 states for that unit, held once per
dataset in the conversation's state or listed among its currency's base years, else
the ready edit of the unit alternative the part's `/v2` answer lists in that unit
(`harness.plan.search.alternatives.unit_alternatives`), else `{base, set: {unit}}`
stating the unit, with a scope's facets set beside it. data-mcp's `resolve_definition` posts the edit and describes the dataset
it stores on route 4 (`edited_part`), so the series' spec_id is the one dfo-apis
names. The harness builds no identity. The `get_data` scope keeps the entities and
window and drops the facets, which the series binds.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from common.mcp.search_gap import GAPS, Gap
from data_mcp.refusals.codes import ToolErrorCode
from pydantic import ValidationError

from harness.cards.units.offer import (
    held_base_year_refusal,
    held_edit,
    offered_unit,
    served_unit,
    unit_offer,
    unit_phrase,
    unit_words,
)
from harness.pipeline.surface.tool_surface import ToolSurface
from harness.pipeline.translation.discovery.deadline import DefinitionNotResolvedError
from harness.pipeline.translation.discovery.pins import (
    PartFault,
    PartNotResolvedError,
    engine_refusal,
    resolved_spec,
    unserved_cause,
)
from harness.pipeline.translation.discovery.resolution import resolve_definition
from harness.pipeline.window_copy import EDIT_ARG
from harness.plan.search.dataset_definition import (
    NO_HELD_CURRENCIES,
    HeldCurrencies,
    read_base_year_edit,
)
from harness.plan.search.groups import mapping
from harness.plan.search.part_reads import dataset_currencies, unit_options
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
    `{"part", "unit", "facets"}`, the part it stands for, the unit and the scope's
    facets it was resolved with; and `edit`, the
    route 5 edit this call posted to store the series, `None` for a series fetched by
    its link or held from an earlier read."""

    spec_id: str
    block: Mapping[str, Any] | None
    scope: dict[str, Any] | None
    link: Mapping[str, Any]
    edit: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class Refused:
    """No series serves the part in the unit: `reason`, one sentence, and
    `retryable`, whether the same resolve can succeed if made again; `unsent` where the turn
    had no time left to make it."""

    reason: str
    retryable: bool
    unsent: bool = False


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


def unit_request(unit: UnitChoice | Mapping[str, Any]) -> dict[str, Any]:
    """`unit` as the `unit` member of a `/v2` definition, which route 5's `set` replaces
    whole: `{"currency", "prices"}`, with `base_year` exactly when prices are constant.

    Raises:
        ValueError: If `unit` is not a unit Search states: no upper-case ISO 4217
            currency, prices neither `current` nor `constant`, or a base year where the
            prices do not take one.
    """
    try:
        choice = unit if isinstance(unit, UnitChoice) else UnitChoice.model_validate(unit)
    except ValidationError as exc:
        raise ValueError(str(exc)) from exc
    if len(choice.currency) != 3 or not choice.currency.isalpha() or not choice.currency.isupper():
        raise ValueError(
            f"a unit's currency is an upper-case ISO 4217 code, not {choice.currency!r}"
        )
    return choice.model_dump(mode="json", exclude_none=True)


def facet_set(facets: Mapping[str, Any] | None) -> dict[str, str]:
    """A scope's `facets` other than the unit, each bound to the ref it names
    (`facet_ref`), as route 5's `set.facets` binds them."""
    return {axis: facet_ref(facet) for axis, facet in (facets or {}).items() if axis != "unit"}


def unit_edit(
    block: Mapping[str, Any],
    unit: UnitChoice | Mapping[str, Any],
    *,
    currencies: HeldCurrencies,
    facets: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The route 5 edit that stores the dataset of `block`, a part's spec block, in
    `unit`, with `facets`, a scope's facets by axis, bound beside it (`facet_set`).

    It is the ready edit route 7's currencies of `block`'s dataset, as `currencies`, the
    conversation's held map, holds them, state for `unit`
    (`harness.cards.units.offer.held_edit`), else the ready edit of the unit alternative
    in `unit` that the `/v2` part `block` keeps lists
    (`harness.plan.search.alternatives.unit_alternatives`, `offered_unit`), each posted as
    dfo-apis offers it. A part that offers neither in `unit`, and a block of the resolve
    route, take `{base, set: {unit}}`, `base` the block's dataset.

    Raises:
        ValueError: If `unit` is not a unit Search states (`unit_request`), or `block`
            names no dataset.
    """
    request = unit_request(unit)
    return _with_facets(
        held_edit(block, UnitChoice.model_validate(request), currencies=currencies)
        or _listed_edit(block, request),
        facets,
    )


async def read_unit_edit(
    block: Mapping[str, Any],
    unit: UnitChoice | Mapping[str, Any],
    *,
    currencies: HeldCurrencies,
    facets: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """`unit_edit`, with constant prices at a base year other than the one `block`'s held
    currency (`currencies`) completes an unnamed one to read from route 7's base years of that
    currency (`harness.plan.search.dataset_definition.read_base_year_edit`), one call,
    posted as dfo-apis lists it. Where `block` holds no such currency or route 7 lists
    no edit at that year, `unit_edit`'s.

    Raises:
        ValueError: As `unit_edit` raises it, and for a base year the held currency does
            not serve (`harness.cards.units.offer.held_base_year_refusal`) and no unit
            alternative of `block` lists.
    """
    request = unit_request(unit)
    choice = UnitChoice.model_validate(request)
    held = (dataset_currencies(block, currencies) or {}).get(choice.currency)
    base = block.get("spec_id")
    if (
        refusal := held_base_year_refusal(block, choice, currencies=currencies)
    ) is not None and _offered_edit(block, request) is None:
        raise ValueError(refusal)
    if (
        held_edit(block, choice, currencies=currencies) is None
        and held is not None
        and choice.base_year is not None
        and isinstance(base, str)
        and (edit := await read_base_year_edit(base, choice.currency, choice.base_year))
    ):
        return _with_facets(edit, facets)
    return unit_edit(block, choice, currencies=currencies, facets=facets)


def _listed_edit(block: Mapping[str, Any], request: Mapping[str, Any]) -> dict[str, Any]:
    """The ready edit of the unit alternative in `request` that the `/v2` part `block`
    keeps lists, else `{base, set: {unit}}`, `base` the block's dataset.

    Raises:
        ValueError: If neither reads: `block` names no dataset.
    """
    if (offered := _offered_edit(block, request)) is not None:
        return dict(offered)
    base = block.get("spec_id")
    if not isinstance(base, str):
        raise ValueError("the part names no dataset")
    return {"base": base, "set": {"unit": dict(request)}}


def _offered_edit(block: Mapping[str, Any], request: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """The ready edit of the unit alternative in `request` that the `/v2` part `block`
    keeps lists, `None` where it lists none."""
    return next(
        (
            alternative.edit
            for alternative in unit_options(block)
            if alternative.edit is not None and offered_unit(alternative.edit) == request
        ),
        None,
    )


def _with_facets(edit: Mapping[str, Any], facets: Mapping[str, Any] | None) -> dict[str, Any]:
    """`edit` with `facets`, a scope's facets by axis, bound beside its unit (`facet_set`)."""
    edit = dict(edit)
    if bound := facet_set(facets):
        edit_set = dict(mapping(edit.get("set")))
        edit_set["facets"] = {**mapping(edit_set.get("facets")), **bound}
        edit["set"] = edit_set
    return edit


async def edited_part(surface: ToolSurface, edit: Mapping[str, Any]) -> Mapping[str, Any]:
    """The route 4 part describing the dataset route 5 stores for `edit`, posted whole
    through data-mcp's `resolve_definition`: `base` as its `spec_id`, `options` as its
    `scope_options`, `set` and `clear` as they are. An edit of `base` alone describes
    that dataset.

    Raises:
        DefinitionNotResolvedError: As `resolve_definition` raises it.
    """
    return await resolve_definition(
        surface,
        spec_id=str(edit["base"]),
        scope_options=tuple(edit.get("options") or ()),
        set=mapping(edit.get("set")) or None,
        clear=tuple(edit.get("clear") or ()),
    )


async def resolve_series(
    surface: ToolSurface,
    *,
    part: str,
    part_block: Mapping[str, Any],
    unit: UnitChoice,
    scope: Mapping[str, Any] | None,
    currencies: HeldCurrencies,
) -> Served | Refused:
    """The series that serves `part`, whose block is `part_block`, in `unit`,
    fetched over `scope`, a `get_data` scope, and the link that ties it to
    `part` (`Served.link`).

    The series is the dataset route 5 stores for `read_unit_edit` of `part_block` in
    `unit` (`currencies` the conversation's held map), the scope's facets set beside it.
    Its block is the route 4 part
    describing that dataset (`edited_part`), marked `scope_unread` as any block a
    resolve posting no entries is.

    Returns:
        `Served` when Search describes one dataset for the edit; else `Refused`,
        `retryable` when Search or data-mcp could not be reached, or could not read the
        part this time. A call the turn
        had no time left to make (`not_issued`) is not retryable.
    """
    facets = scope.get("facets") if scope is not None else None
    try:
        edit = await read_unit_edit(part_block, unit, currencies=currencies, facets=facets)
    except ValueError as exc:
        return Refused(f"That unit is not one Search states: {exc}.", retryable=False)
    try:
        block = scope_unread(resolved_spec(await edited_part(surface, edit)))
    except DefinitionNotResolvedError as exc:
        logger.info("series in unit not resolved: %s code=%s: %s", part, exc.code, exc)
        # A call the turn had no time left to make is not retried.
        if exc.retryable and not exc.not_issued:
            return Refused("Search could not be reached just now.", retryable=True)
        stale = exc.code in RESOLVE_AGAIN
        return Refused(unserved_cause(exc), retryable=stale, unsent=exc.not_issued)
    except PartNotResolvedError as exc:
        logger.info("series in unit not answered as one dataset: %s: %s", part, exc)
        # A part Search ran out of time for, or could not read, says nothing of its unit.
        gap = GAPS.get(str(mapping(exc.part.get("refusal")).get("code")))
        unread = gap in (Gap.TIMED_OUT, Gap.UNREAD)
        return Refused(engine_refusal(exc) or PART_FAULTS[exc.fault], retryable=unread)
    link = {
        "part": part,
        "unit": unit.model_dump(mode="json", exclude_none=True),
        "facets": ref_facets(facets),
    }
    return Served(str(block["spec_id"]), block, series_scope(scope), link, edit=edit)


def series_args(served: Served, args: Mapping[str, Any]) -> dict[str, Any]:
    """The `get_data` arguments that fetch `served` as `args`, the part's
    arguments, fetch the part: its spec_id and scope, which binds no facets,
    in place of the part's, the rest kept. A fetch's edit of the part
    (`EDIT_ARG`) is kept as the series' edit, which states the years itself, so
    the series takes no scope beside it. The facets the edit binds to one node
    are the series' own (`resolve_series`) and leave the edit."""
    kept = {key: value for key, value in args.items() if key not in ("spec_id", "scope", EDIT_ARG)}
    if EDIT_ARG not in args:
        return {
            "spec_id": served.spec_id,
            **kept,
            **({"scope": dict(served.scope)} if served.scope else {}),
        }
    edit = dict(args[EDIT_ARG])
    edit_set = dict(edit.get("set") or {})
    facets = {
        axis: node
        for axis, node in (edit_set.pop("facets", None) or {}).items()
        if not isinstance(node, str)
    }
    if facets:
        edit_set["facets"] = facets
    edit = {
        **({"set": edit_set} if edit_set else {}),
        **({"clear": edit["clear"]} if edit.get("clear") else {}),
    }
    return {"spec_id": served.spec_id, **kept, **({EDIT_ARG: edit} if edit else {})}


def default_entry(
    block: Mapping[str, Any],
    unit: UnitChoice,
    *,
    currencies: HeldCurrencies = NO_HELD_CURRENCIES,
) -> dict[str, Any]:
    """The `unit_served` entry of a series serving the part `block` reads in
    `unit` by default, the currency named as its offer (`unit_offer` with
    `currencies`) names it. It leaves the series' spec_id out, as every surface
    the model reads does."""
    return {
        "unit": unit.model_dump(mode="json", exclude_none=True),
        "label": unit_words(unit, unit_offer([block], currencies=currencies)),
        "source": "default",
    }


def refused_entry(
    block: Mapping[str, Any],
    unit: UnitChoice,
    reason: str,
    *,
    currencies: HeldCurrencies = NO_HELD_CURRENCIES,
) -> dict[str, Any]:
    """The `unit_served` entry of a part served as searched because no series
    served it in `unit`, the default, for `reason` (`searched_entry`)."""
    offer = unit_offer([block], currencies=currencies)
    return searched_entry(
        block,
        f"Search did not serve {unit_phrase(unit, offer)}: {reason}",
        currencies=currencies,
    )


def searched_entry(
    block: Mapping[str, Any],
    reason: str,
    *,
    currencies: HeldCurrencies = NO_HELD_CURRENCIES,
) -> dict[str, Any]:
    """The `unit_served` entry of a part served as searched where the default
    would serve another unit: the unit `block` is served in, the source
    `default_refused`, and `reason`, a sentence."""
    served = served_unit(block)
    return {
        "unit": served.model_dump(mode="json", exclude_none=True) if served else None,
        "label": unit_words(served, unit_offer([block], currencies=currencies)) if served else None,
        "source": "default_refused",
        "reason": reason,
    }
