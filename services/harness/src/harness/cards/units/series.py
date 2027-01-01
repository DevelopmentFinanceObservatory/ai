"""The series that serves a part in another unit: the dataset dfo-apis stores for a route 5 edit of
the part's dataset. The harness builds no identity, so the spec_id is the one dfo-apis names.

A series already linked is fetched by its spec_id alone, and resolved again only on a
`RESOLVE_AGAIN` refusal. Its `get_data` scope drops the facets, which the series binds.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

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

# The refusals of a series data-mcp does not have or that has gone stale. It is resolved once more,
# and fetched again.
RESOLVE_AGAIN = frozenset(
    {
        ToolErrorCode.DEFINITION_NOT_HELD.value,
        ToolErrorCode.UPSTREAM_VERSION_CHANGED.value,
        ToolErrorCode.FRAME_UNAVAILABLE.value,
    }
)

# The `get_data` refusals that name the series and not the scope asked for. A decided part refused
# under one is not served in its unit (`unit_not_served`), and any other refusal is the part's.
SERIES_REFUSALS = frozenset(
    {
        ToolErrorCode.FACET_NOT_AVAILABLE.value,
        ToolErrorCode.DEFAULT_FACET_UNDEFINED.value,
        ToolErrorCode.FRAME_INTEGRITY_FAILED.value,
    }
)


PART_FAULTS = {
    PartFault.NOT_DEFINITE: "Search did not answer it with one dataset.",
    PartFault.ANOTHER_DATASET: "Search answered another dataset for it.",
    PartFault.NO_DEFINITION: "Search answered it with no definition.",
}


@dataclass(frozen=True)
class Served:
    """The series that serves a part in a unit. `link` ties it to its part in the conversation's
    `unit_defaults`. `block` is `None` for a series fetched by its link, and `edit` unless this
    call posted one.
    """

    spec_id: str
    block: Mapping[str, Any] | None
    scope: dict[str, Any] | None
    link: Mapping[str, Any]
    edit: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class Refused:
    """No series serves the part in the unit: `reason`, one sentence, and
    `retryable`, whether the same resolve can succeed if made again."""

    reason: str
    retryable: bool


def series_scope(scope: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """`scope` without its facets, which the series binds; `None` when nothing else is left."""
    kept = {member: value for member, value in (scope or {}).items() if member != "facets"}
    return kept or None


def facet_ref(facet: Any) -> str:
    if isinstance(facet, Mapping) and isinstance(facet.get("ref"), str):
        return facet["ref"]
    return str(facet)


def ref_facets(facets: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not facets:
        return None
    return {axis: {"ref": facet_ref(facet)} for axis, facet in facets.items()}


def unit_request(unit: UnitChoice | Mapping[str, Any]) -> dict[str, Any]:
    """`unit` as the `unit` member of a `/v2` definition, which route 5's `set` replaces whole.
    `base_year` is given exactly when prices are constant. Raises `ValueError` for a unit Search
    does not state.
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
    """A scope's `facets` other than the unit, as route 5's `set.facets` binds them."""
    return {axis: facet_ref(facet) for axis, facet in (facets or {}).items() if axis != "unit"}


def unit_edit(
    block: Mapping[str, Any],
    unit: UnitChoice | Mapping[str, Any],
    *,
    currencies: HeldCurrencies,
    facets: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The route 5 edit that stores the block's dataset in `unit`, with a scope's `facets` beside
    it. A ready edit is posted as dfo-apis offers it: route 7's, else the unit alternative's.

    Raises `ValueError` for a unit Search does not state or a block that names no dataset.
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
    """`unit_edit`, with one more call for constant prices at a base year other than the currency's
    default, whose edit route 7 lists on demand. Raises `ValueError` also for a base year that is
    not served.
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
    if (offered := _offered_edit(block, request)) is not None:
        return dict(offered)
    base = block.get("spec_id")
    if not isinstance(base, str):
        raise ValueError("the part names no dataset")
    return {"base": base, "set": {"unit": dict(request)}}


def _offered_edit(block: Mapping[str, Any], request: Mapping[str, Any]) -> Mapping[str, Any] | None:
    return next(
        (
            alternative.edit
            for alternative in unit_options(block)
            if alternative.edit is not None and offered_unit(alternative.edit) == request
        ),
        None,
    )


def _with_facets(edit: Mapping[str, Any], facets: Mapping[str, Any] | None) -> dict[str, Any]:
    edit = dict(edit)
    if bound := facet_set(facets):
        edit_set = dict(mapping(edit.get("set")))
        edit_set["facets"] = {**mapping(edit_set.get("facets")), **bound}
        edit["set"] = edit_set
    return edit


async def edited_part(surface: ToolSurface, edit: Mapping[str, Any]) -> Mapping[str, Any]:
    """An `edit` of `base` alone describes that dataset. Raises `DefinitionNotResolvedError`."""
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
    """A `Refused` is `retryable` when Search or data-mcp could not be reached, but not when the
    turn had no time left to make the call.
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
        return Refused(unserved_cause(exc), retryable=False)
    except PartNotResolvedError as exc:
        logger.info("series in unit not answered as one dataset: %s: %s", part, exc)
        return Refused(engine_refusal(exc) or PART_FAULTS[exc.fault], retryable=False)
    link = {
        "part": part,
        "unit": unit.model_dump(mode="json", exclude_none=True),
        "facets": ref_facets(facets),
    }
    return Served(str(block["spec_id"]), block, series_scope(scope), link, edit=edit)


def series_args(served: Served, args: Mapping[str, Any]) -> dict[str, Any]:
    """The `get_data` arguments that fetch `served` as `args` fetch the part. An edit states the
    years itself, so the series takes no scope beside it, and the facets it binds to one node are
    the series' already.
    """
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
    """Leaves out the series' spec_id, as every surface the model reads does."""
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
    """The `unit_served` entry of a part served as searched because no series served it in `unit`."""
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
    """The entry of a part served as searched where the default would serve another unit."""
    served = served_unit(block)
    return {
        "unit": served.model_dump(mode="json", exclude_none=True) if served else None,
        "label": unit_words(served, unit_offer([block], currencies=currencies)) if served else None,
        "source": "default_refused",
        "reason": reason,
    }
