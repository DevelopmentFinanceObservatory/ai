"""The base dataset a `get_data` call names: the stored one, edited under the call's `scope`.

`base_dataset` reads the definition dfo-apis stores under `spec_id` and posts a `scope` as an
edit of it to route 5 (`common.apis.edit.DatasetEdit`): other places (`set.roles`), years
(`set.window`) or facets (`set.facets`).

`scope` replaces each member it sets whole, while route 5 merges roles and facets by name, so
the edit clears what the call leaves out. A provider or recipient left out is opened, which
lists every one, since a flow dataset that states none on a side answers with the published
total of that side. A place left out is cleared, which lists every place.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from common.apis import versions
from common.apis.definition_roles import ROLE_WORDS, axis_of, stated_roles, word_of
from common.apis.derive import DATASETS_ROUTE
from common.apis.edit import DatasetEdit, EditFacets, EditSet, EditUnit, EditWindow
from common.apis.parsers import segment
from common.mcp.refusal import shape_mismatch_detail
from common.reading.lists import joined
from common.service.call_limit import CallDeadline
from pydantic import ValidationError

from data_mcp.get_data.models import GetDataScope, entity_dcid
from data_mcp.get_data.version_path import NOT_HELD_CODES, Refused, refusing
from data_mcp.refusals.refusal import ToolRefusal, from_upstream_error
from data_mcp.refusals.upstream_map import EntityCandidate
from data_mcp.refusals.v2_problem import problem_of
from data_mcp.upstream.client import UpstreamClient
from data_mcp.upstream.errors import UpstreamError
from data_mcp.upstream.resolution import (
    Ambiguous,
    InvalidName,
    NotFound,
    NotHeld,
    ResolutionOutcome,
    ResolvedEntity,
    ResolvedRegion,
    resolve_entities,
)

_TOOL = "get_data"
_DATASET_ROUTE = f"{DATASETS_ROUTE}/{{id}}"

# `scope.facets`' axes, by the name each has in a definition.
_FACET_AXES = {
    "provenance": "provenance",
    "measurementMethod": "measurement_method",
    "measurement_method": "measurement_method",
    "unit": "unit",
}

WINDOWS = (
    '{"kind": "range", "start_year": 2015, "end_year": 2024}, {"kind": "latest"} or {"kind": "all"}'
)


@dataclass(frozen=True, kw_only=True)
class BaseDataset:
    """The base dataset a call reads or calculates over. `bound` holds the caller's name of
    each role its `scope.entities` binds, by the definition's, and `opened` the roles it left
    out, which now list every member. `definition` is `_definition`'s. `as_input` is what
    dfo-apis says a calculation over the dataset reads, `None` where none can read it, and
    `variables` how many variables its latest version has, `None` where no version says."""

    dataset_id: str
    definition: Mapping[str, Any]
    as_input: Mapping[str, Any] | None
    variables: int | None
    latest: str | None
    bound: Mapping[str, str]
    opened: tuple[str, ...]
    labels: Mapping[str, str]


def sets_a_member(scope: GetDataScope | None) -> bool:
    """Whether `scope` changes the dataset. A member set to `{}`, such as `entities` clearing
    the places, is set."""
    return scope is not None and any(
        getattr(scope, name) is not None for name in GetDataScope.model_fields
    )


def invalid(pointer: str, detail: str, *, role: str | None = None) -> Refused:
    return Refused(
        ToolRefusal.request_invalid(tool=_TOOL, pointer=pointer, detail=detail, role=role)
    )


def _unusable(detail: str) -> Refused:
    return Refused(ToolRefusal.upstream_response_unusable(detail=detail))


async def base_dataset(
    client: UpstreamClient, spec_id: str, *, scope: GetDataScope | None, deadline: CallDeadline
) -> BaseDataset:
    """The dataset `spec_id` names, edited under `scope`."""
    document = await _stored_dataset(client, spec_id, deadline=deadline)
    bound: dict[str, str] = {}
    opened: tuple[str, ...] = ()
    labels: dict[str, str] = {}
    if scope is not None and sets_a_member(scope):
        definition = _definition(document)
        members: dict[str, Any] = {}
        clear: list[str] = []
        if scope.entities is not None:
            if "definition" not in document and "as_input" not in document:
                raise invalid(
                    "/scope/entities",
                    "DFO does not state which places this dataset names, so other places cannot "
                    "replace them. Search again naming the places you want",
                )
            bound = _roles_named(definition, scope.entities)
            places, labels = await _resolved(scope.entities)
            opened = _bind_roles(
                definition, {noun: places[role] for noun, role in bound.items()}, members, clear
            )
        if scope.window is not None:
            members["window"] = _window(scope.window)
        if scope.facets is not None:
            facets, unit = _facets(scope.facets)
            if facets.model_fields_set:
                members["facets"] = facets
            if unit is not None:
                members["unit"] = unit
            clear += _facets_left_out(definition, facets, unit)
        if members or clear:
            edit = DatasetEdit.model_validate(
                {
                    "base": document["id"],
                    **({"set": EditSet(**members)} if members else {}),
                    **({"clear": clear} if clear else {}),
                }
            )
            response = await client.request(
                "POST", DATASETS_ROUTE, route=DATASETS_ROUTE, json=edit.body(), deadline=deadline
            )
            with refusing():
                document = versions.json_object(response, what="edited dataset")
    latest = document.get("latest_version")
    return BaseDataset(
        dataset_id=_dataset_id(document),
        definition=_definition(document),
        as_input=document.get("as_input"),
        variables=document.get("variables"),
        latest=latest.get("id") if isinstance(latest, dict) else None,
        bound=bound,
        opened=opened,
        labels=labels,
    )


async def _stored_dataset(
    client: UpstreamClient, spec_id: str, *, deadline: CallDeadline
) -> dict[str, Any]:
    """The base dataset dfo-apis stores under `spec_id` (route 6), following the one 308 of an
    identity version 1 id."""
    path = _DATASET_ROUTE.format(id=segment(spec_id))
    try:
        response = await client.request(
            "GET", path, route=_DATASET_ROUTE, deadline=deadline, redirects=True
        )
        if response.status_code == 308:
            with refusing():
                path = versions.api_path(
                    response.headers.get("location", ""), what="dataset's redirect"
                )
            response = await client.request("GET", path, route=_DATASET_ROUTE, deadline=deadline)
    except UpstreamError as exc:
        problem = problem_of(exc)
        if problem is None or problem.code not in NOT_HELD_CODES:
            raise
        raise Refused(
            ToolRefusal.definition_not_held(definition_id=spec_id, trace_id=problem.trace_id)
        ) from exc
    with refusing():
        document = versions.json_object(response, what="stored dataset")
    if document.get("kind") == "derived":
        inputs = (document.get("definition") or {}).get("inputs") or {}
        made_from = [
            str(bound["dataset"] if isinstance(bound, dict) and "dataset" in bound else bound)
            for bound in inputs.values()
        ]
        raise invalid(
            "/spec_id",
            f"{spec_id} is the result of a calculation, which takes no scope, sum or breakdown. "
            f"Pass the spec_id of the data it was made from instead: {', '.join(made_from)}",
        )
    return document


def _dataset_id(document: Mapping[str, Any]) -> str:
    if not isinstance(dataset_id := document.get("id"), str):
        raise _unusable("the dataset names no id")
    return dataset_id


def _definition(document: Mapping[str, Any]) -> Mapping[str, Any]:
    """The definition of the dataset `document`. dfo-apis states none for one of identity version
    1, which reads here as binding each role its `as_input` names and every facet: to clear what
    is unstated changes nothing. A role of several members may hold every one already: it is `None`,
    and a party is also open."""
    if "definition" not in document:
        roles = {
            column["name"]: () if column["state"] == "single" or column.get("one_member") else None
            for column in (document.get("as_input") or {}).get("columns") or ()
            if column["name"] in ROLE_WORDS.values() and column["state"] in ("key", "single")
        }
        return {
            "roles": roles,
            "open_roles": [
                role
                for role, bound in roles.items()
                if bound is None and role != ROLE_WORDS["place"]
            ],
            "facets": dict.fromkeys(_FACET_AXES.values()),
        }
    if not isinstance(definition := document["definition"], dict):
        raise _unusable("the dataset's definition is no object")
    return definition


def _roles_named(
    definition: Mapping[str, Any], entities: Mapping[str, Sequence[str]]
) -> dict[str, str]:
    """The caller's name of each role `entities` binds, by the name `definition` has for it.

    dfo-apis stores an edit under any role name, so a role the dataset does not have is
    refused here."""
    stated = stated_roles(definition)
    sides = {axis: noun for noun in stated if (axis := axis_of(noun)) is not None}
    offered = [ROLE_WORDS[axis] for axis in ("origin", "destination")]
    if set(sides) == {"place"}:
        offered = [ROLE_WORDS["place"]]
    elif not sides:
        offered = list(ROLE_WORDS.values())
    bound: dict[str, str] = {}
    for role, names in entities.items():
        if not names:
            continue
        axis = axis_of(role)
        if role in stated:
            noun = role
        elif axis is not None and ROLE_WORDS[axis] in offered:
            noun = sides.get(axis, ROLE_WORDS[axis])
        else:
            raise invalid(
                f"/scope/entities/{role}",
                f"this dataset has no role {role!r}; name its places under "
                f"{joined(offered, conjunction='or')}",
                role=role,
            )
        if noun in bound:
            raise invalid(
                f"/scope/entities/{role}",
                f"{bound[noun]!r} and {role!r} are the same role; list every place under one",
                role=role,
            )
        bound[noun] = role
    return bound


def _bind_roles(
    definition: Mapping[str, Any],
    places: Mapping[str, list[str]],
    members: dict[str, Any],
    clear: list[str],
) -> tuple[str, ...]:
    """Add to an edit's `members` and `clear` what leaves `definition` with `places` alone,
    and return the roles it bound that are left out, which now cover every member."""
    if places:
        members["roles"] = dict(places)
    was_open = list(definition.get("open_roles") or ())
    roles = definition.get("roles") or {}
    dropped = [role for role in roles if role not in places]
    clear += [f"roles.{role}" for role in dropped]
    clear += [f"open_roles.{role}" for role in was_open if role in places]
    opened = [role for role in dropped if axis_of(role) not in (None, "place")]
    if opened:
        still_open = (role for role in was_open if role not in places)
        members["open_roles"] = list(dict.fromkeys([*still_open, *opened]))
    return tuple(role for role in dropped if roles[role] is not None)


def _window(stated: Mapping[str, Any]) -> EditWindow:
    names = {"start_year": "from", "end_year": "to"}
    try:
        window = EditWindow.model_validate(
            {names.get(key, key): value for key, value in stated.items()}
        )
    except ValidationError as exc:
        raise invalid("/scope/window", f"{_window_fault(exc)}. A window is {WINDOWS}") from exc
    if window.from_ is not None and window.to is not None and window.from_ > window.to:
        raise invalid(
            "/scope/window",
            f"start_year {window.from_} is after end_year {window.to}. Swap them",
        )
    return window


def _window_fault(exc: ValidationError) -> str:
    names = {"from": "start_year", "to": "end_year"}
    faults = [
        (".".join(names.get(str(part), str(part)) for part in error["loc"]), error["type"])
        for error in exc.errors()
    ]
    named = joined(sorted({field for field, _ in faults if field}))
    if not named:
        return "a range states start_year, end_year or both, and no other kind states either"
    return f"it does not take the {named} given"


def _facets_left_out(
    definition: Mapping[str, Any], facets: EditFacets, unit: EditUnit | None
) -> list[str]:
    """The paths that clear each facet `definition` binds and the call does not name. A
    definition holds a currency conversion in `unit`, beside its `facets`, and dfo-apis clears
    it with the unit facet."""
    held = {*(definition.get("facets") or {}), *(["unit"] if definition.get("unit") else [])}
    named = facets.model_fields_set | ({"unit"} if unit is not None else set())
    return [f"facets.{axis}" for axis in sorted(held - named)]


def _facets(stated: Mapping[str, Any]) -> tuple[EditFacets, EditUnit | None]:
    """The facets a call names, and the conversion it asks for under `unit`, which an edit
    states apart. A null `ref` binds the figures that state no value on the axis."""
    bound: dict[str, Any] = {}
    unit: EditUnit | None = None
    for axis, value in stated.items():
        pointer = f"/scope/facets/{axis}"
        if (name := _FACET_AXES.get(axis)) is None:
            raise invalid(
                pointer,
                f"{axis!r} is no facet; the facets are provenance, measurementMethod and unit",
            )
        binding = value if isinstance(value, dict) else {"ref": value or ""}
        try:
            if name == "unit" and binding.keys() == {"national_currency"}:
                currency = {"national_currency": _currency_role(binding["national_currency"])}
                bound[name] = EditFacets.model_validate({name: currency}).unit
            elif name == "unit" and "currency" in binding:
                currency = _currency_role(binding["currency"])
                unit = EditUnit.model_validate({**binding, "currency": currency})
            elif binding.keys() == {"ref"}:
                bound[name] = getattr(EditFacets.model_validate({name: binding["ref"]}), name)
            else:
                raise invalid(pointer, _FACET_FORMS[name == "unit"])
        except ValidationError as exc:
            raise invalid(pointer, _FACET_FORMS[name == "unit"]) from exc
    return EditFacets(**bound), unit


def _currency_role(stated: object) -> object:
    """`stated`, a currency code, or the role whose national currency it is, by the name a
    definition has for that role."""
    if isinstance(stated, dict) and isinstance(role := stated.get("role"), str):
        return {**stated, "role": word_of(role)}
    return stated


# The forms a facet takes, and those the unit takes too.
_FACET_FORMS = (
    'a facet is given as {"ref": "..."}, naming one node',
    'a unit is given as {"ref": "..."}, naming one node, as {"currency": "USD", "prices": '
    '"constant", "base_year": 2022} or {"currency": "USD", "prices": "current"} to convert the '
    'figures, or as {"national_currency": {"role": "recipient"}} for figures in the currency of '
    "each place",
)


async def _resolved(
    entities: Mapping[str, Sequence[str]],
) -> tuple[dict[str, list[str]], dict[str, str]]:
    """The place ids of each role's names, each once, and the label of each place found by
    name. A value `entity_dcid` reads as a dcid is taken as it is, and a group or region
    stands for its member countries."""
    try:
        outcomes = await resolve_entities(
            {
                role: [name for name in names if entity_dcid(name) is None]
                for role, names in entities.items()
            }
        )
    except UpstreamError as exc:
        raise Refused(from_upstream_error(exc, tool=_TOOL)) from exc
    except (ValueError, KeyError, TypeError) as exc:
        raise _unusable(shape_mismatch_detail("resolve response", exc)) from exc
    places: dict[str, list[str]] = {}
    labels: dict[str, str] = {}
    for role, names in entities.items():
        found: dict[str, None] = {}
        for name in names:
            if (dcid := entity_dcid(name)) is not None:
                found[dcid] = None
                continue
            for place, label in _members(outcomes[role][name], role=role, query=name):
                found[place] = None
                labels[place] = label
        places[role] = list(found)
    return places, labels


def _members(outcome: ResolutionOutcome, *, role: str, query: str) -> list[tuple[str, str]]:
    """The places a resolved name stands for, by id and label.

    Raises:
        Refused: The name binds no place, or could mean several.
    """
    match outcome:
        case ResolvedEntity():
            return [(outcome.dcid, outcome.name)]
        case ResolvedRegion(members=members) if members:
            return [(member.dcid, member.name) for member in members]
        case ResolvedRegion():
            refusal = ToolRefusal.entity_not_found(
                role=role, query=query, near_matches=[], memberless_kind=outcome.entity_type
            )
        case Ambiguous():
            refusal = ToolRefusal.entity_ambiguous(
                role=role,
                query=query,
                candidates=[
                    EntityCandidate(dcid=c.dcid, label=c.name, type=c.entity_type)
                    for c in outcome.candidates
                ],
            )
        case NotFound():
            refusal = ToolRefusal.entity_not_found(
                role=role, query=query, near_matches=[near.name for near in outcome.near_matches]
            )
        case NotHeld():
            refusal = ToolRefusal.entity_not_found(
                role=role, query=query, near_matches=[], not_held=True
            )
        case InvalidName():
            refusal = ToolRefusal.request_invalid(
                tool=_TOOL, pointer=f"/scope/entities/{role}", role=role, detail=outcome.reason
            )
    raise Refused(refusal)
