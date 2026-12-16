"""The route 5 edit that reads a card's dataset under the scope the card stores.

A card keeps the dataset Search answered and a `get_data` scope over it
(`harness.cards.units.card.UnitCard.scope`): `entities` by the card's role keys, each
place `dcid:`-marked, a `window`, and `facets` by the frame columns a series carries
(`FACET_AXES`). Each member replaces that whole member of the dataset's `/v2`
definition. `card_edit` writes it as the `common.apis.edit.DatasetEdit` route 5 takes,
over the definition dfo-apis stores for the dataset: roles by the noun the definition
names them under (`definition_role`), facets by the contract's axis keys
(`_FACET_KEYS`), every role or axis the scope leaves out and the definition binds
cleared, and a role the definition holds open closed. A change of years or places
(`harness.studio.edit.gate.gated_fetch`) and the places picker
(`harness.cards.units.place_options.read_role_places`) read through it.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final

from common.apis.edit import DatasetEdit
from common.materialisation.records.record_lookup import record_lookup_client
from data_mcp.refusals.codes import ToolErrorCode

from harness.pipeline.window_copy import EDIT_ARG, WindowNotCopiedError, edit_arg
from harness.plan.search.dataset_definition import (
    APIS_UNAVAILABLE,
    DefinitionNotReadError,
    definition_role,
    stored_definition,
)
from harness.plan.search.dataset_edit import UPSTREAM_UNAVAILABLE, EditNotAppliedError
from harness.plan.state.plan_slots import dataset_window, definition_window, requested_window

# The contract's facet key of each frame column a card's scope binds a facet by, and of
# each contract key itself, which a scope carries where it binds the definition's own
# facets (`harness.cards.units.card.bound_facets`).
_FACET_KEYS: Final = {
    "provenance": "provenance",
    "measurementMethod": "measurement_method",
    "measurement_method": "measurement_method",
    "unit": "unit",
}

# The marker of a place a card's scope names by its node.
_NODE_MARK = "dcid:"


def card_edit(
    spec_id: str, scope: Mapping[str, Any], definition: Mapping[str, Any]
) -> DatasetEdit | None:
    """The route 5 edit of the dataset `spec_id` that reads it under `scope`, a card's
    `get_data` scope, over `definition`, the `/v2` definition dfo-apis stores for it.
    `None` where the scope restates the definition.

    Raises:
        ValueError: If the scope names a place by anything but its `dcid:`-marked node,
            binds a facet on a column with no contract key, or writes an edit outside
            route 5's contract.
    """
    edit_set: dict[str, Any] = {}
    clear: list[str] = []
    entities = scope.get("entities")
    if isinstance(entities, Mapping):
        roles: dict[str, list[str]] = {}
        for role, refs in entities.items():
            nodes = [str(ref).removeprefix(_NODE_MARK) for ref in refs]
            if not all(str(ref).startswith(_NODE_MARK) for ref in refs) or "" in nodes:
                raise ValueError(f"the card names a place of {role} by no node: {list(refs)}")
            roles[definition_role(str(role))] = nodes
        bound = definition.get("roles") or {}
        if {r: sorted(v) for r, v in roles.items()} != {r: sorted(v) for r, v in bound.items()}:
            if roles:
                edit_set["roles"] = roles
            clear += [f"roles.{role}" for role in bound if role not in roles]
            clear += [
                f"open_roles.{role}" for role in definition.get("open_roles") or () if role in roles
            ]
    facets = scope.get("facets")
    if isinstance(facets, Mapping):
        nodes = {_facet_key(axis): _facet_node(binding) for axis, binding in facets.items()}
        stated = definition.get("facets") or {}
        if nodes != dict(stated):
            if nodes:
                edit_set["facets"] = nodes
            clear += [f"facets.{axis}" for axis in stated if axis not in nodes]
    window = scope.get("window")
    if isinstance(window, Mapping) and requested_window(definition_window(definition)) != dict(
        window
    ):
        edit_set["window"] = dataset_window(window)
    if not edit_set and not clear:
        return None
    edit: dict[str, Any] = {"base": spec_id}
    if edit_set:
        edit["set"] = edit_set
    if clear:
        edit["clear"] = clear
    return DatasetEdit.model_validate(edit)


async def card_read(
    sent: Mapping[str, Any], definition: Mapping[str, Any] | None
) -> dict[str, Any]:
    """`sent`, a card's `get_data` call, with its `scope` written as the edit it reads
    under (`EDIT_ARG`, `card_edit`), over `definition`, the `/v2` definition on record
    for its dataset, read from route 6 where none is (`stored_definition`). A call with
    no scope, or one restating the definition, is the call less its scope.

    Raises:
        WindowNotCopiedError: If route 6 served no definition, with its code and
            whether a later read can pass, or the scope is not one route 5 reads
            (`request_invalid`).
    """
    scope = sent.get("scope")
    read = {key: value for key, value in sent.items() if key != "scope"}
    if not isinstance(scope, Mapping) or not scope:
        return read
    spec_id = str(sent["spec_id"])
    if definition is None:
        try:
            definition = await stored_definition(spec_id)
        except DefinitionNotReadError as exc:
            raise WindowNotCopiedError(
                f"dfo-apis did not serve the definition of {spec_id} ({exc.code})",
                code=exc.code or UPSTREAM_UNAVAILABLE,
                retryable=exc.retryable,
            ) from exc
    try:
        edit = card_edit(spec_id, scope, definition)
    except ValueError as exc:
        raise WindowNotCopiedError(str(exc), code=ToolErrorCode.REQUEST_INVALID.value) from exc
    return {**read, EDIT_ARG: edit_arg(edit)} if edit is not None else read


async def card_dataset(spec_id: str, edit: DatasetEdit | None) -> str:
    """The dataset route 5 stores for `edit`, posted and not described; `spec_id` for no
    edit.

    Raises:
        EditNotAppliedError: If the process holds no dfo-apis client (`apis_unavailable`).
        LiveApisError: If route 5 refused the edit or could not be reached.
    """
    if edit is None:
        return spec_id
    client = record_lookup_client()
    if client is None:
        raise EditNotAppliedError("no dfo-apis client is installed", code=APIS_UNAVAILABLE)
    dataset = await client.post_dataset_edit(edit=edit)
    return str(dataset["id"])


def _facet_key(axis: str) -> str:
    """The contract's facet key of `axis`, a frame column a card's scope binds a facet by.

    Raises:
        ValueError: If `axis` is no column with a contract key.
    """
    try:
        return _FACET_KEYS[axis]
    except KeyError:
        raise ValueError(f"no definition facet is bound by the column {axis!r}") from None


def _facet_node(binding: Any) -> Any:
    """The node a card scope's facet `binding` (`{"ref": node}`) names, without a
    `dcid:` mark; `None` binds the axis to no value, as in a definition."""
    ref = binding.get("ref") if isinstance(binding, Mapping) else binding
    return ref.removeprefix(_NODE_MARK) if isinstance(ref, str) else ref
