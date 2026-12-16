"""dfo-apis' copy of a `/v2` dataset under other places, facets or years, stored by route 5.

On `/v2` a dataset's roles, facets and window are part of its definition, so a read
over other places, facets or years reads another dataset: the one route 5 stores for
the edit `{base, set, clear}`. The planner's window copies
(`harness.agents.planner.reads.source_reads.mint_window`) and Studio's `fetch` and
card changes over a scope (`harness.tools.fetch`, through `read_as_stored`) all take
it here.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any, Final

from common.apis.errors import RESPONSE_INVALID, ROUTE_GROUP_ABSENT
from common.materialisation.records.record_lookup import record_lookup_client
from common.mcp.refusal import RetryMode
from data_mcp.refusals.codes import ToolErrorCode

from harness.pipeline.answer_digest import answer_digest
from harness.pipeline.contracts import HarnessCode
from harness.plan.search.answer import dataset_id
from harness.plan.search.dataset_definition import (
    APIS_UNAVAILABLE,
    DefinitionNotReadError,
    definition_role,
    read_dataset_definition,
    stored_definition,
)
from harness.plan.search.dataset_edit import (
    UPSTREAM_UNAVAILABLE,
    EditNotAppliedError,
    edited_answer,
)
from harness.plan.state.plan_slots import (
    WindowedPin,
    dataset_window,
    definition_window,
    requested_window,
)

logger = logging.getLogger(__name__)

# The codes a copy fails under where the deployment, not the data, is at fault: the
# process holds no dfo-apis client, or dfo-apis mounts no `/v2` route the copy needs.
CONFIGURATION_FAULTS: Final = frozenset({APIS_UNAVAILABLE, ROUTE_GROUP_ABSENT})

# The codes route 5 refuses a scope with that a fetch under another scope, or under
# none, can mend: a value it does not read, or one the dataset does not offer.
_SCOPE_REFUSALS: Final = frozenset({"request_invalid", "requested_option_unavailable"})

# The marker of a place named by its node in a `get_data` scope's `entities`.
_NODE_MARK = "dcid:"


class WindowNotCopiedError(Exception):
    """dfo-apis stored no readable copy: it refused the edit, or the route 6 definition of
    the copy, `code` its code and `retryable` whether the same ask can succeed later, or
    its route 4 answer states no spec block (`code` is `response_invalid`).
    `configuration_fault` says whether the deployment is at fault
    (`CONFIGURATION_FAULTS`)."""

    def __init__(self, detail: str, *, code: str, retryable: bool = False) -> None:
        super().__init__(detail)
        self.code = code
        self.retryable = retryable

    @property
    def configuration_fault(self) -> bool:
        return self.code in CONFIGURATION_FAULTS


async def window_copy(
    spec_id: str, window: Mapping[str, Any], *, party_totals: str | None = None
) -> WindowedPin:
    """The dataset route 5 stores for `{base: spec_id, set: {window}}`, `window` a `/v2`
    definition's window, which replaces the dataset's window whole and keeps every
    other choice, with `party_totals` in the `set` where given (`set_copy`).

    Raises:
        WindowNotCopiedError: If dfo-apis refused the edit, or the copy's answer or
            definition could not be read.
    """
    edit_set: dict[str, Any] = {"window": dict(window)}
    if party_totals is not None:
        edit_set["party_totals"] = party_totals
    return await set_copy(spec_id, edit_set)


async def set_copy(
    spec_id: str, edit_set: Mapping[str, Any], *, clear: Sequence[str] = ()
) -> WindowedPin:
    """The dataset route 5 stores for `{base: spec_id, set: edit_set, clear}`: `set`
    merges `roles` and `facets` by key and replaces `window` whole, and `clear` returns
    the `roles.<role>`, `open_roles.<role>` and `facets.<axis>` paths it names to
    unstated. It is held as a copy of `spec_id` with the spec block of the route 4
    answer describing it (`WindowedPin.block`) and the definition dfo-apis stores for it
    (`WindowedPin.identity`).

    Raises:
        WindowNotCopiedError: If dfo-apis refused the edit, or the copy's answer or
            definition could not be read.
    """
    try:
        answer = await edited_answer(_edit(spec_id, edit_set, clear))
    except EditNotAppliedError as exc:
        raise WindowNotCopiedError(
            f"dfo-apis did not copy {spec_id} under the scope asked ({exc.code})",
            code=exc.code,
            retryable=exc.retryable,
        ) from exc
    (part,) = answer["parts"]
    copied = dataset_id(part)
    if copied is None:
        raise WindowNotCopiedError(
            f"dfo-apis' copy of {spec_id} under the scope asked names no dataset",
            code=RESPONSE_INVALID,
        )
    try:
        definition = await stored_definition(copied)
    except DefinitionNotReadError as exc:
        raise WindowNotCopiedError(
            f"dfo-apis did not serve the definition of {spec_id}'s copy under the scope "
            f"asked ({exc.code})",
            code=exc.code or UPSTREAM_UNAVAILABLE,
            retryable=exc.retryable,
        ) from exc
    digest = answer_digest(answer, skill_descriptions={}, definitions={copied: definition})
    block = digest.get("spec_block")
    if not isinstance(block, Mapping):
        raise WindowNotCopiedError(
            f"dfo-apis' copy of {spec_id} under the scope asked is described with no spec block",
            code=RESPONSE_INVALID,
        )
    return WindowedPin(
        spec_id=copied, identity=dict(definition), windowed_from=spec_id, block=dict(block)
    )


type GetData = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]


async def read_as_stored(
    sent: Mapping[str, Any],
    get_data: GetData,
    *,
    definition: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], WindowedPin | None]:
    """`get_data`'s answer to `sent`, a `get_data` call whose scope may set `entities`,
    `facets` or a `window`, and the copy it read, with the definition dfo-apis stores
    for it (`WindowedPin.identity`), `None` for none. `get_data` reads a
    dataset as stored and refuses any scope, so the scope is never sent: the call reads
    the dataset's copy under it (`set_copy`, with `scope_edit`'s `set` and `clear`) with
    the rest of the call unchanged. A scope the dataset's definition states already,
    such as every year on a dataset over every year, reads the dataset itself.
    `definition` is the definition dfo-apis stores for `sent`'s dataset where the caller
    holds it; route 6 is read for it otherwise.

    A refusal of the copy names the dataset `sent` asked for, as a refusal of it would.
    A place the scope names by anything but its `dcid:`-marked node is refused
    `request_invalid`, since route 5 stores any text as a node. Where dfo-apis stores no
    readable copy, the answer is a refusal, as `get_data` states one (`_uncopied`).
    """
    spec_id = str(sent["spec_id"])
    scope = sent.get("scope")
    if not isinstance(scope, Mapping):
        return await get_data(dict(sent)), None
    read = {key: value for key, value in sent.items() if key != "scope"}
    held = definition if definition is not None else await read_dataset_definition(spec_id)
    edit = scope_edit(scope, held or {})
    if isinstance(edit, str):
        return _unnamed_place(edit), None
    edit_set, clear = edit
    if not edit_set and not clear:
        return await get_data(read), None
    try:
        copy = await set_copy(spec_id, edit_set, clear=clear)
    except WindowNotCopiedError as exc:
        return _uncopied(exc), None
    data = await get_data({**read, "spec_id": copy.spec_id})
    return _refusal_named_as_asked(data, copy.spec_id, spec_id), copy


async def scoped_dataset(
    spec_id: str, scope: Mapping[str, Any], definition: Mapping[str, Any] | None
) -> str:
    """The dataset `spec_id` reads under `scope`, a `get_data` scope over `definition`,
    its stored `/v2` definition: `spec_id` itself where the scope restates the
    definition or names a place by anything but its node, else the dataset route 5
    stores for `scope_edit`'s `set` and `clear`, which is posted and not described.

    Raises:
        EditNotAppliedError: If the process holds no dfo-apis client (`apis_unavailable`).
        LiveApisError: If route 5 refused the edit or could not be reached.
    """
    edit = scope_edit(scope, definition or {})
    if isinstance(edit, str) or edit == ({}, []):
        return spec_id
    edit_set, clear = edit
    client = record_lookup_client()
    if client is None:
        raise EditNotAppliedError("no dfo-apis client is installed", code=APIS_UNAVAILABLE)
    dataset = await client.post_dataset_edit(edit=_edit(spec_id, edit_set, clear))
    return str(dataset["id"])


def _edit(spec_id: str, edit_set: Mapping[str, Any], clear: Sequence[str]) -> dict[str, Any]:
    """The route 5 edit of `spec_id` with `edit_set` and `clear`, each where it states
    anything."""
    edit: dict[str, Any] = {"base": spec_id}
    if edit_set:
        edit["set"] = dict(edit_set)
    if clear:
        edit["clear"] = list(clear)
    return edit


def scope_edit(
    scope: Mapping[str, Any], held: Mapping[str, Any]
) -> tuple[dict[str, Any], list[str]] | str:
    """The route 5 `set` and `clear` that read `held`, a `/v2` definition, under
    `scope`, a `get_data` scope, each member of which replaces that whole member of the
    definition: `entities` its `roles`, each role keyed by the noun the definition names
    it under (`definition_role`), every other bound role cleared and a named role it
    leaves open closed; `facets` (`{axis: {"ref": node}}`, `_facet_node`) its `facets`, every other
    axis cleared; and `window` its `window` (`dataset_window`). A member `held` states
    already is left out, so a scope restating the definition gives an empty `set` and
    `clear`. Returns the pointer of the first place named by anything but its
    `dcid:`-marked node in its place."""
    edit_set: dict[str, Any] = {}
    clear: list[str] = []
    entities = scope.get("entities")
    if isinstance(entities, Mapping):
        roles: dict[str, list[str]] = {}
        for role, refs in entities.items():
            for index, ref in enumerate(refs):
                if not str(ref).startswith(_NODE_MARK) or str(ref) == _NODE_MARK:
                    return f"/scope/entities/{role}/{index}"
            roles[definition_role(str(role))] = [str(ref).removeprefix(_NODE_MARK) for ref in refs]
        bound = held.get("roles") or {}
        if {r: sorted(v) for r, v in roles.items()} != {r: sorted(v) for r, v in bound.items()}:
            if roles:
                edit_set["roles"] = roles
            clear += [f"roles.{role}" for role in bound if role not in roles]
            clear += [
                f"open_roles.{role}" for role in held.get("open_roles") or () if role in roles
            ]
    facets = scope.get("facets")
    if isinstance(facets, Mapping):
        nodes = {axis: _facet_node(binding) for axis, binding in facets.items()}
        stated = held.get("facets") or {}
        if nodes != dict(stated):
            if nodes:
                edit_set["facets"] = nodes
            clear += [f"facets.{axis}" for axis in stated if axis not in nodes]
    window = scope.get("window")
    if isinstance(window, Mapping) and requested_window(definition_window(held)) != dict(window):
        edit_set["window"] = dataset_window(window)
    return edit_set, clear


def _refusal_named_as_asked(data: dict[str, Any], copied: str, spec_id: str) -> dict[str, Any]:
    """`data`, a `get_data` answer read from `copied`, its refusal, where it is one,
    naming `spec_id`, the dataset the call asked for, at every mention of `copied`.
    Frame refs keep the copy's id, which the store holds the frames under."""
    refusal = data.get("refusal")
    if refusal is None:
        return data
    return {**data, "refusal": _renamed(refusal, copied, spec_id)}


def _renamed(value: Any, old: str, new: str) -> Any:
    """`value` with every mention of `old` in its strings naming `new`."""
    if isinstance(value, str):
        return value.replace(old, new)
    if isinstance(value, Mapping):
        return {key: _renamed(item, old, new) for key, item in value.items()}
    if isinstance(value, list):
        return [_renamed(item, old, new) for item in value]
    return value


def _uncopied(exc: WindowNotCopiedError) -> dict[str, Any]:
    """The refusal `read_as_stored` answers where dfo-apis stored no readable copy:
    `transient_unavailable` where the same call can succeed later,
    `tool_not_configured` where the deployment is at fault (logged as an error), and
    otherwise dfo-apis' own code, `correct_and_retry` for a scope route 5 refused
    (`_SCOPE_REFUSALS`), else `do_not_retry`."""
    if exc.retryable:
        return _refused(
            HarnessCode.TRANSIENT_UNAVAILABLE.value,
            f"Search could not copy this data under the scope asked just now ({exc}). "
            "Fetch it again, or answer without it.",
            RetryMode.RETRY_AFTER_DELAY,
        )
    if exc.configuration_fault:
        logger.error("scope copy: dfo-apis is not configured for it: %s", exc)
        return _refused(
            HarnessCode.TOOL_NOT_CONFIGURED.value,
            f"Search cannot copy data under a scope on this server ({exc}). Fetch it with "
            "no scope to read it as stored, or answer without it.",
            RetryMode.DO_NOT_RETRY,
        )
    if exc.code in _SCOPE_REFUSALS:
        return _refused(
            exc.code,
            f"Search does not read this data under the scope asked ({exc}). Fetch it "
            "under places, facets or years the dataset offers, or with no scope to read "
            "it as stored.",
            RetryMode.CORRECT_AND_RETRY,
        )
    return _refused(
        exc.code,
        f"Search could not copy this data under the scope asked ({exc}). Fetch it with no "
        "scope to read it as stored, or answer without it.",
        RetryMode.DO_NOT_RETRY,
    )


def _refused(code: str, message: str, retry_mode: RetryMode) -> dict[str, Any]:
    """`get_data`'s refusal under `code`, saying `message`."""
    return {
        "outcome": "refusal",
        "refusal": {"code": code, "message": message, "retry_mode": retry_mode.value},
    }


def _facet_node(binding: Any) -> Any:
    """The node a `get_data` scope's facet `binding` (`{"ref": node}`) names, without a
    `dcid:` mark; `None` binds the axis to no value, as in a definition."""
    ref = binding.get("ref") if isinstance(binding, Mapping) else binding
    return ref.removeprefix(_NODE_MARK) if isinstance(ref, str) else ref


def _unnamed_place(pointer: str) -> dict[str, Any]:
    """The refusal `read_as_stored` answers for a place at `pointer` named by anything
    but its `dcid:`-marked node."""
    return {
        "outcome": "refusal",
        "refusal": {
            "code": ToolErrorCode.REQUEST_INVALID.value,
            "message": f"The request was invalid at {pointer}: a place in a scope is named "
            'by its node, marked dcid: (e.g. "dcid:country/KEN"), as a search answer '
            "lists it. Correct that argument and retry.",
            "retry_mode": RetryMode.DO_NOT_RETRY.value,
        },
    }
