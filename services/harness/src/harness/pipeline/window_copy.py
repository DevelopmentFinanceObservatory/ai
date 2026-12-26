"""dfo-apis' copy of a `/v2` dataset under other places, facets or years, stored by route 5.

On `/v2` a dataset's roles, facets and window are part of its definition, so a read
over other places, facets or years reads another dataset: the one route 5 stores for
an edit of it (`common.apis.edit.DatasetEdit`). The planner's window copies
(`harness.agents.planner.reads.source_reads.mint_window`) and Studio's `fetch` and
card changes (`harness.tools.fetch`, through `read_as_stored`) all take it here.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any, Final

from common.apis.edit import DatasetEdit
from common.apis.errors import RESPONSE_INVALID, ROUTE_GROUP_ABSENT
from common.mcp.refusal import RetryMode
from data_mcp.refusals.codes import ToolErrorCode
from pydantic import ValidationError

from harness.pipeline.answer_digest import answer_digest
from harness.pipeline.contracts import HarnessCode
from harness.plan.search.answer import dataset_id
from harness.plan.search.dataset_definition import (
    APIS_UNAVAILABLE,
    DefinitionNotReadError,
    stored_definition,
)
from harness.plan.search.dataset_edit import (
    UPSTREAM_UNAVAILABLE,
    EditNotAppliedError,
    edited_answer,
)
from harness.plan.state.plan_slots import WindowedPin

logger = logging.getLogger(__name__)

# The codes a copy fails under where the deployment, not the data, is at fault: the
# process holds no dfo-apis client, or dfo-apis mounts no `/v2` route the copy needs.
CONFIGURATION_FAULTS: Final = frozenset({APIS_UNAVAILABLE, ROUTE_GROUP_ABSENT})

# The codes route 5 refuses an edit with that a fetch under another edit, or under
# none, can mend: a value it does not read, or one the dataset does not offer.
_EDIT_REFUSALS: Final = frozenset(
    {ToolErrorCode.REQUEST_INVALID.value, "requested_option_unavailable"}
)

# The code route 5 refuses an edit with when a role member is no graph node, or a node
# of a kind the role cannot take. The refusal carries `action: fix` and a `pointer` at
# that member.
INVALID_ROLE_REF: Final = "invalid_role_ref"
# Where a `get_data` call holds its edit. A refusal's pointer into the route 5 body is
# cited under it.
_EDIT_POINTER: Final = "/edit"

# The member of a `get_data` call that carries the edit of the dataset it reads under.
# Its content is route 5's `set` and `clear`, and the call's `spec_id` is its base.
EDIT_ARG: Final = "edit"


class WindowNotCopiedError(Exception):
    """dfo-apis stored no readable copy. It refused the edit or the route 6 definition of
    the copy, or its route 4 answer states no spec block (`code` is `response_invalid`).
    `code` is dfo-apis' code and `retryable` says whether the same ask can succeed later.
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
    spec_id: str,
    window: Mapping[str, Any],
    *,
    party_totals: str | None = None,
    open_roles: Sequence[str] = (),
) -> WindowedPin:
    """The dataset route 5 stores for `{base: spec_id, set: {window}}`, `window` a `/v2`
    definition's window, which replaces the dataset's window whole and keeps every
    other choice, with `party_totals` and `open_roles` in the `set` where given
    (`set_copy`). `open_roles` replaces the dataset's list of open roles whole.

    Raises:
        WindowNotCopiedError: If the window is not a definition's, dfo-apis refused the
            edit, or the copy's answer or definition could not be read.
    """
    edit_set: dict[str, Any] = {"window": dict(window)}
    if party_totals is not None:
        edit_set["party_totals"] = party_totals
    if open_roles:
        edit_set["open_roles"] = list(open_roles)
    try:
        edit = DatasetEdit.model_validate({"base": spec_id, "set": edit_set})
    except ValidationError as exc:
        raise WindowNotCopiedError(
            f"{spec_id} cannot be copied over the window {dict(window)}: {exc}",
            code=ToolErrorCode.REQUEST_INVALID.value,
        ) from exc
    return await set_copy(edit)


async def set_copy(edit: DatasetEdit) -> WindowedPin:
    """The dataset route 5 stores for `edit`, held as a copy of its base with the spec
    block of the route 4 answer describing it (`WindowedPin.block`) and the definition
    dfo-apis stores for it (`WindowedPin.identity`).

    Raises:
        WindowNotCopiedError: If dfo-apis refused the edit, or the copy's answer or
            definition could not be read.
    """
    spec_id = edit.base
    try:
        answer = await edited_answer(edit)
    except EditNotAppliedError as exc:
        raise WindowNotCopiedError(
            f"dfo-apis did not copy {spec_id} under the edit asked "
            f"({exc.code}{_member_named(edit.body(), exc.pointer)})",
            code=exc.code,
            retryable=exc.retryable,
        ) from exc
    (part,) = answer["parts"]
    copied = dataset_id(part)
    if copied is None:
        raise WindowNotCopiedError(
            f"dfo-apis' copy of {spec_id} under the edit asked names no dataset",
            code=RESPONSE_INVALID,
        )
    try:
        definition = await stored_definition(copied)
    except DefinitionNotReadError as exc:
        raise WindowNotCopiedError(
            f"dfo-apis did not serve the definition of {spec_id}'s copy under the edit "
            f"asked ({exc.code})",
            code=exc.code or UPSTREAM_UNAVAILABLE,
            retryable=exc.retryable,
        ) from exc
    digest = answer_digest(answer, skill_descriptions={}, definitions={copied: definition})
    block = digest.get("spec_block")
    if not isinstance(block, Mapping):
        raise WindowNotCopiedError(
            f"dfo-apis' copy of {spec_id} under the edit asked is described with no spec block",
            code=RESPONSE_INVALID,
        )
    return WindowedPin(
        spec_id=copied, identity=dict(definition), windowed_from=spec_id, block=dict(block)
    )


def _member_named(body: Mapping[str, Any], pointer: str | None) -> str:
    """The member of `body`, a route 5 edit, that `pointer`, a refusal's JSON pointer
    into it, names, as a refusal's message cites it (`: /edit/set/roles/recipient/0 is
    'Togo'`); empty where it names none."""
    if not pointer or not pointer.startswith("/"):
        return ""
    value: Any = body
    for token in pointer[1:].split("/"):
        key = token.replace("~1", "/").replace("~0", "~")
        if isinstance(value, Mapping) and key in value:
            value = value[key]
        elif isinstance(value, list) and key.isdigit() and int(key) < len(value):
            value = value[int(key)]
        else:
            return f": {_EDIT_POINTER}{pointer}"
    return f": {_EDIT_POINTER}{pointer} is {json.dumps(value)}"


type GetData = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]


async def read_as_stored(
    sent: Mapping[str, Any], get_data: GetData
) -> tuple[dict[str, Any], WindowedPin | None]:
    """`get_data`'s answer to `sent`, a `get_data` call that may carry an edit of its
    dataset (`EDIT_ARG`: route 5's `set` and `clear`, the call's `spec_id` its base), and
    the copy it read, with the definition dfo-apis stores for it
    (`WindowedPin.identity`), `None` for none. `get_data` reads a dataset as stored, so
    the edit is never sent: the call reads the dataset route 5 stores for it
    (`set_copy`) with the rest of the call unchanged.

    A refusal of the copy names the dataset `sent` asked for, as a refusal of it would.
    An edit outside route 5's contract is refused `request_invalid`, to correct and
    retry. Where dfo-apis stores no readable copy, the answer is a refusal, as
    `get_data` states one (`uncopied`).
    """
    spec_id = str(sent["spec_id"])
    stated = sent.get(EDIT_ARG)
    if stated is None:
        return await get_data(dict(sent)), None
    read = {key: value for key, value in sent.items() if key != EDIT_ARG}
    try:
        edit = DatasetEdit.model_validate({**stated, "base": spec_id})
    except ValidationError as exc:
        return _invalid_edit(exc), None
    try:
        copy = await set_copy(edit)
    except WindowNotCopiedError as exc:
        return uncopied(exc), None
    data = await get_data({**read, "spec_id": copy.spec_id})
    return _refusal_named_as_asked(data, copy.spec_id, spec_id), copy


def edit_arg(edit: DatasetEdit) -> dict[str, Any]:
    """`edit` as a `get_data` call's `EDIT_ARG`: its body less `base`, which the call's
    `spec_id` names."""
    return {key: value for key, value in edit.body().items() if key != "base"}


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


def uncopied(exc: WindowNotCopiedError) -> dict[str, Any]:
    """The refusal a read answers where dfo-apis stored no readable copy:
    `transient_unavailable` where the same call can succeed later,
    `tool_not_configured` where the deployment is at fault (logged as an error), and
    otherwise dfo-apis' own code, `correct_and_retry` for an edit route 5 refused
    (`_EDIT_REFUSALS`) or one naming a node it cannot resolve (`INVALID_ROLE_REF`,
    the member cited), else `do_not_retry`."""
    if exc.retryable:
        return _refused(
            HarnessCode.TRANSIENT_UNAVAILABLE.value,
            f"Search could not copy this data under the edit asked just now ({exc}). "
            "Fetch it again, or answer without it.",
            RetryMode.RETRY_AFTER_DELAY,
        )
    if exc.configuration_fault:
        logger.error("dataset copy: dfo-apis is not configured for it: %s", exc)
        return _refused(
            HarnessCode.TOOL_NOT_CONFIGURED.value,
            f"Search cannot copy data under an edit on this server ({exc}). Fetch it with "
            "no edit to read it as stored, or answer without it.",
            RetryMode.DO_NOT_RETRY,
        )
    if exc.code == INVALID_ROLE_REF:
        return _refused(
            exc.code,
            f"A place the edit names is no place node ({exc}). Name each place by the "
            "node id a search answer lists, or search for a place the conversation has "
            "not seen, and fetch again.",
            RetryMode.CORRECT_AND_RETRY,
        )
    if exc.code in _EDIT_REFUSALS:
        return _refused(
            exc.code,
            f"Search does not read this data under the edit asked ({exc}). Fetch it "
            "under places, facets or years the dataset offers, or with no edit to read "
            "it as stored.",
            RetryMode.CORRECT_AND_RETRY,
        )
    return _refused(
        exc.code,
        f"Search could not copy this data under the edit asked ({exc}). Fetch it with no "
        "edit to read it as stored, or answer without it.",
        RetryMode.DO_NOT_RETRY,
    )


def _invalid_edit(exc: ValidationError) -> dict[str, Any]:
    """The refusal `read_as_stored` answers for an edit outside route 5's contract,
    naming each member at fault."""
    faults = "; ".join(
        f"/edit/{'/'.join(str(part) for part in error['loc'])}: {error['msg']}"
        for error in exc.errors(include_url=False, include_input=False)
    )
    return _refused(
        ToolErrorCode.REQUEST_INVALID.value,
        f"The edit is outside what Search reads ({faults}). Correct it and fetch again.",
        RetryMode.CORRECT_AND_RETRY,
    )


def _refused(code: str, message: str, retry_mode: RetryMode) -> dict[str, Any]:
    """`get_data`'s refusal under `code`, saying `message`."""
    return {
        "outcome": "refusal",
        "refusal": {"code": code, "message": message, "retry_mode": retry_mode.value},
    }
