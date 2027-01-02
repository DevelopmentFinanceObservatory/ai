"""dfo-apis' copy of a `/v2` dataset under other places, facets or years.

On `/v2` these are part of a dataset's definition, so a read over others reads another dataset: the
one route 5 stores for an edit of it.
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

# The codes a copy fails under where the deployment, not the data, is at fault.
CONFIGURATION_FAULTS: Final = frozenset({APIS_UNAVAILABLE, ROUTE_GROUP_ABSENT})

# The codes route 5 refuses an edit with that a fetch under another edit, or under none, can mend.
_EDIT_REFUSALS: Final = frozenset(
    {ToolErrorCode.REQUEST_INVALID.value, "requested_option_unavailable"}
)

# A role member is no graph node, or one of a kind the role cannot take. The refusal has a `pointer`
# at that member.
INVALID_ROLE_REF: Final = "invalid_role_ref"
# A refusal's pointer into the route 5 body is cited under this member of the `get_data` call.
_EDIT_POINTER: Final = "/edit"

# Its content is route 5's `set` and `clear`, and the call's `spec_id` is its base.
EDIT_ARG: Final = "edit"


class WindowNotCopiedError(Exception):
    """dfo-apis stored no readable copy. `code` is its code, or `response_invalid` for an answer
    with no spec block. `configuration_fault` says whether the deployment is at fault.
    """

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
    """The dataset route 5 stores for `spec_id` over `window`. `window` and `open_roles` each
    replace the dataset's whole.

    Raises:
        WindowNotCopiedError: If the window is not a definition's, dfo-apis refused the edit, or
            the copy could not be read.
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
    """The dataset route 5 stores for `edit`, held as a copy of its base.

    Raises:
        WindowNotCopiedError: If dfo-apis refused the edit, or the copy could not be read.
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
    """The member of a route 5 edit that a refusal's JSON `pointer` names, as its message cites it
    (`: /edit/set/roles/recipient/0 is 'Togo'`).
    """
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
    """`get_data`'s answer to `sent`, a call that may have an edit of its dataset, and the copy it
    read. `get_data` reads a dataset as stored, so the edit is never sent: the call reads the
    dataset route 5 stores for it.

    A refusal of the copy names the dataset `sent` asked for. An edit outside route 5's contract is
    refused `request_invalid`, to correct and retry.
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
    return {key: value for key, value in edit.body().items() if key != "base"}


def _refusal_named_as_asked(data: dict[str, Any], copied: str, spec_id: str) -> dict[str, Any]:
    """A `get_data` answer read from `copied`, its refusal naming `spec_id`, the dataset the call
    asked for. Frame refs keep the copy's id, which the store has the frames under.
    """
    refusal = data.get("refusal")
    if refusal is None:
        return data
    return {**data, "refusal": _renamed(refusal, copied, spec_id)}


def _renamed(value: Any, old: str, new: str) -> Any:
    if isinstance(value, str):
        return value.replace(old, new)
    if isinstance(value, Mapping):
        return {key: _renamed(item, old, new) for key, item in value.items()}
    if isinstance(value, list):
        return [_renamed(item, old, new) for item in value]
    return value


def uncopied(exc: WindowNotCopiedError) -> dict[str, Any]:
    """The refusal a read answers where dfo-apis stored no readable copy. An edit route 5 refused,
    or one naming a node it cannot resolve, is `correct_and_retry`.
    """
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
    return {
        "outcome": "refusal",
        "refusal": {"code": code, "message": message, "retry_mode": retry_mode.value},
    }
