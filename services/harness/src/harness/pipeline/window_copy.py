"""dfo-apis' copy of a `/v2` dataset over another window, stored by route 5.

On `/v2` a dataset's window is part of its definition, so a read over other years
reads another dataset: the one route 5 stores for the edit `{base, set: {window}}`.
The planner's window copies (`harness.agents.planner.reads.source_reads.mint_window`)
and Studio's `fetch` over a window (`harness.tools.fetch`, through `read_as_stored`)
both take it here.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from typing import Any

from common.mcp.refusal import RetryMode
from data_mcp.refusals.codes import ToolErrorCode

from harness.pipeline.answer_digest import answer_digest
from harness.pipeline.contracts import HarnessCode
from harness.plan.search.answer import dataset_id
from harness.plan.search.dataset_definition import read_dataset_definition
from harness.plan.search.dataset_edit import EditNotAppliedError, edited_answer
from harness.plan.state.plan_slots import (
    WindowedPin,
    dataset_window,
    definition_window,
    requested_window,
)


class WindowNotCopiedError(Exception):
    """dfo-apis stored no readable copy: it refused the edit (`code` is its code, and
    `retryable` whether the same edit can succeed later), or the route 4 answer or
    route 6 definition of the copy could not be read (`code` is `None`)."""

    def __init__(self, detail: str, *, code: str | None = None, retryable: bool = False) -> None:
        super().__init__(detail)
        self.code = code
        self.retryable = retryable


async def window_copy(
    spec_id: str, window: Mapping[str, Any], *, party_totals: str | None = None
) -> WindowedPin:
    """The dataset route 5 stores for `{base: spec_id, set: {window}}`, `window` a `/v2`
    definition's window, which replaces the dataset's window whole and keeps every
    other choice, with `party_totals` in the `set` where given. It is held as a copy of
    `spec_id` with the spec block of the route 4 answer describing it
    (`WindowedPin.block`) and the definition dfo-apis stores for it
    (`WindowedPin.identity`).

    Raises:
        WindowNotCopiedError: If dfo-apis refused the edit, or the copy's answer or
            definition could not be read.
    """
    edit_set: dict[str, Any] = {"window": dict(window)}
    if party_totals is not None:
        edit_set["party_totals"] = party_totals
    try:
        answer = await edited_answer({"base": spec_id, "set": edit_set})
    except EditNotAppliedError as exc:
        raise WindowNotCopiedError(
            f"dfo-apis did not copy {spec_id} over its window ({exc.code})",
            code=exc.code,
            retryable=exc.retryable,
        ) from exc
    (part,) = answer["parts"]
    copied = dataset_id(part)
    definition = await read_dataset_definition(copied) if copied is not None else None
    digest = answer_digest(
        answer,
        skill_descriptions={},
        definitions={copied: definition} if copied and definition else None,
    )
    block = digest.get("spec_block")
    if not isinstance(block, Mapping) or copied is None or definition is None:
        raise WindowNotCopiedError(f"dfo-apis' copy of {spec_id} over its window could not be read")
    return WindowedPin(
        spec_id=copied, identity=dict(definition), windowed_from=spec_id, block=dict(block)
    )


type GetData = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]


async def read_as_stored(
    sent: Mapping[str, Any],
    get_data: GetData,
    *,
    definition: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], str | None]:
    """`get_data`'s answer to `sent`, a `get_data` call whose scope may set a window,
    and the copy it read, `None` for none. `get_data` reads a dataset as stored and
    refuses any scope, so the window is never sent: the call reads the dataset's copy
    over it (`window_copy`) with the rest of the call unchanged. A window the dataset's
    definition is over already, such as every year on a dataset over every year, reads
    the dataset itself. `definition` is the definition dfo-apis stores for `sent`'s
    dataset where the caller holds it; route 6 is read for it otherwise.

    A refusal of the copy names the dataset `sent` asked for, as a refusal of it would.
    Where dfo-apis stores no readable copy, the answer is a refusal, as `get_data`
    states one: `transient_unavailable` where the same call can succeed later, else
    `derived_dataset_unavailable`.
    """
    spec_id = str(sent["spec_id"])
    scope = sent.get("scope")
    if not isinstance(scope, Mapping) or not isinstance(window := scope.get("window"), Mapping):
        return await get_data(dict(sent)), None
    narrowed = {member: value for member, value in scope.items() if member != "window"}
    read = {key: value for key, value in sent.items() if key != "scope"}
    if narrowed:
        read["scope"] = narrowed
    held = definition if definition is not None else await read_dataset_definition(spec_id)
    if requested_window(definition_window(held)) == dict(window):
        return await get_data(read), None
    try:
        copy = await window_copy(spec_id, dataset_window(window))
    except WindowNotCopiedError as exc:
        return _uncopied(exc), None
    data = await get_data({**read, "spec_id": copy.spec_id})
    return _refusal_named_as_asked(data, copy.spec_id, spec_id), copy.spec_id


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
    """The refusal `read_as_stored` answers where dfo-apis stored no readable copy."""
    if exc.retryable:
        return {
            "outcome": "refusal",
            "refusal": {
                "code": HarnessCode.TRANSIENT_UNAVAILABLE.value,
                "message": f"Search could not copy this data over the window asked just now "
                f"({exc}). Fetch it again, or answer without it.",
                "retry_mode": RetryMode.RETRY_AFTER_DELAY.value,
            },
        }
    return {
        "outcome": "refusal",
        "refusal": {
            "code": ToolErrorCode.DERIVED_DATASET_UNAVAILABLE.value,
            "message": f"This data cannot be read over the window asked ({exc}). Fetch it "
            "with no window to read it over its own years, or answer without it.",
            "retry_mode": RetryMode.DO_NOT_RETRY.value,
        },
    }
