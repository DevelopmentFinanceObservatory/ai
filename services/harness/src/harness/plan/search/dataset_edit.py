"""Apply a `/v2` answer's ready edit, or ask for a part's whole: route 5 stores, route 4 describes.

Neither makes a model call, and the harness builds no identity, entry or group for a switch.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping
from typing import Any, NamedTuple

from common.apis.edit import DatasetEdit
from common.apis.errors import RESPONSE_INVALID, LiveApisError
from common.materialisation.records.record_lookup import record_lookup_client
from common.mcp.refusal import fenced_alternatives, fenced_detail
from pydantic import ValidationError

from harness.plan.search.alternatives import DatasetWhole
from harness.plan.search.answer import entry_block
from harness.plan.search.dataset_definition import (
    APIS_UNAVAILABLE,
    DefinitionNotReadError,
    stored_definition,
)

logger = logging.getLogger(__name__)

# Also used for an option a part lists with no edit.
OPTION_UNAVAILABLE = "requested_option_unavailable"
UPSTREAM_UNAVAILABLE = "upstream_unavailable"
DESCRIBE_NOT_DEFINITE = "describe_not_definite"
# Route 5's response states no `whole` this release reads.
WHOLE_UNREAD = "whole_unread"


class EditNotAppliedError(Exception):
    """An edit dfo-apis did not apply or describe.

    `cause` narrows `code`, `pointer` names the member of the edit refused, and `alternatives` each
    have a ready `edit`. The planner reads the text and the alternatives' labels, so a `/v2`
    problem's are fenced.
    """

    def __init__(
        self,
        detail: str,
        *,
        code: str,
        retryable: bool = False,
        cause: str | None = None,
        pointer: str | None = None,
        alternatives: tuple[dict[str, Any], ...] = (),
    ) -> None:
        super().__init__(detail)
        self.code = code
        self.retryable = retryable
        self.cause = cause
        self.pointer = pointer
        self.alternatives = alternatives


def ready_edit(edit: Mapping[str, Any]) -> DatasetEdit:
    """`edit` as the `DatasetEdit` route 5 takes.

    Raises:
        EditNotAppliedError: If dfo-apis wrote it outside its contract (`response_invalid`).
    """
    try:
        return DatasetEdit.model_validate(edit)
    except ValidationError as exc:
        raise EditNotAppliedError(
            f"the edit dfo-apis offers is outside its contract: {exc}", code=RESPONSE_INVALID
        ) from exc


async def edited_answer(edit: DatasetEdit) -> dict[str, Any]:
    """The route 4 answer describing the dataset `edit` stores, one `definite` part."""
    client = record_lookup_client()
    if client is None:
        raise EditNotAppliedError("no dfo-apis client is installed", code=APIS_UNAVAILABLE)
    try:
        dataset = await client.post_dataset_edit(edit=edit)
        answer = await client.describe_dataset(dataset_id=str(dataset["id"]))
    except LiveApisError as exc:
        raise _not_applied(exc) from exc
    return _one_definite(answer, str(dataset["id"]))


class DescribedAnswer(NamedTuple):
    """A stored dataset as dfo-apis describes it.

    `definition` is `None` where route 6 refused it for a reason no later read mends.
    """

    answer: dict[str, Any]
    definition: dict[str, Any] | None


async def described_answer(
    dataset: str, *, definition: Mapping[str, Any] | None = None
) -> DescribedAnswer:
    """The stored dataset `dataset` described, with its definition read beside it unless given.

    Raises:
        EditNotAppliedError: If the describe failed or answered no `definite` part, or route 6
            did not serve the definition just now (`retryable`).
    """
    if definition is not None:
        return DescribedAnswer(await _described(dataset), dict(definition))
    reading = asyncio.ensure_future(stored_definition(dataset))
    try:
        answer = await _described(dataset)
    except BaseException:
        reading.cancel()
        # The read's failure is moot once the describe failed, so retrieve it unraised.
        reading.add_done_callback(lambda done: done.cancelled() or done.exception())
        raise
    try:
        held = await reading
    except DefinitionNotReadError as exc:
        if exc.retryable:
            raise EditNotAppliedError(
                str(exc), code=exc.code or UPSTREAM_UNAVAILABLE, retryable=True
            ) from exc
        logger.warning("%s (%s)", exc, exc.code)
        return DescribedAnswer(answer, None)
    return DescribedAnswer(answer, held)


async def _described(dataset: str) -> dict[str, Any]:
    client = record_lookup_client()
    if client is None:
        raise EditNotAppliedError("no dfo-apis client is installed", code=APIS_UNAVAILABLE)
    try:
        answer = await client.describe_dataset(dataset_id=dataset)
    except LiveApisError as exc:
        raise _not_applied(exc) from exc
    return _one_definite(answer, dataset)


async def described_count(count: str, offered: Mapping[str, Any]) -> Mapping[str, Any]:
    """The block of `count`, another count a part offers, or `offered` where dfo-apis describes
    none.
    """
    described = await described_count_block(count)
    return described if described is not None else offered


async def described_count_block(count: str) -> Mapping[str, Any] | None:
    """The block of `count`, `None` where dfo-apis describes none. It has no definition."""
    try:
        answer = await _described(count)
    except EditNotAppliedError as exc:
        logger.info("count %s not described: code=%s: %s", count, exc.code, exc)
        return None
    part = answer["parts"][0]
    return entry_block(part)


class WholeAnswer(NamedTuple):
    """The whole route 5 minted for a part: its description, and how it was taken."""

    answer: dict[str, Any]
    whole: DatasetWhole


async def whole_answer(base: str, whole: Mapping[str, Any]) -> WholeAnswer:
    """The whole of the stored dataset `base` that route 5 mints for `whole`, described.

    `whole` is `{axis}`, or `{axis, option}` as a refusal's alternative names it. A refusal keeps
    its `cause` and `alternatives` in the `EditNotAppliedError`.
    """
    client = record_lookup_client()
    if client is None:
        raise EditNotAppliedError("no dfo-apis client is installed", code=APIS_UNAVAILABLE)
    try:
        dataset = await client.post_dataset_whole(base=base, whole=whole)
        answer = await client.describe_dataset(dataset_id=str(dataset["id"]))
    except LiveApisError as exc:
        raise _not_applied(exc) from exc
    try:
        minted = DatasetWhole.of(dataset["whole"])
    except ValidationError as exc:
        raise EditNotAppliedError(
            f"the whole of {base} states no whole this release reads: {exc}",
            code=WHOLE_UNREAD,
        ) from exc
    return WholeAnswer(answer=_one_definite(answer, str(dataset["id"])), whole=minted)


def _not_applied(exc: LiveApisError) -> EditNotAppliedError:
    """Only a `/v2` problem, the one that states an `action`, is fenced."""
    logger.info("dfo-apis did not apply the edit: %r", exc)
    detail, alternatives = exc.detail, exc.alternatives
    if exc.action is not None:
        detail = fenced_detail(detail) if detail else None
        alternatives = fenced_alternatives(alternatives)
    return EditNotAppliedError(
        detail or "dfo-apis refused the edit",
        code=exc.code or UPSTREAM_UNAVAILABLE,
        retryable=exc.retryable,
        cause=exc.cause,
        pointer=exc.pointer,
        alternatives=alternatives,
    )


def _one_definite(answer: dict[str, Any], dataset: str) -> dict[str, Any]:
    parts = answer["parts"]
    if len(parts) != 1 or not isinstance(parts[0], Mapping) or parts[0].get("status") != "definite":
        raise EditNotAppliedError(
            f"the dataset {dataset} is not described as one definite part",
            code=DESCRIBE_NOT_DEFINITE,
        )
    return answer
