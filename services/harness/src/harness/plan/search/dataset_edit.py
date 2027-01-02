"""Applies a `/v2` answer's ready edit, or asks for a part's whole: route 5 stores the
dataset, route 4 describes it.

An available scope option a route 4 part lists and does not count on carries its
`edit` (`harness.plan.search.alternatives.ScopeAlternative.edit`), the route 5 body that
stores the part's dataset counted on that option. `ready_edit` reads it as a
`common.apis.edit.DatasetEdit`, and `edited_answer` posts that through the process's
dfo-apis client
(`common.materialisation.records.record_lookup.record_lookup_client`), then reads the
answer describing the dataset route 5 answered with (`{"base": id}`), which makes no
model call. The harness builds no identity, entry or group for the switch.

`described_answer` describes a stored dataset, with the definition route 6 stores for
it. `whole_answer` asks route 5 for the whole of a stored part on one axis (`{base,
whole}`), with no model call, and describes the whole it answers with; the response's
`whole` member states how that whole was taken (`DatasetWhole`).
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
from harness.plan.search.answer import spec_block_view
from harness.plan.search.dataset_definition import (
    APIS_UNAVAILABLE,
    DefinitionNotReadError,
    stored_definition,
)

logger = logging.getLogger(__name__)

# The code dfo-apis refuses an option it cannot apply with, and the one an option a
# part lists with no edit is refused under.
OPTION_UNAVAILABLE = "requested_option_unavailable"
# The code an edit fails under when no answer arrived from dfo-apis.
UPSTREAM_UNAVAILABLE = "upstream_unavailable"
# The code an edit fails under when its describe answers no definite part.
DESCRIBE_NOT_DEFINITE = "describe_not_definite"
# The code a whole fails under when route 5's response states no `whole` this release reads.
WHOLE_UNREAD = "whole_unread"


class EditNotAppliedError(Exception):
    """An edit dfo-apis did not apply or describe: `code` is its refusal's code
    (`requested_option_unavailable`, `conflicting_requested_options`, ...), else
    `APIS_UNAVAILABLE`, `UPSTREAM_UNAVAILABLE` or `DESCRIBE_NOT_DEFINITE`, and
    `retryable` whether the same edit can succeed later. `cause` narrows a refusal's
    code (`part_is_whole`), `pointer` names the member of the edit it refuses, and
    `alternatives` are the alternatives a 422 refusal offers in its place, each with its
    ready `edit`, as dfo-apis lists them. The planner reads its text and the alternatives'
    labels, so a `/v2` problem's are fenced (`_not_applied`)."""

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
    """`edit`, a ready edit a route 4 answer offers, as the `DatasetEdit` route 5 takes.

    Raises:
        EditNotAppliedError: If `edit` is not one (`response_invalid`): dfo-apis wrote
            it outside its own contract.
    """
    try:
        return DatasetEdit.model_validate(edit)
    except ValidationError as exc:
        raise EditNotAppliedError(
            f"the edit dfo-apis offers is outside its contract: {exc}", code=RESPONSE_INVALID
        ) from exc


async def edited_answer(edit: DatasetEdit) -> dict[str, Any]:
    """The route 4 answer describing the dataset `edit` stores: one `definite` part
    naming that dataset.

    Raises:
        EditNotAppliedError: If the process holds no dfo-apis client, dfo-apis refused the
            edit or the describe, or the describe answered no `definite` part.
    """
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
    """A stored dataset as dfo-apis describes it: the route 4 `answer`, one `definite`
    part, and the `definition` route 6 stores for the dataset, which the part's measure
    is read from (`harness.pipeline.prices.Parts.measure`); `None` where route 6
    refused it for a reason no later read mends."""

    answer: dict[str, Any]
    definition: dict[str, Any] | None


async def described_answer(
    dataset: str, *, definition: Mapping[str, Any] | None = None
) -> DescribedAnswer:
    """The stored dataset `dataset` described (`{"base": id}`), read with no model call:
    how a dataset a candidate names is counted, with the definition route 6 stores for
    it (`stored_definition`), read beside the describe. A caller already holding
    that definition passes it as `definition`, and route 6 is not read.

    Raises:
        EditNotAppliedError: If the process holds no dfo-apis client, dfo-apis refused
            the describe, or it answered no `definite` part, or route 6 did not serve
            the definition just now (`retryable`, with route 6's code).
    """
    if definition is not None:
        return DescribedAnswer(await _described(dataset), dict(definition))
    reading = asyncio.ensure_future(stored_definition(dataset))
    try:
        answer = await _described(dataset)
    except BaseException:
        reading.cancel()
        # The read's own failure is moot once the describe failed, so retrieve it unraised.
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
    """The route 4 answer describing the stored dataset `dataset`, one `definite` part.

    Raises:
        EditNotAppliedError: As `described_answer` does.
    """
    client = record_lookup_client()
    if client is None:
        raise EditNotAppliedError("no dfo-apis client is installed", code=APIS_UNAVAILABLE)
    try:
        answer = await client.describe_dataset(dataset_id=dataset)
    except LiveApisError as exc:
        raise _not_applied(exc) from exc
    return _one_definite(answer, dataset)


async def described_count(count: str, offered: Mapping[str, Any]) -> Mapping[str, Any]:
    """The block of `count`, another count a part offers: the route 4 part describing its
    dataset (`described_count_block`); `offered`, the block of the alternative naming it
    (`harness.plan.search.part_reads.count_block`), which states only its dataset and
    label, where dfo-apis describes none."""
    described = await described_count_block(count)
    return described if described is not None else offered


async def described_count_block(count: str) -> Mapping[str, Any] | None:
    """The block of `count`, another count a part offers: the route 4 part describing its
    dataset, as a block states it (`spec_block_view`); `None` where dfo-apis describes
    none. Its definition is the reader's to read (`harness.tools.fetch`)."""
    try:
        answer = await _described(count)
    except EditNotAppliedError as exc:
        logger.info("count %s not described: code=%s: %s", count, exc.code, exc)
        return None
    part = answer["parts"][0]
    return spec_block_view(part)


class WholeAnswer(NamedTuple):
    """The whole route 5 minted for a part: the route 4 `answer` describing it, one
    `definite` part, and how it was taken (`whole`)."""

    answer: dict[str, Any]
    whole: DatasetWhole


async def whole_answer(base: str, whole: Mapping[str, Any]) -> WholeAnswer:
    """The whole of the stored dataset `base` that route 5 mints for `whole`
    (`{axis}`, or `{axis, option}` as a refusal's alternative names it), posted as it
    is, and the route 4 answer describing it.

    Raises:
        EditNotAppliedError: If the process holds no dfo-apis client, dfo-apis refused
            the whole (its code, `cause` and `alternatives` kept) or the describe,
            its response states no readable `whole`, or the describe answered no
            `definite` part.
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
    """`exc`, dfo-apis refusing an edit or its describe, as `EditNotAppliedError`,
    with the text of a `/v2` problem, the one that states an `action`, fenced
    (`common.mcp.refusal.fenced_detail`, `fenced_alternatives`)."""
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
    """`answer`, the describe of `dataset`, when it is one `definite` part.

    Raises:
        EditNotAppliedError: `DESCRIBE_NOT_DEFINITE` for any other answer.
    """
    parts = answer["parts"]
    if len(parts) != 1 or not isinstance(parts[0], Mapping) or parts[0].get("status") != "definite":
        raise EditNotAppliedError(
            f"the dataset {dataset} is not described as one definite part",
            code=DESCRIBE_NOT_DEFINITE,
        )
    return answer
