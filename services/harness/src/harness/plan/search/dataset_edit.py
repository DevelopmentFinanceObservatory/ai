"""Applies a `/v2` answer's ready edit: route 5 stores the dataset, route 4 describes it.

An available scope option a route 4 part lists and does not count on carries its
`edit` (`harness.plan.search.alternatives.ScopeAlternative.edit`), the route 5 body that
stores the part's dataset counted on that option. `edited_answer` posts it unchanged
through the process's dfo-apis client
(`common.materialisation.records.record_lookup.record_lookup_client`), then reads the
answer describing the dataset route 5 answered with (`{"base": id}`), which makes no
model call. The harness builds no identity, entry or group for the switch.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from common.apis.errors import LiveApisError
from common.materialisation.records.record_lookup import record_lookup_client

logger = logging.getLogger(__name__)

# The code dfo-apis refuses an option it cannot apply with, and the one an option a
# part lists with no edit is refused under.
OPTION_UNAVAILABLE = "requested_option_unavailable"
# The code an edit fails under when the process holds no dfo-apis client.
APIS_UNAVAILABLE = "apis_unavailable"
# The code an edit fails under when no answer arrived from dfo-apis.
UPSTREAM_UNAVAILABLE = "upstream_unavailable"
# The code an edit fails under when its describe answers no definite part.
DESCRIBE_NOT_DEFINITE = "describe_not_definite"


class EditNotAppliedError(Exception):
    """An edit dfo-apis did not apply or describe: `code` is its refusal's code
    (`requested_option_unavailable`, `conflicting_requested_options`, ...), else
    `APIS_UNAVAILABLE`, `UPSTREAM_UNAVAILABLE` or `DESCRIBE_NOT_DEFINITE`, and `retryable` whether the same
    edit can succeed later."""

    def __init__(self, detail: str, *, code: str, retryable: bool = False) -> None:
        super().__init__(detail)
        self.code = code
        self.retryable = retryable


async def edited_answer(edit: Mapping[str, Any]) -> dict[str, Any]:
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
        logger.info("dfo-apis did not apply the edit: %r", exc)
        raise EditNotAppliedError(
            exc.detail or "dfo-apis refused the edit",
            code=exc.code or UPSTREAM_UNAVAILABLE,
            retryable=exc.retryable,
        ) from exc
    parts = answer["parts"]
    if len(parts) != 1 or not isinstance(parts[0], Mapping) or parts[0].get("status") != "definite":
        raise EditNotAppliedError(
            f"the dataset {dataset['id']} is not described as one definite part",
            code=DESCRIBE_NOT_DEFINITE,
        )
    return answer
