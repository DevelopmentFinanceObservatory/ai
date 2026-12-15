"""Reads a `/v2` dataset's stored definition from dfo-apis.

A route 4 answer names a part's dataset by id and states no definition. The
definition is dfo-apis' own record of the dataset, read from its route 6
(`GET /v2/datasets/{id}`) through the process's dfo-apis client
(`common.materialisation.records.record_lookup.record_lookup_client`), the one other
reads of dfo-apis by the process share.
"""

from __future__ import annotations

import logging
from typing import Any

from common.apis.errors import LiveApisError
from common.materialisation.records.record_lookup import record_lookup_client

logger = logging.getLogger(__name__)


async def read_dataset_definition(dataset_id: str) -> dict[str, Any] | None:
    """The definition dfo-apis stores for the `/v2` dataset `dataset_id`, which states
    `"identity_version": 2`.

    `None` when the process holds no dfo-apis client, or dfo-apis refused the read or
    answered outside the contract, each logged as a warning: the dataset then has no
    definition on record, as a resolve block with no identity has none.
    """
    client = record_lookup_client()
    if client is None:
        return None
    try:
        return await client.read_dataset_definition(dataset_id=dataset_id)
    except LiveApisError as exc:
        logger.warning("dfo-apis did not serve the definition of %s: %r", dataset_id, exc)
        return None
