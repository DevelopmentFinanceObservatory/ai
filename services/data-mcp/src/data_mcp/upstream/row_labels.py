"""The labels a version's own rows give their cells, read from its CSV file.

The CSV (`GET /v2/datasets/{id}/versions/{cv}/data?format=csv`) holds each row's cells and
their labels in `<column>_label` columns, which the canonical frame leaves out. Like
`nodes.py`, this module returns plain data and leaves every exception to propagate.
"""

from __future__ import annotations

import asyncio
import io
from collections.abc import Collection

import httpx2
import pyarrow as pa
import pyarrow.csv as pa_csv
from common.apis import versions
from common.materialisation.frame_ref import FrameRef
from common.service.call_limit import CallDeadline

from data_mcp.upstream.client import UpstreamClient
from data_mcp.upstream.holder import get_client


async def read_row_labels(
    version: FrameRef,
    *,
    columns: Collection[str],
    deadline: CallDeadline,
    client: UpstreamClient | None = None,
    storage: httpx2.AsyncBaseTransport | None = None,
) -> dict[tuple[str, str], str]:
    """The label the rows of `version` give each value of `columns`, by `(column, value)`.
    A column the file does not hold, or holds no labels for, gives none.

    Args:
        version: The dataset and version ids dfo-apis serves the rows under.
        columns: The columns to read.
        deadline: When the read must have ended.
        client: An explicit upstream client, for a test.
        storage: The transport of the signed storage URL's read, `None` for the network.

    Raises:
        UpstreamError: dfo-apis refused the call.
        versions.VersionUnread: The store did not serve the file.
        pyarrow.ArrowException: The file does not parse.
    """
    link = versions.file_link({}, "csv", dataset=version.spec_id, cv=version.content_version)
    data = await versions.fetch_file(
        client or get_client(), link, deadline=deadline, what="CSV file", storage=storage
    )
    return await asyncio.to_thread(_labels, data, columns)


def _labels(data: bytes, columns: Collection[str]) -> dict[tuple[str, str], str]:
    header = pa_csv.open_csv(io.BytesIO(data)).schema.names
    labelled = {name: f"{name}_label" for name in columns if {name, f"{name}_label"} <= {*header}}
    if not labelled:
        return {}
    read = [*labelled, *labelled.values()]
    table = pa_csv.read_csv(
        io.BytesIO(data),
        convert_options=pa_csv.ConvertOptions(
            include_columns=read, column_types=dict.fromkeys(read, pa.string())
        ),
    )
    return {
        (name, row[name]): row[label]
        for name, label in labelled.items()
        for row in table.select([name, label]).group_by([name, label]).aggregate([]).to_pylist()
        if row[label]
    }
