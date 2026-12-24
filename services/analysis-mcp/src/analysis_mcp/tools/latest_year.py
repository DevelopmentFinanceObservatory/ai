"""The `latest_year` tool's signature and docstring, its arguments and its result.

Two sides of a share, a comparison or a join that each count their own latest year can
count from different ones, or from one year for which no member has both. `latest_year`
sends the verbs of both sides and the verb that pairs them as one derived definition, so
one year is counted for all of them. `verbs.latest_year` runs the tool.
"""

from __future__ import annotations

from typing import Annotated, Any

from fastmcp.tools import ToolResult
from pydantic import BaseModel, ConfigDict, Field

LATEST_YEAR_VERSION = "1"

# The most verbs one call takes, as many as a compiled plan has operations.
MAX_CALLS = 24


class VerbCall(BaseModel):
    """One verb of the calculation: the `tool` and its `arguments`, a frame argument
    naming a frame by its pair, or the result of an earlier call as `{"call": index}`."""

    model_config = ConfigDict(extra="forbid")

    tool: str
    arguments: dict[str, Any]


class LatestYear(BaseModel):
    """What `latest_year` returns as `structuredContent`: the `period` every relative year
    of the calls counts from, `None` where the calculation states none, and the number of
    `rows` the last call gives on it."""

    model_config = ConfigDict(extra="forbid")

    period: str | None
    rows: int


LATEST_YEAR_OUTPUT_SCHEMA: dict[str, Any] = LatestYear.model_json_schema(mode="serialization")


async def latest_year(
    calls: Annotated[
        list[VerbCall],
        Field(
            min_length=1,
            max_length=MAX_CALLS,
            description=(
                "The verbs of the calculation, each after the ones it reads, the last one "
                "giving the result. A frame argument holds a {spec_id, content_version} "
                'pair, or {"call": index} for the result of an earlier call.'
            ),
        ),
    ],
) -> ToolResult:
    """Find the year several verbs count their relative years from when run as one calculation.

    The verbs are computed together, as one derived dataset, so both sides of a share,
    a comparison or a join count from one year. The frame is not returned.

    Args:
        calls: The verbs of the calculation.

    Returns:
        The latest `period`, and the number of `rows` the last verb gives on it. On
        refusal, a typed error with a machine-readable fix.
    """
    raise NotImplementedError(f"{__name__} is a signature; verbs.latest_year runs the tool")
