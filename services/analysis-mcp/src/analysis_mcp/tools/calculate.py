"""The `calculate` tool's signature and docstring, and its arguments.

Two sides of a comparison that each count their latest year can count from different ones. One
derived definition for both sides and the verb that pairs them counts one year for all.
"""

from __future__ import annotations

from typing import Annotated, Any

from fastmcp.tools import ToolResult
from pydantic import BaseModel, ConfigDict, Field

CALCULATE_VERSION = "1"

# As many as a compiled plan has operations.
MAX_CALLS = 24


class VerbCall(BaseModel):
    """One verb of the calculation: the `tool` and its `arguments`, a frame argument
    naming a frame by its pair, or the result of an earlier call as `{"call": index}`."""

    model_config = ConfigDict(extra="forbid")

    tool: str
    arguments: dict[str, Any]


async def calculate(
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
    """Run several verbs as one calculation and return the frame of the last one.

    The verbs are computed together, as one derived dataset, so both sides of a share,
    a comparison or a join count their relative years from one latest year.

    Args:
        calls: The verbs of the calculation.

    Returns:
        The result the last verb gives. On refusal, a typed error with a
        machine-readable fix.
    """
    raise NotImplementedError(f"{__name__} is a signature; verbs.calculate runs the tool")
