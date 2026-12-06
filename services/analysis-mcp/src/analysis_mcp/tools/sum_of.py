"""The signature and docstring of the `sum_of` tool. `verbs.sum_of` registers them
and computes each call on dfo-apis' analysis runner, so this body never runs."""

from __future__ import annotations

from typing import Annotated

from fastmcp.tools import ToolResult
from pydantic import Field

from analysis_mcp.opspec.types import FrameRefArgument
from analysis_mcp.tools.params import (
    LeftEntity,
    LeftFrameRef,
    LeftUnit,
    PairOn,
    RightEntity,
    RightUnit,
)


async def sum_of(
    frame_ref: LeftFrameRef,
    right_frame_ref: Annotated[
        FrameRefArgument | None,
        Field(
            default=None,
            description=(
                "The right side's frame_ref pair. Omit to add two slices of the same "
                "frame_ref, narrowed by left_entity/right_entity instead. "
                "A bare spec_id also works: the server fetches the data itself."
            ),
        ),
    ] = None,
    left_entity: LeftEntity = None,
    right_entity: RightEntity = None,
    left_unit: LeftUnit = None,
    right_unit: RightUnit = None,
    on: PairOn = None,
) -> ToolResult:
    """Add two slices, period by period, over the periods both report.

    With `on`, the result holds one series per paired member; without it,
    each side is `frame_ref` (or `right_frame_ref`) narrowed by an `entity`
    binding down to one row per `time_period`, and the result is one series.
    A period only one side reports is left out of the result; the digest
    names those periods and each side's coverage. Periods with no
    overlap refuse (`comparison_periods_disjoint`), and the two sides must
    resolve to the same unit (`cross_frame_unit_mismatch`,
    `cross_frame_unit_unbound`). Differing provenance or measurement method
    is a warning, and the result leaves that facet unbound. A member one
    side lacks is left out and named, and a pairing in which no member
    matches refuses (`sum_of_no_key_matched`). Use `compare` for the
    difference between two slices.

    Args:
        frame_ref: The left side's frame_ref.
        right_frame_ref: The right side's frame_ref; omit for two slices of frame_ref.
        left_entity: Narrows the left side.
        right_entity: Narrows the right side.
        left_unit: Pins the left side's unit.
        right_unit: Pins the right side's unit.
        on: Pairs the sides member by member.

    Returns:
        A digest: each summed period's two values and sum, under each
        member's key with `on`, the summed span, each side's coverage and the
        periods left out, and the result's {spec_id, content_version} pair
        and identity fields. On refusal, a typed error with a machine-readable
        fix.
    """
    raise NotImplementedError(f"{__name__} is a signature; verbs.sum_of runs the tool")
