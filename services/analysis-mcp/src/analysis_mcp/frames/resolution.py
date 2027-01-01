"""The `content_version` a stored frame is verified against, and the marker a derived result has.
Importing this module registers the store's deriver.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from common.materialisation.content_version import register_content_version_deriver
from dfo_frame_grammar.content_version import frame_sha256, mint_content_version

from analysis_mcp.frames.trace import Trace

if TYPE_CHECKING:
    from common.materialisation.trace import StoredFrameTrace
    from dfo_frame_grammar import Frame


def derive_frame_content_version(*, frame: Frame) -> str:
    """A hash of the frame's canonical bytes alone, so one frame has one token whatever lineage
    produced it. For a chained result it is not `Trace.content_version`, which is of the
    toolkit's `ocv_` family.
    """
    return mint_content_version(frame_sha256=frame_sha256(frame))


def _derive_content_version_for_store(frame: Frame) -> str:
    """The registry calls a deriver with a positional `frame`."""
    return derive_frame_content_version(frame=frame)


register_content_version_deriver(_derive_content_version_for_store)


@dataclass(frozen=True, kw_only=True)
class DerivedMarker:
    """Which of a derived result's inherited fields no longer mean what they meant on the input.

    `dimensionless` marks a value that is a ratio already, which `quotient_of` refuses as a side.
    `inherited_stat_var` is for a human reading the trace.

    `ordinal` marks a rank position as the `value`, which `share_of`, `quotient_of`, a relative
    `growth` and `rank` refuse. Flags merge by OR, so a growth over a rank output has it too. That
    over-claims, since a difference of positions is a count of places, but nothing downstream of a
    rank position is a ratio-scale quantity.
    """

    dimensionless: bool = False
    inherited_stat_var: bool = False
    ordinal: bool = False
    reason: str = ""


def read_derived_marker(trace: StoredFrameTrace) -> DerivedMarker | None:
    """`None` for a raw `get_data` frame and for a result with no marker. Unknown keys are ignored,
    so a stored trace with any other flag still resolves.
    """
    if not isinstance(trace, Trace):
        return None
    raw = trace.applied_policy.detail.get("derived")
    if raw is None:
        return None
    return DerivedMarker(
        dimensionless=bool(raw.get("dimensionless", False)),
        inherited_stat_var=bool(raw.get("inherited_stat_var", False)),
        ordinal=bool(raw.get("ordinal", False)),
        reason=str(raw.get("reason", "")),
    )
