"""What a verb's result frame holds, as `common.next_moves.FrameFacts`.

`output_shape(summary)` reads a call's `VerbSummary`: the result frame's reference, its
row count and the move facts dfo-apis states over it (`VerbSummary.move_facts`), so
`common.next_moves.valid_moves` names the moves that frame admits. The engine reads
those facts over the result as the next call reads it, so a summary that states none,
for a result past the engine's facts cap or budget, admits only the moves its rows
allow.
"""

from __future__ import annotations

from common.materialisation import FrameRef
from common.next_moves import FrameFacts

from analysis_mcp.summary import VerbSummary


def output_shape(summary: VerbSummary) -> FrameFacts:
    """The facts of `summary`'s result frame that `valid_moves` reads."""
    return FrameFacts(
        frame_ref=FrameRef(spec_id=summary.spec_id, content_version=summary.content_version),
        rows=summary.rows,
        move_facts=summary.move_facts,
    )
