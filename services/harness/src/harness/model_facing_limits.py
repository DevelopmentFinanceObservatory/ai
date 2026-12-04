"""dfo-apis' four chart limits as the release presentation-mcp admitted at
startup states them (`presentation_mcp.assembler_holder.admitted_release`):
the series a line chart draws, the series one component draws, the rows a
table draws, and the periods one series draws.

`limits()` is the table Studio's `make_charts`, `/mcp`'s `chart`, a card's
drawn roles (`harness.card_unit`) and the plan digest's kept-rows check
(`harness.graph.plan_done`) read at call time. It is fixed for the life of the
process, like the tool schemas mounted with it.
"""

from __future__ import annotations

from presentation_mcp.assembler_holder import admitted_release
from presentation_mcp.platform_contract import ChartLimits


def limits() -> ChartLimits:
    """The chart limits of the admitted release.

    Raises `RuntimeError` naming the cause when no release is admitted, as
    when presentation-mcp did not mount."""
    return admitted_release().limits
