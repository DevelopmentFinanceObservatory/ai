"""dfo-apis' four chart limits as the release presentation-mcp admitted at
startup states them (`presentation_mcp.assembler.holder.admitted_release`):
the series a line chart draws, the series one component draws, the rows a
table draws, and the periods one series draws.

`limits()` is the table Studio's `make_charts`, `/mcp`'s `chart`, a card's
drawn roles (`harness.cards.units`) and the plan digest's kept-rows check
(`harness.graph.nodes.plan_done`) read at call time. It is fixed for the life of the
process, like the tool schemas mounted with it.

A Studio tool text states a limit as one of the tokens below. Studio's agent
declares each tool with the tokens in place
(`harness.agents.orchestrator.declarations.unstated_declaration`), and its
prepare hook (`harness.agents.orchestrator.agent._stated_definition`) writes the
admitted values into each model request with `stated`.
`harness.agents.orchestrator.declarations.tool_declaration` is the eager form,
ending with `state`, for a caller that holds an admitted release.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from presentation_mcp.assembler.contract import ChartLimits
from presentation_mcp.assembler.holder import admitted_release, held_release

if TYPE_CHECKING:
    from google.genai import types

# The series a line chart draws, the series one component draws, and the rows
# a table draws, as a Studio tool text states them. A schema value that is a
# token alone, such as `Chart.state_values_for`'s `maxItems`, becomes the
# number; a token inside a text becomes the number with thousands separators.
LINE_CHART_SERIES = "<limit:line_chart_series>"
SERIES_PER_COMPONENT = "<limit:series_per_component>"
TABLE_ROWS = "<limit:table_rows>"

TOKENS = (LINE_CHART_SERIES, SERIES_PER_COMPONENT, TABLE_ROWS)


def limits() -> ChartLimits:
    """The chart limits of the admitted release.

    Raises `RuntimeError` naming the cause when no release is admitted, as
    when presentation-mcp did not mount."""
    return admitted_release().limits


def held_limits() -> ChartLimits | None:
    """The chart limits of the admitted release, or `None` when none is
    admitted."""
    release = held_release()
    return None if release is None else release.limits


def holds_token(node: Any) -> bool:
    """Whether `node`, a text or a JSON value, holds one of the tokens."""
    if isinstance(node, str):
        return any(token in node for token in TOKENS)
    if isinstance(node, dict):
        return any(holds_token(value) for value in node.values())
    if isinstance(node, list):
        return any(holds_token(value) for value in node)
    return False


def state(declaration: types.FunctionDeclaration, limits: ChartLimits) -> types.FunctionDeclaration:
    """`declaration` with each token in its description and its parameters'
    schema replaced by the value `limits` holds for it."""
    return declaration.model_copy(
        update={
            "description": stated(declaration.description, limits),
            "parameters_json_schema": stated(declaration.parameters_json_schema, limits),
        }
    )


def stated(node: Any, limits: ChartLimits) -> Any:
    """A copy of `node`, a text or a JSON value, with each token replaced by
    the value `limits` holds for it, keys in their order."""
    return _stated(
        node,
        {
            LINE_CHART_SERIES: limits.line_chart_series,
            SERIES_PER_COMPONENT: limits.series_per_component,
            TABLE_ROWS: limits.table_rows,
        },
    )


def _stated(node: Any, values: dict[str, int]) -> Any:
    if isinstance(node, str):
        if node in values:
            return values[node]
        for token, value in values.items():
            node = node.replace(token, f"{value:,}")
        return node
    if isinstance(node, dict):
        return {key: _stated(value, values) for key, value in node.items()}
    if isinstance(node, list):
        return [_stated(value, values) for value in node]
    return node
