"""dfo-apis' four chart limits, as the release presentation-mcp admitted at startup states them.
They are fixed for the life of the process, like the tool schemas mounted with it.

A Studio tool text states a limit as one of the tokens below, which the agent replaces in each model
request.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from presentation_mcp.assembler.contract import ChartLimits
from presentation_mcp.assembler.holder import admitted_release, held_release

if TYPE_CHECKING:
    from google.genai import types

# A schema value that is a token alone becomes the number. A token inside a text becomes the number
# with thousands separators.
LINE_CHART_SERIES = "<limit:line_chart_series>"
SERIES_PER_COMPONENT = "<limit:series_per_component>"
TABLE_ROWS = "<limit:table_rows>"

TOKENS = (LINE_CHART_SERIES, SERIES_PER_COMPONENT, TABLE_ROWS)


def limits() -> ChartLimits:
    """Raises `RuntimeError` when no release is admitted, as when presentation-mcp did not mount."""
    return admitted_release().limits


def held_limits() -> ChartLimits | None:
    """None when no release is admitted."""
    release = held_release()
    return None if release is None else release.limits


def holds_token(node: Any) -> bool:
    if isinstance(node, str):
        return any(token in node for token in TOKENS)
    if isinstance(node, dict):
        return any(holds_token(value) for value in node.values())
    if isinstance(node, list):
        return any(holds_token(value) for value in node)
    return False


def state(declaration: types.FunctionDeclaration, limits: ChartLimits) -> types.FunctionDeclaration:
    return declaration.model_copy(
        update={
            "description": stated(declaration.description, limits),
            "parameters_json_schema": stated(declaration.parameters_json_schema, limits),
        }
    )


def stated(node: Any, limits: ChartLimits) -> Any:
    """A copy of `node` with each token replaced by its value in `limits`."""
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
