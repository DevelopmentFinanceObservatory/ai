"""dfo-apis' four chart limits as this harness states them, keyed as dfo-apis
names them: the series a line chart draws (the catalogue's `maxItems` on a
line chart's select array), the series one component draws, the rows a table
draws, and the periods one series draws (dfo-data-tools' `assembler/limits.py`).

`LIMITS` is the table Studio's `make_charts` and `/mcp`'s `chart` pass to
`harness.chart_intent.decide_with_reads`, which counts each chart against it
before the write. Once the harness reads the table dfo-apis' release document
states, the adapters pass that table instead, and this module serves only the
text the models read: Studio's tool text, the most values `Chart.state_values_for`
takes, and `/mcp`'s recipe caps.
"""

from __future__ import annotations

from harness.chart_binding import ChartLimits

MAX_LINE_CHART_SERIES = 8
MAX_SERIES_PER_COMPONENT = 24
MAX_TABLE_ROWS = 2_000
MAX_POINTS_PER_SERIES = 500

LIMITS = ChartLimits.from_mapping(
    {
        "MAX_LINE_CHART_SERIES": MAX_LINE_CHART_SERIES,
        "MAX_SERIES_PER_COMPONENT": MAX_SERIES_PER_COMPONENT,
        "MAX_TABLE_ROWS": MAX_TABLE_ROWS,
        "MAX_POINTS_PER_SERIES": MAX_POINTS_PER_SERIES,
    }
)
