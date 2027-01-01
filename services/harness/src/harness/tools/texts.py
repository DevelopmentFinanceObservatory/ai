"""Model-facing wording the orchestrator's tools share."""

from __future__ import annotations

from harness.cards.charts.limits import LINE_CHART_SERIES, SERIES_PER_COMPONENT, TABLE_ROWS

# `Chart.select_json`'s description for `gemini-4-hydrogen`.
HYDROGEN_SELECT_JSON_DESCRIPTION = (
    "a JSON object binding the frame's view to the series to draw. Each key is a "
    "dimension the view lists, and its value one value the view lists for it, or "
    'on one dimension a list of them: {"observationAbout": ["country/GHA", '
    '"country/TGO"]}, {"financingRecipient": "country/MWI"}. Bind every dimension '
    "the view lists with more than one value to one value, except the one dimension "
    "the chart compares, which you leave unbound (one series per value) or list. "
    "{} is accepted only when the view lists a single dimension with more than one "
    "value. A refusal names the dimensions still to bind: send the select again "
    "with each bound to a value the view lists. A line_chart "
    f"draws at most {LINE_CHART_SERIES} series, and a bar_chart or a table at "
    f"most {SERIES_PER_COMPONENT}, a table fewer when its rows over the periods "
    f"it covers would pass {TABLE_ROWS}. When the compared dimension holds "
    "more than that, leave it unbound: the chart is cut for display to the largest "
    "at one period, or on a frame computed from one ranking to the first of that "
    "ranking, and its title says how many and when. A cut chart shows; it "
    "does not answer which are largest, which needs a ranking calculated. Do not "
    "list a subset you chose to stand in for the largest. A chart with "
    "latest_periods, or over a frame whose view says rolling, is not cut: list its "
    "members from a ranking you asked for, at most as many as the chart draws."
)

# Descriptions for `gemini-4-hydrogen` by dotted path, replacing each tool's.
HYDROGEN_PARAM_DESCRIPTIONS: dict[str, dict[str, str]] = {
    "make_charts": {"charts.select_json": HYDROGEN_SELECT_JSON_DESCRIPTION},
}


ANSWER_NOW = "Answer with what you have, and say plainly what you could not do."

# For a `plan` call past its budget, since the next turn has the whole budget.
ASK_AGAIN = "Tell the user that it can be tried again by asking."


LEFT_OUT = {"partial": "partly reported", "projected": "projected"}


# The `next_step` for a part Search found no data for or could not support, by cause.
NEXT_STEP_UNRESOLVED_ENTITY = (
    "Search this measure again without the place or group it could not use, or with the "
    "nearest place or group the data holds."
)
NEXT_STEP_UNBOUND_QUALIFIER = (
    "Search this measure again without the phrases in `unbound_qualifiers`."
)
NEXT_STEP_YEAR_UNAVAILABLE = (
    "Search this part again for the years its year_unavailable departure says the data covers."
)
NEXT_STEPS = {
    "entity_not_resolved": NEXT_STEP_UNRESOLVED_ENTITY,
    "qualifier_not_bound": NEXT_STEP_UNBOUND_QUALIFIER,
}
