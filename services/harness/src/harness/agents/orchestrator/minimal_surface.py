"""The minimal orchestrator tool texts, cut to a fixed rule.

Each tool description is one sentence of at most 30 tokens, counted as
characters over four, and each parameter description at most 12 tokens, or
about 20 where it states a rule the answer depends on (`MINIMAL_RULE_PATHS`).
`MINIMAL_FULL_PATHS` keeps the full text of make_charts' chart type, title and
select, the select as `harness.tools.texts.HYDROGEN_PARAM_DESCRIPTIONS` words
it. Names, types, enums, required fields and structure stay as
`harness.agents.orchestrator.declarations.tool_declaration` builds them.

`MINIMAL_PARAM_DESCRIPTIONS` keys each tool's parameters by dotted path, where
a nested field is reached through the list or model its parent holds
(`parts.entities.role`). Where the schema describes one path twice, as a
property and as the docstring of the model it holds, the one text replaces
both. `ask_user` and `get_skill` take theirs from `harness.plan.texts`, which
states them for every agent that offers those tools.
"""

from __future__ import annotations

from harness.plan.texts import (
    ASK_USER_DESCRIPTION,
    ASK_USER_NAME,
    ASK_USER_PARAM_DESCRIPTIONS,
    GET_SKILL_DESCRIPTION,
    GET_SKILL_NAME,
    GET_SKILL_PARAM_DESCRIPTIONS,
)

MINIMAL_TOOL_DESCRIPTIONS: dict[str, str] = {
    "search": "Search DFO's data per measure asked; returns spec_ids or candidates.",
    "fetch": "Retrieve the data behind a spec_id a search returned, as frames to chart.",
    "make_charts": (
        "Draw charts on the user's canvas from frames a fetch or plan returned, "
        "with the figures to state."
    ),
    ASK_USER_NAME: ASK_USER_DESCRIPTION,
    "plan": (
        "Hand a question whose answer needs a calculation to the planner; "
        "the user approves the plan before it runs."
    ),
    GET_SKILL_NAME: GET_SKILL_DESCRIPTION,
    "explain_dfo": "Describe what DFO is and what this assistant can do, with DFO's catalogue counts.",
    "sources": (
        "List the datasets DFO holds by publisher, or document one. "
        "A name it lacks may still be held."
    ),
    "recall": (
        "Read back in full an earlier turn's plan records or search readings, "
        "or the conversation's canvas cards."
    ),
    "remove_cards": (
        "Take cards off the user's canvas; pinned cards stay and come back as kept_pinned."
    ),
}

# The parameter texts that state a rule the answer depends on, allowed about
# 20 tokens (80 characters) where the rest hold 12.
MINIMAL_RULE_PATHS: dict[str, frozenset[str]] = {
    "search": frozenset(
        {
            "parts.entities.role",
            "parts.variable",
            "parts.time",
            "parts.open_roles",
        }
    ),
    "plan": frozenset({"asks", "asks.by", "asks.over", "asks.across_years", "left_out"}),
}

MINIMAL_PARAM_DESCRIPTIONS: dict[str, dict[str, str]] = {
    "search": {
        "parts": "One measured variable the question asks for.",
        "parts.variable": "As spoken; 'ODA by sector' for a breakdown; a future year goes in time.",
        "parts.entities": "Places or parties, each with its role as spoken.",
        "parts.entities.text": "The entity as spoken, e.g. 'France'.",
        "parts.entities.role": "Flow side: 'from' donor, 'to' recipient; 'creditor', 'debtor' for debt.",
        "parts.entities.members": "True to ask for each member of a set of places.",
        "parts.entities.name": "Full name when text is ambiguous; not with dcid.",
        "parts.entities.dcid": "Candidate dcid from a refusal; not with name.",
        "parts.time": "'YYYY', 'YYYY to YYYY', 'since YYYY', 'between YYYY and the latest' or 'latest'.",
        "parts.unit": "Unit or price basis the user stated, if any.",
        "parts.open_roles": "Side to list by member, e.g. ['creditor']; none for a total or a named side.",
        "parts.sources": "Publishers or datasets the user named.",
        "parts.sources.text": "The source as the user said it, e.g. 'IDS'.",
        "parts.sources.ref": "Chosen candidate's ref from source_ambiguous.",
        "parts.sources.exclude": "True when the user asks to leave it out.",
        "parts.source_code": "Indicator code, e.g. 'DT.TDS.DEGG.CD'.",
        "parts.separate": "True on each part of a comparison.",
    },
    "fetch": {
        "edit": "Reads a copy with other places, years or facets.",
        "edit.set": "Replaces named roles and facets; keeps the rest.",
        "edit.set.roles": 'Node ids, e.g. {"recipient": ["country/GHA"]}.',
        "edit.set.window": 'The years, e.g. {"kind": "range", "from": 2015}.',
        "edit.set.open_roles": "Roles listed member by member.",
        "edit.set.window.include": "Held-back years: partial, projected.",
        "edit.set.facets": 'Axis -> node id, e.g. {"provenance": "..."}.',
        "edit.set.facets.provenance": "Source node.",
        "edit.set.facets.measurement_method": "Method node.",
        "edit.set.facets.unit": "Unit node.",
        "edit.clear": "Paths to unstate, e.g. roles.provider.",
        "breakdown": "One code axis to total by, at one level.",
        "breakdown.code_system": 'Code system, e.g. "crsPurpose".',
        "breakdown.level": "Hierarchy depth; 0 is the top level.",
    },
    "make_charts": {
        "charts": "One chart from a fetched or planned frame.",
        "charts.frame": "Id of a frame returned this turn.",
        "charts.latest_periods": "Show the N latest periods, e.g. 5.",
        "charts.period": "The one period to draw, e.g. 2019.",
        "charts.order": "Only an order the user asked for.",
        "charts.state_values_for": "Series the user asked to be told a value of.",
        "charts.state_span": "True to return first and last values.",
        "charts.state_period": "One earlier period to return values at.",
    },
    ASK_USER_NAME: ASK_USER_PARAM_DESCRIPTIONS,
    "plan": {
        "asks": "One output the user asked for; every open side search goes in its by or over.",
        "asks.text": "The output in the user's terms, one line.",
        "asks.by": "Listed one by one; 'country' where no flow; [] for a total; not in over.",
        "asks.over": "Parties totalled across, e.g. ['donor']; a share's whole totals its open side.",
        "asks.across_years": "True for one figure across years the user named; false per year or for a change.",
        "left_out": "Each part of the user's question no ask covers, as with no data; else [].",
        "left_out.text": "The part in the user's words, one line.",
        "left_out.why": "Why, as a short clause the user reads.",
        "left_out.search": "Variable a search sent for it, as sent.",
    },
    "sources": {
        "ref": "A catalogue ref; unset for the catalogue.",
    },
    GET_SKILL_NAME: GET_SKILL_PARAM_DESCRIPTIONS,
}

# The parameter paths whose full text the minimal surface keeps
# (`harness.agents.orchestrator.declarations`): chart types, the no-period
# title rule and the select's binding rules and series caps.
MINIMAL_FULL_PATHS: dict[str, frozenset[str]] = {
    "make_charts": frozenset({"charts.type", "charts.title", "charts.select_json"}),
}

__all__ = [
    "MINIMAL_FULL_PATHS",
    "MINIMAL_PARAM_DESCRIPTIONS",
    "MINIMAL_RULE_PATHS",
    "MINIMAL_TOOL_DESCRIPTIONS",
]
