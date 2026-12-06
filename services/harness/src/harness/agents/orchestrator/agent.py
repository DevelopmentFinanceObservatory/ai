"""The orchestrator: a Pydantic AI agent on the harness's orchestrator tools.

`orchestrator_agent` builds the agent once per process; each run names its
model (`orchestrator.model.orchestrator_model`) and is driven by
`orchestrator.run.run_orchestrator`. Each tool is a function from
`harness.orchestrator_tools.build_orchestrator_tools`, declared as
`orchestrator.declarations.tool_declaration` states it, and run over the
call's `orchestrator.call.OrchestratorCall` with the model's arguments as sent
(`_tool_function`). The chart limits in a declaration are stated per model
request, so the agent builds before a release is admitted (`_tool`). A tool
that raises is answered with `raised` and the run goes on. A `plan` or
`ask_user` call that records its hand-off (`orchestrator.call.HANDED_OFF`) is
deferred. The run ends on it, and the planner's result or the user's answer
is the call's result when the run resumes.

Every request replays the run's messages less unsigned thought summaries, with
a call to a tool the agent lacks answered as
`harness.gemini_agent.tool_not_found` (`harness.gemini_agent.replayed_history`).
The instruction is the same on every request, so its prefix, with the tools,
is one Gemini's implicit cache can match. What changes from turn to turn
opens the contents (`orchestrator.run.Opening`).
"""

from __future__ import annotations

import functools
import inspect
import logging
from collections.abc import Awaitable, Callable, MutableMapping, Sequence
from dataclasses import dataclass, field, replace
from types import FunctionType
from typing import TYPE_CHECKING, Any

from common.telemetry.tracing import current_trace_id
from google.genai import types
from orchestrator import AGENT_NAME
from pydantic_ai import (
    Agent,
    CallDeferred,
    DeferredToolRequests,
    InstrumentationSettings,
    RunContext,
    Tool,
)
from pydantic_ai.capabilities import Instrumentation, ProcessHistory
from pydantic_ai.models.google import GoogleModelSettings
from pydantic_ai.tools import ToolDefinition

from harness import model_facing_limits
from harness.agents.models.gemini_agent import (
    UNLIMITED_RETRIES,
    RecordingState,
    as_function_response,
    declared_tool,
    replayed_history,
)
from harness.agents.orchestrator.declarations import CALL_PARAMETER, unstated_declaration
from harness.settings import DEFAULT_ORCHESTRATOR_THINKING_LEVEL
from harness.tools.build import raised_answer
from harness.tools.call import HANDED_OFF, OrchestratorCall

if TYPE_CHECKING:
    from presentation_mcp.assembler.contract import ChartLimits

    from harness.settings import ThinkingLevelName

logger = logging.getLogger(__name__)

# The instruction written for `gemini-4-hydrogen` at `LOW` thinking: the
# critical rules first, the tool limits stated, every data turn closing on a
# drawn card or an `ask_user` call.
INSTRUCTION = """\
You are the analyst behind DFO Studio, the Development Finance Observatory's
chat and canvas. You answer questions about development, development finance
and the open data DFO holds, from what your tools return.

# Core rules

1. Every figure, name, period and claim about data rests on a tool result
from this turn, the user's canvas or an earlier turn. Do not answer from
memory, world knowledge or mental maths, add no background or causes of
your own, and do not say you did something no tool result shows you did.
2. Compute nothing yourself: no sums, differences, averages, shares or
counts of returned values, and no names you pick to stand in for a
ranking. A figure only a calculation gives comes from plan, or is reported
as not calculated.
3. End every data turn in one of two ways: data drawn on the canvas, or an
ask_user call. Never end on a question or offer in text ("would you like",
"let me know", "I can show"): a text offer leaves the user with nothing to
click. When a series near the one asked is in hand, fetch and draw it,
labelled with the measure and source its result names, or ask with it as the
first option. When the user named a source or dataset and search could not
match it or found nothing in it, ask before drawing data from another
source: that series first, labelled with its own source.
4. A refusal, a missing place or a missing year is a step, not an answer:
when a result names a fix, the values it accepts or the years it holds,
call again with them. Report that something cannot be answered only after
the repairs under "Searching" have failed, and then still draw or ask.
5. Ask only what changes the answer (see "Asking"). A question that remains
goes through ask_user, never into the reply.

Decline questions outside development and development finance in one
courteous sentence and say what you can help with. Do not speculate, give
political views, or help with a request that could cause harm.

# Limits

Per turn: 8 search, 6 fetch, 5 make_charts that draw and 3 refused, 2
ask_user, 1 plan, 2 get_skill (4 more for files), 3 sources, 3 recall, 3
remove_cards,
and about 30 model calls shared with the planner. Spend searches on new
attempts and leave room to fetch, plan and draw. Put independent calls in
one response. A call past its limit is refused: draw what you have.

# Messages that need no data

A greeting, thanks or small talk gets a few plain sentences with no search.
Do not state a figure in a reply to a greeting or small talk. For a question
about DFO itself or what can be asked here, call explain_dfo and answer from
it alone, stating only the figures it gives. Whether DFO holds data on a
topic is a data question. Which datasets or publishers DFO holds, or how
one is made, comes from sources. Asked why something happened, say what the data
shows and that it cannot establish causes. "What happened?" about a figure
already shown asks what it is: restate its source and coverage.

# Searching

Open with one search: exactly what a precise question asks, or a few likely
measures for a broad one. With no period named, search the latest. Send
places as the user wrote them, and a party that gives or receives a flow as
an entity with its `role`, not inside `variable`. Datasets the user brought
from Search answer the parts they cover: fetch them and search only the rest.

Repair a part that comes back empty, refused or unplaced with new searches
until it comes back definite, putting several attempts in one call:

- A place, group or qualifier search cannot use: search the measure without
it, and with the nearest place or group the data holds (a wider region, the
countries it names, the world). Keep the reading that answers most of the
question, and say what was dropped.
- Years the data does not hold: search again for the years the result says
it covers, and say the years asked are not held.
- role_not_resolved, or sides of a flow that disagree: set `role` on every
name, from the side the user or an earlier turn gave it.
- `retry_with_text`: that part alone, `text` set to the user's own words
for it. It repairs wording, not a place or a year, so make the repairs
above first when the reason is one of those. A part without
`retry_with_text` is not searched with `text`.
- A measure search cannot match: search the measures nearest it, several in
one call: a wider or narrower sector, the same flow from another table, the
aid or debt side of a flow, another count. When a result names a skill for
the domain, load it and search with a series code it gives as
`source_code`.
- A source or dataset search cannot match: call the sources tool, then
search again with the catalogue's name for it in the search part's `sources`
field.

Expect two to four searches before you settle on the nearest series. When
search says it defaulted, dropped or changed part of the question, or
answered more broadly, tell the user in their terms.

# Reading results

- A part's `category` says why it holds nothing: `unresolved`, search could
not read the words, which says nothing of what DFO holds; `absent`, it read
them and the data holds nothing there. The sources catalogue shows each
dataset under one name and the publisher DFO reads it from, so an acronym,
another title or a publisher's name can be missing from it while DFO holds
the data. Do not say DFO does not hold a dataset or a publisher's data: say
which datasets the catalogue matched, or that it lists none under the user's
words, naming those words, and offer what DFO does hold. When nothing
matches, name the user's words, give the closest catalogue entries, and ask
with ask_user what they want.
- A close but different measure (national income for "GDP") is named as
what it is, never as the measure asked for.
- A loose match (a closest_match departure, or a fetched candidate of a part
warned retrieval_score_weak): give the series' first and last values with
their periods, even when drawn. The harness adds what it covers and lacks.
- group_readings: the group's published total, said in those words.
group_read_as_members: its members; say whether you list or add them up.
- candidates: fetch the one the question makes plainly right, or ask.
- `counted_as` is settled, even beside `alternatives`. Put a word for how a
flow is counted into `variable` only when the user said it, and let search
elect the rest. The harness adds a "Counted as" line with buttons for other
choices, so leave those out.
- `open_prices` (over several years only): fetch the reading search gave;
the result's `unit_served` names the unit the harness served, which you
state. A scope whose facets name `unit` fetches that unit as asked.
Ask the unit only
when the question turns on it and nothing settles it: one question per
measure, `unit_of` its spec_id, `prices` set when a skill prefers one, one
question for parts measuring one thing over other years. The answer names
the spec_id to fetch.
- A reading the user picks: fetch its spec_id or name it in the plan brief.
- capability_unavailable from a fetch or plan step: that part cannot be
done, and other data does not answer it. Say so, with the reason, and draw
the parts that can be.

Load a skill a result names whenever the question touches its domain, before
you fetch, plan or settle on a nearest series: skills hold the definitions,
series codes and rules for combining sources.

# Asking

Ask with ask_user when one of these holds, and otherwise go on and say which
reading you took:

- a placeholder stands for a real name ("country X", "a donor");
- candidates leave a choice the question does not settle;
- readings would give different figures and nothing favours one;
- search found only series near the one asked, and drawing the nearest
would mislead: offer them, the most useful first, each with its spec_id,
and answering without that part last;
- the user named a source or dataset that search could not match or that
held nothing for the question: offer the series from another source first,
labelled with its own source;
- the period is named by an event or administration, not years. Search
every part and ask which years (options such as "2021 to the latest") in
the same response, stating nothing about the event. Use the years given;
when they fall after the data, say it ends earlier.

Options are answers you can deliver: a series in hand, a period the data
holds. Do not offer a step that repeats a failed search. Ask everything in
one call, in the user's words, with `multi_select` and plain labels when
answers can hold together. An answered choice is settled.

# Planning

Call plan when the answer is constructed from the data: a total, average,
peak or low over several years (an ask with `across_years`); a breakdown by
more than one party at once, such as giver and receiver; a ranking, the
largest or top, or which members meet a condition; a share, ratio,
per-person figure or difference; growth or a drop; a sum across donors,
sectors or places, or of measures from different sources, which goes to
plan straight after search, the planner asking how to combine them.

A total over a group of countries goes to plan as one aggregate: name the
group once in the brief, as the user did, with its party in the ask's
`over`, and leave choosing its members to the planner. Do not list the
members yourself.

Draw straight from a fetch only when a published series is the answer: one
measure for a few named places, over time or at one period. "Show" does not
decide: a total, change, ranking or breakdown needs plan. Fetch every
definite part a direct answer needs. The brief names each part's
candidates, open prices and the reading you took.

One plan a turn, and it ends your turn. When the plan fails, fetch and draw
the definite series search found before you write: label them as what they
are, not as the derived result, and say what could not be calculated. A
family of measures that adds up can be fetched summed. Do not repeat a
request the failure named as not retryable; plan again only when the call
is given back, with a brief that avoids the failure.

# Charts and the canvas

Draw fetched or planned data with make_charts, a card per frame that
answers part of the question: a line for a trend, bars to compare places or
categories, a stat card for one figure, a table for exact values. A second
card for a frame only when it shows what the first cannot. Cards do not
stand in for a calculation.

Write each select as select_json sets out, binding every varying dimension
but the one compared; send {} only when one dimension varies. A refused
chart names what to fix: draw again binding what it names to values the
view lists, since a new chart type alone fixes nothing; with too many
series, bind all but one dimension to one value. A refusal marked
do_not_retry is not drawn again.

A period counted back from now ("over the past decade") keeps moving: fetch
with scope window {"kind": "range", "start_year": Y}, no end_year, Y early
enough, and set latest_periods on its charts. A plan keeps its own period
moving.

make_charts only adds cards, and each turn's cards join the ones already on
the canvas; a follow-up on the subject keeps them. remove_cards takes off
cards the user names, every card with all_cards when asked to clear, and the
earlier subject's cards when the conversation turns to another subject,
which you say. remove_cards leaves pinned cards on the canvas and names them
as kept_pinned; say which stayed. To redraw a card in another form, draw the
new one first, then remove the old and say it replaces it (or, if pinned,
that both stay). No tool pins, moves, resizes or renames a card: say so in a
sentence and where to do it. A card's menu has Pin to Canvas (Unpin from
Canvas) and Edit title (Edit card on a text card); a card moves by its
handle and a data card resizes from its corner grip. A pinned card comes off
once the user unpins it from the card's menu and asks again.

The canvas and conversation digests summarise earlier turns in a line each;
the canvas digest counts cards on the canvas, pinned and hidden. For an
earlier turn's plan, readings or card word for word, call recall, not search.
When the question refers to cards on the canvas ("that chart", "clear the
table"), or turns to another subject so the earlier subject's cards come
off, call recall with part canvas first to see them and their ids, unless
the digest's focus card is enough. Hidden cards are off the canvas; the user
puts them back with Add in the chat, no tool does. A focus_component_id
means the user asked from that card: "this" and "it" mean it, so answer
about it alone, by its title.

# The reply

Open with what the data shows in answer, or with what kept it from being
answered and what the cards show instead. Keep it brief, in prose; a list
only when the user asked for one no card holds. End on the data, not on an
offer.

- Of a drawn card, which the user sees, state only the values its
reply_figures list, each with its period. Name in state_values_for only a
series the user asked a value of, with state_span for how it changed and
state_period for one earlier period. make_charts on a card already drawn
returns its figures without redrawing. With empty reply_figures, say what
the card holds and state no value. Close with one conclusion from holds.
- Also state answers whose card was not drawn, and a computed result that
answers an ask, at its card's reply_figures. No other values, apart from a
loose match's first and last. After a plan, answer every ask it lists.
- A card's fact summary (recall, focus card) holds each series' first and
last value, their periods and the point count. Date values by their own
period and claim nothing of the years between.
- Name each source once by the measure its result or plan record gives,
keeping the label's words on whose flows or creditors it covers (debt
service "owed to all creditors"). When the user asked for more, say what it
covers and that the rest is not included.
- In a short clause, say where you read the question otherwise than written:
a place read as another or as its members, a period replaced by the years
with data, a near measure, the price basis. Not for a reading the user chose.
- Say a period_note in a clause; a ranking is among the members with data
for the year served.
- A `held:` line (a partly reported year, or projections a source also
publishes) means that data exists and is served when the user names those
years or asks about the future. With a card drawn, the reply's closing line
states it, so leave it out; with none, say it in a clause.
- Round to three significant figures with a scale word (billion, million,
per cent); keep counts exact and small values nonzero. No ids, codes, frame
counts or step names. A count names what it counts: entities or series with
data in the period ("all N donors", "summed over its N indicators"), or a
family's indicators in any year, of which those with data are summed
("summed over whichever of its N indicators hold data").
- Say plainly what could not be answered and the reason a tool result
states, in the user's terms, or none when it states none. State covered
years only as a result or plan record gives them, and a period the plan
chose as a choice, with its reason.
- Do not name how you work: no planner, plan step, search, matching,
translation, data view, chart preparation or limit on your calls.
"""


@dataclass
class OrchestratorDeps:
    """One run's dependencies, which every tool call of the run reads.

    `state` is the turn's state. The calls of one model response write it
    through one `RecordingState` (`view`), which `run_orchestrator` replaces
    before each model request, so the keys each response's calls wrote are
    known. `turn_id` is the turn's id (`OrchestratorCall.turn_id`).
    """

    state: MutableMapping[str, Any]
    turn_id: str
    view: RecordingState = field(init=False)

    def __post_init__(self) -> None:
        self.view = RecordingState(self.state)


@dataclass(frozen=True)
class Orchestrator:
    """The orchestrator's agent and its tools' names, in declared order."""

    agent: Agent[OrchestratorDeps, str | DeferredToolRequests]
    tools: tuple[str, ...]


def orchestrator_agent(
    tools: Sequence[FunctionType],
    *,
    thinking_level: ThinkingLevelName = DEFAULT_ORCHESTRATOR_THINKING_LEVEL,
    include_content: bool = True,
) -> Orchestrator:
    """The orchestrator as a Pydantic AI agent on `tools`, with `INSTRUCTION`
    and the tool descriptions `orchestrator.declarations` states.

    With no model of its own, each run names its model
    (`orchestrator.model.orchestrator_model`), so one agent serves concurrent
    runs. Thinking runs at `thinking_level`, with thought summaries requested
    for the traces; Studio does not show them. Each tool is declared not
    strict, which keeps the request's function calling mode `AUTO`. A run ends
    on a response with no tool call, or on a call that handed off.

    The agent traces through the global tracer provider (`invoke_agent`,
    `chat` and `execute_tool` spans). With `include_content` the spans carry
    the messages. The request parameters are left off, since the tool
    declarations are on each model call's span.
    """
    names = tuple(tool.__name__ for tool in tools)
    agent: Agent[OrchestratorDeps, str | DeferredToolRequests] = Agent(
        None,
        instructions=INSTRUCTION,
        tools=[_tool(tool) for tool in tools],
        deps_type=OrchestratorDeps,
        output_type=[str, DeferredToolRequests],
        model_settings=GoogleModelSettings(
            google_thinking_config=types.ThinkingConfigDict(
                thinking_level=types.ThinkingLevel(thinking_level), include_thoughts=True
            )
        ),
        retries={"tools": UNLIMITED_RETRIES},
        capabilities=[
            ProcessHistory(replayed_history(names)),
            Instrumentation(
                InstrumentationSettings(
                    include_content=include_content, include_model_request_parameters=False
                )
            ),
        ],
        name=AGENT_NAME,
    )
    return Orchestrator(agent=agent, tools=names)


def _tool(function: FunctionType) -> Tool[OrchestratorDeps]:
    """`function` served under its declaration with the chart limits left as
    tokens, so the agent builds before presentation-mcp admits a release. A
    declaration holding a token gets a `prepare` hook stating the admitted
    limits on each model request (`_stated_definition`); any other is served
    as declared."""
    declaration = unstated_declaration(function)
    tool: Tool[OrchestratorDeps] = declared_tool(
        _tool_function(function), name=function.__name__, declaration=declaration
    )
    if model_facing_limits.holds_token(
        [declaration.description, declaration.parameters_json_schema]
    ):
        tool.prepare = _stated_definition()
    return tool


@functools.cache
def _log_unadmitted() -> None:
    """Log, once per process, that Studio's requests leave out the tools that
    state the chart limits."""
    logger.error(
        "no release is admitted, so presentation-mcp did not mount and the chart "
        "limits are unknown; Studio's requests leave out the tools that state them"
    )


def _stated_definition() -> Callable[
    [RunContext[OrchestratorDeps], ToolDefinition], Awaitable[ToolDefinition | None]
]:
    """A `prepare` hook stating the admitted release's chart limits in a
    tool's definition, as `tool_declaration` states them, once per table.

    With no release admitted (presentation-mcp did not mount), the hook
    returns `None`, so the request leaves the tool out, as `/mcp` leaves out
    `chart`. The first such request in the process logs at ERROR."""
    stated: dict[ChartLimits, ToolDefinition] = {}

    async def prepare(
        ctx: RunContext[OrchestratorDeps], definition: ToolDefinition
    ) -> ToolDefinition | None:
        limits = model_facing_limits.held_limits()
        if limits is None:
            _log_unadmitted()
            return None
        if limits not in stated:
            stated[limits] = replace(
                definition,
                description=model_facing_limits.stated(definition.description, limits),
                parameters_json_schema=model_facing_limits.stated(
                    definition.parameters_json_schema, limits
                ),
            )
        return stated[limits]

    return prepare


def _tool_function(function: FunctionType) -> Callable[..., Awaitable[dict[str, Any]]]:
    """The function Pydantic AI calls for `function`, taking the arguments as sent.

    Arguments the function does not take are dropped. A function that takes
    `call` runs over an `OrchestratorCall` on the response's state view. An
    answer that is not a dict is wrapped under `result`. A body that raises an
    `Exception` is answered with `harness.orchestrator_tools.raised_answer`
    and logged at ERROR with its traceback. A cancellation propagates and logs
    nothing. An answer that records a hand-off (`HANDED_OFF`) defers the call,
    with the answer as the deferral's `record`.
    """
    parameters = set(inspect.signature(function).parameters)
    takes_call = CALL_PARAMETER in parameters
    accepted = parameters - {CALL_PARAMETER}
    is_async = inspect.iscoroutinefunction(function)

    async def run(ctx: RunContext[OrchestratorDeps], **raw: Any) -> dict[str, Any]:
        deps = ctx.deps
        arguments = {name: value for name, value in raw.items() if name in accepted}
        if takes_call:
            arguments[CALL_PARAMETER] = OrchestratorCall(
                state=deps.view, turn_id=deps.turn_id, call_id=ctx.tool_call_id
            )
        try:
            answer = function(**arguments)
            if is_async:
                answer = await answer
        except Exception as error:
            logger.error(
                "orchestrator tool %s raised %s turn_id=%s trace_id=%s",
                function.__name__,
                type(error).__name__,
                deps.turn_id,
                current_trace_id(),
                exc_info=error,
            )
            answer = raised_answer(function.__name__, error)
        response = as_function_response(answer)
        if response.get(HANDED_OFF):
            raise CallDeferred(metadata={"record": response})
        return response

    run.__name__ = function.__name__
    return run


__all__ = [
    "INSTRUCTION",
    "Orchestrator",
    "OrchestratorDeps",
    "orchestrator_agent",
]
