"""Studio Activity details: the step labels, reading lines and result details the translator writes."""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Mapping, Sequence
from typing import Any, NamedTuple, get_args

from common.mcp.refusal import RetryMode
from data_mcp.search.scope import REASON_COPY
from data_mcp.upstream.catalogue_counts import COUNTS_UNAVAILABLE

from harness.agents.host.events import StepProgress
from harness.agents.planner.submit.chain import SEARCH_DEFAULT_RATIONALE
from harness.cards.plan_card import display as plan_display
from harness.cards.plan_card import titles as titles_
from harness.cards.plan_card.sentence_tables import MAX_SENTENCE_CHARS
from harness.cards.units.offer import offers_another_unit, row_units, unit_option_id, unit_words
from harness.graph.nodes.switch import APPLY_CHOICE_STEP_TOOL
from harness.graph.seeds import SEED_STEP_TOOL
from harness.pipeline.contracts import HarnessCode, harness_refusal
from harness.pipeline.execution.artifacts import declared_ranked_before_limit
from harness.pipeline.execution.statistics import RESULT_RECEIVED
from harness.plan.model.decisions import Decision
from harness.plan.model.phrasing import entities_phrase
from harness.plan.model.plan import Plan as PlannerPlan
from harness.plan.model.requirements import DatasetRequirement
from harness.studio.translate.fatal import failure_detail
from harness.turn.conversation.pending import PendingChoice, PendingOption
from harness.wire.frames import (
    ComingCard,
    PlanApproved,
    PlanApprovedChoice,
    PlanApprovedStep,
    PlanDecision,
    PlanDecisionOption,
    PlanProposed,
    PlanSwitchFailed,
    StepStatus,
)
from harness.wire.units import UnitOffer

# The bound on a recorded refusal's `message` and on a running line's detail.
# Large enough to hold a real over_ceiling/member_cardinality refusal whole,
# including the advice sentence at the end that says scope cannot narrow it.
STEP_DETAIL_CAP = 400

# The bound on every running detail the harness composes (a plan step's
# `plan_step_detail`, the asks a plan is drafted for, the charts being
# drawn, the words a search looks for, the label of the step that gives a
# plan's answer). The chat's status line shows about 43 characters of it on
# one line, so each detail leads with its point.
LINE_DETAIL_CAP = 110

# The bound on the facts a `sources` read or a catalogue search shows as a
# step's detail, which the Studio UI renders and the turn stores. Facts are
# kept whole, the counts sentence and the named dataset's first.
_FACTS_DETAIL_CAP = 1200
_FACT_SEPARATOR = " \u00b7 "

# The line from the planner's start, or the agent's hand-off to it, until
# its first call.
WORKING_ON_PLAN = "Working on a plan"

# What the running status line shows once a model call misses its first-chunk
# deadline and the request switches to the fallback model
# (`harness.turn.budget.ModelSwitched`), until that model's response arrives,
# and the label of the line the switch opens when none is running.
MODEL_SWITCH_NOTE = "Gemini is slow, switching to a faster model"
MODEL_SWITCH_LABEL = "Switching to a faster model"

# The Activity feed's labels for a tool's calls, by the verb an analysis call
# computes (`harness.pipeline.surface.arguments.step_verb`) and by name for any other tool, so a
# `compare` adding its sides reads as `sum_of`. A plan step's line takes the
# plan's own label for that step instead (`RecordingSurface.step_labels`); this
# is the fallback when the plan named none, such as a stored plan card without
# step labels.
_TOOL_LABELS = {
    "get_data": "Fetching data",
    "aggregate": "Combining values",
    "compare": "Comparing",
    "growth": "Calculating growth",
    "rank": "Ranking",
    "share_of": "Calculating shares",
    "quotient_of": "Dividing values",
    "sum_of": "Adding values",
    "filter": "Filtering data",
    "join": "Joining data",
    "resolve_anchor": "Finding the latest year",
    "describe_frame": "Checking data",
    "describe_component": "Reading a card",
    "write_component": "Adding a chart",
    SEED_STEP_TOOL: "Receive the datasets from Search",
    APPLY_CHOICE_STEP_TOOL: "Count your choice",
}
# A tool with no label above is never shown by its machine name.
_UNNAMED_TOOL_LABEL = "Working on your request"

# What a failed seed step says in place of its code's sentence. A seed is
# taken before the agent runs, and a turn that keeps none starts from the
# question with no word of the datasets the user brought: this line is where
# the user learns it.
SEEDS_UNUSED = "The datasets from Search could not be used, so the answer starts from your question"
SEED_UNUSED = "This Search result was left out"


# ---------------------------------------------------------------------------
# Turn events -> wire frames
# ---------------------------------------------------------------------------


def facts(*facts: Any) -> str | None:
    """A completed step's detail: each of `facts` its result states, in
    order, or `None` when it states none. The Studio eval's grounding check
    reads a reply's numbers against it."""
    return " \u00b7 ".join(str(fact) for fact in facts if fact)[:STEP_DETAIL_CAP] or None


def _rows_held(tool: str, result: Mapping[str, Any]) -> str | None:
    """How many rows `result`, of a call to `tool` other than a retrieval,
    holds, when it counts them. A ranking's rows are the ones it keeps, of
    the entries it ranked when a limit cut them. A retrieval's summary
    states its own observations."""
    rows = result.get("rows")
    if tool == "get_data" or not isinstance(rows, int):
        return None
    ranked = declared_ranked_before_limit(result)
    total = rows if ranked is None else ranked
    counted = f"{rows:,}" if ranked is None else f"{rows:,} of {ranked:,}"
    counted += " row" if total == 1 else " rows"
    return f"The ranking keeps {counted}." if tool == "rank" else f"The result holds {counted}."


def result_detail(tool: str, result: Mapping[str, Any]) -> str | None:
    """A successful call to `tool`'s `result`: its one-line summary, the
    period note of a retrieval that carries one, and the rows an analysis
    result holds. A card's line names its kind and title already
    (`record_label`), so it carries none."""
    if tool == "write_component":
        return None
    return facts(result.get("summary"), result.get("period_note"), _rows_held(tool, result))


def _answer_refusal(answer: Mapping[str, Any]) -> Mapping[str, Any]:
    """The refusal of an agent tool's failed answer. A tool states its `code`
    and `retry_mode` beside its `error` or `refusal` prose, or inside a
    `refusal` that is a refusal body."""
    refusal = answer.get("refusal")
    return refusal if isinstance(refusal, Mapping) else answer


def answer_failure(answer: Mapping[str, Any]) -> str:
    """The line of an agent tool's failed answer."""
    return failure_detail(_answer_refusal(answer))


def asks_correction(answer: Mapping[str, Any]) -> bool:
    """Whether a failed answer's refusal asks the model to correct its call."""
    return _answer_refusal(answer).get("retry_mode") == RetryMode.CORRECT_AND_RETRY


type ChartKey = tuple[str, str]


def _chart_key(chart: Mapping[Any, Any]) -> ChartKey:
    """What makes a chart asked of `make_charts` the same chart asked again:
    its frame and its type. A corrected chart keeps both and changes its title
    or select."""
    return (str(chart.get("frame")), str(chart.get("type")))


# The types a `make_charts` chart can be, as a `ComingCard` states them.
CHART_TYPES = frozenset(get_args(ComingCard.model_fields["type"].annotation))


def asked_charts(args: Mapping[str, Any]) -> list[Any]:
    """The entries of a `make_charts` call's `charts`; none when it is not a list."""
    asked = args.get("charts")
    return asked if isinstance(asked, list) else []


def listed_charts(args: Mapping[str, Any]) -> frozenset[ChartKey]:
    """The `_chart_key` of each chart a `make_charts` call asked for."""
    return frozenset(
        _chart_key(chart) for chart in asked_charts(args) if isinstance(chart, Mapping)
    )


def charts_to_correct(args: Mapping[str, Any], answer: Mapping[str, Any]) -> frozenset[ChartKey]:
    """The `_chart_key` of each chart a failed `make_charts` call refused, when
    every refusal asks the model to correct the chart and no chart was left
    past the per-call limit; empty otherwise. `make_charts` answers one entry
    a chart, in the order asked."""
    asked, charts = args.get("charts"), answer.get("charts")
    if not isinstance(asked, list) or not isinstance(charts, list) or answer.get("not_drawn"):
        return frozenset()
    refused: set[ChartKey] = set()
    for chart, entry in zip(asked, charts, strict=False):
        if not isinstance(entry, Mapping) or "error" not in entry:
            continue
        asks = entry.get("retry_mode") == RetryMode.CORRECT_AND_RETRY
        if not isinstance(chart, Mapping) or not asks:
            return frozenset()
        refused.add(_chart_key(chart))
    return frozenset(refused)


def step_label(verb: str, plan_label: str | None = None) -> str:
    """The plan's label for a step, else the label of the `verb` it computes, the
    tool's name for a tool that is no verb (`_TOOL_LABELS`)."""
    return plan_label or _TOOL_LABELS.get(verb, _UNNAMED_TOOL_LABEL)


def data_phrase(plan: PlannerPlan) -> str | None:
    """The plan's data for the checking line's summary, naming its first
    dataset that is no whole (`whole_of`): "health spending per person for
    Kenya and Uganda", with "and N more" for the rest. A whole states no
    entities of its own, so it is named first only in a plan of wholes alone,
    by its measure. None for a plan with no dataset."""
    datasets = [r for r in plan.evidence_requirements if isinstance(r, DatasetRequirement)]
    if not datasets:
        return None
    first = next((r for r in datasets if r.whole_of is None), datasets[0])
    named = entities_phrase(first.entities, across=first.across)
    phrase = f"{first.measure} for {named}" if named else first.measure
    return f"{phrase} and {len(datasets) - 1} more" if len(datasets) > 1 else phrase


def choice_members(
    decision: Decision | None,
    plan: PlannerPlan,
    named: Callable[[str], str],
    unit_offers: Mapping[str, UnitOffer],
    offered: Collection[str] | None = None,
) -> dict[str, Any]:
    """The `PlanDecision` members a switchable decision of `plan` adds: the id
    of its row, its active option and each option with its label and status.

    A decision whose slot `unit_offers` holds, a unit question's whole unit
    (`harness.turn.slots.units.unit_row_offers`), takes `plan_display.decision_choice_id`
    and that offer as `unit` (`_unit_members`).

    A scope decision's row takes `plan_display.choice_id`, and each option
    the status Search gave it, its years and why it is limited
    (`REASON_COPY`). A planner decision the card can switch
    (`plan_display.switchable_decision`) takes `plan_display.decision_choice_id`,
    and each option `plan_display.decision_option_id`,
    its label in the card's words (`named`) and status "available", the
    chosen one active. The row of how pinned sources' flows are counted
    (`plan_display.count_choice_id`) takes that id, and each count it offers
    (`plan_display.count_options`) the id `plan_display.decision_option_id`
    gives its label, with status "available", since Search offered each
    beside every source of the row. Empty for any other decision.
    """
    if decision is None:
        return {}
    if (offer := unit_offers.get(decision.slot)) is not None:
        return _unit_members(decision, offer)
    if (row := plan_display.count_choice_id(plan, decision)) is not None:
        return {
            "choice_id": row,
            "active_option_id": plan_display.decision_option_id(decision.chosen),
            "options": [
                PlanDecisionOption(
                    option_id=plan_display.decision_option_id(option),
                    label=named(option),
                    status="available",
                )
                for option in plan_display.count_options(plan, decision)
            ],
        }
    if decision.scope is not None:
        return {
            "choice_id": plan_display.choice_id(plan, decision),
            "active_option_id": decision.active_option_id,
            "options": [
                PlanDecisionOption(
                    option_id=state.option_id,
                    label=label,
                    status=state.status,
                    reason=REASON_COPY.get(state.code) if state.code is not None else None,
                    years=list(state.years) if state.years is not None else None,
                )
                for label, state in zip(decision.options, decision.scope.options, strict=True)
            ],
        }
    if not plan_display.switchable_decision(decision, offered=offered):
        return {}
    return {
        "choice_id": plan_display.decision_choice_id(decision),
        "active_option_id": plan_display.decision_option_id(decision.chosen),
        "options": [
            PlanDecisionOption(
                option_id=plan_display.decision_option_id(option),
                label=named(option),
                status="available",
            )
            for option in decision.options
        ],
    }


def decision_kind(
    decision: Decision | None, plan: PlannerPlan, unit_offers: Mapping[str, UnitOffer]
) -> str | None:
    """What `decision` settles (`harness.wire.frames.DecisionKind`): `unit` for a unit
    question's row and a decision fixing the unit or its price basis, `count`
    for the row of how pinned sources' flows are counted, a scope choice's
    axis, `window` for a decision fixing the period or its first or last year,
    `places` for one fixing the places; `None` for any other."""
    if decision is None:
        return None
    fixes = decision.fixes
    kinds = (
        (decision.slot in unit_offers, "unit"),
        (plan_display.count_choice_id(plan, decision) is not None, "count"),
        (decision.scope is not None, decision.scope.axis if decision.scope else None),
        (fixes is not None and (fixes.unit is not None or fixes.prices is not None), "unit"),
        (
            fixes is not None
            and (
                fixes.period is not None
                or fixes.window_start is not None
                or fixes.window_end is not None
            ),
            "window",
        ),
        (fixes is not None and fixes.entities is not None, "places"),
    )
    return next((kind for holds, kind in kinds if holds), None)


def _unit_members(decision: Decision, offer: UnitOffer) -> dict[str, Any]:
    """The `PlanDecision` members of the row stating a unit question's whole
    unit `decision`: its row id, `offer` as `unit`, and as options the whole
    units a client that renders no unit picker switches between
    (`row_units`), each labelled in words (`unit_words`), status
    "available", the offer's start active. Its `chosen` is the start in
    those words and its `alternatives` every option's label, so the row
    reads as its options do."""
    units = row_units(offer)
    start = unit_option_id(offer.start)
    return {
        "chosen": unit_words(offer.start, offer),
        "alternatives": [unit_words(unit, offer) for unit in units.values()],
        "choice_id": plan_display.decision_choice_id(decision),
        "active_option_id": start,
        "options": [
            PlanDecisionOption(
                option_id=option_id, label=unit_words(unit, offer), status="available"
            )
            for option_id, unit in units.items()
        ],
        "unit": offer,
    }


def search_default(decision: Decision | None) -> bool:
    """Whether `decision` states a scope choice Search's default settled and gives
    only that as its reason (`harness.agents.planner.submit.chain.SEARCH_DEFAULT_RATIONALE`), which
    the card leaves off. A row reading the card's line where the figure and the user's
    words part (`DecisionScope.line`) keeps its reason."""
    return (
        decision is not None
        and decision.scope is not None
        and decision.scope.provenance == "default"
        and not decision.scope.line
        and decision.rationale == SEARCH_DEFAULT_RATIONALE
    )


def switchable(decisions: Sequence[PlanDecision]) -> dict[str, PendingChoice]:
    """The choices of the card's `decisions` a switch may name, by choice id:
    scope choices and switchable planner decisions (`choice_members`).

    A choice is switchable when an option other than its active one is
    available or partial, or, for a row offering a unit (`PlanDecision.unit`),
    when its offer holds a unit other than the one it is in
    (`harness.cards.units.offer.offers_another_unit`), which a switch names by
    `unit` though its options list it not. The plan card lists
    `PlanAction.SWITCH` only when one is, and `/interrupt` checks a switch
    against what is kept.
    """
    choices: dict[str, PendingChoice] = {}
    for decision in decisions:
        if decision.choice_id is None or decision.options is None:
            continue
        assert decision.active_option_id is not None
        if not any(
            option.status != "unavailable" and option.option_id != decision.active_option_id
            for option in decision.options
        ) and (decision.unit is None or not offers_another_unit(decision.unit)):
            continue
        choices[decision.choice_id] = PendingChoice(
            active=decision.active_option_id,
            options={
                option.option_id: PendingOption(label=option.label, status=option.status)
                for option in decision.options
            },
        )
    return choices


def held_labels(card: PlanProposed) -> dict[str, str]:
    """The label of the option each switchable choice of `card` holds, by choice id; the
    option's id where the choice lists no option by that id."""
    return {
        decision.choice_id: next(
            (
                option.label
                for option in decision.options or ()
                if option.option_id == decision.active_option_id
            ),
            decision.active_option_id or "",
        )
        for decision in card.decisions or ()
        if decision.choice_id is not None
    }


def plan_approved(
    card: PlanProposed,
    *,
    seq: int,
    baseline: Mapping[str, str],
) -> PlanApproved:
    """The `plan.approved` frame for the plan card the user approved.

    Built from the card, so it states what the user saw: its title, summary,
    step labels and caveats, and for each decision with a `choice_id`, scope
    choices and planner decisions (`decision/<slot>`) alike, that id, the
    short name (`PlanDecision.question`) and the label of the option it
    held. A choice holding another label than the one `baseline` keeps for
    its choice id, the label on the card the turn's first switch of it was
    made from (`TurnDraft.choice_baseline`), carries that label
    as `changed_from`, whether the user switched it or a switch moved it.
    """
    labels = held_labels(card)
    choices = [
        PlanApprovedChoice(
            choice_id=decision.choice_id,
            question=decision.question,
            chosen=labels[decision.choice_id],
            changed_from=held
            if (held := baseline.get(decision.choice_id)) != labels[decision.choice_id]
            else None,
            step_ids=decision.step_ids,
            kind=decision.kind,
        )
        for decision in card.decisions or ()
        if decision.choice_id is not None
    ]
    return PlanApproved(
        event="plan.approved",
        seq=seq,
        plan_version_id=card.plan_version_id,
        version=card.version,
        revision=card.revision,
        title=card.title,
        summary=card.summary,
        steps=[
            PlanApprovedStep(id=step.id, label=step.label, gives_answer=step.gives_answer)
            for step in card.steps
        ],
        choices=choices,
        caveats=card.caveats,
    )


def caveats(plan: PlannerPlan) -> list[str]:
    """The reason of each decision of `plan` that qualifies the answer
    (`Decision.caveat`), such as a share whose sides count different
    providers, in plan order and as the card words it
    (`harness.cards.plan_card.titles.card_decision_text`), each sentence once."""
    return list(
        dict.fromkeys(
            titles_.card_decision_text(decision.rationale, plan, decision=decision)
            for decision in plan.decisions
            if decision.caveat is not None
        )
    )


def switch_failed(payload: Mapping[str, Any]) -> PlanSwitchFailed | None:
    """The switch that did not apply, on a plan the `switch` node offers
    again unchanged (`harness.graph.nodes.switch`): the choice and option the user
    picked, the refusal's code, the sentence saying why it failed and
    whether the same switch can succeed if asked again. `None` on any other
    plan."""
    failed = payload.get("switch_failed")
    return PlanSwitchFailed.model_validate(failed) if failed else None


# The tools whose results the agent's next model call reads under a status
# line, latest stage first: a batch that mixes them is named by the first.
READING_STAGES = ("make_charts", "fetch", "search", "recall")
READING_LABELS = {
    "make_charts": "Going over the charts",
    "search": "Reading what the search found",
    "recall": "Reading the earlier turn",
}
LOOKING_AT_DATA = "Looking at the data"
READING_CANVAS = "Going over your canvas"
READING_ABOUT_DFO = "Going over the notes on DFO"
READING_DFO_HOLDINGS = "Going over the datasets DFO holds"
WORKING_OUT_NEXT_STEP = "Working out the next step"
# Recorded calls an agent tool makes on its own behalf (`fetch` retrieves
# and checks its data, a skill read goes through the surface, `make_charts`
# reads back a card on the canvas), shown only when they fail.
UNSHOWN_RECORDED_TOOLS = frozenset(
    {"get_data", "describe_frame", "describe_component", "get_skill"}
)

_ORCHESTRATOR_TOOL_LABELS = {
    "search": "Searching for data",
    "fetch": "Fetching data",
    "ask_user": "Asking you a question",
    "plan": WORKING_ON_PLAN,
    "explain_dfo": "Reading about DFO",
    "sources": "Checking the datasets DFO holds",
    "recall": "Looking back at an earlier turn",
    "remove_cards": "Removing cards from the canvas",
    "get_skill": "Reading background notes",
}


def tool_call_label(name: str, args: dict[str, Any], measure: str | None = None) -> str:
    """A status line for one of the orchestrator's tool calls, from its
    arguments; a fetch names `measure`, what a search said its spec_id reads
    as."""
    if name == "fetch" and measure:
        return f"Fetching {measure}"
    if name == "make_charts":
        count = len(asked_charts(args))
        return f"Making {count} chart{'s' if count != 1 else ''}"
    if is_canvas_listing(name, args):
        return "Looking at your canvas"
    return _ORCHESTRATOR_TOOL_LABELS.get(name) or step_label(name)


def is_canvas_listing(name: str, args: dict[str, Any]) -> bool:
    """A `recall` of the whole canvas, not of an earlier turn or one card."""
    return name == "recall" and args.get("part") == "canvas" and not args.get("component_id")


def searched_for(args: dict[str, Any]) -> str | None:
    """What a `search` call looked for: the `text` it sent, otherwise each
    part's `variable` with its entities' texts in brackets when it has any
    ("ODA (Kenya), ODA (Uganda)"), each rendering once, joined by ", ". It is None
    when the call names neither.

    The arguments are the model's, read before any validation, so a value of
    the wrong shape counts as absent."""
    text = args.get("text")
    if isinstance(text, str) and text.strip():
        return text
    parts = args.get("parts")
    if not isinstance(parts, list):
        return None
    rendered = [
        _searched_part(variable, part.get("entities"))
        for part in parts
        if isinstance(part, Mapping)
        and isinstance(variable := part.get("variable"), str)
        and variable.strip()
    ]
    return ", ".join(dict.fromkeys(rendered)) or None


def _searched_part(variable: str, entities: object) -> str:
    """`variable` with the texts of `entities` that are mappings with a text in brackets."""
    texts = [
        entity_text
        for entity in (entities if isinstance(entities, list) else ())
        if isinstance(entity, Mapping)
        and isinstance(entity_text := entity.get("text"), str)
        and entity_text.strip()
    ]
    return f"{variable} ({', '.join(texts)})" if texts else variable


def searches_part_again(args: Mapping[str, Any], *, offered: set[str]) -> bool:
    """Whether a `search` call sends the user's words for one part an earlier
    result `offered` that search for: `text` beside exactly one part
    (`harness.tools.texts.RETRY_WITH_TEXT`), whose `_part_key` is
    among `offered`."""
    text, parts = args.get("text"), args.get("parts")
    if not (isinstance(text, str) and text.strip() and isinstance(parts, list) and len(parts) == 1):
        return False
    return _part_key(parts[0]) in offered


def offered_text(args: Mapping[str, Any], answer: Mapping[str, Any]) -> set[str]:
    """The `_part_key` of each part a parsed `search` call sent whose result
    offers a search with the user's words (`retry_with_text`).

    `search` answers parts in the order asked, so a result names the part at
    its own position when the counts agree. When they do not, a result that
    offers the search for any part offers it for every part the call sent."""
    sent = args.get("parts")
    found = answer.get("parts")
    if not isinstance(sent, list) or not isinstance(found, list):
        return set()
    offered = [isinstance(part, Mapping) and "retry_with_text" in part for part in found]
    if len(sent) != len(found):
        offered = [any(offered)] * len(sent)
    keys = (_part_key(part) for part, due in zip(sent, offered, strict=True) if due)
    return {key for key in keys if key is not None}


def _part_key(part: object) -> str | None:
    """A search part as the user reads it (`_searched_part`), in lower case
    with each run of whitespace one space; None for a part with no
    `variable`. A part sent again unchanged has the same key."""
    if not isinstance(part, Mapping):
        return None
    variable = part.get("variable")
    if not isinstance(variable, str) or not variable.strip():
        return None
    return " ".join(_searched_part(variable, part.get("entities")).lower().split())


def _first_and_more(first: str, *, more: int) -> str:
    """`first`, then `+<more> more` when `more` is above zero, joined with
    " · ". `first` is cut at a word (`cut_at_word`) so that the whole, the
    count included, fits in `LINE_DETAIL_CAP`."""
    tail = f" \u00b7 +{more} more" if more > 0 else ""
    return f"{cut_at_word(first, LINE_DETAIL_CAP - len(tail))}{tail}"


def _texts(items: object, key: str) -> list[str]:
    """The non-blank string under `key` of each mapping in `items`, stripped,
    in order; empty when `items` is not a list. The model's arguments are
    read before any validation, so a value of the wrong shape counts as
    absent."""
    texts = (
        item.get(key)
        for item in (items if isinstance(items, list) else ())
        if isinstance(item, Mapping)
    )
    return [text.strip() for text in texts if isinstance(text, str) and text.strip()]


def asks_detail(args: Mapping[str, Any]) -> str | None:
    """What a plan is drafted for, from the agent's `plan` call: the first
    output its `asks` name, and how many more it names."""
    asks = _texts(args.get("asks"), "text")
    return _first_and_more(asks[0], more=len(asks) - 1) if asks else None


def charts_detail(args: Mapping[str, Any], *, again: bool) -> str | None:
    """What a `make_charts` call draws: the title of the first chart it asks
    for, or of the first chart that states one when that chart has none, and
    how many more entries its `charts` holds, led by `again: ` when it draws
    charts a refusal asked to correct earlier on the same stream
    (`RetryLedger.unredrawn`); a redraw after the turn paused for a question
    to the user is not led by it."""
    charts = asked_charts(args)
    titles = _texts(charts, "title")
    if not titles:
        return None
    lead = "again: " if again else ""
    return _first_and_more(f"{lead}{titles[0]}", more=len(charts) - 1)


def search_detail(searched: str | None, answer: dict[str, Any]) -> str | None:
    """A search's result in words: what it looked for, what it found (a definite
    part by the measure it resolved to), and what it did not find with the
    reason Search gave."""
    found: list[str] = []
    missed: list[str] = []
    for part in answer.get("parts") or []:
        variable = str(part.get("variable") or "a measure")
        status = part.get("status")
        if status == "definite":
            found.append(str(part.get("resolved") or variable))
        elif status == "candidates":
            found.append(f"{variable} (more than one reading)")
        elif status == "no_data":
            missed.append(f"no data for {variable}")
        elif status == "unsupported":
            missed.append(f"no supported dataset for {variable}")
        else:
            missed.append(f"no match for {variable}")
    outcome = []
    if found:
        outcome.append("Found " + ", ".join(found))
    outcome.extend(missed)
    if not answer.get("parts") and answer.get("kind") not in (None, "resolution"):
        outcome.append(str(answer["kind"]))
    words = "; ".join(outcome)
    text = " · ".join(str(piece) for piece in (searched, words) if piece)
    text = text[:STEP_DETAIL_CAP]
    if answer.get("kind") == "catalogue":
        read = _named_source_facts(answer.get("sources"))
        return _capped_facts([text, *read.counts, *read.named, *read.listing])
    return text or None


def search_limits(answer: dict[str, Any]) -> str | None:
    """What a search result says limits the answer, in the words it already
    holds: each found measure's years, the parts with more than one reading,
    and the parts with no data. Codes, ids and the resolver's warnings,
    which can name dcids, stay out."""
    limits: list[str] = []
    for part in answer.get("parts") or []:
        variable = str(part.get("variable") or "a measure")
        status = part.get("status")
        if status == "definite":
            window = part.get("window") or {}
            start, end = window.get("start"), window.get("end")
            if isinstance(start, int) and isinstance(end, int):
                limits.append(f"{part.get('resolved') or variable}, {year_span(start, end)}")
        elif status == "candidates":
            count = len(part.get("candidates") or [])
            limits.append(f"{variable}: {count} possible readings")
        elif status == "no_data":
            limits.append(f"no data for {variable}")
        elif status == "unsupported":
            limits.append(f"no supported dataset for {variable}")
    return "; ".join(limits) or None


def year_span(start: int, end: int) -> str:
    return str(start) if start == end else f"{start}\u2013{end}"


# A line of a `sources` digest that states facts a reply may quote: the counts
# sentence, a dataset's heading, a dataset's `Coverage:` line, or a catalogue
# line `- label [ref] (years; cadence; licence)`.
_DOCUMENT_HEADING = re.compile(r"^# (?P<label>.+?) \[[^\]]+\]\s*$")
# How a named publisher's summary heading opens (`data_mcp.sources.named.publisher_summary`).
_PUBLISHER_HEADING = "Datasets DFO holds from "
# The facts run to the last `)` before the line end or the ` -- ` that opens a
# description, so a licence holding its own parentheses stays whole.
_CATALOGUE_LINE = re.compile(r"^- (?P<label>.+?) \[[^\]]+\](?: \((?P<facts>.*?)\))?(?: -- .*)?$")


class _DocumentFacts(NamedTuple):
    """The facts of one `sources` digest, in the order a capped detail keeps
    them: the counts sentence, the dataset's own facts (heading and
    `Coverage:` line), then the catalogue's listing lines."""

    counts: list[str]
    named: list[str]
    listing: list[str]


def _document_facts(text: object) -> _DocumentFacts:
    """The facts a `sources` digest (`data_mcp.sources.tool`) states for a
    reply to quote: its counts sentence, each dataset's label, and its
    years and other parenthesised facts or `Coverage:` line. Descriptions,
    methodology and notes stay out, so the grounding check reads the figures
    the model may cite."""
    facts = _DocumentFacts([], [], [])
    for line in str(text or "").splitlines():
        if line.startswith("DFO holds "):
            facts.counts.append(line)
        elif line.startswith("Coverage:"):
            facts.named.append(line)
        elif heading := _DOCUMENT_HEADING.match(line):
            # A named publisher's heading names no dataset.
            if not heading["label"].startswith(_PUBLISHER_HEADING):
                facts.named.append(heading["label"])
        elif entry := _CATALOGUE_LINE.match(line):
            facts.listing.append(
                f"{entry['label']} ({entry['facts']})" if entry["facts"] else entry["label"]
            )
    return facts


def _named_source_facts(named: object) -> _DocumentFacts:
    """The `_document_facts` of each source a catalogue answer names, each
    source's label first, the groups of all sources joined. A document heading that
    repeats the label is left out. A source with no `documentation` or
    `datasets` (unlisted, or refused) adds nothing, its label included."""
    facts = _DocumentFacts([], [], [])
    for source in named if isinstance(named, list) else ():
        if not isinstance(source, Mapping):
            continue
        text = source.get("documentation") or source.get("datasets")
        if not text:
            continue
        read = _document_facts(text)
        label = str(source.get("label") or "")
        if label:
            facts.named.append(label)
        facts.counts.extend(read.counts)
        facts.named.extend(fact for fact in read.named if fact != label)
        facts.listing.extend(read.listing)
    return facts


def _capped_facts(facts: Sequence[str]) -> str | None:
    """`facts` joined by " \u00b7 ", the whole facts that fit in
    `_FACTS_DETAIL_CAP` characters and none cut. A first fact that alone
    exceeds the cap is cut at a word."""
    kept: list[str] = []
    length = 0
    for fact in filter(None, facts):
        length += len(fact) + (len(_FACT_SEPARATOR) if kept else 0)
        if length > _FACTS_DETAIL_CAP:
            if not kept:
                return cut_at_word(fact, _FACTS_DETAIL_CAP)
            break
        kept.append(fact)
    return _FACT_SEPARATOR.join(kept) or None


def sources_detail(answer: dict[str, Any]) -> str | None:
    """The facts a `sources` answer states, shown where the user and the Studio
    eval's grounding check read a step's facts (`_document_facts`), the counts
    sentence and the dataset's own facts ahead of the catalogue's listing, cut
    at a whole fact to `_FACTS_DETAIL_CAP`; `None` when it states none."""
    read = _document_facts(answer.get("catalogue") or answer.get("documentation"))
    return _capped_facts([*read.counts, *read.named, *read.listing])


def explain_detail(answer: dict[str, Any]) -> str | None:
    """The catalogue counts an `explain_dfo` answer carries, shown where the
    user and the Studio eval's grounding check read a step's facts, or
    `None` when it carries none."""
    counts = answer.get("counts")
    return None if counts in (None, COUNTS_UNAVAILABLE) else str(counts)


def plan_step_detail(progress: StepProgress) -> str | None:
    """A plan step's running detail: the report's message then `step <i> of <n>`,
    or, when the report has no message, `step <i> of <n>` then the card
    row's description, joined with " · " and cut at a word to
    `LINE_DETAIL_CAP`. A message leads because the chat shows only the
    detail's opening and a message counts the seconds a dataset has taken.

    The executor's `RESULT_RECEIVED` says only that the call returned, so on
    a step with a place on the card it counts as no message and the
    description shows. A step with no place on the card
    (`harness.graph.nodes.execute._card_places`) shows the message alone, that one
    included. Every running frame of the step carries the whole detail,
    since a stream that falls behind keeps only a step's latest report
    (`harness.studio.stream.stream.Emit`). A field of the wrong type counts as
    absent.
    """
    message = progress.message
    message = message.strip() if isinstance(message, str) else ""
    message = message or None
    position, count = progress.position, progress.count
    if not (type(position) is int and type(count) is int and 1 <= position <= count):
        return cut_at_word(message, LINE_DETAIL_CAP) if message else None
    place = f"step {position} of {count}"
    room = LINE_DETAIL_CAP - len(place) - len(" \u00b7 ")
    if message and message != RESULT_RECEIVED:
        return f"{cut_at_word(message, room)} \u00b7 {place}"
    description = progress.description
    described = description.strip().removesuffix(".") if isinstance(description, str) else ""
    return f"{place} \u00b7 {cut_at_word(described, room)}" if described else place


def cut_at_word(text: str, cap: int) -> str:
    """`text` when it fits in `cap` characters, else its longest run of whole
    words that fits with a closing "…", or as much of its first word as fits
    with the "…" when that word alone is longer. Empty only for empty `text`
    or a `cap` below one."""
    if len(text) <= cap:
        return text
    if cap < 1:
        return ""
    head = text[:cap]
    words = head.rsplit(" ", 1)[0].rstrip(" ,;:.") if " " in head else ""
    return f"{words or text[: cap - 1]}\u2026"


def cut_sentence(cut: Mapping[str, Any]) -> str:
    """What a cut card draws and omits, from the counts its result
    states in `holds.cut` (`harness.cards.charts.reply_figures.card_holds`): how many
    members it draws of how many with a value at its period, then how many
    were left out as totals, unallocated amounts or other levels and how many
    for having no value there, each named only when it is more than none."""
    left_out = [
        f"{count:,} {what}"
        for count, what in (
            (cut.get("other_kinds"), "totals, unallocated amounts or other levels"),
            (cut.get("unvalued"), "with no value"),
        )
        if count
    ]
    drawn = (
        f"The chart shows the {cut['drawn']:,} largest of {cut['with_a_value']:,} "
        f"with a value in {cut['period']}"
    )
    return f"{drawn} and omits {' and '.join(left_out)}." if left_out else f"{drawn}."


def charts_outcome(args: dict[str, Any], answer: dict[str, Any]) -> tuple[StepStatus, str | None]:
    """A make_charts result's status: failed when any chart asked for was not
    drawn, either refused or past the per-call limit.

    A call that drew every chart states what each cut card leaves out
    (`cut_sentence`), one sentence a card in the order drawn, and nothing
    when no card was cut.

    A failed call's detail gives each reason once, as the sentence for the
    chart's code, then the titles it holds for, reasons in the order their
    first chart was asked: "The card could not be drawn as asked: Aid by
    donor; Aid by sector". A refusal's own message is written for the model,
    so it stays out. The first reason leads because the Activity log shows a
    detail's first `MAX_SENTENCE_CHARS` characters, and the detail is cut to
    that many here so the cut falls in a title."""
    asked = args.get("charts") or []
    charts = answer.get("charts") or []
    refused = [chart for chart in charts if "error" in chart]
    if not refused and not answer.get("not_drawn"):
        cuts = ((chart.get("holds") or {}).get("cut") for chart in charts)
        return StepStatus.COMPLETE, facts(" ".join(cut_sentence(cut) for cut in cuts if cut))
    reasons: dict[str, list[Any]] = {}
    for chart in refused:
        reasons.setdefault(failure_detail(chart), []).append(chart)
    if answer.get("not_drawn"):
        past = harness_refusal(code=HarnessCode.CHART_NOT_DRAWN, message=str(answer["not_drawn"]))
        reasons.setdefault(failure_detail(past), []).extend(asked[len(charts) :])
    titles = {
        sentence: [str(c["title"]) for c in held if isinstance(c, Mapping) and c.get("title")]
        for sentence, held in reasons.items()
    }
    detail = "; ".join(
        f"{sentence.removesuffix('.')}: {'; '.join(named)}" if named else sentence.removesuffix(".")
        for sentence, named in titles.items()
    )
    detail = " ".join(detail.split())
    if len(detail) > MAX_SENTENCE_CHARS:
        detail = detail[: MAX_SENTENCE_CHARS - 1] + "\u2026"
    return StepStatus.FAILED, detail
