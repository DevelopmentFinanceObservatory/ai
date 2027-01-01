"""Studio Activity details: the step labels, reading lines and result details the translator writes."""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from typing import Any, NamedTuple, get_args

from common.mcp.refusal import RetryMode
from common.mcp.warning_audience import warning_code
from data_mcp.search.scope import REASON_COPY
from data_mcp.upstream.catalogue_counts import COUNTS_UNAVAILABLE

from harness.agents.host.events import StepProgress
from harness.agents.planner.submit.chain import SEARCH_DEFAULT_RATIONALE
from harness.cards.charts.cuts import ANOTHER_MEASURE
from harness.cards.plan_card import display as plan_display
from harness.cards.plan_card import titles as titles_
from harness.cards.plan_card.sentence_tables import MAX_SENTENCE_CHARS
from harness.cards.records.search import unmet
from harness.cards.units.offer import offers_another_unit, row_units, unit_option_id, unit_words
from harness.graph.nodes.switch import APPLY_CHOICE_STEP_TOOL
from harness.graph.seeds import SEED_STEP_TOOL
from harness.pipeline.contracts import SENTENCE_KEY, HarnessCode, harness_refusal
from harness.pipeline.execution.artifacts import declared_ranked_before_limit
from harness.pipeline.execution.statistics import RESULT_RECEIVED
from harness.plan.model.decisions import Decision
from harness.plan.model.phrasing import entities_phrase
from harness.plan.model.plan import Plan as PlannerPlan
from harness.plan.model.requirements import DatasetRequirement
from harness.plan.search.scope_choices import PROVIDER_AXIS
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

# Large enough for a real `over_ceiling` refusal whole, including the advice sentence at its end.
STEP_DETAIL_CAP = 400

# The chat shows about 43 characters of a running detail, so each leads with its point.
LINE_DETAIL_CAP = 110

# Facts are kept whole, the counts sentence and the named dataset's first.
_FACTS_DETAIL_CAP = 1200
_FACT_SEPARATOR = " \u00b7 "

WORKING_ON_PLAN = "Working on a plan"

# Shown until the fallback model's response arrives.
MODEL_SWITCH_NOTE = "Gemini is slow, switching to a faster model"
MODEL_SWITCH_LABEL = "Switching to a faster model"

# By the verb an analysis call computes, and by name for any other tool. A plan step takes the
# plan's label where it has one.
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

# A turn that keeps no seed starts with no word of the datasets the user brought, so this line tells
# the user.
SEEDS_UNUSED = "The datasets from Search could not be used, so the answer starts from your question"
SEED_UNUSED = "This Search result was left out"


def facts(*facts: Any) -> str | None:
    """The Studio eval's grounding check reads a reply's numbers against a completed step's detail."""
    return " \u00b7 ".join(str(fact) for fact in facts if fact)[:STEP_DETAIL_CAP] or None


def with_counts(detail: str | None, lines: Iterable[object]) -> str | None:
    """`detail` followed by the `years:` lines a reply can cite. `detail` is cut where they pass
    `STEP_DETAIL_CAP`, so no count is cut. Lines that would leave it less than half are left out.
    """
    counts = ""
    for line in lines:
        added = f"{counts} \u00b7 {str(line).removeprefix('years: ')}"
        if line and len(added) <= STEP_DETAIL_CAP // 2:
            counts = added
    return cut_at_word(detail or "", STEP_DETAIL_CAP - len(counts)) + counts or None


def _rows_held(tool: str, result: Mapping[str, Any]) -> str | None:
    """The rows `result` counts. A limited ranking states the rows it keeps of those it ranked."""
    rows = result.get("rows")
    if tool == "get_data" or not isinstance(rows, int):
        return None
    ranked = declared_ranked_before_limit(result)
    total = rows if ranked is None else ranked
    counted = f"{rows:,}" if ranked is None else f"{rows:,} of {ranked:,}"
    counted += " row" if total == 1 else " rows"
    return f"The ranking keeps {counted}." if tool == "rank" else f"The result holds {counted}."


def result_detail(tool: str, result: Mapping[str, Any]) -> str | None:
    """A card's label already names its kind and title, so it has none."""
    if tool == "write_component":
        return None
    return facts(result.get("summary"), _rows_held(tool, result))


def _answer_refusal(answer: Mapping[str, Any]) -> Mapping[str, Any]:
    """A tool states its `code` beside its `error` or `refusal` prose, or inside a `refusal` that is
    a refusal body.
    """
    refusal = answer.get("refusal")
    return refusal if isinstance(refusal, Mapping) else answer


def answer_failure(answer: Mapping[str, Any]) -> str:
    return failure_detail(_answer_refusal(answer))


def asks_correction(answer: Mapping[str, Any]) -> bool:
    return _answer_refusal(answer).get("retry_mode") == RetryMode.CORRECT_AND_RETRY


type ChartKey = tuple[str, str]


def _chart_key(chart: Mapping[Any, Any]) -> ChartKey:
    """A corrected chart keeps its frame and type and changes its title or select."""
    return (str(chart.get("frame")), str(chart.get("type")))


CHART_TYPES = frozenset(get_args(ComingCard.model_fields["type"].annotation))


def asked_charts(args: Mapping[str, Any]) -> list[Any]:
    """None when `charts` is not a list."""
    asked = args.get("charts")
    return asked if isinstance(asked, list) else []


def listed_charts(args: Mapping[str, Any]) -> frozenset[ChartKey]:
    return frozenset(
        _chart_key(chart) for chart in asked_charts(args) if isinstance(chart, Mapping)
    )


def charts_to_correct(args: Mapping[str, Any], answer: Mapping[str, Any]) -> frozenset[ChartKey]:
    """The charts a failed `make_charts` call refused, when every refusal asks for a correction and
    no chart was past the per-call limit, else empty.
    """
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
    return plan_label or _TOOL_LABELS.get(verb, _UNNAMED_TOOL_LABEL)


def data_phrase(plan: PlannerPlan) -> str | None:
    """A whole states no entities, so it is named first only in a plan of wholes alone."""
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
    """The `PlanDecision` members a switchable decision adds, empty for any other. A scope option
    has the status Search gave it, and the options of a planner decision or a count are all
    "available".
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


# Studio's word for the axis, which its saved cards have.
_AXIS_KINDS = {PROVIDER_AXIS: "provider"}


def decision_kind(
    decision: Decision | None, plan: PlannerPlan, unit_offers: Mapping[str, UnitOffer]
) -> str | None:
    """What `decision` settles, `None` for a kind the wire does not name."""
    if decision is None:
        return None
    fixes = decision.fixes
    kinds = (
        (decision.slot in unit_offers, "unit"),
        (plan_display.count_choice_id(plan, decision) is not None, "count"),
        (
            decision.scope is not None,
            _AXIS_KINDS.get(decision.scope.axis, decision.scope.axis) if decision.scope else None,
        ),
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
    """The members of a unit question's row. Its options are for a client that renders no unit
    picker, and its `chosen` and `alternatives` use the same words.
    """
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
    """Whether Search's default settled `decision` and is its only reason, which the card leaves
    off.
    """
    return (
        decision is not None
        and decision.scope is not None
        and decision.scope.provenance == "default"
        and not decision.scope.line
        and decision.rationale == SEARCH_DEFAULT_RATIONALE
    )


def switchable(decisions: Sequence[PlanDecision]) -> dict[str, PendingChoice]:
    """The choices of the card a switch may name, by choice id: those with another option available
    or partial, or offering another unit, which a switch names by `unit` though no option lists
    it.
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
    """The option's id where the choice lists no option by that id."""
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
    """The `plan.approved` frame, built from the card, so it states what the user saw.
    `changed_from` is the label before the turn's first switch, whichever switch moved the
    choice.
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
    return list(
        dict.fromkeys(
            titles_.card_decision_text(decision.rationale, plan, decision=decision)
            for decision in plan.decisions
            if decision.caveat is not None
        )
    )


def switch_failed(payload: Mapping[str, Any]) -> PlanSwitchFailed | None:
    """The switch that did not apply, on a plan offered again unchanged."""
    failed = payload.get("switch_failed")
    return PlanSwitchFailed.model_validate(failed) if failed else None


# Latest stage first: a batch that mixes them is named by the first.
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
# Calls an agent tool makes as part of its work, shown only when they fail.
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
    """`measure` is what a search said a fetch's `spec_id` reads as."""
    if name == "fetch" and measure:
        return f"Fetching {measure}"
    if name == "make_charts":
        count = len(asked_charts(args))
        return f"Making {count} chart{'s' if count != 1 else ''}"
    if is_canvas_listing(name, args):
        return "Looking at your canvas"
    return _ORCHESTRATOR_TOOL_LABELS.get(name) or step_label(name)


def is_canvas_listing(name: str, args: dict[str, Any]) -> bool:
    return name == "recall" and args.get("part") == "canvas" and not args.get("component_id")


def searched_for(args: dict[str, Any]) -> str | None:
    """What a `search` call looked for, such as "ODA (Kenya), ODA (Uganda)". The model's arguments
    are read before any validation, so a value of the wrong shape counts as absent.
    """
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
    texts = [
        entity_text
        for entity in (entities if isinstance(entities, list) else ())
        if isinstance(entity, Mapping)
        and isinstance(entity_text := entity.get("text"), str)
        and entity_text.strip()
    ]
    return f"{variable} ({', '.join(texts)})" if texts else variable


def _first_and_more(first: str, *, more: int) -> str:
    """`first` cut so that the whole, the count included, fits in `LINE_DETAIL_CAP`."""
    tail = f" \u00b7 +{more} more" if more > 0 else ""
    return f"{cut_at_word(first, LINE_DETAIL_CAP - len(tail))}{tail}"


def _texts(items: object, key: str) -> list[str]:
    texts = (
        item.get(key)
        for item in (items if isinstance(items, list) else ())
        if isinstance(item, Mapping)
    )
    return [text.strip() for text in texts if isinstance(text, str) and text.strip()]


def asks_detail(args: Mapping[str, Any]) -> str | None:
    """The first output the `asks` name, and how many more."""
    asks = _texts(args.get("asks"), "text")
    return _first_and_more(asks[0], more=len(asks) - 1) if asks else None


def charts_detail(args: Mapping[str, Any], *, again: bool) -> str | None:
    """The first title stated and how many more charts there are, led by `again: ` when it redraws
    charts a refusal asked to correct.
    """
    charts = asked_charts(args)
    titles = _texts(charts, "title")
    if not titles:
        return None
    lead = "again: " if again else ""
    return _first_and_more(f"{lead}{titles[0]}", more=len(charts) - 1)


def search_detail(searched: str | None, answer: dict[str, Any]) -> str | None:
    found: list[str] = []
    missed: list[str] = []
    for part in answer.get("parts") or []:
        variable = str(part.get("variable") or "a measure")
        status = part.get("status")
        if status == "definite":
            found.append(str(part.get(SENTENCE_KEY) or variable))
        elif status == "candidates":
            found.append(f"{variable} (more than one reading)")
        elif status in ("no_data", "unsupported"):
            missed.append(_unmet(part, variable))
        else:
            missed.append(f"no match for {variable}")
    outcome = []
    if found:
        outcome.append("Found " + ", ".join(found))
    outcome.extend(missed)
    words = "; ".join(outcome)
    text = " \u00b7 ".join(str(piece) for piece in (searched, words) if piece)
    beside = [part.get("years_beside") for part in answer.get("parts") or []]
    return with_counts(text[:STEP_DETAIL_CAP] or None, beside)


def _unmet(part: Mapping[str, Any], variable: str) -> str:
    return unmet(
        variable,
        status=part.get("status"),
        reason=part.get("reason"),
        warnings=[warning_code(warning) for warning in part.get("warnings") or []],
        departures=[departure.get("code") for departure in part.get("departures") or []],
    )


def search_limits(answer: dict[str, Any]) -> str | None:
    """What limits the answer. Codes, ids and the resolver's warnings, which can name dcids, stay
    out.
    """
    limits: list[str] = []
    for part in answer.get("parts") or []:
        variable = str(part.get("variable") or "a measure")
        status = part.get("status")
        if status == "definite":
            window = part.get("window") or {}
            start, end = window.get("start"), window.get("end")
            if isinstance(start, int) and isinstance(end, int):
                limits.append(f"{part.get(SENTENCE_KEY) or variable}, {year_span(start, end)}")
        elif status == "candidates":
            count = len(part.get("candidates") or [])
            limits.append(f"{variable}: {count} possible readings")
        elif status in ("no_data", "unsupported"):
            limits.append(_unmet(part, variable))
    return "; ".join(limits) or None


def year_span(start: int, end: int) -> str:
    return str(start) if start == end else f"{start}\u2013{end}"


# The lines of a `sources` digest that state facts a reply may quote.
_DOCUMENT_HEADING = re.compile(r"^# (?P<label>.+?) \[[^\]]+\]\s*$")
# The facts run to the last `)` before the line end or the ` -- ` of a description, so a licence
# with parentheses stays whole.
_CATALOGUE_LINE = re.compile(r"^- (?P<label>.+?) \[[^\]]+\](?: \((?P<facts>.*?)\))?(?: -- .*)?$")


class _DocumentFacts(NamedTuple):
    """In the order a capped detail keeps them."""

    counts: list[str]
    named: list[str]
    listing: list[str]


def _document_facts(text: object) -> _DocumentFacts:
    """Descriptions, methodology and notes stay out, so the grounding check reads the figures the
    model may cite.
    """
    facts = _DocumentFacts([], [], [])
    for line in str(text or "").splitlines():
        if line.startswith("DFO holds "):
            facts.counts.append(line)
        elif line.startswith("Coverage:"):
            facts.named.append(line)
        elif heading := _DOCUMENT_HEADING.match(line):
            facts.named.append(heading["label"])
        elif entry := _CATALOGUE_LINE.match(line):
            facts.listing.append(
                f"{entry['label']} ({entry['facts']})" if entry["facts"] else entry["label"]
            )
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
    """Cut at a whole fact. The Studio eval's grounding check reads them."""
    read = _document_facts(answer.get("catalogue") or answer.get("documentation"))
    return _capped_facts([*read.counts, *read.named, *read.listing])


def explain_detail(answer: dict[str, Any]) -> str | None:
    """The catalogue counts, which the Studio eval's grounding check reads."""
    counts = answer.get("counts")
    return None if counts in (None, COUNTS_UNAVAILABLE) else str(counts)


def plan_step_detail(progress: StepProgress) -> str | None:
    """A plan step's running detail. The report's message leads, because the chat shows only the
    opening. `RESULT_RECEIVED` says only that the call returned, so the description shows
    instead. Every frame has the whole detail, since a stream that falls behind keeps only a
    step's latest report.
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
    if len(text) <= cap:
        return text
    if cap < 1:
        return ""
    head = text[:cap]
    words = head.rsplit(" ", 1)[0].rstrip(" ,;:.") if " " in head else ""
    return f"{words or text[: cap - 1]}\u2026"


def cut_sentence(cut: Mapping[str, Any]) -> str:
    """Members are the largest where `ranking` names no other."""
    left_out = [
        f"{count:,} {what}"
        for count, what in (
            (cut.get("other_kinds"), "totals, unallocated amounts or other levels"),
            (cut.get("unvalued"), "with no value"),
        )
        if count
    ]
    ranking = cut.get("ranking", "largest")
    among = f"of {cut['with_a_value']:,} with a value in {cut['period']}"
    drawn = (
        f"The chart shows {cut['drawn']:,} {among}, {ranking}"
        if ranking == ANOTHER_MEASURE
        else f"The chart shows the {cut['drawn']:,} {ranking} {among}"
    )
    if not left_out:
        return f"{drawn}."
    comma = "," if ranking == ANOTHER_MEASURE else ""
    return f"{drawn}{comma} and omits {' and '.join(left_out)}."


def charts_outcome(args: dict[str, Any], answer: dict[str, Any]) -> tuple[StepStatus, str | None]:
    """A `make_charts` result's status: failed when any chart was refused or past the per-call
    limit. A refusal's message is written for the model, so it stays out. The reason leads the
    detail, so the cut falls in a title.
    """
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
