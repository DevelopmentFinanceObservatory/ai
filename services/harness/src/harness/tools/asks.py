"""The orchestrator's `ask_user` tool, the `plan` and `ask_user` arguments, the refusals that check them, and `removal_reply`."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from types import FunctionType
from typing import TYPE_CHECKING, Any

from common.mcp.echoed_text import quoted_value
from common.mcp.search_gap import Gap
from data_mcp.refusals.codes import ToolErrorCode
from pydantic import BaseModel, Field, field_validator, model_validator

from harness.cards.records.search import SETTLED_STATUSES, unmet, unmet_gap
from harness.cards.records.text import SearchReading
from harness.cards.units.price_decisions import part_key
from harness.pipeline.contracts import HarnessCode, measure_choice
from harness.plan.model.asks import AskBreakdown
from harness.plan.model.requirements import MAX_PLAN_ASKS
from harness.plan.model.text import MAX_ASK_CHARS, cut_user_text
from harness.plan.state.slot import SessionState
from harness.plan.terms.parties import (
    COUNTRY,
    BreakdownWord,
    PartyRole,
    column_party_roles,
    flow_side,
    flow_word,
    party_among,
    party_role,
    without_repeated_country,
    words_for_one_party,
)
from harness.tools.arguments import invalid_arguments
from harness.tools.budgets import failed, spend
from harness.tools.call import HANDED_OFF, OrchestratorCall
from harness.tools.recall import REMOVAL_KEYS, quoted_list
from harness.turn.slots.asks import (
    AskQuestion,
    LeftPart,
    PendingAsk,
    PendingPlan,
    UnitAsk,
    prices_question,
    unit_asks,
)
from harness.turn.slots.budgets import pending_action
from harness.turn.slots.keys import (
    ORCHESTRATOR_ASKED_MENUS_SLOT,
    ORCHESTRATOR_PENDING_SLOT,
    ORCHESTRATOR_SEARCHES_SLOT,
    ORCHESTRATOR_SPECS_SLOT,
)
from harness.turn.slots.units import definitions_on_record, open_parts

if TYPE_CHECKING:
    from harness.tools.build import ToolContext


class AskedOutput(BaseModel):
    """One output the user asked for, the parties it lists one by one, and
    those it totals across."""

    text: str = Field(description="the output in the user's terms, one short line")
    by: list[BreakdownWord] = Field(
        default=[],
        description=(
            "each party the output lists one by one, in the words search takes as "
            'open_roles: ["creditor"] for "debt service by creditor"; or "country", which is '
            "no open_roles word, for a measure with no flow: "
            '["country"] for "inflation by country"; empty for a total '
            "or a figure about named parties. Parties listed together are shown together "
            "in one output; an output per party is an ask per party"
        ),
    )
    over: list[PartyRole] = Field(
        default=[],
        description=(
            "each party the output totals across into one figure: "
            '["donor"] for "total aid from all donors". Such a party stays out of open_roles, '
            "and the search call names the population as an entity"
        ),
    )
    across_years: bool = Field(
        default=False,
        description=(
            "true when the user asked for this output as one figure, or one ranking, that "
            'adds up or averages several years ("the total between 2015 and 2022", "in '
            'total, over all years"). It permits the plan to combine the years and requires '
            "nothing. Leave it false for the year a figure was highest or lowest, which its "
            "yearly figures show, for a change, growth or drop between two years, even beside "
            "each year's figure, for a figure for each year and for one year, and for a total or a "
            "ranking when the user named no years: the years a source holds are not a span "
            "the user asked for"
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _bare_text(cls, value: Any) -> Any:
        """Read an ask sent as its text alone as one with no parties."""
        return {"text": value} if isinstance(value, str) else value

    @field_validator("by")
    @classmethod
    def _country_named_once(cls, by: list[BreakdownWord]) -> list[BreakdownWord]:
        """Drop `country` beside a receiving word, the same party (`without_repeated_country`)."""
        return list(without_repeated_country(by))

    @model_validator(mode="after")
    def _one_party_a_side(self) -> AskedOutput:
        """Refuse a `by` holding two words for one side of a flow.

        One ask is one output, whose flow has one party on each side, so
        "donor" beside "creditor" lists the parties of two flows, each an
        ask of its own. `over` may hold both: it totals, and the plan
        checks each word on its own (`harness.plan.model.asks.AskBreakdown`).
        """
        if shared := words_for_one_party(self.by):
            raise ValueError(
                f"`by` lists {', '.join(shared)}, the same side of a flow: one ask is one "
                "output and a flow has one party on each side, so give each of them an ask "
                "of its own"
            )
        return self

    @model_validator(mode="after")
    def _listed_or_totalled(self) -> AskedOutput:
        """Refuse a party the ask both lists one by one and totals across.

        One ask is one output, whose flow has one party on each side, so two
        words on one side name one party (`harness.plan.terms.parties.same_party`):
        `by: ["donor"]` beside `over: ["creditor"]` lists and totals the
        giving party, and `by: ["country"]` beside `over: ["recipient"]` the
        receiving one (`harness.plan.terms.parties.flow_word`).
        """
        by = [flow_word(word) for word in self.by]
        listed = [
            word for word in dict.fromkeys(self.by) if party_among(flow_word(word), self.over)
        ]
        totalled = [role for role in dict.fromkeys(self.over) if party_among(role, by)]
        if listed:
            raise ValueError(
                f"`by` lists {', '.join(listed)} and `over` totals across "
                f"{', '.join(totalled)}, one party of the flow: an output lists a party one by "
                "one or totals across it, not both"
            )
        return self


def asks_refusal(asks: Sequence[str]) -> dict[str, Any] | None:
    """The refusal of a `plan` call whose `asks` list none or break the
    planner's limits (`harness.plan.model.requirements.MAX_PLAN_ASKS`, `MAX_ASK_CHARS`), or None.

    A plan held to no asks has no ask to license combining a step's years
    (`harness.plan.model.plan.Plan.period_licences`), so a brief lists at least one."""
    problems = []
    if not asks:
        problems.append("asks lists no outputs: list each output the user asked for")
    if len(asks) > MAX_PLAN_ASKS:
        problems.append(
            f"asks lists {len(asks)} outputs, more than {MAX_PLAN_ASKS}: merge outputs the "
            "same figure or chart answers"
        )
    problems += [
        f"ask {number} is empty: name the output or leave it out"
        for number, ask in enumerate(asks)
        if not ask.strip()
    ]
    problems += [
        f"ask {number} runs {len(ask.strip())} characters, more than {MAX_ASK_CHARS}: "
        "name the output in fewer words"
        for number, ask in enumerate(asks)
        if len(ask.strip()) > MAX_ASK_CHARS
    ]
    if not problems:
        return None
    return {
        "refusal": f"plan recorded nothing: {'; '.join(problems)}.",
        "code": ToolErrorCode.REQUEST_INVALID.value,
        "legal": {"asks": [1, MAX_PLAN_ASKS], "ask_chars": [1, MAX_ASK_CHARS]},
    }


def breakdowns_missing(
    call: OrchestratorCall, asks: Sequence[AskedOutput]
) -> dict[str, Any] | None:
    """The refusal of a `plan` call whose asks leave out a party this turn's search held open, or None.

    A party a settled reading asked to hold open (`SearchReading.open_roles`)
    is one the user asked to see one by one or to total across, so some ask
    names it in `by` or in `over`. The turn's readings are of different
    sources, so a `PARTY_ROLES` word keeps its kind of flow: only that word
    names it, and a turn that held "donor" open for aid and "creditor" open
    for debt needs an ask naming each. A role column, held open by a word
    naming a side alone (`harness.plan.terms.parties.open_party`), is named by any word
    on its side (`harness.plan.terms.parties.same_party`): a reading that held `origin`
    open is answered by `by: ["creditor"]`. Each ask by `country` names one receiving
    party no ask names in its own word, so it names none where the readings held more
    of them than there are such asks.
    The refusal names the party as
    its reading does (`_held_party_repair`), under `party` in its `invalid`
    entry. The refusal counts against the turn's
    invalid-call budget (`invalid_arguments`), so a model that disputes it
    cannot call again without end.
    """
    named = [role for ask in asks for role in (*ask.by, *ask.over)]
    held: dict[str, str] = {}
    for stored in ORCHESTRATOR_SEARCHES_SLOT.read(call.state):
        reading = SearchReading.model_validate(stored)
        if reading.status in SETTLED_STATUSES and reading.spec_id:
            text = reading.text or reading.spec_id
            for role in reading.open_roles:
                held.setdefault(role, text)
    unnamed = [
        role
        for role in held
        if not (role in named if party_role(role) == role else party_among(role, named))
    ]
    by_country = sum(COUNTRY in ask.by for ask in asks)
    receiving = {role for role in unnamed if flow_side(role) == "receiving"}
    # The role column, `destination`, is any of the parties on its side.
    if by_country and sum(party_role(role) == role for role in receiving) <= by_country:
        unnamed = [role for role in unnamed if role not in receiving]
    problems = [
        (
            {"loc": "asks", "type": "breakdown_missing", "party": column_party_roles(role)},
            f"asks: this turn's search held {column_party_roles(role)} open for {text!r}, and "
            f"no ask names it; {_held_party_repair(role)}"
            + (_NOT_THE_COUNTRY if COUNTRY in named and flow_side(role) == "giving" else ""),
        )
        for role, text in ((role, held[role]) for role in unnamed)
    ]
    return invalid_arguments(call, "plan", problems) if problems else None


# Added where an ask by `country` leaves out the party giving the flow: adding that
# party beside `country` would list every pair of the two.
_NOT_THE_COUNTRY = (
    '. "country" names the side receiving the flow, so where that ask lists each party '
    'giving it, put the party in place of "country"'
)


def _held_party_repair(role: str) -> str:
    """What a `plan` call adds to its asks to name `role`, a party a search reading held open.

    A `PARTY_ROLES` word is the party to add. A role column
    (`harness.plan.terms.parties.open_party`) holds a different party in each kind of
    flow, so the repair lists the column's parties
    (`harness.plan.terms.parties.column_party_roles`) for the one this flow has.
    """
    parties = column_party_roles(role).split("/")
    if len(parties) == 1:
        return (
            f'add "{role}" to the `by` of the ask whose answer lists each {role}, or to the '
            f"`over` of the ask whose answer totals across every {role}"
        )
    return (
        f"add the one of {', '.join(f'"{party}"' for party in parties)} this flow has to the "
        "`by` of the ask whose answer lists each of them, or to the `over` of the ask whose "
        "answer totals across them"
    )


class LeftOutPart(BaseModel):
    """One part of the user's question the `plan` call does not plan."""

    text: str = Field(description="the part in the user's words, one short line")
    why: str = Field(description="why it is left out, as a short clause the user reads")
    search: str = Field(
        default="",
        description="the variable a search sent for it, word for word; empty when none did",
    )

    @field_validator("text", "why")
    @classmethod
    def _stated(cls, value: str) -> str:
        """The words as the card quotes them, cut to an ask's length. Blank ones are refused."""
        if not (words := value.strip().rstrip(".")):
            raise ValueError("say it in words")
        return cut_user_text(words, MAX_ASK_CHARS)


def parts_left_out(state: SessionState, parts: Sequence[LeftOutPart]) -> list[LeftPart]:
    """Each of `parts` with why: what search answered for the variable it names, where the
    turn's newest reading of those words found no data, else the call's own reason."""
    newest = {
        reading.text.strip().casefold(): reading
        for stored in ORCHESTRATOR_SEARCHES_SLOT.read(state)
        if (reading := SearchReading.model_validate(stored)).text
    }
    return [
        LeftPart(
            ask=part.text,
            reason=_search_reason(newest.get(part.search.strip().casefold())) or part.why,
        )
        for part in parts
    ]


def _search_reason(reading: SearchReading | None) -> str | None:
    """Why `reading` has no series, `None` where it found one. A part Search could not read
    (`category` `unresolved`) says nothing of what DFO holds."""
    if reading is None or reading.status not in ("no_data", "unsupported"):
        return None
    if reading.category == "unresolved":
        return f"search found no match for {reading.text}"
    status, reason = reading.status, reading.refusal_code
    warnings = [warning.code for warning in reading.warnings]
    found = unmet(
        str(reading.text),
        status=status,
        reason=reason,
        warnings=warnings,
        departures=[departure.code for departure in reading.departures],
    )
    gap = unmet_gap(status=status, reason=reason, warnings=warnings)
    return f"search found {found}" if gap in (Gap.NO_DATA, Gap.NOT_SUPPORTED) else found


def ask_breakdowns(asks: Sequence[AskedOutput]) -> list[AskBreakdown]:
    """The parties each ask lists in `by` and totals across in `over`, by number, for the asks that name any."""
    return [
        AskBreakdown(
            ask=number, by=tuple(dict.fromkeys(ask.by)), over=tuple(dict.fromkeys(ask.over))
        )
        for number, ask in enumerate(asks)
        if ask.by or ask.over
    ]


def asks_across_years(asks: Sequence[AskedOutput]) -> list[int]:
    """The numbers of the asks that set `across_years`."""
    return [number for number, ask in enumerate(asks) if ask.across_years]


def _named_spec_ids(call: OrchestratorCall) -> set[str]:
    """Every spec_id this turn's search results named: each part's own and each
    candidate's (`ORCHESTRATOR_SPECS_KEY`), and each other count a part's result
    offers (`measure_choice`)."""
    specs = ORCHESTRATOR_SPECS_SLOT.read(call.state)
    named = set(specs)
    for block in specs.values():
        named.update(
            alternative["spec_id"]
            for alternative in measure_choice(block or {}).get("alternatives") or ()
        )
    return named


# The questions one `ask_user` call may put to the user in one pause.
MAX_ASK_QUESTIONS = 3


def _questions_refusal(
    questions: list[AskQuestion],
    named: set[str],
    parts: Collection[str] = (),
    measures: Mapping[str, str | None] | None = None,
    units: Sequence[UnitAsk | None] = (),
) -> dict[str, Any] | None:
    """The refusal of an `ask_user` call that asks no question or more than
    `MAX_ASK_QUESTIONS`, asks a question with no option, asks the unit of a
    part that is none of `parts`, the spec_ids of the readings whose prices
    are open (`harness.turn.slots.units.open_parts`), asks one part's unit, or
    the units of two parts measuring the same thing over other windows
    (equal `measures`, `harness.cards.units.price_decisions.part_key`), in two
    questions, asks a unit no currency serves in both prices for the parts
    it covers (`units`, `harness.turn.slots.asks.unit_asks`), offers a spec_id
    no search result this turn named (`_named_spec_ids`), or offers one
    spec_id on two options of the call, or lets the user tick several
    (`AskQuestion.multi_select`) of options that carry a spec_id or of a unit
    question; None when it asks well. `questions`
    hold the options a unit question is given
    (`harness.turn.slots.asks.prices_question`)."""
    options = [option for question in questions for option in question.options]
    spec_ids = [option.spec_id for option in options if option.spec_id is not None]
    problems = []
    if not 1 <= len(questions) <= MAX_ASK_QUESTIONS:
        problems.append(
            f"it asks {len(questions)} questions, and ask_user takes 1 to {MAX_ASK_QUESTIONS}"
        )
    problems += [
        f"question {question.question!r} asks the unit of {question.unit_of}, which lists no "
        "`open_prices` this turn"
        for question in questions
        if question.unit_of is not None and question.unit_of not in parts
    ]
    problems += [
        f"question {question.question!r} lets the user tick several, so it offers labels only: "
        "no spec_id on an option and no `unit_of`"
        for question in questions
        if question.multi_select
        and (question.unit_of is not None or any(o.spec_id for o in question.options))
    ]
    priced = [question.unit_of for question in questions if question.unit_of is not None]
    problems += [
        f"{part} is priced by more than one question"
        for part in sorted(set(priced))
        if priced.count(part) > 1
    ]
    by_measure: dict[str, set[str]] = {}
    for part in priced:
        if (key := (measures or {}).get(part)) is not None:
            by_measure.setdefault(key, set()).add(part)
    problems += [
        f"{' and '.join(sorted(same))} measure one thing over other years, so one unit "
        "question covers them"
        for same in by_measure.values()
        if len(same) > 1
    ]
    problems += [
        f"question {question.question!r} offers no option"
        for question in questions
        if not question.options and question.unit_of is None
    ]
    problems += [
        f"question {question.question!r} asks the unit of {question.unit_of}, and no currency "
        "serves both current and constant prices for every part it covers"
        for index, question in enumerate(questions)
        if question.unit_of in parts
        and not question.options
        and (units[index] if index < len(units) else None) is None
    ]
    problems += [
        f"option {option.label!r} carries {option.spec_id}, which no search result named this turn"
        for option in options
        if option.spec_id is not None and option.spec_id not in named
    ]
    problems += [
        f"{spec_id} is on more than one option"
        for spec_id in sorted(set(spec_ids))
        if spec_ids.count(spec_id) > 1
    ]
    if not problems:
        return None
    return {
        "refusal": f"ask_user asked nothing: {'; '.join(problems)}.",
        "code": ToolErrorCode.REQUEST_INVALID.value,
        "legal": {"spec_ids": sorted(named)},
    }


def pend(call: OrchestratorCall, action: PendingAsk | PendingPlan) -> dict[str, Any]:
    """Record `action` as the turn's pending action, unless one is pending.

    A recorded action ends the agent's run on the call, which waits deferred
    for its hand-back (`harness.agents.orchestrator.agent`): the planner's result or the
    user's answer becomes the call's result. The refusal of a second hand-off
    goes back to the model.
    """
    pending = pending_action(call.state)
    if pending is not None:
        return failed(
            HarnessCode.HAND_OFF_PENDING,
            f"This turn is already waiting on {pending.kind}; one hand-off per turn. "
            "End your turn now.",
        )
    ORCHESTRATOR_PENDING_SLOT.write(call.state, action.model_dump(mode="json"))
    return {
        "status": "Recorded. End your turn now; the result replaces this record.",
        HANDED_OFF: action.kind,
    }


def removal_reply(answer: Mapping[str, Any]) -> str | None:
    """The reply to a turn whose only call was `remove_cards`, written from
    the call's `answer`: each card taken off and each pinned card kept, by
    title, and how the user unpins a kept one. None for an answer that holds
    anything else (a refusal, `already_off`, `not_in_conversation`) or names
    no card, which the model answers instead."""
    if not answer.keys() <= REMOVAL_KEYS:
        return None
    removed = answer.get("removed") or []
    kept = answer.get("kept_pinned") or []
    titles = answer.get("titles") or {}
    if not (removed or kept) or any(cid not in titles for cid in [*removed, *kept]):
        return None
    sentences: list[str] = []
    if removed:
        sentences.append(f"I took {quoted_list([titles[cid] for cid in removed])} off the canvas.")
    if len(kept) == 1:
        sentences.append(
            f"{quoted_value(titles[kept[0]], cap=False)} is pinned, so it stays. "
            "To remove it, choose Unpin from "
            "Canvas in its menu, then ask again."
        )
    elif kept:
        sentences.append(
            f"{quoted_list([titles[cid] for cid in kept])} are pinned, so they stay. To remove "
            "one, choose Unpin from Canvas in its menu, then ask again."
        )
    return " ".join(sentences)


def build_ask_user(ctx: ToolContext) -> FunctionType:
    """The orchestrator's `ask_user` tool over `ctx`."""

    def ask_user(questions: list[AskQuestion], call: OrchestratorCall) -> dict[str, Any]:
        """Ask the user one to three questions before going on, with the likely
        answers to each. The user sees them together in one pause and answers
        each by picking an option, writing their own answer, or leaving it to
        you.

        Ask only what changes the answer. Each question offers at least one
        option. An option for one of a part's candidates carries the spec_id
        the search result gives it, and the answer names that spec_id when
        the user picks it. Each spec_id goes on one option. A unit question
        names its part in `unit_of`, and its answers are filled in for you.
        Set `multi_select` when several answers can hold together; its options
        are labels only, with no spec_id.
        End your turn after calling ask_user. Every answer comes back as this
        call's result.
        """
        parts = open_parts(call.state)
        questions = [prices_question(question, parts) for question in questions]
        blocks = ORCHESTRATOR_SPECS_SLOT.read(call.state)
        definitions = definitions_on_record(call.state)
        refused = _questions_refusal(
            questions,
            _named_spec_ids(call),
            parts,
            {
                part: part_key(part, block=blocks[part], definition_of=definitions)
                for part in parts
                if part in blocks
            },
            unit_asks(questions, call.state),
        )
        if refused:
            return refused
        spent = spend(call, "ask_user")
        if spent:
            return spent
        pended = pend(call, PendingAsk(questions=list(questions)))
        if HANDED_OFF in pended:
            readings = map(
                SearchReading.model_validate, ORCHESTRATOR_SEARCHES_SLOT.read(call.state)
            )
            ORCHESTRATOR_ASKED_MENUS_SLOT.write(
                call.state, [c.spec_id for r in readings if r.users_choice for c in r.candidates]
            )
        return pended

    return ask_user
