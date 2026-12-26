"""Turn ask slots: the turn inputs, the pending ask and plan, and the questions and answers of an agent's ask."""

from __future__ import annotations

import hashlib
from collections.abc import Collection, Mapping, Sequence
from typing import Annotated, Any, Literal, NamedTuple

from pydantic import BaseModel, BeforeValidator, Field

from harness.cards.units.offer import unit_offer
from harness.cards.units.price_decisions import part_key
from harness.plan.model.asks import AskBreakdown
from harness.plan.state.slot import SessionState
from harness.settings import StudioHistory
from harness.turn.slots.keys import ORCHESTRATOR_SPECS_SLOT
from harness.turn.slots.units import definitions_on_record, held_currency_offers, open_parts
from harness.wire.units import UnitOffer


class CarriedRef(BaseModel):
    """The previous turn's conversation a `full` turn opens on, as the
    conversation stores it (`ConversationState.carried_history` in
    `harness.turn.conversation.state`): the number of turns recorded when it
    was stored, and the sha256 of its `StoredHistory` JSON text, in hex."""

    turn: int
    sha256: str

    @classmethod
    def of(cls, *, turn: int, history: str) -> CarriedRef:
        """The reference to `history`, stored as turn `turn` closed."""
        return cls(turn=turn, sha256=hashlib.sha256(history.encode()).hexdigest())

    def history_in(self, carried: Mapping[str, Any] | None) -> str | None:
        """The `StoredHistory` JSON text of `carried`, a stored carried
        conversation, when it is the one this names: the same turn and the
        same text. None otherwise."""
        history = carried.get("history") if carried is not None else None
        if carried is None or carried.get("turn") != self.turn or not isinstance(history, str):
            return None
        return history if CarriedRef.of(turn=self.turn, history=history) == self else None


class TurnInput(BaseModel):
    """What a turn opens with, fixed for the turn: the user's `message`, the
    canvas and conversation digests, as the JSON text the conversation wrote
    and the agent reads, and the seeds slot, the Search results a "... in
    Studio" action handed over (each seed as `harness.graph.seeds.seeds_slot`
    keeps it, or the one reference `harness.wire.requests.TurnRequest.seed_spec`
    also takes). The rest of what a turn opens with, which the orchestrator's
    tools also read, is opening state (`turn_budgets`).

    `history` is the turn's history arm
    (`harness.turn.conversation.usage.TurnUsage.history`), fixed as the turn
    began, so a turn resumed on another process, or after `STUDIO_HISTORY`
    changed, keeps it. A `full` turn's orchestrator hands on
    its conversation once its run closes on the reply
    (`harness.graph.nodes.orchestrate.carried_record`). A `full` turn that
    extends the previous turn's conversation names it as `carried_from`, the
    conversation's one stored copy
    (`harness.turn.conversation.state.ConversationState.carried_history`) by
    reference, and holds the conversation digest's tail
    without its `turns` as `conversation_tail`, which the orchestrator reads
    in place of `conversation_digest`; the planner reads the digest.
    `history` is absent from the dumped inputs when `digest`, and the other
    two when unset.

    `earlier_questions` are the user's own words in the last turns that hold
    any, oldest first
    (`harness.turn.conversation.state.ConversationState.earlier_user_words`),
    absent from the dumped inputs when none do. Only the guess at the cards to
    expect (`harness.graph.nodes.expected_card`) reads them. No agent does.

    `authored_message` is what the user typed, on a turn whose `message` opens with
    a recap of the conversation it continues, and `authored_earlier` the questions
    they typed there, oldest first
    (`harness.wire.requests.TurnRequest.authored`), each cut by
    `harness.turn.conversation.state.cut_words`. Both are absent from the dumped
    inputs when the request sent none. Only the session's title
    (`harness.studio.session_title`) reads them."""

    message: str
    canvas_digest: str | None = None
    conversation_digest: str | None = None
    seeds: list[Any] | dict[str, Any] | None = None
    history: StudioHistory = Field(default="digest", exclude_if=lambda value: value == "digest")
    carried_from: CarriedRef | None = Field(default=None, exclude_if=lambda value: value is None)
    conversation_tail: str | None = Field(default=None, exclude_if=lambda value: value is None)
    earlier_questions: list[str] = Field(default_factory=list, exclude_if=lambda value: not value)
    authored_message: str | None = Field(default=None, exclude_if=lambda value: value is None)
    authored_earlier: list[str] = Field(default_factory=list, exclude_if=lambda value: not value)


class AskOption(BaseModel):
    """One answer `ask_user` offers: its wording and, for a part's candidate, its spec_id."""

    label: str = Field(description="the answer as the user reads it")
    spec_id: str | None = Field(
        default=None,
        description=(
            "for one of a part's candidates, the spec_id the search result gives it; "
            "leave it out for any other answer"
        ),
    )


def ask_options(options: list[Any]) -> list[dict[str, Any]]:
    """The `ask_user` options the model sent as `AskOption` dicts. Gemini
    does not hold a call's arguments to the declaration, so an option sent
    as its bare label reads here as an option without a spec_id."""
    return [{"label": option} if isinstance(option, str) else option for option in options]


class AskQuestion(BaseModel):
    """One question `ask_user` puts to the user, with the answers it offers."""

    question: str = Field(description="the question as the user reads it")
    options: Annotated[list[AskOption], BeforeValidator(ask_options)] = Field(
        default_factory=list,
        description=(
            "the likely answers, at least one; the user may also write their own. Leave it "
            "empty for a unit question, whose answers are filled in for you"
        ),
    )
    unit_of: str | None = Field(
        default=None,
        description="for the unit question of a part that lists `open_prices`, that part's spec_id",
    )
    prices: Literal["current", "constant"] | None = Field(
        default=None,
        description=(
            "for a unit question, the prices a skill prefers the user starts on; leave it out "
            "otherwise"
        ),
    )
    multi_select: bool = Field(
        default=False,
        description=(
            "true when several answers can hold together and the user may tick more than "
            "one; the options are then plain labels, with no spec_id, and no `unit_of`"
        ),
    )


class PendingAsk(BaseModel):
    """`ask_user` asked: the workflow pauses with its questions, in order."""

    kind: Literal["ask"] = "ask"
    questions: list[AskQuestion]


class LeftPart(BaseModel):
    """A part of the user's question a `plan` call leaves out, in the call's words, and why, as
    a clause the user reads."""

    ask: str
    reason: str


class PendingPlan(BaseModel):
    """`plan` asked: the workflow runs the plan path on the brief, holding the
    plan to `asks`, the outputs the user asked for, to `ask_breakdowns`, the
    parties those asks break down by, and to `asks_across_years`, the numbers
    of the asks put to one figure over several years. `left_out` holds the parts of the
    question the call says it does not plan, `None` where those an earlier call stated stand."""

    kind: Literal["plan"] = "plan"
    brief: str
    asks: list[str] = []
    ask_breakdowns: list[AskBreakdown] = []
    asks_across_years: list[int] = []
    left_out: list[LeftPart] | None = None


def prices_question(question: AskQuestion, parts: Collection[str]) -> AskQuestion:
    """`question` with no options when it asks the unit of one of `parts`, the
    readings whose prices are open (`AskQuestion.unit_of`): its answer is a unit,
    which code offers (`unit_asks`)."""
    if question.unit_of is None or question.unit_of not in parts:
        return question
    return question.model_copy(update={"options": []})


class UnitAsk(NamedTuple):
    """A unit question's reach: `parts`, the spec_ids of the readings it covers, the
    one it names first leading, and `offer`, the units every one of them converts into."""

    parts: tuple[str, ...]
    offer: UnitOffer


def unit_asks(questions: Sequence[AskQuestion], state: SessionState) -> list[UnitAsk | None]:
    """For each of `questions`, the reach of a unit question, `None` for any other
    question or for one whose parts share no unit both bases serve.

    A unit question is one whose `unit_of` part's prices are open
    (`harness.turn.slots.units.open_parts`). It covers that part and every other
    part whose prices are open measuring the same thing (equal `harness.cards.units.price_decisions.part_key`),
    and offers what all of them convert into
    (`harness.cards.units.offer.unit_offer`), starting on the prices the
    question prefers (`AskQuestion.prices`).
    """
    parts_open = open_parts(state)
    specs = ORCHESTRATOR_SPECS_SLOT.read(state)
    currencies = held_currency_offers(state)
    definitions = definitions_on_record(state)
    measures = {
        part: part_key(part, block=specs[part], definition_of=definitions)
        for part in parts_open
        if part in specs
    }
    asks: list[UnitAsk | None] = []
    for question in questions:
        part = question.unit_of
        if part is None or part not in parts_open or part not in specs:
            asks.append(None)
            continue
        key = measures.get(part)
        parts = (
            part,
            *(
                other
                for other in parts_open
                if other != part
                and other in specs
                and key is not None
                and measures.get(other) == key
            ),
        )
        offer = unit_offer([specs[p] for p in parts], currencies=currencies, prefer=question.prices)
        asks.append(UnitAsk(parts, offer) if offer is not None else None)
    return asks


def ask_candidates(options: list[AskOption]) -> list[dict[str, str]]:
    """One question's options as the clarify interrupt's candidates: a count
    under its own spec_id, so a pick returns it, and any other answer under
    `o{n}`, its place in the question's list."""
    return [
        {"spec_id": option.spec_id or f"o{index + 1}", "label": option.label}
        for index, option in enumerate(options)
    ]


def ask_questions(
    questions: list[AskQuestion], units: Sequence[UnitAsk | None] = ()
) -> list[dict[str, Any]]:
    """`PendingAsk.questions` as the clarify interrupt's payload entries: each
    under `q{n}`, its place in the call, with its candidates (`ask_candidates`),
    and `multi_select` when the user may tick several. A unit
    question of `units`, by place, carries `unit`: the spec_ids it covers
    (`parts`) and its `offer` as `harness.wire.units.UnitOffer` JSON."""
    entries = []
    for index, question in enumerate(questions):
        entry: dict[str, Any] = {
            "id": f"q{index + 1}",
            "question": question.question,
            "candidates": ask_candidates(question.options),
        }
        if question.multi_select:
            entry["multi_select"] = True
        if (unit := units[index] if index < len(units) else None) is not None:
            entry["unit"] = {
                "parts": list(unit.parts),
                "offer": unit.offer.model_dump(mode="json", exclude_none=True),
            }
        entries.append(entry)
    return entries


def resume_answers(result: Any) -> dict[str, dict[str, Any]] | None:
    """The clarify interrupt's resume value as one answer per question id, or
    None when the user dismissed the whole pause (`{"skip": True}`).

    The value the `/interrupt` route of `harness.studio.routes` resumes a
    clarify with is `{"answers": {question id: answer}}`, each answer
    `{"kind": "option", "spec_id"}`, `{"kind": "options", "spec_ids"}`,
    `{"kind": "unit", "currency", "prices", "base_year"?}`,
    `{"kind": "text", "text"}` or `{"kind": "skipped"}`. Any other value,
    such as the plan card's answer, answers no question.
    """
    if not isinstance(result, dict):
        return {}
    if result.get("skip"):
        return None
    return dict(result.get("answers") or {})
