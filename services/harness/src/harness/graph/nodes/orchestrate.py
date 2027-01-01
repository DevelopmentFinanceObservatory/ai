"""The `orchestrate` and `ask` nodes: the agent's runs of the turn, and its question to the user.
The action a run hands off on is the node's edge.
"""

from __future__ import annotations

import logging
from collections.abc import (
    Callable,
    Mapping,
    Sequence,
)
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field, ValidationError, model_validator
from pydantic_ai.messages import ModelResponse
from pydantic_ai.models import Model

from harness.agents.host.events import AgentStatus, GraphEvent
from harness.agents.models.gemini_agent import RecordingState
from harness.agents.orchestrator.agent import Orchestrator
from harness.agents.orchestrator.run import (
    Answered,
    HandBack,
    HandedOff,
    Opening,
    StoredHistory,
    run_orchestrator,
)
from harness.cards.records.text import SearchReading
from harness.cards.units.offer import served_unit, unit_phrase
from harness.cards.units.switch import UnitRefused, UnitResubmitted, resubmit_unit
from harness.graph.nodes.expected_card import CardWatch
from harness.pipeline.answer_digest import recorded_answer_digest
from harness.pipeline.surface.context import current_user_message
from harness.pipeline.surface.tool_surface import ToolSurface
from harness.plan.search.dataset_edit import (
    EditNotAppliedError,
    described_answer,
    described_count,
)
from harness.plan.search.part_reads import count_block
from harness.plan.search.scope_choices import mark_planner_axes
from harness.plan.state.slot import SessionState
from harness.tools.budgets import spend, within
from harness.tools.call import OrchestratorCall
from harness.tools.fetch import gain_reading
from harness.turn.node import Next, Node, NodeCtx, Pause, TurnKey
from harness.turn.price_gate import turn_time_left
from harness.turn.slots.asks import (
    AskOption,
    AskQuestion,
    CarriedRef,
    PendingAsk,
    TurnInput,
    UnitAsk,
    ask_candidates,
    ask_questions,
    resume_answers,
    unit_asks,
)
from harness.turn.slots.budgets import give_plan_for_answer, pending_action
from harness.turn.slots.keys import (
    ORCHESTRATOR_CARRIES_SLOT,
    ORCHESTRATOR_CHAIN_RESET_SLOT,
    ORCHESTRATOR_GIVEN_BACK_ASKS_SLOT,
    ORCHESTRATOR_HISTORY_KEY,
    ORCHESTRATOR_HISTORY_SLOT,
    ORCHESTRATOR_PENDING_KEY,
    ORCHESTRATOR_SEARCHES_SLOT,
    ORCHESTRATOR_SPECS_SLOT,
)
from harness.turn.slots.searches import offers, store_search
from harness.turn.slots.units import (
    held_currency_offers,
    held_part_records,
    record_unit_read,
    record_unit_served,
    settle_unit,
    units_served,
    user_prices,
)
from harness.wire.units import UnitChoice, UnitOffer

logger = logging.getLogger(__name__)


class AgentHandBack(BaseModel):
    """What a node hands the agent through `orchestrate`, and what it answers.

    `answers` names the agent's call the hand-back is the result of: `plan`
    for `plan_done`, `ask_user` for `ask`. None for `seed`'s hand-back, the
    runs, datasets or chip a turn opens with, which answers no call. `text`
    leads the result, and `body` holds its structured fields, which the agent
    reads beside `text` in the call's result (`response`); a seed hand-back
    is text alone. `status` is the line Studio shows while the agent reads
    it, and `failure` the refusal a plan failed with, when one did.
    `written` names the turn state keys the node wrote in reading the
    answer, which reach Studio with the answer (`harness.agents.orchestrator.run.HandBack`);
    the agent reads none of it.
    """

    answers: Literal["plan", "ask_user"] | None
    status: str
    text: str
    body: dict[str, Any] = Field(default_factory=dict)
    failure: dict[str, Any] | None = None
    written: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _body_answers_a_call(self) -> AgentHandBack:
        if self.body and self.answers is None:
            raise ValueError("a seed hand-back is text alone")
        if "result" in self.body:
            raise ValueError("a hand-back's body cannot hold `result`, which holds its text")
        return self

    def response(self) -> dict[str, Any]:
        return {"result": self.text, **self.body}


def turn_id(key: TurnKey) -> str:
    """The id the orchestrator's tools know the turn by, the same on every run of the turn."""
    return f"{key.conversation_id}/{key.turn_index}"


HAND_OFF_EDGES = {"plan": "plan", "ask_user": "ask"}


class CarriedSource(Protocol):
    """Where a `full` turn reads the conversation it extends."""

    def history(self, key: TurnKey) -> Mapping[str, Any] | None:
        """The conversation carried into the turn `key` names: an empty mapping when there is none,
        and `None` when this instance has no state for the conversation.
        """
        ...

    def reset(self, key: TurnKey, reason: str) -> None:
        """Record that the turn's orchestrator opened from the whole digest for `reason`. Called
        before any model call, so a turn whose first call fails logs the opening it sent.
        """
        ...


def orchestrate_node(
    *, orchestrator: Orchestrator, model: Callable[[], Model], carried: CarriedSource
) -> Node[GraphEvent]:
    async def orchestrate(ctx: NodeCtx[GraphEvent], node_input: Any) -> Next:
        """One run of the agent, from the turn's opening or from the `AgentHandBack` that answers
        its `ask_user` or `plan` call.

        The run's first `ToolsAnswered` has that answer, so the node emits nothing else for it. Jev
        is asked only on a turn's first run, since a hand-back is no new question. The conversation
        a `full` turn hands on is the edge's output and is never stored in the turn's state.

        Anything the run raises fails the turn, except that a run with no answer after it drew a
        card ends answered. Raises `RuntimeError` when a hand-back answers a call no conversation
        waits on, or a run handed off with no action recorded.
        """
        hand_back = AgentHandBack.model_validate(node_input) if node_input is not None else None
        if hand_back is None:
            ctx.emit(AgentStatus(text="Reading your question"))
        else:
            ctx.emit(AgentStatus(text=hand_back.status, failure=hand_back.failure))
        opening: Opening | None = None
        history: StoredHistory | None = None
        resumed: HandBack | None = None
        inputs = TurnInput.model_validate(ctx.inputs)
        run_model = model()
        if hand_back is None or hand_back.answers is None:
            carried_history = (
                _carried_opening(ctx, inputs.carried_from, carried, model_name=run_model.model_name)
                if inputs.carried_from is not None
                else None
            )
            opening = Opening(
                question=inputs.message,
                today=datetime.now(UTC).date(),
                canvas_digest=inputs.canvas_digest,
                conversation_digest=(
                    inputs.conversation_tail
                    if carried_history is not None
                    else inputs.conversation_digest
                ),
                seeded=hand_back.text if hand_back is not None else None,
                carried=carried_history,
            )
        else:
            stored = ctx.state.pop(ORCHESTRATOR_HISTORY_KEY, None)
            if stored is None:
                raise RuntimeError(f"no conversation waits on the {hand_back.answers} hand-back")
            history = StoredHistory.model_validate(stored)
            resumed = HandBack(
                answers=hand_back.answers,
                result=hand_back.response(),
                written=tuple(hand_back.written),
            )
        watch = CardWatch(ctx.emit)
        if hand_back is None or hand_back.answers is None:
            watch.ask(current_user_message.get(), earlier=inputs.earlier_questions)
        try:
            run = run_orchestrator(
                orchestrator,
                state=ctx.state,
                turn_id=turn_id(ctx.key),
                model=run_model,
                opening=opening,
                history=history,
                hand_back=resumed,
                conversation_id=ctx.key.conversation_id,
            )
            async for event in run:
                watch.close()
                if isinstance(event, HandedOff):
                    return _handed_off(ctx, event)
                if isinstance(event, Answered):
                    if event.history is not None and inputs.history == "full":
                        ORCHESTRATOR_CARRIES_SLOT.write(ctx.state, True)
                        return Next(
                            "answered",
                            carried_record(event.history, model_name=run_model.model_name),
                        )
                    return Next("answered")
                ctx.emit(event)
        finally:
            watch.close()
        raise RuntimeError("the orchestrator's run ended without its reply or a hand-off")

    return Node(run=orchestrate)


def _carried_opening(
    ctx: NodeCtx[GraphEvent], ref: CarriedRef, carried: CarriedSource, *, model_name: str
) -> StoredHistory | None:
    """The conversation `ref` names, or `None`, when the turn opens from the whole digest and the
    reset is recorded.

    That is when this instance has no state for it, when another model wrote it, since its thought
    signatures are that model's, or when the stored one is another conversation or does not load.
    """
    stored = carried.history(ctx.key)
    reason = "not_in_process"
    if stored is not None:
        reason = "unloadable"
        text = ref.history_in(stored)
        if text is not None and stored.get("model") != model_name:
            reason = "model_changed"
        elif text is not None:
            try:
                return StoredHistory.model_validate_json(text)
            except ValidationError:
                pass
    logger.info(
        "studio history: chain reset conversation_id=%s turn=%d reason=%s",
        ctx.key.conversation_id,
        ctx.key.turn_index,
        reason,
    )
    carried.reset(ctx.key, reason)
    ORCHESTRATOR_CHAIN_RESET_SLOT.write(ctx.state, reason)
    return None


def carried_record(history: StoredHistory, *, model_name: str) -> dict[str, Any]:
    """`history` as the conversation keeps it for the next turn, as JSON text, so a JSONB column
    cannot reorder its keys.

    `tokens` is the largest input plus output any response reported, which the next turn holds to
    `CARRIED_HISTORY_TOKEN_CAP`: a request has every message before it, so the largest call is the
    size of the conversation. It is `None` when no response reported any, which the next turn reads
    as a conversation it cannot size.
    """
    reported = [
        message.usage.input_tokens + message.usage.output_tokens
        for message in history.conversation.messages
        if isinstance(message, ModelResponse)
    ]
    tokens = max(reported, default=0)
    return {
        "history": history.model_dump_json(),
        "tokens": tokens or None,
        "model": model_name,
    }


def _handed_off(ctx: NodeCtx[GraphEvent], handed: HandedOff) -> Next:
    pending = pending_action(ctx.state)
    ctx.state.pop(ORCHESTRATOR_PENDING_KEY, None)
    if pending is None or pending.kind != HAND_OFF_EDGES.get(handed.tool):
        raise RuntimeError(f"the {handed.tool} call handed off with no action of its own recorded")
    ORCHESTRATOR_HISTORY_SLOT.write(ctx.state, handed.history.model_dump(mode="json"))
    return Next(pending.kind, pending.model_dump(mode="json"))


_SETTLED = "Each answered choice is settled. Do not ask it again."


async def _ask(ctx: NodeCtx[GraphEvent], node_input: dict[str, Any]) -> Pause:
    """Put the agent's questions to the user in one pause. A unit question's parts and offer are
    fixed here, so the turn's search results do not change them while the pause is open.
    """
    questions = PendingAsk.model_validate(node_input).questions
    return Pause(
        kind="ask",
        message=questions[0].question,
        payload={"questions": ask_questions(questions, unit_asks(questions, ctx.state))},
    )


def ask_node(*, definition_surface: ToolSurface) -> Node[GraphEvent]:
    async def answered(
        ctx: NodeCtx[GraphEvent], node_input: dict[str, Any], answer: dict[str, Any]
    ) -> Next:
        """Hand the user's `answer` back in the options' words, as the result of the agent's
        `ask_user` call.

        A unit question's answer or skip is read in code first, and each part it covers is re-read
        in that unit. Any other answer gives the turn's plan call back, since the agent goes on with
        an option it may have to plan. The hand-back names the state keys written here, so Studio
        reads a re-read's block before the agent fetches it.
        """
        state = RecordingState(ctx.state)
        questions = PendingAsk.model_validate(node_input).questions
        answers = resume_answers(answer)
        units = unit_asks(questions, state)
        if answers is None and len(questions) == 1 and units[0] is not None:
            answers = {"q1": {"kind": "skipped"}}
        if answers is None:
            # Skipping the whole pause counts as skipping each unit question: its parts go on in the
            # unit it started on.
            for ask in units:
                if ask is not None:
                    await _unit_reply(
                        state, definition_surface, ask, {"kind": "skipped"}, picked=[]
                    )
            replies = [""] * len(questions)
            them = (
                "the question. Do not answer it or search for it"
                if len(questions) == 1
                else "the questions. Do not answer them or search for them"
            )
            closing = (
                f"The user skipped {them}: close the turn in a sentence and ask what else you "
                "can help with."
            )
        else:
            picked = _picked_spec_ids(questions, answers)
            settled = {
                index: await _unit_reply(
                    state,
                    definition_surface,
                    ask,
                    answers.get(f"q{index + 1}") or {"kind": "skipped"},
                    picked=picked,
                )
                for index, ask in enumerate(units)
                if ask is not None
            }
            await _read_picks(OrchestratorCall(state=state, turn_id=turn_id(ctx.key)), picked)
            replies = answer_replies(questions, answers, settled=settled)
            closing = _SETTLED
            # The user answered, and may ask for other outputs than a plan call given back was held
            # to.
            ORCHESTRATOR_GIVEN_BACK_ASKS_SLOT.write(state, None)
            give_plan_for_answer(state)
        if len(questions) == 1:
            lines = [f"You asked the user: {questions[0].question}", *filter(None, replies)]
        else:
            lines = ["You asked the user:"]
            lines += [
                f"{number}. {question.question} {reply}".rstrip()
                for number, (question, reply) in enumerate(zip(questions, replies, strict=True), 1)
            ]
        hand_back = AgentHandBack(
            answers="ask_user",
            status="Reading your answer",
            text="\n".join([*lines, closing]),
            written=list(state.written),
        )
        return Next("next", hand_back.model_dump(mode="json"))

    return Node(run=_ask, resume=answered)


async def _read_picks(call: OrchestratorCall, picked: Sequence[str]) -> None:
    """Give each picked candidate a reading, which a plan then reads.

    A candidate states only its dataset and sentence, so the dataset is described by its id and
    stored as a search's `definite` part is. The read counts as a `fetch`. One that fails, or has no
    budget or time left, leaves the reading a `fetch` of the candidate would give.
    """
    menus = [SearchReading.model_validate(r) for r in ORCHESTRATOR_SEARCHES_SLOT.read(call.state)]
    offered = {c.spec_id: menu for menu in menus for c in menu.candidates}
    for spec_id in dict.fromkeys(one for one in picked if one in offered):
        if spend(call, "fetch") is None:
            try:
                digest = await within(_described_digest(call.state, spec_id), turn_time_left())
            except (EditNotAppliedError, TimeoutError, ValueError) as exc:
                logger.warning("the picked dataset %s was not read: %r", spec_id, exc)
            else:
                menu = offered[spec_id]
                digest["part_digests"][0] |= {"variable": menu.text, "separate": menu.separate}
                store_search(
                    call.state, digest, asked=[menu.asked_roles], held_open=[menu.open_roles]
                )
        gain_reading(call, spec_id)


async def _described_digest(state: SessionState, spec_id: str) -> dict[str, Any]:
    """Raises `EditNotAppliedError` as `described_answer` does, and `ValueError` when the answer
    cannot be read or describes another dataset.
    """
    answer, definition = await described_answer(spec_id)
    held = held_part_records(state)
    if definition is not None:
        held = held.model_copy(update={"definitions": {**held.definitions, spec_id: definition}})
    digest = await recorded_answer_digest(answer, skill_descriptions={}, held=held)
    if [part.get("spec_id") for part in digest["part_digests"]] != [spec_id]:
        raise ValueError("the answer describes another dataset")
    return digest


def answered_unit(offer: UnitOffer, answer: Mapping[str, Any]) -> UnitChoice:
    """The unit the answer names. Any other answer, a skip included, goes on with the unit the
    question started on.
    """
    if answer.get("kind") != "unit":
        return offer.start
    return UnitChoice.model_validate(
        {key: answer.get(key) for key in ("currency", "prices", "base_year")}
    )


async def _unit_reply(
    state: SessionState,
    surface: ToolSurface,
    ask: UnitAsk,
    answer: Mapping[str, Any],
    *,
    picked: Sequence[str],
) -> str:
    """The reply to a unit question: the unit, then a sentence for each part it covers.

    The unit each part is served in decides its prices, as the user's when they picked a unit, and
    as the harness's default, unless a decision is held, when they left it to the agent.
    """
    unit = answered_unit(ask.offer, answer)
    words = unit_phrase(unit, ask.offer)
    lead = (
        f"The user chose {words}."
        if answer.get("kind") == "unit"
        else f"The user left this to you: go on in {words}."
    )
    offered = offers(ORCHESTRATOR_SPECS_SLOT.read(state))
    sentences = [lead]
    for part in ask.parts:
        count = next(
            (
                spec_id
                for spec_id in picked
                if spec_id != part
                and (offer := offered.get(spec_id)) is not None
                and offer.block == part
                and offer.axis == "what"
            ),
            None,
        )
        sentence, read = await _part_in_unit(
            state, surface, part, unit, offer=ask.offer, group=ask.parts[0], count=count
        )
        sentences.append(sentence)
        # The unit it goes on in is not known, so it decides nothing.
        if isinstance(read.result, UnitRefused):
            continue
        served = units_served(state).get(part)
        if served is None or served.unit is None:
            continue
        user_prices(
            state,
            [part, *([count] if count else []), served.spec_id],
            served.unit.model_dump(mode="json", exclude_none=True),
            source="user" if answer.get("kind") == "unit" else "default",
        )
    return " ".join(sentences)


def _latest_reading(state: Any, spec_id: str) -> SearchReading | None:
    for stored in reversed(ORCHESTRATOR_SEARCHES_SLOT.read(state)):
        if stored.get("spec_id") == spec_id:
            return SearchReading.model_validate(stored)
    return None


@dataclass(frozen=True)
class UnitRead:
    """What was done for a part. `target` is the series read, the part or the count picked beside
    it, and `result` is `None` when the part was served in the unit as it stands.
    """

    label: str
    target: str
    served: UnitChoice | None
    result: UnitResubmitted | UnitRefused | None


async def read_part_in_unit(
    state: SessionState,
    surface: ToolSurface,
    part: str,
    unit: UnitChoice,
    *,
    group: str,
    count: str | None = None,
) -> UnitRead:
    """Settle `part` in `unit`: as it stands when served in that unit, else as Search re-reads it.

    With `count`, the count's definition is re-read in place of the part's, leaving out the part's
    scope base, since that compiles the part's count. Both are settled on every path, so the
    question is not asked of them again. A series Search refuses keeps the unit it is served in.
    """
    block = ORCHESTRATOR_SPECS_SLOT.read(state).get(part) or {}
    reading = _latest_reading(state, part)
    label = (reading.text if reading is not None else None) or part
    target, target_block, posted = part, block, reading
    if count is not None and (counted := count_block(block, count)) is not None:
        target, target_block = count, await described_count(count, counted)
        if posted is not None:
            posted = posted.model_copy(update={"scope": None})
    settle_unit(state, part, target)
    served = served_unit(target_block)
    if count is None and served == unit:
        record_unit_served(state, part, part, unit, group=group, chosen=unit)
        return UnitRead(label, target, served, None)
    result = await reread_in_unit(
        state, surface, reading=posted, block=target_block, unit=unit, label=label
    )
    if isinstance(result, UnitRefused):
        record_unit_served(state, part, target, served, group=group, chosen=unit)
        return UnitRead(label, target, served, result)
    record_unit_read(state, part, result.spec_id)
    record_unit_served(state, part, result.spec_id, unit, group=group, chosen=unit)
    return UnitRead(label, target, served, result)


async def reread_in_unit(
    state: SessionState,
    surface: ToolSurface,
    *,
    reading: SearchReading | None,
    block: Mapping[str, Any],
    unit: UnitChoice,
    label: str,
) -> UnitResubmitted | UnitRefused:
    """Search's read, in `unit`, of the series `block` and `reading` stand for. It is settled in the
    unit and stored as the turn's newest reading, while a refusal stores nothing.
    """
    result = await resubmit_unit(
        surface,
        reading=reading,
        block=block,
        unit=unit.model_dump(mode="json", exclude_none=True),
        label=label,
        currencies=held_currency_offers(state),
    )
    if isinstance(result, UnitRefused):
        return result
    settle_unit(state, result.spec_id)
    digest = await recorded_answer_digest(
        {"parts": [dict(result.part)]},
        skill_descriptions={},
        held=held_part_records(state),
    )
    for read in digest.get("part_digests") or ():
        read["variable"] = label
    if reading is not None:
        mark_planner_axes(digest, reading.planner_axes)
    store_search(
        state,
        digest,
        asked=[reading.asked_roles] if reading is not None else (),
        held_open=[reading.open_roles] if reading is not None else (),
    )
    return result


async def _part_in_unit(
    state: SessionState,
    surface: ToolSurface,
    part: str,
    unit: UnitChoice,
    *,
    offer: UnitOffer,
    group: str,
    count: str | None,
) -> tuple[str, UnitRead]:
    """What the agent fetches for `part` in `unit`, in a sentence, with the read."""
    words = unit_phrase(unit, offer)
    read = await read_part_in_unit(state, surface, part, unit, group=group, count=count)
    if read.result is None:
        return f"{read.label} ({part}) is served in {words}: fetch it as it stands.", read
    if isinstance(read.result, UnitRefused):
        served = read.served
        as_served = f", in {unit_phrase(served, offer)}," if served is not None else ""
        return (
            f"Search could not serve {words} for {read.label}: {read.result.reason} Fetch "
            f"{read.target} as served{as_served} and say so.",
            read,
        )
    return (
        f"Search read {read.label} in {words} as {read.result.spec_id}: fetch it in place of "
        f"{read.target}.",
        read,
    )


def answer_replies(
    questions: list[AskQuestion],
    answers: dict[str, dict[str, Any]],
    *,
    settled: Mapping[int, str] | None = None,
) -> list[str]:
    """What the user answered to each question, in order. A question skipped or left unanswered
    gives the first option as the agent's to go on with. `settled` has the replies to unit
    questions, by place.
    """
    replies = []
    for index, question in enumerate(questions):
        if settled and index in settled:
            replies.append(settled[index])
            continue
        answer = answers.get(f"q{index + 1}") or {"kind": "skipped"}
        if answer.get("kind") == "text":
            replies.append(f"The user answered in their own words: {answer['text']}")
            continue
        if answer.get("kind") == "options" and question.options:
            ids = [candidate["spec_id"] for candidate in ask_candidates(question.options)]
            labels = [
                question.options[ids.index(picked)].label
                for picked in answer.get("spec_ids") or ()
                if picked in ids
            ]
            if labels:
                replies.append(f"The user chose: {'; '.join(labels)}")
                continue
        if answer.get("kind") != "option" or not question.options:
            first = question.options[0].label if question.options else None
            replies.append(
                f"The user left this to you. Go on with {first}."
                if first
                else "The user left this to you."
            )
            continue
        place = _picked_place(question, answer)
        option = question.options[place] if place is not None else None
        if option is None:
            replies.append(f"The user chose: {answer.get('spec_id')}")
        elif option.spec_id:
            replies.append(f"The user chose: {option.label} ({option.spec_id})")
        else:
            replies.append(f"The user chose: {option.label}")
    return replies


def _picked_place(question: AskQuestion, answer: Mapping[str, Any]) -> int | None:
    if answer.get("kind") != "option":
        return None
    ids = [candidate["spec_id"] for candidate in ask_candidates(question.options)]
    picked = answer.get("spec_id")
    return ids.index(picked) if picked in ids else None


def _picked(question: AskQuestion, answer: Mapping[str, Any]) -> AskOption | None:
    place = _picked_place(question, answer)
    return question.options[place] if place is not None else None


def _picked_spec_ids(questions: list[AskQuestion], answers: dict[str, dict[str, Any]]) -> list[str]:
    return [
        option.spec_id
        for index, question in enumerate(questions)
        if (option := _picked(question, answers.get(f"q{index + 1}") or {}))
        and option.spec_id is not None
    ]
