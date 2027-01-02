"""What one planner tool call reads of its turn."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final, Literal, NamedTuple, Protocol

from harness.agents.planner.submit.alignment.bases import Admission, Combination, ReferralAnswers
from harness.agents.planner.submit.chain import PROPOSE_PLAN as PROPOSE_PLAN_PROPOSER
from harness.agents.planner.submit.pins import COMBINATION_OPTIONS, COMBINE_OPTION
from harness.cards.plan_card.display import DECISION_CHOICE_PREFIX, decision_option_id
from harness.pipeline.evidence.units import PriceBasis
from harness.pipeline.prices import (
    PRICES_BY_LABEL,
    PRICES_OPTIONS,
    PRICES_PICKS,
    PRICES_SLOT_PREFIX,
    UNIT_ROWS_SLOT,
    USER_PRICES_SLOT_PREFIXES,
    PricesAnswers,
    PricesChoice,
    answer_measure_key,
    prices_slot,
    save_absorbed_rows,
)
from harness.pipeline.results import ProblemCode
from harness.pipeline.translation.discovery.log import load_log
from harness.pipeline.translation.referral import clear_referral
from harness.plan.model.plan import DecisionPick
from harness.plan.model.requirements import Unit, UnsupportedOperation
from harness.plan.search.alternatives import answered_part
from harness.plan.state.held_plan import decision_pick, keep_found_sources, load_plan, save_plan
from harness.plan.state.plan_slots import (
    ALIGNMENTS_SLOT,
    PIN_SOURCES_SLOT,
    PIN_VERDICTS_SLOT,
    PLAN_ROUNDS_SLOT,
    WINDOWED_PINS_SLOT,
    OwedAsk,
    earlier_blocks,
    record_optional_decline,
    record_reduction_refused_asks,
    record_unsupported,
)
from harness.plan.state.slot import SessionState, Slot
from harness.plan.texts import PLANNER_ASK
from harness.turn.slots.asks import resume_answers
from harness.turn.slots.units import ServedUnit, unit_reads, units_served

# How many records of the turn's transcript the call that recorded the plan on record read. A step
# from a later record came after the plan.
PLAN_READ_STATE_KEY = "planner:plan_read"
PLAN_READ_SLOT: Final[Slot[object, int]] = Slot(PLAN_READ_STATE_KEY)


class Step(NamedTuple):
    """One step of a session's history, as the readers of what the user answered walk it.

    `message` is a message the user typed into the session, which the
    planner adapter's own messages are not (`harness.agents.planner.session`).
    `call` is an ask, the planner's own (`PLANNER_ASK`) or a pause the turn
    put to the user, with its id and `args`. `answer` is a response to one,
    with its id, the `args` of the nearest preceding call sharing that id
    (`None` when none precedes it) and the response body.
    `response` is any other tool's response, with its `name` and body.
    `record` is the position in the turn's transcript of the record the step
    was read from (`harness.agents.planner.session.session_steps`), which places it before
    or after the plan on record was recorded (`PLAN_READ_STATE_KEY`).
    """

    kind: Literal["message", "call", "answer", "response"]
    call_id: str | None = None
    args: dict[str, Any] | None = None
    body: Mapping[str, Any] = MappingProxyType({})
    name: str | None = None
    record: int = 0


class PlannerCall(Protocol):
    """One planner tool call. `steps` span the session: an ask is answered on a later call."""

    @property
    def state(self) -> SessionState: ...

    @property
    def call_id(self) -> str | None: ...

    def steps(self) -> Sequence[Step]: ...

    def records_read(self) -> int: ...


def candidate_ids(candidates: Any) -> frozenset[str]:
    return frozenset(
        str(candidate["spec_id"])
        for candidate in candidates or []
        if isinstance(candidate, dict) and candidate.get("spec_id")
    )


def _offered_candidates(args: dict[str, Any]) -> dict[str, frozenset[str]]:
    """The candidates an ask's `args` offered, by the id of the question that offered them.

    A `PLANNER_ASK` call has them flat, for the one question `q1`. The pause the graph's `ask` node
    puts to the user nests them under `args["payload"]`, by question, or for `q1` where the payload
    has no `questions`.
    """
    return {
        question_id: candidate_ids(candidates)
        for question_id, candidates in _question_candidates(args).items()
    }


def _question_candidates(args: dict[str, Any]) -> dict[str, Any]:
    candidates = args.get("candidates")
    payload = args.get("payload")
    payload = payload if isinstance(payload, dict) else {}
    if not candidates and payload.get("questions"):
        return {
            str(question["id"]): question.get("candidates")
            for question in payload["questions"]
            if isinstance(question, dict) and question.get("id")
        }
    return {"q1": candidates or payload.get("candidates")}


def prices_chosen(call: PlannerCall) -> dict[str, PricesChoice]:
    """The prices the user picked answering asks, by the part each prices.

    A new answer pricing the same measure replaces or releases every choice for that measure; a skip
    does not. A typed message or an amendment of the approval card releases every choice.

    A prices refusal that sends the planner to the user binds to its part only the next ask with
    `PRICES_OPTIONS` that reached the user; any other `propose_plan` response clears it, so no later
    ask is read as that one. A choice from such an ask or from a switch on the plan card is marked
    `asked`, so the planner does not ask it again.
    """
    return dict(prices_answers(call).chosen)


def prices_answers(call: PlannerCall) -> PricesAnswers:
    """`prices_chosen` over `call`, with the parts whose choice was set after the plan on record was
    recorded (`fresh`), and whether a typed message or an amendment came after it (`released`).

    With no plan recorded this turn, every step counts as after it. A skip that only marks a choice
    `asked` does not make it fresh.
    """
    earlier = earlier_blocks()
    measures: dict[str, str | None] = {}
    for spec_id, source in PIN_SOURCES_SLOT.read(call.state).items():
        part = source.answer or answered_part(source.spec_block(spec_id, earlier))
        if part is not None:
            measures[spec_id] = answer_measure_key(part, source.definition)
    reads = unit_reads(call.state)
    served = units_served(call.state)
    since = plan_read(call.state)
    chosen: dict[str, PricesChoice] = {}
    refused: str | None = None
    asked: dict[str, str] = {}
    offered = [dict(option) for option in PRICES_OPTIONS]
    fresh: set[str] = set()
    released = False
    after = False

    def choose(part: str, choice: PricesChoice) -> None:
        # A choice set again, even to what it was, is a new answer.
        chosen[part] = choice
        if after:
            fresh.add(part)

    for step in call.steps():
        after = step.record >= since
        if step.kind == "message":
            chosen.clear()
            refused = None
            released = released or after
        elif step.kind == "response":
            if step.name == PROPOSE_PLAN_PROPOSER.call:
                refused = _prices_refused(step.body)
        elif step.kind == "call":
            if refused is not None and (step.args or {}).get("options") == offered:
                asked[str(step.call_id)], refused = refused, None
        elif _is_amendment(step.body):
            chosen.clear()
            released = released or after
        elif (switched := prices_switched(step.body)) is not None:
            part, basis = switched
            if _switch_stands(call.state, part, basis):
                _release_measure(chosen, part, measures)
                choose(part, PricesChoice(basis, asked=True))
        elif step.call_id in asked:
            part = asked.pop(step.call_id)
            answer = _answers(step.body.get("result")).get("q1") or {}
            basis = PRICES_PICKS.get(str(answer.get("spec_id")))
            if answer.get("kind") == "option" and basis is not None:
                _release_measure(chosen, part, measures)
                choose(part, PricesChoice(basis, asked=True))
            elif _said(answer):
                _release_measure(chosen, part, measures)
            elif part in chosen and chosen[part].prices == "constant":
                chosen[part] = chosen[part]._replace(asked=True)
        else:
            _priced_answers(
                step.args or {},
                step.body,
                chosen,
                measures,
                reads=reads,
                served=served,
                choose=choose,
            )
    return PricesAnswers(chosen, frozenset(fresh.intersection(chosen)), released=released)


def plan_read(state: SessionState) -> int:
    read = PLAN_READ_SLOT.read(state)
    return read if isinstance(read, int) else 0


def prices_switched(body: Mapping[str, Any]) -> tuple[str, PriceBasis] | None:
    result = body.get("result")
    switch = result.get("switch") if isinstance(result, dict) else None
    if not isinstance(switch, dict):
        return None
    slot = str(switch.get("choice_id")).removeprefix(DECISION_CHOICE_PREFIX)
    if not slot.startswith(PRICES_SLOT_PREFIX):
        return None
    basis = next(
        (
            basis
            for label, basis in PRICES_BY_LABEL.items()
            if decision_option_id(label) == switch.get("option_id")
        ),
        None,
    )
    return (slot.removeprefix(PRICES_SLOT_PREFIX), basis) if basis is not None else None


def _switch_stands(state: Any, part: str, basis: PriceBasis) -> bool:
    """Whether a switch of `part`'s prices row to `basis` is in force: its replan is under way, or
    the plan on record states the switched prices. After a refused or stopped replan neither is
    so, and the prices stay as the card shows them.
    """
    slot = prices_slot(part)
    pick = decision_pick(state)
    if pick is not None and pick.slot == slot:
        return True
    plan = load_plan(state)
    return plan is not None and any(
        d.slot == slot and d.fixes is not None and d.fixes.prices == basis for d in plan.decisions
    )


def _release_measure(
    chosen: dict[str, PricesChoice], part: str, measures: Mapping[str, str | None]
) -> None:
    key = measures.get(part)
    for priced in [p for p in chosen if p == part or (key is not None and measures.get(p) == key)]:
        del chosen[priced]


def _prices_refused(body: Mapping[str, Any]) -> str | None:
    """The part named by a prices refusal that sends the planner to the user, or `None`."""
    detail = body.get("detail")
    action = body.get("action")
    if not (
        isinstance(detail, dict)
        and isinstance(action, dict)
        and action.get("call") == PLANNER_ASK
        and str(detail.get("slot")).startswith(USER_PRICES_SLOT_PREFIXES)
    ):
        return None
    part = detail.get("part")
    return part if isinstance(part, str) else None


def _priced_answers(
    args: dict[str, Any],
    body: Mapping[str, Any],
    chosen: dict[str, PricesChoice],
    measures: Mapping[str, str | None],
    *,
    reads: Mapping[str, Sequence[str]],
    served: Mapping[str, ServedUnit],
    choose: Callable[[str, PricesChoice], None],
) -> None:
    """Record in `chosen`, through `choose`, what one clarify response says of each part its call
    priced.

    A unit question sets each part to the unit its series is served in (`served`), which may differ
    from the unit answered where Search refused that one. A part with a served series whose unit
    cannot be stated takes no choice. A part with none recorded, from a turn paused before the `ask`
    node recorded one, takes the prices of the answer. A skip of a lone unit question takes the
    prices its chips started on; a skip of a whole pause of several sets none.
    """
    result = body.get("result")
    answers = _answers(result)
    units = _unit_questions(args)
    lone = len(_question_candidates(args)) == 1
    answered = result is not None and (resume_answers(result) is not None or lone)
    for question_id, unit in units.items() if answered else ():
        prices = _unit_prices(unit, answers.get(question_id))
        parts = [str(part) for part in unit.get("parts") or ()]
        # The parts share one measure, so release them all before setting any, or releasing one part
        # would drop the choice just set for another.
        for part in parts:
            _release_measure(chosen, part, measures)
        for part in parts:
            if (fetched := served.get(part)) is not None:
                if fetched.unit is not None:
                    choose(
                        part,
                        PricesChoice(
                            fetched.unit.prices,
                            fetched.spec_id,
                            unit=fetched.unit,
                            group=fetched.row,
                        ),
                    )
            elif prices is not None:
                for priced in (part, *reads.get(part, ())):
                    choose(priced, PricesChoice(prices))


def _unit_questions(args: dict[str, Any]) -> dict[str, Mapping[str, Any]]:
    payload = args.get("payload")
    questions = payload.get("questions") if isinstance(payload, dict) else None
    return {
        str(question["id"]): question["unit"]
        for question in questions or ()
        if isinstance(question, dict)
        and question.get("id")
        and isinstance(question.get("unit"), dict)
    }


def _unit_prices(unit: Mapping[str, Any], answer: object) -> PriceBasis | None:
    if isinstance(answer, dict) and answer.get("kind") == "unit":
        prices = answer.get("prices")
    else:
        prices = ((unit.get("offer") or {}).get("start") or {}).get("prices")
    match prices:
        case "current":
            return "current"
        case "constant":
            return "constant"
    return None


def _answers(result: object) -> dict[str, dict[str, Any]]:
    return {} if result is None else resume_answers(result) or {}


def _picks(result: object, offered: dict[str, frozenset[str]]) -> tuple[str, ...]:
    return tuple(
        str(answer["spec_id"])
        for question_id, answer in _answers(result).items()
        if isinstance(answer, dict)
        and answer.get("kind") == "option"
        and str(answer.get("spec_id")) in offered.get(question_id, frozenset())
    )


def _answered_calls(call: PlannerCall) -> Iterator[tuple[dict[str, Any], object]]:
    """Each answer with the nearest preceding call sharing its id, whose offer it answers."""
    for step in call.steps():
        if step.kind == "answer" and step.args is not None:
            yield step.args, step.body.get("result")


def elected_spec_ids(call: PlannerCall) -> frozenset[str]:
    """Every spec_id the user chose answering an ask, which makes a measure decision the user's.

    An offered candidate is no election: only a pick in the answer paired with the ask counts, and
    an ask with no answer yet contributes nothing.
    """
    elected: set[str] = set()
    for args, result in _answered_calls(call):
        elected.update(_picks(result, _offered_candidates(args)))
    return frozenset(elected)


def _said(answer: object) -> str:
    if not isinstance(answer, dict):
        return ""
    key = {"option": "spec_id", "text": "text"}.get(answer.get("kind"))
    value = answer.get(key) if key else None
    return value.strip() if isinstance(value, str) else ""


def _is_answer(body: Mapping[str, Any]) -> bool:
    """Whether an ask's response body has something the user said: a pick or free text. A body with
    no `result` is a call the tool rejected. A dismissal and a question left to the planner are
    the user declining to choose, and blank text says nothing.
    """
    return any(_said(answer) for answer in _answers(body.get("result")).values())


def _is_amendment(body: Mapping[str, Any]) -> bool:
    result = body.get("result")
    amendment = result.get("amendment") if isinstance(result, dict) else None
    return isinstance(amendment, str) and bool(amendment.strip())


def user_spoke_since_recorded(call: PlannerCall, version: int) -> bool:
    """Whether the user has said something since plan `version` was recorded: an answer, an
    amendment of the approval card, or a message. A refusal, a skip and a referral do not count.

    The first `propose_plan` response with `version` marks the recording; a later one repeating the
    version is a bare retry and moves no mark. A plan with no recording response in this turn's
    transcript was recorded before the message that opened the turn, so this answers `True`.
    """
    last: object = None
    recorded = False
    spoke = False
    for step in call.steps():
        if step.kind == "message":
            # A message before the mark counts for nothing: setting the mark clears it.
            spoke = True
        elif step.kind == "response":
            if (
                step.name == PROPOSE_PLAN_PROPOSER.call
                and "version" in step.body
                and step.body["version"] != last
            ):
                last = step.body["version"]
                recorded, spoke = last == version, False
        elif step.kind == "answer" and recorded:
            spoke = spoke or _is_answer(step.body) or _is_amendment(step.body)
    return spoke or not recorded


def answered_since_referral(call: PlannerCall) -> bool:
    return answers_since_referral(call).answered


def steps_since_released(steps: Iterable[Step]) -> list[Step]:
    """`steps` after the last one that releases the user's earlier picks to the planner."""
    kept: list[Step] = []
    for step in steps:
        if step.kind == "message" or (step.kind == "answer" and _is_amendment(step.body)):
            kept.clear()
        else:
            kept.append(step)
    return kept


def standing_picks(call: PlannerCall) -> dict[str, frozenset[str]]:
    """The spec_ids the user picked and has not taken back, in answer order, each with every id its
    question offered.

    An answered ask replaces every earlier pick among the ids it offered, so a free-text answer
    releases the reading to the planner.
    """
    standing: dict[str, frozenset[str]] = {}
    for step in steps_since_released(call.steps()):
        if step.kind != "answer" or step.args is None or not _is_answer(step.body):
            continue
        asked = _offered_candidates(step.args)
        offered = {spec_id for ids in asked.values() for spec_id in ids}
        picks = _picks(step.body.get("result"), asked)
        standing = {pick: among for pick, among in standing.items() if pick not in offered}
        for pick in picks:
            standing[pick] = next(ids for ids in asked.values() if pick in ids)
    return standing


def answers_since_referral(call: PlannerCall) -> ReferralAnswers:
    """What the user answered to asks raised after the planner saw the translator's referral.

    An ask raised before the referral, a call the tool rejected and a skip do not count: a skip is
    the user declining to choose, which the planner may not substitute for. An ask with no answer, a
    skip included, leaves every id it offered unanswered.

    A response that recorded a version ends the referral and starts the one its `translation` names,
    if any. A refused proposal leaves it, so the user's answer stands for the retry. With no
    referral on record the result is no answer. `picked_ever` outlasts later translations.
    """
    answered = False
    referral: tuple[object, object] | None = None
    asks: dict[str, dict[str, frozenset[str]]] = {}
    replied: set[str] = set()
    picked: list[str] = []
    for step in call.steps():
        if step.kind == "call":
            if referral is not None:
                asks[str(step.call_id)] = _offered_candidates(step.args or {})
        elif step.kind == "answer":
            call_id = step.call_id
            if call_id is None or call_id not in asks:
                continue
            if "result" not in step.body:
                del asks[call_id]
                continue
            if not _is_answer(step.body):
                continue
            answered = True
            replied.add(call_id)
            picked.extend(_picks(step.body.get("result"), asks[call_id]))
        elif "translation" in step.body:
            translation = step.body["translation"]
            referral = (
                (translation.get("kind"), translation.get("requirement_id"))
                if isinstance(translation, dict) and "kind" in translation
                else None
            )
            answered = False
            asks.clear()
            replied.clear()
            picked.clear()
    unanswered = frozenset(
        spec_id
        for call_id, offered in asks.items()
        if call_id not in replied
        for spec_ids in offered.values()
        for spec_id in spec_ids
    )
    return ReferralAnswers(
        answered=answered,
        picked=tuple(picked),
        unanswered=unanswered,
        picked_ever=standing_picks(call),
    )


def _refused_combination(body: Mapping[str, Any]) -> Combination | None:
    if body.get("code") != ProblemCode.COMBINATION_UNASKED.value:
        return None
    detail = body.get("detail")
    if not isinstance(detail, dict):
        return None
    requirement_id = detail.get("requirement_id")
    datasets = detail.get("datasets")
    if not isinstance(requirement_id, str) or not isinstance(datasets, list):
        return None
    named = [dataset for dataset in datasets if isinstance(dataset, str)]
    if len(named) != len(datasets):
        return None
    return requirement_id, frozenset(named)


def combination_picks(
    call: PlannerCall,
) -> tuple[dict[Combination, str | None], bool]:
    """The option the user last picked for each combination they were asked about, and whether any
    answer to a combination ask was other than `COMBINE_OPTION`.

    An ask is about the combination the latest `combination_unasked` refusal before it names, read
    off that refusal, so the model cannot point an ask at another sum. A refusal binds only the
    first ask after it that reached the user. Free text or a skip records `None`, so a user who
    answers outside the options ends with no pick.
    """
    offered = [dict(option) for option in COMBINATION_OPTIONS]
    ids = {option["id"] for option in COMBINATION_OPTIONS}
    refused: Combination | None = None
    asks: dict[str, Combination | None] = {}
    picks: dict[Combination, str | None] = {}
    declined = False
    for step in call.steps():
        if step.kind == "call":
            if (step.args or {}).get("options") == offered:
                asks[str(step.call_id)], refused = refused, None
            else:
                asks.pop(str(step.call_id), None)
        elif step.kind == "response":
            refused = _refused_combination(step.body) or refused
        elif step.kind == "answer" and step.call_id in asks:
            answer = _answers(step.body.get("result")).get("q1")
            option = answer.get("spec_id") if answer and answer.get("kind") == "option" else None
            declined = declined or option != COMBINE_OPTION
            combination = asks[step.call_id]
            if combination is not None:
                picks[combination] = option if option in ids else None
    return picks, declined


@dataclass(frozen=True)
class CallSession:
    call: PlannerCall

    @property
    def state(self) -> SessionState:
        return self.call.state

    def elected_spec_ids(self) -> frozenset[str]:
        return elected_spec_ids(self.call)

    def answers_since_referral(self) -> ReferralAnswers:
        return answers_since_referral(self.call)

    def combination_picks(self) -> tuple[dict[Combination, str | None], bool]:
        return combination_picks(self.call)

    def user_spoke_since(self, version: int) -> bool:
        return user_spoke_since_recorded(self.call, version)

    def prices_answers(self) -> PricesAnswers:
        return prices_answers(self.call)

    def switched_units(self) -> Mapping[str, Unit]:
        return {}

    def revised_in_code(self) -> bool:
        return False

    def decision_pick(self) -> DecisionPick | None:
        return decision_pick(self.call.state)

    def record_unsupported(
        self, operation: UnsupportedOperation, owed: Sequence[OwedAsk] = ()
    ) -> None:
        record_unsupported(self.call.state, operation, owed)

    def record_optional_decline(self, operation: UnsupportedOperation) -> None:
        record_optional_decline(self.call.state, operation)

    def record_reduction_refused(self, asks: Iterable[int]) -> None:
        record_reduction_refused_asks(self.call.state, asks)

    def record_admission(self, admission: Admission) -> None:
        state = self.call.state
        PLAN_READ_SLOT.write(state, self.call.records_read())
        if admission.windowed_pins is not None:
            WINDOWED_PINS_SLOT.write(state, admission.windowed_pins)
        ALIGNMENTS_SLOT.write(state, admission.alignments)
        PIN_VERDICTS_SLOT.write(state, admission.pin_verdicts)
        # Each admission replaces the record; a state that never had one gains none until a row
        # absorbs a part.
        if admission.unit_rows or UNIT_ROWS_SLOT.read(state) is not None:
            save_absorbed_rows(state, admission.unit_rows)
        save_plan(state, admission.plan)
        keep_found_sources(
            state,
            admission.plan,
            alignments=admission.alignments,
            windowed_pins=admission.windowed_pins or (),
            offered=load_log(state).offered_for(admission.plan),
        )
        PLAN_ROUNDS_SLOT.write(state, admission.rounds)
        clear_referral(state)
