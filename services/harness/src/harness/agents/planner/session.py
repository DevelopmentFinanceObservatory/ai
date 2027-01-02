"""The planner's reader of a turn's transcript.

A response is recorded as soon as it arrives, before its calls run, and the answers of its calls
once all have answered. So a call sees its response's record and no answer of that response.
"""

from __future__ import annotations

import functools
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from google.genai import types

from harness.agents.planner.call import Step
from harness.pipeline.results import Outcome
from harness.plan.state.slot import SessionState
from harness.plan.texts import PLANNER_ASK
from harness.turn import transcript
from harness.turn.store import AgentRecord

RESPONSE = "response"
ANSWERS = "answers"

# The kind of the pause on the planner's ask.
PLANNER_ASK_PAUSE = "planner_ask"
# The key of a planner-side pause's payload that names the planner ask it put to the user.
ASKED_CALL_ID = "call_id"

type Records = Sequence[AgentRecord]


def response_record(parts: Sequence[types.Part]) -> AgentRecord:
    content = types.Content(role="model", parts=list(parts))
    return AgentRecord(agent="planner", kind=RESPONSE, body=_dumped(content))


def answers_record(answers: Sequence[types.FunctionResponse]) -> AgentRecord:
    content = types.Content(
        role="user", parts=[types.Part(function_response=answer) for answer in answers]
    )
    return AgentRecord(agent="planner", kind=ANSWERS, body=_dumped(content))


def _dumped(content: types.Content) -> dict[str, Any]:
    return content.model_dump(mode="json", exclude_none=True)


@dataclass(frozen=True)
class SessionCall:
    """The `PlannerCall` of one tool call over its turn's transcript when the call runs."""

    records: Records
    state: SessionState
    call_id: str | None

    @functools.cached_property
    def _steps(self) -> tuple[Step, ...]:
        return tuple(session_steps(self.records, serving=self.call_id))

    def steps(self) -> Sequence[Step]:
        """`session_steps` over the call's records, read once. The transcript gains the answers of a
        response's calls only after they all finish, so the cached view cannot outlive the
        response it was read in.
        """
        return self._steps

    def records_read(self) -> int:
        return len(self.records)


def _parts(record: AgentRecord, kind: str) -> list[Mapping[str, Any]]:
    if record.agent != "planner" or record.kind != kind:
        return []
    return list(record.body.get("parts") or ())


def function_calls(record: AgentRecord) -> list[Mapping[str, Any]]:
    return [part["function_call"] for part in _parts(record, RESPONSE) if "function_call" in part]


def function_responses(record: AgentRecord) -> list[Mapping[str, Any]]:
    return [
        part["function_response"] for part in _parts(record, ANSWERS) if "function_response" in part
    ]


def _response_holding(records: Records, call_id: str) -> list[Mapping[str, Any]]:
    for record in reversed(records):
        calls = function_calls(record)
        if any(call.get("id") == call_id for call in calls):
            return calls
    return []


def _in_flight_calls(records: Records, serving: str | None) -> frozenset[str]:
    """The ids of the calls in the response that has the call `serving` which no record answers yet.
    While one call of a response runs, its siblings have no answer recorded, finished or not.
    """
    if serving is None:
        return frozenset()
    answered = {response.get("id") for record in records for response in function_responses(record)}
    calls = _response_holding(records, serving)
    if not any(call.get("id") == serving and call.get("name") != PLANNER_ASK for call in calls):
        return frozenset()
    return frozenset(call["id"] for call in calls if call.get("id") and call["id"] not in answered)


def session_steps(records: Records, *, serving: str | None = None) -> Iterator[Step]:
    """The steps of a turn's transcript `records`, in order.

    A planner ask its tool refused never reached the user and yields no step. An accepted one is a
    `call` step, and the pause that puts it to the user yields none, so the answer to the pause is
    the answer to that call. A pause on an ask no record has as a `PLANNER_ASK` call, the minimal
    planner's, is itself the `call` step.

    The unanswered calls of the response being served (`serving`) yield no step, so a call running
    beside an ask does not count the ask, which may still be refused, as put to the user.
    """
    refused = _refused_asks(records)
    in_flight = _in_flight_calls(records, serving)
    calls: dict[str, dict[str, Any]] = {}
    # The call each planner-side pause's wire id put to the user.
    asks: dict[str, str] = {}
    for index, record in enumerate(records):
        if record.agent == "loop":
            if record.kind == transcript.PAUSE and record.body["kind"] == PLANNER_ASK_PAUSE:
                payload = record.body["payload"]
                call_id = str(payload[ASKED_CALL_ID])
                asks[str(record.body["interrupt_id"])] = call_id
                if call_id not in calls:
                    calls[call_id] = {k: v for k, v in payload.items() if k != ASKED_CALL_ID}
                    yield Step("call", call_id, calls[call_id], record=index)
                continue
            step = _loop_step(record, calls, asks)
            if step is not None:
                yield step._replace(record=index)
            continue
        for call in function_calls(record):
            call_id = call.get("id")
            if (
                call_id is None
                or call.get("name") != PLANNER_ASK
                or call_id in in_flight
                or call_id in refused
            ):
                continue
            calls[call_id] = dict(call.get("args") or {})
            yield Step("call", call_id, calls[call_id], record=index)
        for response in function_responses(record):
            if response.get("name") != PLANNER_ASK:
                yield Step(
                    "response",
                    body=response.get("response") or {},
                    name=response["name"],
                    record=index,
                )


def _loop_step(
    record: AgentRecord, calls: dict[str, dict[str, Any]], asks: Mapping[str, str]
) -> Step | None:
    """The step of a record the turn loop wrote, other than a planner-side pause. A pause's `args`
    are recorded in `calls`.
    """
    body = record.body
    if record.kind == transcript.USER:
        return Step("message")
    if record.kind == transcript.PAUSE:
        interrupt_id = str(body["interrupt_id"])
        calls[interrupt_id] = {"message": body.get("message", ""), "payload": body["payload"]}
        return Step("call", interrupt_id, calls[interrupt_id])
    if record.kind == transcript.ANSWER:
        interrupt_id = str(body["interrupt_id"])
        call_id = asks.get(interrupt_id, interrupt_id)
        return Step("answer", call_id, calls.get(call_id), {"result": body["answer"]})
    return None


def _refused_asks(records: Iterable[AgentRecord]) -> frozenset[str]:
    """The ids of the planner asks that never reached the user, since their tool refused them."""
    return frozenset(
        response["id"]
        for record in records
        for response in function_responses(record)
        if response.get("id") is not None
        and response.get("name") == PLANNER_ASK
        and (response.get("response") or {}).get("outcome") != Outcome.OK.value
    )
