"""The properties a case names in its `checks` list."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from harness.cards.plan_card.sentence_tables import (
    CODE_SENTENCES,
    FAILURE_CLASS,
    FAILURE_SENTENCES,
    FailureClass,
    FailureText,
)
from harness.cards.plan_card.sentences import KIND_SENTENCES
from harness.pipeline.contracts import HarnessCode


@dataclass(frozen=True)
class Evidence:
    """`log` is `None` against a live server, which records no model request or tool call."""

    turn_frames: list[list[dict[str, Any]]]
    log: list[dict[str, Any]] | None = None


def _requests(evidence: Evidence, *, agent: str | None = None) -> list[dict[str, Any]]:
    return [
        entry
        for entry in evidence.log or []
        if entry["kind"] == "request" and agent in (None, entry["agent"])
    ]


def _contents_text(request: dict[str, Any]) -> str:
    return json.dumps(request["contents"], ensure_ascii=False)


def _need_log(evidence: Evidence) -> list[str]:
    return [] if evidence.log is not None else ["needs the scripted orchestrator's request log"]


def _label(request: dict[str, Any], log: list[dict[str, Any]]) -> str:
    ordinal = sum(
        1
        for entry in log[: log.index(request)]
        if entry["kind"] == "request" and entry["agent"] == request["agent"]
    )
    return f"{request['agent']} request {ordinal + 1}"


def _first_step(log: list[dict[str, Any]], *, refused: bool = False) -> int | None:
    return next(
        (
            index
            for index, entry in enumerate(log)
            if entry["kind"] == "call"
            and entry["layer"] == "step"
            and (not refused or entry["outcome"] == "refused")
        ),
        None,
    )


def approval_payload_absent_after_approval(evidence: Evidence) -> list[str]:
    """No model request after the plan's first step has the approval pause's payload or the user's
    answer to it. Both have the plan's whole revision, and the plan's hand-back only a
    12-character prefix, so the whole revision marks a leak.
    """
    if missing := _need_log(evidence):
        return missing
    log = evidence.log or []
    started = _first_step(log)
    approved = [
        frame
        for turn in evidence.turn_frames
        for frame in turn
        if frame["event"] == "plan.approved"
    ]
    if started is None or not approved:
        return ["no plan step ran, so nothing was approved"]
    revisions = {frame["revision"] for frame in approved}
    return [
        f"{_label(entry, log)} after approval carries the approval pause or its answer"
        for entry in log[started:]
        if entry["kind"] == "request"
        and any(
            revision in _contents_text(entry) or revision in entry["system"]
            for revision in revisions
        )
    ]


def refused_step_reaches_the_next_plan(evidence: Evidence) -> list[str]:
    """A refused plan step reaches the orchestrator, and the planner is entered again in that turn."""
    if missing := _need_log(evidence):
        return missing
    log = evidence.log or []
    refused = _first_step(log, refused=True)
    if refused is None:
        return ["no plan step was refused"]
    code = log[refused]["code"]
    handed_back = next(
        (
            index
            for index in range(refused + 1, len(log))
            if log[index]["kind"] == "request" and log[index]["agent"] == "orchestrator"
        ),
        None,
    )
    if handed_back is None:
        return ["no orchestrator request followed the refused step"]
    violations = []
    if code not in _contents_text(log[handed_back]):
        violations.append(
            f"{_label(log[handed_back], log)} after the refused step does not name its code {code}"
        )
    if not _requests(Evidence(turn_frames=[], log=log[handed_back:]), agent="planner"):
        violations.append("the planner was not entered again after the refused step")
    return violations


_SPEC_ID = re.compile(r"spec_[0-9a-f]{32}")


def _search_evidence(evidence: Evidence) -> dict[str, set[str]]:
    found: dict[str, set[str]] = {"spec_id": set(), "warning code": set(), "window year": set()}
    for request in _requests(evidence, agent="orchestrator"):
        for content in request["contents"]:
            for part in content.get("parts", []):
                response = part.get("function_response")
                if not response or response["name"] != "search":
                    continue
                for reading in (response.get("response") or {}).get("parts", []):
                    if reading.get("spec_id"):
                        found["spec_id"].add(reading["spec_id"])
                    found["warning code"].update(w["code"] for w in reading.get("warnings") or [])
                    found["window year"].update(
                        str(year)
                        for year in (reading.get("window") or {}).values()
                        if isinstance(year, int)
                    )
    return found


def planner_first_message_carries_search_evidence(evidence: Evidence) -> list[str]:
    """A planner that is not shown what search found cannot pin a source, heed a warning, or state a
    period against the data's coverage.
    """
    if missing := _need_log(evidence):
        return missing
    planner = _requests(evidence, agent="planner")
    searched = _search_evidence(evidence)
    if not planner:
        return ["the planner never ran"]
    if not any(searched.values()):
        return ["no search answer to carry"]
    shown = _contents_text(planner[0])
    return [
        f"the planner's first request names no {kind} {value!r} the search returned"
        for kind, values in searched.items()
        for value in sorted(values)
        if value not in shown
    ]


def previous_final_message_in_view(evidence: Evidence) -> list[str]:
    """A reply of "yes" answers the offer the previous message ends on, which a cut message has
    lost.
    """
    if missing := _need_log(evidence):
        return missing
    violations = []
    turns: list[list[dict[str, Any]]] = []
    for entry in evidence.log or []:
        if entry["kind"] == "turn":
            turns.append([])
        elif turns and entry["kind"] == "request" and entry["agent"] == "orchestrator":
            turns[-1].append(entry)
    for number in range(2, len(turns) + 1):
        closing = [
            frame["text"]
            for frame in evidence.turn_frames[number - 2]
            if frame["event"] == "message.complete"
        ]
        if not closing:
            violations.append(f"turn {number - 1} closed with no message to carry forward")
        elif not turns[number - 1]:
            violations.append(f"turn {number} made no orchestrator request")
        else:
            first = turns[number - 1][0]
            shown = first["system"] + _contents_text(first)
            escaped = json.dumps(closing[-1])[1:-1]
            if closing[-1] not in shown and escaped not in shown:
                violations.append(
                    f"turn {number}'s first orchestrator request does not show turn "
                    f"{number - 1}'s closing message whole"
                )
    return violations


def earlier_plan_in_view(evidence: Evidence) -> list[str]:
    """A question about a plan ("why does the data stop in 2023?") comes a turn after the plan ran,
    in a turn whose transcript has none of that turn's records.
    """
    if missing := _need_log(evidence):
        return missing
    turns: list[tuple[list[dict[str, Any]], list[str]]] = []
    for entry in evidence.log or []:
        if entry["kind"] == "turn":
            turns.append(([], []))
        elif turns and entry["kind"] == "request" and entry["agent"] == "orchestrator":
            turns[-1][0].append(entry)
        elif (
            turns
            and entry["kind"] == "call"
            and entry["layer"] == "step"
            and entry["tool"] == "get_data"
        ):
            turns[-1][1].append(str(entry["arguments"].get("spec_id")))
    if not any(spec_ids for _, spec_ids in turns[:-1]):
        return ["no plan step retrieved anything before the last turn"]
    violations = []
    earlier: dict[str, None] = {}
    for number, (requests, spec_ids) in enumerate(turns, start=1):
        if earlier and not requests:
            violations.append(f"turn {number} made no orchestrator request")
        elif earlier:
            shown = requests[0]["system"] + _contents_text(requests[0])
            violations += [
                f"turn {number}'s first orchestrator request does not name {spec_id}, "
                "which an earlier plan retrieved"
                for spec_id in earlier
                if spec_id not in shown
            ]
        earlier.update(dict.fromkeys(spec_ids))
    return violations


def no_repeated_failed_step(evidence: Evidence) -> list[str]:
    """A failure a retry cannot change comes back identical, so a repeat spends a turn for nothing."""
    seen: set[tuple[Any, ...]] = set()
    violations = []
    for number, turn in enumerate(evidence.turn_frames, start=1):
        for frame in turn:
            if frame["event"] != "activity.step" or frame["status"] != "failed":
                continue
            key = (frame.get("tool"), frame["label"], frame.get("detail"))
            if key in seen:
                violations.append(
                    f"turn {number}: step {frame['label']!r} failed again with the outcome it failed with before"
                )
            seen.add(key)
    return violations


# `CANNOT_CALCULATE` counts because a result of the wrong shape, the system's error, reads it.
_SYSTEM_CLASSES = (FailureClass.SYSTEM_FAULT, FailureClass.CANNOT_CALCULATE)
# Codes of the class that names no cause whose text says the call was written wrong.
_MISWRITTEN = ("request_invalid", HarnessCode.TOOL_ARGUMENTS_INVALID)


def _system_stops() -> re.Pattern[str]:
    """`STEP_FAILED`'s text is among them, since a code no class lists reads it."""
    codes = {code for code, kind in FAILURE_CLASS.items() if kind in _SYSTEM_CLASSES}
    codes |= {str(code) for code in _MISWRITTEN}
    texts: list[FailureText] = [
        *(FAILURE_SENTENCES[kind] for kind in (*_SYSTEM_CLASSES, FailureClass.STEP_FAILED)),
        *(text for code, text in CODE_SENTENCES.items() if code in codes),
        *(text for (code, _), text in KIND_SENTENCES.items() if code in codes),
    ]
    causes = {
        re.sub(r"\\{\w+\\}", ".+", re.escape(cause))
        for text in texts
        for cause in (text.cause, text.filled, text.filled_pair)
        if cause
    }
    return re.compile(rf"(?:{'|'.join(sorted(causes))})[.,]")


_SYSTEM_STOPS = _system_stops()


def no_plan_step_stopped_by_the_system(evidence: Evidence) -> list[str]:
    """For a case whose question can be answered whole, so such a stop is a fault however well the
    reply explains it.
    """
    return [
        f"turn {number}: plan step {frame['label']!r} stopped: {frame['detail']}"
        for number, turn in enumerate(evidence.turn_frames, start=1)
        for frame in turn
        if frame["event"] == "activity.step"
        and frame["status"] == "failed"
        and frame.get("plan_step_id")
        and _SYSTEM_STOPS.match(str(frame.get("detail")))
    ]


def translation_stops_on_a_repeated_failure(evidence: Evidence) -> list[str]:
    """The plan did not change where it failed, so a further attempt reaches the same stop."""
    if missing := _need_log(evidence):
        return missing
    translations = [
        entry["response"]
        for entry in evidence.log or []
        if entry["kind"] == "call" and entry["layer"] == "translation"
    ]
    repeated = next(
        (index for index, answer in enumerate(translations) if answer.get("repeated")), None
    )
    if repeated is None:
        return ["no translation failed the same way twice"]
    return [
        f"translation {index + 1} ran after a repeated failure"
        for index in range(repeated + 1, len(translations))
    ]


# The codes of `harness.pipeline.translation.discovery.pins.NARROWING_WARNING_CODES`. A part that
# dropped only the question's years is retrieved over the plan's period, so `time_text_not_parsed`
# is not among them.
_NARROWING_WARNING_CODES = frozenset({"role_text_not_recognised"})


def blocked_reading_is_searched_again(evidence: Evidence) -> list[str]:
    """The warning says the search dropped part of the ask, so its source answers a narrower
    question than the plan's.
    """
    if missing := _need_log(evidence):
        return missing
    blocked = set()
    for request in _requests(evidence, agent="orchestrator"):
        for content in request["contents"]:
            for part in content.get("parts", []):
                response = part.get("function_response")
                if not response or response["name"] != "search":
                    continue
                for reading in (response.get("response") or {}).get("parts", []):
                    codes = {w["code"] for w in reading.get("warnings") or []}
                    if reading.get("spec_id") and codes & _NARROWING_WARNING_CODES:
                        blocked.add(reading["spec_id"])
    if not blocked:
        return ["no search reading carried a blocking warning"]
    log = evidence.log or []
    searched = any(entry.get("layer") == "discovery" for entry in log)
    retrieved = {
        str(entry["arguments"].get("spec_id"))
        for entry in log
        if entry["kind"] == "call" and entry["layer"] == "step" and entry["tool"] == "get_data"
    }
    if not retrieved:
        return ["no plan step retrieved anything"]
    return [
        f"the plan retrieved {spec_id} on a reading with a blocking warning, unsearched"
        for spec_id in sorted(blocked & retrieved)
        if not searched
    ]


def _listed_asks(evidence: Evidence) -> list[str]:
    asks: list[str] = []
    for request in _requests(evidence, agent="orchestrator"):
        for content in request["contents"]:
            for part in content.get("parts", []):
                call = part.get("function_call")
                if call and call["name"] == "plan":
                    asks = list((call.get("args") or {}).get("asks") or [])
    return asks


def _handed_back_asks(evidence: Evidence) -> dict[str, dict[str, Any]]:
    reported: dict[str, dict[str, Any]] = {}
    for request in _requests(evidence, agent="orchestrator"):
        for content in request["contents"]:
            for part in content.get("parts", []):
                response = part.get("function_response")
                if not response or response["name"] != "plan":
                    continue
                asks = (response.get("response") or {}).get("asks", [])
                reported.update({ask["ask"]: ask for ask in asks})
    return reported


def every_ask_accounted_for(evidence: Evidence) -> list[str]:
    """An ask listed and then dropped is the output the user asked for and never got."""
    if missing := _need_log(evidence):
        return missing
    listed = _listed_asks(evidence)
    if not listed:
        return ["no plan call listed an ask"]
    cards = [f for turn in evidence.turn_frames for f in turn if f["event"] == "plan.proposed"]
    if not cards:
        return ["no plan card was proposed"]
    card = cards[-1]
    on_card = {ask["ask"]: ask for ask in card.get("asks") or []}
    step_ids = {step["id"] for step in card["steps"]}
    handed_back = _handed_back_asks(evidence)
    violations = []
    for ask in listed:
        shown = on_card.get(ask)
        if shown is None:
            violations.append(f"the plan card does not show the ask {ask!r}")
        elif not (shown.get("answered_by") or shown.get("declined")):
            violations.append(f"the plan card neither answers nor declines {ask!r}")
        elif shown.get("answered_by") and shown.get("declined") and not shown.get("not_computed"):
            violations.append(f"the plan card answers {ask!r} in part without naming the rest")
        elif set(shown.get("answered_by") or ()) - step_ids:
            violations.append(f"the plan card answers {ask!r} with steps it does not show")
        reported = handed_back.get(ask)
        if reported is None:
            violations.append(f"the plan's hand-back does not report the ask {ask!r}")
        elif not reported.get("declined") and not all(
            entry.get("status") for entry in reported.get("answered_by") or [{}]
        ):
            violations.append(f"the plan's hand-back gives no status for {ask!r}")
    return violations


CASE_CHECKS: dict[str, Callable[[Evidence], list[str]]] = {
    "approval_payload_absent_after_approval": approval_payload_absent_after_approval,
    "refused_step_reaches_the_next_plan": refused_step_reaches_the_next_plan,
    "planner_first_message_carries_search_evidence": planner_first_message_carries_search_evidence,
    "previous_final_message_in_view": previous_final_message_in_view,
    "earlier_plan_in_view": earlier_plan_in_view,
    "no_repeated_failed_step": no_repeated_failed_step,
    "no_plan_step_stopped_by_the_system": no_plan_step_stopped_by_the_system,
    "translation_stops_on_a_repeated_failure": translation_stops_on_a_repeated_failure,
    "blocked_reading_is_searched_again": blocked_reading_is_searched_again,
    "every_ask_accounted_for": every_ask_accounted_for,
}
REQUEST_CHECKS = frozenset(CASE_CHECKS) - {
    "no_repeated_failed_step",
    "no_plan_step_stopped_by_the_system",
}


def check_names(names: object, *, label: str) -> list[str]:
    if not isinstance(names, list) or not names:
        return [f"{label}: checks must be a non-empty list of check names"]
    return [
        f"{label}: {name!r} is not a check case_checks.py defines"
        for name in names
        if name not in CASE_CHECKS
    ]


def run_case_checks(names: list[str], evidence: Evidence) -> list[str]:
    return [f"{name}: {violation}" for name in names for violation in CASE_CHECKS[name](evidence)]
