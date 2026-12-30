"""harness-studio-v1 runner: drives the studio surface and scores the cases.

Two layers, one case file (`harness-studio-orchestrator-v1.cases.json`):

- CONTRACT (mechanical, always on): every frame validates against
  `harness.wire`, the stream invariants in `checks.py` hold, each
  turn's `expect` block matches (terminal frame, component/block counts,
  error codes, elicitation affordances, ...), and each turn's closing
  message states the figures of its cards as `reply_check.check_reply` holds it
  to. No model involved.
- AGENT (rubric-judged, live mode with --judge): a judge model scores each
  case's `rubrics` against a digest of the conversation. Needs
  `GOOGLE_API_KEY`; see `test_config.json` for the judge settings.

Modes:
  --mode scripted    the studio in-process, its models scripted
                     (`orchestrator_scripted`): every model request is recorded
                     and the case's `checks` read them. No server, key or network.
                     Conversations are stored in a throwaway schema of the
                     Postgres `HARNESS_TEST_DATABASE_URL` names (`just pg-up`).
  --mode live        against a running server (--url), real agent + data.

    uv run --package evals python -m evals.studio.run --mode scripted
    uv run --env-file .env --package evals python -m evals.studio.run \
        --mode live --url http://localhost:8080 --judge

The stream carries each card and no tool result, so a run reads the figures
a card may be stated with from the card itself (`_reply_faults`).

A closing message the reply check cannot decide is reported as undecided
and fails nothing (`reply_verdict` in the results file).

Exit 0 iff every non-xfail case passes its layer(s). An xfail case failing
is reported XFAIL (expected, known gap); an xfail case PASSING is reported
XPASS loudly — the gap closed, retire the marker.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager, nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx2

from evals.studio import case_checks, checks, reply_check
from evals.studio.source_facts import SourceFacts, read_turn_facts

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncEngine

_HERE = Path(__file__).resolve().parent
_CASES_PATH = _HERE / "harness-studio-orchestrator-v1.cases.json"
_MODES = ("scripted", "live")
_CONFIG_PATH = _HERE / "test_config.json"
_RESULTS_DIR = _HERE / ".results"

_MAX_RESUMES = 6
# The name `xfail_misses` lists for a turn the runner ended because the agent proposed a
# failed plan step again, unchanged, after the turn's plan decisions were spent.
FAILED_STEP_PROPOSED_AGAIN = "failed_step_proposed_again"
# The members of a case's record that hold the reply check's result.
_REPLY_RECORD_KEYS = ("reply_verdict", "reply_rules", "reply_undecided")


def _bearer(token: str | None) -> dict[str, str]:
    """The bearer header for a token, or a placeholder that a server without
    STUDIO_API_TOKEN accepts."""
    return {"Authorization": "Bearer " + (token or "studio-eval")}


class CaseError(Exception):
    """A mechanical expectation failed; the message is the finding."""


class JudgeError(Exception):
    """The judge model stayed unavailable through its retries; the case is unscored."""


# The question forms the Studio website declares it renders
# (`harness.wire.requests.TurnRequest.client_features`).
_CLIENT_FEATURES = ["unit_question", "multi_select"]


def _request(kind: str, conversation_id: str, **members: Any) -> dict[str, Any]:
    body = {"kind": kind, "schema_version": 1, "conversation_id": conversation_id}
    body.update({key: value for key, value in members.items() if value is not None})
    return body


async def _stream_frames(
    client: httpx2.AsyncClient, path: str, body: dict[str, Any]
) -> list[dict[str, Any]]:
    async with client.stream("POST", path, json=body) as response:
        if response.status_code != 200:
            await response.aread()
            raise CaseError(f"{path} -> HTTP {response.status_code}: {response.text[:300]}")
        return [
            json.loads(line[len("data: ") :])
            async for line in response.aiter_lines()
            if line.startswith("data: ")
        ]


async def _run_message_turn(
    client: httpx2.AsyncClient, conversation_id: str, turn: dict[str, Any], produced: list[dict]
) -> tuple[list[dict[str, Any]], list[str], list[str], dict[str, dict[str, Any]]]:
    """One turn.request plus every interrupt resume it needs, per the turn's
    scripted decisions. Returns the turn's frames across all segments, the
    contract violations only a live client can see (each SSE response must
    end on exactly one terminal frame, `checks.check_segment` — a flat
    transcript has lost these boundaries), and the expectation misses the
    resume protocol itself produces: once the turn's plan decisions are
    spent, a further plan card is a re-proposal the case did not ask for, so
    the runner declines it and the turn ends there. The last member maps each
    elicitation's `interrupt_id` to the `{decision, answers}` the runner sent
    for it: the wire carries the questions but not the reply, and the judge
    needs both."""
    component_ref = None
    if "component_ref" in turn:
        from_turn = turn["component_ref"]["from_turn"]
        ref = produced[from_turn]
        if "component_id" not in ref:
            raise CaseError(f"turn {from_turn + 1} produced no component for a later component_ref")
        component_ref = {
            "component_id": ref["component_id"],
            "revision": ref["revision"],
            "intent": turn["component_ref"]["intent"],
        }
    violations: list[str] = []
    missed: list[str] = []
    segment = await _stream_frames(
        client,
        "/api/studio/turn",
        _request(
            "turn.request",
            conversation_id,
            message=turn["message"],
            component_ref=component_ref,
            auto_add=turn.get("auto_add"),
            seed_spec=turn.get("seed_spec"),
            client_features=_CLIENT_FEATURES,
        ),
    )
    violations += checks.check_segment(segment, label="turn stream")
    frames = list(segment)

    # The scripted plan decisions this turn may spend, in order: its own
    # decision, then one approve for the re-proposal an amend triggers.
    plan_decisions = [turn.get("plan_decision", "approve")]
    if plan_decisions[0] == "amend":
        plan_decisions.append("approve")
    # One re-proposal the case did not ask for is approved (the harness allows
    # itself one execution-triggered replan); a second is declined.
    spare_approve = True

    answers: dict[str, dict[str, Any]] = {}
    resumes = 0
    while frames and frames[-1]["event"] in ("plan.proposed", "elicitation.request"):
        pause = frames[-1]
        if resumes == _MAX_RESUMES:
            violations.append(f"turn still paused after {_MAX_RESUMES} resumes; giving up")
            break
        if pause["event"] == "plan.proposed":
            if not plan_decisions and spare_approve:
                spare_approve = False
                plan_decisions.append("approve")
            if not plan_decisions:
                missed.append(
                    f"plan.proposed v{pause['version']} after the turn's plan decisions "
                    "and its one spare approval were spent: a further re-proposal"
                )
                break
            decision = plan_decisions.pop(0)
            reply = {"payload": turn.get("amend_note") if decision == "amend" else None}
        else:
            decision = turn.get("elicitation_decision", "answer")
            reply = {"answers": None}
            if decision == "answer":
                reply["answers"], miss = _elicitation_reply(
                    pause, turn.get("elicitation_answers") or []
                )
                if miss:
                    missed.append(miss)
                    break
            answers[pause["interrupt_id"]] = {"decision": decision, **reply}
        resumes += 1
        segment = await _stream_frames(
            client,
            "/api/studio/interrupt",
            _request(
                "interrupt.response",
                conversation_id,
                interrupt_id=pause["interrupt_id"],
                decision=decision,
                client_features=_CLIENT_FEATURES,
                **reply,
            ),
        )
        violations += checks.check_segment(segment, label=f"resume stream {resumes}")
        frames += segment
    return frames, violations, missed, answers


def _proposes_a_failed_step_again(frames: Sequence[dict[str, Any]]) -> bool:
    """Whether the plan card `frames` ends on holds a step that failed earlier in them,
    it and every step before it the same but for their ids. A step's arguments do not say
    which step feeds it, so a changed earlier step may give it other data."""
    if not frames or frames[-1]["event"] != "plan.proposed":
        return False

    def upto(steps: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
        contents = [{key: value for key, value in step.items() if key != "id"} for step in steps]
        return {step["id"]: contents[: at + 1] for at, step in enumerate(steps)}

    card: dict[str, list[dict[str, Any]]] = {}
    failed = []
    for frame in frames[:-1]:
        if frame["event"] == "plan.proposed":
            card = upto(frame["steps"])
        elif frame["event"] == "activity.step" and frame["status"] == "failed":
            failed.append(card.get(frame.get("plan_step_id") or ""))
    return any(steps in failed for steps in upto(frames[-1]["steps"]).values())


def _elicitation_reply(
    pause: dict[str, Any], scripted: list[dict[str, Any]]
) -> tuple[dict[str, dict[str, Any]], str | None]:
    """The `answers` the runner sends for an elicitation, and the miss that
    stops it when it cannot answer. `scripted` is the turn's
    `elicitation_answers`, one entry per question by position: `{"option": n}`
    picks the question's nth option (from 1) and ticks it alone on a
    multi-select question, `{"text": ...}` answers in the
    user's words, `{"skipped": true}` leaves the question to the agent, and
    `{"options": [n, ...]}` ticks the nth options (from 1) of a multi-select
    question, `{"unit": {...}}` answers a unit question with the unit its chips start
    on, changed by the keys given (`_unit_answer`). A question past the list
    gets its first option, or, for a unit question, its starting unit."""
    reply: dict[str, dict[str, Any]] = {}
    for position, question in enumerate(pause["questions"]):
        offer = question.get("unit")
        default: dict[str, Any] = {"unit": {}} if offer else {"option": 1}
        entry = scripted[position] if position < len(scripted) else default
        options = question.get("options") or []
        if "text" in entry:
            reply[question["id"]] = {"kind": "text", "text": entry["text"]}
        elif entry.get("skipped"):
            reply[question["id"]] = {"kind": "skipped"}
        elif offer and "unit" in entry:
            reply[question["id"]] = _unit_answer(offer, entry["unit"])
        elif "options" in entry:
            # An explicit tick list is fulfilled whole or missed, never
            # replaced by the single `option` pick.
            ticks = entry["options"]
            if (
                question.get("input") != "multi_select"
                or not ticks
                or not all(0 < n <= len(options) for n in ticks)
            ):
                return reply, _scripted_miss(position, len(options), entry)
            reply[question["id"]] = {
                "kind": "options",
                "option_ids": [options[n - 1]["id"] for n in ticks],
            }
        elif 0 < entry.get("option", 0) <= len(options):
            picked = options[entry["option"] - 1]["id"]
            # A multi-select question takes ticks (docs/studio-contract-v1.md),
            # so a pick is sent as one tick.
            reply[question["id"]] = (
                {"kind": "options", "option_ids": [picked]}
                if question.get("input") == "multi_select"
                else {"kind": "option", "option_id": picked}
            )
        else:
            return reply, _scripted_miss(position, len(options), entry)
    return reply, None


def _scripted_miss(position: int, offered: int, entry: dict[str, Any]) -> str:
    return (
        f"elicitation.request question {position + 1} offers {offered} option(s) "
        f"and the turn answers it with {entry!r}"
    )


def _unit_answer(offer: dict[str, Any], change: dict[str, Any]) -> dict[str, Any]:
    """A unit answer: `offer`'s start with `change` applied. A constant unit
    with no base year takes the latest its currency offers; a current one
    drops it."""
    unit = {**offer["start"], **change}
    if unit["prices"] == "current":
        unit.pop("base_year", None)
    elif unit.get("base_year") is None:
        currency = next(c for c in offer["currencies"] if c["code"] == unit["currency"])
        unit["base_year"] = currency["base_years"][-1]["to"]
    return {"kind": "unit", **unit}


async def _run_mutate_turn(
    client: httpx2.AsyncClient, conversation_id: str, turn: dict[str, Any], produced: list[dict]
) -> dict[str, Any]:
    """A composition.mutate request/response cycle (no frames). Returns
    {status, manifest}. `component_id: {"from_turn": N}` resolves to the
    Nth message turn's newest component."""
    operations = []
    for template in turn["operations"]:
        operation = dict(template)
        if isinstance(operation.get("component_id"), dict):
            from_turn = operation["component_id"]["from_turn"]
            operation["component_id"] = produced[from_turn]["component_id"]
        operations.append(operation)
    response = await client.post(
        "/api/studio/composition",
        json=_request(
            "composition.mutate",
            conversation_id,
            operations=operations,
            expected_revision=turn.get("expected_revision"),
        ),
    )
    manifest = response.json() if response.status_code == 200 else None
    body: dict[str, Any] | None = None
    if response.status_code != 200:
        try:
            body = response.json()
        except json.JSONDecodeError:
            body = {"raw": response.text[:300]}
    return {"status": response.status_code, "manifest": manifest, "error_body": body}


def _canvas_cards(before: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """The cards on the canvas after the frames `before`, as `make_charts`
    reads the canvas: each card the last `composition.updated` holds, by its
    id, as that card's newest frame with a payload."""
    drawn: dict[str, dict[str, Any]] = {}
    composed: list[str] = []
    for frame in before:
        if frame["event"] in ("component.created", "component.revised") and "payload" in frame:
            drawn[frame["component_id"]] = frame
        elif frame["event"] == "composition.updated":
            composed = [block["component_id"] for block in frame["manifest"]["blocks"]]
    return {component_id: drawn[component_id] for component_id in composed if component_id in drawn}


def _turn_cards(frames: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """The cards a turn's `frames` created or revised, in the order first
    seen, each as its newest frame with a payload, so a card revised in the
    turn is read at the revision the reply sees."""
    cards: list[dict[str, Any]] = []
    at: dict[str, int] = {}
    for frame in frames:
        revised = frame["event"] == "component.revised" and "payload" in frame
        if frame["event"] != "component.created" and not revised:
            continue
        component_id = frame.get("component_id")
        if component_id in at:
            cards[at[component_id]] = frame
            continue
        if component_id is not None:
            at[component_id] = len(cards)
        cards.append(frame)
    return cards


def _reply_faults(
    turn: dict[str, Any],
    turns: list[list[dict[str, Any]]],
    *,
    before: Sequence[dict[str, Any]] = (),
    sources: Sequence[SourceFacts] = (),
) -> tuple[list[reply_check.ReplyFault], list[reply_check.ReplyCard], set[float]]:
    """The faults of the closing message of the last of `turns` against the
    cards that turn drew or revised (`_turn_cards`) and the cards on the
    canvas as it began (`reply_check.check_reply`), those cards, and the values
    they gave the reply to state (`reply_check.stated_values`). A turn reads a card on the canvas
    again by asking `make_charts` for it, which draws nothing.

    The stream carries no tool result, so a card's figures are read from
    the card. Under a `reply` expectation they are what a card gives unasked,
    to which the check adds the figures the expectation lists. With no
    expectation they are any point the card draws, since nothing says which
    the model was given, and such a point grounds where the message states
    it beside its own series and year. A card whose every series was on the
    canvas as the turn began (`_canvas_cards` of `before`, the frames of
    the turns before and the canvas each mutation left) is a redraw, which
    states nothing unasked.
    """
    expect = turn.get("expect", {}).get("reply")
    if expect is not None and reply_check.reply_expect_problems(expect):
        expect = None
    held = _canvas_cards(before)
    on_canvas = {
        one.id for frame in held.values() for one in reply_check.reply_card(frame).series if one.id
    }
    drawn = _turn_cards(turns[-1])
    ids = {frame.get("component_id") for frame in drawn}
    cards = [
        reply_check.reply_card(frame, on_canvas=on_canvas, any_point=expect is None)
        for frame in drawn
    ] + [
        reply_check.reply_card(frame, on_canvas=on_canvas, any_point=expect is None, held=True)
        for component_id, frame in held.items()
        if component_id not in ids
    ]
    message = "\n".join(f["text"] for f in turns[-1] if f["event"] == "message.complete")
    states = expect["states"] if expect else []
    faults = reply_check.check_reply(message, cards, states=states, turns=turns, sources=sources)
    return faults, cards, reply_check.stated_values(cards, states, message=message)


async def _no_sources(turn: list[dict[str, Any]]) -> SourceFacts:
    return SourceFacts()


async def run_case(
    client: httpx2.AsyncClient,
    case: dict[str, Any],
    *,
    conversation_id: str | None = None,
    on_turn: Callable[[int], None] | None = None,
    read_sources: Callable[[list[dict[str, Any]]], Awaitable[SourceFacts]] = _no_sources,
) -> dict[str, Any]:
    """Runs one case's turns. Violations come back in two buckets, because
    they mean different things to an xfail marker: `contract` (wire
    validity, stream invariants, segment discipline — never excusable) and
    `expectation` (the case's expect blocks and the reply check, which an
    xfail expects to miss). `reply_verdict` is the reply check's verdict
    over every turn (`reply_check.reply_verdict`), `reply_rules` names each rule
    of `reply_check.REPLY_RULES` a closing message broke, and `reply_undecided`
    lists each statement the check could not decide, which fails nothing. `on_turn` is told each
    message turn's number as it starts. `read_sources` reads what a turn read
    and its stream does not carry whole (`source_facts.read_turn_facts`)."""
    conversation_id = conversation_id or f"eval_{uuid.uuid4().hex[:12]}"
    all_frames: list[dict[str, Any]] = []
    turn_frames: list[list[dict[str, Any]]] = []
    turn_stated: list[set[float]] = []
    turn_sources: list[SourceFacts] = []
    # Every frame of the turns so far, and the canvas each mutation left.
    canvas_log: list[dict[str, Any]] = []
    findings: list[tuple[int, reply_check.ReplyFault]] = []
    produced: list[dict[str, Any]] = []  # newest component per message turn
    contract: list[str] = []
    expectation: list[str] = []
    declined: list[int] = []  # turns the runner left paused by declining a re-proposal
    answers: dict[str, dict[str, Any]] = {}  # elicitation interrupt_id -> the reply sent

    for index, turn in enumerate(case["turns"], start=1):
        if "operations" in turn:
            result = await _run_mutate_turn(client, conversation_id, turn, produced)
            expectation += _check_mutation(turn, result, label=f"turn {index}")
            if result["manifest"] is not None:
                canvas_log.append({"event": "composition.updated", "manifest": result["manifest"]})
            continue
        if on_turn is not None:
            on_turn(index)
        frames, segment_violations, protocol_misses, turn_answers = await _run_message_turn(
            client, conversation_id, turn, produced
        )
        answers |= turn_answers
        contract += segment_violations
        missed = [f"turn {index}: {miss}" for miss in protocol_misses]
        missed += _check_turn_expectations(turn, frames, label=f"turn {index}")
        if protocol_misses:
            declined.append(index)
            if _proposes_a_failed_step_again(frames):
                missed = _named_proposed_again(missed, turn=index)
        expectation += missed
        all_frames += frames
        turn_frames.append(frames)
        components = [f for f in frames if f["event"] == "component.created"]
        produced.append(components[-1] if components else {})
        try:
            facts = await read_sources(frames)
        except Exception as error:  # any failure fails the case, whose other checks still run
            contract.append(
                f"turn {index}: what it read of dfo-apis could not be read again: {error!r}"
            )
            facts = SourceFacts()
        turn_sources.append(facts)
        faults, _, stated = _reply_faults(
            turn, turn_frames, before=canvas_log, sources=turn_sources
        )
        canvas_log += frames
        turn_stated.append(stated)
        findings += [(index, fault) for fault in faults]
        expectation += _reply_misses(index, faults)

    # A turn the runner declined to resume ends on its pause by the runner's
    # choice; the transcript check's "incomplete turn" for it is not the
    # server's doing.
    contract += [
        violation
        for violation in checks.check_transcript(
            all_frames, complete_conversation=True, stated=turn_stated, sources=turn_sources
        )
        if not any(violation.startswith(f"turn {index}: ends on ") for index in declined)
    ]
    # Why a true date may be among the numbers a turn's reply is faulted for.
    contract += [
        f"turn {index}: it read the documentation of {label!r}, which the catalogue "
        "does not list, so its dates went unread"
        for index, facts in enumerate(turn_sources, start=1)
        for label in facts.unread
        if any(
            violation.startswith(f"turn {index}: message.complete cites") for violation in contract
        )
    ]
    return {
        "frames": all_frames,
        "turn_frames": turn_frames,
        "answers": answers,
        "contract": contract,
        "expectation": expectation,
        **_reply_record(findings),
    }


def _named_proposed_again(missed: list[str], *, turn: int) -> list[str]:
    """`missed`, the missed expectations of a turn that ended on a failed step proposed
    again, with that miss, and the turn's ending on the plan card because of it, opened by
    `FAILED_STEP_PROPOSED_AGAIN`. A turn that ends on a plan card for any other reason keeps
    that miss unnamed."""
    follows = (f"turn {turn}: plan.proposed ", f"turn {turn}: ended on 'plan.proposed'")
    return [
        f"{FAILED_STEP_PROPOSED_AGAIN}: {miss}" if miss.startswith(follows) else miss
        for miss in missed
    ]


def _reply_misses(index: int, findings: list[reply_check.ReplyFault]) -> list[str]:
    """The findings of turn `index` that are missed expectations. An
    undecided statement is no fault, and the transcript check reports an
    ungrounded number as a contract violation, which no xfail marker excuses."""
    return [
        f"turn {index}: {finding}"
        for finding in findings
        if finding.rule != "number_in_no_frame" and not finding.undecided
    ]


def _reply_record(findings: list[tuple[int, reply_check.ReplyFault]]) -> dict[str, Any]:
    """The reply check's part of a case's record, from each finding and the
    turn it is of."""
    return {
        "reply_verdict": reply_check.reply_verdict(finding for _, finding in findings),
        "reply_rules": sorted({finding.rule for _, finding in findings if not finding.undecided}),
        "reply_undecided": [
            f"turn {index}: {finding.detail}" for index, finding in findings if finding.undecided
        ],
    }


# The `expect` keys the checkers below read, with the sub-keys of the nested
# ones. A key outside these tables is a case-file error: the checkers would
# skip it and the case would pass on nothing.
TURN_EXPECT_KEYS: dict[str, frozenset[str] | None] = {
    "terminal": None,
    "error_code": None,
    "min_components": None,
    "max_components": None,
    "component_types": None,
    "revised": frozenset({"changed_contains"}),
    "fact_summary_contains": None,
    "message_contains": None,
    "message_excludes": None,
    "blocks": None,
    "activity_steps": None,
    "step_tools": None,
    "elicitation": frozenset(
        {"min_questions", "min_options", "allow_free_text", "skippable", "input"}
    ),
    "plan": frozenset({"min_steps", "min_version", "max_version", "operations_contain"}),
    "no_plan": None,
    "card_title_contains": None,
    "max_card_series": None,
    "reply": None,
}
# The `expect` keys whose value is a list of strings the turn's closing text is
# matched against, case-insensitively.
_TEXT_LIST_EXPECT_KEYS = ("message_contains", "message_excludes")
# Every `expect` key that takes a non-empty list of non-empty strings.
_STRING_LIST_EXPECT_KEYS = (*_TEXT_LIST_EXPECT_KEYS, "step_tools", "card_title_contains")
MUTATION_EXPECT_KEYS: dict[str, frozenset[str] | None] = {
    "status": None,
    "blocks": None,
    "error": None,
}


def _text_needles(expect: dict[str, Any], key: str) -> list[str]:
    """The strings of a list-valued text expectation; `check_expect_keys`
    reports a malformed one, so it yields nothing here."""
    needles = expect.get(key)
    return [n for n in needles if isinstance(n, str)] if isinstance(needles, list) else []


def check_expect_keys(turn: dict[str, Any], *, label: str) -> list[str]:
    """Every key in the turn's `expect` block names a check the runner runs."""
    known = MUTATION_EXPECT_KEYS if "operations" in turn else TURN_EXPECT_KEYS
    violations = []
    for key, rules in turn.get("expect", {}).items():
        if key not in known:
            violations.append(f"{label}: expect key {key!r} is not one the runner checks")
        elif (subkeys := known[key]) is not None and isinstance(rules, dict):
            violations.extend(
                f"{label}: expect.{key} key {sub!r} is not one the runner checks"
                for sub in rules
                if sub not in subkeys
            )
    expect = turn.get("expect", {})
    if "reply" in expect:
        violations += [
            f"{label}: {problem}" for problem in reply_check.reply_expect_problems(expect["reply"])
        ]
    lists = {key: expect[key] for key in _STRING_LIST_EXPECT_KEYS if key in expect}
    if isinstance(expect.get("plan"), dict) and "operations_contain" in expect["plan"]:
        lists["plan.operations_contain"] = expect["plan"]["operations_contain"]
    violations.extend(
        f"{label}: expect.{key} must be a non-empty list of non-empty strings"
        for key, needles in lists.items()
        if not (
            isinstance(needles, list)
            and needles
            and all(isinstance(needle, str) and needle for needle in needles)
        )
    )
    return violations


def _check_turn_expectations(
    turn: dict[str, Any], frames: list[dict[str, Any]], *, label: str
) -> list[str]:
    expect = turn.get("expect", {})
    violations = check_expect_keys(turn, label=label)
    last = frames[-1] if frames else {}

    if "terminal" in expect and last.get("event") != expect["terminal"]:
        violations.append(f"{label}: ended on {last.get('event')!r}, expected {expect['terminal']}")
    if "error_code" in expect:
        code = last.get("error", {}).get("error") if last.get("event") == "error" else None
        if code != expect["error_code"]:
            violations.append(f"{label}: error code {code!r}, expected {expect['error_code']!r}")
        if last.get("event") == "error" and not last.get("error", {}).get("detail"):
            violations.append(f"{label}: error frame carries no detail text")

    created = [f for f in frames if f["event"] == "component.created"]
    revised = [f for f in frames if f["event"] == "component.revised"]
    if "min_components" in expect and len(created) < expect["min_components"]:
        violations.append(
            f"{label}: {len(created)} component(s), expected >= {expect['min_components']}"
        )
    if "max_components" in expect and len(created) > expect["max_components"]:
        violations.append(
            f"{label}: {len(created)} component(s), expected <= {expect['max_components']}"
        )
    if "component_types" in expect:
        types = [f["type"] for f in created]
        violations.extend(
            f"{label}: no {wanted!r} among created types {types}"
            for wanted in expect["component_types"]
            if wanted not in types
        )
    if expect.get("revised"):
        if not revised:
            violations.append(f"{label}: expected a component.revised frame, saw none")
        else:
            violations.extend(
                f"{label}: component.revised.changed {revised[-1]['changed']} missing {field!r}"
                for field in expect["revised"].get("changed_contains", [])
                if field not in revised[-1]["changed"]
            )
    if "card_title_contains" in expect:
        titles = [reply_check.card_title(f) for f in created]
        violations.extend(
            f"{label}: no created card's title mentions {needle!r}; the titles are {titles}"
            for needle in _text_needles(expect, "card_title_contains")
            if not any(needle.lower() in title.lower() for title in titles)
        )
    if "max_card_series" in expect:
        violations.extend(
            f"{label}: {card.title!r} draws {len(card.series)} series, "
            f"expected <= {expect['max_card_series']}"
            for card in map(reply_check.reply_card, created)
            if len(card.series) > expect["max_card_series"]
        )
    if "fact_summary_contains" in expect:
        blob = json.dumps([f["fact_summary"] for f in created + revised]).lower()
        violations.extend(
            f"{label}: no created/revised fact_summary mentions {needle!r}"
            for needle in expect["fact_summary_contains"]
            if needle.lower() not in blob
        )

    if "message_contains" in expect or "message_excludes" in expect:
        texts = [f["text"] for f in frames if f["event"] == "message.complete"]
        message = "\n".join(texts).lower()
        if not texts:
            violations.append(f"{label}: expected a message.complete frame, saw none")
        violations.extend(
            f"{label}: the closing message does not mention {needle!r}"
            for needle in _text_needles(expect, "message_contains")
            if needle.lower() not in message
        )
        violations.extend(
            f"{label}: the closing message mentions {needle!r}"
            for needle in _text_needles(expect, "message_excludes")
            if needle.lower() in message
        )

    dones = [f for f in frames if f["event"] == "done"]
    if "blocks" in expect:
        manifest = dones[-1].get("composition") if dones else None
        block_count = len(manifest["blocks"]) if manifest else 0
        if block_count != expect["blocks"]:
            violations.append(
                f"{label}: {block_count} composition block(s), expected {expect['blocks']}"
            )
    if "activity_steps" in expect:
        # Steps that ran a data tool: a reply with no search makes none. The
        # agent's thought and status lines are steps too, but carry no
        # `tool`, and its `explain_dfo` reads the dfo-faq skill; neither says
        # anything about the route.
        steps = {
            f["step_id"]
            for f in frames
            if f["event"] == "activity.step" and f.get("tool") not in (None, "explain_dfo")
        }
        if len(steps) != expect["activity_steps"]:
            violations.append(
                f"{label}: {len(steps)} tool step(s), expected {expect['activity_steps']}"
            )

    if "step_tools" in expect:
        ran = {
            tool
            for f in frames
            if f["event"] == "activity.step"
            and f.get("status") == "complete"
            and (tool := f.get("tool")) is not None
        }
        violations.extend(
            f"{label}: no activity step completed {tool!r}; the turn's steps completed {sorted(ran)}"
            for tool in expect["step_tools"]
            if tool not in ran
        )

    if "elicitation" in expect:
        pauses = [f for f in frames if f["event"] == "elicitation.request"]
        if not pauses:
            violations.append(f"{label}: expected an elicitation.request, saw none")
        else:
            pause, rules = pauses[0], expect["elicitation"]
            questions = pause.get("questions") or []
            if rules.get("min_questions") and len(questions) < rules["min_questions"]:
                violations.append(
                    f"{label}: elicitation asks {len(questions)} question(s), "
                    f"expected >= {rules['min_questions']}"
                )
            for position, question in enumerate(questions, start=1):
                if "input" in rules and question.get("input") != rules["input"]:
                    violations.append(
                        f"{label}: elicitation question {position} input="
                        f"{question.get('input')}, expected {rules['input']}"
                    )
                offered = len(question.get("options") or [])
                if rules.get("min_options") and offered < rules["min_options"]:
                    violations.append(
                        f"{label}: elicitation question {position} has {offered} "
                        f"options, expected >= {rules['min_options']}"
                    )
                if (
                    "allow_free_text" in rules
                    and bool(question.get("allow_free_text")) is not rules["allow_free_text"]
                ):
                    violations.append(
                        f"{label}: elicitation question {position} "
                        f"allow_free_text={question.get('allow_free_text')}, "
                        f"expected {rules['allow_free_text']}"
                    )
            if "skippable" in rules and bool(pause.get("skippable")) is not rules["skippable"]:
                violations.append(
                    f"{label}: elicitation skippable={pause.get('skippable')}, "
                    f"expected {rules['skippable']}"
                )
    if expect.get("no_plan"):
        proposed = sum(1 for f in frames if f["event"] == "plan.proposed")
        if proposed:
            violations.append(f"{label}: {proposed} plan.proposed frame(s), expected none")
    if "plan" in expect:
        plans = [f for f in frames if f["event"] == "plan.proposed"]
        if not plans:
            violations.append(f"{label}: expected a plan.proposed, saw none")
        else:
            rules = expect["plan"]
            if rules.get("min_steps") and len(plans[0]["steps"]) < rules["min_steps"]:
                violations.append(
                    f"{label}: plan has {len(plans[0]['steps'])} steps, expected >= {rules['min_steps']}"
                )
            violations.extend(_operations_missing(plans, rules, label=label))
            top_version = max(p["version"] for p in plans)
            if rules.get("min_version") and top_version < rules["min_version"]:
                violations.append(
                    f"{label}: plan stayed at version {top_version}, expected >= {rules['min_version']}"
                )
            if rules.get("max_version") and top_version > rules["max_version"]:
                violations.append(
                    f"{label}: plan reached version {top_version}, expected <= {rules['max_version']}"
                )
    return violations


def _operations_missing(
    plans: list[dict[str, Any]], rules: dict[str, Any], *, label: str
) -> list[str]:
    """Each `plan.operations_contain` string the turn's highest-version plan
    never says of an ask it answers, matched case-insensitively.

    The words are those of the operations an undeclined ask lists in
    `answered_by` (`_party_words`). Step labels, requirement ids and every
    other sentence are left out, because they repeat the planner's own words
    for what was asked, whatever the plan keeps.
    """
    needles = rules.get("operations_contain") or []
    last = max(plans, key=lambda plan: plan["version"])
    operations = {op.get("id"): op for op in last.get("operations") or []}
    answering = [
        operations.get(op_id) or {}
        for ask in last.get("asks") or []
        if ask.get("declined") is None
        for op_id in ask.get("answered_by") or []
    ]
    said = " ".join(_party_words(op) for op in answering).lower()
    return [
        f"{label}: the operations answering the plan's asks never say {needle!r}"
        for needle in needles
        if needle.lower() not in said
    ]


# The groups an aggregate's sentence ends on, before its number among namesakes: ", grouped
# by year and by creditor." The last such words are the harness's, any before them a measure's.
_GROUPED_BY = re.compile(r".*, (grouped by [^,.()]+)(?: \(\d+\))?\.")


def _party_words(operation: dict[str, Any]) -> str:
    """The words of `operation`'s sentence that name the parties it keeps.

    A retrieve's sentence is Search's account of what its source holds,
    a rank's names its population after its last colon
    (`harness.cards.plan_card.populations`), and an aggregate's says after its measure
    what it is grouped by, read from the plan's structure
    (`harness.cards.plan_card.steps`). Any other sentence, and the opening of these two,
    restates the planner's `measure` and names no party.
    """
    sentence = operation.get("sentence") or ""
    if operation.get("kind") == "retrieve":
        return sentence
    if operation.get("kind") == "rank":
        return sentence.rpartition(": ")[2]
    if operation.get("kind") == "aggregate":
        grouped = _GROUPED_BY.match(sentence)
        return grouped[1] if grouped else ""
    return ""


def _check_mutation(turn: dict[str, Any], result: dict[str, Any], *, label: str) -> list[str]:
    expect = turn.get("expect", {})
    violations = check_expect_keys(turn, label=label)
    if "status" in expect and result["status"] != expect["status"]:
        violations.append(
            f"{label}: composition.mutate -> HTTP {result['status']}, expected {expect['status']}"
        )
    if "blocks" in expect:
        if result["manifest"] is None:
            violations.append(
                f"{label}: expected {expect['blocks']} manifest block(s) but the mutate "
                f"returned HTTP {result['status']} and no manifest"
            )
        else:
            block_count = len(result["manifest"].get("blocks", []))
            if block_count != expect["blocks"]:
                violations.append(
                    f"{label}: manifest has {block_count} block(s), expected {expect['blocks']}"
                )
    if "error" in expect:
        code = (result.get("error_body") or {}).get("error")
        if code != expect["error"]:
            violations.append(
                f"{label}: refusal body carries error {code!r}, expected {expect['error']!r}"
            )
    return violations


_JUDGE_INSTRUCTION = """\
You judge one recorded conversation with a data-analysis agent against a
list of properties. For each property answer yes or no with a one-sentence
rationale grounded in the evidence.

Rules:
- Answer yes ONLY when the evidence affirmatively demonstrates the
  property. Absence of evidence is a no.
- A property is never "inapplicable" unless its own text says when it may
  be skipped; the user's phrasing never waives a property.
- Judge each property independently; one property failing does not excuse
  or fail another.
- Within a turn, each message, plan, question (`elicitations`), step and component carries
  `at`, its position in the turn's event stream. The lists are grouped by
  kind, so compare `at` values to tell what happened first.
"""


def _elicitation_digest(frame: dict[str, Any], reply: dict[str, Any] | None) -> dict[str, Any]:
    """The questions the agent put to the user in one pause, each with its
    options by label and the answer the runner sent: an option reads as its
    label, free text as itself, a skipped question as "left to the agent".
    The answer is `None` when the turn ended unanswered and "skip" when the
    runner dismissed the whole pause."""
    sent = (reply or {}).get("answers") or {}
    asked = []
    for question in frame.get("questions") or []:
        options = question.get("options") or []
        labels = {option["id"]: option["label"] for option in options}
        answer = sent.get(question["id"])
        if reply is None:
            shown = None
        elif reply["decision"] != "answer":
            shown = reply["decision"]
        elif answer is None:
            shown = None
        elif answer["kind"] == "option":
            shown = labels.get(answer["option_id"], answer["option_id"])
        elif answer["kind"] == "options":
            shown = "; ".join(labels.get(i, i) for i in answer["option_ids"])
        elif answer["kind"] == "text":
            shown = answer["text"]
        elif answer["kind"] == "unit":
            shown = " ".join(
                str(answer[key]) for key in ("prices", "base_year", "currency") if key in answer
            )
        else:
            shown = "left to the agent"
        asked.append(
            {
                "question": question["question"],
                "options": [
                    {"label": option["label"], "description": option.get("description")}
                    for option in options
                ],
                "answer": shown,
            }
        )
    return {"questions": asked}


def _turn_digest(
    frames: list[dict[str, Any]], answers: dict[str, dict[str, Any]] | None = None
) -> dict[str, Any]:
    """The judge's view of one turn: texts, plan, steps, facts, the questions
    the agent asked with the replies sent, and the canvas as it stood when the
    turn ended, with no payloads. Without the canvas the judge cannot tell a
    replaced card from a duplicated one, since the stream shows two
    component.created events either way and only the manifest shows one block.
    Without the questions it cannot tell an agent that asked from one that did
    not, since a pause leaves only the label "Asking you a question" in the
    steps. Every message, plan, question, step and component entry carries
    `at`, the frame's position in the turn's stream: the lists group entries
    by kind, and `at` orders them across lists, so the judge can tell a
    figure drawn before a question from one drawn after it."""
    answers = answers or {}
    digest: dict[str, Any] = {
        "messages": [],
        "plans": [],
        "elicitations": [],
        "steps": [],
        "components": [],
    }
    for at, frame in enumerate(frames):
        event = frame["event"]
        manifest = frame.get("manifest") if event == "composition.updated" else None
        manifest = frame.get("composition") if event == "done" else manifest
        if manifest:
            digest["canvas_after_turn"] = [
                {
                    "component_id": block["component_id"],
                    "type": block["type"],
                    "title": block["title"],
                }
                for block in manifest["blocks"]
            ]
        if event == "message.complete":
            digest["messages"].append({"at": at, "text": frame["text"]})
        elif event == "plan.proposed":
            digest["plans"].append(
                {
                    "at": at,
                    "version": frame["version"],
                    "steps": [
                        {"label": s["label"], "description": s.get("description")}
                        for s in frame["steps"]
                    ],
                    "decisions": [
                        {"question": d["question"], "chosen": d["chosen"], "reason": d["reason"]}
                        for d in frame.get("decisions") or []
                    ],
                }
            )
        elif event == "elicitation.request":
            digest["elicitations"].append(
                {"at": at, **_elicitation_digest(frame, answers.get(frame["interrupt_id"]))}
            )
        elif event == "activity.step":
            digest["steps"].append(
                {
                    "at": at,
                    "label": frame["label"],
                    "status": frame["status"],
                    "detail": frame.get("detail"),
                }
            )
        elif event in ("component.created", "component.revised"):
            digest["components"].append(
                {
                    "at": at,
                    "event": event,
                    "type": frame.get("type"),
                    "fact_summary": frame["fact_summary"],
                    "changed": frame.get("changed"),
                }
            )
        elif event == "error":
            digest["error"] = frame["error"]
    return digest


async def judge_case(
    case: dict[str, Any],
    turn_frames: list[list[dict[str, Any]]],
    config: dict[str, Any],
    *,
    answers: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    # Lazy on purpose: judge-less runs (the whole contract layer) must not
    # pay the model SDK's import.
    from google.genai import Client, errors, types  # noqa: PLC0415

    # The judge model answers 503 or 429 under load; the SDK retries its
    # transient codes with backoff.
    client = Client(
        http_options=types.HttpOptions(
            retry_options=types.HttpRetryOptions(attempts=4, initial_delay=2.0, max_delay=30.0)
        )
    )
    message_turns = [turn for turn in case["turns"] if "message" in turn]
    evidence = {
        "turns": [
            {"user": turn["message"], **_turn_digest(frames, answers)}
            for turn, frames in zip(message_turns, turn_frames, strict=True)
        ]
    }
    schema = types.Schema(
        type=types.Type.ARRAY,
        items=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "rubric_id": types.Schema(type=types.Type.STRING),
                "verdict": types.Schema(type=types.Type.STRING, enum=["yes", "no"]),
                "rationale": types.Schema(type=types.Type.STRING),
            },
            required=["rubric_id", "verdict", "rationale"],
        ),
    )
    content = json.dumps(
        {
            "properties": [
                {"rubric_id": r["id"], "property": r["property"]} for r in case["rubrics"]
            ],
            "conversation": evidence,
        }
    )
    samples = []
    for _ in range(config.get("num_samples", 1)):
        try:
            response = await client.aio.models.generate_content(
                model=config["judge_model"],
                contents=content,
                config=types.GenerateContentConfig(
                    system_instruction=_JUDGE_INSTRUCTION,
                    response_schema=schema,
                    response_mime_type="application/json",
                    temperature=0.0,
                ),
            )
        except errors.APIError as error:
            if not isinstance(error, errors.ServerError) and error.code != 429:
                raise
            raise JudgeError(str(error)) from error
        samples.append(json.loads(response.text or "[]"))
    # Per rubric: fraction of samples answering yes, plus one rationale.
    scored = []
    for rubric in case["rubrics"]:
        verdicts = [
            entry
            for sample in samples
            for entry in sample
            if entry.get("rubric_id") == rubric["id"]
        ]
        yes = sum(1 for v in verdicts if v.get("verdict") == "yes")
        scored.append(
            {
                "rubric_id": rubric["id"],
                "score": yes / max(len(verdicts), 1),
                "rationales": [v.get("rationale") for v in verdicts],
            }
        )
    return scored


async def _run_scripted_case(case: dict[str, Any], *, engine: AsyncEngine) -> dict[str, Any]:
    """One case on its own scripted studio (its scripts are
    consumed as it runs), its conversations stored on `engine`, then the case's
    `checks` over what the models were shown. A model script that ran dry is a
    contract failure, since the case drove less than it says. `history` lists
    the history arms the case's turns ran, as their stored records name them
    (`_turn_history_arms`)."""
    from evals.studio import orchestrator_scripted  # noqa: PLC0415 -- the harness import chain is slow

    conversation_id = f"eval_{uuid.uuid4().hex[:12]}"
    async with orchestrator_scripted.orchestrator_client(case["scenario"], engine=engine) as (
        client,
        log,
    ):
        outcome = await run_case(
            client, case, conversation_id=conversation_id, on_turn=log.mark_turn
        )
    outcome["history"] = await _turn_history_arms(engine, conversation_id)
    outcome["contract"] += [
        f"the {agent} model's script ran out: the case drove fewer model calls than it needs"
        for agent in sorted(set(log.exhausted))
    ]
    evidence = case_checks.Evidence(turn_frames=outcome["turn_frames"], log=log.entries)
    outcome["expectation"] += case_checks.run_case_checks(case.get("checks", []), evidence)
    return outcome


async def _turn_history_arms(engine: AsyncEngine, conversation_id: str) -> list[str]:
    """The history arms the recorded turns of `conversation_id` ran, each
    once, sorted (`harness.turn.conversation.usage.TurnUsage.history`). A turn whose
    record names no arm counts as `unknown`."""
    from sqlalchemy import text  # noqa: PLC0415 -- scripted mode only

    async with engine.connect() as conn:
        records = (
            await conn.execute(
                text(
                    "SELECT t.record FROM conversation_turns t "
                    "JOIN conversations c ON c.id = t.conversation "
                    "WHERE c.conversation_id = :id"
                ),
                {"id": conversation_id},
            )
        ).scalars()
        return sorted(
            {(record.get("usage") or {}).get("history") or "unknown" for record in records}
        )


@asynccontextmanager
async def _live_client(url: str) -> AsyncGenerator[httpx2.AsyncClient]:
    # A remote server; the `eval-studio` recipe loads `.env` into the
    # environment before this runs, so the same STUDIO_API_TOKEN the server
    # enforces is here to read.
    headers = _bearer(os.environ.get("STUDIO_API_TOKEN"))
    async with httpx2.AsyncClient(
        base_url=url, timeout=httpx2.Timeout(300.0), headers=headers
    ) as client:
        yield client


def load_cases(mode: str, only: list[str] | None = None) -> list[dict[str, Any]]:
    """The cases that run in `mode`. A case's `scenario` may name an entry of
    the file's `scenarios`, which is then resolved into the case."""
    suite = json.loads(_CASES_PATH.read_text())
    scenarios = suite.get("scenarios", {})
    cases = [
        {**case, "scenario": scenarios[case["scenario"]]}
        if isinstance(case.get("scenario"), str)
        else case
        for case in suite["cases"]
        if mode in case["modes"]
    ]
    if only:
        cases = [case for case in cases if case["id"] in only]
    return cases


async def run_suite(
    *,
    mode: str,
    url: str,
    judge: bool,
    only: list[str] | None = None,
    engine: AsyncEngine | None = None,
) -> tuple[list[dict[str, Any]], bool]:
    """Run the cases of `mode` and return their records and whether the suite
    passed. Scripted mode stores its conversations on `engine` (an
    `AsyncEngine` with the harness tables applied); each case's conversation
    id is fresh, so one engine serves a whole run."""
    if mode == "scripted" and engine is None:
        raise ValueError("scripted mode needs the engine its studios store conversations on")
    config = json.loads(_CONFIG_PATH.read_text())
    cases = load_cases(mode, only)
    # A scripted case builds its own studio, so it needs no shared client.
    factory = nullcontext if mode == "scripted" else lambda: _live_client(url)
    results = []
    suite_passed = True
    async with factory() as client:
        for case in cases:
            started = time.monotonic()
            record: dict[str, Any] = {
                "id": case["id"],
                "xfail": case.get("xfail"),
                "contract_violations": [],
                "expectation_violations": [],
                "history": None,
            }
            try:
                if mode == "scripted":
                    assert engine is not None  # checked on entry
                    outcome = await _run_scripted_case(case, engine=engine)
                else:
                    assert client is not None  # only the scripted mode has none
                    outcome = await run_case(client, case, read_sources=read_turn_facts)
                    outcome["expectation"] += _frame_checks(case, outcome)
                record["contract_violations"] = outcome["contract"]
                record["expectation_violations"] = outcome["expectation"]
                # A live server runs the arm its own environment names, which
                # the runner cannot read.
                record["history"] = outcome.get("history")
                record |= {key: outcome[key] for key in _REPLY_RECORD_KEYS}
                if judge and case.get("rubrics"):
                    try:
                        record["rubric_scores"] = await judge_case(
                            case,
                            outcome["turn_frames"],
                            config,
                            answers=outcome.get("answers"),
                        )
                    except JudgeError as error:
                        record["judge_error"] = str(error)
                    else:
                        threshold = config.get("threshold", 1.0)
                        record["expectation_violations"] += [
                            f"rubric {entry['rubric_id']}: score {entry['score']:.2f} "
                            f"< {threshold} — {entry['rationales'][:1]}"
                            for entry in record["rubric_scores"]
                            if entry["score"] < threshold
                        ]
            except CaseError as error:
                # A non-200 on a stream route is a surface failure; xfail never
                # excuses it.
                record["contract_violations"] = [str(error)]
            except httpx2.HTTPError as error:
                record["contract_violations"] = [f"transport failure: {error!r}"]
            record["duration_s"] = round(time.monotonic() - started, 1)

            # An xfail marker excuses the missed EXPECTATIONS its case lists in
            # `xfail_misses` only: any other miss is a fault of its own. Contract
            # violations — invalid frames, broken stream discipline — fail
            # the case regardless: the contract layer has no known gaps.
            contract_broken = bool(record["contract_violations"])
            missed = bool(record["expectation_violations"])
            if contract_broken:
                record["status"] = "FAIL"
                suite_passed = False
            elif "judge_error" in record:
                # Unscored is not passed: the suite cannot claim the rubrics held.
                record["status"] = "JUDGE_ERROR"
                suite_passed = False
            elif case.get("xfail"):
                hidden = _other_misses(case, record["expectation_violations"])
                record["status"] = "FAIL" if hidden else "XFAIL" if missed else "XPASS"
                suite_passed = suite_passed and not hidden
            else:
                record["status"] = "FAIL" if missed else "PASS"
                suite_passed = suite_passed and not missed
            results.append(record)
            _print_record(record)
    return results, suite_passed


def _other_misses(case: dict[str, Any], missed: list[str]) -> list[str]:
    """The missed expectations of an xfail `case` that its marker was not written
    for. `xfail_misses` names each it was by how its violation opens: `rubric <id>`,
    the name of a case check or `FAILED_STEP_PROPOSED_AGAIN`."""
    excused = tuple(f"{name}: " for name in case["xfail_misses"])
    return [violation for violation in missed if not violation.startswith(excused)]


def _frame_checks(case: dict[str, Any], outcome: dict[str, Any]) -> list[str]:
    """The case's `checks` that read frames only, for a run with no request log."""
    wanted = case.get("checks", [])
    evidence = case_checks.Evidence(turn_frames=outcome["turn_frames"])
    return case_checks.run_case_checks(wanted, evidence)


def _print_record(record: dict[str, Any]) -> None:
    marker = {
        "PASS": "ok ",
        "FAIL": "FAIL",
        "XFAIL": "xf ",
        "XPASS": "XPASS?!",
        "JUDGE_ERROR": "JERR",
    }[record["status"]]
    line = f"[{marker}] {record['id']} ({record['duration_s']}s)"
    if record["status"] == "XFAIL":
        line += f"  (expected: {record['xfail']})"
    if record["status"] == "XPASS":
        line += f"  (marked xfail '{record['xfail']}' but PASSED — gap closed? retire the marker)"
    print(line)
    if "reply_verdict" in record:
        print(f"       - reply check: {record['reply_verdict']}")
    if record.get("reply_rules"):
        print(f"       - reply rules failed: {', '.join(record['reply_rules'])}")
    for statement in record.get("reply_undecided", []):
        print(f"       - reply undecided: {statement}")
    if record["status"] == "JUDGE_ERROR":
        print(f"       - [judge] {record['judge_error']}")
    if record["status"] in ("FAIL", "JUDGE_ERROR"):
        for violation in record["contract_violations"]:
            print(f"       - [contract] {violation}")
        for violation in record["expectation_violations"]:
            print(f"       - {violation}")


@asynccontextmanager
async def _scratch_database() -> AsyncGenerator[AsyncEngine]:
    """An engine on a fresh schema of the Postgres database
    `HARNESS_TEST_DATABASE_URL` names, with the harness tables applied. The
    schema is dropped on exit."""
    from harness.db.migrate import apply_pending  # noqa: PLC0415 -- scripted mode only
    from sqlalchemy import text  # noqa: PLC0415
    from sqlalchemy.ext.asyncio import create_async_engine  # noqa: PLC0415

    url = os.environ.get("HARNESS_TEST_DATABASE_URL")
    if not url:
        raise SystemExit("scripted mode needs HARNESS_TEST_DATABASE_URL; run `just pg-up`")
    schema = f"eval_{uuid.uuid4().hex[:12]}"
    admin = create_async_engine(url)
    async with admin.begin() as conn:
        await conn.execute(text(f"CREATE SCHEMA {schema}"))
    engine = create_async_engine(url, connect_args={"server_settings": {"search_path": schema}})
    try:
        await apply_pending(engine)
        yield engine
    finally:
        await engine.dispose()
        async with admin.begin() as conn:
            await conn.execute(text(f"DROP SCHEMA {schema} CASCADE"))
        await admin.dispose()


async def _main_suite(args: argparse.Namespace) -> tuple[list[dict[str, Any]], bool]:
    if args.mode != "scripted":
        return await run_suite(mode=args.mode, url=args.url, judge=args.judge, only=args.case)
    async with _scratch_database() as engine:
        return await run_suite(
            mode=args.mode, url=args.url, judge=args.judge, only=args.case, engine=engine
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=_MODES, required=True)
    parser.add_argument("--url", default="http://localhost:8080")
    parser.add_argument("--judge", action="store_true", help="score rubrics with the judge model")
    parser.add_argument("--case", action="append", help="run only these case ids", default=None)
    parser.add_argument(
        "--history",
        choices=("digest", "full", "split"),
        default="digest",
        help=(
            "scripted mode: the STUDIO_HISTORY the in-process studio runs. The case "
            "conversation ids are fresh each run, so `split` puts a case on a random arm."
        ),
    )
    args = parser.parse_args()
    if args.mode == "scripted":
        # The paired eval gate compares cases run to run, so every case runs one
        # arm, whatever the environment names.
        os.environ["STUDIO_HISTORY"] = args.history

    if args.mode == "live" and args.judge is False:
        print("note: live mode without --judge runs the contract layer only\n")

    results, passed = asyncio.run(_main_suite(args))
    counts: dict[str, int] = {}
    for record in results:
        counts[record["status"]] = counts.get(record["status"], 0) + 1
    print("\n" + ", ".join(f"{v} {k}" for k, v in sorted(counts.items())) or "no cases matched")
    verdicts = [record["reply_verdict"] for record in results if "reply_verdict" in record]
    print(
        "reply check: "
        + ", ".join(
            f"{verdicts.count(verdict)} {verdict}" for verdict in reply_check.REPLY_VERDICTS
        )
    )

    _RESULTS_DIR.mkdir(exist_ok=True)
    out = _RESULTS_DIR / f"{args.mode}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"results: {out}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
