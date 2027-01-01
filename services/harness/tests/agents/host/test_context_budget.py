"""Ceilings on what the served planner is sent, in characters, except the prefix, which is in o200k
tokens.

After a deliberate change, run `just context-baseline` and read the diff of `context_baseline.json`.
The ceilings are constants here, so regenerating cannot move them.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pytest
import tiktoken
from data_mcp.skills.client import PAGE_CHARS, continuation_line, page_of, with_closing_line
from google.genai import types
from harness.agents.planner.prompt import brief as brief_module
from harness.agents.planner.prompt.brief import render_brief
from harness.agents.planner.prompt.declaration import PLAN_NAME
from harness.agents.planner.run import NO_CALL_NUDGE
from harness.pipeline.surface.tool_surface import FixtureSurface, ToolCallResult
from harness.plan.model.text import CUT_MARKER, MAX_QUESTION_CHARS
from harness.plan.state.plan_slots import ASKS_STATE_KEY
from harness.plan.texts import ASK_USER_NAME, GET_SKILL_NAME
from harness.public_mcp.catalogue import compact_json
from harness.turn.slots.keys import ORCHESTRATOR_BRIEF_KEY, ORCHESTRATOR_SEARCHES_KEY
from harness.wire.requests import MAX_INTERRUPT_TEXT_CHARS
from testkit.harness.scripted_genai import (
    Reply,
    Request,
    ScriptedGenai,
    call_part,
    reply,
    text_part,
)

from ...support.agents.context_probe import (
    BRIEF_BUCKET,
    BRIEF_MARKER,
    RELAY_MARKER,
    ModelRequest,
    bucket_chars,
    compose,
    contents_leading,
    prefix_key,
    relay_buckets,
    system_instruction_text,
)
from ...support.agents.planner_host import PlannerHarness, ask_call, plan_call, served_planner
from ...support.agents.session_events import one_answer

pytestmark = pytest.mark.usefixtures("helium_studio")

# The root `conftest.py` changes every test into a tmp_path, so this must be absolute.
_BASELINE_PATH = (
    Path(__file__).resolve().parents[2] / "fixtures" / "agents" / "context_baseline.json"
)

_REGENERATE = "just context-baseline"

_ENCODING = tiktoken.get_encoding("o200k_base")


# The system instruction and each tool declaration. The prefix is billed on every call that misses
# the cache.
PREFIX_TOKEN_BOUND = 1_872

# One full page of a skill file plus the closing line, 25% above the measurement.
SKILL_PAGE_CEILING = 40_800

RECORDED_BRIEF_CEILING = 1_020

PLANNER_CONTENTS_CEILING = 654


REALISTIC = "realistic"

ANSWERED = "answered"

_ASKED = "Which years should the table cover?"
_ANSWER = "1990 to 2024"

_RECORDED_BRIEF_PATH = (
    Path(__file__).resolve().parents[2]
    / "fixtures"
    / "agents"
    / "brief_guatemala_gdp_population.json"
)


def _recorded_state() -> dict[str, Any]:
    recorded = json.loads(_RECORDED_BRIEF_PATH.read_text())
    return {
        ORCHESTRATOR_BRIEF_KEY: recorded["question"],
        ASKS_STATE_KEY: recorded["asks"],
        ORCHESTRATOR_SEARCHES_KEY: recorded["readings"],
    }


def _skill_page() -> ToolCallResult:
    line = "- A caveat the answer has to state, with the definition it rests on.\n"
    text = line * (2 * PAGE_CHARS // len(line))
    page = page_of(text, 0)
    closing = continuation_line(
        skill_id="dfo-faq",
        path="SKILL.md",
        page=page,
        length=len(text),
        digest="sha256:" + "0" * 64,
    )
    return ToolCallResult(is_error=False, text=with_closing_line(page.text, closing))


def _says(text: str) -> Reply:
    return reply(text_part(text))


def _realistic_script(spec_id: str) -> list[Reply]:
    """The program's second step computes from a step it never defines, which `plan` answers with
    the problem.
    """
    program = {
        "steps": [
            {"id": "gdp", "op": "read", "spec": spec_id, "ask": [0]},
            {"id": "per_person", "op": "share_of", "of": "gdp", "per": "people", "ask": [1]},
        ]
    }
    return [
        reply(call_part(GET_SKILL_NAME, {"skill_id": "dfo-faq"})),
        reply(plan_call(program)),
        _says("nothing to submit"),
        _says("nothing to submit"),
    ]


def _as_model_request(request: Request) -> ModelRequest:
    return ModelRequest(
        model=request.model, contents=request.content_list, config=request.generate_config
    )


def _composed(
    scripted: ScriptedGenai, scenario: str
) -> tuple[list[dict[str, Any]], list[ModelRequest]]:
    requests = [_as_model_request(request) for request in scripted.requests]
    records = [
        compose(request, agent="planner", scenario=scenario, call_index=index)
        for index, request in enumerate(requests)
    ]
    return records, requests


async def _realistic_round() -> tuple[list[dict[str, Any]], list[ModelRequest]]:
    state = _recorded_state()
    spec_id = state[ORCHESTRATOR_SEARCHES_KEY][0]["spec_id"]
    scripted = ScriptedGenai(_realistic_script(spec_id))
    adapter = served_planner(
        scripted, surface=FixtureSurface(schemas=[], responses={GET_SKILL_NAME: _skill_page()})
    )

    output = await PlannerHarness(state).run(
        adapter, question=state[ORCHESTRATOR_BRIEF_KEY], readings=[]
    )

    assert output is not None and "refused" in output, output
    return _composed(scripted, REALISTIC)


async def _answered_round() -> tuple[list[dict[str, Any]], list[ModelRequest]]:
    state = _recorded_state()
    scripted = ScriptedGenai(
        [reply(ask_call(_ASKED)), _says("nothing to submit"), _says("nothing to submit")]
    )
    adapter = served_planner(scripted)
    harness = PlannerHarness(state)
    question = state[ORCHESTRATOR_BRIEF_KEY]

    assert await harness.run(adapter, question=question, readings=[]) is None
    resumed = await harness.run(
        adapter, question=question, readings=[], answer=one_answer({"text": _ANSWER})
    )

    assert resumed is not None and "refused" in resumed, resumed
    return _composed(scripted, ANSWERED)


def _baseline_key(record: dict[str, Any]) -> str:
    return f"{record['scenario']}/{record['agent']}[{record['call_index']}]"


def _write_baseline(records: list[dict[str, Any]], declaration_digests: dict[str, str]) -> None:
    payload = {
        "records": sorted(
            records, key=lambda item: (item["scenario"], item["agent"], item["call_index"])
        ),
        "declaration_digests": declaration_digests,
    }
    _BASELINE_PATH.write_text(json.dumps(payload, indent=2) + "\n")


def _function_declarations(request: ModelRequest) -> list[types.FunctionDeclaration]:
    return [
        declaration
        for tool in request.config.tools or []
        if isinstance(tool, types.Tool)
        for declaration in tool.function_declarations or []
    ]


def _declarations_digest(request: ModelRequest) -> str:
    declarations = [
        json.loads(declaration.model_dump_json(exclude_none=True))
        for declaration in _function_declarations(request)
    ]
    text = json.dumps(declarations, ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


Measured = dict[str, tuple[list[dict[str, Any]], list[ModelRequest]]]


@pytest.fixture
async def measured() -> Measured:
    """The baseline rewrite happens here, so the ceilings are checked against the freshly written
    file.
    """
    measured = {REALISTIC: await _realistic_round(), ANSWERED: await _answered_round()}
    if os.environ.get("CONTEXT_BASELINE_UPDATE") == "1":
        _write_baseline(
            [record for records, _requests in measured.values() for record in records],
            {"served": _declarations_digest(measured[REALISTIC][1][0])},
        )
    return measured


@pytest.fixture
def records(measured: Measured) -> list[dict[str, Any]]:
    return [record for records, _requests in measured.values() for record in records]


def _segments(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "system_instruction_chars": record["system_instruction_chars"],
        "declaration_total_chars": record["declaration_total_chars"],
        "declarations": record["declarations"],
    }


def test_the_checked_in_baseline_matches_today_s_measurement(
    records: list[dict[str, Any]],
) -> None:
    """A scenario that stopped running cannot leave a stale row behind."""
    baseline = json.loads(_BASELINE_PATH.read_text())
    expected = {_baseline_key(record): record for record in baseline["records"]}
    measured = {_baseline_key(record): record for record in records}

    missing = sorted(set(measured) - set(expected))
    stale = sorted(set(expected) - set(measured))
    assert not missing, (
        f"requests with no baseline row: {missing}. "
        f"A deliberate change means {_REGENERATE}, which re-measures every row."
    )
    assert not stale, (
        f"baseline rows for requests no longer made: {stale}. "
        f"A deliberate change means {_REGENERATE}, which drops what the code no longer sends."
    )

    for key in sorted(measured):
        before, after = expected[key], copy.deepcopy(measured[key])
        assert before["total_chars"] == after["total_chars"], (
            f"{key}: total_chars {before['total_chars']} -> {after['total_chars']}. "
            f"Run {_REGENERATE} to record a deliberate change."
        )
        assert _segments(before) == _segments(after), (
            f"{key}: a segment moved without the total moving. "
            f"before={_segments(before)} after={_segments(after)}. Run {_REGENERATE}."
        )
        assert before["contents"]["buckets"] == after["contents"]["buckets"], (
            f"{key}: contents buckets changed. "
            f"before={before['contents']['buckets']} after={after['contents']['buckets']}. "
            f"Run {_REGENERATE}."
        )


def test_the_checked_in_declaration_digest_matches_today_s_requests(measured: Measured) -> None:
    expected = json.loads(_BASELINE_PATH.read_text())["declaration_digests"]
    digests = {
        _declarations_digest(request)
        for _records, requests in measured.values()
        for request in requests
    }

    assert digests == {expected["served"]}, (
        f"the planner's declarations changed (sha256 {expected['served']} -> "
        f"{sorted(digests)}). Run {_REGENERATE} to record a deliberate change."
    )


SKILL_BUCKET = f"functionResponse:{GET_SKILL_NAME}"


def _prefix_tokens(request: ModelRequest) -> int:
    return len(_ENCODING.encode(system_instruction_text(request))) + sum(
        len(_ENCODING.encode(compact_json(declaration.model_dump(mode="json", exclude_none=True))))
        for declaration in _function_declarations(request)
    )


def _largest(measured: Measured, scenario: str) -> tuple[dict[str, Any], ModelRequest]:
    records, requests = measured[scenario]
    assert records, f"no planner request captured for {scenario} (the round did not run)"
    index = max(range(len(records)), key=lambda at: records[at]["contents"]["total_chars"])
    return records[index], requests[index]


def _declare(record: dict[str, Any], request: ModelRequest) -> list[tuple[str, int, int]]:
    skill = bucket_chars(record, SKILL_BUCKET)
    brief = bucket_chars(record, BRIEF_BUCKET)
    return [
        ("static prefix (o200k tokens)", _prefix_tokens(request), PREFIX_TOKEN_BOUND),
        ("planner brief", brief, RECORDED_BRIEF_CEILING),
        ("skill page", skill, SKILL_PAGE_CEILING),
        (
            "planner contents",
            record["contents"]["total_chars"] - skill - brief,
            PLANNER_CONTENTS_CEILING,
        ),
    ]


def test_no_segment_grows_past_its_ceiling(measured: Measured) -> None:
    """A round that stopped calling `get_skill`, or a brief that moved out of its bucket, cannot
    pass by measuring nothing.
    """
    record, request = _largest(measured, REALISTIC)
    assert bucket_chars(record, SKILL_BUCKET) > PAGE_CHARS, (
        f"{_baseline_key(record)} carries no full `get_skill` page: the round did not load one"
    )
    assert bucket_chars(record, BRIEF_BUCKET) > 0, (
        f"{_baseline_key(record)} carries no part opening on {BRIEF_MARKER!r}: the brief "
        "moved out of its bucket"
    )

    over = [
        f"{label}: {value} > ceiling {ceiling}"
        for label, value, ceiling in _declare(record, request)
        if value > ceiling
    ]
    over += [
        f"{_baseline_key(record)} static prefix: {tokens} tokens > {PREFIX_TOKEN_BOUND}"
        for records, requests in measured.values()
        for record, request in zip(records, requests, strict=True)
        if (tokens := _prefix_tokens(request)) > PREFIX_TOKEN_BOUND
    ]
    assert not over, (
        "a segment of the planner request outgrew its stated bound:\n  "
        + "\n  ".join(over)
        + f"\nA deliberate change means {_REGENERATE}, then this file's ceiling constant."
    )


def test_the_resumed_run_s_brief_carries_the_question_asked_and_the_answer(
    measured: Measured,
) -> None:
    _records, requests = measured[ANSWERED]
    assert len(requests) == 3, f"expected the asking request and two resumed ones: {requests}"
    brief = "".join(part.text or "" for part in requests[1].contents[0].parts or [])

    assert brief.startswith(BRIEF_MARKER)
    assert f'You asked: "{_ASKED}"\nThe user answered: {_ANSWER}' in brief


def test_no_relayed_foreign_agent_text_reaches_the_planner(
    records: list[dict[str, Any]],
) -> None:
    assert records, "no planner request captured (the rounds did not run)"
    for record in records:
        found = relay_buckets(record)
        assert not found, (
            f"{_baseline_key(record)}: the planner is carrying relayed foreign-agent "
            f"text: {found}. Another agent's turn is relayed into this request."
        )


def test_the_relay_check_measures_a_relay_that_is_there() -> None:
    """The control for the test above, which a bucket that always read empty would pass."""
    request = _request(relay=("dfo_orchestrator", 4_000))
    record = compose(request, agent="planner", scenario=REALISTIC, call_index=0)

    found = relay_buckets(record)
    assert set(found) == {"dfo_orchestrator", "untagged"}, found
    assert all(found.values()), found


# Properties, not numbers, so `just context-baseline` cannot absorb a regression by rewriting them.


def test_the_cached_prefix_is_stable_across_a_run(measured: Measured) -> None:
    """Gemini's implicit caching matches the leading bytes of a request, and a mismatch loses the
    cached share with nothing in the log.
    """
    _records, requests = measured[REALISTIC]
    assert len(requests) >= 2, (
        f"{REALISTIC}: only {len(requests)} request(s) captured, so there is no pair to "
        "compare. Two consecutive requests are what the cache prefix needs."
    )
    for index in range(len(requests) - 1):
        before, after = requests[index], requests[index + 1]
        first, second = f"request {index}", f"request {index + 1}"

        instruction_before = system_instruction_text(before)
        instruction_after = system_instruction_text(after)
        assert instruction_before == instruction_after, (
            f"{REALISTIC}: the system instruction differs between {first} and {second} "
            f"({len(instruction_before)} vs {len(instruction_after)} chars). Implicit "
            "caching matches the prefix it opens, so each variant misses the cache."
        )
        assert prefix_key(before.model, before.config) == prefix_key(after.model, after.config), (
            f"{REALISTIC}: the tool declarations or tool config differ between {first} and "
            f"{second}. Implicit caching matches the prefix they open, so each variant "
            "misses the cache."
        )


def test_the_leading_contents_of_a_run_are_only_ever_appended_to(measured: Measured) -> None:
    """A run whose earlier turn was rewritten would miss the cache from the rewrite onward."""
    _records, requests = measured[REALISTIC]
    assert len(requests) >= 2, f"{REALISTIC}: no pair of requests to compare"
    assert any(part.text == NO_CALL_NUDGE for part in requests[-1].contents[-1].parts or []), (
        f"{REALISTIC}: the last request does not follow the nudge"
    )
    signatures = [contents_leading(request) for request in requests]
    for index in range(len(signatures) - 1):
        before, after = signatures[index], signatures[index + 1]
        assert after[: len(before)] == before, (
            f"{REALISTIC}: request {index + 1}'s contents do not begin with request "
            f"{index}'s. {len(before)} leading contents compared. Implicit caching matches "
            "the leading contents, and a rewrite here loses the cached share silently."
        )


_INFLATED = 50_000


def _request(
    *,
    relay: tuple[str, int] | None = None,
    brief: int | None = None,
    skill: int | None = None,
    texts: int = 0,
) -> ModelRequest:
    """`relay` prepends a fenced relay of `(author, chars)`. `brief`, `skill` and `texts` append
    parts.
    """
    declarations = [
        types.FunctionDeclaration(name=name, description="x" * _INFLATED)
        for name in (PLAN_NAME, ASK_USER_NAME, GET_SKILL_NAME)
    ]
    contents: list[types.Content] = []
    if relay is not None:
        author, chars = relay
        contents.append(
            types.Content(
                role="user",
                parts=[
                    types.Part(
                        text=(
                            f"[{author}] called tool `plan` with parameters:\n"
                            f"{RELAY_MARKER}\n{{}}\n<<<END_QUOTED_AGENT_CONTENT>>>"
                        )
                    ),
                    types.Part(text=RELAY_MARKER + "\n" + "y" * chars),
                ],
            )
        )
    if brief is not None:
        contents.append(
            types.Content(role="user", parts=[types.Part(text=BRIEF_MARKER + "z" * brief)])
        )
    if skill is not None:
        contents.append(
            types.Content(
                role="user",
                parts=[
                    types.Part(
                        function_response=types.FunctionResponse(
                            name=GET_SKILL_NAME, response={"text": "k" * skill}
                        )
                    )
                ],
            )
        )
    if texts:
        contents.append(types.Content(role="model", parts=[types.Part(text="t" * texts)]))
    return ModelRequest(
        model="probe",
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=types.Content(parts=[types.Part(text="s " * _INFLATED)]),
            tools=[types.Tool(function_declarations=declarations)],
        ),
    )


def test_every_ceiling_fails_when_its_segment_grows() -> None:
    request = _request(brief=_INFLATED, skill=SKILL_PAGE_CEILING + 1, texts=_INFLATED)
    inflated = compose(request, agent="planner", scenario=REALISTIC, call_index=0)

    checked = _declare(inflated, request)
    reported = {label for label, value, ceiling in checked if value > ceiling}
    expected = {label for label, _, _ in checked}
    assert reported == expected, (
        "a ceiling did not fail on a request built to exceed it, so that bound is not "
        f"live. Missing from the reported set: {sorted(expected - reported)}"
    )


# No schema caps these texts. `render_brief` cuts each at `MAX_QUESTION_CHARS`.

_BIG = 100_000


def _brief_of(question: str, change: str, answer: str) -> str:
    return render_brief(
        {ORCHESTRATOR_BRIEF_KEY: question},
        skill_descriptions={},
        change=change,
        answered=(_ASKED, answer),
    ).text


def _user_words_ceiling() -> int:
    """The framing, measured on one-character texts, and the three texts at the cap."""
    return len(_brief_of("q", "c", "a")) + 3 * (MAX_QUESTION_CHARS - 1)


def _largest_user_words_brief() -> str:
    return _brief_of("q" * _BIG, "c" * MAX_INTERRUPT_TEXT_CHARS, "a" * MAX_INTERRUPT_TEXT_CHARS)


def test_the_largest_user_words_render_at_the_ceiling_their_cut_derives() -> None:
    brief = _largest_user_words_brief()

    assert len(brief) == _user_words_ceiling(), (
        f"the brief over the largest user words is {len(brief):,} chars, the cut derives "
        f"{_user_words_ceiling():,}: a text is no longer cut at MAX_QUESTION_CHARS"
    )
    assert brief.count(CUT_MARKER) == 3


def test_the_user_words_ceiling_fails_without_the_cut(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(brief_module, "cut_user_text", lambda text, cap: text)

    assert len(_largest_user_words_brief()) > _user_words_ceiling()
