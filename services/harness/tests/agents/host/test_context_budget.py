"""Ceilings on what the served planner is handed, and their baseline.

The served planner (`harness.agents.planner.run.run_minimal_planner`, entered through
`harness.agents.host.adapter.PlannerAdapter`) sends every request the same prefix, its
system instruction (`harness.agents.planner.prompt.instruction.INSTRUCTION`) and its three tool
declarations (`harness.agents.planner.prompt.declaration.declarations`), and `contents` that open
on the brief (`harness.agents.planner.prompt.brief.render_brief`) and grow by the run's calls and
their answers. This file runs that planner on a `ScriptedGenai` client, measures each
request it sent with `context_probe.compose`, and holds the parts to ceilings:

- the static prefix, in o200k tokens, to `PREFIX_TOKEN_BOUND`, the one bound on it;
- one `get_skill` page to `SKILL_PAGE_CEILING`, which data-mcp's page size
  (`data_mcp.skills.client.PAGE_CHARS`) sets;
- the recorded brief and the rest of the run's history to ceilings measured from a
  recorded scenario, 25% above the measurement;
- the user's own words in the brief, at the largest the wire and the orchestrator
  allow, to the ceiling `MAX_QUESTION_CHARS` derives.

The fenced foreign-agent relay is the exception to every other ceiling's rounding: no
relayed text may reach the planner at all. An agent framework relays another agent's
turn into a request as fenced user text, as an earlier framework did, and no other
agent runs inside a planner run, so any relayed part is a regression.

Every ceiling is proved live by `test_every_ceiling_fails_when_its_segment_grows`,
which hands the same comparison a request built past each one. The relay guard's
proof is `test_the_relay_check_measures_a_relay_that_is_there`, since a check for zero
that cannot go non-zero would pass whatever the code did.

Character counts, for the reasons `context_probe`'s docstring gives, except the
prefix: its bound is in o200k tokens, the count the planner-entry eval reports
(`evals.planner_entry.minimal_entry.prefix_tokens`). A failure message names `just
context-baseline` because a deliberate change means re-measuring as well as raising a
number. The diff of `context_baseline.json` is the review artifact, and it shows which
bucket moved and by how much.

Three gates, following `services/data-mcp/tests/search/test_digest_budget.py`'s shape,
because a checked-in baseline on its own rots: the pairing gate (every scenario has a
row and every row has a scenario), the ceilings as named constants in this file that
regeneration cannot move, and mechanism assertions that state a property, not a
number. The mechanism assertions are what survives someone running `just
context-baseline` carelessly.

One mechanism assertion is about stability, not size. The planner's prefix is cached:
Gemini's implicit caching matches the leading run of a request it has seen before,
which opens on the system instruction, the tool declarations and the tool config
(`context_probe.prefix_key` hashes them with the model). The saving depends on the
prefix being byte-identical from call to call, which is why
`test_the_cached_prefix_is_stable_across_a_run` exists.

The realistic scenario's state carries the question, asks and search readings a
deployed planner call recorded (`_RECORDED_BRIEF_PATH`). The planner loads a skill
with `get_skill`, answered with one full page, then sends a program `plan` answers
with a problem, then answers in text twice: the first is answered with
`harness.agents.planner.run.NO_CALL_NUDGE`, the second ends the run refused. The largest
request on record is that last generation, which carries the brief, the skill page,
the program, its problems and the nudge. The `ANSWERED` scenario is the run that
resumes on the user's answer to the planner's ask, whose brief carries the question
asked and the answer.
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

# The budget guards the prompts that ship, run on the model that ships (`helium_studio`).
pytestmark = pytest.mark.usefixtures("helium_studio")

# The root conftest.py chdirs every test into a tmp_path, so this must be absolute.
_BASELINE_PATH = (
    Path(__file__).resolve().parents[2] / "fixtures" / "agents" / "context_baseline.json"
)

_REGENERATE = "just context-baseline"

_ENCODING = tiktoken.get_encoding("o200k_base")


# Ceilings -----------------------------------------------------------------------

# The static prefix every planner request repeats, in o200k tokens: the system
# instruction, and each tool declaration as compact JSON, as the request carries them.
# Measured 1,795. It is the prefix the shared explicit cache holds and Gemini's
# implicit cache matches, so it is billed on every call that misses both, and every
# token of it is read before the brief. The bound is deliberate: an instruction or
# declaration edit that crosses it is a decision to raise it, not a re-measure.
PREFIX_TOKEN_BOUND = 1_800

# The `get_skill` answer in the planner's `contents`, bucketed as
# `functionResponse:get_skill`: one full page of a skill file
# (`data_mcp.skills.client.PAGE_CHARS`, 32,000 chars) plus the closing line naming the
# next call, as the request serialises it. Measured 32,669 on a page of short Markdown
# lines, where escaping each line break adds a char. This bounds one call. Nothing
# caps how many skill pages one planner run reads besides
# `harness.agents.planner.run.MAX_GENERATIONS` and the turn's budget.
SKILL_PAGE_CEILING = 40_800

# The brief in the realistic scenario (`text(planner-brief)`): the recorded question,
# its two asks and three readings. Measured 816.
RECORDED_BRIEF_CEILING = 1_020

# The planner's `contents` on its largest realistic request, less the skill page and
# the brief, which `SKILL_PAGE_CEILING` and `RECORDED_BRIEF_CEILING` bound on their
# own: the `get_skill` call, the program and the problems `plan` answered it with, the
# model's text and the nudge. Measured 523.
PLANNER_CONTENTS_CEILING = 654


# The measured scenarios ---------------------------------------------------------

REALISTIC = "realistic"

# The run that resumes on the user's answer to the planner's ask.
ANSWERED = "answered"

# The question the `ANSWERED` scenario's planner asks, and the user's answer to it.
_ASKED = "Which years should the table cover?"
_ANSWER = "1990 to 2024"

# The question, asks and readings the deployed planner's first call of a recorded turn
# carried: the second turn of a Studio conversation about Guatemala's GDP and
# population, with three search readings and two asks.
_RECORDED_BRIEF_PATH = (
    Path(__file__).resolve().parents[2]
    / "fixtures"
    / "agents"
    / "brief_guatemala_gdp_population.json"
)


def _recorded_state() -> dict[str, Any]:
    """The turn's state as the orchestrator hands it to the planner: the question,
    the asks and this turn's search readings, from `_RECORDED_BRIEF_PATH`."""
    recorded = json.loads(_RECORDED_BRIEF_PATH.read_text())
    return {
        ORCHESTRATOR_BRIEF_KEY: recorded["question"],
        ASKS_STATE_KEY: recorded["asks"],
        ORCHESTRATOR_SEARCHES_KEY: recorded["readings"],
    }


def _skill_page() -> ToolCallResult:
    """A `get_skill` answer as long as data-mcp serves: one full page and its closing line.

    The skill text is short Markdown lines, longer than one page, so
    `data_mcp.skills.client.page_of` cuts a full page and the answer ends on the line
    naming the next call.
    """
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
    """A reply of answer text, which calls no tool."""
    return reply(text_part(text))


def _realistic_script(spec_id: str) -> list[Reply]:
    """The planner's script for the realistic run: a skill page, a program whose
    second step computes from a step it never defines, which `plan` answers with the
    problem, then text twice, which ends the run."""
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
    """`request`, as the planner sent it to Gemini, in the shape
    `context_probe.compose` measures."""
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
    """Every request of the realistic run, as `compose` records and as sent."""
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
    """Every request of a turn whose planner asks the user, then of the run that
    resumes on the answer and answers in text twice."""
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


# Baseline -----------------------------------------------------------------------


def _baseline_key(record: dict[str, Any]) -> str:
    return f"{record['scenario']}/{record['agent']}[{record['call_index']}]"


def _write_baseline(records: list[dict[str, Any]], declaration_digests: dict[str, str]) -> None:
    # `indent=2` plus a trailing newline matches the `pretty-format-json` pre-commit
    # hook's own formatting (`--indent=2 --no-sort-keys`), so it leaves this file
    # alone, the same way `digest_baseline.json` relies on.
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
    """The sha256 of the SDK's JSON of each `FunctionDeclaration` `request` holds
    (`model_dump_json(exclude_none=True)`, keys in the SDK's order), in the order the
    request holds them.

    The character counts in the records cannot see a declaration reordered or edited
    at the same length. This digest can.
    """
    declarations = [
        json.loads(declaration.model_dump_json(exclude_none=True))
        for declaration in _function_declarations(request)
    ]
    text = json.dumps(declarations, ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


Measured = dict[str, tuple[list[dict[str, Any]], list[ModelRequest]]]


@pytest.fixture
async def measured() -> Measured:
    """Every scenario at once, keyed by scenario -> `(records, requests)`.

    Both loads come from one run: a test that reads a record and a test that reads a
    request are looking at the same capture, so the stability assertions and the size
    assertions can never describe different rounds.

    The baseline rewrite is env-gated the way `test_digest_budget.py`'s own is and
    wrapped by the `context-baseline` `just` recipe. It happens here, in the fixture
    every test reads through, so the ceilings are checked against the freshly written
    file, not a skipped gate.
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
    """Every composition record from every scenario, sizes only."""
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
    """Gate 1 (pairing), then gate 2's numbers: the baseline and the tree agree.

    Pairing first, both ways: every measured request has a baseline row and every row
    has a measured request, so a scenario that stopped running cannot leave a stale row
    behind looking like agreement. Then the numbers, field by field, so a failure names
    the segment that moved. `just context-baseline` rewrites this gate, which is why
    the mechanism assertions exist.
    """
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
    """Every request the planner sends declares its tools as the baseline hashes them.

    A declaration reordered, or edited at the same length, moves the digest while every
    character count stays put.
    """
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


# The ceilings -------------------------------------------------------------------

# The bucket `context_probe` files a `get_skill` answer under.
SKILL_BUCKET = f"functionResponse:{GET_SKILL_NAME}"


def _prefix_tokens(request: ModelRequest) -> int:
    """`request`'s static prefix in o200k tokens: its system instruction, and each
    declaration as compact JSON, the count `minimal_entry.prefix_tokens` makes of the
    served planner's own."""
    return len(_ENCODING.encode(system_instruction_text(request))) + sum(
        len(_ENCODING.encode(compact_json(declaration.model_dump(mode="json", exclude_none=True))))
        for declaration in _function_declarations(request)
    )


def _largest(measured: Measured, scenario: str) -> tuple[dict[str, Any], ModelRequest]:
    """The record with the most `contents` chars in `scenario`, and its request."""
    records, requests = measured[scenario]
    assert records, f"no planner request captured for {scenario} (the round did not run)"
    index = max(range(len(records)), key=lambda at: records[at]["contents"]["total_chars"])
    return records[index], requests[index]


def _declare(record: dict[str, Any], request: ModelRequest) -> list[tuple[str, int, int]]:
    """`(label, measured, ceiling)` for every bound one request is held to."""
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
    """Every bound holds on the largest request the realistic run sent, and the prefix
    bound on every request of every scenario.

    The request has to carry the full skill page the scenario serves and the brief, so
    a round that stopped calling `get_skill`, or a brief whose opening moved out of its
    bucket, cannot clear a ceiling by measuring nothing.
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
    """The `ANSWERED` rows measure the brief a resume renders: the run that resumes on
    the user's answer opens on a brief naming the question the planner asked and the
    words the user answered it with."""
    _records, requests = measured[ANSWERED]
    assert len(requests) == 3, f"expected the asking request and two resumed ones: {requests}"
    brief = "".join(part.text or "" for part in requests[1].contents[0].parts or [])

    assert brief.startswith(BRIEF_MARKER)
    assert f'You asked: "{_ASKED}"\nThe user answered: {_ANSWER}' in brief


def test_no_relayed_foreign_agent_text_reaches_the_planner(
    records: list[dict[str, Any]],
) -> None:
    """No relayed text reaches the planner, tagged with an author or not.

    Translation runs inside the planner's own `plan` call, and no other agent's turn is
    written into a planner request, so no fenced relay belongs in one.
    """
    assert records, "no planner request captured (the rounds did not run)"
    for record in records:
        found = relay_buckets(record)
        assert not found, (
            f"{_baseline_key(record)}: the planner is carrying relayed foreign-agent "
            f"text: {found}. Another agent's turn is relayed into this request."
        )


def test_the_relay_check_measures_a_relay_that_is_there() -> None:
    """The relay guard is only meaningful if the bucket can be non-empty.

    The control for `test_no_relayed_foreign_agent_text_reaches_the_planner`: a bucket
    that always read empty, or a marker match that had drifted from the relay's framing,
    would pass that test for the wrong reason. The relay built here is the earlier
    framework's framing: one tagged part naming the author, then the fenced payload.
    """
    request = _request(relay=("dfo_orchestrator", 4_000))
    record = compose(request, agent="planner", scenario=REALISTIC, call_index=0)

    found = relay_buckets(record)
    assert set(found) == {"dfo_orchestrator", "untagged"}, found
    assert all(found.values()), found


# Mechanism assertions -----------------------------------------------------------
#
# Properties, not numbers, so `just context-baseline` cannot absorb a regression by
# rewriting them.


def test_the_cached_prefix_is_stable_across_a_run(measured: Measured) -> None:
    """Each consecutive pair of requests carries a byte-identical cached prefix.

    Between two requests of a run, `config.system_instruction` is byte-identical and so
    is `context_probe.prefix_key`: the hash of the model, the system instruction, the
    tool declarations as sent and the tool config. A mismatch loses the implicitly
    cached share of every request after it, with nothing in the log to show for it.
    The realistic run crosses the nudge, which starts a
    second model run on the first one's messages, so the pair across it is checked too.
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
    """Each planner request's `contents` begins with the previous one's, unchanged.

    Gemini's implicit caching matches a leading run of contents, so a run whose earlier
    turn was rewritten, not merely appended to, would miss the cache from the rewrite
    onward. The realistic run's last request follows the nudge, which a second model
    run sends after the first run's messages, so the check covers that seam.
    """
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


# Failable fixtures --------------------------------------------------------------
#
# Each ceiling above is proved live by handing the same comparison a request built to
# exceed it and confirming every bound reports. The request is fabricated here, not by
# editing production code to inflate the real scenario.

# Size of every segment in the deliberately inflated request: past every ceiling above.
_INFLATED = 50_000


def _request(
    *,
    relay: tuple[str, int] | None = None,
    brief: int | None = None,
    skill: int | None = None,
    texts: int = 0,
) -> ModelRequest:
    """A `ModelRequest` carrying the served planner's three declarations, each with an
    oversized description, an oversized system instruction, and the parts asked for.

    `relay` prepends a fenced relay of `(author, chars)` in the framing the earlier
    framework emitted, so the relay bucket is exercised against a shape a framework
    used. `brief` prepends a brief of that many chars opening on `BRIEF_MARKER`, which
    is what `context_probe` buckets on. `skill` appends a `get_skill` answer of that
    many chars, and `texts` a plain text part of that many.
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
    """Each bound rejects a request past it, so no ceiling is dead."""
    request = _request(brief=_INFLATED, skill=SKILL_PAGE_CEILING + 1, texts=_INFLATED)
    inflated = compose(request, agent="planner", scenario=REALISTIC, call_index=0)

    checked = _declare(inflated, request)
    reported = {label for label, value, ceiling in checked if value > ceiling}
    expected = {label for label, _, _ in checked}
    assert reported == expected, (
        "a ceiling did not fail on a request built to exceed it, so that bound is not "
        f"live. Missing from the reported set: {sorted(expected - reported)}"
    )


# The user's words at their legal maximum ------------------------------------------
#
# The brief carries three texts the user wrote or the orchestrator wrote for them: the
# question (`ORCHESTRATOR_BRIEF_KEY`, the orchestrator's `plan` brief, which no schema
# caps), the change typed on a plan card and a typed answer to the planner's ask (each
# up to `harness.wire.requests.MAX_INTERRUPT_TEXT_CHARS` on the wire, and carried whole once
# stored). `render_brief` cuts each at `MAX_QUESTION_CHARS`, so the brief they render
# is bounded by that cap whatever arrives.

_BIG = 100_000


def _brief_of(question: str, change: str, answer: str) -> str:
    """The brief over a state holding only `question`, on an entry carrying the user's
    `change` and their `answer` to the question `_ASKED`."""
    return render_brief(
        {ORCHESTRATOR_BRIEF_KEY: question},
        skill_descriptions={},
        change=change,
        answered=(_ASKED, answer),
    ).text


def _user_words_ceiling() -> int:
    """The brief with every user text at `MAX_QUESTION_CHARS`: its framing, measured on
    one-character texts, and the three texts at the cap."""
    return len(_brief_of("q", "c", "a")) + 3 * (MAX_QUESTION_CHARS - 1)


def _largest_user_words_brief() -> str:
    """A 100,000-character question, and a change and an answer at the wire's cap."""
    return _brief_of("q" * _BIG, "c" * MAX_INTERRUPT_TEXT_CHARS, "a" * MAX_INTERRUPT_TEXT_CHARS)


def test_the_largest_user_words_render_at_the_ceiling_their_cut_derives() -> None:
    """Each user text past the cap renders cut to exactly `MAX_QUESTION_CHARS`, marked
    as cut, so the brief is the derived ceiling to the character."""
    brief = _largest_user_words_brief()

    assert len(brief) == _user_words_ceiling(), (
        f"the brief over the largest user words is {len(brief):,} chars, the cut derives "
        f"{_user_words_ceiling():,}: a text is no longer cut at MAX_QUESTION_CHARS"
    )
    assert brief.count(CUT_MARKER) == 3


def test_the_user_words_ceiling_fails_without_the_cut(monkeypatch: pytest.MonkeyPatch) -> None:
    """The control: with `render_brief`'s cut gone, the same words pass the ceiling."""
    monkeypatch.setattr(brief_module, "cut_user_text", lambda text, cap: text)

    assert len(_largest_user_words_brief()) > _user_words_ceiling()
