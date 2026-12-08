"""The served planner's model, requests and transcript over entries that amend and replay.

Each test runs a script on a scripted google-genai client through the adapter, as
the turn's `planner` node runs it (`tests.support.agents.planner_host.PlannerHarness`). The
scripts end a run on an ask, a refused `plan` call or text; the requests the
model received, the steps `session_steps` reads from the turn's transcript and
the stored state are checked as `tests.test_planner_node` checks them.
"""

from __future__ import annotations

import json
from typing import Any
from unittest import mock

import pytest
from google.genai import Client, types
from harness.agents.host import adapter as planner_adapter
from harness.agents.host.adapter import PlannerAdapter
from harness.agents.models.settings import AgentSettings
from harness.agents.models.surface import ModelNameRefusedError
from harness.agents.planner.prompt.declaration import PLAN_NAME
from harness.pipeline.surface.tool_surface import FixtureSurface
from harness.plan.model.plan import Plan
from harness.settings import Settings
from testkit.harness.scripted_genai import Request, ScriptedGenai, call_part, reply

from ...support.agents.context_probe import prefix_key
from ...support.agents.planner_expectations import expect, expectation_name, expected, shared
from ...support.agents.planner_host import PlannerHarness, planner_calls
from ...support.agents.planner_node import (
    MODEL,
    QUESTION,
    SIGNED,
    UNREAD,
    ask_part,
    run_planner_entry,
    texts,
)
from ...support.agents.translated_plan import _translated_plan

# Gemini's documented placeholder for a first function call sent unsigned.
SKIP_THOUGHT_SIGNATURE = b"skip_thought_signature_validator"


@pytest.fixture
def plan(decision: Any, requirement: Any, derived_requirement: Any) -> Plan:
    return _translated_plan(decision, requirement, derived_requirement)


# --- The model ----------------------------------------------------------------------------


def _adapter(
    scripted: ScriptedGenai,
    *,
    model: str | None = None,
) -> PlannerAdapter:
    """The served planner over an empty fixture surface, its model calls answered by
    `scripted`, on the model `model` names where given."""
    return PlannerAdapter(
        settings=Settings(),
        agent_settings=AgentSettings(planner_model_name=model) if model else AgentSettings(),
        surface=FixtureSurface(schemas=[]),
        client=scripted.client,
    )


async def _planned(adapter: PlannerAdapter) -> None:
    """One entry of `adapter` whose model asks the user a question."""
    await PlannerHarness().run(adapter, question=QUESTION, readings=[])


@pytest.mark.parametrize("named", [MODEL, f"Gemini:{MODEL}"])
async def test_the_planner_calls_the_gemini_model_adks_registry_resolves(named: str) -> None:
    """A planner model name with a class prefix names the same model in every request
    as the name without one."""
    scripted = ScriptedGenai([reply(ask_part("a1"))])

    await _planned(_adapter(scripted, model=named))

    assert [request.model for request in scripted.requests] == [MODEL]


def _in_wire_order(config: types.GenerateContentConfig) -> str:
    """`config` as JSON in the order its fields and lists go on the wire, less the
    HTTP options each framework sets its own."""
    dumped = config.model_dump(mode="json", exclude_none=True)
    dumped.pop("http_options", None)
    return json.dumps(dumped)


@pytest.mark.usefixtures("hydrogen_studio")
async def test_a_planned_turns_config_is_sent_in_wire_order(request: pytest.FixtureRequest) -> None:
    """A planned turn's first request holds the stored config, field for field and
    list for list in the order sent, with the stored prefix key. Equal keys alone
    would not show the order, since the key sorts. The stored config is compared as
    the text it dumps to, which keeps its order."""
    scripted = ScriptedGenai([reply(ask_part("a1"))])
    await _planned(_adapter(scripted))
    (sent, *_) = scripted.requests
    in_order = _in_wire_order(sent.generate_config)
    key = prefix_key(sent.model, sent.generate_config)

    name = expectation_name(request)
    assert key is not None
    expect(name, {"config": shared(json.loads(in_order), "wire_order_request_config"), "key": key})
    stored = expected(name)
    assert json.dumps(stored["config"]) == in_order
    assert stored["key"] == key


def test_the_planner_refuses_a_model_that_is_not_gemini() -> None:
    with pytest.raises(ModelNameRefusedError, match="PLANNER_MODEL_NAME"):
        PlannerAdapter(
            settings=Settings(),
            agent_settings=AgentSettings(planner_model_name="claude-3-5-sonnet"),
            surface=FixtureSurface(schemas=[]),
        )


def _genai_client(*, vertexai: bool) -> Client:
    """A google-genai client that uses Vertex AI or the Gemini developer API,
    built without credentials."""
    client = mock.create_autospec(Client, instance=True)
    client.vertexai = vertexai
    return client


# A Gemini model named by its Vertex AI resource path.
_VERTEX_MODEL = f"projects/p/locations/global/publishers/google/models/{MODEL}"


_ON_VERTEX = "client uses Vertex AI"
_RESOURCE_PATH = "Vertex AI resource path"


@pytest.mark.parametrize(
    ("environment", "model_name", "vertexai", "refusal"),
    [
        pytest.param({}, MODEL, None, None, id="default-client-developer-api"),
        pytest.param(
            {"GOOGLE_GENAI_USE_VERTEXAI": "1"}, MODEL, None, _ON_VERTEX, id="default-client-vertex"
        ),
        pytest.param(
            {}, _VERTEX_MODEL, None, _RESOURCE_PATH, id="default-client-vertex-model-name"
        ),
        pytest.param(
            {}, _VERTEX_MODEL, False, _RESOURCE_PATH, id="developer-client-vertex-model-name"
        ),
        pytest.param({}, MODEL, True, _ON_VERTEX, id="client-on-vertex"),
        pytest.param({"GOOGLE_GENAI_USE_VERTEXAI": "1"}, MODEL, False, None, id="client-decides"),
    ],
)
def test_the_planner_refuses_a_model_that_would_call_vertex_ai(
    monkeypatch: pytest.MonkeyPatch,
    environment: dict[str, str],
    model_name: str,
    vertexai: bool | None,
    refusal: str | None,
) -> None:
    """A given client decides by its own `vertexai`. With none, the environment
    decides. The planner runs on the developer API, so it refuses a `projects/...`
    name, a Vertex AI resource path, whatever the client."""
    for name in ("GOOGLE_GENAI_USE_ENTERPRISE", "GOOGLE_GENAI_USE_VERTEXAI"):
        monkeypatch.delenv(name, raising=False)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    client = _genai_client(vertexai=vertexai) if vertexai is not None else None

    def build() -> PlannerAdapter:
        return PlannerAdapter(
            settings=Settings(),
            agent_settings=AgentSettings(planner_model_name=model_name),
            surface=FixtureSurface(schemas=[]),
            client=client,
        )

    if refusal is not None:
        with pytest.raises(RuntimeError, match=refusal):
            build()
    else:
        build()


@pytest.mark.parametrize(
    ("model_name", "refused"),
    [("claude-3-5-sonnet", ModelNameRefusedError), (_VERTEX_MODEL, RuntimeError)],
    ids=["not-gemini", "vertex-resource-path"],
)
def test_the_planners_model_is_refused_before_the_adapter_builds_anything(
    model_name: str, refused: type[Exception]
) -> None:
    with (
        mock.patch.object(planner_adapter, "build_studio_surface") as surface,
        pytest.raises(refused),
    ):
        PlannerAdapter(
            settings=Settings(),
            agent_settings=AgentSettings(planner_model_name=model_name),
        )

    surface.assert_not_called()


# --- Amendments ---------------------------------------------------------------------------

_AMENDMENT = "Show one total for the whole period."


def _text(request: Request) -> str:
    return "".join(
        part.text or "" for content in request.content_list for part in content.parts or ()
    )


@pytest.mark.parametrize("scenario", ["amendment", "ask-during-amendment"])
async def test_an_amendment_opens_a_turn_of_its_own_and_states_the_change_in_each_request(
    plan: Plan, scenario: str
) -> None:
    """An amendment opens a turn of its own, so its entry is its session's first, and
    the user's change is in the brief of every request the entry sends, with the
    answer to a question the planner asked on the way."""
    amended = {"prior_plan": plan.model_dump(mode="json"), "amendment": _AMENDMENT}
    scripts = {
        "amendment": ([reply(ask_part("a1"))], [amended]),
        "ask-during-amendment": (
            [reply(ask_part("a1")), *texts()],
            [amended, {**amended, "answer": {"answers": {"q1": {"kind": "text", "text": "2020"}}}}],
        ),
    }
    replies, runs = scripts[scenario]

    entry = await run_planner_entry(replies, runs)

    assert all(_AMENDMENT in _text(sent) for sent in entry.requests), entry.outputs
    assert len(entry.requests) == len(replies)


# --- Call ids and signatures on the wire --------------------------------------------------


async def test_an_unsigned_first_call_is_replayed_with_the_placeholder_signature() -> None:
    """Gemini signs the first function call of a response it thought before. One
    it sent unsigned is replayed with Gemini's placeholder signature."""
    entry = await run_planner_entry([reply(call_part(PLAN_NAME, UNREAD, id="p1")), *texts()])

    (replayed,) = [
        part
        for content in entry.requests[1].content_list
        for part in content.parts or ()
        if part.function_call is not None and part.function_call.id == "p1"
    ]
    assert replayed.thought_signature == SKIP_THOUGHT_SIGNATURE


async def test_calls_without_ids_are_stored_under_adk_ids_and_replayed_without_them() -> None:
    """Gemini sends its function calls without ids. The planner gives each one
    an `adk-` id, stores the call and its answer under it, and sends the next
    request without it."""
    entry = await run_planner_entry(
        [reply(call_part(PLAN_NAME, UNREAD, signature=SIGNED)), *texts()]
    )

    assert [call["id"] for call in planner_calls(entry.records)] == ["adk-1"]
    assert all(
        part.function_call.id is None
        for content in entry.requests[1].content_list
        for part in content.parts or ()
        if part.function_call is not None
    )
