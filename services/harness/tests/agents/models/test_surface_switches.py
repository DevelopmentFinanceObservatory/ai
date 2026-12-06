"""The model surface Studio's agents run with (`harness.surface`).

The models the surface runs and the startup refusals, the minimal tool
descriptions, the tool texts the `hydrogen` instruction set words its own way,
and the surface fingerprint on each model call's span.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
import sys
from typing import Any

import pytest
from google.genai import types
from harness import model_facing_limits
from harness import server as server_module
from harness.agents.models.gemini_model import gemini_model
from harness.agents.models.surface import (
    ModelNameRefusedError,
    SurfaceRefusedError,
    check_surface_models,
    gemini_model_name,
)
from harness.agents.orchestrator import agent as agent_module
from harness.agents.orchestrator import declarations, minimal_surface
from harness.agents.orchestrator.agent import Orchestrator, orchestrator_agent
from harness.agents.orchestrator.declarations import described_paths, tool_declaration
from harness.agents.orchestrator.run import Opening, run_orchestrator
from harness.chart_binding import ChartLimits
from harness.model_facing_limits import limits, stated
from harness.pipeline.surface.context import TurnHistory, current_history
from harness.server import create_app
from harness.settings import Settings
from harness.tools import texts as texts_
from harness.tools.build import TOOL_NAMES, build_orchestrator_tools
from opentelemetry import trace
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from presentation_mcp.assembler import holder

from ...chart_limits import admit
from ...scripted_genai import Request, ScriptedGenai, reply, text_part
from ..orchestrator.pai_runs import DIGESTS, TODAY

# A model `MODEL_SURFACES` does not name.
_FLASH = "gemini-3.8-flash"
_HYDROGEN = "gemini-4-hydrogen"
# Startup refuses before it opens the database.
_NO_DATABASE = "postgresql+asyncpg://refused@127.0.0.1:1/never"


async def _unused(**kwargs: Any) -> Any:
    raise AssertionError("no call expected")


def _tools() -> dict[str, Any]:
    tools = build_orchestrator_tools(resolver=_unused, executor=_unused)
    return {tool.__name__: tool for tool in tools}


def _full(tool: Any, *, hydrogen: bool = False) -> types.FunctionDeclaration:
    """`tool`'s declaration as its docstring and parameters state it, with the
    `hydrogen` parameter texts when `hydrogen`, and the chart limits stated:
    the texts the minimal surface replaces."""
    built = declarations._built(tool)
    if hydrogen:
        built = declarations._hydrogen(built)
    return model_facing_limits.state(built, limits())


async def _orchestrator_request() -> Request:
    """The first request the orchestrator sends."""
    tools = build_orchestrator_tools(resolver=_unused, executor=_unused)
    return await _request_of(orchestrator_agent(tools))


async def _request_of(orchestrator: Orchestrator) -> Request:
    """The first request `orchestrator` sends on a turn answered with text."""
    scripted = ScriptedGenai([reply(text_part("Hello."))])
    async for _ in run_orchestrator(
        orchestrator,
        history=None,
        state={"surface": "studio", **DIGESTS},
        turn_id="turn-1",
        model=gemini_model(
            "gemini-test",
            client=scripted.client,
            budget=None,
            role="orchestrator",
            passes_text=True,
        ),
        opening=Opening(question="Hello", today=TODAY, **DIGESTS),
    ):
        pass
    return scripted.requests[0]


# --- the surface each model runs -------------------------------------------------


@pytest.mark.parametrize(
    ("model", "planner_model"),
    [(_HYDROGEN, _HYDROGEN), (f"models/{_HYDROGEN}", f"Gemini:{_HYDROGEN}")],
)
def test_each_model_runs_the_surface_it_was_evaluated_with(model, planner_model) -> None:
    check_surface_models(model_name=model, planner_model_name=planner_model)


@pytest.mark.parametrize(
    ("model", "planner_model"),
    [("gemini-4-flash", _HYDROGEN), (_HYDROGEN, _FLASH)],
)
def test_a_model_with_no_surface_is_refused(model, planner_model) -> None:
    with pytest.raises(SurfaceRefusedError, match="has no surface"):
        check_surface_models(model_name=model, planner_model_name=planner_model)


def test_a_planner_model_name_the_developer_api_cannot_serve_is_refused() -> None:
    with pytest.raises(ModelNameRefusedError, match="PLANNER_MODEL_NAME"):
        check_surface_models(model_name=_HYDROGEN, planner_model_name="claude-sonnet-5-5")


def test_two_apps_build_in_one_process(monkeypatch, pg_database_url) -> None:
    monkeypatch.setenv("PLANNER_MODEL_NAME", _HYDROGEN)
    create_app(settings=Settings(database_url=pg_database_url, model_name=_HYDROGEN))
    create_app(settings=Settings(database_url=pg_database_url, model_name=_HYDROGEN))


async def test_the_app_builds_before_a_release_is_admitted_and_each_request_states_it(
    monkeypatch, pg_database_url
) -> None:
    """presentation-mcp admits the release in its lifespan, after `create_app`
    built the orchestrator. A request the orchestrator sends then states the
    admitted limits: 3 lines and 5 series under a lowered release."""
    monkeypatch.setattr(holder._holder, "_release", None)
    built: list[Orchestrator] = []

    def recorded_agent(*args: Any, **kwargs: Any) -> Orchestrator:
        built.append(orchestrator_agent(*args, **kwargs))
        return built[-1]

    monkeypatch.setattr(server_module, "orchestrator_agent", recorded_agent)
    monkeypatch.setenv("PLANNER_MODEL_NAME", _HYDROGEN)
    create_app(settings=Settings(database_url=pg_database_url, model_name=_HYDROGEN))
    (orchestrator,) = built
    lowered = ChartLimits(
        line_chart_series=3, series_per_component=5, table_rows=40, points_per_series=7
    )
    admit(monkeypatch, lowered)

    request = await _request_of(orchestrator)

    (tool,) = request.generate_config.tools or []
    assert isinstance(tool, types.Tool)
    (charts,) = [d for d in tool.function_declarations or [] if d.name == "make_charts"]
    sent = json.dumps(charts.model_dump(mode="json", exclude_none=True))
    assert "A line_chart draws at most 3 series, and a bar_chart or a table at most 5," in sent
    assert "would pass 40." in sent
    assert '"maxItems": 5' in sent
    assert "<limit:" not in json.dumps(
        [d.model_dump(mode="json", exclude_none=True) for d in tool.function_declarations or []]
    )


async def test_a_turn_with_no_release_admitted_runs_without_make_charts(
    monkeypatch, caplog
) -> None:
    """With no release admitted, a request leaves out `make_charts`, whose
    text states the limits, and serves the other tools as declared, as `/mcp`
    leaves out `chart`. The first such request in the process logs at ERROR."""
    orchestrator = orchestrator_agent(build_orchestrator_tools(resolver=_unused, executor=_unused))
    monkeypatch.setattr(holder._holder, "_release", None)
    agent_module._log_unadmitted.cache_clear()
    caplog.set_level(logging.ERROR, logger=agent_module.__name__)

    request = await _request_of(orchestrator)
    await _request_of(orchestrator)

    (tool,) = request.generate_config.tools or []
    assert isinstance(tool, types.Tool)
    sent = {d.name for d in tool.function_declarations or []}
    assert sent == set(TOOL_NAMES) - {"make_charts"}
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1
    assert "no release is admitted" in errors[0].getMessage()


_IMPORT_UNDER_AN_UNMAPPED_MODEL = """
import os
import harness.server, harness.agents.orchestrator.agent, harness.agents.orchestrator.run, harness.agents.planner.prompt.instruction
from harness.agents.models.surface import SurfaceRefusedError, check_surface_models
try:
    check_surface_models(
        model_name=os.environ["MODEL_NAME"], planner_model_name=os.environ["PLANNER_MODEL_NAME"]
    )
except SurfaceRefusedError:
    print("refused")
"""


def test_importing_the_studio_checks_no_model(tmp_path) -> None:
    """The modules that build Studio's agents import under a model
    `MODEL_SURFACES` does not name, so test collection checks no model. The
    check refuses it."""
    env = {**os.environ, "MODEL_NAME": "gemini-unmapped", "PLANNER_MODEL_NAME": "gemini-unmapped"}
    done = subprocess.run(
        [sys.executable, "-c", _IMPORT_UNDER_AN_UNMAPPED_MODEL],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "refused"


@pytest.mark.parametrize(
    ("model", "planner_model", "refusal"),
    [
        ("gemini-4-flash", "gemini-4-flash", SurfaceRefusedError),
        (_HYDROGEN, _FLASH, SurfaceRefusedError),
        (_FLASH, _HYDROGEN, SurfaceRefusedError),
        (_HYDROGEN, "claude-sonnet-5-5", ModelNameRefusedError),
    ],
)
def test_startup_refuses_a_model_with_no_surface(
    monkeypatch, model, planner_model, refusal
) -> None:
    monkeypatch.setenv("PLANNER_MODEL_NAME", planner_model)

    with pytest.raises(refusal):
        create_app(settings=Settings(database_url=_NO_DATABASE, model_name=model))


# --- minimal tool descriptions -------------------------------------------------


def _descriptions(node: Any) -> list[str]:
    if isinstance(node, dict):
        found = [node["description"]] if isinstance(node.get("description"), str) else []
        return found + [text for value in node.values() for text in _descriptions(value)]
    if isinstance(node, list):
        return [text for value in node for text in _descriptions(value)]
    return []


def _texts_at(declaration: types.FunctionDeclaration, path: str) -> list[str]:
    """Each description `declaration` carries at the dotted `path`."""
    schema = declaration.parameters_json_schema
    assert isinstance(schema, dict)
    found: list[str] = []

    def walk(node: Any, at: str, seen: set[tuple[str, str]]) -> None:
        if not isinstance(node, dict):
            return
        if at == path and isinstance(node.get("description"), str):
            found.append(node["description"])
        for key, value in node.items():
            if key == "properties" and isinstance(value, dict):
                for child, sub in value.items():
                    walk(sub, f"{at}.{child}" if at else child, seen)
            elif key == "items":
                walk(value, at, seen)
            elif key in ("anyOf", "oneOf", "allOf") and isinstance(value, list):
                for sub in value:
                    walk(sub, at, seen)
            elif key == "$ref" and isinstance(value, str):
                target = value.rsplit("/", 1)[-1]
                if (target, at) not in seen:
                    seen.add((target, at))
                    walk(schema.get("$defs", {}).get(target), at, seen)

    walk(schema, "", set())
    return found


def _without_descriptions(node: Any) -> Any:
    if isinstance(node, dict):
        return {k: _without_descriptions(v) for k, v in node.items() if k != "description"}
    if isinstance(node, list):
        return [_without_descriptions(value) for value in node]
    return node


@pytest.mark.parametrize("name", TOOL_NAMES)
def test_minimal_descriptions_replace_every_text_and_keep_the_schema(name) -> None:
    tool = _tools()[name]
    full = _full(tool)
    minimal = tool_declaration(tool)
    # A kept path keeps the `hydrogen` full text.
    kept = {
        text
        for path in minimal_surface.MINIMAL_FULL_PATHS.get(name, ())
        for text in _texts_at(_full(tool, hydrogen=True), path)
    }
    texts = set(minimal_surface.MINIMAL_PARAM_DESCRIPTIONS.get(name, {}).values()) | kept

    assert minimal.name == full.name
    assert minimal.description == minimal_surface.MINIMAL_TOOL_DESCRIPTIONS[name]
    assert _without_descriptions(minimal.parameters_json_schema) == _without_descriptions(
        full.parameters_json_schema
    )
    assert set(_descriptions(minimal.parameters_json_schema)) <= texts


@pytest.mark.parametrize("name", TOOL_NAMES)
def test_every_minimal_key_names_a_description_the_declaration_carries(name: str) -> None:
    keys = set(minimal_surface.MINIMAL_PARAM_DESCRIPTIONS.get(name, {}))
    kept = minimal_surface.MINIMAL_FULL_PATHS.get(name, frozenset())

    assert not keys & kept
    keys |= kept

    assert keys == described_paths(tool_declaration(_tools()[name]))


@pytest.mark.parametrize("name", TOOL_NAMES)
def test_minimal_texts_keep_the_token_caps(name: str) -> None:
    # A token is counted as four characters: 30 per tool, 12 per parameter,
    # and 20 for a parameter that states a rule the answer depends on.
    rules = minimal_surface.MINIMAL_RULE_PATHS.get(name, frozenset())
    assert len(minimal_surface.MINIMAL_TOOL_DESCRIPTIONS[name]) <= 30 * 4
    for path, text in minimal_surface.MINIMAL_PARAM_DESCRIPTIONS.get(name, {}).items():
        assert len(text) <= (20 if path in rules else 12) * 4, path


@pytest.mark.parametrize(
    ("name", "path", "rule"),
    [
        ("search", None, "With share_of, variable names the numerator alone."),
        ("search", "parts.operations.phrase", "With share_of, variable names the numerator"),
        ("search", "parts.operations.over", "origin: donors, creditors"),
        ("search", "parts.operations.over", "destination: recipients, debtors"),
        ("search", "parts.operations.over", "else no flow side"),
        ("search", "parts.entities.role", "'creditor', 'debtor'"),
        ("search", "parts.entities.role", "'from' donor, 'to' recipient"),
        ("search", "parts.time", "'between YYYY and the latest'"),
        ("search", "parts.open_roles", "none for a total or a named side"),
        ("plan", "asks.across_years", "false per year"),
    ],
)
def test_minimal_texts_keep_the_rules_the_answer_depends_on(name, path, rule) -> None:
    declaration = tool_declaration(_tools()[name])

    texts = [declaration.description or ""] if path is None else _texts_at(declaration, path)
    assert texts
    assert all(rule in text for text in texts)


@pytest.mark.parametrize(
    ("path", "rule"),
    [
        ("charts.type", "has no run of periods to draw as a line"),
        ("charts.title", "with no period or year"),
        ("charts.select_json", "A line_chart draws at most 8 series"),
        ("charts.select_json", "a bar_chart or a table at most 24"),
    ],
)
def test_minimal_make_charts_keeps_the_full_chart_texts(path, rule) -> None:
    tool = _tools()["make_charts"]
    minimal = tool_declaration(tool)

    # The `hydrogen` full text, `HYDROGEN_SELECT_JSON_DESCRIPTION` for `select_json`.
    assert _texts_at(minimal, path) == _texts_at(_full(tool, hydrogen=True), path)
    assert all(rule in text for text in _texts_at(minimal, path))


def test_a_text_the_minimal_surface_lacks_keeps_the_full_one_logged_once(
    monkeypatch, caplog
) -> None:
    monkeypatch.setattr(declarations, "_KEPT_FULL", set())
    tool_texts = dict(minimal_surface.MINIMAL_TOOL_DESCRIPTIONS)
    del tool_texts["plan"]
    param_texts = {
        **minimal_surface.MINIMAL_PARAM_DESCRIPTIONS,
        "plan": {
            k: v
            for k, v in minimal_surface.MINIMAL_PARAM_DESCRIPTIONS["plan"].items()
            if k != "asks.text"
        },
    }
    monkeypatch.setattr(declarations, "MINIMAL_TOOL_DESCRIPTIONS", tool_texts)
    monkeypatch.setattr(declarations, "MINIMAL_PARAM_DESCRIPTIONS", param_texts)
    plan = _tools()["plan"]
    full = _full(plan, hydrogen=True)

    with caplog.at_level(logging.WARNING, logger=declarations.__name__):
        minimal = tool_declaration(plan)
        tool_declaration(plan)

    assert minimal.description == full.description
    assert full.parameters_json_schema is not None
    assert minimal.parameters_json_schema is not None
    full_text = full.parameters_json_schema["$defs"]["AskedOutput"]["properties"]["text"]
    sent_text = minimal.parameters_json_schema["$defs"]["AskedOutput"]["properties"]["text"]
    assert sent_text["description"] == full_text["description"]
    assert [r.getMessage().split(" for ")[1] for r in caplog.records] == [
        "plan, so the full text stays",
        "plan:asks.text, so the full text stays",
    ]


async def test_minimal_descriptions_are_the_declarations_sent() -> None:
    request = await _orchestrator_request()
    (tool,) = request.generate_config.tools or []
    assert isinstance(tool, types.Tool)

    assert [d.description for d in tool.function_declarations or []] == [
        minimal_surface.MINIMAL_TOOL_DESCRIPTIONS[name] for name in TOOL_NAMES
    ]


# --- hydrogen texts, full descriptions ---------------------------------------------


@pytest.mark.parametrize("name", TOOL_NAMES)
def test_hydrogen_changes_only_the_texts_it_names(name: str) -> None:
    tool = _tools()[name]
    built = _full(tool)
    hydrogen = _full(tool, hydrogen=True)
    params = texts_.HYDROGEN_PARAM_DESCRIPTIONS.get(name, {})

    assert _without_descriptions(hydrogen.parameters_json_schema) == _without_descriptions(
        built.parameters_json_schema
    )
    assert hydrogen.description == built.description
    changed = set(_descriptions(hydrogen.parameters_json_schema)) - set(
        _descriptions(built.parameters_json_schema)
    )
    assert changed == {stated(text, limits()) for text in params.values()}


# --- fingerprint ---------------------------------------------------------------------


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


@pytest.mark.parametrize(
    "history",
    [None, TurnHistory("digest", "forced"), TurnHistory("full", "split")],
    ids=["outside-a-turn", "digest-forced", "full-split"],
)
async def test_each_model_call_s_span_names_the_surface_it_was_sent(
    history: TurnHistory | None,
    exported_spans: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The span takes the history arm from the turn that sent the call.
    Outside a turn it names `digest` whatever `STUDIO_HISTORY` says."""
    monkeypatch.setenv("STUDIO_HISTORY", "full")
    current_history.set(history)
    with trace.get_tracer(__name__).start_as_current_span("chat"):
        request = await _orchestrator_request()

    config = request.generate_config
    sent = [
        json.loads(declaration.model_dump_json(exclude_none=True))
        for tool in config.tools or []
        for declaration in getattr(tool, "function_declarations", None) or []
    ]
    chat = [s for s in exported_spans.get_finished_spans() if s.name.startswith("chat ")]
    attributes = dict(chat[0].attributes or {})
    assert {k: v for k, v in attributes.items() if k.startswith("studio.surface.")} == {
        "studio.surface.prompt_variant": "hydrogen",
        "studio.surface.tool_desc": "minimal",
        "studio.surface.history": history.arm if history is not None else "digest",
        "studio.surface.instruction_hash": _sha(str(config.system_instruction)),
        "studio.surface.declarations_hash": _sha(json.dumps(sent, ensure_ascii=False)),
    }
    assert attributes.get("studio.history.mode") == (history.mode if history is not None else None)


@pytest.mark.parametrize(
    ("model_name", "sent"),
    [
        pytest.param("gemini-3.8-flash", "gemini-3.8-flash", id="gemini"),
        pytest.param("gemma-4-31b-it", "gemma-4-31b-it", id="gemma-4"),
        pytest.param("gemma-3-27b-it", None, id="gemma-3"),
        pytest.param("openai/gpt-4o", None, id="litellm-path"),
        pytest.param("claude-3-5-sonnet", None, id="claude"),
        pytest.param("Gemini:gemini-3.8-flash", "gemini-3.8-flash", id="gemini-prefix"),
        pytest.param("gemini:gemma-3-27b-it", "gemma-3-27b-it", id="gemini-prefix-any-name"),
        pytest.param("openai:gemini-3.8-flash", None, id="other-prefix"),
        pytest.param(
            "projects/p/locations/l/endpoints/e",
            "projects/p/locations/l/endpoints/e",
            id="endpoint",
        ),
        pytest.param(
            "projects/p/locations/l/publishers/google/models/gemini-3.8-flash",
            "projects/p/locations/l/publishers/google/models/gemini-3.8-flash",
            id="vertex-path",
        ),
    ],
)
def test_a_name_gemini_serves_is_sent_as_gemini_names_it(model_name: str, sent: str | None) -> None:
    assert gemini_model_name(model_name) == sent
