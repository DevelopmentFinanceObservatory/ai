"""The model Studio's agents run on (`harness.agents.models.surface`).

The startup refusal of any other model, the minimal tool descriptions, the
parameter texts written for `gemini-4-hydrogen`, and the surface fingerprint on
each model call's span. The declarations are pinned byte for byte by the
recorded requests in `fixtures/orchestrator_requests`
(`orchestrator/test_hydrogen_requests.py`).
"""

from __future__ import annotations

import hashlib
import json
import logging
from typing import Any

import pytest
from google.genai import types
from harness import server as server_module
from harness.agents.models.gemini_model import gemini_model
from harness.agents.models.surface import (
    ModelNameRefusedError,
    SurfaceRefusedError,
    check_studio_models,
    gemini_model_name,
    resolved_title_models,
)
from harness.agents.orchestrator import agent as agent_module
from harness.agents.orchestrator import declarations, minimal_surface
from harness.agents.orchestrator.agent import Orchestrator, orchestrator_agent
from harness.agents.orchestrator.declarations import described_paths, tool_declaration
from harness.agents.orchestrator.run import Opening, run_orchestrator
from harness.cards.charts.limits import limits, state, stated
from harness.pipeline.surface.context import TurnHistory, current_history
from harness.server import create_app
from harness.settings import Settings
from harness.tools import texts as texts_
from harness.tools.build import TOOL_NAMES, build_orchestrator_tools
from opentelemetry import trace
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from presentation_mcp.assembler import holder
from presentation_mcp.assembler.contract import ChartLimits
from testkit.harness.chart_limits import admit
from testkit.harness.scripted_genai import Request, ScriptedGenai, reply, text_part

from ...support.agents.pai_runs import DIGESTS, TODAY

# A retired model's name, which Studio refuses.
_FLASH = "gemini-3.8-flash"
_HELIUM = "gemini-helium"
# Startup refuses before it opens the database.
_NO_DATABASE = "postgresql+asyncpg://refused@127.0.0.1:1/never"


async def _unused(**kwargs: Any) -> Any:
    raise AssertionError("no call expected")


def _tools() -> dict[str, Any]:
    tools = build_orchestrator_tools(resolver=_unused, executor=_unused)
    return {tool.__name__: tool for tool in tools}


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


# --- the model Studio runs ------------------------------------------------------


@pytest.mark.parametrize(
    ("model", "planner_model"),
    [(_HELIUM, _HELIUM), (f"models/{_HELIUM}", f"Gemini:{_HELIUM}")],
)
def test_studios_model_passes_the_check_under_any_name_for_it(model, planner_model) -> None:
    check_studio_models(
        model_name=model, planner_model_name=planner_model, fallback_model_name=None
    )


@pytest.mark.parametrize(
    ("model", "planner_model", "setting"),
    [
        ("gemini-4-flash", _HELIUM, "MODEL_NAME"),
        (_FLASH, _HELIUM, "MODEL_NAME"),
        (_HELIUM, _FLASH, "PLANNER_MODEL_NAME"),
    ],
)
def test_a_model_other_than_studios_is_refused(model, planner_model, setting) -> None:
    with pytest.raises(SurfaceRefusedError, match=setting):
        check_studio_models(
            model_name=model, planner_model_name=planner_model, fallback_model_name=None
        )


@pytest.mark.parametrize("fallback", [None, _FLASH, f"models/{_FLASH}"])
def test_the_fallback_passes_as_none_or_under_any_name_for_flash(fallback) -> None:
    check_studio_models(
        model_name=_HELIUM, planner_model_name=_HELIUM, fallback_model_name=fallback
    )


@pytest.mark.parametrize("fallback", [_HELIUM, "gemini-2.5-pro"])
def test_a_fallback_other_than_flash_is_refused(fallback) -> None:
    with pytest.raises(SurfaceRefusedError, match="STUDIO_FALLBACK_MODEL"):
        check_studio_models(
            model_name=_HELIUM, planner_model_name=_HELIUM, fallback_model_name=fallback
        )


@pytest.mark.parametrize(
    ("model", "fallback", "resolved"),
    [
        ("gemma-4-31b-it", "gemini-3.5-flash-lite", ["gemma-4-31b-it", "gemini-3.5-flash-lite"]),
        ("models/gemini-3.5-flash-lite", None, ["gemini-3.5-flash-lite"]),
        (None, "gemini-3.5-flash-lite", []),
    ],
    ids=["both", "no fallback", "off"],
)
def test_the_title_models_resolve_in_the_order_they_are_asked(model, fallback, resolved) -> None:
    settings = Settings(studio_title_model=model, studio_title_fallback_model=fallback)

    assert resolved_title_models(settings) == resolved


@pytest.mark.parametrize("field", ["studio_title_model", "studio_title_fallback_model"])
def test_a_title_model_outside_the_ones_tried_is_refused(field) -> None:
    names = {"studio_title_model": "gemma-4-31b-it", field: _FLASH}

    with pytest.raises(SurfaceRefusedError, match=field.upper()):
        resolved_title_models(Settings(**names))


def test_a_planner_model_name_the_developer_api_cannot_serve_is_refused() -> None:
    with pytest.raises(ModelNameRefusedError, match="PLANNER_MODEL_NAME"):
        check_studio_models(
            model_name=_HELIUM,
            planner_model_name="claude-sonnet-5-5",
            fallback_model_name=None,
        )


async def test_the_app_builds_before_a_release_is_admitted_and_each_request_states_it(
    monkeypatch, pg_database_url
) -> None:
    """presentation-mcp admits the release in its lifespan, after `create_app`
    built the orchestrator. A request the orchestrator sends then states the
    admitted limits: 3 lines and 5 series under a lowered release."""
    monkeypatch.setattr(holder.holder, "_release", None)
    built: list[Orchestrator] = []

    def recorded_agent(*args: Any, **kwargs: Any) -> Orchestrator:
        built.append(orchestrator_agent(*args, **kwargs))
        return built[-1]

    monkeypatch.setattr(server_module, "orchestrator_agent", recorded_agent)
    monkeypatch.setenv("PLANNER_MODEL_NAME", _HELIUM)
    create_app(settings=Settings(database_url=pg_database_url, model_name=_HELIUM))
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
    monkeypatch.setattr(holder.holder, "_release", None)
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


@pytest.mark.parametrize(
    ("model", "planner_model", "refusal"),
    [
        ("gemini-4-flash", "gemini-4-flash", SurfaceRefusedError),
        (_HELIUM, _FLASH, SurfaceRefusedError),
        (_FLASH, _HELIUM, SurfaceRefusedError),
        (_HELIUM, "claude-sonnet-5-5", ModelNameRefusedError),
    ],
)
def test_startup_refuses_a_model_other_than_studios(
    monkeypatch, model, planner_model, refusal
) -> None:
    monkeypatch.setenv("PLANNER_MODEL_NAME", planner_model)

    with pytest.raises(refusal):
        create_app(settings=Settings(database_url=_NO_DATABASE, model_name=model))


def test_startup_refuses_a_fallback_other_than_flash(monkeypatch) -> None:
    monkeypatch.setenv("PLANNER_MODEL_NAME", _HELIUM)

    with pytest.raises(SurfaceRefusedError, match="STUDIO_FALLBACK_MODEL"):
        create_app(
            settings=Settings(
                database_url=_NO_DATABASE, model_name=_HELIUM, studio_fallback_model=_HELIUM
            )
        )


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


def _unminimised(tool: Any) -> types.FunctionDeclaration:
    """`tool`'s declaration with its built texts and the Hydrogen parameter texts,
    before the minimal surface replaces them, with the admitted limits stated."""
    return state(declarations._hydrogen(declarations._built(tool)), limits())


def _without_descriptions(node: Any) -> Any:
    if isinstance(node, dict):
        return {k: _without_descriptions(v) for k, v in node.items() if k != "description"}
    if isinstance(node, list):
        return [_without_descriptions(value) for value in node]
    return node


@pytest.mark.parametrize("name", TOOL_NAMES)
def test_minimal_descriptions_replace_every_text_and_keep_the_schema(name) -> None:
    tool = _tools()[name]
    full = _unminimised(tool)
    minimal = tool_declaration(tool)
    # A kept path keeps the full text.
    kept = {
        text
        for path in minimal_surface.MINIMAL_FULL_PATHS.get(name, ())
        for text in _texts_at(full, path)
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
        ("search", "parts.entities.role", "'creditor', 'debtor'"),
        ("search", "parts.entities.role", "'from' donor, 'to' recipient"),
        ("search", "parts.time", "'between YYYY and the latest'"),
        ("search", "parts.open_roles", "none for a total or a named side"),
        ("plan", "asks.across_years", "false per year, for a peak"),
        ("plan", "asks.across_years", "or for a change"),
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

    # The full text, `HYDROGEN_SELECT_JSON_DESCRIPTION` for the select.
    assert _texts_at(minimal, path) == _texts_at(_unminimised(tool), path)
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
    full = _unminimised(plan)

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


# --- hydrogen parameter texts ------------------------------------------------------


@pytest.mark.parametrize("name", TOOL_NAMES)
def test_hydrogen_changes_only_the_texts_it_names(name: str) -> None:
    tool = _tools()[name]
    built = state(declarations._built(tool), limits())
    hydrogen = _unminimised(tool)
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
        pytest.param("gemini-helium", "gemini-helium", id="gemini"),
        pytest.param("gemma-4-31b-it", "gemma-4-31b-it", id="gemma-4"),
        pytest.param("gemma-3-27b-it", None, id="gemma-3"),
        pytest.param("openai/gpt-4o", None, id="litellm-path"),
        pytest.param("claude-3-5-sonnet", None, id="claude"),
        pytest.param("Gemini:gemini-helium", "gemini-helium", id="gemini-prefix"),
        pytest.param("gemini:gemma-3-27b-it", "gemma-3-27b-it", id="gemini-prefix-any-name"),
        pytest.param("openai:gemini-helium", None, id="other-prefix"),
        pytest.param(
            "projects/p/locations/l/endpoints/e",
            "projects/p/locations/l/endpoints/e",
            id="endpoint",
        ),
        pytest.param(
            "projects/p/locations/l/publishers/google/models/gemini-helium",
            "projects/p/locations/l/publishers/google/models/gemini-helium",
            id="vertex-path",
        ),
    ],
)
def test_a_name_gemini_serves_is_sent_as_gemini_names_it(model_name: str, sent: str | None) -> None:
    assert gemini_model_name(model_name) == sent
