"""The orchestrator's tools against a fake resolver, executor and tool surface."""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import inspect
import io
import json
import logging
import re
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import httpx2
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from analysis_mcp import verbs as analysis_verbs
from analysis_mcp.runner_client import DerivedUnread, RunnerClient, runner_holder
from common import breakdown_labels
from common.live_apis import LiveApisError
from common.materialisation import (
    DEFAULT_MINT_OPTIONS,
    FrameExpired,
    FrameIntegrityError,
    FrameNotNamed,
    FrameRef,
    FrameTooLarge,
    InMemoryMaterialisationStore,
    MaterialisationTrace,
    MintRecord,
    StoreUnread,
    record_verdict,
    set_store,
    verdict_of,
)
from common.materialisation import frame_verdict as real_frame_verdict
from common.row_budget import RowBudget
from compiler.evidence import EvidenceIssueCode, check_evidence, evidence_from_source
from compiler.sources import source_from_spec_block
from compiler.surface import ToolCallResult, ToolSurfaceUnavailableError
from data_mcp import client_holder
from data_mcp.catalogue_counts import COUNTS_UNAVAILABLE
from data_mcp.definition_store import canonicalize, spec_id_for
from data_mcp.errors import UpstreamError
from data_mcp.frame_materialisation import KIND_COLUMNS, frame_ref_for
from data_mcp.search_tool import MAX_PARTS, MAX_RAW_QUERY_CHARS, SearchContext
from data_mcp.tool_errors import ToolErrorCode
from dfo_analysis_engine.place_type import (
    PARTY_ROLES,
    class_column,
    kind_column,
    type_column,
    whole_column,
)
from dfo_frame_grammar import Frame, FrameError
from harness import (
    card_unit,
    chart_binding,
    chart_intent,
    derived_frames,
    frame_rows,
    model_facing_limits,
    orchestrator_tools,
    reading_pins,
)
from harness.chart_binding import ChartLimits, empty_select_refusal
from harness.chart_intent import ChartIntent, ChartRefusal, Reads, latest_window
from harness.conversation import current_conversation_id, current_user_message
from harness.derived_frames import DerivedFile
from harness.dfo_faq import CANNOT_DESCRIBE_DFO, DFO_FAQ_NOT_READ
from harness.graph import orchestrate
from harness.graph.plan_done import HandBack
from harness.graph.state import (
    APPLY_CHOICE_STATE_KEY,
    BUDGETS,
    ORCHESTRATOR_CALLS_KEY,
    ORCHESTRATOR_FRAMES_KEY,
    ORCHESTRATOR_PENDING_KEY,
    ORCHESTRATOR_PRIOR_LEDGER_KEY,
    ORCHESTRATOR_SEARCHES_KEY,
    ORCHESTRATOR_UNAVAILABLE_KEY,
    AskQuestion,
    PendingAsk,
    PendingPlan,
    PlanStepRef,
    UnitAsk,
    decide_price,
    frame_id_for,
    open_parts,
    pending_action,
    price_decision,
    register_frames,
    spec_price_decision,
    store_search,
    unit_asks,
    unit_defaults,
    unit_settled,
    units_served,
    user_prices,
)
from harness.mcp_client import McpExecutor, _presentation_refusal_outcome
from harness.orchestrator_tools import (
    HANDED_OFF,
    Chart,
    build_orchestrator_tools,
)
from harness.price_decisions import decided, part_identity
from harness.price_gate import serve_part
from harness.reply_figures import card_result, drawn_series
from harness.rolling_cards import CardWithheld, RollingCards
from harness.scope_choices import served_facts
from harness.settings import Settings
from harness.studio_edit import _record_revision
from harness.studio_state import (
    CardRemoval,
    ConversationState,
    _apply_operations,
    _next_manifest,
    land_component,
    remove_cards,
)
from harness.studio_store import keep_turn_records
from harness.studio_translate import _RecordingExecutor, _Translator, current_segment
from harness.surface import (
    FLASH_SURFACE,
    HYDROGEN_SURFACE,
    PromptVariant,
    Surface,
    ToolDescriptions,
    set_studio_surface,
)
from harness.tool_contracts import (
    CATALOGUE_POINTER,
    HarnessCode,
    ResolverError,
    graph_envelope,
    harness_refusal,
    reading_facts,
    resolver_digest,
)
from harness.turn_budget import TurnBudget, current_turn_budget
from harness.turn_records import (
    SearchReading,
    basis_line,
    loose_match_notes,
    newest_per_spec_id,
    render_readings,
)
from harness.unit_offer import unit_offer
from harness.wire import (
    AddOp,
    CompositionActor,
    MutationOp,
    StepStatus,
    UnitChoice,
    UnitPrices,
    component_revised,
)
from mcp import MCPError
from mcp.types import CONNECTION_CLOSED, REQUEST_TIMEOUT, ErrorData
from orchestrator.agent import orchestrator_instruction
from orchestrator.call import OrchestratorCall
from orchestrator.declarations import tool_declaration
from planner.licence import Licence
from planner.parties import PartyRole
from planner.plan import (
    MAX_ASK_CHARS,
    MAX_PLAN_ASKS,
    SCOPE_UNREAD_BLOCK_KEY,
    AskBreakdown,
    DatasetRequirement,
    current_earlier_blocks,
    current_recorded_identity,
)
from planner.records import Period
from planner.stated_scope import (
    LICENCE_STATE_KEY,
    STATED_SCOPE_STATE_KEY,
    LicenceRecord,
    StatedScopeRecord,
    TextReading,
    read_stated_scope,
)
from planner.tool_results import ProblemCode
from presentation_mcp import server as presentation_server
from presentation_mcp.platform_contract import Refusal, RetryMode
from submission import service as submission_service
from translator.discovery import NoTimeLeftError

from . import drawn_cards, row_binding
from . import test_rolling_cards as rolling_scene
from .chart_limits import LIMITS, admit
from .resolved_revision import resolved_revision
from .runner_frames import hold_root
from .search_results import search_result_parts
from .test_turn_records import (
    _example_part,
    _manifest,
    _scoped_part,
    _served_identity,
    _top_donors,
)
from .turn_driver import unconnected_store
from .unreachable_surface import unreachable_surface

# The `make_charts` tests whose charts run the passes over a frame's rows, each
# pass checked against its row form (`row_binding.checked_pass`).
_ROW_FORM_CHECKED = frozenset(
    {
        "test_a_chart_over_its_limit_ends_cut_or_refused",
        "test_make_charts_cuts_a_chart_the_platform_refuses_over_its_limit",
        "test_make_charts_cuts_a_select_over_the_cap_at_one_period",
        "test_a_cut_cards_figures_cover_every_bar_it_draws",
        "test_make_charts_pins_a_cut_bar_chart_to_the_period_it_ranked_at",
        "test_make_charts_writes_the_period_a_card_shows_into_its_title",
        "test_make_charts_refuses_a_cut_whose_members_share_no_period",
        "test_make_charts_binds_an_empty_select_only_to_a_dimension_naming_every_series",
        "test_a_named_series_is_placed_by_the_rows_of_the_frame_the_card_draws",
        "test_make_charts_reads_a_frames_kinds_once_a_turn",
        "test_make_charts_orders_by_value_without_reading_the_frame",
        "test_make_charts_names_every_series_of_a_quotient_with_a_composed_unit",
        "test_make_charts_reads_a_derived_frame_once_a_call",
    }
)


@pytest.fixture(autouse=True)
def _passes_decide_as_their_row_forms(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In each test of `_ROW_FORM_CHECKED`, every frame pass fails where it
    decides otherwise than its row form."""
    if request.node.originalname in _ROW_FORM_CHECKED:
        for module, name in row_binding.PASSES:
            monkeypatch.setattr(module, name, row_binding.checked_pass(module, name))


def test_every_row_form_checked_name_is_a_test_of_this_module() -> None:
    """A name in `_ROW_FORM_CHECKED` that names no test here checks nothing."""
    assert (
        sorted(
            name
            for name in _ROW_FORM_CHECKED
            if not (name.startswith("test_") and inspect.isfunction(globals().get(name)))
        )
        == []
    )


SPEC_AID = "spec_" + "a" * 32
SPEC_LIFE = "spec_" + "b" * 32
REF = {"spec_id": SPEC_LIFE, "content_version": "cv_1"}
VIEW = {"dimensions": [{"name": "observationAbout", "values": ["country/NGA"], "plural": False}]}
# The one series every chart of `FakeExecutor` draws.
NIGERIA = {"country/NGA": {"2000": 47.2, "2010": 50.9, "2024": 54.5}}

# A spec block `compiler.sources.source_from_spec_block` reads as a family
# of two StatVars that sums over one open, summable axis.
FAMILY_BLOCK = {
    "spec_id": SPEC_AID,
    "resolved": {
        "rendered_sentence": "Health aid to Kenya",
        "stat_vars": {"member_count": 2, "served_count": 2},
        "slots": [
            {
                "key": {"property": {"ref": "crsPurposeCode"}},
                "binding": {"kind": "unbound"},
                "summable": True,
            }
        ],
    },
}
SINGLE_BLOCK = {
    "spec_id": SPEC_LIFE,
    "resolved": {
        "rendered_sentence": "Life expectancy in Nigeria",
        "stat_vars": {"member_count": 1, "served_count": 1},
    },
}


def mint_record(
    frame: Mapping[str, Any], *, dataset: Mapping[str, Any] | None = None, **scope: Any
) -> MintRecord:
    """The mint record of the retrieval stored under `frame`, of `dataset` (`frame` by
    default) with `scope`, built unchecked, since test pairs spell no real ids."""
    return MintRecord.model_construct(
        frame=FrameRef.model_construct(**frame),
        dataset=FrameRef.model_construct(**(dataset or frame)),
        options=dict(DEFAULT_MINT_OPTIONS),
        scope=scope,
    )


class FakeExecutor:
    # The executor the test made last, whose frames' mint records `_records_of_the_executor`
    # serves.
    current: FakeExecutor | None = None

    def __init__(self) -> None:
        FakeExecutor.current = self
        self.calls: list[tuple[str, dict[str, Any]]] = []
        # The store pairs whose mint record was read.
        self.retrieved: list[dict[str, Any]] = []
        self.landed: list[dict[str, Any]] = []
        # The plan step each landed card's frame was registered from.
        self.landed_steps: list[PlanStepRef | None] = []
        # The component every write answers with: a line chart of `NIGERIA`.
        self.written = drawn_cards.write_reply(
            drawn_cards.chart("line_chart", NIGERIA), drawn_cards.stored(NIGERIA)
        )

    async def __call__(self, *, tool: str, args: dict[str, Any], on_progress: Any = None):
        self.calls.append((tool, args))
        if tool == "get_data":
            if args["spec_id"] == "spec_refused":
                return {
                    "outcome": "refusal",
                    "refusal": {"code": "over_ceiling", "message": "too big"},
                }
            if args["spec_id"] == "spec_unexplained":
                return {"outcome": "refusal", "refusal": {"code": "over_ceiling"}}
            if "breakdown" in args:
                return {
                    "outcome": "refusal",
                    "refusal": {
                        "code": ToolErrorCode.CAPABILITY_UNAVAILABLE.value,
                        "message": "The 'breakdown' option isn't live.",
                    },
                }
            return {"outcome": "ok", "frame_refs": [REF], "summary": "64 observations"}
        if tool == "describe_frame":
            return {"outcome": "ok", "view": VIEW}
        return (
            self.described()
            if tool == "describe_component"
            else {"outcome": "ok", "component": self.written}
        )

    def described(self) -> dict[str, Any]:
        """The written card read back, as presentation-mcp's
        `describe_component` gives its head revision."""
        return {
            "outcome": "ok",
            "frame_refs": [],
            "component_body": {
                "component_id": self.written["component_id"],
                "revision": self.written["revision"],
                "fact_summary": self.written["fact_summary"],
            },
            "resolved_payload": self.written["payload"],
        }

    def land_component(
        self, component: dict[str, Any], *, plan_step: PlanStepRef | None = None
    ) -> None:
        self.landed.append(component)
        self.landed_steps.append(plan_step)

    def record_of(self, ref: Mapping[str, Any]) -> MintRecord:
        """The mint record of the dataset frame stored under `ref`: its own retrieval."""
        return mint_record(ref)


@pytest.fixture(autouse=True)
def _records_of_the_executor(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each frame's mint record, where a kinds read reads it
    (`harness.frame_rows.member_kinds`), as the test's executor states it
    (`FakeExecutor.record_of`)."""
    FakeExecutor.current = None

    async def verdict(spec_id: str, content_version: str, **_: Any) -> Any:
        executor = FakeExecutor.current
        if executor is None:
            return verdict_of(FrameNotNamed())
        ref = {"spec_id": spec_id, "content_version": content_version}
        executor.retrieved.append(ref)
        return verdict_of(executor.record_of(ref))

    monkeypatch.setattr(frame_rows, "frame_verdict", verdict)


def _resolver(digest: dict[str, Any] | Exception):
    async def resolve(**kwargs: Any) -> dict[str, Any]:
        resolve.calls.append(kwargs)
        if isinstance(digest, Exception):
            raise digest
        return digest

    resolve.calls = []
    return resolve


def _digest(*parts: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return {"status": "mixed", "warnings": [], "part_digests": list(parts), **extra}


def _tools(
    resolver=None,
    executor=None,
    surface=None,
    *,
    surface_name: str = "studio",
    dfo_faq_surface=None,
    recall_part=None,
    canvas_series=None,
    canvas_cards=None,
    remove_cards=None,
    stated_scope=None,
):
    tools = build_orchestrator_tools(
        resolver=resolver or _resolver(_digest()),
        executor=executor or FakeExecutor(),
        surface=surface,
        dfo_faq_surface=dfo_faq_surface,
        recall_part=recall_part,
        canvas_series=canvas_series,
        canvas_cards=canvas_cards,
        remove_cards=remove_cards,
        stated_scope=stated_scope,
    )
    by_name = {fn.__name__: fn for fn in tools}
    return by_name, OrchestratorCall(state={"surface": surface_name}, turn_id="turn-1")


# --- declarations ---------------------------------------------------------


def _declarations() -> dict[str, str]:
    """Each tool's function declaration as the model is sent it."""
    tools, _ = _tools()
    return {
        name: json.dumps(tool_declaration(fn).model_dump(exclude_none=True))
        for name, fn in tools.items()
    }


def _word_runs(text: str, length: int = 7) -> set[str]:
    words = re.findall(r"[a-z0-9_']+", text.lower().replace("\\n", " "))
    return {" ".join(words[i : i + length]) for i in range(len(words) - length + 1)}


def test_no_rule_is_stated_in_both_the_instruction_and_a_tool_declaration():
    instruction = _word_runs(orchestrator_instruction())

    shared = {name: instruction & _word_runs(text) for name, text in _declarations().items()}

    assert not any(shared.values()), shared


def test_a_search_for_names_an_earlier_turn_listed_states_their_side():
    """Search refuses a part whose names carry no role (`role_not_resolved`). The search
    declaration has every name an earlier turn listed sent with its side, and the
    instruction has a refused part sent again with roles before any other retry."""
    assert "`role_not_resolved`" in _declarations()["search"]
    assert "role_not_resolved" in orchestrator_instruction()


def test_no_tool_declaration_names_the_implementation_behind_it():
    named = {
        name: found
        for name, text in _declarations().items()
        if (found := re.findall(r"get_data|\bmint|data-mcp|data_mcp|dfo-apis|harness\.", text))
    }

    assert not named


def test_the_search_and_ask_user_declarations_carry_prices_beside_counts():
    declarations = _declarations()

    assert "`other_prices`, each with its spec_id and label" in declarations["search"]
    ask_user = declarations["ask_user"]
    assert "An option for one of a part's candidates carries the spec_id" in ask_user
    assert "names its part in `unit_of`" in ask_user
    assert "count" not in ask_user


def test_every_chart_field_is_described_and_select_json_shows_a_list_of_values():
    """A select is written in the dimension names its own frame's view lists,
    so the examples key on more than one name."""
    properties = Chart.model_json_schema()["properties"]
    examples = [
        json.loads(example)
        for example in re.findall(r'\{"[^{}]*\}', properties["select_json"]["description"])
    ]

    assert all(field.get("description") for field in properties.values())
    assert any(isinstance(value, list) for example in examples for value in example.values())
    assert len({name for example in examples for name in example}) > 1


_LOWERED = ChartLimits(
    line_chart_series=3, series_per_component=5, table_rows=40, points_per_series=7
)


@pytest.mark.parametrize("variant", ["flash", "hydrogen"])
@pytest.mark.parametrize("limits", [LIMITS, _LOWERED], ids=["today", "lowered"])
def test_the_chart_descriptions_state_the_admitted_caps(
    monkeypatch: pytest.MonkeyPatch, limits: ChartLimits, variant: PromptVariant
) -> None:
    """`make_charts` as the model is sent it states the admitted release's
    caps: 8, 24 and 2,000 today, 3, 5 and 40 under a lowered release."""
    admit(monkeypatch, limits)
    tools, _ = _tools()
    schema = tool_declaration(tools["make_charts"], variant=variant).parameters_json_schema
    assert isinstance(schema, dict)
    properties = schema["$defs"]["Chart"]["properties"]

    assert f"up to {limits.line_chart_series} places" in properties["type"]["description"]
    select = properties["select_json"]["description"]
    assert f"line_chart draws at most {limits.line_chart_series} series" in select
    assert f"a bar_chart or a table at most {limits.series_per_component}," in select
    assert f"would pass {limits.table_rows:,}." in select
    assert properties["state_values_for"]["maxItems"] == limits.series_per_component


@pytest.mark.parametrize("descriptions", ["full", "minimal"])
@pytest.mark.parametrize("variant", ["flash", "hydrogen"])
def test_no_limit_token_reaches_a_declaration(
    variant: PromptVariant, descriptions: ToolDescriptions
) -> None:
    tools, _ = _tools()
    sent = json.dumps(
        [
            tool_declaration(fn, variant=variant, descriptions=descriptions).model_dump(
                exclude_none=True
            )
            for fn in tools.values()
        ]
    )

    assert "<limit:" not in sent
    assert not [token for token in model_facing_limits.TOKENS if token in sent]


async def test_make_charts_refuses_more_names_to_state_than_the_release_draws(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    admit(monkeypatch, _LOWERED)
    tools, ctx = _tools()
    await tools["fetch"](SPEC_LIFE, ctx)
    chart = {"frame": frame_id_for(REF), "type": "bar_chart", "title": "t", "select_json": "{}"}
    names = [f"country/C{number}" for number in range(_LOWERED.series_per_component + 1)]

    found = await tools["make_charts"]([{**chart, "state_values_for": names}], ctx)

    assert _stated(found) == (HarnessCode.TOOL_ARGUMENTS_INVALID, "correct_and_retry")
    assert found["invalid"] == [{"loc": "charts.0.state_values_for", "type": "too_long"}]


def test_the_figure_fields_name_what_a_card_returns_for_them():
    """The marks an unnamed chart of several series returns, and the key a
    series with no value at the asked period is listed under, are named
    where the model chooses the fields."""
    properties = Chart.model_json_schema()["properties"]
    bars = drawn_cards.chart(
        "bar_chart", {"country/KEN": {"2024": 2.0}, "country/NGA": {"2024": 1.0}}
    )
    line = drawn_cards.chart("line_chart", NIGERIA)["component"]
    compared = card_result(drawn_series(bars["component"], {}))
    unheld = card_result(drawn_series(line, {}), state_period="1990")

    marks = {figure["mark"] for figure in compared["reply_figures"]}
    assert marks == {"largest", "smallest"}
    assert marks <= _word_runs(properties["state_values_for"]["description"], 1)
    (listed,) = set(unheld) - {"holds", "reply_figures"}
    assert listed in _word_runs(properties["state_period"]["description"], 1)


def test_a_chart_title_names_its_subject_and_leaves_the_period_to_the_tool():
    properties = Chart.model_json_schema()["properties"]
    title = properties["title"]["description"]

    assert "with no period or year" in title
    assert "make_charts adds the period the card shows" in title
    assert "counted back from the latest data" in properties["latest_periods"]["description"]


async def test_make_charts_writes_latest_periods_as_a_relative_window():
    executor = FakeExecutor()
    tools, ctx = _tools(executor=executor)
    await tools["fetch"](SPEC_LIFE, ctx)
    chart = {
        "frame": frame_id_for(REF),
        "type": "line_chart",
        "title": "Over the last three years",
        "select_json": json.dumps({"observationAbout": "country/NGA"}),
    }

    await tools["make_charts"]([{**chart, "latest_periods": 3}, chart], ctx)

    moving, whole = [args["intent"] for tool, args in executor.calls if tool == "write_component"]
    assert moving["window"] == {
        "start": {"anchor": "latest", "offset": -2},
        "end": {"anchor": "latest", "offset": 0},
    }
    assert "window" not in whole


def test_validating_arguments_leaves_every_declaration_as_the_model_sees_it():
    tools, _ = _tools()
    wrapped = {name: fn for name, fn in tools.items() if hasattr(fn, "__wrapped__")}

    assert set(wrapped) == set(tools) - {"explain_dfo"}
    for fn in wrapped.values():
        assert tool_declaration(fn) == tool_declaration(fn.__wrapped__)


# --- argument validation ----------------------------------------------------

_NGA = json.dumps({"observationAbout": "country/NGA"})


async def _search_role_on_the_part(tools: dict[str, Any], ctx: Any) -> dict[str, Any]:
    part = {"variable": "aid", "role": "to", "entities": [{"text": "Kenya"}]}
    return await tools["search"](ctx, [part])


async def _search_string_parts(tools: dict[str, Any], ctx: Any) -> dict[str, Any]:
    return await tools["search"](ctx, ["France's total gross ODA"])


async def _search_too_many_entities(tools: dict[str, Any], ctx: Any) -> dict[str, Any]:
    part = {"variable": "population", "entities": [{"text": f"place {i}"} for i in range(17)]}
    return await tools["search"](ctx, [part])


async def _search_entity_text_too_long(tools: dict[str, Any], ctx: Any) -> dict[str, Any]:
    part = {"variable": "population", "entities": [{"text": "k" * 129}]}
    return await tools["search"](ctx, [part])


async def _fetch_unknown_scope_key(tools: dict[str, Any], ctx: Any) -> dict[str, Any]:
    return await tools["fetch"](SPEC_LIFE, ctx, scope={"places": ["Kenya"]})


async def _charts_one_malformed(tools: dict[str, Any], ctx: Any) -> dict[str, Any]:
    await tools["fetch"](SPEC_LIFE, ctx)
    good = {"frame": frame_id_for(REF), "type": "bar_chart", "title": "t", "select_json": _NGA}
    return await tools["make_charts"]([good, {**good, "type": "pie_chart"}], ctx)


async def _charts_state_too_many(tools: dict[str, Any], ctx: Any) -> dict[str, Any]:
    await tools["fetch"](SPEC_LIFE, ctx)
    names = [f"country/C{number}" for number in range(LIMITS.series_per_component + 1)]
    chart = {"frame": frame_id_for(REF), "type": "bar_chart", "title": "t", "select_json": "{}"}
    return await tools["make_charts"]([{**chart, "state_values_for": names}], ctx)


async def _charts_state_too_many_with_a_number(tools: dict[str, Any], ctx: Any) -> dict[str, Any]:
    """Past the cap with a number among the names: the length refuses first, as
    pydantic's `max_length` refused it."""
    await tools["fetch"](SPEC_LIFE, ctx)
    names: list[Any] = [f"country/C{number}" for number in range(LIMITS.series_per_component)]
    chart = {"frame": frame_id_for(REF), "type": "bar_chart", "title": "t", "select_json": "{}"}
    return await tools["make_charts"]([{**chart, "state_values_for": [*names, 3]}], ctx)


async def _plan_non_text_ask(tools: dict[str, Any], ctx: Any) -> dict[str, Any]:
    return tools["plan"]("Kenya's aid", ["the total", 5], ctx)


async def _recall_unknown_part(tools: dict[str, Any], ctx: Any) -> dict[str, Any]:
    return await tools["recall"]("plans", ctx)


@pytest.mark.parametrize(
    ("call", "tool", "budget", "loc", "error_type"),
    [
        (_search_role_on_the_part, "search", "search", "parts.0.role", "extra_forbidden"),
        (_search_string_parts, "search", "search", "parts.0", "model_type"),
        (_search_too_many_entities, "search", "search", "parts.0.entities", "too_long"),
        (
            _search_entity_text_too_long,
            "search",
            "search",
            "parts.0.entities.0.text",
            "string_too_long",
        ),
        (_fetch_unknown_scope_key, "fetch", "fetch", "scope.places", "extra_forbidden"),
        (
            _charts_one_malformed,
            "make_charts",
            "make_charts_failed",
            "charts.1.type",
            "literal_error",
        ),
        (
            _charts_state_too_many,
            "make_charts",
            "make_charts_failed",
            "charts.0.state_values_for",
            "too_long",
        ),
        (
            _charts_state_too_many_with_a_number,
            "make_charts",
            "make_charts_failed",
            "charts.0.state_values_for",
            "too_long",
        ),
        (_plan_non_text_ask, "plan", "plan", "asks.1", "model_type"),
        (_recall_unknown_part, "recall", "recall", "part", "literal_error"),
    ],
)
async def test_a_malformed_argument_is_an_error_for_the_model_and_runs_nothing(
    call, tool: str, budget: str, loc: str, error_type: str, caplog: pytest.LogCaptureFixture
):
    resolver, executor = _resolver(_digest()), FakeExecutor()
    recalled: list[dict[str, Any]] = []

    async def recall_part(**target: Any) -> dict[str, Any]:
        recalled.append(target)
        return {}

    tools, ctx = _tools(resolver, executor, recall_part=recall_part)

    found = await call(tools, ctx)

    assert set(found) == {"error", "invalid", "code", "retry_mode"}
    assert _stated(found) == (HarnessCode.TOOL_ARGUMENTS_INVALID, "correct_and_retry")
    assert found["error"].startswith(f"{tool}: ")
    assert found["invalid"] == [{"loc": loc, "type": error_type}]
    # Only a role on the part carries the hint to move it onto an entity.
    assert ('{"text": "Kenya", "role": "to"}' in found["error"]) == (
        call is _search_role_on_the_part
    )
    assert "input_value" not in found["error"]
    assert not resolver.calls
    assert [name for name, _ in executor.calls if name != "describe_frame"] in ([], ["get_data"])
    assert not executor.landed
    assert not recalled
    assert pending_action(ctx.state) is None
    assert ctx.state[ORCHESTRATOR_CALLS_KEY]["invalid_arguments"] == 1
    assert budget not in ctx.state[ORCHESTRATOR_CALLS_KEY]
    assert any("input_value" in record.getMessage() for record in caplog.records)


async def _fetch_without_spec_id(tools: dict[str, Any], ctx: Any) -> dict[str, Any]:
    return await tools["fetch"](call=ctx)


async def test_a_call_missing_a_required_argument_is_an_error_to_correct_and_runs_nothing():
    executor = FakeExecutor()
    tools, ctx = _tools(executor=executor)

    found = await _fetch_without_spec_id(tools, ctx)

    assert set(found) == {"error", "invalid", "code", "retry_mode"}
    assert _stated(found) == (HarnessCode.TOOL_ARGUMENTS_INVALID, "correct_and_retry")
    assert found["error"].startswith("fetch: spec_id: ")
    assert found["invalid"] == [{"loc": "spec_id", "type": "missing"}]
    assert not executor.calls
    assert ctx.state[ORCHESTRATOR_CALLS_KEY] == {"invalid_arguments": 1}


_PART = {"variable": "aid", "entities": [{"text": "Kenya"}]}
_DEBT_PART = {"variable": "external debt", "entities": [{"text": "Ghana"}]}


@pytest.mark.parametrize(
    ("message", "args"),
    [
        ("aid to Kenya", {"parts": [_PART]}),
        (None, {"parts": [_PART, _DEBT_PART]}),
        ("aid to Kenya", {"text": "  ", "parts": [_PART]}),
    ],
    ids=["user-message", "no-message", "blank-text-beside-one-part"],
)
async def test_a_parsed_search_sends_its_parts_and_no_raw_query(message, args):
    resolver = _resolver(_digest())
    tools, ctx = _tools(resolver)
    token = current_user_message.set(message)
    try:
        found = await tools["search"](call=ctx, **args)
    finally:
        current_user_message.reset(token)

    assert "invalid" not in found
    [call] = resolver.calls
    assert call["question"] is None
    assert call["parts"] == args["parts"]
    assert "raw_text" not in call
    assert "invalid_arguments" not in ctx.state.get(ORCHESTRATOR_CALLS_KEY, {})


@pytest.mark.parametrize(
    ("args", "invalid"),
    [
        ({}, {"loc": "parts", "type": "missing"}),
        ({"parts": []}, {"loc": "parts", "type": "missing"}),
        ({"text": "  "}, {"loc": "parts", "type": "missing"}),
        (
            {"text": "aid to Kenya and Ghana", "parts": [_PART, _DEBT_PART]},
            {"loc": "parts", "type": "too_long"},
        ),
        ({"text": "k" * (MAX_RAW_QUERY_CHARS + 1)}, {"loc": "text", "type": "string_too_long"}),
    ],
    ids=["nothing", "no-parts", "blank-text", "text-with-two-parts", "text-over-the-limit"],
)
async def test_a_search_with_nothing_to_search_or_text_beside_several_parts_is_refused(
    args, invalid
):
    resolver = _resolver(_digest())
    tools, ctx = _tools(resolver)

    found = await tools["search"](call=ctx, **args)

    assert _stated(found) == (HarnessCode.TOOL_ARGUMENTS_INVALID, "correct_and_retry")
    assert found["invalid"] == [invalid]
    assert not resolver.calls
    assert ctx.state[ORCHESTRATOR_CALLS_KEY] == {"invalid_arguments": 1}


def test_search_declares_parts_and_text_and_requires_neither():
    tools, _ = _tools()

    declaration = tool_declaration(tools["search"])

    assert declaration is not None
    declaration = declaration.model_dump(exclude_none=True)
    schema = declaration.get("parameters") or declaration["parameters_json_schema"]
    assert set(schema["properties"]) == {"parts", "text"}
    assert not schema.get("required")


@pytest.mark.parametrize("call", [_search_role_on_the_part, _fetch_without_spec_id])
async def test_calls_with_invalid_arguments_stop_at_their_budget(call):
    tools, ctx = _tools()

    for _ in range(BUDGETS["invalid_arguments"]):
        rejected = await call(tools, ctx)
        assert "invalid" in rejected
    spent = await call(tools, ctx)

    assert "invalid" not in spent
    assert _stated(spent) == (HarnessCode.TOOL_BUDGET_SPENT, "do_not_retry")
    assert ctx.state[ORCHESTRATOR_CALLS_KEY] == {"invalid_arguments": BUDGETS["invalid_arguments"]}


async def test_a_part_level_role_is_answered_with_the_argument_error():
    resolver = _resolver(_digest())
    tools, ctx = _tools(resolver)
    part = {"variable": "aid", "role": "to", "entities": [{"text": "Kenya"}]}

    found = await tools["search"](call=ctx, parts=[part])

    assert found["invalid"] == [{"loc": "parts.0.role", "type": "extra_forbidden"}]
    assert '{"text": "Kenya", "role": "to"}' in found["error"]
    assert not resolver.calls
    assert ctx.state[ORCHESTRATOR_CALLS_KEY] == {"invalid_arguments": 1}


_RETRY_PART = {"variable": "climate finance", "entities": [{"text": "Kenya", "role": "to"}]}


@pytest.mark.parametrize("surface", [FLASH_SURFACE, HYDROGEN_SURFACE], ids=["flash", "hydrogen"])
@pytest.mark.parametrize(
    ("status", "reason", "offered", "offered_on_hydrogen"),
    [
        ("no_data", None, True, True),
        ("unsupported", None, True, True),
        # Hydrogen names the next search for a phrase the data does not record.
        ("no_data", "qualifier_not_bound", True, False),
        ("unsupported", "no_observations", True, True),
        ("definite", None, False, False),
        ("candidates", None, False, False),
        ("definite", "qualifier_not_bound", False, False),
        ("candidates", "variable_not_resolved", False, False),
        ("no_data", "role_not_resolved", False, False),
        ("no_data", "entity_not_resolved", False, False),
    ],
)
async def test_a_parsed_search_offers_a_text_search_on_each_part_it_did_not_answer(
    surface: Surface, status: str, reason: str | None, offered: bool, offered_on_hydrogen: bool
):
    set_studio_surface(surface)
    if surface == HYDROGEN_SURFACE:
        offered = offered_on_hydrogen
    reading: dict[str, Any] = {"variable": "climate finance", "status": status}
    if reason is not None:
        reading["reason"] = reason
    tools, ctx = _tools(_resolver(_digest(reading, kind="resolution")))

    found = await tools["search"](ctx, [_RETRY_PART])

    assert ("retry_with_text" in found["parts"][0]) is offered
    if offered:
        assert found["parts"][0]["retry_with_text"] == orchestrator_tools.RETRY_WITH_TEXT
    # The offer is the model's to read; the stored reading does not hold it.
    assert "retry_with_text" not in ctx.state["orchestrator:searches"][0]


_YEARS_OUT = {"code": "year_unavailable", "text": "You asked for 1960 to 1970."}


@pytest.mark.parametrize("variant", ["flash", "hydrogen"])
@pytest.mark.parametrize(
    ("status", "reason", "departures", "step"),
    [
        ("no_data", "entity_not_resolved", [], orchestrator_tools.NEXT_STEP_UNRESOLVED_ENTITY),
        ("no_data", "qualifier_not_bound", [], orchestrator_tools.NEXT_STEP_UNBOUND_QUALIFIER),
        (
            "unsupported",
            "no_observations",
            [_YEARS_OUT],
            orchestrator_tools.NEXT_STEP_YEAR_UNAVAILABLE,
        ),
        ("no_data", None, [], None),
        ("definite", "qualifier_not_bound", [_YEARS_OUT], None),
    ],
)
async def test_a_part_the_users_words_cannot_repair_names_its_next_search(
    variant: str,
    status: str,
    reason: str | None,
    departures: list[dict[str, str]],
    step: str | None,
):
    # Only the hydrogen variant names a next search.
    set_studio_surface(FLASH_SURFACE if variant == "flash" else HYDROGEN_SURFACE)
    if variant == "flash":
        step = None
    reading: dict[str, Any] = {"variable": "climate finance", "status": status}
    if reason is not None:
        reading["reason"] = reason
    if departures:
        reading["departures"] = departures
    tools, ctx = _tools(_resolver(_digest(reading, reading, kind="resolution")))
    other = {**_RETRY_PART, "variable": "aid"}

    # Each is refused twice, so the place repair a `text` search waited for is past.
    for _ in range(2):
        found = await tools["search"](ctx, [_RETRY_PART, other])

    assert [part.get("next_step") for part in found["parts"]] == [step, step]
    if step is not None:
        assert not any("retry_with_text" in part for part in found["parts"])


async def test_a_text_search_is_offered_once_per_part_and_never_on_its_own_result():
    # Flash offers a `text` search for these reasons; Hydrogen names a next search.
    set_studio_surface(FLASH_SURFACE)

    async def resolver(**call: Any) -> dict[str, Any]:
        # Search reads each part sent as unbound, under the variable it was sent with.
        sent = call["parts"] or [{"variable": "climate finance"}]
        return _digest(
            *(
                {"variable": p["variable"], "status": "no_data", "reason": "qualifier_not_bound"}
                for p in sent
            )
        )

    tools, ctx = _tools(resolver)
    ghana = {**_RETRY_PART, "entities": [{"text": "Ghana", "role": "to"}]}
    reworded = {"variable": "Climate  Finance", "entities": [{"text": " kenya", "role": "to"}]}

    first = await tools["search"](ctx, [_RETRY_PART])
    retried = await tools["search"](ctx, [_RETRY_PART], text="climate finance to Kenya")
    again = await tools["search"](ctx, [reworded])
    both = await tools["search"](ctx, [_RETRY_PART, ghana])
    named = {**_RETRY_PART, "entities": [{"text": "Kenya", "role": "to", "name": "Kenya Colony"}]}
    told_apart = await tools["search"](ctx, [named])
    sourced = await tools["search"](ctx, [{**_RETRY_PART, "sources": [{"text": "OECD"}]}])

    assert "retry_with_text" in first["parts"][0]
    assert "retry_with_text" not in retried["parts"][0]
    assert "retry_with_text" not in again["parts"][0]
    # The same measure for another place is another part.
    assert ["retry_with_text" in part for part in both["parts"]] == [False, True]
    # So is the same text told apart by its `name`, and the part from a named source.
    assert "retry_with_text" in told_apart["parts"][0]
    assert "retry_with_text" in sourced["parts"][0]


async def test_a_part_with_its_entities_in_another_order_is_the_part_already_searched():
    # Flash offers a `text` search for this reason; Hydrogen names a next search.
    set_studio_surface(FLASH_SURFACE)
    unbound = {"variable": "aid", "status": "no_data", "reason": "qualifier_not_bound"}
    resolver = _resolver(_digest(unbound))
    tools, ctx = _tools(resolver)
    france, kenya = {"text": "France", "role": "from"}, {"text": "Kenya", "role": "to"}
    offered = await tools["search"](ctx, [{"variable": "aid", "entities": [france, kenya]}])
    await tools["search"](
        ctx, [{"variable": "aid", "entities": [france, kenya]}], text="aid from France to Kenya"
    )

    found = await tools["search"](ctx, [{"variable": "aid", "entities": [kenya, france]}])

    assert "retry_with_text" in offered["parts"][0]
    assert resolver.calls[1]["raw_text"] is True
    assert "retry_with_text" not in found["parts"][0]


_UNBOUND = {"variable": "climate finance", "status": "no_data", "reason": "qualifier_not_bound"}


@pytest.mark.parametrize("reason", ["entity_not_resolved", "role_not_resolved"])
async def test_a_part_refused_for_a_place_or_a_role_is_offered_a_text_search_second(reason: str):
    # Flash offers a `text` search for these reasons; Hydrogen names a next search.
    set_studio_surface(FLASH_SURFACE)
    refused = {"variable": "climate finance", "status": "no_data", "reason": reason}
    tools, ctx = _tools(_resolver(_digest(refused, kind="resolution")))
    repaired = {**_RETRY_PART, "entities": [{"text": "Kenya", "role": "from"}]}

    first = await tools["search"](ctx, [_RETRY_PART])
    second = await tools["search"](ctx, [repaired])

    assert "retry_with_text" not in first["parts"][0]
    assert "retry_with_text" in second["parts"][0]


@pytest.mark.parametrize(
    ("earlier", "offered"),
    [
        ((), [True, True]),
        (
            (
                {"parts": [_RETRY_PART]},
                {"parts": [_RETRY_PART], "text": "climate finance to Kenya"},
            ),
            [False, False],
        ),
        (({"text": "climate finance to Kenya"},), [False, False]),
    ],
    ids=["no-text-search-yet", "after-a-text-search-of-a-part", "after-a-text-search-alone"],
)
async def test_readings_not_tied_to_the_parts_sent_are_offered_a_text_search_until_one_runs(
    earlier: tuple[dict[str, Any], ...], offered: list[bool]
):
    """Two readings for one part sent tie no reading to a part, so none can
    be told apart from a part a `text` search already ran for. A `text` search
    of a part is the retry its offer made."""
    # Flash offers a `text` search for these reasons; Hydrogen names a next search.
    set_studio_surface(FLASH_SURFACE)
    tools, ctx = _tools(_resolver(_digest(_UNBOUND, _UNBOUND)))
    for call in earlier:
        await tools["search"](ctx, **call)

    found = await tools["search"](ctx, [_RETRY_PART])

    assert ["retry_with_text" in part for part in found["parts"]] == offered


# --- search ---------------------------------------------------------------


async def test_search_sends_every_part_in_one_call_and_returns_every_reading():
    resolver = _resolver(
        _digest(
            {
                "variable": "life expectancy",
                "status": "definite",
                "spec_id": SPEC_LIFE,
                "spec_block": SINGLE_BLOCK,
            },
            {
                "variable": "GDP",
                "status": "candidates",
                "spec_id": None,
                "spec_block": None,
                "candidates": [{"spec_id": "spec_a", "label": "GDP (current US$)"}],
            },
            kind="resolution",
            skills=[
                {"id": f"skill-{index}", "description": f"Skill {index}"} for index in range(7)
            ],
        )
    )
    tools, ctx = _tools(resolver)

    found = await tools["search"](
        ctx,
        [
            {"variable": "life expectancy", "entities": [{"text": "Nigeria"}]},
            {"variable": "GDP", "entities": [{"text": "Africa", "members": True}]},
        ],
    )

    assert len(resolver.calls) == 1
    assert resolver.calls[0]["question"] is None
    assert resolver.calls[0]["parts"] == [
        {"variable": "life expectancy", "entities": [{"text": "Nigeria"}]},
        {"variable": "GDP", "entities": [{"text": "Africa", "members": True}]},
    ]
    assert found["kind"] == "resolution"
    assert [part["status"] for part in found["parts"]] == ["definite", "candidates"]
    assert not any("spec_block" in part for part in found["parts"])
    assert found["skills"] == [
        {"id": f"skill-{index}", "description": f"Skill {index}"} for index in range(5)
    ]
    assert found["more_skills"] == 2
    assert ctx.state["orchestrator:specs"] == {SPEC_LIFE: SINGLE_BLOCK}


async def test_search_with_text_alone_asks_search_to_read_the_text():
    resolver = _resolver(_digest())
    tools, ctx = _tools(resolver)

    await tools["search"](ctx, text="aid to Kenya from all official donors")

    assert resolver.calls == [
        {"question": "aid to Kenya from all official donors", "parts": [], "raw_text": True}
    ]


async def test_a_parsed_search_sends_the_users_message_and_the_choices_the_conversation_settled():
    """Every explicit or carried choice of an earlier search is carried, the
    newest per axis and concept; a declared default is not. A raw-text search
    is sent no context."""
    earlier = SearchReading.from_part(_scoped_part()).model_dump(mode="json")
    newer = copy.deepcopy(earlier)
    sector = newer["scope"]["choices"][0]
    sector["active"] = "sector:120+130"
    newer["scope"]["choices"] = [sector]
    newer["scope"]["entries"] = [
        {
            "axis": "sector",
            "option_id": "sector:120+130",
            "provenance": "explicit",
            "concept": "health",
            "origin": {"kind": "choice", "choice_id": sector["id"]},
        }
    ]
    resolver = _resolver(_digest())
    tools, ctx = _tools(resolver)
    ctx.state["orchestrator:prior_ledger"] = {"readings": [earlier], "warnings": {}, "spec_ids": []}
    ctx.state["orchestrator:searches"] = [newer]
    token = current_user_message.set("health aid to Africa\n(then: now Ghana)")
    try:
        await tools["search"](ctx, [{"variable": "health aid"}])
        await tools["search"](ctx, [{"variable": "health aid"}], text="health aid to Ghana")
        await tools["search"](ctx, text="health aid to Ghana")
    finally:
        current_user_message.reset(token)

    base = earlier["scope"]["id"]
    parsed, worded, raw = resolver.calls
    # Words sent beside a part no retry was offered for ride with the parsed search.
    assert (worded["question"], worded["parts"], worded["context"]) == (
        "health aid to Ghana",
        [{"variable": "health aid"}],
        parsed["context"],
    )
    assert parsed["context"] == SearchContext(
        user_message="health aid to Africa\n(then: now Ghana)",
        carried_entries=[
            {
                "axis": "region",
                "option_id": "region:members_only",
                "provenance": "carried",
                "origin": {"kind": "choice", "choice_id": f"{base}:region"},
            },
            {
                "axis": "sector",
                "option_id": "sector:120+130",
                "provenance": "carried",
                "concept": "health",
                "origin": {"kind": "choice", "choice_id": f"{base}:sector"},
            },
        ],
    )
    assert "context" not in raw


@pytest.mark.parametrize(
    ("aligned", "axes"),
    [
        ("measure_basis", ["sector", "region"]),
        (None, ["sector", "region", "measure_basis"]),
        ("provider", ["sector", "region", "measure_basis"]),
    ],
    ids=["compiled-by-the-planner", "switched-by-the-user", "provider-compiled-by-the-planner"],
)
async def test_a_basis_the_planner_compiled_is_never_carried_and_one_the_user_switched_is(
    aligned: str | None, axes: list[str]
):
    """A reading whose gross basis came from an explicit entry on the plan card:
    the planner's, compiled to put a share's inputs on one basis, carries no basis
    to a later "US total ODA" search, while its user-stated sector and region
    still carry; the same entry from the user's own switch carries, and so does
    one on a reading the planner compiled on another axis."""
    reading = SearchReading.from_part(_scoped_part()).model_dump(mode="json")
    basis = reading["scope"]["choices"][2]
    basis["provenance"] = "explicit"
    reading["scope"]["entries"].append(
        {
            "axis": "measure_basis",
            "option_id": "measure_basis:gross",
            "provenance": "explicit",
            "origin": {"kind": "choice", "choice_id": basis["id"]},
        }
    )
    if aligned is not None:
        reading["planner_axes"] = [aligned]
    resolver = _resolver(_digest())
    tools, ctx = _tools(resolver)
    ctx.state["orchestrator:searches"] = [
        SearchReading.model_validate(reading).model_dump(mode="json")
    ]

    await tools["search"](ctx, [{"variable": "US total ODA"}])

    (parsed,) = resolver.calls
    assert [entry.axis for entry in parsed["context"].carried_entries] == axes


@pytest.mark.parametrize("parts", [None, []])
async def test_text_without_parts_reads_the_text_without_attaching_asked_roles(parts):
    resolver = _resolver(_digest({"variable": "aid", "status": "no_data"}))
    tools, ctx = _tools(resolver)

    found = await tools["search"](ctx, parts, text="aid to Kenya")

    assert "error" not in found
    assert resolver.calls == [{"question": "aid to Kenya", "parts": [], "raw_text": True}]
    assert not ctx.state["orchestrator:searches"][0]["asked_roles"]


async def test_text_refuses_multiple_parts_without_searching_or_storing_readings():
    resolver = _resolver(_digest())
    tools, ctx = _tools(resolver)
    parts = [
        {"variable": "aid", "entities": [{"text": "Kenya", "role": "to"}], "time": "2020"},
        {"variable": "aid", "entities": [{"text": "France", "role": "from"}], "time": "2024"},
    ]

    for _ in range(BUDGETS["invalid_arguments"]):
        refused = await tools["search"](ctx, parts, text="aid to Kenya and from France")
        assert refused["invalid"] == [{"loc": "parts", "type": "too_long"}]
    spent = await tools["search"](ctx, parts, text="aid to Kenya and from France")

    assert "limit" in spent["error"]
    assert not resolver.calls
    assert ctx.state == {
        "surface": "studio",
        ORCHESTRATOR_CALLS_KEY: {"invalid_arguments": BUDGETS["invalid_arguments"]},
    }


async def test_a_raw_text_search_keeps_its_reading_and_relays_its_warnings():
    warning = {
        "code": "role_scope_defaulted",
        "severity": "warn",
        "message": "no provider was named; the answer was resolved across every provider with data.",
    }
    resolver = _resolver(
        _digest(
            {
                "variable": "ODA",
                "status": "definite",
                "spec_id": SPEC_LIFE,
                "spec_block": SINGLE_BLOCK,
                "warnings": [warning],
            },
            kind="resolution",
        )
    )
    tools, ctx = _tools(resolver)

    found = await tools["search"](ctx, text="How much ODA did Kenya receive in 2024?")

    assert resolver.calls[0]["raw_text"] is True
    assert found["parts"][0]["status"] == "definite"
    assert found["parts"][0]["warnings"] == [warning]
    assert ctx.state["orchestrator:specs"] == {SPEC_LIFE: SINGLE_BLOCK}


async def test_a_text_search_keeps_the_parties_its_part_asked_for():
    """The retry a refused part was offered goes through Search's raw-text door
    with the user's words alone, and its reading keeps the parties the part
    asked for."""
    # Flash offers a `text` search for this reason; Hydrogen names a next search.
    set_studio_surface(FLASH_SURFACE)
    calls: list[dict[str, Any]] = []

    async def resolver(**call: Any) -> dict[str, Any]:
        calls.append(call)
        if call.get("raw_text"):
            return _digest(
                {"variable": "climate finance", "status": "definite", "spec_id": SPEC_LIFE},
                kind="resolution",
            )
        return _digest({**_UNBOUND, "variable": "climate finance"})

    tools, ctx = _tools(resolver)
    part = {
        "variable": "climate finance",
        "entities": [{"text": "France", "role": "from"}, {"text": "Kenya", "role": "to"}],
    }

    await tools["search"](ctx, [part])
    await tools["search"](ctx, [part], text="France's climate finance to Kenya")

    assert calls[1] == {
        "question": "France's climate finance to Kenya",
        "parts": [],
        "raw_text": True,
    }
    assert ctx.state["orchestrator:searches"][-1]["asked_roles"] == ["donor", "recipient"]


async def test_a_part_not_offered_a_text_search_is_searched_with_its_unit_beside_the_words():
    """A turn offered Ghana's GDP a `text` search and ran it. Nigeria's GDP,
    the same measure for another place, sent later with the user's words and a
    unit, was offered none, so it is searched as sent, its unit kept."""
    # Flash offers a `text` search for this reason; Hydrogen names a next search.
    set_studio_surface(FLASH_SURFACE)
    resolver = _resolver(
        _digest({"variable": "GDP", "status": "no_data", "reason": "qualifier_not_bound"})
    )
    tools, ctx = _tools(resolver)
    ghana = {"variable": "GDP", "entities": [{"text": "Ghana"}]}
    nigeria = {
        "variable": "GDP",
        "entities": [{"text": "Nigeria"}],
        "unit": "constant 2015 US dollars",
    }
    question = "What were Ghana's and Nigeria's GDP in constant 2015 dollars?"

    offered = await tools["search"](ctx, [ghana])
    await tools["search"](ctx, [ghana], text=question)
    await tools["search"](ctx, [nigeria], text=question)

    assert "retry_with_text" in offered["parts"][0]
    assert [call.get("raw_text", False) for call in resolver.calls] == [False, True, False]
    assert resolver.calls[2]["question"] == question
    assert [part.get("unit") for part in resolver.calls[2]["parts"]] == ["constant 2015 US dollars"]


async def test_a_first_search_with_text_keeps_its_parts_unit():
    """Studio's Ghana GDP search: the first search of the turn sends the
    question as `text` beside its one part, which states the unit. No retry
    was offered, so the part is searched as sent, its unit kept, with the
    words beside it; Search's raw-text door would drop the unit."""
    resolver = _resolver(_digest({"variable": "GDP", "status": "definite", "spec_id": SPEC_LIFE}))
    tools, ctx = _tools(resolver)
    part = {
        "variable": "GDP",
        "entities": [{"text": "Ghana"}],
        "unit": "constant 2015 US dollars",
    }

    await tools["search"](ctx, [part], text="What was Ghana's GDP in constant 2015 dollars?")

    (call,) = resolver.calls
    assert "raw_text" not in call
    assert call["question"] == "What was Ghana's GDP in constant 2015 dollars?"
    assert [p.get("unit") for p in call["parts"]] == ["constant 2015 US dollars"]


async def test_search_reports_a_result_with_no_parts_by_its_status():
    tools, ctx = _tools(
        _resolver(_digest(status="unsupported", warnings=[{"message": "no measure"}]))
    )

    found = await tools["search"](ctx, [{"variable": "anything"}])

    assert found == {
        "kind": "resolution",
        "parts": [],
        "status": "unsupported",
        "warnings": ["no measure"],
    }


_KENYA_CENSUS = {
    "ref": "dc/d/OpenDataForAfrica_KenyaCensus",
    "label": "Kenya Census",
    "kind": "dataset",
}
_KENYA_CENSUS_DOC = "# Kenya Census [dc/d/OpenDataForAfrica_KenyaCensus]\n\nCoverage: 2009-2019."


@pytest.mark.parametrize(
    ("scope", "documents", "expected"),
    [
        pytest.param(
            {"sources": [_KENYA_CENSUS]},
            {_KENYA_CENSUS["ref"]: _KENYA_CENSUS_DOC},
            {
                "reading": "DFO holds Kenya Census. The question asked what it holds from it. "
                f"{CATALOGUE_POINTER}",
                "sources": [{**_KENYA_CENSUS, "documentation": _KENYA_CENSUS_DOC}],
            },
            id="named-dataset",
        ),
        pytest.param(
            {"place": {"ref": "country/KEN", "label": "Kenya"}},
            None,
            {
                "reading": f"The question asked what data DFO holds. It named Kenya. {CATALOGUE_POINTER}"
            },
            id="no-sources",
        ),
    ],
)
async def test_search_answers_a_catalogue_with_its_reading_and_named_documentation(
    scope, documents, expected
):
    """A catalogue answer carries no status. Its `sources` hold each named dataset's
    documentation, and its reading ends with the pointer to the `sources` tool."""
    envelope = {"kind": "catalogue", "scope": scope, "diagnostics": {"warnings": []}}
    tools, ctx = _tools(_resolver(resolver_digest(envelope, documents=documents)))

    found = await tools["search"](ctx, text="what about the Kenya Census data?")

    assert found == {"kind": "catalogue", "parts": [], "warnings": [], **expected}


def test_search_tells_the_model_when_to_set_a_role():
    tools, _ = _tools()

    doc = " ".join(tools["search"].__doc__.split())

    assert "`role` on each entity in `entities`" in doc
    assert '{"text": "Kenya", "role": "to"}' in doc


async def test_search_sends_a_source_code_and_tells_the_model_where_it_goes():
    resolver = _resolver(_digest())
    tools, ctx = _tools(resolver)
    part = {"variable": "debt service", "source_code": "DT.TDS.DEGG.CD"}

    await tools["search"](ctx, [part])

    assert resolver.calls[0]["parts"] == [part]
    declared = json.loads(_declarations()["search"])["parameters_json_schema"]["$defs"]
    assert "source_code" in declared["SearchPart"]["properties"]
    doc = " ".join(tools["search"].__doc__.split())
    assert "goes in the part's `source_code`" in doc
    assert "or the code itself when the user gives none" in doc
    assert "`source_code_ambiguous`), retry with a `sources` entry" in doc
    assert "`source_codes`" in doc


@pytest.mark.parametrize("ref", [None, "provenance/WorldBankInternationalDebtStatistics"])
async def test_search_sends_each_source_a_part_names_and_offers_no_dataset_list(ref):
    resolver = _resolver(_digest())
    tools, ctx = _tools(resolver)
    named_source = {"text": "IDS", "exclude": True}
    if ref is not None:
        named_source["ref"] = ref
    part = {"variable": "debt service", "sources": [named_source]}

    await tools["search"](ctx, [part])

    assert resolver.calls[0]["parts"] == [part]
    declared = json.loads(_declarations()["search"])["parameters_json_schema"]["$defs"]
    assert set(declared["SearchPart"]["properties"]) >= {"sources"}
    assert not {"dataset", "source"} & set(declared["SearchPart"]["properties"])
    assert set(declared["SearchSource"]["properties"]) == {"text", "exclude", "ref"}


async def test_search_returns_a_refusal_as_an_error_and_stops_at_its_budget():
    refusal = {
        "code": "rate_limited",
        "retry_mode": "retry_after_delay",
        "message": "search is down",
    }
    refused = ResolverError("search refused", refusal=refusal)
    tools, ctx = _tools(_resolver(refused))

    first = await tools["search"](ctx, [{"variable": "x"}])
    # The service's code and retry mode come with its message.
    assert first == {
        "error": "search is down",
        "code": "rate_limited",
        "retry_mode": "retry_after_delay",
    }

    # A failure that states no code is given the harness's own.
    bare, bare_ctx = _tools(_resolver(ResolverError("search carried no envelope")))
    uncoded = await bare["search"](bare_ctx, [{"variable": "x"}])
    assert _stated(uncoded) == ("unspecified", "do_not_retry")

    for _ in range(BUDGETS["search"] - 1):
        await tools["search"](ctx, [{"variable": "x"}])
    spent = await tools["search"](ctx, [{"variable": "x"}])

    assert "limit" in spent["error"]
    assert _stated(spent) == (HarnessCode.TOOL_BUDGET_SPENT, "do_not_retry")


@pytest.mark.parametrize("surface_name", ["studio", "download"])
async def test_every_part_can_retry_with_text_after_a_corrected_place(surface_name):
    """Search cannot place any part, even with the place corrected. The first
    result offers no `text` search, each corrected part's result offers one,
    and the budget runs to one for every part."""
    # Flash offers a `text` search for these reasons; Hydrogen names a next search.
    set_studio_surface(FLASH_SURFACE)
    parts = [
        {"variable": f"measure {index}", "entities": [{"text": "Keyna"}]}
        for index in range(MAX_PARTS)
    ]
    unplaced = [
        {"variable": part["variable"], "status": "no_data", "reason": "entity_not_resolved"}
        for part in parts
    ]
    resolver = _resolver(_digest(*unplaced))
    tools, ctx = _tools(resolver, surface_name=surface_name)

    results = [await tools["search"](ctx, parts)]
    corrected = [{**part, "entities": [{"text": "Kenya"}]} for part in parts]
    results.append(await tools["search"](ctx, corrected))
    results.extend(
        [
            await tools["search"](ctx, [part], text=f"{part['variable']} in Kenya")
            for part in corrected
        ]
    )

    assert all("error" not in result for result in results)
    # The first refusal leaves the place to correct; the second offers the user's words.
    assert not any("retry_with_text" in reading for reading in results[0]["parts"])
    assert all("retry_with_text" in reading for reading in results[1]["parts"])
    assert len(resolver.calls) == MAX_PARTS + 2
    assert all(call["raw_text"] for call in resolver.calls[2:])
    assert all(not call["parts"] for call in resolver.calls[2:])

    spent = await tools["search"](ctx, [parts[0]], text="another retry")
    assert "limit" in spent["error"]
    assert len(resolver.calls) == MAX_PARTS + 2


# A recorded definite part: education aid to Kenya, 2015 to 2023, every donor open.
ROLE_OPEN_SPEC = json.loads(
    (Path(__file__).parent / "fixtures" / "search_spec_role_open.json").read_text()
)["spec"]
ROLE_OPEN_ID = ROLE_OPEN_SPEC["spec_id"]
GUESSED = {"code": "time_text_not_parsed", "severity": "degraded", "message": "time guessed"}
CLOSEST = {"code": "closest_match", "text": "These readings are the closest measures."}


def _recorded_envelope() -> dict[str, Any]:
    """A definite, a no_data and a candidates part, the definite one from a recorded block."""
    spec = copy.deepcopy(ROLE_OPEN_SPEC)
    spec["resolved"]["headline"]["recent_years"] = [
        {"year": 2024, "observations": 239, "series": 239, "role_counts": {}},
        {"year": 2023, "observations": 1807, "series": 300, "role_counts": {}},
    ]
    return {
        "status": "mixed",
        "parts": [
            {"status": "definite", "variable_text": "education aid", "spec": spec},
            {
                "status": "no_data",
                "variable_text": "aid to Atlantis",
                "no_data": {"category": "unresolved", "reason": "role_not_resolved"},
            },
            {
                "status": "candidates",
                "variable_text": "health spending",
                "warnings": [GUESSED],
                "departures": [CLOSEST],
                "candidates": {"specs": [SINGLE_BLOCK]},
            },
        ],
    }


async def test_search_stores_a_reading_for_every_part_and_warnings_for_every_spec():
    envelope = _recorded_envelope()
    tools, ctx = _tools(_resolver(resolver_digest(envelope)))

    found = await tools["search"](ctx, [{"variable": "education aid"}])

    # The model sees the part summaries, which carry none of the stored facts.
    assert found["parts"] == graph_envelope(envelope)["part_digests"]
    definite, no_data, candidates = (
        SearchReading.model_validate(stored) for stored in ctx.state["orchestrator:searches"]
    )
    assert (definite.status, definite.spec_id) == ("definite", ROLE_OPEN_ID)
    assert (definite.coverage_kind, definite.requested_window_kind) == ("exact", "range")
    assert definite.roles == ("destination",)
    assert [(axis.column, axis.members) for axis in definite.open_axes] == [("origin", 55)]
    assert definite.recent_years == ()
    assert definite.observed_at is not None
    assert (no_data.status, no_data.spec_id, no_data.refusal_code) == (
        "no_data",
        None,
        "role_not_resolved",
    )
    assert candidates.status == "candidates"
    assert [c.spec_id for c in candidates.candidates] == [SPEC_LIFE]
    assert ctx.state["orchestrator:spec_warnings"] == {ROLE_OPEN_ID: [], SPEC_LIFE: [GUESSED]}
    assert set(ctx.state["orchestrator:specs"]) == {ROLE_OPEN_ID, SPEC_LIFE}


DROPPED_ROLE = {"code": "role_text_not_recognised", "severity": "degraded", "message": "role"}


@pytest.mark.parametrize(
    ("settled_with", "offered_with"),
    [([], [DROPPED_ROLE]), ([DROPPED_ROLE], [])],
    ids=["settled-clean", "settled-narrowed"],
)
def test_a_search_offering_a_settled_spec_as_a_candidate_keeps_its_block_and_warnings(
    settled_with: list[dict[str, str]], offered_with: list[dict[str, str]]
) -> None:
    """A search settles on education aid to Kenya, and a later one offers the same
    spec_id among its candidates under other warnings. The block and warnings of the
    search that settled on it stand for the spec_id."""
    state: dict[str, Any] = {}
    settled = {
        "status": "definite",
        "variable_text": "education aid",
        "warnings": settled_with,
        "spec": copy.deepcopy(ROLE_OPEN_SPEC),
    }
    store_search(state, resolver_digest({"status": "definite", "parts": [settled]}))
    block = copy.deepcopy(state["orchestrator:specs"][ROLE_OPEN_ID])
    offered = copy.deepcopy(ROLE_OPEN_SPEC)
    offered["resolved"]["rendered_sentence"] = "aid offered in its place"
    candidates = {
        "status": "candidates",
        "variable_text": "aid",
        "warnings": offered_with,
        "candidates": {"specs": [offered, SINGLE_BLOCK]},
    }

    store_search(state, resolver_digest({"status": "candidates", "parts": [candidates]}))

    assert state["orchestrator:specs"][ROLE_OPEN_ID] == block
    assert state["orchestrator:spec_warnings"][ROLE_OPEN_ID] == settled_with
    assert state["orchestrator:spec_warnings"][SPEC_LIFE] == offered_with


async def test_search_shows_no_year_counts_of_a_part_searched_for_the_latest_period():
    envelope = _recorded_envelope()
    spec = envelope["parts"][0]["spec"]
    spec["definition"]["identity"]["requested_window"] = {"kind": "latest"}
    tools, ctx = _tools(_resolver(resolver_digest(envelope)))

    found = await tools["search"](ctx, [{"variable": "education aid"}])

    # The block's headline counts its recent years, and the model is shown none of them.
    assert spec["resolved"]["headline"]["recent_years"]
    assert reading_facts(spec)["requested_window_kind"] == "latest"
    assert "recent_years" not in reading_facts(spec)
    assert all("recent_years" not in part for part in found["parts"])


def test_comparison_intent_reaches_the_stored_search_ledger() -> None:
    state: dict[str, Any] = {}
    envelope = {
        "parts": [
            {"status": "no_data", "variable_text": "health aid", "separate": True},
            {"status": "no_data", "variable_text": "education aid"},
        ]
    }

    store_search(state, graph_envelope(envelope))
    readings = [SearchReading.model_validate(row) for row in state["orchestrator:searches"]]

    assert [reading.separate for reading in readings] == [True, False]
    assert state["orchestrator:searches"][0]["separate"] is True
    assert "separate" not in state["orchestrator:searches"][1]


def test_a_qualifier_refusal_reaches_the_stored_ledger_without_offering_a_source() -> None:
    envelope = {
        "parts": [
            {
                "status": "no_data",
                "variable_text": "aid to Kenya for HIV",
                "no_data": {
                    "category": "absent",
                    "reason": "qualifier_not_bound",
                    "unbound_qualifiers": [{"text": "HIV"}],
                    "flagged_match": {
                        "spec_id": "spec_health",
                        "resolved": {
                            "rendered_sentence": "Gross ODA disbursements to Kenya for health."
                        },
                    },
                },
            }
        ]
    }
    state: dict[str, Any] = {}

    parts = store_search(state, graph_envelope(envelope))
    (stored,) = (SearchReading.model_validate(row) for row in state["orchestrator:searches"])

    assert parts[0]["unbound_qualifiers"] == ["HIV"]
    assert stored.unbound_qualifiers == ("HIV",)
    assert stored.flagged_match == "Gross ODA disbursements to Kenya for health."
    assert "spec_health" not in state.get("orchestrator:specs", {})
    assert "spec_health" not in stored.model_dump_json()
    rendered = render_readings([stored], budget=10_000)
    assert "refused phrases: HIV" in rendered.text
    assert "broader unused match: Gross ODA disbursements to Kenya for health." in rendered.text
    assert rendered.spec_ids == ()


async def test_search_keeps_the_readings_of_earlier_searches_in_the_turn():
    tools, ctx = _tools(_resolver(_digest({"variable": "x", "status": "no_data"})))

    await tools["search"](ctx, [{"variable": "x"}])
    await tools["search"](ctx, [{"variable": "x"}])

    assert len(ctx.state["orchestrator:searches"]) == 2


# --- fetch ----------------------------------------------------------------


async def test_fetch_adds_its_summary_or_refusal_to_the_reading_of_its_spec_id():
    tools, ctx = _tools()
    ctx.state["orchestrator:searches"] = [
        SearchReading(text=text, status="definite", spec_id=spec_id).model_dump(mode="json")
        for text, spec_id in (("life", SPEC_LIFE), ("refused", "spec_refused"), ("aid", SPEC_AID))
    ]

    await tools["fetch"](SPEC_LIFE, ctx)
    await tools["fetch"]("spec_refused", ctx)

    life, refused, aid = (
        SearchReading.model_validate(stored) for stored in ctx.state["orchestrator:searches"]
    )
    assert life.fetch is not None and life.fetch.summary == "64 observations"
    assert refused.fetch is not None and refused.fetch.refusal_code == "over_ceiling"
    assert aid.fetch is None


async def test_fetch_of_a_nearest_series_adds_a_settled_reading_for_it():
    """A `no_data` part's nearest real series is fetched as a candidate is:
    its block is stored, so the fetch adds a `chosen` reading the planner
    may pin with no second search. The stored block is marked for a scope
    read, since Search states no scope choices on a nearest series."""
    envelope = {
        "status": "no_data",
        "parts": [
            {
                "status": "no_data",
                "variable_text": "net flows",
                "no_data": {"reason": "no_observations", "nearest_real": [SINGLE_BLOCK]},
            }
        ],
    }
    tools, ctx = _tools(_resolver(resolver_digest(envelope)))
    await tools["search"](ctx, [{"variable": "net flows"}])

    await tools["fetch"](SPEC_LIFE, ctx)

    readings = [SearchReading.model_validate(r) for r in ctx.state["orchestrator:searches"]]
    assert [(r.status, r.spec_id, r.text) for r in readings] == [
        ("no_data", None, "net flows"),
        ("chosen", SPEC_LIFE, "net flows"),
    ]
    assert ctx.state["orchestrator:specs"][SPEC_LIFE] == {
        **SINGLE_BLOCK,
        SCOPE_UNREAD_BLOCK_KEY: True,
    }


async def test_fetch_of_a_chosen_candidate_adds_a_reading_for_it():
    envelope = _recorded_envelope()
    envelope["parts"][2]["separate"] = True
    tools, ctx = _tools(_resolver(resolver_digest(envelope)))
    await tools["search"](ctx, [{"variable": "education aid"}])

    await tools["fetch"](SPEC_LIFE, ctx)
    await tools["fetch"](ROLE_OPEN_ID, ctx)
    await tools["fetch"]("spec_other", ctx)

    readings = [SearchReading.model_validate(r) for r in ctx.state["orchestrator:searches"]]
    assert [(r.status, r.spec_id) for r in readings] == [
        ("definite", ROLE_OPEN_ID),
        ("no_data", None),
        ("candidates", None),
        ("chosen", SPEC_LIFE),
    ]
    chosen = readings[-1]
    assert chosen.text == "health spending"
    assert chosen.sentence == "Life expectancy in Nigeria"
    assert [w.code for w in chosen.warnings] == [GUESSED["code"]]
    assert [d.model_dump() for d in chosen.departures] == [CLOSEST]
    assert chosen.separate is True
    assert ctx.state["orchestrator:searches"][-1]["separate"] is True
    assert chosen.fetch is not None and chosen.fetch.summary == "64 observations"
    assert readings[0].fetch is not None


# A recorded search for "climate finance": three SDG worldwide series, offered
# as candidates under `retrieval_score_weak`.
CLIMATE_ENVELOPE = json.loads(
    (Path(__file__).parent / "fixtures" / "search_climate_finance_weak.json").read_text()
)
CLIMATE_TOTAL = "spec_8380f22015251b410d800a2774893073"


@pytest.mark.parametrize(
    ("part", "lacks"),
    [
        pytest.param(
            {"variable": "climate finance"},
            "a worldwide total with no breakdown by country",
            id="no-party-asked",
        ),
        pytest.param(
            {
                "variable": "climate finance",
                "entities": [{"text": "France", "role": "from"}, {"text": "Kenya", "role": "to"}],
            },
            "a worldwide total with no breakdown by country and no donor or recipient detail",
            id="a-donor-and-a-recipient-asked",
        ),
    ],
)
async def test_a_fetched_weak_candidate_is_noted_with_what_it_covers_and_lacks(
    part: dict[str, Any], lacks: str
):
    tools, ctx = _tools(_resolver(resolver_digest(CLIMATE_ENVELOPE)))
    await tools["search"](ctx, [part])
    specs = ctx.state["orchestrator:specs"]
    searched = loose_match_notes(ctx.state["orchestrator:searches"], specs=specs, plans=[])

    await tools["fetch"](CLIMATE_TOTAL, ctx)

    # Nothing is noted until the turn uses the series.
    assert searched == []
    assert loose_match_notes(ctx.state["orchestrator:searches"], specs=specs, plans=[]) == [
        'The closest series to "climate finance" is a loose match: Total climate-specific '
        f"financial support provided worldwide, 2011 to 2022 (US dollars, SDG Global "
        f"Database), {lacks}."
    ]


@pytest.mark.parametrize(
    ("stored", "earlier"),
    [
        ({"orchestrator:specs": {SPEC_AID: FAMILY_BLOCK, SPEC_LIFE: SINGLE_BLOCK}}, {}),
        ({}, {SPEC_AID: FAMILY_BLOCK, SPEC_LIFE: SINGLE_BLOCK}),
        (
            {"orchestrator:specs": {SPEC_AID: FAMILY_BLOCK}},
            {SPEC_AID: SINGLE_BLOCK, SPEC_LIFE: SINGLE_BLOCK},
        ),
    ],
    ids=["this_turns_blocks", "an_earlier_turns_blocks", "this_turns_block_wins"],
)
async def test_fetch_reads_a_family_as_its_total_and_a_single_indicator_as_is(
    stored: dict[str, Any], earlier: dict[str, Any]
):
    """An earlier turn's block is read through the conversation
    (`current_earlier_blocks`), not from the turn's session state."""
    executor = FakeExecutor()
    tools, ctx = _tools(executor=executor)
    ctx.state.update(stored)
    current_earlier_blocks.set(lambda: earlier.get)

    aid = await tools["fetch"](SPEC_AID, ctx)
    life = await tools["fetch"](SPEC_LIFE, ctx)
    unknown = await tools["fetch"](
        "spec_other", ctx, scope={"window": {"kind": "range", "start_year": 2015, "end_year": 2020}}
    )

    assert [args for tool, args in executor.calls if tool == "get_data"] == [
        {"spec_id": SPEC_AID, "stat_vars": "sum"},
        {"spec_id": SPEC_LIFE},
        {
            "spec_id": "spec_other",
            "scope": {"window": {"kind": "range", "start_year": 2015, "end_year": 2020}},
        },
    ]
    assert aid["frames"] == [{"frame": frame_id_for(REF), "view": VIEW}]
    assert life["summary"] == "64 observations"
    assert unknown["frames"][0]["frame"] == frame_id_for(REF)
    # The frame keeps the arguments of the fetch that last registered it.
    assert ctx.state[ORCHESTRATOR_FRAMES_KEY] == {
        frame_id_for(REF): {
            "ref": REF,
            "view": VIEW,
            "fetch_args": {
                "spec_id": "spec_other",
                "scope": {"window": {"kind": "range", "start_year": 2015, "end_year": 2020}},
            },
        }
    }


async def test_fetch_keeps_the_reading_a_plan_step_used_for_its_spec():
    executor = FakeExecutor()
    tools, ctx = _tools(executor=executor)
    ctx.state["orchestrator:readings"] = {SPEC_LIFE: "sum"}

    await tools["fetch"](SPEC_LIFE, ctx)

    assert [args for tool, args in executor.calls if tool == "get_data"] == [
        {"spec_id": SPEC_LIFE, "stat_vars": "sum"}
    ]


@pytest.mark.parametrize(
    ("spec_id", "refusal"),
    [
        ("spec_refused", "too big"),
        # A refusal data-mcp sent without a message still reads as one.
        ("spec_unexplained", "get_data refused this fetch and gave no reason."),
    ],
)
async def test_fetch_returns_the_refusal_when_the_data_cannot_be_retrieved(spec_id, refusal):
    tools, ctx = _tools()

    found = await tools["fetch"](spec_id, ctx)

    assert found == {"spec_id": spec_id, "refusal": refusal, "code": "over_ceiling"}


async def test_fetch_of_data_refused_for_a_missing_capability_is_refused_again_without_a_call():
    executor = FakeExecutor()
    tools, ctx = _tools(executor=executor)
    breakdown = {"code_system": "crsPurpose", "level": 0}

    first = await tools["fetch"](SPEC_LIFE, ctx, breakdown=breakdown)
    again = await tools["fetch"](SPEC_LIFE, ctx)
    other = await tools["fetch"](SPEC_AID, ctx)

    assert first["code"] == again["code"] == ToolErrorCode.CAPABILITY_UNAVAILABLE.value
    assert "frames" not in again
    assert [args["spec_id"] for tool, args in executor.calls if tool == "get_data"] == [
        SPEC_LIFE,
        SPEC_AID,
    ]
    assert other["frames"]


async def test_fetch_of_a_spec_a_plan_step_was_refused_for_a_missing_capability_makes_no_call():
    executor = FakeExecutor()
    tools, ctx = _tools(executor=executor)
    ctx.state[ORCHESTRATOR_UNAVAILABLE_KEY] = {SPEC_LIFE: "The 'breakdown' option isn't live."}

    found = await tools["fetch"](SPEC_LIFE, ctx)

    assert found["code"] == ToolErrorCode.CAPABILITY_UNAVAILABLE.value
    assert executor.calls == []
    assert not ctx.state.get(ORCHESTRATOR_CALLS_KEY)


class FailingGetDataExecutor(FakeExecutor):
    """An executor whose `get_data` call raises `error`, as a dropped stream does."""

    def __init__(self, error: Exception) -> None:
        super().__init__()
        self.error = error

    async def __call__(self, *, tool: str, args: dict[str, Any], on_progress: Any = None):
        if tool == "get_data":
            self.calls.append((tool, args))
            raise self.error
        return await super().__call__(tool=tool, args=args, on_progress=on_progress)


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (
            MCPError.from_error_data(
                ErrorData(code=CONNECTION_CLOSED, message="SSE stream ended without a response")
            ),
            "transient_unavailable",
        ),
        (httpx2.ConnectError("connection refused"), "transient_unavailable"),
        # A deadline overrun is no transport failure: the same call runs as long again.
        (
            MCPError.from_error_data(
                ErrorData(code=REQUEST_TIMEOUT, message="get_data ran past its deadline")
            ),
            "deadline_exceeded",
        ),
    ],
    ids=["connection-closed", "connect-error", "request-timeout"],
)
async def test_fetch_returns_a_refusal_when_get_data_does_not_complete(error: Exception, code: str):
    tools, ctx = _tools(executor=FailingGetDataExecutor(error))

    found = await tools["fetch"](SPEC_LIFE, ctx)

    assert found["spec_id"] == SPEC_LIFE
    assert found["code"] == code
    assert "frames" not in found


class SurfaceExecutor(FakeExecutor):
    """An executor whose `get_data` call goes to `surface`, as `McpExecutor`'s does."""

    def __init__(self, surface: Any) -> None:
        super().__init__()
        self.surface = surface

    async def __call__(self, *, tool: str, args: dict[str, Any], on_progress: Any = None):
        if tool == "get_data":
            await self.surface.call_tool(op=tool, arguments=args)
        return await super().__call__(tool=tool, args=args, on_progress=on_progress)


class UncoveredServerSurface:
    """A surface that covers no server, whose failure no retry changes."""

    async def call_tool(self, *, op: str, arguments: Any, on_progress: Any = None):
        raise ToolSurfaceUnavailableError("no server named 'data-mcp' is covered", retryable=False)


@pytest.mark.parametrize(
    ("surface", "code"),
    [
        (unreachable_surface(), "transient_unavailable"),
        (UncoveredServerSurface(), "tool_not_configured"),
    ],
    ids=["server-down", "server-not-covered"],
)
async def test_fetch_answers_a_surface_failure_by_whether_a_retry_can_help(surface: Any, code: str):
    tools, ctx = _tools(executor=SurfaceExecutor(surface))

    found = await tools["fetch"](SPEC_LIFE, ctx)

    assert (found["spec_id"], found["code"]) == (SPEC_LIFE, code)
    assert "frames" not in found


@pytest.mark.parametrize(
    "surface",
    [unreachable_surface(), UncoveredServerSurface()],
    ids=["server-down", "server-not-covered"],
)
async def test_the_kind_read_of_a_frame_names_nothing_when_the_surface_fails(surface: Any):
    served = await orchestrator_tools._served_pairs(
        SurfaceExecutor(surface), {"spec_id": SPEC_LIFE, "place_types": True}
    )

    assert served is None


def _role_open_block(spec_id: str, **identity: Any) -> dict[str, Any]:
    """The recorded education-aid block under `spec_id`, its identity members replaced."""
    block = copy.deepcopy(ROLE_OPEN_SPEC)
    block["spec_id"] = spec_id
    block["definition"]["identity"].update(identity)
    return block


GHANA = {"entities": {"destination": ["country/GHA"]}}
WINDOW_2023 = {"kind": "range", "start_year": 2023, "end_year": 2023}


@pytest.mark.parametrize(
    ("second", "scope", "calls"),
    [
        # The identities differ only in the window the scope replaces.
        ({"requested_window": {"kind": "latest"}}, {"window": WINDOW_2023}, 1),
        # The identities differ in the entities no scope replaces.
        (GHANA, {"window": WINDOW_2023}, 2),
        # The scope replaces the entities the identities differ in.
        (GHANA, {"entities": {"destination": ["Kenya"]}}, 1),
        # A scope on the other side leaves the second's open origin open.
        ({"open_roles": ["origin"]}, {"entities": {"destination": ["Kenya"]}}, 2),
        # A scope on the open side, in a caller's word for it, is not read as
        # closing the second's open origin, so the two requests key apart.
        ({"open_roles": ["origin"]}, {"entities": {"donor": ["France"]}}, 2),
    ],
)
async def test_fetch_of_the_same_data_twice_in_a_turn_retrieves_it_once(
    second: dict[str, Any], scope: dict[str, Any], calls: int
):
    executor = FakeExecutor()
    tools, ctx = _tools(executor=executor)
    ctx.state["orchestrator:specs"] = {
        SPEC_AID: _role_open_block(SPEC_AID),
        SPEC_LIFE: _role_open_block(SPEC_LIFE, **second),
    }

    first = await tools["fetch"](SPEC_AID, ctx, scope=scope)
    again = await tools["fetch"](SPEC_LIFE, ctx, scope=scope)

    assert len([tool for tool, _ in executor.calls if tool == "get_data"]) == calls
    assert again["frames"] == first["frames"]
    assert again.get("same_data_as") == (SPEC_AID if calls == 1 else None)


class _ServedExecutor(FakeExecutor):
    """Answers every `get_data` with how its frame was served: the example
    part's identity with its regional bucket left out."""

    def __init__(self) -> None:
        super().__init__()
        self.served = served_facts(_manifest(_served_identity(residuals=False)))

    async def __call__(self, *, tool: str, args: dict[str, Any], on_progress: Any = None):
        outcome = await super().__call__(tool=tool, args=args, on_progress=on_progress)
        if tool == "get_data":
            outcome["served"] = self.served
        return outcome


async def test_fetch_keeps_how_its_data_was_served_on_the_readings_and_from_the_turns_cache():
    """A fetch keeps the served record on its spec_id's reading, and a fetch
    of the same data again keeps the cached one, though `get_data` runs once
    and the model reads none of it."""
    executor = _ServedExecutor()
    tools, ctx = _tools(executor=executor)
    ctx.state["orchestrator:specs"] = {
        SPEC_AID: _role_open_block(SPEC_AID),
        SPEC_LIFE: _role_open_block(SPEC_LIFE, requested_window={"kind": "latest"}),
    }
    ctx.state["orchestrator:searches"] = [
        SearchReading.from_part({**_example_part(), "spec_id": spec_id}).model_dump(mode="json")
        for spec_id in (SPEC_AID, SPEC_LIFE)
    ]

    first = await tools["fetch"](SPEC_AID, ctx, scope={"window": WINDOW_2023})
    again = await tools["fetch"](SPEC_LIFE, ctx, scope={"window": WINDOW_2023})

    readings = [SearchReading.model_validate(r) for r in ctx.state["orchestrator:searches"]]
    assert len([tool for tool, _ in executor.calls if tool == "get_data"]) == 1
    assert [
        r.fetch.served.residuals("destination") for r in readings if r.fetch and r.fetch.served
    ] == [
        frozenset(),
        frozenset(),
    ]
    assert "served" not in first and "served" not in again
    assert basis_line(ctx.state["orchestrator:searches"], specs={}, plans=[]) == (
        "Counted as: health (CRS 120) and population and reproductive health (CRS 130) · "
        "Africa's countries only · "
        "gross disbursements, current USD."
    )


_WINDOW_TO_2025 = {"kind": "range", "start_year": 2023, "end_year": 2025}
_CRS_2025 = {"kind": "partial", "source": "dfo/crs", "start_year": 2025, "end_year": 2025}
_IDS_2026 = {"kind": "projected", "source": "dfo/ids", "start_year": 2026, "end_year": 2030}


def _held_block(*held_back: dict[str, Any], **identity: Any) -> dict[str, Any]:
    """The education-aid block under `SPEC_AID`, its coverage stating `held_back`."""
    block = _role_open_block(SPEC_AID, **identity)
    block["resolved"]["coverage"] = {
        **block["resolved"].get("coverage", {}),
        "held_back": list(held_back),
    }
    return block


@pytest.mark.parametrize(
    ("searched", "scope", "named_years", "projection", "sent_window"),
    [
        pytest.param(
            {**_WINDOW_TO_2025, "include": ["partial"]},
            None,
            (),
            False,
            _WINDOW_TO_2025,
            id="a-search-time-opting-in-unnamed",
        ),
        pytest.param(
            {"kind": "latest"},
            {
                "window": {
                    "kind": "range",
                    "start_year": 2023,
                    "end_year": 2027,
                    "include": ["partial", "projected"],
                }
            },
            (2025,),
            False,
            {"kind": "range", "start_year": 2023, "end_year": 2027, "include": ["partial"]},
            id="a-model-window-keeping-only-the-named-class",
        ),
        pytest.param(
            {"kind": "latest", "include": ["projected"]},
            None,
            (),
            True,
            {"kind": "latest"},
            id="a-latest-window-asking-for-projections",
        ),
    ],
)
async def test_fetch_drops_an_include_the_users_words_do_not_license(
    searched: dict[str, Any],
    scope: dict[str, Any] | None,
    named_years: tuple[int, ...],
    projection: bool,
    sent_window: dict[str, Any],
) -> None:
    """On the fetch path, the window serving 2025 came from the model's
    search time or its own scope, and the user's words do not name the year, so
    the fetch reads the window without that class and says so. A window that is
    not a range with both ends keeps no `include`, licensed or not."""
    executor = FakeExecutor()
    tools, ctx = _tools(executor=executor)
    ctx.state["orchestrator:specs"] = {
        SPEC_AID: _held_block({**_CRS_2025, "served": True}, _IDS_2026, requested_window=searched)
    }
    words = "How much health aid went to Africa?"
    ctx.state[STATED_SCOPE_STATE_KEY] = StatedScopeRecord(
        words=words,
        readings={words: TextReading(named_years=named_years, projection=projection)},
    ).model_dump(mode="json")
    token = current_user_message.set(words)
    try:
        found = await tools["fetch"](SPEC_AID, ctx, scope=scope)
    finally:
        current_user_message.reset(token)

    (sent,) = [args for tool, args in executor.calls if tool == "get_data"]
    assert sent["scope"]["window"] == sent_window
    assert "window_note" in found


_BOTH_TO_2027 = {
    "kind": "range",
    "start_year": 2023,
    "end_year": 2027,
    "include": ["partial", "projected"],
}


@pytest.mark.parametrize(
    ("words", "named_years", "projection", "held_back", "window", "kept", "noted", "held"),
    [
        pytest.param(
            "Kenya's health aid in 2025",
            (2025,),
            False,
            [_CRS_2025, _IDS_2026],
            _BOTH_TO_2027,
            ["partial"],
            True,
            Licence(),
            id="the-year-named",
        ),
        pytest.param(
            "Kenya's health aid and what is projected",
            (),
            True,
            [_CRS_2025, _IDS_2026],
            _BOTH_TO_2027,
            ["partial", "projected"],
            False,
            Licence(),
            id="projections-asked-through-the-partial-year",
        ),
        pytest.param(
            "Kenya's health aid in 2025",
            (2025,),
            False,
            [],
            {"kind": "range", "start_year": 2020, "end_year": 2025, "include": ["partial"]},
            [],
            False,
            Licence(),
            id="a-named-year-the-search-showed-holds-nothing",
        ),
        pytest.param(
            None,
            (),
            False,
            [_CRS_2025, _IDS_2026],
            _BOTH_TO_2027,
            ["partial", "projected"],
            False,
            Licence(projection=True),
            id="a-chip-turn-reads-the-held-licence",
        ),
        pytest.param(
            None,
            (),
            False,
            [_CRS_2025, _IDS_2026],
            _BOTH_TO_2027,
            [],
            True,
            Licence(),
            id="a-chip-turn-holding-no-licence",
        ),
        pytest.param(
            "and for Uganda?",
            (),
            False,
            [_CRS_2025, _IDS_2026],
            _BOTH_TO_2027,
            ["partial", "projected"],
            False,
            Licence(named=(2020, 2030), projection=True),
            id="a-typed-follow-up-naming-none-carries-the-licence",
        ),
        pytest.param(
            "Kenya's health aid since 2015",
            (2015,),
            False,
            [_CRS_2025],
            {"kind": "range", "start_year": 2015, "end_year": 2025, "include": ["partial"]},
            [],
            True,
            Licence(),
            id="one-named-year-licenses-no-partial-year-after-it",
        ),
        pytest.param(
            "Kenya's health aid 2015 to 2025",
            (2015, 2025),
            False,
            [_CRS_2025],
            {"kind": "range", "start_year": 2015, "end_year": 2025, "include": ["partial"]},
            ["partial"],
            False,
            Licence(),
            id="a-partial-year-between-the-named-ones",
        ),
    ],
)
async def test_fetch_keeps_an_include_the_users_words_license(
    words: str | None,
    named_years: tuple[int, ...],
    projection: bool,
    held_back: list[dict[str, Any]],
    window: dict[str, Any],
    kept: list[str],
    noted: bool,
    held: Licence,
) -> None:
    """The conversation's licence, `held` from earlier turns and set by the
    turn's words read through the stated-scope reader, licenses what they name
    or the projections they ask for. A licensed class stays where the block
    states a run of it the read reaches, and is dropped with no note where the
    read reaches none. A turn with no words of
    the user's, such as a count chip re-fetching a stored reading, reads the held
    licence, and a typed turn naming no year carries it."""
    executor = FakeExecutor()

    async def reader(texts: Sequence[str]) -> list[TextReading]:
        return [TextReading(named_years=named_years, projection=projection) for _ in texts]

    tools, ctx = _tools(executor=executor, stated_scope=reader)
    ctx.state[LICENCE_STATE_KEY] = LicenceRecord(
        named_years=held.named, projection=held.projection
    ).model_dump(mode="json")
    ctx.state["orchestrator:specs"] = {SPEC_AID: _held_block(*held_back, requested_window=window)}
    token = current_user_message.set(words)
    try:
        found = await tools["fetch"](SPEC_AID, ctx)
    finally:
        current_user_message.reset(token)

    (sent,) = [args for tool, args in executor.calls if tool == "get_data"]
    sent_window = (sent.get("scope") or {}).get("window", window)
    expected = {key: value for key, value in window.items() if key != "include"}
    assert sent_window == ({**expected, "include": kept} if kept else expected)
    # Only a class the words do not license is noted. One that cannot change the
    # read is dropped quietly.
    assert ("window_note" in found) is noted


@pytest.mark.parametrize("on_record", [True, False], ids=["block-on-record", "no-block"])
async def test_fetch_with_no_reader_drops_a_model_written_include(on_record: bool) -> None:
    """With no stated-scope reader, a typed turn's words are not read, so they
    license nothing. The model's `include` is dropped and the result says so,
    whether or not a block on record states the runs the read reaches."""
    executor = FakeExecutor()
    tools, ctx = _tools(executor=executor)
    if on_record:
        ctx.state["orchestrator:specs"] = {
            SPEC_AID: _held_block(_CRS_2025, _IDS_2026, requested_window={"kind": "latest"})
        }
    token = current_user_message.set("Kenya ODA 2015 to 2025")
    try:
        found = await tools["fetch"](SPEC_AID, ctx, scope={"window": _BOTH_TO_2027})
    finally:
        current_user_message.reset(token)

    (sent,) = [args for tool, args in executor.calls if tool == "get_data"]
    assert sent["scope"]["window"] == {"kind": "range", "start_year": 2023, "end_year": 2027}
    assert "window_note" in found


async def test_a_typed_follow_up_keeps_the_licence_an_earlier_turn_set() -> None:
    """Turn 1 asks for projections and is served them. Turn 2, "and for Uganda?",
    names no year and asks nothing of the future, so it carries turn 1's licence
    and its fetch keeps the same `include`, with no note."""
    readings = {
        "Kenya debt service 2023 to 2027 including projections": TextReading(
            named_years=(2023, 2027), projection=True
        ),
        "and for Uganda?": TextReading(),
    }

    async def reader(texts: Sequence[str]) -> list[TextReading]:
        return [readings[text] for text in texts]

    executor = FakeExecutor()
    tools, ctx = _tools(executor=executor, stated_scope=reader)
    held = {"held_back": [_CRS_2025, _IDS_2026]}
    ctx.state["orchestrator:specs"] = {
        spec_id: {
            **(block := _role_open_block(spec_id, requested_window={"kind": "latest"})),
            "resolved": {
                **block["resolved"],
                "coverage": {**block["resolved"].get("coverage", {}), **held},
            },
        }
        for spec_id in (SPEC_AID, SPEC_LIFE)
    }
    found = []
    for (words, _), spec_id in zip(readings.items(), (SPEC_AID, SPEC_LIFE), strict=True):
        token = current_user_message.set(words)
        try:
            found.append(await tools["fetch"](spec_id, ctx, scope={"window": _BOTH_TO_2027}))
        finally:
            current_user_message.reset(token)

    # Turn 2 asks for the same data over the same window, so turn 1's read
    # answers it, where a window without `include` would be read again.
    sent = [args["scope"]["window"] for tool, args in executor.calls if tool == "get_data"]
    assert sent == [_BOTH_TO_2027]
    assert found[1]["same_data_as"] == SPEC_AID
    assert ["window_note" in result for result in found] == [False, False]


async def test_a_reader_fault_licenses_nothing_for_the_fetch_and_is_raised_to_the_planner() -> None:
    """A reader that answers no reading for the turn's words is a fault past
    Search's contract. The fetch logs it and reads without `include`, so the
    turn continues. A reader fault records nothing for the words, so the
    planner's read in the same turn reads them again and raises it."""

    async def reader(texts: Sequence[str]) -> list[TextReading]:
        return []

    executor = FakeExecutor()
    tools, ctx = _tools(executor=executor, stated_scope=reader)
    ctx.state[LICENCE_STATE_KEY] = LicenceRecord(projection=True).model_dump(mode="json")
    ctx.state["orchestrator:specs"] = {
        SPEC_AID: _held_block(_CRS_2025, _IDS_2026, requested_window={"kind": "latest"})
    }
    token = current_user_message.set("Kenya debt service 2023 to 2027 with projections")
    try:
        found = await tools["fetch"](SPEC_AID, ctx, scope={"window": _BOTH_TO_2027})
        with pytest.raises(ValueError):
            await read_stated_scope(ctx.state, reader)
    finally:
        current_user_message.reset(token)

    (sent,) = [args for tool, args in executor.calls if tool == "get_data"]
    assert sent["scope"]["window"] == {"kind": "range", "start_year": 2023, "end_year": 2027}
    assert "window_note" in found


class _ManifestSurface:
    """Answers `retrieval_manifest` with `manifest` for every frame, as the
    Studio surface recorder answers it for a frame `get_data` minted."""

    def __init__(self, manifest: dict[str, Any]) -> None:
        self.manifest = manifest

    def retrieval_manifest(self, *, frame_ref: Mapping[str, str | None]) -> dict[str, Any] | None:
        return self.manifest


async def test_fetch_states_the_held_lines_of_the_manifest_it_read() -> None:
    """A fetch with no search this turn reads a window ending in 2024 that left
    the partly reported 2025 out: its result says 2025 is held and left out, in
    the line the get_data digest gives, with no `include` hint, and the same
    fetch again answers the same line. A projected run the window does not
    reach is not named."""
    manifest = {
        "definition": {"spec_id": SPEC_AID},
        "coverage": {
            "window": {"start_year": 2015, "end_year": 2024},
            "held_back": [_CRS_2025, {**_IDS_2026, "start_year": 2027}],
        },
    }
    executor = FakeExecutor()
    tools, ctx = _tools(executor=executor, surface=_ManifestSurface(manifest))
    ctx.state["orchestrator:specs"] = {
        SPEC_AID: _held_block(_CRS_2025, requested_window={"kind": "latest"})
    }

    found = await tools["fetch"](SPEC_AID, ctx)
    again = await tools["fetch"](SPEC_AID, ctx)

    assert found["held"] == ["held: 2025 partial, left out"]
    assert again["held"] == found["held"]
    assert len([tool for tool, _ in executor.calls if tool == "get_data"]) == 1


async def test_fetch_of_a_block_with_a_null_identity_reads_with_no_window() -> None:
    executor = FakeExecutor()
    tools, ctx = _tools(executor=executor)
    block = _role_open_block(SPEC_AID)
    block["definition"]["identity"] = None
    ctx.state["orchestrator:specs"] = {SPEC_AID: block}

    found = await tools["fetch"](SPEC_AID, ctx)

    assert "window_note" not in found
    assert [args["spec_id"] for tool, args in executor.calls if tool == "get_data"] == [SPEC_AID]


async def test_a_failed_read_of_the_turns_words_is_retried_once_and_licenses_nothing() -> None:
    """Search's stated-scope route keeps failing. The turn's words are read, and
    read again once by the next fetch, since a 503 can pass. Every later read of
    the turn, the planner's included, answers the same refusal. The turn licenses
    nothing, so each fetch reads without `include`, and the conversation's licence
    stays for later turns."""
    reads: list[Sequence[str]] = []

    async def reader(texts: Sequence[str]) -> list[TextReading]:
        reads.append(texts)
        raise LiveApisError(status=503, code=None, retryable=True)

    executor = FakeExecutor()
    tools, ctx = _tools(executor=executor, stated_scope=reader)
    held = LicenceRecord(named_years=(2023, 2027), projection=True).model_dump(mode="json")
    ctx.state[LICENCE_STATE_KEY] = held
    ctx.state["orchestrator:specs"] = {
        SPEC_AID: _held_block(_CRS_2025, _IDS_2026, requested_window={"kind": "latest"})
    }
    windows = [
        {"kind": "range", "start_year": start, "end_year": 2027, "include": ["projected"]}
        for start in (2021, 2022, 2023)
    ]
    token = current_user_message.set("Kenya debt service 2023 to 2027 with projections")
    try:
        found = [await tools["fetch"](SPEC_AID, ctx, scope={"window": w}) for w in windows]
        refusal = await read_stated_scope(ctx.state, reader)
    finally:
        current_user_message.reset(token)

    assert len(reads) == 2
    sent = [args["scope"]["window"] for tool, args in executor.calls if tool == "get_data"]
    assert sent == [{k: v for k, v in w.items() if k != "include"} for w in windows]
    assert all("window_note" in result for result in found)
    assert refusal is not None
    assert refusal["code"] == ProblemCode.STATED_SCOPE_UNAVAILABLE.value
    assert ctx.state[LICENCE_STATE_KEY] == held


class _NotedExecutor(FakeExecutor):
    """Answers every `get_data` with `note` as its period note, or with none."""

    def __init__(self, note: str | None) -> None:
        super().__init__()
        self.note = note

    async def __call__(self, *, tool: str, args: dict[str, Any], on_progress: Any = None):
        outcome = await super().__call__(tool=tool, args=args, on_progress=on_progress)
        if tool == "get_data" and self.note:
            outcome["period_note"] = self.note
        return outcome


@pytest.mark.parametrize("searched", [True, False], ids=["after_a_search", "no_search_reading"])
async def test_fetch_states_the_period_note_its_data_carries(searched: bool):
    """The note travels with the retrieved data, so a fetch of a spec_id no
    search read this turn states it as a fetch after a search does, and so
    does the same fetch again from the turn's cache."""
    tools, ctx = _tools(
        _resolver(resolver_digest(_recorded_envelope())), executor=_NotedExecutor("2025 has 9")
    )
    if searched:
        await tools["search"](ctx, [{"variable": "education aid"}])
    assert bool(ctx.state.get("orchestrator:searches")) is searched

    found = await tools["fetch"](ROLE_OPEN_ID if searched else SPEC_LIFE, ctx)
    again = await tools["fetch"](ROLE_OPEN_ID if searched else SPEC_LIFE, ctx)

    assert found["period_note"] == "2025 has 9"
    assert found["summary"] == "64 observations"
    assert again["same_data_as"] == found["spec_id"]
    assert again["period_note"] == "2025 has 9"


async def test_fetch_of_data_with_nothing_to_note_has_no_period_note():
    tools, ctx = _tools(executor=_NotedExecutor(None))

    found = await tools["fetch"](SPEC_LIFE, ctx)
    again = await tools["fetch"](SPEC_LIFE, ctx)

    assert "period_note" not in found
    assert "period_note" not in again


async def test_fetch_of_one_spec_with_other_arguments_retrieves_again():
    executor = FakeExecutor()
    tools, ctx = _tools(executor=executor)

    await tools["fetch"](SPEC_LIFE, ctx)
    again = await tools["fetch"](SPEC_LIFE, ctx)
    await tools["fetch"](SPEC_LIFE, ctx, scope={"window": WINDOW_2023})
    await tools["fetch"]("spec_other", ctx)

    assert [args["spec_id"] for tool, args in executor.calls if tool == "get_data"] == [
        SPEC_LIFE,
        SPEC_LIFE,
        "spec_other",
    ]
    assert again["same_data_as"] == SPEC_LIFE


async def test_fetch_leaves_a_breakdown_beside_a_sum_for_get_data_to_judge():
    executor = FakeExecutor()
    tools, ctx = _tools(executor=executor)
    breakdown = {"code_system": "crsPurpose", "level": 0}

    await tools["fetch"](SPEC_AID, ctx, stat_vars="sum", breakdown=breakdown)

    (sent,) = [args for tool, args in executor.calls if tool == "get_data"]
    assert (sent["stat_vars"], sent["breakdown"]) == ("sum", breakdown)


@pytest.mark.parametrize(
    ("stated", "sent"),
    [
        # A stated reading wins over the family rule's total.
        ({"stat_vars": "separate"}, {"stat_vars": "separate"}),
        # A breakdown reads the family separately.
        (
            {"breakdown": {"code_system": "crsPurpose", "level": 0}},
            {"stat_vars": "separate", "breakdown": {"code_system": "crsPurpose", "level": 0}},
        ),
    ],
)
async def test_fetch_forwards_a_stated_reading_and_a_breakdown(
    stated: dict[str, Any], sent: dict[str, Any]
):
    executor = FakeExecutor()
    tools, ctx = _tools(executor=executor)
    ctx.state["orchestrator:specs"] = {SPEC_AID: FAMILY_BLOCK}

    await tools["fetch"](SPEC_AID, ctx, **stated)

    assert [args for tool, args in executor.calls if tool == "get_data"] == [
        {"spec_id": SPEC_AID, **sent}
    ]


async def test_the_download_surface_fetches_once_and_never_plans():
    tools, ctx = _tools(surface_name="download")

    assert "frames" in await tools["fetch"](SPEC_LIFE, ctx)
    assert "limit" in (await tools["fetch"](SPEC_LIFE, ctx))["error"]
    assert (
        "limit"
        in tools["plan"]("Kenya's aid as a share of GDP", ["Kenya's aid as a share of GDP"], ctx)[
            "error"
        ]
    )
    assert pending_action(ctx.state) is None


# --- make_charts ----------------------------------------------------------


async def test_make_charts_draws_several_charts_in_one_call():
    executor = FakeExecutor()
    tools, ctx = _tools(executor=executor)
    await tools["fetch"](SPEC_LIFE, ctx)
    frame = frame_id_for(REF)
    select = json.dumps({"observationAbout": "country/NGA"})

    drawn = await tools["make_charts"](
        [
            {"frame": frame, "type": "line_chart", "title": "Over time", "select_json": select},
            {"frame": frame, "type": "stat_card", "title": "Latest", "select_json": select},
        ],
        ctx,
    )

    writes = [args["intent"] for tool, args in executor.calls if tool == "write_component"]
    assert [w["type"] for w in writes] == ["line_chart", "stat_card"]
    assert all(w["frame_ref"] == REF for w in writes)
    assert len(executor.landed) == 2
    assert all("reply_figures" in chart for chart in drawn["charts"])


@pytest.mark.parametrize(
    ("steps", "named"),
    [(["life"], PlanStepRef("rev_1", "life")), (["life", "life_again"], None)],
    ids=["one", "two"],
)
async def test_a_card_names_the_plan_step_its_frame_was_last_registered_from(
    steps: list[str], named: PlanStepRef | None
):
    """A frame one plan step gave hands that step to the card drawn on it, and
    a frame two steps gave hands neither, since the card draws both. The same
    fetch made again hands the frame out from no step, so a card drawn on it
    after that names none."""
    executor = FakeExecutor()
    tools, ctx = _tools(executor=executor)
    await tools["fetch"](SPEC_LIFE, ctx)
    hand_back = HandBack(executor)
    for step in steps:
        await hand_back.describe(
            REF, tool="get_data", store_ref=None, plan_step=PlanStepRef("rev_1", step)
        )
    hand_back.listing(ctx.state, None)
    frame = frame_id_for(REF)
    select = json.dumps({"observationAbout": "country/NGA"})

    await tools["make_charts"](
        [{"frame": frame, "type": "line_chart", "title": "Over time", "select_json": select}],
        ctx,
    )
    await tools["fetch"](SPEC_LIFE, ctx)
    await tools["make_charts"](
        [{"frame": frame, "type": "stat_card", "title": "Latest", "select_json": select}],
        ctx,
    )

    assert executor.landed_steps == [named, None]
    # The second fetch read nothing again and gave back the frames of the first.
    assert [tool for tool, _ in executor.calls].count("get_data") == 1


def _figures(card: dict[str, Any]) -> list[tuple[Any, ...]]:
    """Each of a drawn card's reply figures as (series, value, period), and its mark."""
    return [
        (one["series"], one["value"], one["period"], *filter(None, [one.get("mark")]))
        for one in card["reply_figures"]
    ]


@pytest.mark.parametrize(
    ("asked", "figures"),
    [
        ({}, [("NGA", 54.5, "2024")]),
        ({"state_span": True}, [("NGA", 47.2, "2000"), ("NGA", 54.5, "2024")]),
        (
            {"state_values_for": ["country/NGA"], "state_period": "2010"},
            [("NGA", 50.9, "2010"), ("NGA", 54.5, "2024")],
        ),
    ],
)
async def test_make_charts_returns_what_a_card_holds_and_the_figures_a_reply_may_state(
    asked: dict[str, Any], figures: list[tuple[Any, ...]]
) -> None:
    """A drawn card's entry holds its cover and its figures, read from the
    drawn payload, and none of the platform's per-series summary."""
    tools, ctx = _tools()
    await tools["fetch"](SPEC_LIFE, ctx)

    drawn = await tools["make_charts"]([_one_chart(frame_id_for(REF))[0] | asked], ctx)

    (card,) = drawn["charts"]
    assert set(card) == {"title", "holds", "reply_figures"}
    assert (card["holds"]["series_count"], card["holds"]["series"]) == (1, ["NGA"])
    assert (card["holds"]["first_period"], card["holds"]["last_period"]) == ("2000", "2024")
    assert _figures(card) == figures


async def test_a_card_whose_figures_cannot_be_read_keeps_its_entry_and_the_charts_after_it(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Building a card's figures runs after the card is on the canvas, so a
    failure there costs that card's figures alone."""
    read = orchestrator_tools.card_result

    def unreadable_once(series: Any, **asked: Any) -> dict[str, Any]:
        monkeypatch.setattr(orchestrator_tools, "card_result", read)
        raise TypeError("'<' not supported between instances of 'NoneType' and 'int'")

    monkeypatch.setattr(orchestrator_tools, "card_result", unreadable_once)
    executor = FakeExecutor()
    tools, ctx = _tools(executor=executor)
    await tools["fetch"](SPEC_LIFE, ctx)
    chart = _one_chart(frame_id_for(REF))[0]

    with caplog.at_level(logging.ERROR, logger=orchestrator_tools.__name__):
        drawn = await tools["make_charts"](
            [chart | {"title": "Unread"}, chart | {"type": "table"}], ctx
        )

    unread, after = drawn["charts"]
    assert (unread["title"], unread["reply_figures"]) == ("Unread", [])
    assert _stated(unread) == (HarnessCode.FIGURES_UNREAD, "do_not_retry")
    assert "error" not in unread
    assert _figures(after) == [("NGA", 54.5, "2024")]
    assert len(executor.landed) == 2
    assert ctx.state["orchestrator:calls"]["make_charts"] == 1
    assert ["Unread" in record.getMessage() for record in caplog.records] == [True]


@pytest.mark.parametrize("removed_first", [True, False])
async def test_a_redraw_of_a_series_on_the_canvas_as_the_turn_began_states_no_figure(
    removed_first: bool,
) -> None:
    """The canvas is read as the turn begins, so taking the old card off
    before the redraw still leaves its series a redrawn one. Naming the
    series gives its value all the same, and the next turn reads the canvas
    afresh."""
    executor = FakeExecutor()
    state = ConversationState(conversation_id="c1")
    land_component(state, executor.written)
    tools, ctx = _tools(
        executor=executor,
        canvas_series=state.canvas_series_ids,
        remove_cards=_remove_callable(state),
    )
    await tools["fetch"](SPEC_LIFE, ctx)
    chart = _one_chart(frame_id_for(REF))[0]

    if removed_first:
        assert (await tools["remove_cards"](ctx, all_cards=True))["removed"]
    redrawn = await tools["make_charts"]([chart], ctx)
    named = await tools["make_charts"]([chart | {"state_values_for": ["country/NGA"]}], ctx)
    ctx.turn_id = "turn-2"
    next_turn = await tools["make_charts"]([chart], ctx)

    assert _figures(redrawn["charts"][0]) == []
    assert _figures(named["charts"][0]) == [("NGA", 54.5, "2024")]
    assert _figures(next_turn["charts"][0]) == ([("NGA", 54.5, "2024")] if removed_first else [])


_PEACE = "civilian peace-building, conflict prevention and resolution"


@pytest.mark.parametrize("named", [_PEACE, "CRSPurposeCode15220"])
async def test_a_table_of_breakdown_codes_names_its_series_by_their_labels(
    monkeypatch: pytest.MonkeyPatch, named: str
) -> None:
    """A table whose `stat_var_crsPurpose` cells hold a code dcid and a label
    names the code's series by its label with the dcid after it, read from the
    graph for the dcid alone, and the label cell's by the label. A name the
    model gives as the label or as the dcid finds the code's series with no
    read of the frame's rows."""
    envelope = resolved_revision("table")
    template = envelope["component"]["rows"][0]
    envelope["component"]["rows"] = [
        {
            **template,
            "series_id": f"s_{number}",
            "dimensions": {"stat_var_crsPurpose": cell},
            "period": "2024",
            "value": value,
        }
        for number, (cell, value) in enumerate(
            [("CRSPurposeCode15220", 7.0), ("basic education", 3.0)]
        )
    ]
    executor = FakeExecutor()
    executor.written = drawn_cards.write_reply(envelope)
    asked: list[list[str]] = []

    def graph(request: httpx2.Request) -> httpx2.Response:
        assert request.url.path == "/api/graph/nodes"
        dcids = json.loads(request.content)["dcids"]
        asked.append(dcids)
        code = {
            "ref": "CRSPurposeCode15220",
            "kind": "code",
            "label": f"{_PEACE} (CRS Purpose)",
            "code": {"property": "crsPurpose", "code_system": {"label": "CRS Purpose"}},
        }
        return httpx2.Response(200, json={"nodes": [code]})

    runner_holder.set(
        RunnerClient(
            base_url="http://runner.test",
            timeout_s=5.0,
            read_timeout_s=5.0,
            caller_principal=None,
            auth=_no_token,
            transport=httpx2.MockTransport(graph),
        )
    )
    frame_reads: list[object] = []

    async def frame_work(ref: object, work: object) -> None:
        frame_reads.append(ref)

    async def read_frame(ref: object, work: object) -> frame_rows.FrameUnread:
        frame_reads.append(ref)
        return frame_rows.FrameUnread(reason="failed")

    monkeypatch.setattr(orchestrator_tools, "frame_work", frame_work)
    monkeypatch.setattr(frame_rows, "read_frame", read_frame)
    tools, ctx = _tools(executor=executor)
    await tools["fetch"](SPEC_LIFE, ctx)
    chart = _one_chart(frame_id_for(REF))[0] | {"state_values_for": [named]}

    (card,) = (await tools["make_charts"]([chart], ctx))["charts"]

    peace = f"{_PEACE} (CRSPurposeCode15220)"
    assert card["holds"]["series"] == [peace, "basic education"]
    assert "not_matched" not in card
    assert "not_in_card" not in card
    assert _figures(card) == [
        (peace, 7.0, "2024", "largest"),
        ("basic education", 3.0, "2024", "smallest"),
    ]
    assert asked == [["CRSPurposeCode15220"]]
    assert frame_reads == []


async def test_a_table_of_places_names_its_series_by_the_place_names() -> None:
    """A table whose role cells hold place dcids names each series by the place's
    name with its dcid after it, read from the graph in one batch, and leaves out
    the role's class column."""
    envelope = resolved_revision("table")
    template = envelope["component"]["rows"][0]
    envelope["component"]["rows"] = [
        {
            **template,
            "series_id": f"s_{number}",
            "dimensions": {
                "financingRecipient": cell,
                "financingRecipient_party_class": "official",
            },
            "period": "2024",
            "value": value,
        }
        for number, (cell, value) in enumerate([("country/UKR", 7.0), ("country/GBR", 3.0)])
    ]
    executor = FakeExecutor()
    executor.written = drawn_cards.write_reply(envelope)
    asked: list[list[str]] = []
    places = {
        "country/UKR": {"ref": "country/UKR", "kind": "country", "label": "Ukraine"},
        "country/GBR": {"ref": "country/GBR", "kind": "country", "label": "United Kingdom"},
    }

    def graph(request: httpx2.Request) -> httpx2.Response:
        assert request.url.path == "/api/graph/nodes"
        dcids = json.loads(request.content)["dcids"]
        asked.append(dcids)
        return httpx2.Response(200, json={"nodes": [places[dcid] for dcid in dcids]})

    runner_holder.set(
        RunnerClient(
            base_url="http://runner.test",
            timeout_s=5.0,
            read_timeout_s=5.0,
            caller_principal=None,
            auth=_no_token,
            transport=httpx2.MockTransport(graph),
        )
    )
    tools, ctx = _tools(executor=executor)
    await tools["fetch"](SPEC_LIFE, ctx)

    (card,) = (await tools["make_charts"](_one_chart(frame_id_for(REF)), ctx))["charts"]

    assert card["holds"]["series"] == [
        "Ukraine (country/UKR) / official",
        "United Kingdom (country/GBR) / official",
    ]
    assert asked == [["country/UKR", "country/GBR"]]


async def _hangs(_dcids: list[str]) -> list[dict[str, Any]]:
    await asyncio.Event().wait()
    return []


async def _raises(_dcids: list[str]) -> list[dict[str, Any]]:
    raise ValueError("graph read broke")


@pytest.mark.parametrize(
    ("read", "levels"),
    [
        pytest.param(_hangs, [logging.WARNING], id="hangs"),
        pytest.param(_raises, [logging.ERROR, logging.WARNING], id="stray ValueError"),
    ],
)
async def test_a_card_whose_name_read_fails_keeps_its_ids(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    read: Any,
    levels: list[int],
) -> None:
    """A names read that outlasts its deadline or raises leaves the series named by
    their ids, and the card is drawn all the same. A late read logs one warning; a
    stray `ValueError`, which the harness read does not expect, also logs an error."""
    envelope = resolved_revision("table")
    template = envelope["component"]["rows"][0]
    envelope["component"]["rows"] = [
        {
            **template,
            "series_id": "s_0",
            "dimensions": {"financingRecipient": "country/UKR"},
            "period": "2024",
            "value": 7.0,
        }
    ]
    executor = FakeExecutor()
    executor.written = drawn_cards.write_reply(envelope)
    monkeypatch.setattr(orchestrator_tools, "read_graph_nodes", read)
    monkeypatch.setattr(breakdown_labels, "LABELS_READ_DEADLINE_S", 0.05)
    tools, ctx = _tools(executor=executor)
    await tools["fetch"](SPEC_LIFE, ctx)

    with caplog.at_level(logging.WARNING, logger=breakdown_labels.__name__):
        (card,) = (await tools["make_charts"](_one_chart(frame_id_for(REF)), ctx))["charts"]

    assert card["holds"]["series"] == ["country/UKR"]
    assert "error" not in card
    assert [record.levelno for record in caplog.records] == levels


async def test_a_coordinate_the_frame_adds_is_named_by_its_place() -> None:
    """A table whose series carry no role column, matched by a place name only the
    frame's coordinates hold, reads that coordinate's name and states its figure."""
    envelope = resolved_revision("table")
    template = envelope["component"]["rows"][0]
    envelope["component"]["rows"] = [
        {**template, "series_id": "s_0", "dimensions": {}, "period": "2024", "value": 7.0}
    ]
    executor = FakeExecutor()
    executor.written = drawn_cards.write_reply(envelope)
    asked: list[list[str]] = []

    async def read(dcids: list[str]) -> list[dict[str, Any]]:
        asked.append(dcids)
        return [{"ref": "country/UKR", "kind": "country", "label": "Ukraine"}]

    async def frame_work(ref: object, work: Any) -> list[Any]:
        return [
            dataclasses.replace(one, coordinates={"financingRecipient": "country/UKR"})
            for one in work.keywords["series"]
        ]

    tools, ctx = _tools(executor=executor)
    await tools["fetch"](SPEC_LIFE, ctx)
    chart = _one_chart(frame_id_for(REF))[0] | {"state_values_for": ["Ukraine"]}

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(orchestrator_tools, "read_graph_nodes", read)
        patch.setattr(orchestrator_tools, "frame_work", frame_work)
        (card,) = (await tools["make_charts"]([chart], ctx))["charts"]

    assert asked == [["country/UKR"]]
    assert "not_matched" not in card
    assert [figure[1:3] for figure in _figures(card)] == [(7.0, "2024")]


async def _no_token() -> dict[str, str]:
    return {}


def _bars(codes: list[str]) -> dict[str, Any]:
    """The write reply of a bar chart of `codes` at 2024, each valued by its place in the list."""
    series = {code: {"2024": float(number)} for number, code in enumerate(codes)}
    return drawn_cards.write_reply(
        drawn_cards.chart("bar_chart", series), drawn_cards.stored(codes)
    )


TWENTY_FOUR = [f"country/P{number:02d}" for number in range(24)]


@pytest.mark.parametrize(
    ("on_canvas", "stored_ids", "asked", "figures"),
    [
        # Every one of the 24 series was on the canvas, so it is a redraw.
        (TWENTY_FOUR, True, {}, []),
        (TWENTY_FOUR, True, {"state_values_for": ["P17"]}, [("P17", 17.0, "2024")]),
        # One series the canvas did not draw makes it a new card.
        (
            [*TWENTY_FOUR[:23], "country/Q00"],
            True,
            {},
            [("P23", 23.0, "2024", "largest"), ("P00", 0.0, "2024", "smallest")],
        ),
        # An entry stored without its series ids gives those its fact summary
        # lists, twelve of a card. The 24 read as new, and twelve as a redraw.
        (
            TWENTY_FOUR,
            False,
            {},
            [("P23", 23.0, "2024", "largest"), ("P00", 0.0, "2024", "smallest")],
        ),
        (TWENTY_FOUR[:12], False, {}, []),
    ],
)
async def test_a_redraw_is_judged_against_every_series_of_every_card_on_the_canvas(
    on_canvas: list[str], stored_ids: bool, asked: dict[str, Any], figures: list[tuple[Any, ...]]
) -> None:
    executor = FakeExecutor()
    state = ConversationState(conversation_id="c1")
    land_component(state, _bars(on_canvas))
    if not stored_ids:
        (entry,) = state.components.values()
        del entry["series_ids"]
    drawn = TWENTY_FOUR if stored_ids else on_canvas
    executor.written = _bars(drawn)
    tools, ctx = _tools(executor=executor, canvas_series=state.canvas_series_ids)
    await tools["fetch"](SPEC_LIFE, ctx)

    (card,) = (await tools["make_charts"]([_one_chart(frame_id_for(REF))[0] | asked], ctx))[
        "charts"
    ]

    assert card["holds"]["series_count"] == len(drawn)
    assert _figures(card) == figures


FOURTEEN_DONORS = {f"donor/{number:02d}": {"2024": float(number + 76)} for number in range(14)}
NAMED_STORE_REF = {"spec_id": "ops_" + "a" * 32, "content_version": "ocv_" + "a" * 32}
REPLAYED_REF = {"spec_id": "ops_" + "b" * 32, "content_version": "ocv_" + "b" * 32}


class ReplayingPlatform(FakeExecutor):
    """Draws every card on `REPLAYED_REF`, as a write the rolling-card rules
    moved to a replayed frame comes back: the revision's input frame is the
    replayed one, not the frame the intent named. The card is a bar chart of
    `FOURTEEN_DONORS`, whose platform summary states the coordinates of
    twelve."""

    def __init__(self) -> None:
        super().__init__()
        envelope = drawn_cards.chart("bar_chart", FOURTEEN_DONORS)
        envelope["provenance"]["inputs"] = [REPLAYED_REF]
        self.written = drawn_cards.write_reply(envelope, drawn_cards.stored(FOURTEEN_DONORS))

    async def __call__(self, *, tool: str, args: dict[str, Any], on_progress: Any = None):
        if tool == "get_data":
            fetched = await super().__call__(tool=tool, args=args, on_progress=on_progress)
            return {**fetched, "store_refs": [NAMED_STORE_REF]}
        return await super().__call__(tool=tool, args=args, on_progress=on_progress)


def _runner_file(rows: list[dict[str, Any]]) -> DerivedFile:
    """`rows` as dfo-apis' analysis runner serves a derived frame, a Parquet
    file whose `unit` column is text."""
    buffer = io.BytesIO()
    pq.write_table(pa.Table.from_pylist(rows), buffer)
    return DerivedFile(data=buffer.getvalue(), num_rows=len(rows), rank_positions=False)


async def two_derived_files(ref: FrameRef) -> DerivedFile:
    """dfo-apis' derived files. The replayed frame holds `FOURTEEN_DONORS`, and
    the frame the intent named holds the same donors one value lower."""
    shift = {REPLAYED_REF["content_version"]: 0.0, NAMED_STORE_REF["content_version"]: 1.0}
    rows = [
        {
            **drawn_cards.coordinates(code),
            "time_period": period,
            "value": value - shift[ref.content_version],
        }
        for code, points in FOURTEEN_DONORS.items()
        for period, value in points.items()
    ]
    return _runner_file(rows)


async def test_a_named_series_is_placed_by_the_rows_of_the_frame_the_card_draws(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A card the rolling-card rules moved to a replayed frame draws that
    frame's values, so a series the platform's summary states no coordinates
    for is placed by its rows, not by those of the frame the intent named."""
    monkeypatch.setattr(frame_rows, "derived_file", two_derived_files)
    tools, ctx = _tools(executor=ReplayingPlatform())
    await tools["fetch"](SPEC_LIFE, ctx)
    # The card's select names the donors it draws, as dfo-apis matches them
    # among the replayed frame's rows.
    chart = _one_chart(frame_id_for(REF))[0] | {
        "select_json": json.dumps({"observationAbout": list(FOURTEEN_DONORS)}),
        "state_values_for": ["donor/12"],
    }

    (card,) = (await tools["make_charts"]([chart], ctx))["charts"]

    assert "not_matched" not in card
    assert ("12", 88.0, "2024") in _figures(card)


async def _held_per_capita_sides(store: InMemoryMaterialisationStore) -> tuple[FrameRef, FrameRef]:
    """Aid to Kenya in US dollars and Kenya's population, 2020 to 2022, each held as
    `get_data` holds a fetched frame."""
    sides = []
    for spec, stat_var, unit, values in (
        (
            "d",
            "dcid:OfficialDevelopmentAssistanceNet_Disbursement",
            "dcid:USDollar",
            (100.0, 120.0, 150.0),
        ),
        ("e", "dcid:Count_Person", None, (50.0, 50.0, 60.0)),
    ):
        frame = Frame.build(
            role_keys=["observationAbout"],
            rows=[
                {
                    "stat_var": stat_var,
                    "observationAbout": "country/KEN",
                    "time_period": period,
                    "value": value,
                    "unit": unit,
                }
                for period, value in zip(("2020", "2021", "2022"), values, strict=True)
            ],
        )
        ref = FrameRef(spec_id="spec_" + spec * 32, content_version="cv_" + spec * 32)
        await hold_root(
            store,
            ref,
            frame=frame,
            trace=MaterialisationTrace(
                upstream_trace={"graph_revision": "rev_test", "facets": []},
                spec_id=ref.spec_id,
                content_version=ref.content_version,
            ),
        )
        sides.append(ref)
    return sides[0], sides[1]


async def test_make_charts_names_every_series_of_a_quotient_with_a_composed_unit() -> None:
    """A quotient's rows carry a composed unit, which dfo-apis serves as the JCS
    text of its object. make_charts reads those rows to write an empty select as
    one naming every series, so a quotient it could not decode would be refused
    as unread."""
    store = InMemoryMaterialisationStore()
    set_store(store)
    try:
        aid, population = await _held_per_capita_sides(store)
        result = await analysis_verbs.quotient_of(
            frame_ref=aid.model_dump(), denominator_frame_ref=population.model_dump()
        )
        assert result.is_error is False, result.content[0].text
        quotient = {
            "spec_id": result.structured_content["spec_id"],
            "content_version": result.structured_content["content_version"],
        }
        # The quotient sums each side per period, so its one series is its own stat_var.
        series = f"dcid:{quotient['spec_id']}"
        view = {"dimensions": [{"name": "stat_var", "values": [series], "plural": False}]}
        executor = FakeExecutor()
        tools, ctx = _tools(executor=executor)
        register_frames(ctx.state, [(quotient, view, None)])

        drawn = await tools["make_charts"](
            [
                {
                    "frame": frame_id_for(quotient),
                    "type": "line_chart",
                    "title": "Aid per person",
                    "select_json": "{}",
                }
            ],
            ctx,
        )
    finally:
        set_store(None)

    (chart,) = drawn["charts"]
    assert "error" not in chart, chart
    (write,) = [args["intent"] for tool, args in executor.calls if tool == "write_component"]
    assert write["select"] == {"stat_var": series}


async def test_make_charts_reads_a_derived_frame_once_a_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two cards on one quotient each read its rows for a covering select and a
    drawn period, and dfo-apis serves the file once for the whole call."""
    reads: list[Any] = []
    read_file = frame_rows.derived_file

    async def counting(ref: Any) -> Any:
        reads.append(ref)
        return await read_file(ref)

    monkeypatch.setattr(frame_rows, "derived_file", counting)
    store = InMemoryMaterialisationStore()
    set_store(store)
    try:
        aid, population = await _held_per_capita_sides(store)
        result = await analysis_verbs.quotient_of(
            frame_ref=aid.model_dump(), denominator_frame_ref=population.model_dump()
        )
        assert result.is_error is False, result.content[0].text
        quotient = {
            "spec_id": result.structured_content["spec_id"],
            "content_version": result.structured_content["content_version"],
        }
        series = f"dcid:{quotient['spec_id']}"
        view = {"dimensions": [{"name": "stat_var", "values": [series], "plural": False}]}
        executor = FakeExecutor()
        tools, ctx = _tools(executor=executor)
        register_frames(ctx.state, [(quotient, view, None)])

        drawn = await tools["make_charts"](
            [
                {
                    "frame": frame_id_for(quotient),
                    "type": chart_type,
                    "title": "Aid per person",
                    "select_json": "{}",
                }
                for chart_type in ("line_chart", "table")
            ],
            ctx,
        )
    finally:
        set_store(None)

    assert all("error" not in chart for chart in drawn["charts"]), drawn
    assert len(reads) == 1


async def test_make_charts_refuses_an_empty_list_and_says_it_cannot_clear_the_canvas():
    """An empty call drew nothing and removed nothing; a bare `{"charts": []}`
    read as success, and the model told the user the canvas was cleared."""
    executor = FakeExecutor()
    tools, ctx = _tools(executor=executor)

    refused = await tools["make_charts"]([], ctx)

    assert _stated(refused) == (HarnessCode.TOOL_ARGUMENTS_INVALID, "correct_and_retry")
    assert "cannot remove or clear" in refused["error"]
    assert executor.calls == []
    assert ctx.state["orchestrator:calls"] == {"make_charts_failed": 1}


async def test_make_charts_refuses_a_frame_nothing_returned_and_a_select_the_platform_would_refuse():
    executor = FakeExecutor()
    tools, ctx = _tools(executor=executor)
    await tools["fetch"](SPEC_LIFE, ctx)
    two_arrays = json.dumps({"observationAbout": ["a", "b"], "unit": ["x", "y"]})

    drawn = await tools["make_charts"](
        [
            {"frame": "f999999", "type": "line_chart", "title": "x", "select_json": "{}"},
            {
                "frame": frame_id_for(REF),
                "type": "line_chart",
                "title": "y",
                "select_json": two_arrays,
            },
            {
                "frame": frame_id_for(REF),
                "type": "line_chart",
                "title": "z",
                "select_json": "{observationAbout: KEN}",
            },
        ],
        ctx,
    )

    assert "unknown frame" in drawn["charts"][0]["error"]
    assert "which the frame does not declare" in drawn["charts"][1]["error"]
    # Each is the model's to correct, by naming another frame or writing the select again.
    assert [_stated(chart) for chart in drawn["charts"]] == [
        (HarnessCode.FRAME_UNKNOWN, "correct_and_retry"),
        (HarnessCode.SELECT_INVALID, "correct_and_retry"),
        (HarnessCode.SELECT_INVALID, "correct_and_retry"),
    ]
    assert drawn["charts"][1]["fix"] == {"dimensions": ["observationAbout"]}
    assert not any(tool == "write_component" for tool, _ in executor.calls)


class CappedViewExecutor(FakeExecutor):
    """Describes a frame whose view lists two of its three places."""

    async def __call__(self, *, tool: str, args: dict[str, Any], on_progress: Any = None):
        if tool != "describe_frame":
            return await super().__call__(tool=tool, args=args, on_progress=on_progress)
        place = {"name": "observationAbout", "values": ["country/KEN", "country/NGA"]}
        return {
            "outcome": "ok",
            "view": {"dimensions": [{**place, "plural": True, "total_count": 3}, "unit"]},
        }


class RefusingExecutor(FakeExecutor):
    """Refuses every write as the executor relays presentation-mcp's
    binding_invalid refusal, its `fix` held as `advice`."""

    async def __call__(self, *, tool: str, args: dict[str, Any], on_progress: Any = None):
        if tool != "write_component":
            return await super().__call__(tool=tool, args=args, on_progress=on_progress)
        self.calls.append((tool, args))
        return {
            "outcome": "refusal",
            "refusal": {
                "code": "binding_invalid",
                "retry_mode": "correct_and_retry",
                "origin": "service",
                "fix": None,
                "advice": "legal values: Germany (country/DEU), France (country/FRA)",
                "message": "the select leaves donor unbound",
            },
        }


class RaisingExecutor(FakeExecutor):
    """Raises on write number `fails_on` (1-based), as a dropped stream does."""

    def __init__(self, fails_on: int = 1) -> None:
        super().__init__()
        self.fails_on = fails_on

    async def __call__(self, *, tool: str, args: dict[str, Any], on_progress: Any = None):
        if tool == "write_component" and _writes(self) + 1 == self.fails_on:
            self.calls.append((tool, args))
            raise RuntimeError("presentation-mcp is down")
        return await super().__call__(tool=tool, args=args, on_progress=on_progress)


class UnreadableCardExecutor(FakeExecutor):
    """Answers every write as `McpExecutor` does for a card the platform stored
    and the harness cannot read (`harness.mcp_client._withheld_card`)."""

    async def __call__(self, *, tool: str, args: dict[str, Any], on_progress: Any = None):
        if tool != "write_component":
            return await super().__call__(tool=tool, args=args, on_progress=on_progress)
        self.calls.append((tool, args))
        return {
            "outcome": "refusal",
            "refusal": harness_refusal(
                code=HarnessCode.STORED_CARD_UNREADABLE,
                message="the platform stored card cmp_1 but it fails the component contract",
            )
            | {"component_id": "cmp_1"},
        }


async def test_a_stored_card_the_harness_cannot_read_is_a_dfo_fault_not_a_refusal() -> None:
    """The platform stored the chart and the harness could not read it back.
    The model is told not to redraw it or swap in other data, the call draws
    nothing after it, and the same chart in a later call this turn is answered
    from the record rather than written again."""
    executor = UnreadableCardExecutor()
    tools, ctx = _tools(executor=executor)
    await tools["fetch"](SPEC_LIFE, ctx)

    frame = frame_id_for(REF)
    drawn = await tools["make_charts"]([*_one_chart(frame), *_one_chart(frame)], ctx)

    # The call stops at the first unreadable card, since a second chart would meet it too.
    (entry,) = drawn["charts"]
    assert [tool for tool, _ in executor.calls].count("write_component") == 1
    assert _stated(entry) == (HarnessCode.STORED_CARD_UNREADABLE, "do_not_retry")
    assert "refused" not in entry["error"]
    assert "charts after it" in entry["error"]
    assert executor.landed == []

    again = await tools["make_charts"](_one_chart(frame), ctx)
    (repeat,) = again["charts"]
    assert [tool for tool, _ in executor.calls].count("write_component") == 1
    assert _stated(repeat) == (HarnessCode.STORED_CARD_UNREADABLE, "do_not_retry")
    # The unreadable chart is the call's last, so no chart was skipped after it.
    assert "charts after it" not in repeat["error"]


def _one_chart(frame: str) -> list[dict[str, str]]:
    select = json.dumps({"observationAbout": "country/NGA"})
    return [{"frame": frame, "type": "bar_chart", "title": "t", "select_json": select}]


def _distinct_charts(frame: str, count: int) -> list[dict[str, Any]]:
    """`count` charts of one frame that differ in the window they show, so none
    repeats a card another draws."""
    return [
        chart | {"latest_periods": number}
        for number, chart in enumerate(_one_chart(frame) * count, 1)
    ]


def _stated(failed: dict[str, Any]) -> tuple[Any, Any]:
    """The code and retry mode a failed answer or chart entry states."""
    return failed.get("code"), failed.get("retry_mode")


def _writes(executor: FakeExecutor) -> int:
    return sum(tool == "write_component" for tool, _ in executor.calls)


async def test_make_charts_spends_its_drawn_budget_only_on_calls_that_drew():
    executor = FakeExecutor()
    tools, ctx = _tools(executor=executor)
    await tools["fetch"](SPEC_LIFE, ctx)
    frame = frame_id_for(REF)

    for _ in range(BUDGETS["make_charts_failed"] - 1):
        failed = await tools["make_charts"](_one_chart("f999999"), ctx)
        assert "error" in failed["charts"][0]
    *charts, last = _distinct_charts(frame, BUDGETS["make_charts"] + 1)
    for chart in charts:
        drawn = await tools["make_charts"]([chart], ctx)
        assert "reply_figures" in drawn["charts"][0]
    writes = _writes(executor)
    spent = await tools["make_charts"]([last], ctx)

    assert _stated(spent) == (HarnessCode.TOOL_BUDGET_SPENT, "do_not_retry")
    assert "charts" not in spent
    assert _writes(executor) == writes


async def test_make_charts_stops_after_its_cap_of_calls_that_drew_nothing():
    executor = RefusingExecutor()
    tools, ctx = _tools(executor=executor)
    await tools["fetch"](SPEC_LIFE, ctx)
    frame = frame_id_for(REF)
    ctx.state["orchestrator:calls"] = {"make_charts": 1}  # one call drew

    for _ in range(BUDGETS["make_charts_failed"]):
        refused = await tools["make_charts"](_one_chart(frame), ctx)
        assert "error" in refused["charts"][0]
    writes = _writes(executor)
    spent = await tools["make_charts"](_one_chart(frame), ctx)

    assert _stated(spent) == (HarnessCode.TOOL_BUDGET_SPENT, "do_not_retry")
    assert "charts" not in spent
    assert _writes(executor) == writes


class ScopedFrameExecutor(FakeExecutor):
    """Serves `scoped_ref` for a fetch with a scope, as a narrower retrieval
    states its own frame."""

    def __init__(self, scoped_ref: dict[str, Any]) -> None:
        super().__init__()
        self.scoped_ref = scoped_ref

    async def __call__(self, *, tool: str, args: dict[str, Any], on_progress: Any = None):
        if tool == "get_data" and "scope" in args:
            self.calls.append((tool, args))
            return {"outcome": "ok", "frame_refs": [self.scoped_ref], "summary": "8 observations"}
        return await super().__call__(tool=tool, args=args, on_progress=on_progress)


REF_NARROW = {"spec_id": SPEC_LIFE, "content_version": "cv_2"}


async def _fetched(tools: dict[str, Any], ctx: Any, executor: FakeExecutor, ref: dict) -> None:
    """A fetch with a different scope, whose `get_data` states `ref`."""
    window = {"kind": "range", "start_year": 2015, "end_year": 2020}
    await tools["fetch"](SPEC_LIFE, ctx, scope={"window": window})


async def _handed_back(tools: dict[str, Any], ctx: Any, executor: FakeExecutor, ref: dict) -> None:
    """A plan's hand-back of `ref`, listed as `plan_done` lists it."""
    hand_back = HandBack(executor)
    await hand_back.describe(ref, tool="aggregate", store_ref=None)
    hand_back.listing(ctx.state, None)


@pytest.mark.parametrize("arrive", [_fetched, _handed_back], ids=["fetch", "hand_back"])
@pytest.mark.parametrize(
    ("arriving", "draws"), [(REF_NARROW, True), (REF, False)], ids=["new_frame", "held_frame"]
)
async def test_make_charts_draws_a_frame_that_arrived_after_its_cap_of_calls_that_drew_nothing(
    arrive, arriving, draws
):
    """A frame registered after the calls that drew nothing clears their
    count; a registration of a frame already held leaves it spent."""
    executor = ScopedFrameExecutor(scoped_ref=arriving)
    tools, ctx = _tools(executor=executor)
    await tools["fetch"](SPEC_LIFE, ctx)
    for _ in range(BUDGETS["make_charts_failed"]):
        failed = await tools["make_charts"](_one_chart("f999999"), ctx)
        assert "error" in failed["charts"][0]
    spent = await tools["make_charts"](_one_chart(frame_id_for(REF)), ctx)
    assert _stated(spent) == (HarnessCode.TOOL_BUDGET_SPENT, "do_not_retry")

    await arrive(tools, ctx, executor, arriving)
    charted = await tools["make_charts"](_one_chart(frame_id_for(arriving)), ctx)

    if draws:
        assert "holds" in charted["charts"][0]
    else:
        assert _stated(charted) == (HarnessCode.TOOL_BUDGET_SPENT, "do_not_retry")
    assert _writes(executor) == int(draws)


@pytest.mark.parametrize(
    ("fails_on", "results", "counted"),
    [(1, ["error"], "make_charts_failed"), (2, ["holds", "error"], "make_charts")],
)
async def test_make_charts_reports_a_write_that_raised_and_draws_nothing_after_it(
    fails_on, results, counted
):
    executor = RaisingExecutor(fails_on=fails_on)
    tools, ctx = _tools(executor=executor)
    await tools["fetch"](SPEC_LIFE, ctx)

    drawn = await tools["make_charts"](_distinct_charts(frame_id_for(REF), 3), ctx)

    assert ["error" if "error" in chart else "holds" for chart in drawn["charts"]] == results
    assert "RuntimeError" in drawn["charts"][-1]["error"]
    # The write was sent, so the card may be on the canvas.
    assert _stated(drawn["charts"][-1]) == (HarnessCode.WRITE_UNCONFIRMED, "do_not_retry")
    assert _writes(executor) == fails_on
    assert len(executor.landed) == fails_on - 1
    assert ctx.state["orchestrator:calls"] == {"fetch": 1, counted: 1}


class YieldingExecutor(FakeExecutor):
    """Gives way to the event loop before each call, as a network call does,
    so concurrent tool calls interleave."""

    async def __call__(self, *, tool: str, args: dict[str, Any], on_progress: Any = None):
        await asyncio.sleep(0)
        return await super().__call__(tool=tool, args=args, on_progress=on_progress)


def _sibling_calls(session_state: dict[str, Any], count: int) -> list[OrchestratorCall]:
    """Records for `count` function calls of one model response, over the one turn state."""
    return [OrchestratorCall(state=session_state, turn_id="turn-1") for _ in range(count)]


async def _session_with_frame(executor: FakeExecutor) -> tuple[dict[str, Any], Any]:
    """The tools, and a session state holding one fetched frame."""
    tools, ctx = _tools(executor=executor)
    await tools["fetch"](SPEC_LIFE, ctx)
    return tools, {"surface": "studio", ORCHESTRATOR_FRAMES_KEY: ctx.state[ORCHESTRATOR_FRAMES_KEY]}


async def test_concurrent_make_charts_calls_draw_no_more_than_the_budget_allows():
    executor = YieldingExecutor()
    tools, session_state = await _session_with_frame(executor)
    session_state[ORCHESTRATOR_CALLS_KEY] = {"make_charts": BUDGETS["make_charts"] - 1}
    chart = _one_chart(frame_id_for(REF))

    results = await asyncio.gather(
        *(tools["make_charts"](chart, call) for call in _sibling_calls(session_state, 3))
    )

    assert sum("charts" in result for result in results) == 1
    assert _writes(executor) == 1
    assert session_state[ORCHESTRATOR_CALLS_KEY]["make_charts"] == BUDGETS["make_charts"]


async def test_make_charts_relays_the_values_a_platform_refusal_would_accept():
    tools, ctx = _tools(executor=RefusingExecutor())
    await tools["fetch"](SPEC_LIFE, ctx)

    refused = await tools["make_charts"](_one_chart(frame_id_for(REF)), ctx)

    assert refused["charts"][0]["advice"] == (
        "legal values: Germany (country/DEU), France (country/FRA)"
    )
    # The platform's own code and retry mode word the user's line.
    assert _stated(refused["charts"][0]) == ("binding_invalid", "correct_and_retry")
    assert refused["charts"][0]["error"] == "the select leaves donor unbound"


WIDE_VIEW: dict[str, Any] = {
    "dimensions": [
        {"name": "stat_var", "values": [], "plural": False, "total_count": 1},
        {"name": "financingProvider", "values": [], "plural": True, "total_count": 30},
        {"name": "financingRecipient", "values": [], "plural": False, "total_count": 1},
    ],
    "period_grain": "year",
    "coverage": ["2023", "2024"],
}


# The pair apis serves the retrieval under, whatever its rendering.
WIDE_REF = {"spec_id": SPEC_AID, "content_version": "cv_" + "c" * 32}
SUMMED = {"by": ["time_period"], "op": "sum"}
# The pair the store holds the summed retrieval under, as data-mcp names a
# `groupby` rendering.
WIDE_STORE_REF = frame_ref_for(**WIDE_REF, groupby=SUMMED).model_dump()
# The pair the store holds the same retrieval under when it is asked with
# `place_types`, with each party's kind.
KINDS_STORE_REF = frame_ref_for(**WIDE_REF, columns=KIND_COLUMNS, groupby=SUMMED).model_dump()


class WideFrameExecutor(FakeExecutor):
    """Fetches aid to Kenya from `providers` providers, described by `view`.
    A write dfo-apis refuses for the values a line chart lists, or for the
    series or rows its select resolves to among the store's rows
    (`_platform_refusal`), is refused as presentation-mcp answers it, and the
    refusal is kept in `refusals`."""

    def __init__(self, *, providers: int = 30, view: dict[str, Any] | None = None) -> None:
        super().__init__()
        # A copy: the count below would otherwise edit `WIDE_VIEW`, or the dimensions a
        # caller's `{**WIDE_VIEW, ...}` shares with it, for every later test.
        self.view = copy.deepcopy(view or WIDE_VIEW)
        self.view["dimensions"][1]["total_count"] = providers
        self.refusals: list[Refusal] = []
        # The scope each retrieval of the wide frame was minted with.
        self.scope: dict[str, Any] = {}

    def record_of(self, ref: Mapping[str, Any]) -> MintRecord:
        """Every frame of the wide retrieval is minted from the pair apis serves it under."""
        return mint_record(ref, dataset=WIDE_REF, **self.scope)

    def platform_rows(self) -> list[dict[str, Any]]:
        """The rows dfo-apis holds for the frame: the store's, or for a store
        that serves none, `HeldFrames`' of the providers the view counts."""
        store = frame_rows.get_frame_store()
        store = getattr(store, "store", store)
        if not hasattr(store, "rows"):
            store = HeldFrames(providers=self.view["dimensions"][1]["total_count"])
        return store.rows()

    def platform_refusal(self, intent: dict[str, Any]) -> Refusal | None:
        """dfo-apis' refusal of a write of `intent` (`_platform_refusal`)."""
        return _platform_refusal(intent, rows=self.platform_rows(), view=self.view)

    def refuse(self, args: dict[str, Any], refusal: Refusal) -> dict[str, Any]:
        """The write `args` refused with `refusal`, as `harness.mcp_client` reads it."""
        self.calls.append(("write_component", args))
        self.refusals.append(refusal)
        result = presentation_server._refusal_result(refusal, tool="write_component")
        return _presentation_refusal_outcome(
            result.structured_content, result.meta, fallback_text=""
        )

    async def __call__(self, *, tool: str, args: dict[str, Any], on_progress: Any = None):
        if tool == "write_component" and (refusal := self.platform_refusal(args["intent"])):
            return self.refuse(args, refusal)
        if tool == "get_data":
            self.calls.append((tool, args))
            store_ref = KINDS_STORE_REF if args.get("place_types") else WIDE_STORE_REF
            return {
                "outcome": "ok",
                "frame_refs": [WIDE_REF],
                "store_refs": [store_ref],
                "summary": "60 observations",
            }
        if tool == "describe_frame":
            self.calls.append((tool, args))
            return {"outcome": "ok", "view": self.view}
        return await super().__call__(tool=tool, args=args, on_progress=on_progress)


class HeldFrames:
    """The frame store, holding one frame of `providers` members of `role`
    whose 2024 value is their number and 2023 value its reverse under `wide`,
    or nothing. Under `KINDS_STORE_REF` it holds the same members with their
    enrichment column, and when `carried`, as a retrieval asked with
    `place_types` is stored, under `wide` too. On a party role those in
    `totals` are group totals and the rest parties; on a place role those in
    `totals` are typed `Place` and the rest countries, typed `Country` or
    `Country,Place`. It holds nothing under any other `content_version`."""

    # The role columns a subclass's rows carry beside `role` and the recipient.
    extra_roles: tuple[str, ...] = ()

    def __init__(
        self,
        *,
        held: bool = True,
        providers: int = 30,
        trace: Any = None,
        totals: frozenset[str] = frozenset(),
        wide: dict[str, Any] = WIDE_STORE_REF,
        role: str = "financingProvider",
        carried: bool = False,
    ) -> None:
        self.held = held
        self.wide_cv = wide["content_version"]
        self.providers = providers
        self.trace = trace
        self.totals = totals
        self.role = role
        self.carried = carried

    def cell(self, member: str) -> str:
        if self.role in PARTY_ROLES:
            return "total" if member in self.totals else "party"
        if member in self.totals:
            return "Place"
        return "Country,Place" if int(member[-2:]) % 2 else "Country"

    def rows(self) -> list[dict[str, Any]]:
        return [
            {
                "stat_var": "dcid:aid",
                self.role: f"donor/{number:02d}",
                "financingRecipient": "country/KEN",
                "time_period": period,
                "value": float(number if period == "2024" else 100 - number),
                "unit": "USDollar",
            }
            for number in range(self.providers)
            for period in ("2023", "2024")
        ]

    async def open(self, ref: Any) -> SimpleNamespace | None:
        kinds_cv = KINDS_STORE_REF["content_version"]
        if not self.held or ref.content_version not in (self.wide_cv, kinds_cv):
            return None
        rows = self.rows()
        roles = [self.role, "financingRecipient", *self.extra_roles]
        if self.carried or ref.content_version == kinds_cv:
            column = (kind_column if self.role in PARTY_ROLES else type_column)(self.role)
            rows = [{**row, column: self.cell(row[self.role])} for row in rows]
            roles.append(column)
            if self.role in PARTY_ROLES:
                # apis serves a party's class and whole cells beside its kind.
                classes, whole = class_column(self.role), whole_column(self.role)
                rows = [{**row, classes: "official", whole: "false"} for row in rows]
                roles += [classes, whole]
        frame = Frame.build(role_keys=roles, rows=rows)

        async def read(*, max_rows: int) -> tuple[Frame, Any]:
            return frame, self.trace

        return SimpleNamespace(num_rows=frame.num_rows, read=read)


async def _draw_wide(
    monkeypatch: pytest.MonkeyPatch,
    store: Any,
    *,
    providers: int = 30,
    view: dict[str, Any] | None = None,
    **chart: Any,
) -> tuple[WideFrameExecutor, dict[str, Any]]:
    """Fetch the wide frame and draw one chart of it over `store`."""
    monkeypatch.setattr(frame_rows, "get_frame_store", lambda: store)
    executor = WideFrameExecutor(providers=providers, view=copy.deepcopy(view or WIDE_VIEW))
    tools, ctx = _tools(executor=executor)
    await tools["fetch"](SPEC_LIFE, ctx)
    return executor, await tools["make_charts"]([_wide_chart(**chart)], ctx)


def _wide_chart(**chart: Any) -> dict[str, Any]:
    """One chart of the wide frame: a table of every provider unless `chart` says otherwise."""
    return {
        "frame": frame_id_for(WIDE_REF),
        "type": "table",
        "title": "Aid to Kenya",
        "select_json": json.dumps({"financingRecipient": "country/KEN"}),
        **chart,
    }


def _intents(executor: FakeExecutor) -> list[dict[str, Any]]:
    return [args["intent"] for tool, args in executor.calls if tool == "write_component"]


# dfo-apis' refusals of a write over a chart type's limit, copied from its
# assembler's wording (`_check_line_chart_series` and the table row check in
# dfo-data-tools' `assembler/pipeline/candidate.py`), which this package
# cannot import. dfo-apis answers them with status 400. `_platform_refusal`
# builds the refusals the fake platform makes itself.
_LINE_SERIES_REFUSAL = Refusal(
    error="resource_exhausted",
    retry=RetryMode.CORRECT_AND_RETRY,
    detail=(
        "the selection resolves to 20 series, and a line chart draws at most 8; "
        "financingProvider (20 values) is the series dimension; bind it to at most 8 values, "
        "or draw the same select as a table, which draws all 20 series"
    ),
    pointer="/select",
    limit_name="MAX_LINE_CHART_SERIES",
)
_TABLE_ROWS_REFUSAL = Refusal(
    error="resource_exhausted",
    retry=RetryMode.CORRECT_AND_RETRY,
    detail=(
        "selection resolves to 20 series x 240 periods = 4800 rows, over the maximum of "
        "2000; bind the select to at most 8 series over these periods, or narrow the window "
        "to at most 100 periods"
    ),
    pointer="/select",
    limit_name="MAX_TABLE_ROWS",
)


_FACETS = frozenset({"unit", "measurementMethod", "provenance"})
# The columns of a frame row that key no series (dfo-apis' `_NON_DIMENSION_COLUMNS`).
_NON_DIMENSIONS = frozenset({"time_period", "value", "status", "reporting_organisation"})


def _distinct_members(values: list[Any]) -> list[str]:
    """`values` without repeats, compared as sorted JSON."""
    return sorted({json.dumps(value, sort_keys=True) for value in values})


def _limit_refusal(limit: str, found: str, cap: int) -> Refusal:
    """dfo-apis' refusal of a write past `limit`, which `found` describes."""
    return Refusal(
        error="resource_exhausted",
        retry=RetryMode.CORRECT_AND_RETRY,
        detail=f"{found}, over the maximum of {cap}",
        pointer="/select",
        limit_name=limit,
    )


def _platform_periods(intent: dict[str, Any], view: dict[str, Any]) -> int:
    """The years or months a write of `intent` draws: its window, each end it
    leaves out filled from the view's coverage, or the periods between the
    offsets of a window counted from the latest, or a span frame's one span."""
    sides = {**dict(zip(("start", "end"), view["coverage"], strict=True))}
    sides.update(intent.get("window") or {})
    start, end = sides["start"], sides["end"]
    if isinstance(start, dict):
        return end["offset"] - start["offset"] + 1
    if "/" in str(start):
        # A span frame binds its one span.
        return 1
    first, last = (tuple(int(part) for part in str(bound).split("-")) for bound in (start, end))
    if len(first) == 1:
        return last[0] - first[0] + 1
    return (last[0] - first[0]) * 12 + last[1] - first[1] + 1


def _platform_refusal(
    intent: dict[str, Any], *, rows: list[dict[str, Any]], view: dict[str, Any]
) -> Refusal | None:
    """dfo-apis' refusal of a write of `intent` on a frame of `rows` described
    by `view`, in the order it checks them once it gates on the series a
    select resolves to: a line chart's list of more than 8 distinct values
    (the catalogue's `maxItems`), an empty select (`check_select_nonempty`),
    a select matching no row, an unbound facet splitting a series
    (`_check_facet_splits`), then the series the select resolves to past 24
    (`check_resolved_series`), a line chart's past 8, and a table's rows,
    series times the periods of its window, past 2,000. A series is one key of
    a matching row's dimension cells, an enrichment column's included, a facet
    among them only when the select binds it, by each row's own cell. An
    unbound facet the view marks `plural: false` splits none, as an estimate
    continuing a series does not. None for any other write."""
    select = intent.get("select") or {}
    refusal = _shape_refusal(intent, view=view)
    if refusal is not None:
        return refusal
    matching = [
        row
        for row in rows
        if all(
            row.get(name) in value if isinstance(value, list) else row.get(name) == value
            for name, value in select.items()
        )
    ]
    if not matching:
        return Refusal(
            error="binding_invalid",
            retry=RetryMode.CORRECT_AND_RETRY,
            detail="select matches no row of this frame",
            pointer="/select",
        )
    unsplit = {
        dim["name"]
        for dim in view["dimensions"]
        if dim["name"] in _FACETS and dim.get("plural") is False
    }
    dimensions = sorted({name for row in matching for name in row if name not in _NON_DIMENSIONS})
    keyed = [name for name in dimensions if name not in _FACETS or name in select]
    for facet in [name for name in dimensions if name not in keyed and name not in unsplit]:
        values: dict[tuple[Any, ...], set[Any]] = {}
        for row in matching:
            values.setdefault(tuple(row.get(name) for name in keyed), set()).add(row.get(facet))
        if any(len(held) > 1 for held in values.values()):
            return Refusal(
                error="binding_invalid",
                retry=RetryMode.CORRECT_AND_RETRY,
                detail=f"one series exists under several {facet!r} values, so select must bind it",
                pointer=f"/select/{facet}",
            )
    series = len({tuple(row.get(name) for name in keyed) for row in matching})
    return _series_refusal(intent, series=series, view=view)


def _shape_refusal(intent: dict[str, Any], *, view: dict[str, Any]) -> Refusal | None:
    """dfo-apis' refusal of `intent` for its select's shape: a line chart's list
    of more distinct values than the admitted release's lines, or an empty select."""
    limits = model_facing_limits.limits()
    select, line = intent.get("select") or {}, intent["type"] == "line_chart"
    for name, value in select.items():
        distinct = _distinct_members(value) if isinstance(value, list) else []
        if line and len(distinct) > limits.line_chart_series:
            return Refusal(
                error="resource_exhausted",
                retry=RetryMode.CORRECT_AND_RETRY,
                detail=(
                    f"select lists {len(distinct)} values on {name!r}, one series each, "
                    f"over the maximum of {limits.line_chart_series}; bind it to at most "
                    f"{limits.line_chart_series} values"
                ),
                pointer=f"/select/{name}",
                limit_name="MAX_LINE_CHART_SERIES",
            )
    if select:
        return None
    held = ", ".join(
        f"{dim['name']} ({dim.get('total_count', 1)} "
        f"{'value' if dim.get('total_count', 1) == 1 else 'values'})"
        for dim in view["dimensions"]
    )
    return Refusal(
        error="binding_invalid",
        retry=RetryMode.CORRECT_AND_RETRY,
        detail=f"select must name at least one dimension; this frame's dimensions are {held}",
        pointer="/select",
    )


def _series_refusal(intent: dict[str, Any], *, series: int, view: dict[str, Any]) -> Refusal | None:
    """dfo-apis' refusal of `intent`, resolving to `series`, for a limit of the
    admitted release."""
    found = f"the selection resolves to {series} series"
    limits = model_facing_limits.limits()
    if series > limits.series_per_component:
        return _limit_refusal("MAX_SERIES_PER_COMPONENT", found, limits.series_per_component)
    if intent["type"] == "line_chart" and series > limits.line_chart_series:
        return _limit_refusal("MAX_LINE_CHART_SERIES", found, limits.line_chart_series)
    if intent["type"] == "table":
        periods = _platform_periods(intent, view)
        if series * periods > limits.table_rows:
            found = f"the selection resolves to {series} series x {periods} periods"
            return _limit_refusal("MAX_TABLE_ROWS", found, limits.table_rows)
    return None


def _relayed(refusal: Refusal, *, title: str = "Aid to Kenya") -> dict[str, Any]:
    """The `make_charts` entry of a chart titled `title` that ends with the
    platform's `refusal`: its detail, code, retry mode and limit, unchanged."""
    entry = {
        "title": title,
        "error": refusal.detail,
        "code": refusal.error,
        "retry_mode": refusal.retry.value,
    }
    return entry | ({"limit_name": refusal.limit_name} if refusal.limit_name else {})


class CapExecutor(WideFrameExecutor):
    """`WideFrameExecutor`, whose writes of a `refused` chart type that dfo-apis
    refuses for a limit, by the series or rows its select resolves to among the
    store's rows (`_platform_refusal`), are refused with `refusal`."""

    def __init__(self, *, refused: str, refusal: Refusal, **wide: Any) -> None:
        super().__init__(**wide)
        self.refused = refused
        self.refusal = refusal

    async def __call__(self, *, tool: str, args: dict[str, Any], on_progress: Any = None):
        intent = args.get("intent") or {}
        if (
            tool == "write_component"
            and intent["type"] == self.refused
            and (refusal := self.platform_refusal(intent)) is not None
            and refusal.error == "resource_exhausted"
        ):
            return self.refuse(args, self.refusal)
        return await super().__call__(tool=tool, args=args, on_progress=on_progress)


async def _draw_capped(
    monkeypatch: pytest.MonkeyPatch,
    *,
    refused: str,
    refusal: Refusal,
    view: dict[str, Any] | None = None,
    store: Any = None,
    providers: int = 20,
    **chart: Any,
) -> tuple[CapExecutor, dict[str, Any]]:
    """Draw one chart of `providers` providers' aid to Kenya, held in `store`,
    the platform refusing `refused` charts that list no providers with
    `refusal`."""
    held = store or HeldFrames(providers=providers)
    monkeypatch.setattr(frame_rows, "get_frame_store", lambda: held)
    executor = CapExecutor(
        refused=refused,
        refusal=refusal,
        providers=providers,
        view=copy.deepcopy(view or WIDE_VIEW),
    )
    tools, ctx = _tools(executor=executor)
    await tools["fetch"](SPEC_LIFE, ctx)
    return executor, await tools["make_charts"]([_wide_chart(type=refused, **chart)], ctx)


# Twenty providers' aid by month over twenty years: a table of them draws
# 2,000 rows // 240 periods = 8 providers.
_MONTHLY_VIEW = {**WIDE_VIEW, "period_grain": "month", "coverage": ["2005-01", "2024-12"]}


@pytest.mark.parametrize(
    ("type_", "refusal", "view", "draws", "recipient", "providers"),
    [
        pytest.param(
            "line_chart",
            _LINE_SERIES_REFUSAL,
            None,
            8,
            "country/KEN",
            20,
            id="line-chart-series",
        ),
        pytest.param(
            "line_chart",
            _LINE_SERIES_REFUSAL,
            None,
            8,
            ["country/KEN"],
            20,
            id="line-chart-one-value-list",
        ),
        pytest.param(
            "table", _TABLE_ROWS_REFUSAL, _MONTHLY_VIEW, 8, "country/KEN", 20, id="table-rows"
        ),
        pytest.param(
            "line_chart",
            _LINE_SERIES_REFUSAL,
            None,
            8,
            "country/KEN",
            12,
            id="line-of-twelve-donors",
        ),
    ],
)
async def test_make_charts_cuts_a_chart_the_platform_refuses_over_its_limit(
    monkeypatch: pytest.MonkeyPatch,
    type_: str,
    refusal: Refusal,
    view: dict[str, Any] | None,
    draws: int,
    recipient: str | list[str],
    providers: int,
) -> None:
    """dfo-apis refuses a chart whose select resolves to more series or rows
    than its type draws, naming the limit. The harness counts them from the
    frame's rows before the write, so the chart is cut to the largest members
    it draws, highest first, and written once. The cut lists only the
    providers, a one-value list beside them written as its value."""
    executor, result = await _draw_capped(
        monkeypatch,
        refused=type_,
        refusal=refusal,
        view=view,
        providers=providers,
        select_json=json.dumps({"financingRecipient": recipient}),
    )

    (cut,) = _intents(executor)
    last = providers - 1
    assert cut["select"] == {
        "financingRecipient": "country/KEN",
        "financingProvider": [f"donor/{number:02d}" for number in range(last, last - draws, -1)],
    }
    assert cut["title"].startswith("Aid to Kenya, ")
    assert cut["title"].endswith(f" ({draws} largest of {providers} in 2024)")
    (entry,) = result["charts"]
    assert "error" not in entry
    assert f"draws the {draws} largest of the {providers} members" in entry["note"]


@pytest.mark.parametrize(
    ("type_", "refusal", "view", "chart"),
    [
        pytest.param(
            "line_chart",
            _LINE_SERIES_REFUSAL,
            None,
            {"latest_periods": 2},
            id="line-chart-series",
        ),
        pytest.param(
            "table",
            _limit_refusal("MAX_SERIES_PER_COMPONENT", "the selection resolves to 30 series", 24),
            None,
            {"latest_periods": 2, "providers": 30},
            id="table-series",
        ),
        pytest.param(
            "line_chart",
            _LINE_SERIES_REFUSAL,
            {**WIDE_VIEW, "rolling": True},
            {},
            id="rolling-frame",
        ),
    ],
)
async def test_make_charts_refuses_a_moving_chart_over_its_limit_before_the_write(
    monkeypatch: pytest.MonkeyPatch,
    type_: str,
    refusal: Refusal,
    view: Any,
    chart: dict[str, Any],
) -> None:
    """A chart whose period moves with the latest data, counted from the latest
    or on a frame that rolls, is cut to no largest members, since a pick made
    today would not follow it. Twenty providers are more than a line chart
    draws, and thirty more than a table's 24 series, so it is refused
    `show_over_cap` naming the providers, and nothing is written."""
    executor, result = await _draw_capped(
        monkeypatch, refused=type_, refusal=refusal, view=view, **chart
    )

    assert _writes(executor) == 0
    (entry,) = result["charts"]
    assert entry["code"] == "show_over_cap"
    assert entry["fix"]["dimension"] == "financingProvider"


class RowFrames(HeldFrames):
    """The store, holding each provider's aid to Kenya by period as `values` gives it."""

    def __init__(
        self, values: dict[str, dict[str, float]], *, unit: str = "USDollar", **held: Any
    ) -> None:
        super().__init__(providers=len(values), **held)
        self.values = values
        self.unit = unit

    def rows(self) -> list[dict[str, Any]]:
        return [
            {
                "stat_var": "dcid:aid",
                self.role: provider,
                "financingRecipient": "country/KEN",
                "time_period": period,
                "value": value,
                "unit": self.unit,
            }
            for provider, by_period in self.values.items()
            for period, value in by_period.items()
        ]


_CUT_TITLE = re.compile(r"^Aid to Kenya(, [^(]+)? \((\d+) largest of (\d+) in (\d{4})\)$")


@pytest.mark.parametrize(
    ("type_", "kept"),
    [("bar_chart", 20), ("line_chart", LIMITS.line_chart_series), ("table", 16)],
)
async def test_make_charts_cuts_a_select_over_the_cap_at_one_period(
    monkeypatch: pytest.MonkeyPatch, type_: str, kept: int
) -> None:
    """Thirty providers are over the cap. All hold 2023 and twenty hold 2024,
    the newest year half of them hold, so every type is cut at 2024 to
    providers holding a 2024 value, as many as the type draws: every one of
    the twenty as bars, eight as lines, and sixteen as a table, whose rows
    over the frame's 125 years must fit 2,000. The title counts the members
    kept, and the model is told what was left out."""
    values = {
        f"donor/{number:02d}": {"2023": 100.0 - number}
        | ({"2024": float(number)} if number % 3 else {})
        for number in range(30)
    }
    view = {**WIDE_VIEW, "coverage": ["1900", "2024"]}

    executor, result = await _draw_wide(monkeypatch, RowFrames(values), view=view, type=type_)

    (intent,) = _intents(executor)
    covered, drawn, holding, period = _CUT_TITLE.match(intent["title"]).groups()
    # A cut line chart or table draws every year its frame covers, and says so.
    assert covered == (None if type_ == "bar_chart" else ", 1900 to 2024")
    members = intent["select"]["financingProvider"]
    assert (period, int(holding)) == ("2024", 20)
    assert len(members) == int(drawn) == kept
    assert all(period in values[member] for member in members)
    assert members == sorted(members, key=lambda member: -values[member][period])
    assert result["charts"][0]["title"] == intent["title"]
    assert result["charts"][0]["note"] == (
        f"This card draws the {kept} largest of the 20 members with a value in 2024. "
        "Left out as group totals, unallocated amounts or members of another level: 0. "
        "Left out with no "
        "value in 2024: 10. Say in the reply that it shows the largest of them in 2024."
    )
    # A bar chart is drawn at the period it was cut at. A line chart or table keeps its window.
    assert intent.get("window") == (
        {"start": "2024", "end": "2024"} if type_ == "bar_chart" else None
    )


@pytest.mark.parametrize(
    ("limits", "providers", "kept"),
    [
        (LIMITS, 9, 8),
        (dataclasses.replace(LIMITS, line_chart_series=10), 9, None),
        (
            ChartLimits(
                line_chart_series=3, series_per_component=5, table_rows=40, points_per_series=7
            ),
            9,
            3,
        ),
    ],
    ids=["today", "raised", "lowered"],
)
async def test_make_charts_cuts_a_line_chart_to_the_released_lines(
    monkeypatch: pytest.MonkeyPatch, limits: ChartLimits, providers: int, kept: int | None
) -> None:
    """Nine providers on a line chart are cut to the lines the admitted release
    draws: to 8 under today's table, to 3 under a lowered one, and drawn whole
    when the release raises the cap to 10."""
    admit(monkeypatch, limits)
    values = {
        f"donor/{number:02d}": {"2023": float(number), "2024": float(number)}
        for number in range(providers)
    }

    executor, _ = await _draw_wide(
        monkeypatch, RowFrames(values), providers=providers, type="line_chart"
    )

    (intent,) = _intents(executor)
    drawn = intent["select"].get("financingProvider")
    if kept is None:
        assert drawn is None
        assert _CUT_TITLE.match(intent["title"]) is None
    else:
        assert sorted(drawn) == sorted(values)[providers - kept :]


# Ten providers. A and B are the largest in 2023, the one year at least half
# of them hold. C and D are the largest in 2024, and E is above D in 2025.
TEN_PROVIDERS: dict[str, dict[str, float]] = {
    "A": {"2023": 100.0, "2024": 1.0},
    "B": {"2023": 90.0, "2024": 2.0},
    "C": {"2023": 30.0, "2024": 80.0},
    "D": {"2023": 20.0, "2024": 70.0, "2025": 50.0},
    "E": {"2023": 10.0, "2025": 60.0},
    **{member: {"2023": float(value)} for value, member in enumerate("FGHIJ", start=1)},
}


class BarPlatform(WideFrameExecutor):
    """Draws a bar chart of `values` as apis binds one. Each selected
    provider's points inside the intent's window, at the latest period every
    one of them holds, written into the catalogue's `bar_chart` payload, whose
    input frame is the one the intent names."""

    def __init__(self, values: dict[str, dict[str, float]]) -> None:
        super().__init__(providers=len(values))
        self.values = values
        self.payloads: list[dict[str, Any]] = []

    async def __call__(self, *, tool: str, args: dict[str, Any], on_progress: Any = None):
        if tool == "write_component":
            intent = args["intent"]
            window = intent.get("window") or {}
            bound = {
                member: {
                    period: value
                    for period, value in self.values[member].items()
                    if window.get("start", period) <= period <= window.get("end", period)
                }
                for member in intent["select"]["financingProvider"]
            }
            period = max(set.intersection(*(set(points) for points in bound.values())))
            payload = resolved_revision(
                "bar_chart", title=intent["title"], frame_ref=intent["frame_ref"]
            )
            template = payload["component"]["series"][0]
            payload["component"]["series"] = [
                {
                    **template,
                    "id": member,
                    "label": f"Provider {member}",
                    "points": [{"period": period, "value": points[period]}],
                }
                for member, points in sorted(bound.items(), key=lambda held: -held[1][period])
            ]
            payload["component"]["category_axis"]["period"] = period
            self.payloads.append(payload)
            self.written = drawn_cards.write_reply(
                payload,
                {
                    member: {
                        "financingProvider": member,
                        "financingRecipient": "country/KEN",
                        "stat_var": "dcid:aid",
                        "unit": "USDollar",
                    }
                    for member in bound
                },
            )
        return await super().__call__(tool=tool, args=args, on_progress=on_progress)


async def _draw_ten(monkeypatch: pytest.MonkeyPatch) -> BarPlatform:
    """Draw `TEN_PROVIDERS` as one bar chart under a series cap of two."""
    admit(monkeypatch, dataclasses.replace(LIMITS, series_per_component=2))
    monkeypatch.setattr(frame_rows, "get_frame_store", lambda: RowFrames(TEN_PROVIDERS))
    executor = BarPlatform(TEN_PROVIDERS)
    tools, ctx = _tools(executor=executor)
    await tools["fetch"](SPEC_LIFE, ctx)
    await tools["make_charts"]([_wide_chart(type="bar_chart")], ctx)
    return executor


@pytest.mark.parametrize("cap", [2, 24], ids=["cut", "uncut"])
async def test_the_state_names_the_cards_make_charts_cut(
    monkeypatch: pytest.MonkeyPatch, cap: int
) -> None:
    """A card cut to its largest members is named as cut, so its years are
    not offered. A card drawn whole is not named."""
    admit(monkeypatch, dataclasses.replace(LIMITS, series_per_component=cap))
    monkeypatch.setattr(frame_rows, "get_frame_store", lambda: RowFrames(TEN_PROVIDERS))
    executor = BarPlatform(TEN_PROVIDERS)
    tools, ctx = _tools(executor=executor)
    await tools["fetch"](SPEC_LIFE, ctx)
    await tools["make_charts"]([_wide_chart(type="bar_chart")], ctx)

    drawn = executor.written["component_id"]
    assert orchestrator_tools.cut_cards(ctx.state) == (
        frozenset({drawn}) if cap == 2 else frozenset()
    )


async def test_a_cut_cards_figures_cover_every_bar_it_draws(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Thirty providers are cut to 24 bars, of which the platform's summary
    lists twelve. A bar past the twelfth, named as the frame spells it, gives
    its value. The smallest is the smallest of the 24, said to be drawn from
    the 30 with a value."""
    values = {f"donor/{number:02d}": {"2023": 100.0 - number} for number in range(30)}
    monkeypatch.setattr(frame_rows, "get_frame_store", lambda: RowFrames(values))
    executor = BarPlatform(values)
    tools, ctx = _tools(executor=executor)
    await tools["fetch"](SPEC_LIFE, ctx)

    result = await tools["make_charts"](
        [_wide_chart(type="bar_chart", state_values_for=["donor/19", "donor/29"])], ctx
    )

    (card,) = result["charts"]
    assert len(executor.written["fact_summary"]["series"]) == drawn_cards.FACT_SUMMARY_SERIES_CAP
    assert card["holds"]["series_count"] == 24
    assert card["holds"]["cut"] == {
        "drawn": 24,
        "with_a_value": 30,
        "period": "2023",
        "other_kinds": 0,
        "unvalued": 0,
    }
    assert card["holds"]["series_order"] == "highest_first"
    assert _figures(card) == [
        ("Provider donor/19", 81.0, "2023"),
        ("Provider donor/00", 100.0, "2023", "largest"),
        ("Provider donor/23", 77.0, "2023", "smallest"),
    ]
    assert card["reply_figures"][-1]["among"] == {"drawn": 24, "with_a_value": 30}
    assert card["not_in_card"] == ["donor/29"]


async def test_make_charts_pins_a_cut_bar_chart_to_the_period_it_ranked_at(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The two largest of ten are chosen at 2023, the year half of them hold,
    and the card is written with a 2023 window."""
    executor = await _draw_ten(monkeypatch)

    (intent,) = _intents(executor)
    assert intent["select"]["financingProvider"] == ["A", "B"]
    assert intent["window"] == {"start": "2023", "end": "2023"}
    assert intent["title"] == "Aid to Kenya (2 largest of 10 in 2023)"


# `TEN_PROVIDERS` described as the frame apis serves them, over the years they hold.
TEN_VIEW: dict[str, Any] = {**WIDE_VIEW, "coverage": ["2023", "2025"]}


def _ten_select(provider: str | list[str]) -> str:
    return json.dumps({"financingRecipient": "country/KEN", "financingProvider": provider})


@pytest.mark.parametrize(
    ("chart", "view", "title", "window"),
    [
        ({"type": "table"}, TEN_VIEW, "Aid to Kenya, 2023 to 2025", None),
        # C and D share 2024 at the latest, so their bars are drawn there.
        (
            {"type": "bar_chart", "select_json": _ten_select(["C", "D"])},
            TEN_VIEW,
            "Aid to Kenya, 2024",
            {"start": "2024", "end": "2024"},
        ),
        # A select listing no dimension draws one series, a bar for each period.
        (
            {"type": "bar_chart", "select_json": _ten_select("D")},
            TEN_VIEW,
            "Aid to Kenya, 2023 to 2025",
            None,
        ),
        # C's latest value is of 2024, though the frame covers 2025, and its change
        # from 2023 holds the card at both years.
        (
            {"type": "stat_card", "select_json": _ten_select("C")},
            TEN_VIEW,
            "Aid to Kenya, 2024",
            {"start": "2023", "end": "2024"},
        ),
        (
            {"type": "table", "latest_periods": 3},
            TEN_VIEW,
            "Aid to Kenya, last 3 years",
            {"start": {"anchor": "latest", "offset": -2}, "end": {"anchor": "latest", "offset": 0}},
        ),
        # A rolling frame's years move on, so its card names none.
        ({"type": "table"}, {**TEN_VIEW, "rolling": True}, "Aid to Kenya", None),
    ],
    ids=["range", "bar", "period_bars", "stat", "latest_periods", "rolling"],
)
async def test_make_charts_writes_the_period_a_card_shows_into_its_title(
    monkeypatch: pytest.MonkeyPatch,
    chart: dict[str, Any],
    view: dict[str, Any],
    title: str,
    window: dict[str, Any] | None,
) -> None:
    """The model names the subject and the tool writes the period once: a
    table's or a period bar chart's first and last years, the year a bar
    chart of listed providers is drawn and pinned at, the year of a stat
    card's value, and periods counted back."""
    executor, result = await _draw_wide(
        monkeypatch, RowFrames(TEN_PROVIDERS), providers=10, view=view, **chart
    )

    (intent,) = _intents(executor)
    assert (intent["title"], intent.get("window")) == (title, window)
    assert result["charts"][0]["title"] == title


# One provider's aid to Kenya over three fixed years, and the frame described over them.
_KENYA_YEARS = {"K": {"2020": 8.0, "2021": 10.0, "2022": 12.0}}
_YEARS_VIEW: dict[str, Any] = {**WIDE_VIEW, "coverage": ["2020", "2022"]}
_KENYA_SELECT = json.dumps({"financingRecipient": "country/KEN", "financingProvider": "K"})
_LATEST_ENDS = [{"anchor": "latest", "offset": -1}, {"anchor": "latest", "offset": 0}]
# A share of Kenya's aid, the frame's one unit `Percent`.
_SHARE_VIEW: dict[str, Any] = {
    **_YEARS_VIEW,
    "dimensions": [
        *WIDE_VIEW["dimensions"],
        {"name": "unit", "values": ["Percent"], "plural": False, "total_count": 1},
    ],
}


@pytest.mark.parametrize(
    ("chart", "values", "view", "change", "window"),
    [
        pytest.param(
            {},
            _KENYA_YEARS,
            _YEARS_VIEW,
            {"derivation": "percent_change", "basis": ["2021", "2022"]},
            {"start": "2021", "end": "2022"},
            id="fixed-years",
        ),
        pytest.param(
            {},
            _KENYA_YEARS,
            {**_YEARS_VIEW, "rolling": True},
            {"derivation": "percent_change", "basis": _LATEST_ENDS},
            None,
            id="rolling",
        ),
        pytest.param(
            {"latest_periods": 3},
            _KENYA_YEARS,
            _YEARS_VIEW,
            {"derivation": "percent_change", "basis": list(latest_window(3).values())},
            latest_window(3),
            id="latest-three",
        ),
        pytest.param(
            {"latest_periods": 1},
            _KENYA_YEARS,
            _YEARS_VIEW,
            None,
            latest_window(1),
            id="latest-one",
        ),
        pytest.param(
            {},
            {"K": {"2015/2022": 0.2}},
            {**WIDE_VIEW, "coverage": ["2015/2022", "2015/2022"]},
            None,
            None,
            id="one-span",
        ),
        pytest.param(
            {},
            _KENYA_YEARS,
            _SHARE_VIEW,
            {"derivation": "difference", "basis": ["2021", "2022"]},
            {"start": "2021", "end": "2022"},
            id="share",
        ),
    ],
)
async def test_a_stat_card_states_dfos_default_change(
    monkeypatch: pytest.MonkeyPatch,
    chart: dict[str, Any],
    values: dict[str, dict[str, float]],
    view: dict[str, Any],
    change: dict[str, Any] | None,
    window: dict[str, Any] | None,
) -> None:
    """A stat card states the change `/mcp`'s headline states: over several fixed
    years from the year before the one drawn, held at both by its window, with the
    title naming the year drawn; on a rolling frame from the period before the
    latest; over `latest_periods` between the window's ends. A window of the latest
    period alone, and a frame of one span, state none. A share states its change in
    points."""
    executor, _ = await _draw_wide(
        monkeypatch,
        RowFrames(values, unit="Percent" if view is _SHARE_VIEW else "USDollar"),
        providers=1,
        view=view,
        type="stat_card",
        select_json=_KENYA_SELECT,
        **chart,
    )

    (intent,) = _intents(executor)
    assert (intent.get("change"), intent.get("window")) == (change, window)
    if chart == {} and not view.get("rolling") and change is not None:
        assert intent["title"] == "Aid to Kenya, 2022"


# A growth frame registered as the change of the wide frame, over one span.
_GROWTH_REF = {"spec_id": "ops_" + "d" * 32, "content_version": "cv_" + "d" * 32}
_GROWTH_VIEW: dict[str, Any] = {**WIDE_VIEW, "coverage": ["2015/2022", "2015/2022"]}


@pytest.mark.parametrize("same_call", [True, False], ids=["one-call", "value-first"])
async def test_a_value_card_states_no_change_where_the_plan_computed_it(
    monkeypatch: pytest.MonkeyPatch, same_call: bool
) -> None:
    """A plan that returns a value and its growth registers the growth frame as the
    change of the value's frame (`change_of`), so a stat card of the value states no
    change of its own, drawn beside the growth card or in a call before it."""
    monkeypatch.setattr(frame_rows, "get_frame_store", lambda: RowFrames(_KENYA_YEARS))
    executor = WideFrameExecutor(providers=1, view=copy.deepcopy(_YEARS_VIEW))
    tools, ctx = _tools(executor=executor)
    await tools["fetch"](SPEC_LIFE, ctx)
    value, growth = frame_id_for(WIDE_REF), frame_id_for(_GROWTH_REF)
    register_frames(ctx.state, [(_GROWTH_REF, _GROWTH_VIEW, None)], changes={growth: value})
    cards = [
        _wide_chart(type="stat_card", select_json=_KENYA_SELECT),
        _wide_chart(frame=growth, type="stat_card", select_json=_KENYA_SELECT),
    ]

    if same_call:
        await tools["make_charts"](cards, ctx)
    else:
        for card in cards:
            await tools["make_charts"]([card], ctx)

    assert [(intent["frame_ref"], intent.get("change")) for intent in _intents(executor)] == [
        (WIDE_REF, None),
        (_GROWTH_REF, None),
    ]


async def test_a_value_card_drawn_with_its_change_is_read_once_the_plan_computes_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stat card drawn with DFO's default change, asked for again in a later turn
    once a plan registered the growth of its frame (`change_of`), is the card on the
    canvas: it is read from there and no copy without the change is written."""
    monkeypatch.setattr(frame_rows, "get_frame_store", lambda: RowFrames(_KENYA_YEARS))
    executor, tools, ctx = _landing_tools(
        WideFrameExecutor(providers=1, view=copy.deepcopy(_YEARS_VIEW))
    )
    await tools["fetch"](SPEC_LIFE, ctx)
    card = _wide_chart(type="stat_card", select_json=_KENYA_SELECT)
    (first,) = (await tools["make_charts"]([card], ctx))["charts"]
    assert "error" not in first
    ctx.turn_id = "turn-2"
    value, growth = frame_id_for(WIDE_REF), frame_id_for(_GROWTH_REF)
    register_frames(ctx.state, [(_GROWTH_REF, _GROWTH_VIEW, None)], changes={growth: value})

    (again,) = (await tools["make_charts"]([card], ctx))["charts"]

    assert "already_on_canvas" in again
    assert ["change" in intent for intent in _intents(executor.executor)] == [True]


class _ChangeRefused(WideFrameExecutor):
    """Refuses a write whose intent states a change with `refusal`, as presentation-mcp
    answers dfo-apis' refusal, and any other write as the wide platform does."""

    def __init__(self, refusal: dict[str, Any], **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.change_refusal = refusal

    async def __call__(self, *, tool: str, args: dict[str, Any], on_progress: Any = None):
        if tool == "write_component" and "change" in args["intent"]:
            self.calls.append((tool, args))
            return {"outcome": "refusal", "refusal": self.change_refusal}
        return await super().__call__(tool=tool, args=args, on_progress=on_progress)


def _platform_refused(error: str, pointer: str) -> dict[str, Any]:
    """dfo-apis' refusal `error` at `pointer`, as `harness.mcp_client` reads
    presentation-mcp's answer."""
    refusal = Refusal(
        error=error, retry=RetryMode.CORRECT_AND_RETRY, detail="refused", pointer=pointer
    )
    result = presentation_server._refusal_result(refusal, tool="write_component")
    return _presentation_refusal_outcome(result.structured_content, result.meta, fallback_text="")[
        "refusal"
    ]


_CLOSED_WINDOW = {
    "code": "relative_period_on_closed_window",
    "retry_mode": "correct_and_retry",
    "message": "closed",
}


@pytest.mark.parametrize(
    ("refusal", "chart", "retried"),
    [
        pytest.param(
            _platform_refused("constraint_violation", "/change/basis"),
            {},
            True,
            id="basis-unobserved",
        ),
        pytest.param(
            _platform_refused("binding_invalid", "/change/basis"),
            {},
            True,
            id="basis-outside-frame",
        ),
        pytest.param(
            _platform_refused("binding_invalid", "/select/financingProvider"),
            {},
            False,
            id="select",
        ),
        pytest.param(
            _platform_refused("schema_invalid", "/change/derivation"),
            {},
            False,
            id="schema-invalid",
        ),
        pytest.param(_CLOSED_WINDOW, {}, True, id="closed-window"),
        pytest.param(
            _CLOSED_WINDOW, {"latest_periods": 3}, False, id="closed-window-relative-window"
        ),
        pytest.param(
            {"code": "stored_card_unreadable", "component_id": "cmp_lost"},
            {},
            False,
            id="stored-card-unreadable",
        ),
    ],
)
async def test_a_stat_card_whose_change_the_platform_refuses_is_written_without_it(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    refusal: dict[str, Any],
    chart: dict[str, Any],
    retried: bool,
) -> None:
    """A write refused at the change, or for a relative period on a closed window
    where the card's window counts nothing from the latest, is sent once more with
    no change, with a warning, and lands. Any other refusal stands with no second
    write. The retried card asked for again is read from the canvas."""
    monkeypatch.setattr(frame_rows, "get_frame_store", lambda: RowFrames(_KENYA_YEARS))
    view = {**_YEARS_VIEW, "rolling": True}
    executor, tools, ctx = _landing_tools(_ChangeRefused(refusal, providers=1, view=view))
    await tools["fetch"](SPEC_LIFE, ctx)
    card = _wide_chart(type="stat_card", select_json=_KENYA_SELECT, **chart)

    with caplog.at_level(logging.WARNING, logger="harness.orchestrator_tools"):
        (drawn,) = (await tools["make_charts"]([card], ctx))["charts"]

    intents = _intents(executor.executor)
    assert ["change" in intent for intent in intents] == ([True, False] if retried else [True])
    retries = [r for r in caplog.records if "refused the change" in r.getMessage()]
    assert (len(retries), "error" in drawn) == ((1, False) if retried else (0, True))
    if retried:
        assert retries[0].levelno == logging.WARNING
        (again,) = (await tools["make_charts"]([card], ctx))["charts"]
        assert "already_on_canvas" in again
        assert len(_intents(executor.executor)) == 2


@pytest.mark.parametrize(
    ("refusal", "statuses"),
    [
        pytest.param(
            _platform_refused("constraint_violation", "/change/basis"),
            [StepStatus.COMPLETE],
            id="retried",
        ),
        pytest.param(
            _platform_refused("binding_invalid", "/select/financingProvider"),
            [StepStatus.FAILED],
            id="refused",
        ),
    ],
)
async def test_studio_shows_a_retried_stat_card_as_one_drawn_step(
    monkeypatch: pytest.MonkeyPatch, refusal: dict[str, Any], statuses: list[StepStatus]
) -> None:
    """Through Studio's recording executor, a stat card written once more without
    the change the platform refused shows in Activity as the one card drawn, with
    no failed step for the refused write. A refusal that stands still shows as
    failed."""
    monkeypatch.setattr(frame_rows, "get_frame_store", lambda: RowFrames(_KENYA_YEARS))
    current_conversation_id.set("c1")
    segment = object()
    current_segment.set(segment)
    view = {**_YEARS_VIEW, "rolling": True}
    recorder = _RecordingExecutor(
        _ChangeRefused(refusal, providers=1, view=view), store=unconnected_store()
    )
    recorder.open_segment("c1", segment)
    translator = _Translator(
        conversation=ConversationState(conversation_id="c1"), recorder=recorder
    )

    async def held(*_: Any, **__: Any) -> str:
        return "held"

    # The card lands on no store: this test reads only the Activity steps.
    monkeypatch.setattr(translator, "_land", held)
    tools, ctx = _tools(executor=recorder)
    await tools["fetch"](SPEC_LIFE, ctx)
    await tools["make_charts"]([_wide_chart(type="stat_card", select_json=_KENYA_SELECT)], ctx)

    frames = await translator._drain_recorder()

    steps = [frame for frame in frames if getattr(frame, "event", None) == "activity.step"]
    assert [(step.tool, step.status) for step in steps] == [
        ("write_component", status) for status in statuses
    ]


async def test_a_change_the_platform_leaves_out_lands_once_with_its_caveat_alone(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A rolling key number whose latest period holds no value is stored by the platform
    without its change and with a `change_left_out` caveat. The card lands from that one
    write, and `make_charts` adds no sentence of its own about the change."""
    monkeypatch.setattr(frame_rows, "get_frame_store", lambda: RowFrames(_KENYA_YEARS))
    executor = WideFrameExecutor(providers=1, view={**_YEARS_VIEW, "rolling": True})
    caveat = {
        "kind": "change_left_out",
        "periods": ["2023"],
        "reason": "basis_unobserved",
        "text": "The change from 2022 to 2023 is left out: 2023 has no value.",
    }
    executor.written["payload"]["description"] = {"caveats": [caveat]}
    tools, ctx = _tools(executor=executor)
    await tools["fetch"](SPEC_LIFE, ctx)

    with caplog.at_level(logging.WARNING, logger="harness.orchestrator_tools"):
        result = await tools["make_charts"](
            [_wide_chart(type="stat_card", select_json=_KENYA_SELECT)], ctx
        )

    (intent,) = _intents(executor)
    assert "change" in intent
    assert len(executor.landed) == 1
    (card,) = result["charts"]
    assert "error" not in card and "note" not in card
    assert not [r for r in caplog.records if "refused the change" in r.getMessage()]


async def test_a_key_number_drawn_with_no_change_is_read_from_the_canvas(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stat card on a frame of several fixed years drawn before stat cards stated a
    change, stored with no change and no window, is the card asked for again: it is
    read from the canvas and no copy is written."""
    card = _wide_chart(type="stat_card", select_json=_KENYA_SELECT)
    drawn, _ = await _draw_wide(
        monkeypatch, RowFrames(_KENYA_YEARS), providers=1, view=_YEARS_VIEW, **card
    )
    (written,) = _intents(drawn)
    assert "change" in written
    old = {key: value for key, value in written.items() if key not in ("change", "window")}
    executor = WideFrameExecutor(providers=1, view=copy.deepcopy(_YEARS_VIEW))
    held = {
        "component_id": executor.written["component_id"],
        "revision": executor.written["revision"],
        "intent": old,
    }
    tools, ctx = _tools(executor=executor, canvas_cards=lambda: [held])
    await tools["fetch"](SPEC_LIFE, ctx)

    (again,) = (await tools["make_charts"]([card], ctx))["charts"]

    assert "already_on_canvas" in again
    assert _intents(executor) == []


# A whole naming more donors than fit beside the subject in a title of 120 characters.
_LONG_WHOLE = (
    "from the United States, Saint Vincent and the Grenadines, the Democratic Republic of the "
    "Congo and the Central African Republic"
)


@pytest.mark.parametrize(
    ("title", "whole", "drawn"),
    [
        (
            "US share of aid to Kenya",
            "from official donors (DAC)",
            "US share of aid to Kenya, of the total from official donors (DAC), 2023 to 2025",
        ),
        (
            "US share of aid to Kenya",
            "from every donor",
            "US share of aid to Kenya, of the total from every donor, 2023 to 2025",
        ),
        # A title copied from a card of shares states the whole and the period once.
        (
            "US share of aid to Kenya, of the total from every donor, 2023 to 2025",
            "from every donor",
            "US share of aid to Kenya, of the total from every donor, 2023 to 2025",
        ),
        # A whole too long for the title is stated in the card's note.
        ("US share of aid to Kenya", _LONG_WHOLE, "US share of aid to Kenya, 2023 to 2025"),
    ],
    ids=["dac_donors", "all_donors", "copied", "long_whole"],
)
async def test_make_charts_writes_the_whole_a_card_of_shares_divides_by_into_its_title(
    monkeypatch: pytest.MonkeyPatch, title: str, whole: str, drawn: str
) -> None:
    """A frame a plan handed back with the whole its shares divide by
    (`plan_display.share_wholes`) is drawn with that whole in the card's
    title, before the period, or in its note when the title of 120
    characters cannot hold it beside the subject."""
    monkeypatch.setattr(frame_rows, "get_frame_store", lambda: RowFrames(TEN_PROVIDERS))
    executor = WideFrameExecutor(providers=10, view=copy.deepcopy(TEN_VIEW))
    tools, ctx = _tools(executor=executor)
    hand_back = HandBack(executor)
    await hand_back.describe(WIDE_REF, tool="share_of", store_ref=None, whole=whole)
    hand_back.listing(ctx.state, None)

    result = await tools["make_charts"]([_wide_chart(title=title)], ctx)

    (intent,) = _intents(executor)
    (entry,) = result["charts"]
    assert intent["title"] == entry["title"] == drawn
    assert (whole in drawn) != (whole in entry.get("note", ""))


async def test_a_card_whose_frame_is_unread_names_no_period(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stat card's period is its value's, read from the frame's rows, so a
    frame the store does not hold gives none, and no period is guessed."""
    executor, _ = await _draw_wide(
        monkeypatch,
        HeldFrames(held=False),
        providers=10,
        view=TEN_VIEW,
        type="stat_card",
        select_json=_ten_select("C"),
    )

    (intent,) = _intents(executor)
    assert (intent["title"], intent.get("window")) == ("Aid to Kenya", None)


@pytest.mark.parametrize(
    ("title", "named"),
    [
        ("Aid to Kenya (2025)", "2025"),
        ("Aid to Kenya in 2024", "2024"),
        ("Aid to Kenya, 2023 to 2025", "2023"),
    ],
)
async def test_make_charts_refuses_a_title_naming_a_year_of_its_frame(
    monkeypatch: pytest.MonkeyPatch, title: str, named: str
) -> None:
    """Under a cap of two, the two largest of ten are ranked at 2023, the year
    half of them hold. A title naming any year of the frame, 2025 the latest
    included, is refused before a write, so no card states two periods; the
    subject alone is drawn with the cut's period once."""
    admit(monkeypatch, dataclasses.replace(LIMITS, series_per_component=2))
    monkeypatch.setattr(frame_rows, "get_frame_store", lambda: RowFrames(TEN_PROVIDERS))
    executor = BarPlatform(TEN_PROVIDERS)
    executor.view = copy.deepcopy(TEN_VIEW)
    tools, ctx = _tools(executor=executor)
    await tools["fetch"](SPEC_LIFE, ctx)

    refused = await tools["make_charts"]([_wide_chart(type="bar_chart", title=title)], ctx)
    drawn = await tools["make_charts"]([_wide_chart(type="bar_chart")], ctx)

    (entry,) = refused["charts"]
    assert _stated(entry) == ("title_names_period", "correct_and_retry")
    assert entry["fix"] == {"period": named}
    (intent,) = _intents(executor)
    assert (
        intent["title"] == drawn["charts"][0]["title"] == "Aid to Kenya (2 largest of 10 in 2023)"
    )


async def test_make_charts_draws_a_title_naming_a_year_outside_its_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A year the frame does not cover is no period of the card."""
    executor, _ = await _draw_wide(
        monkeypatch, RowFrames(TEN_PROVIDERS), providers=10, view=TEN_VIEW, title="Agenda 2030"
    )

    (intent,) = _intents(executor)
    assert intent["title"] == "Agenda 2030, 2023 to 2025"


async def test_a_cut_bar_chart_draws_every_bar_at_the_period_in_its_title(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A and B share 2024 as well, the period apis draws two bars at when
    no window names another. The payload holds their 2023 values."""
    executor = await _draw_ten(monkeypatch)

    (payload,) = executor.payloads
    bars = {series["id"]: series["points"] for series in payload["component"]["series"]}
    assert bars == {
        "A": [{"period": "2023", "value": 100.0}],
        "B": [{"period": "2023", "value": 90.0}],
    }
    assert payload["component"]["title"]["text"].endswith("in 2023)")


def _kind_reads(executor: FakeExecutor) -> int:
    return sum(
        tool == "get_data" and bool(args.get("place_types")) for tool, args in executor.calls
    )


async def test_make_charts_reads_a_frames_kinds_once_a_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Three over-cap charts of one frame, over two calls, ask the retrieval
    for its members' kinds once."""
    monkeypatch.setattr(frame_rows, "get_frame_store", HeldFrames)
    executor = WideFrameExecutor()
    tools, ctx = _tools(executor=executor)
    await tools["fetch"](SPEC_LIFE, ctx)

    await tools["make_charts"]([_wide_chart(), _wide_chart(type="bar_chart")], ctx)
    await tools["make_charts"]([_wide_chart(type="line_chart")], ctx)

    assert _writes(executor) == 3
    assert _kind_reads(executor) == 1


class KindReadFails(WideFrameExecutor):
    """The retrieval asked again with `place_types` fails as `failure` says,
    until `failure` is None."""

    def __init__(self, failure: str | None) -> None:
        super().__init__()
        self.failure = failure

    async def __call__(self, *, tool: str, args: dict[str, Any], on_progress: Any = None):
        if self.failure is not None and tool == "get_data" and args.get("place_types"):
            self.calls.append((tool, args))
            if self.failure == "refused":
                return {"outcome": "refusal", "refusal": {"code": "service_unavailable"}}
            code = REQUEST_TIMEOUT if self.failure == "timed_out" else CONNECTION_CLOSED
            raise MCPError(code=code, message="get_data did not answer")
        return await super().__call__(tool=tool, args=args, on_progress=on_progress)


@pytest.mark.parametrize("failure", ["timed_out", "closed", "refused"])
async def test_make_charts_refuses_a_cut_whose_kind_read_failed(
    monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    """A select counted over the cap whose cut cannot learn which members are
    group totals is refused `show_over_cap` before any write. A failed read is
    not kept, so the same chart drawn again reads again and is cut."""
    monkeypatch.setattr(frame_rows, "get_frame_store", HeldFrames)
    executor = KindReadFails(failure)
    tools, ctx = _tools(executor=executor)
    await tools["fetch"](SPEC_LIFE, ctx)

    result = await tools["make_charts"]([_wide_chart(), _wide_chart(type="bar_chart")], ctx)

    assert [_stated(entry) for entry in result["charts"]] == [
        ("show_over_cap", "correct_and_retry")
    ] * 2
    assert _writes(executor) == 0
    assert _kind_reads(executor) == 2

    executor.failure = None
    retried = await tools["make_charts"]([_wide_chart()], ctx)

    assert "error" not in retried["charts"][0]
    assert _writes(executor) == 1


@pytest.mark.parametrize(
    "periods",
    [[str(1990 + number) for number in range(30)], ["2015/2019", "2020/2024"] * 15],
    ids=["a_year_each", "two_spans"],
)
async def test_make_charts_refuses_a_cut_whose_members_share_no_period(
    monkeypatch: pytest.MonkeyPatch, periods: list[str]
) -> None:
    """Thirty providers each report a year of their own, so no year is held
    by half of them, or they hold two spans, which have no latest. No period
    is chosen in its place: thirty bars are over the cap, so the chart is
    refused `show_over_cap` before any write."""
    values = {f"donor/{number:02d}": {periods[number]: 1.0} for number in range(30)}

    executor, result = await _draw_wide(monkeypatch, RowFrames(values), type="bar_chart")

    assert result["charts"][0]["code"] == "show_over_cap"
    assert _writes(executor) == 0


@pytest.mark.parametrize(
    ("type_", "providers", "window", "period"),
    [
        # A bar chart takes no `order.period`; its window holds the cut's period.
        ("bar_chart", 30, {"start": "2020/2024", "end": "2020/2024"}, None),
        ("table", 30, None, "2020/2024"),
        # Twenty bars are under the cap: nothing is cut, ordered or pinned.
        ("bar_chart", 20, None, None),
    ],
)
async def test_make_charts_cuts_a_frame_of_one_span_at_that_span(
    monkeypatch: pytest.MonkeyPatch,
    type_: str,
    providers: int,
    window: dict[str, str] | None,
    period: str | None,
) -> None:
    """Thirty providers each hold the one period 2020/2024, so the largest
    are chosen at it and the title names it. A cut bar chart is written with
    a window of that period, whose title and members are of it, though the
    frame holds no other. A cut table and a bar chart under the cap carry
    none."""
    values = {f"donor/{number:02d}": {"2020/2024": float(number)} for number in range(providers)}
    view = {**WIDE_VIEW, "coverage": ["2020/2024", "2020/2024"]}

    executor, _ = await _draw_wide(
        monkeypatch, RowFrames(values), providers=providers, view=view, type=type_
    )

    (intent,) = _intents(executor)
    if providers > LIMITS.series_per_component:
        assert intent["title"] == "Aid to Kenya (24 largest of 30 in 2020/2024)"
        assert intent["select"]["financingProvider"] == [f"donor/{n:02d}" for n in range(29, 5, -1)]
        largest_first = {"by": "value", "direction": "descending"}
        assert intent["order"] == largest_first | ({} if period is None else {"period": period})
    else:
        assert "order" not in intent
        assert (intent["title"], intent["select"]) == (
            "Aid to Kenya, 2020 to 2024",
            {"financingRecipient": "country/KEN"},
        )
    assert intent.get("window") == window


_SPAN_VIEW = {**WIDE_VIEW, "coverage": ["2020/2024", "2020/2024"]}
_SPAN_VALUES = {f"donor/{number:02d}": {"2020/2024": float(number)} for number in range(3)}


async def test_make_charts_refuses_a_bar_of_one_series_on_a_frame_of_one_span(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A bar chart binding one provider draws its one series one bar a period, and
    every row covers the one period 2020/2024, so dfo-apis would refuse it: it is
    refused `frame_holds_one_span` naming the type, before any write."""
    select = {"financingRecipient": "country/KEN", "financingProvider": "donor/01"}

    executor, result = await _draw_wide(
        monkeypatch,
        RowFrames(_SPAN_VALUES),
        providers=3,
        view=_SPAN_VIEW,
        type="bar_chart",
        select_json=json.dumps(select),
    )

    (chart,) = result["charts"]
    assert chart["code"] == HarnessCode.FRAME_HOLDS_ONE_SPAN
    assert _writes(executor) == 0


@pytest.mark.parametrize(
    ("periods", "said"),
    [pytest.param(4, True, id="four"), pytest.param(1, False, id="latest-only")],
)
async def test_make_charts_leaves_latest_periods_out_on_a_frame_of_one_span(
    monkeypatch: pytest.MonkeyPatch, periods: int, said: bool
) -> None:
    """The latest four periods of a frame whose rows all cover 2020/2024 reach that
    span, so the card is written with no window, which dfo-apis would refuse, and
    titled with the span; its entry tells the model the latest_periods were left
    out. The latest period alone is what the frame draws, so it tells nothing."""
    select = {"financingRecipient": "country/KEN", "financingProvider": ["donor/00", "donor/01"]}

    executor, result = await _draw_wide(
        monkeypatch,
        RowFrames(_SPAN_VALUES),
        providers=3,
        view=_SPAN_VIEW,
        type="bar_chart",
        select_json=json.dumps(select),
        latest_periods=periods,
    )

    (intent,) = _intents(executor)
    assert "window" not in intent
    assert intent["title"] == "Aid to Kenya, 2020 to 2024"
    (chart,) = result["charts"]
    assert ("latest_periods" in chart.get("note", "")) is said


async def test_make_charts_holds_a_frames_rows_until_its_ranking_thread_returns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The ranking runs in a worker thread. Cancelling the turn while it runs
    leaves the frame's rows claimed, and they are given back once the thread
    returns."""
    budget = RowBudget(max_rows=1_000)
    monkeypatch.setattr(frame_rows, "row_budget", lambda: budget)
    monkeypatch.setattr(frame_rows, "get_frame_store", lambda: HeldFrames(carried=True))
    ranking, finish = threading.Event(), threading.Event()
    threads: list[threading.Thread] = []

    def held_ranking(**_: Any) -> None:
        threads.append(threading.current_thread())
        ranking.set()
        finish.wait(timeout=5)

    monkeypatch.setattr(frame_rows, "top_members", held_ranking)
    tools, ctx = _tools(executor=WideFrameExecutor())
    await tools["fetch"](SPEC_LIFE, ctx)
    try:
        drawing = asyncio.ensure_future(tools["make_charts"]([_wide_chart()], ctx))
        await asyncio.to_thread(ranking.wait, 5)
        assert threads and threads[0] is not threading.main_thread()
        assert budget.in_flight == 60

        drawing.cancel()
        with pytest.raises(asyncio.CancelledError):
            await drawing
        assert budget.in_flight == 60
    finally:
        finish.set()
    async with asyncio.timeout(5):
        while budget.in_flight:
            await asyncio.sleep(0.01)


@pytest.mark.parametrize(
    ("role", "carried"),
    [("financingProvider", False), ("financingProvider", True), ("observationAbout", True)],
    ids=["kinds_asked_again", "kinds_carried", "place_types_carried"],
)
async def test_make_charts_ranks_parties_only_over_the_cap(
    monkeypatch: pytest.MonkeyPatch, role: str, carried: bool
) -> None:
    """Group totals (the largest values here) are left out of the top N, and
    out of its count, by the kind apis serves for the same retrieval; the
    chart is drawn on the frame the model chose. A frame whose rows carry the
    kind or type column is ranked from those rows, with no second retrieval.
    That means parties among totals, or countries typed `Country` and
    `Country,Place` among places that are not countries."""
    totals = frozenset(f"donor/{number:02d}" for number in range(25, 30))
    view = copy.deepcopy(WIDE_VIEW)
    view["dimensions"][1]["name"] = role
    store = HeldFrames(totals=totals, role=role, carried=carried)

    executor, result = await _draw_wide(monkeypatch, store, view=view, type="table")

    (intent,) = _intents(executor)
    assert intent["frame_ref"] == WIDE_REF
    assert intent["select"][role] == [f"donor/{number:02d}" for number in range(24, 0, -1)]
    assert intent["title"] == "Aid to Kenya, 2023 to 2024 (24 largest of 25 in 2024)"
    assert "another level: 5." in result["charts"][0]["note"]
    assert _kind_reads(executor) == (0 if carried else 1)


# The scope the wide retrieval's mint record states.
_WIDE_SCOPE = {"financingRecipient": ["country/KEN"]}
# The kind read of the wide retrieval, as its mint record states it.
_WIDE_KIND_READ = {"spec_id": SPEC_AID, "scope": _WIDE_SCOPE, "place_types": True}


@pytest.mark.parametrize(
    ("spec_id", "stored", "asked"),
    [
        (SPEC_AID, {}, {"spec_id": SPEC_AID, "place_types": True}),
        (
            SPEC_AID,
            {"store_ref": {"spec_id": SPEC_AID, "content_version": None}},
            {"spec_id": SPEC_AID, "place_types": True},
        ),
        (
            SPEC_AID,
            {"fetch_args": {"spec_id": SPEC_AID, "scope": _WIDE_SCOPE}},
            _WIDE_KIND_READ,
        ),
        ("ops_" + "e" * 32, {}, None),
    ],
    ids=["plan_step_frame", "store_pair_unstated", "fetched_frame", "analysis_result"],
)
async def test_make_charts_reads_the_kinds_of_a_frame_with_no_store_pair_by_its_fetch_or_spec(
    monkeypatch: pytest.MonkeyPatch,
    spec_id: str,
    stored: dict[str, Any],
    asked: dict[str, Any] | None,
) -> None:
    """A frame with no complete store pair names no mint record, so its kinds are read
    by asking its fetch again, scope included. A frame a plan step registered carries
    no fetch arguments: its kinds are read from its spec alone. An analysis result,
    which no retrieval serves, is not narrowed. An entry that states no store pair, or
    one with a member missing, is read from the store by its own pair."""
    monkeypatch.setattr(frame_rows, "get_frame_store", lambda: HeldFrames(wide=WIDE_REF))
    executor = WideFrameExecutor()
    tools, ctx = _tools(executor=executor)
    ref = {**WIDE_REF, "spec_id": spec_id}
    ctx.state[ORCHESTRATOR_FRAMES_KEY] = {
        "fplan": {"ref": ref, "view": copy.deepcopy(WIDE_VIEW), **stored}
    }
    select = json.dumps({"financingRecipient": "country/KEN"})

    result = await tools["make_charts"](
        [{"frame": "fplan", "type": "table", "title": "t", "select_json": select}], ctx
    )

    calls = [args for tool, args in executor.calls if tool == "get_data"]
    if asked is None:
        assert calls == []
        assert "error" in result["charts"][0]
    else:
        assert calls == [asked]
        assert result["charts"][0]["title"] == "t, 2023 to 2024 (24 largest of 30 in 2024)"


# The row budget of a kinds read's faults; the rows other reads hold of it while a
# chart is drawn under `no-budget`; and the rows of the kinds read's frame under each
# budget fault: within the budget but over its free rows, and over the whole budget.
_KINDS_BUDGET = 1_000
_HELD_ROWS = 900
_BUDGET_ROWS = {"no-budget": 500, "no-budget-ever": 2_000}


class _KindsServedAs(HeldFrames):
    """`HeldFrames`, whose frame of the kinds read of the wide retrieval (under
    `KINDS_STORE_REF`) is served as `fault` says: from a dataset version that no longer
    holds `donor/29` (`moved-on`), with no kind column (`no-kind-column`), with more rows
    than `_KINDS_BUDGET` leaves free (`no-budget`) or holds at all (`no-budget-ever`), or
    failing with a store error that may pass (`store-failed`) or that the same pair
    meets again (`store-failed-for-good`)."""

    def __init__(self, fault: str) -> None:
        super().__init__()
        self.fault = fault

    async def open(self, ref: Any) -> SimpleNamespace | None:
        if ref.content_version != KINDS_STORE_REF["content_version"]:
            return await super().open(ref)
        if self.fault == "moved-on":
            return await HeldFrames(providers=29).open(ref)
        if self.fault == "no-kind-column":
            return await super().open(SimpleNamespace(content_version=self.wide_cv))
        if self.fault in _BUDGET_ROWS:
            return SimpleNamespace(num_rows=_BUDGET_ROWS[self.fault], read=None)
        if self.fault == "store-failed":
            raise OSError("connection reset")
        if self.fault == "store-failed-for-good":
            raise FrameIntegrityError(FrameRef(**KINDS_STORE_REF), reason="sha256 mismatch")
        return await super().open(ref)


class _KindsRefusedForNow(WideFrameExecutor):
    """`WideFrameExecutor`, which with `refuse_kinds` refuses a kinds read's `get_data`
    for now, as a mint still running is."""

    refuse_kinds = False

    async def __call__(self, *, tool: str, args: dict[str, Any], on_progress: Any = None):
        if self.refuse_kinds and tool == "get_data" and args.get("place_types"):
            self.calls.append((tool, args))
            refusal = {"code": "mint_busy", "retry_mode": RetryMode.RETRY_AFTER_DELAY.value}
            return {"outcome": "refused", "refusal": refusal}
        return await super().__call__(tool=tool, args=args, on_progress=on_progress)


# The refusals of a chart whose kinds read failed: to call again after a wait, as one
# the turn has no time left for, and as a chart no ranking cuts.
_RETRY = (HarnessCode.TRANSIENT_UNAVAILABLE, RetryMode.RETRY_AFTER_DELAY)
_TURN_SPENT = (HarnessCode.DEADLINE_EXCEEDED, RetryMode.DO_NOT_RETRY)
_UNCUT = (HarnessCode.SHOW_OVER_CAP, RetryMode.CORRECT_AND_RETRY)


@pytest.mark.parametrize(
    ("fault", "refused"),
    [
        ("record-unread", _RETRY),
        ("refused-for-now", _RETRY),
        ("no-budget", _RETRY),
        ("store-failed", _RETRY),
        ("out-of-time", _TURN_SPENT),
        ("no-budget-ever", _UNCUT),
        ("store-failed-for-good", _UNCUT),
        ("moved-on", _UNCUT),
        ("no-kind-column", _UNCUT),
    ],
)
async def test_a_kinds_read_that_fails_refuses_the_chart_by_whether_a_repeat_can_cut(
    monkeypatch: pytest.MonkeyPatch, fault: str, refused: tuple[str, str]
) -> None:
    """A table of thirty providers on a dataset frame whose rows carry no kinds needs
    them read for its cut. A read that fails for now refuses the chart as one to call
    again, as `/mcp` refuses it: its mint record unread just now, its `get_data`
    refused for now, or its served frame unread for rows other reads hold or a store
    error that may pass. With no time left in the turn it is refused as the turn's spent
    time is stated. A served frame larger than the whole row budget, a store error the
    same pair meets again, a read of a dataset that has moved on, which leaves a member
    out, and a read that gives the role no kinds refuse it as a chart no ranking cuts."""
    store = _KindsServedAs(fault)
    budget = RowBudget(max_rows=_KINDS_BUDGET)
    monkeypatch.setattr(frame_rows, "row_budget", lambda: budget)
    if fault == "record-unread":

        async def unread(*_: Any, **__: Any) -> Any:
            return verdict_of(StoreUnread())

        monkeypatch.setattr(frame_rows, "frame_verdict", unread)
    if fault == "out-of-time":
        monkeypatch.setattr(orchestrator_tools, "turn_time_left", lambda: 0.0)
    monkeypatch.setattr(frame_rows, "get_frame_store", lambda: store)
    executor = _KindsRefusedForNow(view=copy.deepcopy(WIDE_VIEW))
    tools, ctx = _tools(executor=executor)
    await tools["fetch"](SPEC_LIFE, ctx)
    executor.refuse_kinds = fault == "refused-for-now"
    held = budget.claim(_HELD_ROWS if fault == "no-budget" else 0)
    try:
        result = await tools["make_charts"]([_wide_chart()], ctx)
    finally:
        held.release()

    (chart,) = result["charts"]
    assert _intents(executor) == []
    assert (chart["code"], chart["retry_mode"]) == refused
    if refused == _UNCUT:
        assert "give no ranking" in chart["error"]


@pytest.mark.parametrize(
    ("providers", "listed", "left_s", "outcome"),
    [
        (10, False, None, "drawn"),
        (30, True, None, "offered"),
        (30, True, 0.0, "turn_spent"),
    ],
    ids=["under-cap", "listed-over-cap", "listed-over-cap-no-time"],
)
async def test_a_chart_reads_its_frames_record_only_when_a_cut_may_need_it(
    monkeypatch: pytest.MonkeyPatch,
    providers: int,
    listed: bool,
    left_s: float | None,
    outcome: str,
) -> None:
    """Whether a dataset frame's members' kinds can be read is read from its mint
    record only when a chart lists more members of a typed role than it draws, whose
    offer to leave the list out depends on it, and within the turn's time: a table under
    its cap reads no record, and one over it with no time left in the turn is refused
    as the turn's spent time is stated."""
    held = HeldFrames(providers=providers)
    monkeypatch.setattr(frame_rows, "get_frame_store", lambda: held)
    monkeypatch.setattr(orchestrator_tools, "turn_time_left", lambda: left_s)
    executor = WideFrameExecutor(providers=providers, view=copy.deepcopy(WIDE_VIEW))
    frame = {"ref": WIDE_REF, "view": executor.view, "store_ref": WIDE_STORE_REF}
    state = {ORCHESTRATOR_FRAMES_KEY: {frame_id_for(WIDE_REF): frame}}
    chart = orchestrator_tools.Chart.model_validate(_wide_chart())
    select: dict[str, Any] = {"financingRecipient": "country/KEN"}
    if listed:
        select["financingProvider"] = [f"donor/{number:02d}" for number in range(providers)]

    with frame_rows.frame_reads_once():
        decided = await orchestrator_tools._decided(
            chart, orchestrator_tools._chart_request(chart, select), frame, state, executor
        )

    if outcome == "drawn":
        assert isinstance(decided, ChartIntent), decided
        assert executor.retrieved == []
        return
    assert isinstance(decided, ChartRefusal), decided
    if outcome == "offered":
        assert executor.retrieved == [WIDE_STORE_REF]
        assert decided.cuts_without_show is True
        return
    assert executor.retrieved == []
    assert decided.refusal["code"] == HarnessCode.DEADLINE_EXCEEDED


async def test_make_charts_cut_title_carries_one_suffix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A chart titled with the title of a card already cut, as the model copies
    it from the first card's result, ends in one suffix."""
    cut = "Aid to Kenya, 2023 to 2024 (24 largest of 30 in 2024)"

    executor, _ = await _draw_wide(monkeypatch, HeldFrames(), type="table", title=cut)

    (intent,) = _intents(executor)
    assert intent["title"] == cut


class Landing:
    """`executor`, each card it writes given an id of its own and landed on
    `state`'s canvas with the intent it was written from, as the Studio
    translator lands it. `describe_component` reads a card back as
    presentation-mcp gives its head revision, or answers `described` when
    set."""

    def __init__(self, executor: FakeExecutor, state: ConversationState) -> None:
        self.executor = executor
        self.state = state
        self.calls = executor.calls
        self.cards: dict[str, dict[str, Any]] = {}
        self.described: dict[str, Any] | Exception | None = None

    async def __call__(self, *, tool: str, args: dict[str, Any], on_progress: Any = None):
        if tool == "describe_component":
            self.calls.append((tool, args))
            if isinstance(self.described, Exception):
                raise self.described
            card = self.cards[args["component_id"]]
            return self.described or {
                "outcome": "ok",
                "frame_refs": [],
                "component_body": {
                    "component_id": card["component_id"],
                    "revision": card["revision"],
                    "fact_summary": card["fact_summary"],
                },
                "resolved_payload": card["payload"],
            }
        written = await self.executor(tool=tool, args=args, on_progress=on_progress)
        if tool != "write_component" or written.get("outcome") != "ok":
            return written
        component_id = f"cmp_{len(_intents(self.executor)):02d}"
        component = written["component"] | {"component_id": component_id}
        component["payload"] = component["payload"] | {"component_id": component_id}
        self.cards[component_id] = component
        return written | {"component": component}

    def land_component(
        self, component: dict[str, Any], *, plan_step: PlanStepRef | None = None
    ) -> None:
        del plan_step
        land_component(self.state, component, intent=_intents(self.executor)[-1])


def _landing_tools(executor: FakeExecutor) -> tuple[Landing, dict[str, Any], SimpleNamespace]:
    """The tools over `executor`, its cards landing on one conversation's
    canvas, which the tools read through the Studio interfaces."""
    state = ConversationState(conversation_id="c1")
    landing = Landing(executor, state)
    tools, ctx = _tools(
        executor=landing,
        canvas_series=state.canvas_series_ids,
        canvas_cards=state.canvas_cards,
        remove_cards=_remove_callable(state),
    )
    return landing, tools, ctx


async def _draw_wide_twice(
    monkeypatch: pytest.MonkeyPatch,
    first: dict[str, Any],
    second: dict[str, Any],
    *,
    later_turn: bool,
) -> tuple[Landing, list[dict[str, Any]]]:
    """Fetch the wide frame and draw `first` then `second`, in two calls of
    one turn or, when `later_turn`, the second in the next turn."""
    monkeypatch.setattr(frame_rows, "get_frame_store", HeldFrames)
    executor, tools, ctx = _landing_tools(WideFrameExecutor())
    await tools["fetch"](SPEC_LIFE, ctx)
    results = [await tools["make_charts"]([_wide_chart(**first)], ctx)]
    if later_turn:
        ctx.turn_id = "turn-2"
    results.append(await tools["make_charts"]([_wide_chart(**second)], ctx))
    return executor, results


_TURNS = pytest.mark.parametrize("later_turn", [False, True], ids=["same_turn", "later_turn"])


@_TURNS
@pytest.mark.parametrize("asked", [{}, {"state_values_for": ["donor/03"], "state_span": True}])
async def test_make_charts_does_not_draw_a_card_the_canvas_holds(
    monkeypatch: pytest.MonkeyPatch, later_turn: bool, asked: dict[str, Any]
) -> None:
    """The same title, kind, frame, select and cut drawn again, in the same
    turn or a later one and whatever figures it asks for, writes no second
    component and returns the first card with a notice."""
    executor, (first, again) = await _draw_wide_twice(
        monkeypatch, {"type": "table"}, {"type": "table", **asked}, later_turn=later_turn
    )

    assert len(_intents(executor)) == 1
    (card,) = again["charts"]
    assert card["title"] == first["charts"][0]["title"]
    assert "already_on_canvas" in card


@_TURNS
async def test_make_charts_reads_the_figures_asked_of_a_card_on_the_canvas(
    monkeypatch: pytest.MonkeyPatch, later_turn: bool
) -> None:
    """A bar chart drawn again with a bar named reads that bar's value from
    the series the card drew, past the twelve the platform's summary lists,
    and writes nothing. In the same turn the largest and smallest come too;
    a later turn began with the card's series on the canvas, so it states
    only the bar named."""
    values = {f"donor/{number:02d}": {"2023": 100.0 - number} for number in range(30)}
    monkeypatch.setattr(frame_rows, "get_frame_store", lambda: RowFrames(values))
    executor, tools, ctx = _landing_tools(BarPlatform(values))
    await tools["fetch"](SPEC_LIFE, ctx)
    await tools["make_charts"]([_wide_chart(type="bar_chart")], ctx)
    if later_turn:
        ctx.turn_id = "turn-2"

    again = await tools["make_charts"](
        [_wide_chart(type="bar_chart", state_values_for=["donor/19"])], ctx
    )

    (card,) = again["charts"]
    assert len(_intents(executor)) == 1
    assert "already_on_canvas" in card
    assert [args for tool, args in executor.calls if tool == "describe_component"] == [
        {"component_id": "cmp_01"}
    ]
    # The turn keeps the card's id and that it was cut, none of its points.
    assert [set(card) for card in ctx.state["orchestrator:drawn_cards"]["drawn"].values()] == [
        {"component_id", "revision", "cut"}
    ]
    assert card["holds"]["series_count"] == 24
    assert _figures(card) == [("Provider donor/19", 81.0, "2023")] + (
        []
        if later_turn
        else [
            ("Provider donor/00", 100.0, "2023", "largest"),
            ("Provider donor/23", 77.0, "2023", "smallest"),
        ]
    )


@_TURNS
@pytest.mark.parametrize(
    "described",
    [
        {"outcome": "refusal", "refusal": {"code": "not_found", "message": "gone"}},
        {"outcome": "ok", "frame_refs": [], "component_body": {}, "resolved_payload": None},
        TimeoutError("describe_component timed out"),
    ],
    ids=["refused", "no_resolved_payload", "raised"],
)
async def test_make_charts_refuses_a_card_on_the_canvas_it_cannot_read_back(
    monkeypatch: pytest.MonkeyPatch, later_turn: bool, described: dict[str, Any] | Exception
) -> None:
    """A card on the canvas whose head revision cannot be read is refused
    under `figures_unread`, with no figure and no second copy written, and
    the call spends the failed budget."""
    monkeypatch.setattr(frame_rows, "get_frame_store", HeldFrames)
    executor, tools, ctx = _landing_tools(WideFrameExecutor())
    await tools["fetch"](SPEC_LIFE, ctx)
    await tools["make_charts"]([_wide_chart()], ctx)
    if later_turn:
        ctx.turn_id = "turn-2"
    executor.described = described

    again = await tools["make_charts"]([_wide_chart()], ctx)

    (card,) = again["charts"]
    assert len(_intents(executor)) == 1
    assert "reply_figures" not in card
    assert _stated(card) == (HarnessCode.FIGURES_UNREAD, "do_not_retry")
    calls = ctx.state["orchestrator:calls"]
    assert (calls["make_charts"], calls["make_charts_failed"]) == (1, 1)


async def test_make_charts_counts_a_call_that_read_a_card_as_one_that_drew(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rereads give figures, so they spend the drawn budget, not the failed
    one: after three of them a fifth call still draws."""
    monkeypatch.setattr(frame_rows, "get_frame_store", HeldFrames)
    executor, tools, ctx = _landing_tools(WideFrameExecutor())
    await tools["fetch"](SPEC_LIFE, ctx)
    await tools["make_charts"]([_wide_chart()], ctx)

    for _ in range(3):
        assert (
            "already_on_canvas" in (await tools["make_charts"]([_wide_chart()], ctx))["charts"][0]
        )
    drawn = await tools["make_charts"]([_wide_chart(type="bar_chart")], ctx)

    assert "error" not in drawn["charts"][0]
    assert [intent["type"] for intent in _intents(executor)] == ["table", "bar_chart"]
    calls = ctx.state["orchestrator:calls"]
    assert (calls["make_charts"], calls.get("make_charts_failed", 0)) == (5, 0)


@_TURNS
@pytest.mark.parametrize("all_cards", [False, True], ids=["named", "all_cards"])
async def test_make_charts_draws_again_a_card_remove_cards_took_off(
    monkeypatch: pytest.MonkeyPatch, later_turn: bool, all_cards: bool
) -> None:
    """A card taken off the canvas, by its id or with every card, is drawn
    again by a later call of the turn or of a later turn, and the card left
    on is not."""
    monkeypatch.setattr(frame_rows, "get_frame_store", HeldFrames)
    executor, tools, ctx = _landing_tools(WideFrameExecutor())
    await tools["fetch"](SPEC_LIFE, ctx)
    table, bars = _wide_chart(), _wide_chart(type="bar_chart")
    await tools["make_charts"]([table, bars], ctx)

    removed = await tools["remove_cards"](ctx, ["cmp_01"], all_cards=all_cards)
    if later_turn:
        ctx.turn_id = "turn-2"
    again = await tools["make_charts"]([table, bars], ctx)

    assert removed["removed"] == (["cmp_01", "cmp_02"] if all_cards else ["cmp_01"])
    assert [intent["type"] for intent in _intents(executor)] == (
        ["table", "bar_chart", "table", "bar_chart"]
        if all_cards
        else ["table", "bar_chart", "table"]
    )
    assert ["already_on_canvas" in card for card in again["charts"]] == [False, not all_cards]
    assert executor.state.composition is not None
    assert len(executor.state.composition.blocks) == 2


async def test_make_charts_reads_a_card_the_user_added_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A card the model took off and the user added back unchanged is the
    same card, so a later turn's ask for it reads it and writes nothing."""
    monkeypatch.setattr(frame_rows, "get_frame_store", HeldFrames)
    executor, tools, ctx = _landing_tools(WideFrameExecutor())
    await tools["fetch"](SPEC_LIFE, ctx)
    await tools["make_charts"]([_wide_chart()], ctx)
    await tools["remove_cards"](ctx, ["cmp_01"])
    state = executor.state
    applied = _apply_operations(
        state.components, state.composition, [AddOp(op=MutationOp.ADD, component_id="cmp_01")]
    )
    assert isinstance(applied, tuple)
    state.composition = _next_manifest(state.composition, applied[0], actor=CompositionActor.USER)
    ctx.turn_id = "turn-2"

    again = await tools["make_charts"]([_wide_chart()], ctx)

    assert len(_intents(executor)) == 1
    assert "already_on_canvas" in again["charts"][0]


@_TURNS
async def test_make_charts_draws_again_a_card_revised_since_it_was_drawn(
    monkeypatch: pytest.MonkeyPatch, later_turn: bool
) -> None:
    """A card the user revised through Edit Card no longer draws the intent
    it was written from, so asking for that intent draws it anew."""
    monkeypatch.setattr(frame_rows, "get_frame_store", HeldFrames)
    executor, tools, ctx = _landing_tools(WideFrameExecutor())
    await tools["fetch"](SPEC_LIFE, ctx)
    await tools["make_charts"]([_wide_chart()], ctx)
    revised = executor.cards["cmp_01"] | {"revision": executor.cards["cmp_01"]["revision"] + 1}
    patch = {"title": "Renamed"}
    _record_revision(
        executor.state,
        component_id="cmp_01",
        component=revised,
        revision=component_revised(revised, "cmp_01", patch).revision,
        title=patch["title"],
    )
    executor.cards["cmp_01"] = revised
    if later_turn:
        ctx.turn_id = "turn-2"

    again = await tools["make_charts"]([_wide_chart()], ctx)

    assert len(_intents(executor)) == 2
    assert "already_on_canvas" not in again["charts"][0]


@_TURNS
async def test_make_charts_draws_a_card_of_another_kind_again(
    monkeypatch: pytest.MonkeyPatch, later_turn: bool
) -> None:
    """A second chart of the same frame and select in another kind is drawn."""
    executor, (_, second) = await _draw_wide_twice(
        monkeypatch, {"type": "table"}, {"type": "bar_chart"}, later_turn=later_turn
    )

    assert len(_intents(executor)) == 2
    assert "already_on_canvas" not in second["charts"][0]


async def test_make_charts_counts_only_the_members_the_chart_lists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A select listing ten of the thirty providers the retrieval holds, more
    than a line chart draws, is refused `show_over_cap` naming the ten it lists,
    and nothing is written."""
    listed = [f"donor/{number:02d}" for number in range(10)]
    select = json.dumps({"financingRecipient": "country/KEN", "financingProvider": listed})

    executor, result = await _draw_wide(
        monkeypatch, HeldFrames(), type="line_chart", select_json=select
    )

    assert _writes(executor) == 0
    (entry,) = result["charts"]
    assert entry["code"] == "show_over_cap"
    assert entry["fix"] == {
        "dimension": "financingProvider",
        "cap": LIMITS.line_chart_series,
        "listed": 10,
    }


async def test_make_charts_keeps_the_cap_refusal_when_no_member_is_a_party(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    every = frozenset(f"donor/{number:02d}" for number in range(30))

    executor, result = await _draw_wide(monkeypatch, HeldFrames(totals=every))

    assert result["charts"][0]["code"] == "show_over_cap"
    assert _writes(executor) == 0


_LISTED = {
    "financingRecipient": "country/KEN",
    "financingProvider": ["donor/00", "donor/03", "donor/01"],
}


@pytest.mark.parametrize(
    ("type_", "select", "order"),
    [
        ("table", _LISTED, {"by": "value", "direction": "descending"}),
        ("line_chart", _LISTED, {"by": "value", "direction": "descending"}),
        ("bar_chart", _LISTED, {"by": "value", "direction": "descending"}),
        # A stat card draws one value, and its intent takes no order.
        ("stat_card", {"financingRecipient": "country/KEN", "financingProvider": "donor/00"}, None),
    ],
)
async def test_make_charts_orders_by_value_without_reading_the_frame(
    monkeypatch: pytest.MonkeyPatch,
    type_: str,
    select: dict[str, Any],
    order: dict[str, str] | None,
) -> None:
    """`order_by_value` writes the select as the model listed it with an
    `order` largest first and no period, which the platform ranks at, and
    reads no frame to rank it."""
    store = CountedFrames(providers=5, carried=True)

    executor, _ = await _draw_wide(
        monkeypatch,
        store,
        providers=5,
        type=type_,
        order_by_value=True,
        select_json=json.dumps(select),
    )

    (intent,) = _intents(executor)
    assert intent["select"] == select
    assert intent.get("order") == order
    # Only a bar chart or a stat card reads the frame, for the period it draws.
    assert store.opens == (1 if type_ in {"bar_chart", "stat_card"} else 0)


async def test_make_charts_keeps_a_table_under_the_platforms_row_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A table draws series times periods rows, at most 2,000, counting every
    period of the frame's window, gaps included: over 1925-2024 that is 20
    series, though the rows hold two years."""

    class LongFrames(HeldFrames):
        def rows(self) -> list[dict[str, Any]]:
            return [
                {
                    "stat_var": "dcid:aid",
                    "financingProvider": f"donor/{number:02d}",
                    "financingRecipient": "country/KEN",
                    "time_period": year,
                    "value": float(number),
                    "unit": "USDollar",
                }
                for number in range(30)
                for year in ("1925", "2024")
            ]

    view = {**WIDE_VIEW, "coverage": ["1925", "2024"]}
    executor, _ = await _draw_wide(monkeypatch, LongFrames(), view=view)

    (intent,) = _intents(executor)
    assert len(intent["select"]["financingProvider"]) == 20
    assert intent["title"] == "Aid to Kenya, 1925 to 2024 (20 largest of 30 in 2024)"


@pytest.mark.parametrize(
    ("coverage", "periods"),
    [
        (["1925", "2024"], 100),
        (["2015-01", "2024-12"], 120),
        (["2024-01-01", "2024-03-31"], 91),
        (["2020/2024", "2020/2024"], 1),
    ],
)
def test_window_periods_counts_every_period_of_the_coverage(
    coverage: list[str], periods: int
) -> None:
    """A day counts as a calendar day, as dfo-apis counts it: January to March
    2024 is 91 days."""
    assert chart_binding.window_periods(None, {"coverage": coverage}) == periods


class CountedFrames(HeldFrames):
    """`HeldFrames`, counting the frames it `opens`."""

    def __init__(self, **held: Any) -> None:
        super().__init__(**held)
        self.opens = 0

    async def open(self, ref: Any) -> SimpleNamespace | None:
        self.opens += 1
        return await super().open(ref)


@pytest.mark.parametrize(
    "recipient", ["country/KEN", ["country/KEN"], ["country/KEN", "country/KEN"]]
)
async def test_make_charts_cuts_a_line_chart_to_the_lines_it_lists(
    monkeypatch: pytest.MonkeyPatch, recipient: str | list[str]
) -> None:
    """Thirty providers are cut to the largest eight, which the one write
    lists, a one-value or repeated list beside them written as its value.
    The rows, which carry each provider's kind, are read once."""
    store = CountedFrames(providers=30, carried=True)
    executor, result = await _draw_wide(
        monkeypatch,
        store,
        providers=30,
        type="line_chart",
        select_json=json.dumps({"financingRecipient": recipient}),
    )

    (intent,) = _intents(executor)
    assert "error" not in result["charts"][0]
    assert intent["select"]["financingRecipient"] == "country/KEN"
    assert store.opens == 1
    assert intent["select"]["financingProvider"] == [
        f"donor/{number:02d}" for number in range(29, 21, -1)
    ]
    assert "(8 largest of 30 in " in intent["title"]


class KindlessFrames(HeldFrames):
    """`HeldFrames`, whose kind read serves a frame the store cannot open."""

    async def open(self, ref: Any) -> SimpleNamespace | None:
        if ref.content_version == KINDS_STORE_REF["content_version"]:
            return None
        return await super().open(ref)


class ScatteredFrames(HeldFrames):
    """`HeldFrames`, each provider holding one year of its own, so no year is
    held by half of them."""

    def rows(self) -> list[dict[str, Any]]:
        return [
            {**row, "time_period": str(2000 + number)}
            for number, row in enumerate(super().rows()[1::2])
        ]


_THREE_ROWS = Frame.build(
    role_keys=["observationAbout"],
    rows=[
        {
            "stat_var": "dcid:x",
            "observationAbout": f"country/{code}",
            "time_period": "2024",
            "value": 1.0,
        }
        for code in ("KEN", "NGA", "GHA")
    ],
)


class FirstReadFails:
    """A store holding `_THREE_ROWS`, whose first open raises `opening` or,
    when `missed`, finds nothing, and whose first read raises `reading`. It
    states a row count unless `uncounted`, and counts its opens and reads."""

    def __init__(
        self,
        *,
        opening: Exception | None = None,
        reading: Exception | None = None,
        missed: bool = False,
        uncounted: bool = False,
    ) -> None:
        self.opening, self.reading, self.missed = opening, reading, missed
        self.num_rows = None if uncounted else _THREE_ROWS.num_rows
        self.opens = self.reads = 0

    async def open(self, ref: Any) -> SimpleNamespace | None:
        self.opens += 1
        if self.opens == 1 and self.opening is not None:
            raise self.opening
        if self.opens == 1 and self.missed:
            return None

        async def read(*, max_rows: int) -> tuple[Frame, Any]:
            self.reads += 1
            if self.reads == 1 and self.reading is not None:
                raise self.reading
            return _THREE_ROWS, None

        return SimpleNamespace(num_rows=self.num_rows, read=read)


_STORED = FrameRef.model_validate(WIDE_STORE_REF)
_RETRIED = ([None, 3, 3, 3], 4)
_KEPT = ([None, None, None, None], 1)


@pytest.mark.parametrize(
    ("store", "decoding", "outcome"),
    [
        pytest.param({"opening": TimeoutError("store timeout")}, None, _RETRIED, id="timeout"),
        pytest.param({"reading": FrameExpired(_STORED)}, None, _KEPT, id="expired"),
        pytest.param(
            {"reading": pa.ArrowInvalid("not a Parquet file")}, None, _KEPT, id="store-arrow-error"
        ),
        pytest.param({"missed": True}, None, _RETRIED, id="miss"),
        pytest.param(
            {"reading": pa.ArrowMemoryError("out of memory")},
            None,
            _RETRIED,
            id="store-out-of-memory",
        ),
        pytest.param({}, pa.ArrowMemoryError("out of memory"), _RETRIED, id="out-of-memory"),
        pytest.param(
            {"reading": FrameError("invalid_unit", "the store's own decode")},
            None,
            _KEPT,
            id="store-decode",
        ),
        pytest.param(
            {"reading": FrameIntegrityError(_STORED, reason="digest")}, None, _KEPT, id="integrity"
        ),
        pytest.param(
            {"opening": FrameTooLarge(_STORED, reason="over the ceiling")},
            None,
            _KEPT,
            id="too-large-open",
        ),
        pytest.param(
            {"reading": FrameTooLarge(_STORED, reason="over the ceiling")},
            None,
            _KEPT,
            id="too-large-read",
        ),
        pytest.param({"uncounted": True}, None, _KEPT, id="no-row-count"),
        pytest.param({}, FrameError("schema_violation", "undecodable"), _KEPT, id="undecodable"),
    ],
)
async def test_a_failed_stored_read_is_tried_again_unless_it_fails_for_good(
    monkeypatch: pytest.MonkeyPatch,
    store: dict[str, Any],
    decoding: Exception | None,
    outcome: tuple[list[int | None], int],
) -> None:
    """Four passes of one make_charts call read a stored frame whose first
    read, or first decode into columns when `decoding`, fails. A failure the
    same pair can meet once only, a timeout, a write still landing or memory
    running out, costs that pass alone, and each pass opens the frame again. A
    failure the same pair meets every time, an expired object, a failed
    integrity check, an object too large, a missing row count, or a frame the
    store's decode, Arrow or the columns refuse, leaves it unread for the
    call, opened once."""
    held = FirstReadFails(**store)
    monkeypatch.setattr(frame_rows, "get_frame_store", lambda: held)
    if decoding is not None:
        decode = frame_rows.FrameColumns
        decodes: list[Any] = []

        def first_fails(frame: Any) -> Any:
            decodes.append(frame)
            if len(decodes) == 1:
                raise decoding
            return decode(frame)

        monkeypatch.setattr(frame_rows, "FrameColumns", first_fails)
    rows, opens = outcome

    with frame_rows.frame_reads_once():
        read = [
            await frame_rows.frame_work(WIDE_STORE_REF, lambda frame: frame.frame.num_rows)
            for _ in range(4)
        ]

    assert read == rows
    assert held.opens == opens


_DERIVED_REF = {"spec_id": "ops_" + "d" * 32, "content_version": "ocv_" + "d" * 32}
_THREE_DERIVED_ROWS = [
    {
        "stat_var": "dcid:x",
        "observationAbout": f"country/{code}",
        "time_period": "2024",
        "value": 1.0,
    }
    for code in ("KEN", "NGA", "GHA")
]
_UNDECODABLE_FILE = DerivedFile(data=b"not parquet", num_rows=3, rank_positions=False)


_CORRUPT_FOOTER = b"PAR1 not a footer"


@pytest.mark.parametrize(
    ("first", "later_fails", "errors", "reads", "recurs"),
    [
        pytest.param(TimeoutError("dfo-apis timeout"), False, 0, [None, 3, 3, 3], 2, id="timeout"),
        pytest.param(
            ConnectionError("dfo-apis unreachable"), False, 0, [None, 3, 3, 3], 2, id="transport"
        ),
        pytest.param(
            DerivedUnread(code="upstream_error", retryable=True, detail="503"),
            False,
            0,
            [None, 3, 3, 3],
            2,
            id="retryable",
        ),
        pytest.param(
            TimeoutError("dfo-apis timeout"), True, 0, [None] * 4, 2, id="timeout-persistent"
        ),
        pytest.param(
            DerivedUnread(code="upstream_error", retryable=True, detail="503"),
            True,
            0,
            [None] * 4,
            2,
            id="retryable-persistent",
        ),
        pytest.param(
            DerivedUnread(code="frame_not_held", retryable=False, detail="no such frame"),
            False,
            0,
            [None] * 4,
            1,
            id="not-retryable",
        ),
        pytest.param(_UNDECODABLE_FILE, False, 1, [None] * 4, 1, id="undecodable"),
        pytest.param(_CORRUPT_FOOTER, False, 1, [None] * 4, 1, id="corrupt-footer"),
    ],
)
async def test_a_failed_derived_read_is_asked_again_once_when_it_may_pass(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    first: Exception | DerivedFile | bytes,
    later_fails: bool,
    errors: int,
    reads: list[int | None],
    recurs: int,
) -> None:
    """Four passes of one make_charts call read a derived frame whose first
    read fails. A refusal dfo-apis marks not retryable, a file that does not
    decode and a file whose Parquet footer does not parse (read by
    `derived_file` itself) leave the frame unread for the call after one
    request, logged at error. A timeout, a transport error or a retryable
    refusal is asked once more: a second failure leaves the frame unread for
    the call, two requests in all, and a success charts it."""
    served: list[FrameRef] = []

    async def read_file(ref: FrameRef) -> bytes:
        served.append(ref)
        assert isinstance(first, bytes)
        return first

    async def derived(ref: FrameRef) -> DerivedFile:
        if isinstance(first, bytes):
            return await derived_frames.derived_file(ref)
        served.append(ref)
        if len(served) > 1 and not later_fails:
            return _runner_file(_THREE_DERIVED_ROWS)
        if isinstance(first, Exception):
            raise first
        return first

    async def manifest(_: FrameRef) -> dict[str, Any]:
        return {}

    monkeypatch.setattr(frame_rows, "derived_file", derived)
    monkeypatch.setattr(derived_frames, "read_derived_manifest", manifest)
    monkeypatch.setattr(derived_frames, "read_derived_file", read_file)

    with (
        caplog.at_level(logging.ERROR, logger=frame_rows.logger.name),
        frame_rows.frame_reads_once(),
    ):
        read = [
            await frame_rows.frame_work(_DERIVED_REF, lambda held: held.frame.num_rows)
            for _ in range(4)
        ]

    assert read == reads
    assert len(served) == recurs
    assert len([r for r in caplog.records if r.levelno == logging.ERROR]) == errors


class _WorkError(Exception):
    pass


@pytest.mark.parametrize("ref", [WIDE_STORE_REF, _DERIVED_REF], ids=["stored", "derived"])
async def test_a_failure_of_the_work_on_a_read_frame_propagates(
    monkeypatch: pytest.MonkeyPatch, ref: dict[str, str]
) -> None:
    """A stored or a derived frame read and decoded, whose work raises, raises
    that error to the pass. Only a failed read or decode answers None."""
    monkeypatch.setattr(frame_rows, "get_frame_store", FirstReadFails)

    async def derived(_: FrameRef) -> DerivedFile:
        return _runner_file(_THREE_DERIVED_ROWS)

    monkeypatch.setattr(frame_rows, "derived_file", derived)

    def work(_: Any) -> None:
        raise _WorkError

    with frame_rows.frame_reads_once(), pytest.raises(_WorkError):
        await frame_rows.frame_work(ref, work)


@pytest.mark.parametrize(
    ("carried", "computed"),
    [(True, False), (False, False), (True, True)],
    ids=["kinds", "no-kinds", "computed-member"],
)
async def test_a_cut_of_a_derived_frame_ranks_by_its_own_kind_cells(
    monkeypatch: pytest.MonkeyPatch, carried: bool, computed: bool
) -> None:
    """A line chart of twenty providers on a frame dfo-apis' analysis runner
    computed is cut from the derived file to the largest eight, ranked by the kind
    cells its rows carry, with no kinds read. Rows carrying none are not cut and read
    nothing, since the frame's roots were read without them. A member the analysis
    added, the largest, which the engine writes `untyped`, is of another kind and is
    left out of the cut."""
    members = [f"donor/{number:02d}" for number in range(20)] + (["donor/99"] if computed else [])
    rows = [
        {
            "stat_var": "dcid:aid",
            "financingProvider": member,
            "financingRecipient": "country/KEN",
            "time_period": period,
            "value": float(int(member[-2:]) if period == "2024" else 100 - int(member[-2:])),
            "unit": "USDollar",
        }
        | (
            {"financingProvider_party_kind": "untyped" if member == "donor/99" else "party"}
            if carried
            else {}
        )
        for member in members
        for period in ("2023", "2024")
    ]
    served = _runner_file(rows)
    reads: list[Any] = []
    kind_reads: list[Any] = []

    async def derived(ref: FrameRef) -> DerivedFile:
        reads.append(ref)
        return served

    member_cells = orchestrator_tools._member_cells

    async def reading_kinds(*args: Any) -> Any:
        kind_reads.append(args[1])
        return await member_cells(*args)

    monkeypatch.setattr(frame_rows, "derived_file", derived)
    monkeypatch.setattr(frame_rows, "get_frame_store", lambda: HeldFrames(providers=20))
    monkeypatch.setattr(orchestrator_tools, "_member_cells", reading_kinds)
    executor = WideFrameExecutor(providers=20, view=copy.deepcopy(WIDE_VIEW))
    chart = orchestrator_tools.Chart.model_validate(
        _wide_chart(type="line_chart") | {"frame": frame_id_for(_DERIVED_REF)}
    )
    frame_id = frame_id_for(_DERIVED_REF)
    state = {
        ORCHESTRATOR_FRAMES_KEY: {frame_id: {"ref": _DERIVED_REF, "view": copy.deepcopy(WIDE_VIEW)}}
    }
    frame = state[ORCHESTRATOR_FRAMES_KEY][frame_id]
    request = orchestrator_tools._chart_request(chart, {"financingRecipient": "country/KEN"})

    with frame_rows.frame_reads_once():
        plan = await orchestrator_tools._decided(chart, request, frame, state, executor)

    assert len(reads) == 1
    get_data = [args for tool, args in executor.calls if tool == "get_data"]
    assert (kind_reads, executor.retrieved, get_data) == ([], [], [])
    if not carried:
        assert isinstance(plan, ChartRefusal), plan
        return
    assert isinstance(plan, ChartIntent), plan
    assert plan.cut is not None
    assert plan.cut.other_kinds == (1 if computed else 0)
    assert plan.select.get("financingProvider") == [
        f"donor/{number:02d}" for number in range(19, 11, -1)
    ]


class _RecordOf(WideFrameExecutor):
    """`WideFrameExecutor`, whose frames' mint record is `record`: none, or one minted
    with options no `get_data` call sends."""

    def __init__(self, record: str) -> None:
        super().__init__(view=copy.deepcopy(WIDE_VIEW))
        self.record = record

    def record_of(self, ref: Mapping[str, Any]) -> Any:
        if self.record == "none":
            return FrameNotNamed()
        minted = mint_record(ref, dataset=WIDE_REF)
        if self.record == "csv":
            return minted.model_copy(update={"options": {**DEFAULT_MINT_OPTIONS, "format": "csv"}})
        return minted


@pytest.mark.parametrize(
    ("ref", "stored", "record", "carried", "offered"),
    [
        (WIDE_REF, {"store_ref": WIDE_STORE_REF}, "own", False, True),
        (WIDE_REF, {}, "none", False, True),
        (WIDE_REF, {"store_ref": WIDE_STORE_REF}, "none", False, False),
        (WIDE_REF, {"store_ref": WIDE_STORE_REF}, "csv", False, False),
        (_DERIVED_REF, {}, "none", False, False),
        (_DERIVED_REF, {}, "none", True, True),
    ],
    ids=[
        "dataset",
        "dataset-no-store-pair",
        "dataset-no-record",
        "dataset-options-unsent",
        "derived-no-kinds",
        "derived-kinds",
    ],
)
async def test_every_cut_a_studio_refusal_offers_is_drawn(
    monkeypatch: pytest.MonkeyPatch,
    ref: dict[str, Any],
    stored: dict[str, Any],
    record: str,
    carried: bool,
    offered: bool,
) -> None:
    """A table listing thirty providers is refused `listed_over_cap`, which offers
    leaving the list out only where the chart is then cut: on a dataset frame whose
    own retrieval can be minted again with kinds, or, with no store pair stated, read
    again by its spec, and on a derived frame whose rows carry kinds. A dataset frame
    with no record or one minted with options no `get_data` call sends, and a derived
    frame whose rows carry none, are not offered it. Each offer, taken, draws the cut."""
    # The store holds the rows under the pair the frame is read by.
    held = HeldFrames(wide=stored.get("store_ref", ref))
    monkeypatch.setattr(frame_rows, "get_frame_store", lambda: held)
    view = copy.deepcopy(WIDE_VIEW)
    if ref is _DERIVED_REF:
        rows = HeldFrames().rows()
        if carried:
            rows = [{**row, "financingProvider_party_kind": "party"} for row in rows]
            view["dimensions"].append(
                {"name": "financingProvider_party_kind", "values": ["party"], "total_count": 1}
            )
        served = _runner_file(rows)

        async def derived(_: FrameRef) -> DerivedFile:
            return served

        monkeypatch.setattr(frame_rows, "derived_file", derived)
    executor = _RecordOf(record)
    frame = {"ref": ref, "view": view, **stored}
    state = {ORCHESTRATOR_FRAMES_KEY: {frame_id_for(ref): frame}}
    chart = orchestrator_tools.Chart.model_validate(_wide_chart() | {"frame": frame_id_for(ref)})
    every = [f"donor/{number:02d}" for number in range(30)]
    kenya = {"financingRecipient": "country/KEN"}

    with frame_rows.frame_reads_once():
        listed = await orchestrator_tools._decided(
            chart,
            orchestrator_tools._chart_request(chart, {**kenya, "financingProvider": every}),
            frame,
            state,
            executor,
        )
        unlisted = await orchestrator_tools._decided(
            chart, orchestrator_tools._chart_request(chart, kenya), frame, state, executor
        )

    assert isinstance(listed, ChartRefusal), listed
    assert listed.rule == "listed_over_cap"
    assert ("unbound to draw the largest" in listed.refusal["message"]) is offered
    assert isinstance(unlisted, ChartIntent) is offered, unlisted
    if offered:
        assert unlisted.select["financingProvider"] == every[29:5:-1]


async def test_a_cut_of_a_dataset_frame_reads_its_kinds_through_the_studio_executor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Through Studio's own executor, `McpExecutor` behind the recording wrapper, a
    table of thirty providers on a dataset frame whose rows carry no kinds reads them
    from the frame's mint record, read once for the chart, and is cut to the largest
    24."""
    record = MintRecord(
        frame=FrameRef(**WIDE_STORE_REF),
        dataset=FrameRef(**WIDE_REF),
        options=dict(DEFAULT_MINT_OPTIONS),
        scope=_WIDE_SCOPE,
    )
    asked: list[tuple[str, str]] = []

    async def mint_record(spec_id: str, content_version: str, **_: Any) -> Any:
        asked.append((spec_id, content_version))
        return record

    # Below `frame_verdict`, so the call's one record read (`lookups_for_call`) shows.
    monkeypatch.setattr(frame_rows, "frame_verdict", real_frame_verdict)
    monkeypatch.setattr(record_verdict, "frame_mint_record", mint_record)
    monkeypatch.setattr(frame_rows, "get_frame_store", HeldFrames)
    studio = McpExecutor(settings=Settings())
    sent: list[dict[str, Any]] = []

    async def get_data(args: dict[str, Any], **_: Any) -> dict[str, Any]:
        sent.append(args)
        return {"outcome": "ok", "frame_refs": [WIDE_REF], "store_refs": [KINDS_STORE_REF]}

    monkeypatch.setattr(studio, "_get_data", get_data)
    executor = _RecordingExecutor(studio, store=unconnected_store())
    frame_id = frame_id_for(WIDE_REF)
    view = copy.deepcopy(WIDE_VIEW)
    view["dimensions"][1]["total_count"] = 30
    frame = {"ref": WIDE_REF, "view": view, "store_ref": WIDE_STORE_REF}
    state = {ORCHESTRATOR_FRAMES_KEY: {frame_id: frame}}
    chart = orchestrator_tools.Chart.model_validate(_wide_chart())
    request = orchestrator_tools._chart_request(chart, {"financingRecipient": "country/KEN"})

    with frame_rows.frame_reads_once():
        plan = await orchestrator_tools._decided(chart, request, frame, state, executor)

    assert asked == [(WIDE_STORE_REF["spec_id"], WIDE_STORE_REF["content_version"])]
    assert sent == [_WIDE_KIND_READ]
    assert isinstance(plan, ChartIntent), plan
    assert plan.select["financingProvider"] == [
        f"donor/{number:02d}" for number in range(29, 5, -1)
    ]


async def test_a_decision_asking_past_its_reads_refuses_that_chart_and_logs(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A decision that keeps asking for reads is a fault in `decide`. After two
    reads a third is not run: the chart is refused with `chart_not_drawn` and
    the fault logged at ERROR, so `make_charts` goes on to its other charts."""
    answered: list[Any] = []

    def asks_again(*_: Any, **__: Any) -> Reads:
        return Reads(query=cast(Any, None))

    async def answer(ref: Any, query: Any) -> frame_rows.PlacementFacts:
        answered.append(query)
        return frame_rows.PlacementFacts(select=None)

    monkeypatch.setattr(chart_intent, "decide", asks_again)
    monkeypatch.setattr(orchestrator_tools, "placement_facts", answer)
    chart = orchestrator_tools.Chart.model_validate(
        _wide_chart(type="line_chart") | {"frame": frame_id_for(_DERIVED_REF)}
    )
    frame = {"ref": _DERIVED_REF, "view": copy.deepcopy(WIDE_VIEW)}
    request = orchestrator_tools._chart_request(chart, {})

    with caplog.at_level(logging.ERROR, logger=orchestrator_tools.__name__):
        decided = await orchestrator_tools._decided(chart, request, frame, {}, FakeExecutor())

    assert isinstance(decided, ChartRefusal)
    assert decided.refusal["code"] == "chart_not_drawn"
    assert len(answered) == chart_intent.MOST_READS
    assert [record.levelno for record in caplog.records] == [logging.ERROR]


class UnreadableFrames:
    async def open(self, ref: Any) -> None:
        raise FrameTooLarge(ref, reason="over the read ceiling")


class PairFrames(HeldFrames):
    """The store, holding aid from each provider to each recipient `pairs`
    names, in 2023 and 2024."""

    def __init__(self, pairs: list[tuple[int, str]], **held: Any) -> None:
        super().__init__(**held)
        self.pairs = pairs

    def rows(self) -> list[dict[str, Any]]:
        return [
            {
                "stat_var": "dcid:aid",
                "financingProvider": f"donor/{number:02d}",
                "financingRecipient": recipient,
                "time_period": period,
                "value": float(number + 1),
                "unit": "USDollar",
            }
            for number, recipient in self.pairs
            for period in ("2023", "2024")
        ]


# Six providers giving to Kenya, and twelve to four other recipients.
_TO_KENYA = [(number, "country/KEN") for number in range(6)] + [
    (number, ["country/ETH", "country/GHA", "country/MOZ", "country/UGA"][number % 4])
    for number in range(12)
]
# Three providers and three recipients holding five of their nine pairs.
_THREE_BY_THREE = [
    (0, "country/KEN"),
    (0, "country/ETH"),
    (1, "country/KEN"),
    (2, "country/ETH"),
    (2, "country/GHA"),
]


def _pair_view(*, providers: int, recipients: int) -> dict[str, Any]:
    """`WIDE_VIEW` counting `providers` and `recipients`, listing its one measure."""
    view = copy.deepcopy(WIDE_VIEW)
    view["dimensions"][0]["values"] = ["dcid:aid"]
    view["dimensions"][1]["total_count"] = providers
    view["dimensions"][2]["total_count"] = recipients
    return view


@pytest.mark.parametrize(
    ("pairs", "providers", "recipients", "select", "written"),
    [
        pytest.param(
            _TO_KENYA,
            12,
            5,
            {"financingRecipient": "country/KEN"},
            {"financingRecipient": "country/KEN"},
            id="kenya-has-six-donors",
        ),
        pytest.param(
            _THREE_BY_THREE,
            3,
            3,
            {},
            {"stat_var": "dcid:aid"},
            id="empty-select-on-three-by-three",
        ),
    ],
)
async def test_make_charts_writes_a_sparse_line_chart_as_it_is(
    monkeypatch: pytest.MonkeyPatch,
    pairs: list[tuple[int, str]],
    providers: int,
    recipients: int,
    select: dict[str, Any],
    written: dict[str, Any],
) -> None:
    """The view's counts put each select at 12 or 9 series, and its rows
    resolve to six or five. dfo-apis counts the series, so the select is
    written once as it is, an empty one bound to the frame's one measure, and
    drawn whole when the platform accepts it."""
    executor, result = await _draw_wide(
        monkeypatch,
        PairFrames(pairs),
        providers=providers,
        view=_pair_view(providers=providers, recipients=recipients),
        type="line_chart",
        select_json=json.dumps(select),
    )

    (intent,) = _intents(executor)
    assert intent["select"] == written
    assert "largest of" not in intent["title"]
    assert "error" not in result["charts"][0]


class UncountedFrames:
    async def open(self, ref: Any) -> SimpleNamespace:
        return SimpleNamespace(num_rows=None)


class FailingStore:
    async def open(self, ref: Any) -> None:
        raise TimeoutError("the bucket did not answer")


SIX_RECIPIENTS = [f"country/R{number}" for number in range(6)]


class SixSeriesExecutor(FakeExecutor):
    """Describes a frame of six series, one for each recipient, as apis
    lists a dimension, its values with the empty cells dropped. Five series
    are the United States' and the sixth, a total, has no provider."""

    async def __call__(self, *, tool: str, args: dict[str, Any], on_progress: Any = None):
        if tool == "get_data":
            fetched = await super().__call__(tool=tool, args=args, on_progress=on_progress)
            return {**fetched, "store_refs": [WIDE_STORE_REF]}
        if tool != "describe_frame":
            return await super().__call__(tool=tool, args=args, on_progress=on_progress)
        dimensions = [
            {"name": "financingRecipient", "values": SIX_RECIPIENTS, "total_count": 6},
            {"name": "financingProvider", "values": ["country/USA"], "total_count": 1},
        ]
        return {"outcome": "ok", "view": {"dimensions": dimensions}}


class SixSeriesFrames:
    """The store's frame of `SixSeriesExecutor`, as `Frame.from_table` reads a
    stored table (`Frame.build` refuses an empty role cell). The last
    recipient's row has no provider, and with `unplaced` the first has no
    recipient either."""

    def __init__(self, *, unplaced: bool = False) -> None:
        self.empty = {"financingProvider": [5], "financingRecipient": [0] if unplaced else []}

    async def open(self, ref: Any) -> SimpleNamespace:
        rows = [
            {
                "stat_var": "dcid:aid",
                "financingProvider": "country/USA",
                "financingRecipient": recipient,
                "time_period": "2024",
                "value": float(number),
                "unit": "USDollar",
            }
            for number, recipient in enumerate(SIX_RECIPIENTS)
        ]
        built = Frame.build(role_keys=list(self.empty), rows=rows)
        table = built.table
        for role, numbers in self.empty.items():
            cells = [
                None if number in numbers else cell
                for number, cell in enumerate(table.column(role).to_pylist())
            ]
            index = table.schema.get_field_index(role)
            field = table.schema.field(index)
            table = table.set_column(index, field, pa.array(cells, type=field.type))
        frame = Frame.from_table(columns=built.columns, table=table)

        async def read(*, max_rows: int) -> tuple[Frame, Any]:
            return frame, None

        return SimpleNamespace(num_rows=frame.num_rows, read=read)


@pytest.mark.parametrize(
    ("executor", "store", "select", "unread"),
    [
        # The one-valued provider leaves the total out, so the recipients are bound.
        (SixSeriesExecutor, SixSeriesFrames(), {"financingRecipient": SIX_RECIPIENTS}, False),
        # No dimension holds a value on every series.
        (SixSeriesExecutor, SixSeriesFrames(unplaced=True), None, False),
        # Rows that cannot be read confirm no dimension, and the refusal says so.
        (SixSeriesExecutor, UnreadableFrames(), None, True),
        (SixSeriesExecutor, FailingStore(), None, True),
        # The view lists two of three places.
        (CappedViewExecutor, SixSeriesFrames(), None, False),
    ],
)
async def test_make_charts_binds_an_empty_select_only_to_a_dimension_naming_every_series(
    monkeypatch: pytest.MonkeyPatch,
    executor: Callable[[], FakeExecutor],
    store: Any,
    select: dict[str, Any] | None,
    unread: bool,
) -> None:
    """The platform refuses an empty select. One on a frame under the series
    cap is written as the first dimension the view lists every value of and
    every row of the frame holds a value on, and refused before any write
    where there is none. The refusal of a frame that could not be read gives
    that as its reason."""
    monkeypatch.setattr(frame_rows, "get_frame_store", lambda: store)
    platform = executor()
    tools, ctx = _tools(executor=platform)
    await tools["fetch"](SPEC_LIFE, ctx)
    chart = {"frame": frame_id_for(REF), "type": "table", "title": "t", "select_json": "{}"}

    (drawn,) = (await tools["make_charts"]([chart], ctx))["charts"]

    assert [intent["select"] for intent in _intents(platform)] == ([select] if select else [])
    if select is None:
        assert _stated(drawn) == (HarnessCode.SELECT_INVALID, "correct_and_retry")
        view = ctx.state["orchestrator:frames"][chart["frame"]]["view"]
        reasons = {
            cause: empty_select_refusal(type_="table", view=view, unread=cause)
            for cause in (True, False)
        }
        assert reasons[True]["message"] != reasons[False]["message"]
        assert (drawn["error"], drawn["fix"]) == (
            reasons[unread]["message"],
            reasons[unread]["fix"],
        )
        assert drawn["fix"]["dimensions"]
    else:
        assert "error" not in drawn


class RollingPlatform(FakeExecutor):
    """Answers around a frame as `harness.mcp_client.McpExecutor` does: a view
    of thirty reporters marked `rolling` when `cards` says the frame rolls,
    and every write passed through `RollingCards.admit`."""

    def __init__(self, cards: RollingCards, ref: dict[str, Any]) -> None:
        super().__init__()
        self.cards = cards
        self.ref = ref
        self.admitted: list[dict[str, Any]] = []

    async def __call__(self, *, tool: str, args: dict[str, Any], on_progress: Any = None):
        self.calls.append((tool, args))
        if tool == "get_data":
            return {"outcome": "ok", "frame_refs": [self.ref], "summary": "30 observations"}
        if tool == "describe_frame":
            reporters = [f"country/R{number:02d}" for number in range(30)]
            view: dict[str, Any] = {
                "dimensions": [{"name": "reporter", "values": reporters[:20], "total_count": 30}]
            }
            if await self.cards.frame(args["frame_ref"]):
                view["rolling"] = True
            return {"outcome": "ok", "view": view}
        platform = rolling_scene.Platform()
        try:
            admitted = await self.cards.admit(
                args,
                read_view=platform.view,
                read_stored=platform.stored,
            )
        except CardWithheld as withheld:
            return {"outcome": "refusal", "refusal": withheld.refusal}
        self.admitted.append(admitted.args["intent"])
        return {"outcome": "ok", "component": self.written}


async def test_a_chart_over_the_cap_on_a_rolling_frame_is_refused_and_nothing_is_cut(
    runner: Any,
) -> None:
    """A frame the rolling-card rules call rolling is described as rolling,
    so a select over the cap on it is not cut: its empty select names no
    series the view lists in full, and no write reaches those rules. They would refuse the title a cut writes, for
    naming the frame's latest period, and would admit a window of that period
    under a title that leaves it out."""
    async with rolling_scene.one_reporter_ahead(runner) as scene:
        ref, recipe = await scene.rolling()
        cards = RollingCards(replay=rolling_scene.Replays(scene))
        platform = RollingPlatform(cards, ref.model_dump())
        tools, ctx = _tools(executor=platform)
        await tools["fetch"](SPEC_LIFE, ctx)
        chart = {"frame": frame_id_for(ref.model_dump()), "type": "bar_chart", "title": "Growth"}

        (refused,) = (await tools["make_charts"]([chart | {"select_json": "{}"}], ctx))["charts"]

        period = recipe["anchor"]["period"]
        every = {"reporter": list(rolling_scene.REPORTERS)}
        cut = {"type": "bar_chart", "frame_ref": ref.model_dump(), "select": every}
        titled = await platform(
            tool="write_component",
            args={"intent": cut | {"title": f"Growth (3 largest of 3 in {period})"}},
        )
        pinned = await platform(
            tool="write_component",
            args={"intent": cut | {"title": "Growth", "window": {"start": period, "end": period}}},
        )

    assert _stated(refused) == (HarnessCode.SELECT_INVALID, "correct_and_retry")
    assert _writes(platform) == 2
    assert titled["refusal"]["code"] == HarnessCode.TITLE_QUOTES_ROLLING_PERIOD
    assert pinned["outcome"] == "ok"
    assert platform.admitted == [
        cut | {"title": "Growth", "window": {"start": period, "end": period}}
    ]


def _rank_positions() -> HeldFrames:
    """The store, holding a plan's per-period rank: its values are positions."""
    trace = SimpleNamespace(applied_policy=SimpleNamespace(detail={"derived": {"ordinal": True}}))
    return HeldFrames(trace=trace)


class TwoUnitFrames(HeldFrames):
    """The store, holding the frame with every other provider in euros."""

    def rows(self) -> list[dict[str, Any]]:
        return [
            {**row, "unit": "EUR"} if int(row[self.role][-2:]) % 2 else row
            for row in super().rows()
        ]


_UNIT_VIEW = copy.deepcopy(WIDE_VIEW)
_UNIT_VIEW["dimensions"].append({"name": "unit", "values": [], "plural": True, "total_count": 2})


@pytest.mark.parametrize(
    ("store", "chart", "view", "warned", "kind_reads"),
    [
        (UnreadableFrames(), {}, None, True, 0),
        (FailingStore(), {}, None, True, 0),
        (HeldFrames(held=False), {}, None, True, 0),
        (UncountedFrames(), {}, None, True, 0),
        (_rank_positions(), {}, None, False, 0),
        (TwoUnitFrames(), {}, _UNIT_VIEW, False, 1),
    ],
    ids=[
        "unreadable",
        "store_failed",
        "not_held",
        "no_row_count",
        "rank_positions",
        "two_units",
    ],
)
async def test_make_charts_keeps_the_cap_refusal_when_the_frame_cannot_be_ranked(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    store: Any,
    chart: dict[str, Any],
    view: Any,
    warned: bool,
    kind_reads: int,
) -> None:
    """A frame the store cannot read, a plan's rank positions (where the
    highest number is the worst), and rows in two units are never
    narrowed. A frame whose rows were not read is written as it is, and
    dfo-apis' refusal reaches the model as the platform gave it, naming the
    limit the chart type crosses; one whose rows count thirty series is
    refused `show_over_cap` before any write. A frame the store cannot read,
    does not hold or states no row count for is logged as a warning. Only rows
    in two units, which are ranked after the read of the members' kinds, start
    that read."""
    monkeypatch.setattr(frame_rows, "read_derived_marker", _marker_of)

    with caplog.at_level(logging.WARNING, logger=frame_rows.__name__):
        executor, result = await _draw_wide(monkeypatch, store, view=view, **chart)

    (refused,) = result["charts"]
    loggers = {record.name for record in caplog.records} & {
        frame_rows.__name__,
        orchestrator_tools.__name__,
    }
    assert loggers == ({frame_rows.__name__} if warned else set())
    if warned:
        assert _writes(executor) == 1
        assert refused == _relayed(executor.refusals[-1])
        assert refused["limit_name"] == (
            "MAX_LINE_CHART_SERIES" if chart else "MAX_SERIES_PER_COMPONENT"
        )
    else:
        assert _writes(executor) == 0
        assert refused["code"] == "show_over_cap"
    assert _kind_reads(executor) == kind_reads


def _marker_of(trace: Any) -> Any:
    """`read_derived_marker` over the test's stand-in trace."""
    derived = getattr(getattr(trace, "applied_policy", None), "detail", {}).get("derived")
    return SimpleNamespace(**derived) if derived else None


# --- ask_user and plan: one pending action per turn ----------------------


def test_ask_user_records_the_question_and_refuses_a_second_hand_off():
    """A recorded hand-off ends the turn without the model call that would only
    end it; a refused one goes back to the model."""
    tools, ctx = _tools()
    _, later = _tools()

    questions = [
        {
            "question": "Which Congo?",
            "options": [{"label": "Republic of the Congo"}, {"label": "DR Congo"}],
        }
    ]

    assert "refusal" in tools["ask_user"]([], ctx)
    asked = tools["ask_user"](questions, ctx)
    later.state.update(ctx.state)
    second = tools["plan"]("Congo's GDP", ["Congo's GDP"], later)

    assert asked[HANDED_OFF] == "ask"
    assert HANDED_OFF not in second
    assert pending_action(ctx.state) == PendingAsk(questions=questions)
    assert "already waiting on ask" in second["error"]
    assert _stated(second) == ("hand_off_pending", "do_not_retry")


@pytest.mark.parametrize("constant", [False, True], ids=["counts", "counts_and_prices"])
async def test_search_names_the_count_it_chose_and_the_others_by_spec_id(constant: bool):
    # Search's answer to "Bilateral plus imputed multilateral aid from France to
    # Kenya", and the same answer offering the gross count in constant prices
    # as dfo-apis lists it: axis "unit", labelled by its prices.
    envelope = json.loads(
        (
            Path(__file__).parents[2]
            / "data-mcp"
            / "tests"
            / "fixtures"
            / "resolve_aid_france_kenya.json"
        ).read_text()
    )
    if constant:
        resolved = envelope["parts"][0]["spec"]["resolved"]
        resolved["alternative_measures"].append(
            {"label": "constant prices", "axis": "unit", "definition": {"spec_id": SPEC_CONSTANT}}
        )
        resolved["price_bases"] = [
            {"prices": "current", "via": "served"},
            {"prices": "constant", "via": "alternative"},
        ]
    tools, ctx = _tools(resolver=_resolver(resolver_digest(envelope)))

    found = await tools["search"](ctx, [{"variable": "aid"}])

    (part,) = found["parts"]
    assert part["counted_as"] == "gross disbursements"
    assert part["alternatives"] == [
        {"spec_id": "spec_c67524ce5da3bfd4d94994a76c560b28", "label": "net disbursements"}
    ]
    assert part.get("other_prices") == (
        [{"spec_id": SPEC_CONSTANT, "label": "constant prices"}] if constant else None
    )
    # The answer spans 1978 to 2024 in current US dollars and the question named
    # no prices. The recording predates `price_bases`, so the gate stays closed
    # on it; with the constant sibling and a listed route the prices are open.
    if constant:
        assert part["open_prices"] == [
            {"label": "current prices"},
            {"spec_id": SPEC_CONSTANT, "label": "constant prices"},
        ]
    else:
        assert "open_prices" not in part


SPEC_NET = "spec_" + "c" * 32
SPEC_CONSTANT = "spec_" + "e" * 32
# `FAMILY_BLOCK` counted as gross disbursements, offering net disbursements
# and constant prices, each under its own spec_id, as search's
# `resolved.alternative_measures` states them.
COUNTED_BLOCK = {
    **FAMILY_BLOCK,
    "resolved": {
        **FAMILY_BLOCK["resolved"],
        "measure_label": "gross disbursements",
        "alternative_measures": [
            {"label": "net disbursements", "axis": "what", "definition": {"spec_id": SPEC_NET}},
            {"label": "constant prices", "axis": "unit", "definition": {"spec_id": SPEC_CONSTANT}},
        ],
    },
}


def _count_question(net: str) -> dict[str, Any]:
    """`ask_user`'s question on how to count the aid: gross under `SPEC_AID`, net under `net`."""
    return {
        "question": "How should aid be counted?",
        "options": [
            {"label": "gross disbursements", "spec_id": SPEC_AID},
            {"label": "net disbursements", "spec_id": net},
        ],
    }


_PRICES_QUESTION = {
    "question": "In which prices?",
    "options": [{"label": "Current US dollars"}, {"label": "Constant 2023 US dollars"}],
}


@pytest.mark.parametrize(
    ("questions", "refused"),
    [
        ([_count_question(SPEC_NET), _PRICES_QUESTION], None),
        (
            [
                _count_question(SPEC_NET),
                {
                    "question": "In which prices?",
                    "options": [
                        {"label": "Current US dollars"},
                        {"label": "constant prices", "spec_id": SPEC_CONSTANT},
                    ],
                },
            ],
            None,
        ),
        ([_count_question("spec_" + "d" * 32)], "which no search result named this turn"),
        (
            [
                _count_question(SPEC_NET),
                {
                    "question": "In which prices?",
                    "options": [
                        {"label": "current prices", "spec_id": SPEC_AID},
                        {"label": "constant prices", "spec_id": SPEC_CONSTANT},
                    ],
                },
            ],
            f"{SPEC_AID} is on more than one option",
        ),
        ([_count_question(SPEC_AID)], "is on more than one option"),
        (
            [
                _count_question(SPEC_NET),
                {
                    "question": "Which count first?",
                    "options": [{"label": "net disbursements", "spec_id": SPEC_NET}],
                },
            ],
            f"{SPEC_NET} is on more than one option",
        ),
        ([], "it asks 0 questions, and ask_user takes 1 to 3"),
        ([_PRICES_QUESTION] * 4, "it asks 4 questions, and ask_user takes 1 to 3"),
        (
            [_count_question(SPEC_NET), {"question": "In which prices?", "options": []}],
            "question 'In which prices?' offers no option",
        ),
        (
            [{"question": "In which prices?", "unit_of": SPEC_NET}],
            f"asks the unit of {SPEC_NET}, which lists no `open_prices` this turn",
        ),
        (
            [
                {
                    "question": "Which counts?",
                    "multi_select": True,
                    "options": [{"label": "Net", "spec_id": SPEC_NET}, {"label": "Gross"}],
                }
            ],
            "offers labels only: no spec_id on an option and no `unit_of`",
        ),
        (
            [{"question": "Which?", "multi_select": True, "unit_of": SPEC_NET, "options": []}],
            "offers labels only: no spec_id on an option and no `unit_of`",
        ),
    ],
    ids=[
        "offered",
        "prices_offered",
        "unnamed",
        "elected_on_both_first_options",
        "repeated",
        "repeated_across_questions",
        "no_question",
        "four_questions",
        "no_option",
        "unit_of_no_open_part",
        "multi_select_with_a_spec_id",
        "multi_select_with_unit_of",
    ],
)
async def test_ask_user_offers_a_count_only_under_a_spec_id_this_turns_search_named(
    questions: list[dict[str, Any]], refused: str | None
):
    part = {"variable": "aid", "status": "definite", "spec_id": SPEC_AID}
    tools, ctx = _tools(resolver=_resolver(_digest({**part, "spec_block": COUNTED_BLOCK})))
    await tools["search"](ctx, [{"variable": "aid"}])

    asked = tools["ask_user"](questions, ctx)

    if refused is None:
        assert asked[HANDED_OFF] == "ask"
        pending = pending_action(ctx.state)
        assert [question.question for question in pending.questions] == [
            "How should aid be counted?",
            "In which prices?",
        ]
        assert pending.questions[0].options[1].spec_id == SPEC_NET
    else:
        assert refused in asked["refusal"]
        assert asked["code"] == ToolErrorCode.REQUEST_INVALID.value
        assert ctx.state.get(ORCHESTRATOR_PENDING_KEY) is None
        assert ctx.state.get(ORCHESTRATOR_CALLS_KEY, {}).get("ask_user") is None


# Search's answer to "Bilateral plus imputed multilateral aid from France to
# Kenya": gross disbursements, one indicator, offering net disbursements.
FRANCE_KENYA = json.loads(
    (
        Path(__file__).parents[2]
        / "data-mcp"
        / "tests"
        / "fixtures"
        / "resolve_aid_france_kenya.json"
    ).read_text()
)
FRANCE_KENYA_NET = "spec_c67524ce5da3bfd4d94994a76c560b28"


def _net_family_envelope() -> dict[str, Any]:
    """Search's answer for the net count's definition: a family of two
    indicators summable over the type of finance, unlike the elected gross
    count's one, offering the gross count back."""
    spec = copy.deepcopy(FRANCE_KENYA["parts"][0]["spec"])
    (net,) = spec["resolved"]["alternative_measures"]
    spec["resolved"]["alternative_measures"] = [
        {**net, "definition": spec["definition"], "label": "gross disbursements"}
    ]
    spec["spec_id"] = FRANCE_KENYA_NET
    spec["definition"] = net["definition"]
    spec["resolved"]["measure_label"] = "net disbursements"
    spec["resolved"]["stat_vars"].update(member_count=2, served_count=2)
    spec["resolved"]["inapplicable_slots"] = []
    for slot in spec["resolved"]["slots"]:
        if slot["binding"]["kind"] == "unbound":
            slot["summable"] = True
    return {
        "status": "resolved",
        "parts": [{"status": "definite", "variable_text": "aid", "spec": spec}],
    }


# The net count in constant prices, which the constant-prices sibling of the
# elected gross count offers as its other count.
FRANCE_KENYA_NET_CONSTANT = "spec_" + "d" * 32


def _prices_offered() -> dict[str, Any]:
    """Search's answer for aid from France to Kenya with its one sibling, under
    `FRANCE_KENYA_NET`'s spec_id, offered as the gross count in constant
    prices (axis `unit`)."""
    envelope = copy.deepcopy(FRANCE_KENYA)
    (sibling,) = envelope["parts"][0]["spec"]["resolved"]["alternative_measures"]
    sibling.update(axis="unit", label="constant prices")
    return envelope


def _constant_prices_envelope() -> dict[str, Any]:
    """Search's answer for the constant-prices sibling's definition: the gross
    count search elected, offering current prices back and the net count in
    constant prices."""
    envelope = _net_family_envelope()
    resolved = envelope["parts"][0]["spec"]["resolved"]
    (current,) = resolved["alternative_measures"]
    net = copy.deepcopy(current)
    net["definition"]["spec_id"] = FRANCE_KENYA_NET_CONSTANT
    resolved["alternative_measures"] = [
        {**net, "label": "net disbursements"},
        {**current, "axis": "unit", "label": "current prices"},
    ]
    resolved["measure_label"] = "gross disbursements"
    return envelope


# How search offers `FRANCE_KENYA_NET` beside the gross count it elected: the
# search answer, the sibling's own definition, and the lines the offering
# reading and the sibling's reading render, with `{gross}` and `{net}` for
# the two spec_ids.
_SIBLINGS = {
    "another-count": (
        FRANCE_KENYA,
        _net_family_envelope,
        (
            "   counted as gross disbursements; other counts: net disbursements [{net}]",
            "   counted as net disbursements, another count of {gross}",
        ),
    ),
    "other-prices": (
        _prices_offered(),
        _constant_prices_envelope,
        (
            "   counted as gross disbursements; other prices: constant prices [{net}]",
            "   counted as gross disbursements in constant prices, other prices of {gross}",
        ),
    ),
}


async def _searched_france_kenya(
    definition_surface, envelope: dict[str, Any] = FRANCE_KENYA
) -> tuple[dict[str, Any], Any, FakeExecutor]:
    """The tools after one search for aid from France to Kenya answered by
    `envelope`, with the conversation's identities on record as
    `harness.studio` keeps them."""
    executor = FakeExecutor()
    tools = build_orchestrator_tools(
        resolver=_resolver(resolver_digest(envelope)),
        executor=executor,
        definition_surface=definition_surface,
    )
    by_name = {fn.__name__: fn for fn in tools}
    ctx = OrchestratorCall(state={"surface": "studio"}, turn_id="turn-1")
    conversation = ConversationState(conversation_id="c1")
    current_recorded_identity.set(conversation.recorded_identity)
    await by_name["search"](ctx, [{"variable": "aid"}])
    conversation.turn_specs = dict(ctx.state["orchestrator:specs"])
    return by_name, ctx, executor


@pytest.mark.parametrize("offered", _SIBLINGS)
async def test_a_fetch_of_a_sibling_reads_its_own_block_and_gains_a_reading(offered: str):
    """A fetched sibling gains a reading stating the count it reads, linked
    to the reading that offered it, which a later turn renders."""
    searched, definition, lines = _SIBLINGS[offered]
    surface = FakeSurface(ToolCallResult(is_error=False, **search_result_parts(definition())))
    tools, ctx, executor = await _searched_france_kenya(surface, searched)

    found = await tools["fetch"](FRANCE_KENYA_NET, ctx)

    ((op, arguments),) = surface.calls
    assert (op, arguments["spec_id"]) == ("resolve_definition", FRANCE_KENYA_NET)
    assert [args for tool, args in executor.calls if tool == "get_data"] == [
        {"spec_id": FRANCE_KENYA_NET, "stat_vars": "sum"}
    ]
    assert found["summary"] == "64 observations"
    assert ctx.state["orchestrator:specs"][FRANCE_KENYA_NET]["spec_id"] == FRANCE_KENYA_NET
    elected, chosen = (SearchReading.model_validate(r) for r in ctx.state["orchestrator:searches"])
    assert (chosen.status, chosen.spec_id, chosen.text) == (
        "chosen",
        FRANCE_KENYA_NET,
        elected.text,
    )
    assert chosen.fetch is not None and chosen.fetch.summary == "64 observations"
    assert elected.fetch is None
    assert (elected.sibling_of, chosen.sibling_of and chosen.sibling_of.spec_id) == (
        None,
        elected.spec_id,
    )
    rendered = render_readings([elected, chosen], budget=10_000).text.splitlines()
    for line in lines:
        assert line.format(gross=elected.spec_id, net=FRANCE_KENYA_NET) in rendered


async def test_a_fetch_of_a_count_an_earlier_turn_offered_reads_as_that_offer() -> None:
    """The net count an earlier turn's search offered, fetched in a later
    turn that searched nothing, gains a reading linked to the earlier turn's
    reading, as a fetch in the offering turn gives it."""
    surface = FakeSurface(
        ToolCallResult(is_error=False, **search_result_parts(_net_family_envelope()))
    )
    tools, earlier, _ = await _searched_france_kenya(surface)
    (offering,) = earlier.state["orchestrator:searches"]
    later = OrchestratorCall(
        state={
            "surface": "studio",
            ORCHESTRATOR_PRIOR_LEDGER_KEY: {"readings": [offering], "warnings": {}, "spec_ids": []},
        },
        turn_id="turn-2",
    )

    await tools["fetch"](FRANCE_KENYA_NET, later)

    (reading,) = (SearchReading.model_validate(r) for r in later.state["orchestrator:searches"])
    assert (reading.spec_id, reading.other_count_of, reading.counted_as) == (
        FRANCE_KENYA_NET,
        offering["spec_id"],
        "net disbursements",
    )
    assert reading.fetch is not None and reading.fetch.summary == "64 observations"


class _BySpecId:
    """A data-mcp surface answering each `resolve_definition` with the
    envelope `envelopes` holds for the spec_id it names."""

    def __init__(self, envelopes: Mapping[str, dict[str, Any]]) -> None:
        self.envelopes = envelopes

    async def list_tools(self) -> list[Any]:
        return []

    async def call_tool(self, *, op, arguments, on_progress=None) -> ToolCallResult:
        envelope = self.envelopes[arguments["spec_id"]]
        return ToolCallResult(is_error=False, **search_result_parts(envelope))


def _later_turn(readings: Sequence[Mapping[str, Any]], turn: int) -> OrchestratorCall:
    """A later turn that searched nothing, its ledger holding the newest reading of
    each spec_id among `readings`, as `ConversationState.prior_ledger_state` keeps it."""
    newest = newest_per_spec_id([SearchReading.model_validate(r) for r in readings])
    ledger = {"readings": [r.model_dump(mode="json") for r in newest], "warnings": {}}
    return OrchestratorCall(
        state={"surface": "studio", ORCHESTRATOR_PRIOR_LEDGER_KEY: {**ledger, "spec_ids": []}},
        turn_id=f"turn-{turn}",
    )


async def test_a_round_trip_through_another_count_reads_the_elected_count_as_elected() -> None:
    """Gross fetched, then net in a later turn, then gross again in a third, all
    with no search: gross is the count Search elected, so its third-turn reading
    names no other count, and a plan pinning it from the ledger states how it is
    counted, gross chosen beside net. Net stays the other count of gross."""
    gross = FRANCE_KENYA["parts"][0]["spec"]["spec_id"]
    surface = _BySpecId({gross: FRANCE_KENYA, FRANCE_KENYA_NET: _net_family_envelope()})
    tools, first, _ = await _searched_france_kenya(surface)
    await tools["fetch"](gross, first)
    readings = list(first.state["orchestrator:searches"])
    second = _later_turn(readings, 2)
    await tools["fetch"](FRANCE_KENYA_NET, second)
    readings += second.state["orchestrator:searches"]
    third = _later_turn(readings, 3)

    await tools["fetch"](gross, third)

    readings += third.state["orchestrator:searches"]
    (net,) = (SearchReading.model_validate(r) for r in second.state["orchestrator:searches"])
    (again,) = (SearchReading.model_validate(r) for r in third.state["orchestrator:searches"])
    assert (net.other_count_of, again.other_count_of, again.counted_as) == (
        gross,
        None,
        "gross disbursements",
    )
    ledger = _later_turn(readings, 4).state[ORCHESTRATOR_PRIOR_LEDGER_KEY]["readings"]
    pins = reading_pins._pin_sources(
        [SearchReading.model_validate(r) for r in ledger],
        [gross],
        blocks={gross: FRANCE_KENYA["parts"][0]["spec"]},
        earlier=(),
        warnings={},
    )
    choice = submission_service.measure_choices(pins)[gross]
    assert (pins[gross].other_count_of, choice.chosen) == (None, "gross disbursements")
    assert choice.options == ("gross disbursements", "net disbursements")


async def test_this_turns_offer_of_another_count_outranks_an_earlier_turns_candidate() -> None:
    """An earlier turn left the count open, listing gross and net as candidates.
    This turn's search finds gross with net as another count, and a fetch of
    net reads it as that offer, the other count of gross in this turn's
    words."""
    gross = FRANCE_KENYA["parts"][0]["spec"]["spec_id"]
    surface = _BySpecId({FRANCE_KENYA_NET: _net_family_envelope()})
    open_count = SearchReading.from_part(
        {
            "variable": "earlier words",
            "status": "candidates",
            "candidates": [
                {"spec_id": gross, "label": "gross disbursements"},
                {"spec_id": FRANCE_KENYA_NET, "label": "net disbursements"},
            ],
            "asked_roles": ["recipient"],
        }
    )
    tools, ctx, _ = await _searched_france_kenya(surface)
    ctx.state[ORCHESTRATOR_PRIOR_LEDGER_KEY] = {
        "readings": [open_count.model_dump(mode="json")],
        "warnings": {},
        "spec_ids": [],
    }

    await tools["fetch"](FRANCE_KENYA_NET, ctx)

    offering, net = (SearchReading.model_validate(r) for r in ctx.state["orchestrator:searches"])
    assert (net.other_count_of, net.counted_as, net.text, net.asked_roles) == (
        gross,
        "net disbursements",
        offering.text,
        offering.asked_roles,
    )


@pytest.mark.parametrize(
    ("offered", "count_of", "options", "chosen", "rationale"),
    [
        (
            "another-count",
            True,
            ("gross disbursements", "net disbursements"),
            "net disbursements",
            "Chosen in place of gross disbursements, the measure search elected.",
        ),
        (
            "other-prices",
            False,
            ("gross disbursements", "net disbursements"),
            "gross disbursements",
            "Search elected gross disbursements for this source.",
        ),
    ],
)
@pytest.mark.parametrize("gross_first", [True, False], ids=["gross-first", "net-first"])
async def test_a_fetched_sibling_states_the_measure_search_elected(
    gross_first: bool,
    offered: str,
    count_of: bool,
    options: tuple[str, ...],
    chosen: str,
    rationale: str,
):
    """The net count's own block names net as its measure and offers gross
    back; a plan pinning net after a fetch of it still says search elected
    gross, whichever source the planner is shown first. The gross count in
    constant prices settles as its own source: its block elects the gross
    count search elected, and offers the net count in constant prices."""
    searched, definition, _ = _SIBLINGS[offered]
    surface = FakeSurface(ToolCallResult(is_error=False, **search_result_parts(definition())))
    tools, ctx, _ = await _searched_france_kenya(surface, searched)
    await tools["fetch"](FRANCE_KENYA_NET, ctx)
    gross = FRANCE_KENYA["parts"][0]["spec"]["spec_id"]
    shown = [gross, FRANCE_KENYA_NET] if gross_first else [FRANCE_KENYA_NET, gross]

    pins = reading_pins._pin_sources(
        [SearchReading.model_validate(r) for r in ctx.state["orchestrator:searches"]],
        shown,
        blocks=ctx.state["orchestrator:specs"],
        earlier=(),
        warnings={},
    )
    choice = submission_service.measure_choices(pins)[FRANCE_KENYA_NET]
    decision = submission_service._measure_decision(
        "counted_as", FRANCE_KENYA_NET, choice, user=None
    )

    assert pins[FRANCE_KENYA_NET].settled
    assert pins[FRANCE_KENYA_NET].other_count_of == (gross if count_of else None)
    assert (decision.options, decision.chosen, decision.rationale) == (
        options,
        chosen,
        rationale,
    )


@pytest.mark.parametrize(
    ("answer", "code"),
    [
        (
            ToolCallResult(is_error=True, structured_content={"code": "spec_not_resolvable"}),
            ToolErrorCode.DEFINITION_NOT_HELD.value,
        ),
        (
            ToolCallResult(is_error=False, **search_result_parts(FRANCE_KENYA)),
            ToolErrorCode.DEFINITION_NOT_HELD.value,
        ),
        (
            ToolCallResult(
                is_error=True,
                structured_content={
                    "code": "service_unavailable",
                    "retry_mode": "retry_after_delay",
                },
            ),
            HarnessCode.TRANSIENT_UNAVAILABLE,
        ),
    ],
    ids=["refused", "another-dataset", "unreachable"],
)
async def test_a_fetch_of_another_count_search_cannot_read_is_refused_without_get_data(
    answer: ToolCallResult, code: str
):
    tools, ctx, executor = await _searched_france_kenya(FakeSurface(answer))

    refused = await tools["fetch"](FRANCE_KENYA_NET, ctx)

    assert refused["code"] == code
    assert FRANCE_KENYA_NET in refused["refusal"]
    assert not [call for call in executor.calls if call[0] == "get_data"]
    assert FRANCE_KENYA_NET not in ctx.state["orchestrator:specs"]


def test_plan_records_the_brief_once_per_turn():
    tools, ctx = _tools()

    first = tools["plan"]("Kenya's aid as a share of GDP since 2010", ["the share since 2010"], ctx)
    ctx.state["orchestrator:pending"] = None  # the workflow took it
    again = tools["plan"]("Kenya's aid as a share of GDP since 2010", ["the share since 2010"], ctx)

    assert first["status"].startswith("Recorded")
    assert pending_action({"orchestrator:pending": {"kind": "plan", "brief": "b"}}) == PendingPlan(
        brief="b"
    )
    assert "limit" in again["error"]


@pytest.mark.parametrize(
    "asks",
    [
        [],
        [f"output {number}" for number in range(MAX_PLAN_ASKS + 1)],
        ["the total since 2010", "  "],
        ["x" * (MAX_ASK_CHARS + 1)],
    ],
)
def test_plan_refuses_asks_past_the_planner_limits_without_spending_the_call(asks):
    tools, ctx = _tools()

    refused = tools["plan"]("France's aid to Guatemala", asks, ctx)
    recorded = tools["plan"]("France's aid to Guatemala", [" the total since 2010 "], ctx)

    assert refused["code"] == ToolErrorCode.REQUEST_INVALID.value
    assert refused["legal"] == {"asks": [1, MAX_PLAN_ASKS], "ask_chars": [1, MAX_ASK_CHARS]}
    assert HANDED_OFF not in refused
    assert recorded[HANDED_OFF] == "plan"
    assert pending_action(ctx.state) == PendingPlan(
        brief="France's aid to Guatemala", asks=["the total since 2010"]
    )


_BY_CREDITOR = {
    "variable": "general government debt service by creditor",
    "time": "2031",
    "open_roles": ["creditor"],
}


async def _searched(part: dict[str, Any], status: str = "definite"):
    """The tools and context after one search of `part` that read as `status`."""
    reading = {"variable": part["variable"], "status": status}
    if status == "definite":
        reading["spec_id"] = SPEC_AID
    tools, ctx = _tools(_resolver(_digest(reading, kind="resolution")))
    await tools["search"](ctx, [part])
    return tools, ctx


async def test_plan_refuses_asks_that_leave_out_a_party_the_search_held_open():
    tools, ctx = await _searched(_BY_CREDITOR)

    refused = tools["plan"]("Debt service by creditor", ["Debt service by creditor"], ctx)
    recorded = tools["plan"](
        "Debt service by creditor",
        [{"text": "Debt service by creditor", "by": ["creditor", "creditor"]}],
        ctx,
    )

    assert refused["invalid"] == [{"loc": "asks", "type": "breakdown_missing", "party": "creditor"}]
    assert "`by`" in refused["error"] and "`over`" in refused["error"]
    assert recorded[HANDED_OFF] == "plan"
    assert pending_action(ctx.state) == PendingPlan(
        brief="Debt service by creditor",
        asks=["Debt service by creditor"],
        ask_breakdowns=[AskBreakdown(ask=0, by=("creditor",))],
    )


@pytest.mark.parametrize(
    ("part", "status"),
    [
        (_BY_CREDITOR, "no_data"),
        ({"variable": "aid", "entities": [{"text": "France", "role": "from"}]}, "definite"),
    ],
    ids=["no_data", "named_party"],
)
async def test_plan_takes_asks_without_parties_when_no_settled_search_held_one_open(
    part: dict[str, Any], status: str
):
    tools, ctx = await _searched(part, status)

    recorded = tools["plan"]("the brief", ["the total"], ctx)

    assert recorded[HANDED_OFF] == "plan"
    assert pending_action(ctx.state) == PendingPlan(brief="the brief", asks=["the total"])


_FROM_ANY_ORIGIN = {**_BY_CREDITOR, "open_roles": ["origin"]}


@pytest.mark.parametrize(
    "parts", [[_FROM_ANY_ORIGIN], [_FROM_ANY_ORIGIN, _BY_CREDITOR]], ids=["origin", "then-creditor"]
)
async def test_plan_takes_an_ask_naming_the_held_side_in_another_word(parts: list[dict[str, Any]]):
    tools, ctx = await _searched(parts[0])
    for part in parts[1:]:
        await tools["search"](ctx, [part])

    recorded = tools["plan"](
        "Debt service by creditor", [{"text": "Debt service by creditor", "by": ["creditor"]}], ctx
    )

    assert recorded[HANDED_OFF] == "plan"


async def test_plan_refuses_asks_naming_one_of_two_parties_two_flows_held_open():
    tools, ctx = await _searched({"variable": "aid by donor", "open_roles": ["donor"]})
    await tools["search"](ctx, [_BY_CREDITOR])

    refused = tools["plan"](
        "brief", [{"text": "aid by donor", "by": ["donor"]}, "total debt service"], ctx
    )

    assert refused["invalid"] == [{"loc": "asks", "type": "breakdown_missing", "party": "creditor"}]


async def test_plan_refuses_an_ask_listing_two_parties_of_one_side_and_takes_an_ask_for_each():
    tools, ctx = await _searched({"variable": "aid by donor", "open_roles": ["donor"]})
    await tools["search"](ctx, [_BY_CREDITOR])

    refused = tools["plan"](
        "brief", [{"text": "aid by donor, debt by creditor", "by": ["donor", "creditor"]}], ctx
    )
    recorded = tools["plan"](
        "brief",
        [{"text": "aid by donor", "by": ["donor"]}, {"text": "debt", "by": ["creditor"]}],
        ctx,
    )

    assert refused["invalid"] == [{"loc": "asks.0", "type": "value_error"}]
    assert recorded[HANDED_OFF] == "plan"
    assert pending_action(ctx.state) == PendingPlan(
        brief="brief",
        asks=["aid by donor", "debt"],
        ask_breakdowns=[
            AskBreakdown(ask=0, by=("donor",)),
            AskBreakdown(ask=1, by=("creditor",)),
        ],
    )


async def test_plan_names_the_parties_of_a_side_the_search_held_open_by_its_column():
    tools, ctx = await _searched(_FROM_ANY_ORIGIN)

    refused = tools["plan"](
        "Debt service by debtor", [{"text": "Debt service by debtor", "by": ["debtor"]}], ctx
    )

    assert refused["invalid"] == [
        {"loc": "asks", "type": "breakdown_missing", "party": "donor/creditor/exporter"}
    ]
    assert "held donor/creditor/exporter open" in refused["error"]
    assert not re.search(r'(?<!one of )"donor"', refused["error"])
    assert pending_action(ctx.state) is None


async def test_plan_carries_the_asks_put_across_years_by_number():
    tools, ctx = await _searched(_BY_CREDITOR)

    recorded = tools["plan"](
        "Total debt service between 2015 and 2022",
        [
            {"text": "Debt service by creditor", "by": ["creditor"]},
            {"text": "The total between 2015 and 2022", "over": ["creditor"], "across_years": True},
        ],
        ctx,
    )

    assert recorded[HANDED_OFF] == "plan"
    assert pending_action(ctx.state) == PendingPlan(
        brief="Total debt service between 2015 and 2022",
        asks=["Debt service by creditor", "The total between 2015 and 2022"],
        ask_breakdowns=[
            AskBreakdown(ask=0, by=("creditor",)),
            AskBreakdown(ask=1, over=("creditor",)),
        ],
        asks_across_years=[1],
    )


@pytest.mark.parametrize(
    "over",
    [("creditor",), ("donor", "creditor")],
    ids=["one-word", "two-words-for-one-side"],
)
async def test_plan_takes_a_party_the_search_held_open_that_an_ask_totals_across(
    over: tuple[PartyRole, ...],
):
    tools, ctx = await _searched(_BY_CREDITOR)

    recorded = tools["plan"](
        "Total debt service", [{"text": "Total debt service", "over": list(over)}], ctx
    )

    assert recorded[HANDED_OFF] == "plan"
    assert pending_action(ctx.state) == PendingPlan(
        brief="Total debt service",
        asks=["Total debt service"],
        ask_breakdowns=[AskBreakdown(ask=0, over=over)],
    )


_US_SHARE_OF_KENYA = {
    "variable": "ODA",
    "entities": [{"text": "Kenya", "role": "to"}, {"text": "United States", "role": "from"}],
    "operations": [
        {"verb": "share_of", "phrase": "share from the United States", "over": "origin"}
    ],
}


_EACH_DONORS_SHARE_OF_KENYA = {
    **_US_SHARE_OF_KENYA,
    "entities": [{"text": "Kenya", "role": "to"}],
    "open_roles": ["donor"],
}


@pytest.mark.parametrize(
    ("part", "ask", "taken"),
    [
        pytest.param(_US_SHARE_OF_KENYA, "US share of ODA to Kenya", False, id="no-party"),
        pytest.param(
            _US_SHARE_OF_KENYA,
            {"text": "US share of ODA to Kenya", "by": ["donor"]},
            False,
            id="named-member-by",
        ),
        pytest.param(
            _US_SHARE_OF_KENYA,
            {"text": "US share of ODA to Kenya", "over": ["donor"]},
            True,
            id="named-member-over",
        ),
        pytest.param(
            _EACH_DONORS_SHARE_OF_KENYA,
            {"text": "each donor's share", "by": ["donor"]},
            True,
            id="held-open-by",
        ),
    ],
)
async def test_plan_holds_a_share_searchs_side_to_an_ask_totalling_across_it(
    part: dict[str, Any], ask: str | dict[str, Any], taken: bool
):
    # The whole of a share over origin spans every donor, so the ask the
    # share answers totals across them, which the plan then holds it to. A
    # search holding donors open lists each, so `by` answers it too.
    tools, ctx = await _searched(part)

    recorded = tools["plan"]("brief", [ask], ctx)

    if taken:
        assert recorded[HANDED_OFF] == "plan"
        return
    assert recorded["invalid"] == [
        {"loc": "asks", "type": "share_whole_unstated", "party": "donor/creditor/exporter"}
    ]


@pytest.mark.parametrize("by", ["creditor", "donor"], ids=["one-word", "two-words-for-one-side"])
async def test_plan_refuses_an_ask_that_lists_and_totals_one_party(by: str):
    tools, ctx = await _searched(_BY_CREDITOR)

    refused = tools["plan"](
        "brief", [{"text": "Debt service", "by": [by], "over": ["creditor"]}], ctx
    )

    assert refused["invalid"] == [{"loc": "asks.0", "type": "value_error"}]
    assert pending_action(ctx.state) is None


async def test_the_breakdown_refusal_spends_the_invalid_argument_budget_not_the_plan():
    tools, ctx = await _searched(_BY_CREDITOR)

    for _ in range(BUDGETS["invalid_arguments"]):
        assert "invalid" in tools["plan"]("brief", ["Debt service"], ctx)
    spent = tools["plan"]("brief", ["Debt service"], ctx)

    assert "limit" in spent["error"]
    assert "plan" not in ctx.state[ORCHESTRATOR_CALLS_KEY]
    assert pending_action(ctx.state) is None


# --- the skill tools and explain_dfo ----------------------------------------


class FakeSurface:
    def __init__(self, result: ToolCallResult) -> None:
        self.result, self.calls = result, []

    async def list_tools(self):
        return []

    async def call_tool(self, *, op, arguments, on_progress=None) -> ToolCallResult:
        self.calls.append((op, arguments))
        return self.result


async def test_get_skill_loads_a_skill_through_the_tool_surface():
    surface = FakeSurface(ToolCallResult(is_error=False, text="---\nname: ODA\n---\nAid is..."))
    tools, ctx = _tools(surface=surface)

    loaded = await tools["get_skill"]("oda-measures", ctx)

    assert surface.calls[0][0] == "get_skill"
    assert surface.calls[0][1] == {"skill_id": "oda-measures"}
    assert loaded == {"skill": "---\nname: ODA\n---\nAid is..."}


async def test_get_skill_reads_a_file_and_on_with_the_offset_and_digest_a_page_named():
    surface = FakeSurface(ToolCallResult(is_error=False, text="the rest"))
    tools, ctx = _tools(surface=surface)

    read = await tools["get_skill"](
        "oda-measures", ctx, path="SKILL.md", offset=32000, digest="sha256:" + "0" * 64
    )
    first = await tools["get_skill"]("oda-measures", ctx, path="references/grant.md")

    assert {op for op, _ in surface.calls} == {"get_skill"}
    assert [arguments for _, arguments in surface.calls] == [
        {
            "skill_id": "oda-measures",
            "path": "SKILL.md",
            "offset": 32000,
            "digest": "sha256:" + "0" * 64,
        },
        {"skill_id": "oda-measures", "path": "references/grant.md"},
    ]
    assert read == first == {"skill": "the rest"}


@pytest.mark.parametrize(
    ("path", "budget", "kind"),
    [(None, "get_skill", "first page"), ("SKILL.md", "get_skill_file", "file")],
    ids=["first-pages", "files"],
)
async def test_first_page_reads_and_file_reads_each_spend_their_own_limit(
    path: str | None, budget: str, kind: str
):
    surface = FakeSurface(ToolCallResult(is_error=False, text="page"))
    tools, ctx = _tools(surface=surface)
    other = None if path else "SKILL.md"

    for _ in range(BUDGETS[budget]):
        assert await tools["get_skill"]("oda-measures", ctx, path=path) == {"skill": "page"}
    spent = await tools["get_skill"]("oda-measures", ctx, path=path)
    still_open = await tools["get_skill"]("oda-measures", ctx, path=other)

    assert _stated(spent) == (HarnessCode.TOOL_BUDGET_SPENT, "do_not_retry")
    assert spent["error"].startswith("get_skill reading a ") and kind in spent["error"]
    assert "get_skill_file" not in spent["error"]
    assert still_open == {"skill": "page"}
    assert len(surface.calls) == BUDGETS[budget] + 1


async def test_get_skill_reports_a_refusal_and_its_absence():
    refused = ToolCallResult(
        is_error=True, structured_content={"message": "no such skill"}, text=""
    )
    tools, ctx = _tools(surface=FakeSurface(refused))
    assert await tools["get_skill"]("nope", ctx) == {
        "error": "no such skill",
        "code": "unspecified",
        "retry_mode": "do_not_retry",
    }

    # The service's own code and retry mode come with its message.
    body = {"message": "no such skill", "code": "skill_not_found", "retry_mode": "do_not_retry"}
    tools, ctx = _tools(
        surface=FakeSurface(refused.model_copy(update={"structured_content": body}))
    )
    assert _stated(await tools["get_skill"]("nope", ctx)) == ("skill_not_found", "do_not_retry")

    tools, ctx = _tools()
    unavailable = await tools["get_skill"]("nope", ctx)
    assert "not available" in unavailable["error"]
    assert _stated(unavailable) == ("tool_not_configured", "do_not_retry")


class UnreachableSurface(FakeSurface):
    """A surface whose call times out, as `compiler.surface`'s per-tool timeout raises.

    `retryable` is the mark the raise site gives the error."""

    def __init__(self, result: ToolCallResult, *, retryable: bool = True) -> None:
        super().__init__(result)
        self.retryable = retryable

    async def call_tool(self, *, op, arguments, on_progress=None) -> ToolCallResult:
        self.calls.append((op, arguments))
        raise ToolSurfaceUnavailableError(f"{op} timed out after 30s", retryable=self.retryable)


async def test_a_skill_read_that_does_not_complete_is_a_retryable_error_for_the_model():
    surface = UnreachableSurface(ToolCallResult(is_error=False, text=""))
    tools, ctx = _tools(surface=surface)

    answered = await tools["get_skill"]("oda-measures", ctx)

    assert answered == {
        "error": "get_skill could not reach data-mcp just now. Call it again, or answer "
        "without this skill.",
        "code": "transient_unavailable",
        "retry_mode": "retry_after_delay",
    }
    assert len(surface.calls) == 1


async def test_a_skill_read_against_a_server_that_is_down_is_a_retryable_error_for_the_model():
    tools, ctx = _tools(surface=unreachable_surface())

    answered = await tools["get_skill"]("oda-measures", ctx)

    assert _stated(answered) == ("transient_unavailable", "retry_after_delay")


async def test_a_skill_read_that_cannot_complete_on_a_retry_is_not_offered_one():
    surface = UnreachableSurface(ToolCallResult(is_error=False, text=""), retryable=False)
    tools, ctx = _tools(surface=surface)

    answered = await tools["get_skill"]("oda-measures", ctx)

    assert _stated(answered) == ("tool_not_configured", "do_not_retry")
    assert "Call it again" not in answered["error"]


_COUNTS = (
    "DFO holds 108,905 indicators in 92 datasets from 42 publishers, with data for 230 "
    "countries. Aid data covers 172 donors and 235 recipients from 1960 to 2024."
)
_SEARCH_CATALOGUE_BODY = {
    "catalogue_version": "2026-10-11T04:00:00Z",
    "counts": {
        "indicators": 108905,
        "datasets": 92,
        "publishers": 42,
        "countries": 230,
        "aid": {"donors": 172, "recipients": 235, "years": {"first": 1960, "last": 2024}},
    },
}


class _CatalogueClient:
    """The upstream client `data_mcp.catalogue_counts` reads, answering the search
    catalogue route with `body`, or raising `error`."""

    def __init__(self, body: object = None, error: Exception | None = None) -> None:
        self.body = body
        self.error = error
        self.requests: list[tuple[str, str]] = []

    async def request(self, method: str, path: str, **_: object):
        self.requests.append((method, path))
        if self.error is not None:
            raise self.error
        return SimpleNamespace(json=lambda: self.body)


@pytest.fixture
def search_catalogue_client():
    """A search catalogue client installed as data-mcp's own for the test, so
    `explain_dfo` reads no network."""
    client = _CatalogueClient(_SEARCH_CATALOGUE_BODY)
    client_holder.set_client(client)  # ty: ignore[invalid-argument-type]
    yield client
    client_holder.set_client(None)


@pytest.mark.parametrize(
    ("client", "counts"),
    [
        (_CatalogueClient(_SEARCH_CATALOGUE_BODY), _COUNTS),
        # apis answers 503 while no search catalogue is published.
        (
            _CatalogueClient(error=UpstreamError(status=503, code="service_unavailable")),
            COUNTS_UNAVAILABLE,
        ),
        (_CatalogueClient(error=UpstreamError(status=None, code=None)), COUNTS_UNAVAILABLE),
        # A body of the wrong shape is a pydantic ValidationError, and one that is
        # not JSON a ValueError: neither fails the turn.
        (
            _CatalogueClient({"catalogue_version": "v", "counts": {}}),
            COUNTS_UNAVAILABLE,
        ),
    ],
    ids=["read", "no_catalogue_published", "never_answered", "wrong_shape"],
)
async def test_explain_dfo_reads_dfo_faq_through_the_surface_and_the_counts_from_the_catalogue(
    client: _CatalogueClient, counts: str
):
    """dfo-faq comes through the bare surface: the recording one would put more
    steps beside `explain_dfo`'s own. The counts are read as library code from the
    search catalogue and call no tool. Counts that could not be read are named
    unavailable, never quoted."""
    recorded = FakeSurface(ToolCallResult(is_error=False, text="unused"))
    bare = FakeSurface(ToolCallResult(is_error=False, text="# The DFO\nBuilt by ONE Data."))
    tools, _ = _tools(surface=recorded, dfo_faq_surface=bare)
    client_holder.set_client(client)  # ty: ignore[invalid-argument-type]
    try:
        explained = await tools["explain_dfo"]()
    finally:
        client_holder.set_client(None)

    assert bare.calls == [("get_skill", {"skill_id": "dfo-faq"})]
    assert recorded.calls == []
    assert client.requests == [("GET", "/api/search/catalogue")]
    assert explained == {"explainer": "# The DFO\nBuilt by ONE Data.", "counts": counts}


@pytest.mark.parametrize(
    ("ref", "arguments", "key"),
    [(None, {}, "catalogue"), ("dc/d/Some_Dataset", {"ref": "dc/d/Some_Dataset"}, "documentation")],
)
async def test_sources_reads_data_mcp_s_catalogue_off_the_activity_feed(
    ref: str | None, arguments: dict[str, str], key: str
):
    """The orchestrator holds data-mcp's `sources`, the listing of every
    dataset DFO holds by one name each. It reads through the bare surface, so
    its own call is the step the user sees."""
    recorded = FakeSurface(ToolCallResult(is_error=False, text="unused"))
    bare = FakeSurface(ToolCallResult(is_error=False, text="## A publisher"))
    tools, ctx = _tools(surface=recorded, dfo_faq_surface=bare)

    assert "sources" in tools
    read = await tools["sources"](ctx, ref=ref)

    assert bare.calls == [("sources", arguments)]
    assert recorded.calls == []
    assert read == {key: "## A publisher"}


async def test_a_cut_catalogue_returns_cut():
    cut = ToolCallResult(is_error=False, text="## A publisher", structured_content={"cut": True})
    tools, ctx = _tools(dfo_faq_surface=FakeSurface(cut))

    read = await tools["sources"](ctx)

    assert read == {"catalogue": "## A publisher", "cut": True}


@pytest.mark.parametrize(
    ("surface", "stated"),
    [
        pytest.param(
            UnreachableSurface(ToolCallResult(is_error=False, text="")),
            ("transient_unavailable", "retry_after_delay"),
            id="timed-out",
        ),
        pytest.param(
            UnreachableSurface(ToolCallResult(is_error=False, text=""), retryable=False),
            ("tool_not_configured", "do_not_retry"),
            id="not-covered",
        ),
        pytest.param(
            FakeSurface(
                ToolCallResult(
                    is_error=True,
                    text="unused",
                    structured_content={
                        "code": "node_not_held",
                        "retry_mode": "correct_and_retry",
                        "message": "DFO does not hold dc/d/Some_Dataset.",
                    },
                )
            ),
            ("node_not_held", "correct_and_retry"),
            id="refused",
        ),
        pytest.param(None, ("tool_not_configured", "do_not_retry"), id="no-surface"),
    ],
)
async def test_a_sources_read_that_fails_says_whether_to_call_again(
    surface: FakeSurface | None, stated: tuple[str, str]
):
    """A timeout may be retried. A surface that does not cover data-mcp, or none at
    all, may not. A refusal keeps data-mcp's own code and retry mode."""
    tools, ctx = _tools(dfo_faq_surface=surface)

    answered = await tools["sources"](ctx, ref="dc/d/Some_Dataset")

    assert _stated(answered) == stated
    if stated[0] == "node_not_held":
        assert answered["error"] == "DFO does not hold dc/d/Some_Dataset."


async def test_a_transient_sources_failure_and_its_retry_leave_room_for_the_ref_read():
    """The budget holds the catalogue, one retry and the `ref` documentation read,
    so a transient failure, its retry and the `ref` call all run, and a fourth is refused."""

    class FailsOnce(FakeSurface):
        async def call_tool(self, *, op, arguments, on_progress=None) -> ToolCallResult:
            self.calls.append((op, arguments))
            if len(self.calls) == 1:
                raise ToolSurfaceUnavailableError("sources timed out after 60s", retryable=True)
            return self.result

    surface = FailsOnce(ToolCallResult(is_error=False, text="## A publisher"))
    tools, ctx = _tools(dfo_faq_surface=surface)

    first = await tools["sources"](ctx)
    retried = await tools["sources"](ctx)
    documented = await tools["sources"](ctx, ref="dc/d/Some_Dataset")

    assert _stated(first) == ("transient_unavailable", "retry_after_delay")
    assert retried == {"catalogue": "## A publisher"}
    assert documented == {"documentation": "## A publisher"}
    assert len(surface.calls) == 3

    fourth = await tools["sources"](ctx)
    assert _stated(fourth)[0] == "tool_budget_spent"
    assert len(surface.calls) == 3


@pytest.mark.parametrize(
    ("surface", "said"),
    [
        (
            FakeSurface(
                ToolCallResult(is_error=True, structured_content={"code": "capability_unavailable"})
            ),
            CANNOT_DESCRIBE_DFO,
        ),
        (
            FakeSurface(
                ToolCallResult(is_error=True, structured_content={"code": "skill_not_found"})
            ),
            CANNOT_DESCRIBE_DFO,
        ),
        (
            FakeSurface(
                ToolCallResult(is_error=True, structured_content={"code": "service_unavailable"})
            ),
            DFO_FAQ_NOT_READ,
        ),
        (UnreachableSurface(ToolCallResult(is_error=False, text="")), DFO_FAQ_NOT_READ),
    ],
)
async def test_explain_dfo_says_plainly_when_dfo_faq_cannot_be_read(
    surface: FakeSurface, said: str, search_catalogue_client: _CatalogueClient
):
    tools, _ = _tools(dfo_faq_surface=surface)

    answered = await tools["explain_dfo"]()

    assert answered["error"] == said
    assert _stated(answered) == (
        ("tool_not_configured", "do_not_retry")
        if said == CANNOT_DESCRIBE_DFO
        else ("transient_unavailable", "retry_after_delay")
    )


# --- recall -----------------------------------------------------------------


def _recall_callable(state: ConversationState):
    async def recall_part(**target: Any) -> dict[str, Any]:
        return state.recall_part(**target)

    return recall_part


# --- remove_cards -------------------------------------------------------------


def _remove_callable(state: ConversationState):
    async def remove(*, component_ids: list[str], all_cards: bool) -> CardRemoval:
        return remove_cards(state, component_ids, all_cards=all_cards)

    return remove


def _two_card_canvas() -> ConversationState:
    state = ConversationState(conversation_id="c1")
    for cid, title in (("cmp_01", "Aid to Kenya"), ("cmp_02", "Aid to Ghana")):
        land_component(
            state,
            {
                "component_id": cid,
                "revision": 1,
                "type": "line_chart",
                "payload": {"component": {"title": {"text": title}}},
            },
        )
    return state


async def test_remove_cards_takes_named_cards_off_and_says_which_it_never_held():
    state = _two_card_canvas()
    tools, ctx = _tools(remove_cards=_remove_callable(state))

    answer = await tools["remove_cards"](ctx, ["cmp_01", "cmp_99", "cmp_99"])

    assert answer == {
        "removed": ["cmp_01"],
        "not_in_conversation": ["cmp_99"],
        "titles": {"cmp_01": "Aid to Kenya"},
    }
    assert state.composition is not None
    assert [b.component_id for b in state.composition.blocks] == ["cmp_02"]


async def test_remove_cards_clears_the_canvas_and_refuses_a_call_that_names_nothing():
    state = _two_card_canvas()
    tools, ctx = _tools(remove_cards=_remove_callable(state))

    nothing = await tools["remove_cards"](ctx)
    cleared = await tools["remove_cards"](ctx, all_cards=True)
    again = await tools["remove_cards"](ctx, all_cards=True)
    # A fresh turn, since the three calls above spend remove_cards' budget.
    tools, ctx = _tools(remove_cards=_remove_callable(state))
    named = await tools["remove_cards"](ctx, ["cmp_99"], all_cards=True)

    assert _stated(nothing) == ("tool_arguments_invalid", "correct_and_retry")
    assert cleared == {
        "removed": ["cmp_01", "cmp_02"],
        "titles": {"cmp_01": "Aid to Kenya", "cmp_02": "Aid to Ghana"},
    }
    assert again == {"removed": [], "note": "The canvas was already empty."}
    assert {key: value for key, value in named.items() if key != "note"} == {
        "removed": [],
        "not_in_conversation": ["cmp_99"],
    }


async def test_remove_cards_leaves_a_pinned_card_and_names_it():
    state = _two_card_canvas()
    assert state.composition is not None
    state.composition.blocks[0].pinned = True
    tools, ctx = _tools(remove_cards=_remove_callable(state))

    pinned_only = await tools["remove_cards"](ctx, ["cmp_01"])
    cleared = await tools["remove_cards"](ctx, all_cards=True)
    mixed = await tools["remove_cards"](ctx, ["cmp_01", "cmp_02", "cmp_99"])

    assert pinned_only["removed"] == []
    assert pinned_only["kept_pinned"] == ["cmp_01"]
    assert "Unpin from Canvas" in pinned_only["note"]
    assert cleared == {
        "removed": ["cmp_02"],
        "kept_pinned": ["cmp_01"],
        "titles": {"cmp_02": "Aid to Ghana", "cmp_01": "Aid to Kenya"},
    }
    assert [b.component_id for b in state.composition.blocks] == ["cmp_01"]
    assert {key: value for key, value in mixed.items() if key != "note"} == {
        "removed": [],
        "kept_pinned": ["cmp_01"],
        "already_off": ["cmp_02"],
        "not_in_conversation": ["cmp_99"],
        "titles": {"cmp_01": "Aid to Kenya"},
    }


async def test_removing_a_card_already_off_the_canvas_is_done_not_refused():
    """A hidden or removed card is already where the user asked; refusing it
    showed raw ids in Activity (UAT A6)."""
    state = _two_card_canvas()
    tools, ctx = _tools(remove_cards=_remove_callable(state))
    await tools["remove_cards"](ctx, ["cmp_01"])

    again = await tools["remove_cards"](ctx, ["cmp_01", "cmp_01"])
    unknown = await tools["remove_cards"](ctx, ["cmp_99", "cmp_99"])

    assert again == {
        "removed": [],
        "already_off": ["cmp_01"],
        "note": "Those cards were already off the canvas.",
    }
    assert _stated(unknown) == ("card_not_found", "correct_and_retry")
    assert "cmp_99" not in unknown["error"]


async def test_remove_cards_is_unavailable_without_a_conversation():
    tools, ctx = _tools()

    unavailable = ("tool_not_configured", "do_not_retry")
    assert _stated(await tools["remove_cards"](ctx, ["cmp_01"])) == unavailable
    assert _stated(await tools["recall"]("plan", ctx)) == unavailable


async def test_recall_returns_an_earlier_turns_plan_record_and_refuses_a_turn_without_one():
    state = ConversationState(conversation_id="c1")
    plan = _top_donors()[1]
    state.turns = [
        {"user": "q1", "assistant": "a1", "plans": [plan.model_dump(mode="json")]},
        {"user": "q2", "assistant": "a2"},
    ]
    tools, ctx = _tools(recall_part=_recall_callable(state))

    found = await tools["recall"]("plan", ctx, turn=1)
    refused = await tools["recall"]("plan", ctx, turn=2)

    assert found["turn"] == 1
    assert found["text"] == [plan.render(budget=4_000)]
    assert refused["code"] == "request_invalid"
    assert refused["legal"] == {"turns": [1]}


async def test_a_canvas_listing_does_not_spend_the_detail_reads():
    """Looking at the canvas has its own small allowance, so a listing
    followed by three card reads all go through."""
    state = ConversationState(conversation_id="c1")
    land_component(
        state,
        {"component_id": "cmp_01", "revision": 1, "type": "line_chart", "title": "Aid"},
    )
    tools, ctx = _tools(recall_part=_recall_callable(state))

    listing = await tools["recall"]("canvas", ctx)
    reads = [await tools["recall"]("canvas", ctx, component_id="cmp_01") for _ in range(3)]

    assert [card["component_id"] for card in listing["blocks"]] == ["cmp_01"]
    assert all("error" not in read for read in reads)
    for _ in range(BUDGETS["recall_canvas"] - 1):
        await tools["recall"]("canvas", ctx)
    assert "limit" in (await tools["recall"]("canvas", ctx))["error"]


async def test_recall_is_limited_per_turn_and_unavailable_without_a_conversation():
    tools, ctx = _tools()
    unavailable = await tools["recall"]("plan", ctx)

    assert "not available" in unavailable["error"]

    ctx.state["orchestrator:calls"] = {"recall": BUDGETS["recall"]}
    assert "limit" in (await tools["recall"]("plan", ctx))["error"]


class EmptyExecutor(FakeExecutor):
    """get_data's outcome for apis' real zero-row mint (Kenya health spending,
    1960-1970, on dev 2026-10-07): 200, `coverage.rows` 0 and an `empty_result` warning."""

    async def __call__(self, *, tool: str, args: dict[str, Any], on_progress: Any = None):
        if tool == "get_data":
            self.calls.append((tool, args))
            return {
                "outcome": "ok",
                "frame_refs": [REF],
                "summary": None,
                "rows": 0,
                "warnings": [
                    {
                        "code": "empty_result",
                        "severity": "warn",
                        "message": "The materialised frame holds zero observations.",
                    }
                ],
            }
        return await super().__call__(tool=tool, args=args, on_progress=on_progress)


async def test_fetch_of_data_with_no_observations_is_refused_and_registers_no_frame():
    executor = EmptyExecutor()
    tools, ctx = _tools(executor=executor)

    result = await tools["fetch"](SPEC_LIFE, ctx)

    assert result["code"] == "empty_result"
    assert "no observations" in result["refusal"]
    assert "frames" not in result
    assert [tool for tool, _ in executor.calls] == ["get_data"]
    assert not ctx.state.get("orchestrator:frames")


async def test_fetch_of_empty_data_again_unchanged_answers_without_a_call():
    executor = EmptyExecutor()
    tools, ctx = _tools(executor=executor)

    await tools["fetch"](SPEC_LIFE, ctx)
    again = await tools["fetch"](SPEC_LIFE, ctx)

    assert [tool for tool, _ in executor.calls] == ["get_data"]
    assert again["code"] == "empty_result"
    assert again["same_data_as"] == SPEC_LIFE


async def test_fetch_of_empty_data_through_an_equivalent_spec_records_it_under_its_own_id():
    executor = EmptyExecutor()
    tools, ctx = _tools(executor=executor)
    ctx.state["orchestrator:specs"] = {
        SPEC_AID: _role_open_block(SPEC_AID),
        SPEC_LIFE: _role_open_block(SPEC_LIFE),
    }

    await tools["fetch"](SPEC_AID, ctx)
    again = await tools["fetch"](SPEC_LIFE, ctx)

    assert [tool for tool, _ in executor.calls] == ["get_data"]
    assert again["spec_id"] == SPEC_LIFE
    assert again["same_data_as"] == SPEC_AID


class FacetRefusingExecutor(FakeExecutor):
    """get_data's outcome for apis' real refusal of a Euro unit on Kenya and Ghana
    health spending (dev, 2026-10-07)."""

    async def __call__(self, *, tool: str, args: dict[str, Any], on_progress: Any = None):
        self.calls.append((tool, args))
        return {
            "outcome": "refusal",
            "refusal": {
                "code": "default_facet_undefined",
                "retry_mode": "correct_and_retry",
                "message": "The platform refused the requested data for Kenya, Ghana.",
                "fix": {
                    "issues": [
                        {
                            "axis": "unit",
                            "alternatives": [{"ref": "USDollar", "label": "USDollar"}],
                            "truncated": False,
                            "code": None,
                            "detail": None,
                        }
                    ],
                    "detail": "one or more facet axes could not be resolved",
                    "retryable": False,
                },
            },
        }


async def test_fetch_refusal_carries_the_platforms_details_and_retry_mode():
    tools, ctx = _tools(executor=FacetRefusingExecutor())

    result = await tools["fetch"](SPEC_LIFE, ctx)

    assert result["code"] == "default_facet_undefined"
    assert result["retry_mode"] == "correct_and_retry"
    assert result["fix"]["issues"][0]["alternatives"] == [{"ref": "USDollar", "label": "USDollar"}]


async def test_remove_cards_stops_at_its_turn_budget():
    state = _two_card_canvas()
    tools, ctx = _tools(remove_cards=_remove_callable(state))
    for _ in range(BUDGETS["remove_cards"]):
        await tools["remove_cards"](ctx, all_cards=True)
    land_component(state, {"component_id": "cmp_new", "revision": 1, "type": "table"})

    refused = await tools["remove_cards"](ctx, all_cards=True)

    assert "error" in refused
    assert [b.component_id for b in state.composition.blocks] == ["cmp_new"]


async def test_source_name_choices_reach_the_agent_and_saved_ledger():

    groups = [
        {
            "text": "shared",
            "candidates": [
                {"ref": "provenance/a", "label": "Publisher A", "kind": "provenance"},
                {"ref": "provenance/b", "label": "Publisher B", "kind": "provenance"},
            ],
        }
    ]
    envelope = {
        "status": "no_data",
        "parts": [
            {
                "status": "no_data",
                "variable_text": "aid",
                "no_data": {
                    "category": "unresolved",
                    "reason": "source_ambiguous",
                    "ambiguous_sources": groups,
                },
            }
        ],
    }
    tools, ctx = _tools(_resolver(resolver_digest(envelope)))
    found = await tools["search"](ctx, [{"variable": "aid", "sources": [{"text": "shared"}]}])
    assert found["parts"][0]["ambiguous_sources"] == groups
    reading = SearchReading.model_validate(ctx.state["orchestrator:searches"][0])
    rendered = render_readings([reading], budget=10000).text
    assert "Publisher A [provenance/a]" in rendered
    assert "Publisher B [provenance/b]" in rendered


async def test_source_alias_confirmation_survives_an_orchestrator_pin():

    envelope = {
        "status": "definite",
        "parts": [
            {
                "status": "definite",
                "variable_text": "aid",
                "restatement": {"sources": [{"text": "DAC", "polarity": "include", "ref": None}]},
                "spec": {
                    **SINGLE_BLOCK,
                    "resolved": {
                        **SINGLE_BLOCK["resolved"],
                        "facets": {
                            "provenance": {"ref": "provenance/OECDDAC2A", "label": "OECD DAC2a"}
                        },
                    },
                },
            }
        ],
    }
    tools, ctx = _tools(_resolver(resolver_digest(envelope)))
    await tools["search"](ctx, [{"variable": "aid", "sources": [{"text": "DAC"}]}])
    source = source_from_spec_block(ctx.state["orchestrator:specs"][SPEC_LIFE])
    requirement = DatasetRequirement(
        id="aid",
        measure="aid",
        across=("recipient",),
        period=Period(start=2020, end=2023),
        source="DAC",
    )
    assert EvidenceIssueCode.SOURCE_MISMATCH not in [
        f.code for f in check_evidence(requirement, evidence_from_source(source))
    ]


async def test_fetching_an_alternative_preserves_recorded_source_confirmation():
    envelope = copy.deepcopy(FRANCE_KENYA)
    mention = {"text": "DAC", "ref": None, "polarity": "include"}
    envelope["parts"][0]["restatement"] = {"sources": [mention]}
    surface = FakeSurface(
        ToolCallResult(is_error=False, **search_result_parts(_net_family_envelope()))
    )
    tools = build_orchestrator_tools(
        resolver=_resolver(resolver_digest(envelope)),
        executor=FakeExecutor(),
        definition_surface=surface,
    )
    by_name = {fn.__name__: fn for fn in tools}
    ctx = OrchestratorCall(state={"surface": "studio"}, turn_id="turn-1")
    conversation = ConversationState(conversation_id="c1")
    token = current_recorded_identity.set(conversation.recorded_identity)
    try:
        await by_name["search"](ctx, [{"variable": "aid", "sources": [{"text": "DAC"}]}])
        conversation.turn_specs = dict(ctx.state["orchestrator:specs"])
        before = conversation.recorded_identity(FRANCE_KENYA_NET)
        assert before is not None
        assert [m.model_dump() for m in before.resolved_sources] == [mention]

        await by_name["fetch"](FRANCE_KENYA_NET, ctx)

        block = ctx.state["orchestrator:specs"][FRANCE_KENYA_NET]
        assert [m.model_dump() for m in source_from_spec_block(block).resolved_sources] == [mention]
        conversation.turn_specs = dict(ctx.state["orchestrator:specs"])
        after = conversation.recorded_identity(FRANCE_KENYA_NET)
        assert after is not None
        assert after.resolved_sources == before.resolved_sources
    finally:
        current_recorded_identity.reset(token)


class _Counted:
    """A frame store that counts the frames it is asked to open."""

    def __init__(self, store: Any) -> None:
        self.store = store
        self.opens = 0

    async def open(self, ref: Any) -> Any:
        self.opens += 1
        return await self.store.open(ref)


class MixedFrames(HeldFrames):
    """`HeldFrames` of nine parties holding 2023 and 2024, and twelve group
    totals each holding one year of its own, so no year is held by half of
    all twenty-one members while every party holds 2024."""

    def __init__(self) -> None:
        totals = frozenset(f"donor/{number:02d}" for number in range(9, 21))
        super().__init__(providers=21, totals=totals, carried=True)

    def rows(self) -> list[dict[str, Any]]:
        rows = super().rows()
        parties = [row for row in rows if row[self.role] not in self.totals]
        totals = [row for row in rows[1::2] if row[self.role] in self.totals]
        return parties + [
            {**row, "time_period": str(2000 + number)} for number, row in enumerate(totals)
        ]


class MethodFrames(HeldFrames):
    """`HeldFrames` with each provider's aid under two measurement methods,
    which dfo-apis keys as two series."""

    def rows(self) -> list[dict[str, Any]]:
        return [
            {**row, "measurementMethod": method}
            for row in super().rows()
            for method in ("OECD", "Imputed")
        ]


# A view declaring the two measurement methods `MethodFrames` holds.
_METHOD_VIEW = copy.deepcopy(WIDE_VIEW)
_METHOD_VIEW["dimensions"].append(
    {"name": "measurementMethod", "values": ["OECD", "Imputed"], "plural": True, "total_count": 2}
)
_ROLLING_VIEW = {**WIDE_VIEW, "rolling": True}


class MethodPairFrames(PairFrames):
    """`PairFrames` with each pair's aid under two measurement methods."""

    def rows(self) -> list[dict[str, Any]]:
        return [
            {**row, "measurementMethod": method}
            for row in super().rows()
            for method in ("OECD", "Imputed")
        ]


_FIFTEEN_PAIRS = [
    (number, recipient)
    for number in range(3)
    for recipient in ("country/KEN", "country/ETH", "country/GHA", "country/UGA", "country/TZA")
]


class MeasureFrames(HeldFrames):
    """`HeldFrames` with each provider's aid under five measures."""

    extra_roles = ("variableMeasured",)

    def rows(self) -> list[dict[str, Any]]:
        return [
            {**row, "variableMeasured": f"dcid:aid{measure}"}
            for row in super().rows()
            for measure in range(5)
        ]


# A view listing twelve measures, of which a frame holds `HeldFrames`'
# members as measures.
_MEASURE_VIEW = copy.deepcopy(WIDE_VIEW)
_MEASURE_VIEW["dimensions"][1] = {
    "name": "variableMeasured",
    "values": [],
    "plural": True,
    "total_count": 12,
}
_TWELVE_MEASURES = {
    "financingRecipient": "country/KEN",
    "variableMeasured": [f"donor/{number:02d}" for number in range(12)],
}
# `WIDE_VIEW` with the five measures `MeasureFrames` holds.
_FIVE_MEASURE_VIEW = copy.deepcopy(WIDE_VIEW)
_FIVE_MEASURE_VIEW["dimensions"].append(
    {"name": "variableMeasured", "values": [], "plural": True, "total_count": 5}
)

_NINE_PAIRS = [
    (number, recipient)
    for number in range(3)
    for recipient in ("country/KEN", "country/ETH", "country/GHA")
]
_LIMIT = "MAX_LINE_CHART_SERIES"
_TOP_EIGHT = {
    "financingRecipient": "country/KEN",
    "financingProvider": [f"donor/{number:02d}" for number in range(19, 11, -1)],
}

_TWENTY = [f"donor/{number:02d}" for number in range(20)]
# A view listing all ten of its providers and nothing else, so the one select
# naming every series of an empty select lists ten.
_TEN_LISTED_VIEW = copy.deepcopy(WIDE_VIEW)
_TEN_LISTED_VIEW["dimensions"][1]["values"] = [f"donor/{number:02d}" for number in range(10)]
_LISTED = {"financingRecipient": "country/KEN", "financingProvider": _TWENTY}


@dataclass(frozen=True)
class _Platform:
    """The end of a chart dfo-apis refused that no cut drew, by the code and
    limit of the refusal, which reaches the model as the platform gave it."""

    code: str
    limit: str | None


_PLATFORM = _Platform("resource_exhausted", "MAX_LINE_CHART_SERIES")


@dataclass(frozen=True)
class _Harness:
    """The end of a chart the harness refused before any write, by its code."""

    code: str


_OVER_CAP = _Harness("show_over_cap")
_OVER_LIMIT = _Harness("chart_over_limit")
# A select leaving unbound a facet that splits a series, which dfo-apis refuses.
_SPLIT = _Platform("binding_invalid", None)


@dataclass(frozen=True)
class _Cut:
    """One way a chart over its limit can end: the store, the providers the
    view counts, the view, the select, then the select drawn or the
    platform's refusal, the writes made, and the frames opened."""

    make: Callable[[], Any]
    providers: int
    view: dict[str, Any] | None
    select: dict[str, Any]
    outcome: dict[str, Any] | _Platform | _Harness
    writes: int
    opens: int
    type_: str = "line_chart"
    # The select of the write the platform refused, where the cell pins it.
    refused_select: dict[str, Any] | None = None
    # Whether the frame is one dfo-apis' analysis runner computed, served as
    # its derived file from `make`'s rows without opening the store.
    derived: bool = False


_SIX_OF_TWELVE = {
    "financingRecipient": "country/KEN",
    "financingProvider": [f"donor/{number:02d}" for number in range(12)],
}
# `_UNIT_VIEW` listing each of thirty providers, so an empty select's one
# covering select lists them.
_THIRTY_LISTED_UNIT_VIEW = copy.deepcopy(_UNIT_VIEW)
_THIRTY_LISTED_UNIT_VIEW["dimensions"][1]["values"] = [
    f"donor/{number:02d}" for number in range(30)
]


class ContinuedFrames(HeldFrames):
    """`HeldFrames` whose 2024 rows are estimates continuing each provider's
    observed 2023 series, under another measurement method."""

    def rows(self) -> list[dict[str, Any]]:
        return [
            {**row, "measurementMethod": "est" if row["time_period"] == "2024" else "obs"}
            for row in super().rows()
        ]


# A view of `ContinuedFrames`: apis collapses each estimate into the series it
# continues, so the method splits no series and is not plural.
_CONTINUED_VIEW = copy.deepcopy(WIDE_VIEW)
_CONTINUED_VIEW["dimensions"].append(
    {"name": "measurementMethod", "values": ["obs", "est"], "plural": False, "total_count": 2}
)


def _holds_rows(value: Any) -> bool:
    """Whether `value` carries a frame row: a mapping with a period and a
    value, in a container or a dataclass field."""
    if isinstance(value, dict):
        return {"time_period", "value"} <= value.keys() or any(
            _holds_rows(item) for item in value.values()
        )
    if isinstance(value, list | tuple):
        return any(_holds_rows(item) for item in value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return any(_holds_rows(getattr(value, field.name)) for field in dataclasses.fields(value))
    return False


# The select resolves past the chart's limit, which the harness counts from the
# frame's rows before any write and cuts or refuses; lists more than eight
# distinct values on a line chart (the catalogue's `maxItems`), which the
# harness refuses; or leaves unbound a facet that splits a series, which only
# dfo-apis refuses.
_CUT_CASES = {
    "cut-succeeds": _Cut(
        lambda: HeldFrames(providers=20, carried=True),
        20,
        None,
        {"financingRecipient": "country/KEN"},
        _TOP_EIGHT,
        1,
        1,
    ),
    "unrankable": _Cut(
        lambda: TwoUnitFrames(providers=20, carried=True),
        20,
        _UNIT_VIEW,
        {"financingRecipient": "country/KEN"},
        _OVER_CAP,
        0,
        1,
    ),
    "kinds-unread": _Cut(
        lambda: KindlessFrames(providers=20),
        20,
        None,
        {"financingRecipient": "country/KEN"},
        _OVER_CAP,
        0,
        2,
    ),
    "table-kinds-unread": _Cut(
        lambda: KindlessFrames(providers=20),
        20,
        _MONTHLY_VIEW,
        {"financingRecipient": "country/KEN"},
        _OVER_CAP,
        0,
        2,
        type_="table",
    ),
    "no-shared-period": _Cut(
        lambda: ScatteredFrames(providers=20),
        20,
        None,
        {"financingRecipient": "country/KEN"},
        _OVER_CAP,
        0,
        3,
    ),
    "two-multiplying-dimensions": _Cut(
        lambda: PairFrames(_NINE_PAIRS),
        3,
        _pair_view(providers=3, recipients=3),
        {},
        _OVER_LIMIT,
        0,
        1,
    ),
    "listed-over-limit": _Cut(
        lambda: HeldFrames(providers=20, carried=True),
        20,
        None,
        _LISTED,
        _OVER_CAP,
        0,
        0,
    ),
    "listed-mostly-unheld": _Cut(
        lambda: HeldFrames(providers=6, carried=True),
        12,
        None,
        _SIX_OF_TWELVE,
        _OVER_CAP,
        0,
        0,
    ),
    "measures-listed-ten-held": _Cut(
        lambda: HeldFrames(providers=10, role="variableMeasured"),
        12,
        _MEASURE_VIEW,
        _TWELVE_MEASURES,
        _OVER_CAP,
        0,
        0,
    ),
    "measures-and-providers-unbound": _Cut(
        lambda: MeasureFrames(providers=6, carried=True),
        6,
        _FIVE_MEASURE_VIEW,
        {"financingRecipient": "country/KEN"},
        _OVER_LIMIT,
        0,
        1,
    ),
    "line-chart-over-24-cut": _Cut(
        lambda: HeldFrames(providers=30, carried=True),
        30,
        None,
        {"financingRecipient": "country/KEN"},
        {
            "financingRecipient": "country/KEN",
            "financingProvider": [f"donor/{number:02d}" for number in range(29, 21, -1)],
        },
        1,
        1,
    ),
    "over-24-in-two-units": _Cut(
        lambda: TwoUnitFrames(providers=30, carried=True),
        30,
        _UNIT_VIEW,
        {"financingRecipient": "country/KEN"},
        _OVER_CAP,
        0,
        1,
    ),
    "two-dimensions-over-24": _Cut(
        lambda: PairFrames(_NINE_PAIRS),
        5,
        _pair_view(providers=5, recipients=6),
        {"stat_var": "dcid:aid"},
        _OVER_LIMIT,
        0,
        1,
    ),
    # One placement read gives both the covering select and its cut
    # (`harness.frame_rows.placement_facts`), so the frame is opened once.
    "empty-select-over-limit": _Cut(
        lambda: HeldFrames(providers=10, carried=True),
        10,
        _TEN_LISTED_VIEW,
        {},
        {"financingProvider": [f"donor/{number:02d}" for number in range(9, 1, -1)]},
        1,
        1,
    ),
    # The covering select of ten providers is no cut, so the chart is refused
    # before any write. One placement read gives both the covering select and
    # the cut it tried.
    "empty-select-over-limit-unrankable": _Cut(
        lambda: TwoUnitFrames(providers=10, carried=True),
        10,
        _TEN_LISTED_VIEW,
        {},
        _OVER_CAP,
        0,
        1,
    ),
    # A derived frame carries no kinds and none are read for it, so a chart of
    # twenty providers is not cut and is refused before any write.
    "derived-frame": _Cut(
        lambda: HeldFrames(providers=20),
        20,
        None,
        {"financingRecipient": "country/KEN"},
        _OVER_CAP,
        0,
        0,
        derived=True,
    ),
    # A derived frame carries no kinds and none are read for it, so the
    # covering select of ten providers is no cut, and the chart is refused
    # before any write.
    "derived-frame-empty-select": _Cut(
        lambda: HeldFrames(providers=10),
        10,
        _TEN_LISTED_VIEW,
        {},
        _OVER_CAP,
        0,
        0,
        derived=True,
    ),
    "continued-estimates": _Cut(
        lambda: ContinuedFrames(providers=20, carried=True),
        20,
        _CONTINUED_VIEW,
        {"financingRecipient": "country/KEN"},
        _TOP_EIGHT,
        1,
        1,
    ),
    "rank-positions": _Cut(
        lambda: HeldFrames(
            providers=20,
            carried=True,
            trace=SimpleNamespace(
                applied_policy=SimpleNamespace(detail={"derived": {"ordinal": True}})
            ),
        ),
        20,
        None,
        {"financingRecipient": "country/KEN"},
        _OVER_CAP,
        0,
        1,
    ),
    "aggregate-among-members": _Cut(
        MixedFrames,
        21,
        None,
        {"financingRecipient": "country/KEN"},
        {
            "financingRecipient": "country/KEN",
            "financingProvider": [f"donor/{number:02d}" for number in range(8, 0, -1)],
        },
        1,
        1,
    ),
    "methods-split-series": _Cut(
        lambda: MethodFrames(providers=5, carried=True),
        5,
        _METHOD_VIEW,
        {"financingRecipient": "country/KEN"},
        _SPLIT,
        1,
        0,
    ),
    "undeclared-split": _Cut(
        lambda: MethodFrames(providers=5, carried=True),
        5,
        None,
        {"financingRecipient": "country/KEN"},
        _SPLIT,
        1,
        0,
    ),
    "period-moves": _Cut(
        lambda: HeldFrames(providers=20, carried=True),
        20,
        _ROLLING_VIEW,
        {"financingRecipient": "country/KEN"},
        _OVER_CAP,
        0,
        1,
    ),
    "frame-unreadable": _Cut(
        UnreadableFrames,
        20,
        None,
        {"financingRecipient": "country/KEN"},
        _PLATFORM,
        1,
        1,
    ),
    "pairs-split-by-method": _Cut(
        lambda: MethodPairFrames(_FIFTEEN_PAIRS),
        3,
        _pair_view(providers=3, recipients=5),
        {},
        _OVER_LIMIT,
        0,
        1,
    ),
    # One placement read gives both the covering select and the cut it tried.
    "table-empty-select-over-24": _Cut(
        lambda: TwoUnitFrames(providers=30, carried=True),
        30,
        _THIRTY_LISTED_UNIT_VIEW,
        {},
        _OVER_CAP,
        0,
        1,
        type_="table",
    ),
}


@pytest.mark.parametrize("case", _CUT_CASES)
async def test_a_chart_over_its_limit_ends_cut_or_refused(
    monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """A chart whose select the harness counts past its limit from the frame's
    rows is drawn cut to its largest members, or refused before any write:
    `show_over_cap` for a select listing more members than the chart draws, or
    one multiplying dimension no cut narrows, and `chart_over_limit` for
    several. A chart whose rows could not be read, or that fits, is written as
    it is, and dfo-apis' refusal is relayed exactly as presentation-mcp gave
    it. No read of a frame hands its rows back out of the row budget's claim, on
    the placement path (`harness.frame_rows.read_frame`) or any other
    (`harness.frame_rows.frame_work`)."""
    cell = _CUT_CASES[case]
    store = _Counted(cell.make())
    read, read_rows = orchestrator_tools.frame_work, frame_rows.read_frame
    returned: list[Any] = []

    async def reading(ref: Any, work: Any) -> Any:
        returned.append(await read(ref, work))
        return returned[-1]

    async def reading_rows(ref: Any, work: Any) -> Any:
        returned.append(await read_rows(ref, work))
        return returned[-1]

    monkeypatch.setattr(orchestrator_tools, "frame_work", reading)
    monkeypatch.setattr(frame_rows, "read_frame", reading_rows)
    refusal = _LINE_SERIES_REFUSAL if cell.type_ == "line_chart" else _TABLE_ROWS_REFUSAL
    monkeypatch.setattr(frame_rows, "read_derived_marker", _marker_of)
    derived_reads: list[Any] = []
    if cell.derived:
        rows = cell.make().rows()

        async def derived(ref: FrameRef) -> DerivedFile:
            derived_reads.append(ref)
            return _runner_file(rows)

        for module in (orchestrator_tools, frame_rows):
            monkeypatch.setattr(module, "OP_SPEC_HASH_PREFIX", WIDE_REF["spec_id"])
        monkeypatch.setattr(frame_rows, "derived_file", derived)

    executor, result = await _draw_capped(
        monkeypatch,
        refused=cell.type_,
        refusal=refusal,
        view=cell.view,
        store=store,
        providers=cell.providers,
        select_json=json.dumps(cell.select),
    )

    (entry,) = result["charts"]
    assert _writes(executor) == cell.writes
    if isinstance(cell.outcome, dict):
        assert "error" not in entry
        assert _intents(executor)[-1]["select"] == cell.outcome
    elif isinstance(cell.outcome, _Harness):
        assert entry["code"] == cell.outcome.code
    else:
        refused = _intents(executor)[-1]["select"]
        # A refused select the harness wrote in place of the model's own, a
        # cut, rides beside the platform's body.
        harness_written = {} if refused == cell.select else {"written_select": refused}
        assert entry == _relayed(executor.refusals[-1]) | harness_written
        assert (entry["code"], entry.get("limit_name")) == (cell.outcome.code, cell.outcome.limit)
        if cell.refused_select is not None:
            assert refused == cell.refused_select
    assert store.opens == cell.opens
    assert len(derived_reads) == (1 if cell.derived else 0)
    assert not any(_holds_rows(value) for value in returned)


# A table of two listed providers, which no read places and the platform draws.
_TWO_LISTED_TABLE = _wide_chart(
    title="Aid to Kenya from two donors",
    select_json=json.dumps(
        {"financingRecipient": "country/KEN", "financingProvider": ["donor/01", "donor/02"]}
    ),
)


async def _draw_beside_a_table(
    monkeypatch: pytest.MonkeyPatch, *, providers: int, view: dict[str, Any]
) -> list[dict[str, Any]]:
    """The `make_charts` entries of an unbound line chart of `providers`
    providers, which the platform refuses when written uncut, then
    `_TWO_LISTED_TABLE`."""
    monkeypatch.setattr(frame_rows, "get_frame_store", lambda: HeldFrames(providers=providers))
    executor = CapExecutor(
        refused="line_chart",
        refusal=_LINE_SERIES_REFUSAL,
        providers=providers,
        view=copy.deepcopy(view),
    )
    tools, ctx = _tools(executor=executor)
    await tools["fetch"](SPEC_LIFE, ctx)
    charts = [_wide_chart(type="line_chart"), _TWO_LISTED_TABLE]
    return (await tools["make_charts"](charts, ctx))["charts"]


async def test_a_fault_placing_one_chart_leaves_the_others_drawn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fault reading the frame of a line chart of thirty providers, read
    to cut it before its write, refuses that chart `chart_not_drawn` and draws
    the table after it."""

    async def fails(*_: Any) -> Any:
        raise RuntimeError("frame read failed")

    monkeypatch.setattr(orchestrator_tools, "placement_facts", fails)

    faulted, table = await _draw_beside_a_table(monkeypatch, providers=30, view=WIDE_VIEW)

    assert faulted["code"] == "chart_not_drawn"
    assert "error" not in table, table


class ClaimingExecutor(CapExecutor):
    """`CapExecutor` whose kind reads and writes claim `rows` on `budget`, as
    data-mcp claims rows for a read and presentation-mcp for a publish in the
    harness's process."""

    def __init__(self, *, budget: RowBudget, rows: int, **capped: Any) -> None:
        super().__init__(**capped)
        self.budget = budget
        self.rows = rows

    async def __call__(self, *, tool: str, args: dict[str, Any], on_progress: Any = None):
        if tool == "write_component" or (tool == "get_data" and args.get("place_types")):
            with self.budget.claim(self.rows):
                return await super().__call__(tool=tool, args=args, on_progress=on_progress)
        return await super().__call__(tool=tool, args=args, on_progress=on_progress)


async def test_a_call_holds_no_frame_while_a_kind_read_or_a_write_claims_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A line chart of twenty providers, 40 rows, is over its lines, and its cut
    needs the members' kinds. The kind read and the write claim 40 rows of
    their own under a budget of 60, which a frame kept beside either claim
    would exceed. Each pass gives its frame's rows back when it ends, so the
    cut is drawn, and every row is back on the budget when the call ends."""
    budget = RowBudget(max_rows=60)
    monkeypatch.setattr(frame_rows, "row_budget", lambda: budget)
    monkeypatch.setattr(frame_rows, "get_frame_store", lambda: HeldFrames(providers=20))
    executor = ClaimingExecutor(
        budget=budget,
        rows=40,
        refused="line_chart",
        refusal=_LINE_SERIES_REFUSAL,
        providers=20,
        view=copy.deepcopy(WIDE_VIEW),
    )
    tools, ctx = _tools(executor=executor)
    await tools["fetch"](SPEC_LIFE, ctx)

    (entry,) = (await tools["make_charts"]([_wide_chart(type="line_chart")], ctx))["charts"]

    assert "error" not in entry, entry
    assert _intents(executor)[-1]["select"] == _TOP_EIGHT
    assert [args.get("place_types") for tool, args in executor.calls if tool == "get_data"] == [
        None,
        True,
    ]
    assert budget.in_flight == 0


class ScriptedWrites(WideFrameExecutor):
    """`WideFrameExecutor` whose writes answer in turn as `answers` gives
    them: a presentation-mcp refusal as `harness.mcp_client` reads it, an
    exception raised, or None to accept the write."""

    def __init__(self, answers: list[Refusal | Exception | None], **wide: Any) -> None:
        super().__init__(**wide)
        self.answers = answers

    async def __call__(self, *, tool: str, args: dict[str, Any], on_progress: Any = None):
        if tool != "write_component":
            return await super().__call__(tool=tool, args=args, on_progress=on_progress)
        answer = self.answers.pop(0) if self.answers else None
        if answer is None:
            return await super().__call__(tool=tool, args=args, on_progress=on_progress)
        self.calls.append((tool, args))
        if isinstance(answer, Exception):
            raise answer
        result = presentation_server._refusal_result(answer, tool="write_component")
        return _presentation_refusal_outcome(
            result.structured_content, result.meta, fallback_text=""
        )


# dfo-apis' refusal of a write whose select binds a value the frame lacks.
_BINDING_REFUSAL = Refusal(
    error="binding_invalid",
    retry=RetryMode.CORRECT_AND_RETRY,
    detail="financingProvider binds a value the frame does not hold",
    pointer="/select/financingProvider",
)


async def _draw_scripted(
    monkeypatch: pytest.MonkeyPatch,
    answers: list[Refusal | Exception | None],
    *charts: Any,
    store: Any = None,
    view: dict[str, Any] | None = None,
    providers: int = 20,
) -> tuple[ScriptedWrites, dict[str, Any]]:
    """Draw `charts` of `providers` providers' aid to Kenya, held in `store`,
    the platform answering each write as `answers` says."""
    held = store or HeldFrames(providers=providers, carried=True)
    monkeypatch.setattr(frame_rows, "get_frame_store", lambda: held)
    executor = ScriptedWrites(answers, providers=providers, view=copy.deepcopy(view or WIDE_VIEW))
    tools, ctx = _tools(executor=executor)
    await tools["fetch"](SPEC_LIFE, ctx)
    return executor, await tools["make_charts"](list(charts), ctx)


async def test_a_cut_write_the_platform_refuses_again_ends_with_that_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A line chart of twenty providers is cut before its one write. The
    platform refuses the cut over its lines, a drift between its count and the
    harness's, and the chart ends with that refusal: no second write."""
    executor, result = await _draw_scripted(
        monkeypatch, [_LINE_SERIES_REFUSAL], _wide_chart(type="line_chart")
    )

    (cut,) = _intents(executor)
    assert len(cut["select"]["financingProvider"]) == LIMITS.line_chart_series
    (entry,) = result["charts"]
    # The platform's body as it gave it, beside the cut it judged.
    assert entry == _relayed(_LINE_SERIES_REFUSAL) | {"written_select": cut["select"]}


@pytest.mark.parametrize("type_", ["bar_chart", "table"])
async def test_a_bar_chart_or_table_dfo_apis_resolves_past_its_limit_is_written_once(
    monkeypatch: pytest.MonkeyPatch, type_: str
) -> None:
    """The select of a bar chart or a table leaves unbound a dimension the view
    counts at 20, within the 24 members the chart draws, so its rows are not
    read. dfo-apis refuses it as `resource_exhausted` on
    `MAX_SERIES_PER_COMPONENT`, the series count `resolve_selectors` resolves
    differing from the view's, and the chart is written once and the refusal
    relayed."""
    store = CountedFrames(providers=20, carried=True)
    executor, result = await _draw_scripted(
        monkeypatch, [_COMPONENT_SERIES_REFUSAL], _wide_chart(type=type_), store=store
    )

    (written,) = _intents(executor)
    assert written["select"] == {"financingRecipient": "country/KEN"}
    (entry,) = result["charts"]
    assert entry == _relayed(_COMPONENT_SERIES_REFUSAL)
    assert store.opens == 0


async def test_a_line_chart_leaving_unbound_a_dimension_of_eight_is_written_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A line chart that leaves unbound a dimension the view counts at eight,
    the lines it draws, may hold a ninth series under a null member, so its
    rows are read and counted at eight: it is written once, uncut, and the
    platform's refusal of it is relayed."""
    store = CountedFrames(providers=8, carried=True)
    executor, result = await _draw_scripted(
        monkeypatch,
        [_LINE_SERIES_REFUSAL],
        _wide_chart(type="line_chart"),
        store=store,
        providers=8,
    )

    (written,) = _intents(executor)
    assert written["select"] == {"financingRecipient": "country/KEN"}
    (entry,) = result["charts"]
    assert entry == _relayed(_LINE_SERIES_REFUSAL)
    assert store.opens == 1


_FIVE = {
    "financingRecipient": "country/KEN",
    "financingProvider": [f"donor/{number:02d}" for number in range(5)],
}


@pytest.mark.parametrize(
    ("type_", "refusal", "select", "view"),
    [
        pytest.param("line_chart", _LINE_SERIES_REFUSAL, _TOP_EIGHT, WIDE_VIEW, id="same-order"),
        pytest.param(
            "line_chart",
            _LINE_SERIES_REFUSAL,
            {**_TOP_EIGHT, "financingProvider": _TOP_EIGHT["financingProvider"][::-1]},
            WIDE_VIEW,
            id="reordered",
        ),
        pytest.param(
            "line_chart",
            _LINE_SERIES_REFUSAL,
            {
                **_TOP_EIGHT,
                "financingProvider": [
                    *_TOP_EIGHT["financingProvider"],
                    _TOP_EIGHT["financingProvider"][0],
                ],
            },
            WIDE_VIEW,
            id="repeated",
        ),
        pytest.param(
            "line_chart",
            _LINE_SERIES_REFUSAL,
            {
                **_TOP_EIGHT,
                "financingProvider": [*_TOP_EIGHT["financingProvider"][:-1], "donor/11"],
            },
            WIDE_VIEW,
            id="same-size-swap",
        ),
        pytest.param("table", _TABLE_ROWS_REFUSAL, _FIVE, _MONTHLY_VIEW, id="table-of-five"),
    ],
)
async def test_a_refusal_the_cut_cannot_change_is_written_once(
    monkeypatch: pytest.MonkeyPatch,
    type_: str,
    refusal: Refusal,
    select: dict[str, Any],
    view: dict[str, Any],
) -> None:
    """A line chart already listing eight providers, in any order, with repeats,
    or with the weakest swapped for another, refused over its lines, or a table
    listing five, refused over its rows, is within the view's bound, so the frame
    is not read: it is written once, and the platform's refusal is relayed."""
    store = CountedFrames(providers=20, carried=True)
    executor, result = await _draw_scripted(
        monkeypatch,
        [refusal],
        _wide_chart(type=type_, select_json=json.dumps(select)),
        store=store,
        view=view,
    )

    (written,) = _intents(executor)
    # The platform stores a select without repeats (`canonical_select`), so one is written once.
    once = {k: list(dict.fromkeys(v)) if isinstance(v, list) else v for k, v in select.items()}
    assert written["select"] == once
    (entry,) = result["charts"]
    assert entry == _relayed(refusal)
    assert store.opens == 0


@pytest.mark.parametrize("select_json", ["[1, 2]", '"country/KEN"', "null"])
async def test_a_select_json_that_is_no_object_refuses_its_chart_alone(
    monkeypatch: pytest.MonkeyPatch, select_json: str
) -> None:
    """A select that is no JSON object refuses its own chart `select_invalid` and writes
    nothing for it, and the chart after it is still drawn."""
    executor, result = await _draw_scripted(
        monkeypatch,
        [None],
        _wide_chart(title="Not an object", select_json=select_json),
        _wide_chart(),
    )

    refused, drawn = result["charts"]
    assert refused["title"] == "Not an object"
    assert refused["code"] == HarnessCode.SELECT_INVALID
    assert "code" not in drawn
    assert len(_intents(executor)) == 1


async def test_a_cut_written_first_and_refused_carries_the_select_written(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A line chart leaving thirty providers unbound, past the eight lines it
    draws, is cut before its first write. The platform refuses the
    cut, and the model reads that refusal beside the select the harness wrote
    in place of its own."""
    executor, result = await _draw_scripted(
        monkeypatch, [_BINDING_REFUSAL], _wide_chart(type="line_chart"), providers=30
    )

    (cut,) = _intents(executor)
    assert len(cut["select"]["financingProvider"]) == LIMITS.line_chart_series
    (entry,) = result["charts"]
    assert entry == _relayed(_BINDING_REFUSAL) | {"written_select": cut["select"]}


async def test_a_cut_write_that_raises_leaves_the_charts_after_it_undrawn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A line chart over its lines is cut, and writing the cut raises. It may
    be on the canvas, so the model is told not to draw it again, and the chart
    after it in the call is not drawn."""
    executor, result = await _draw_scripted(
        monkeypatch,
        [TimeoutError("write timed out")],
        _wide_chart(type="line_chart"),
        _wide_chart(type="table", title="Aid to Kenya by provider"),
    )

    assert _writes(executor) == 1
    (entry,) = result["charts"]
    assert entry["code"] == HarnessCode.WRITE_UNCONFIRMED


# dfo-apis' refusal of a component resolving to more than its 24 series.
_COMPONENT_SERIES_REFUSAL = Refusal(
    error="resource_exhausted",
    retry=RetryMode.CORRECT_AND_RETRY,
    detail=(
        "the selection resolves to 30 series, over the maximum of 24: "
        "financingProvider (30 values) is the series dimension; bind it to at most 24 values"
    ),
    pointer="/select",
    limit_name="MAX_SERIES_PER_COMPONENT",
)


# dfo-apis' refusal of a line chart whose window passes 500 periods.
_POINTS_REFUSAL = Refusal(
    error="resource_exhausted",
    retry=RetryMode.CORRECT_AND_RETRY,
    detail="window spans 1025 periods at this frame's grain, over the maximum of 500 points per series",
    pointer="/window",
    limit_name="MAX_POINTS_PER_SERIES",
)


@pytest.mark.parametrize(
    ("type_", "refusal"),
    [
        pytest.param("line_chart", _POINTS_REFUSAL, id="line-chart-points"),
        pytest.param("bar_chart", _TABLE_ROWS_REFUSAL, id="bar-chart-table-rows"),
    ],
)
async def test_a_refusal_on_another_limit_is_relayed_as_the_platform_gave_it(
    monkeypatch: pytest.MonkeyPatch, type_: str, refusal: Refusal
) -> None:
    """A write dfo-apis refuses on a limit the harness counted it within, a
    drift between their counts, is not written again: the model gets the
    platform's code, retry mode and limit, and the chart is written once."""
    executor, result = await _draw_scripted(monkeypatch, [refusal], _wide_chart(type=type_))

    assert _writes(executor) == 1
    (entry,) = result["charts"]
    assert (*_stated(entry), entry["limit_name"]) == (
        "resource_exhausted",
        "correct_and_retry",
        refusal.limit_name,
    )


# --- prices of a trend ---------------------------------------------------

# dev Search's block for US total ODA, net disbursements, 2010 to 2023, in
# current US dollars, converting into constant US dollars at a base year from
# 1960 to 2025 that completes to 2024 (`fixtures/share_wholes_through_search.json`).
_US_TOTAL = json.loads(
    (Path(__file__).parent / "fixtures" / "share_wholes_through_search.json").read_text()
)["us_total"]["part"]
_US_TOTAL_ID = _US_TOTAL["spec_id"]
_TREND = {"window": {"kind": "range", "start_year": 2010, "end_year": 2022}}
_CONSTANT_2024 = {"currency": "USD", "prices": "constant", "base_year": 2024}


class _UnitSearch:
    """data-mcp's `resolve_definition` for a part read in another unit: each
    identity posted is answered with `_US_TOTAL` under the posted spec_id and
    identity, served in the unit ref the identity binds where it binds one,
    or refused with `refusal`, or not called, raising `raises`."""

    def __init__(
        self, *, refusal: dict[str, Any] | None = None, raises: Exception | None = None
    ) -> None:
        self.refusal = refusal
        self.raises = raises
        self.posted: list[dict[str, Any]] = []

    async def list_tools(self) -> list[Any]:
        return []

    async def call_tool(self, *, op, arguments, on_progress=None) -> ToolCallResult:
        del op, on_progress
        if self.raises is not None:
            raise self.raises
        self.posted.append(dict(arguments))
        if self.refusal is not None:
            return ToolCallResult(is_error=True, structured_content=self.refusal, text="refused")
        spec = copy.deepcopy(_US_TOTAL)
        spec["spec_id"] = arguments["spec_id"]
        spec["definition"] = {
            **spec["definition"],
            "spec_id": arguments["spec_id"],
            "identity": arguments["identity"],
        }
        ref = ((arguments["identity"].get("facets") or {}).get("unit") or {}).get("ref")
        if ref is not None:
            spec["resolved"]["facets"]["unit"]["ref"] = ref
        part = {"status": "definite", "variable_text": "US total ODA", "spec": spec}
        return ToolCallResult(
            is_error=False, **search_result_parts({"status": "resolved", "parts": [part]})
        )


# dev Search's block for US bilateral ODA, 2010 to 2023, in current US
# dollars, from the same recording as `_US_TOTAL`.
_US_BILATERAL = json.loads(
    (Path(__file__).parent / "fixtures" / "share_wholes_through_search.json").read_text()
)["us_bilateral"]["part"]


async def _searched_us_total(
    definition_surface: _UnitSearch, *blocks: dict[str, Any]
) -> tuple[dict[str, Any], OrchestratorCall, FakeExecutor]:
    """The tools after one search for US total ODA answered by `_US_TOTAL`,
    with a part for each of `blocks` beside it."""
    return await _searched_parts(definition_surface, _US_TOTAL, *blocks)


async def _searched_parts(
    definition_surface: _UnitSearch,
    *blocks: dict[str, Any],
    executor: FakeExecutor | None = None,
) -> tuple[dict[str, Any], OrchestratorCall, FakeExecutor]:
    """The tools, calling `get_data` on `executor`, after one search
    answered by a part for each of `blocks`."""
    executor = executor or FakeExecutor()
    envelope = {
        "status": "resolved",
        "parts": [
            {"status": "definite", "variable_text": "US total ODA", "spec": block}
            for block in blocks
        ],
    }
    tools = build_orchestrator_tools(
        resolver=_resolver(resolver_digest(envelope)),
        executor=executor,
        definition_surface=definition_surface,
    )
    by_name = {fn.__name__: fn for fn in tools}
    ctx = OrchestratorCall(state={"surface": "studio"}, turn_id="turn-1")
    await by_name["search"](ctx, [{"variable": "US total ODA"}])
    return by_name, ctx, executor


def _fetched_ids(executor: FakeExecutor) -> list[str]:
    return [args["spec_id"] for tool, args in executor.calls if tool == "get_data"]


async def test_the_recorded_trend_part_leaves_its_prices_open() -> None:
    """The control: the search answered by dev Search's US total ODA block
    leaves the part's prices open, and a fetch with no surface to re-read it
    on fetches it as searched."""
    _, ctx, executor = await _searched_us_total(_UnitSearch())
    ctx_without = OrchestratorCall(state=ctx.state, turn_id="turn-1")

    assert set(open_parts(ctx.state)) == {_US_TOTAL_ID}
    unchanged, _ = _tools(executor=executor)
    await unchanged["fetch"](_US_TOTAL_ID, ctx_without, scope=_TREND)
    assert _fetched_ids(executor) == [_US_TOTAL_ID]


def _unit_requests(search: _UnitSearch) -> list[dict[str, Any]]:
    """The identities `search` was posted that request a unit: a part read in
    another unit, apart from a definition on record read again."""
    return [
        posted
        for posted in search.posted
        if ((posted["identity"].get("facets") or {}).get("unit") or {}).get("request")
    ]


class _RefusingExecutor(FakeExecutor):
    """A `FakeExecutor` whose `get_data` refuses every spec_id but `served`,
    stating `code` and `retry_mode`."""

    def __init__(self, served: str, *, retry_mode: str, code: str = "upstream_error") -> None:
        super().__init__()
        self.served = served
        self.retry_mode = retry_mode
        self.code = code

    async def __call__(self, *, tool: str, args: dict[str, Any], on_progress: Any = None):
        if tool == "get_data" and args["spec_id"] != self.served:
            self.calls.append((tool, args))
            return {
                "outcome": "refusal",
                "refusal": {
                    "code": self.code,
                    "message": f"The mint of {args['spec_id']} failed.",
                    "retry_mode": self.retry_mode,
                    "fix": {"spec_id": args["spec_id"]},
                },
            }
        return await super().__call__(tool=tool, args=args, on_progress=on_progress)


async def test_a_trend_fetch_of_current_money_serves_constant_prices_by_default() -> None:
    """A fetch over several years of a part in current US dollars whose prices
    the user left open calls `get_data` with the series Search resolves in
    constant US dollars at the default base year. The result keeps the
    part's name and names the unit served and the series. The same fetch
    again reads Search once."""
    search = _UnitSearch()
    tools, ctx, executor = await _searched_us_total(search)

    found = await tools["fetch"](_US_TOTAL_ID, ctx, scope=_TREND)
    again = await tools["fetch"](_US_TOTAL_ID, ctx, scope=_TREND)

    (posted,) = search.posted
    assert posted["identity"]["facets"]["unit"]["request"] == _CONSTANT_2024
    constant = posted["spec_id"]
    assert constant != _US_TOTAL_ID
    assert _fetched_ids(executor) == [constant]
    assert found["spec_id"] == again["spec_id"] == _US_TOTAL_ID
    assert (
        found["unit_served"]
        == again["unit_served"]
        == {
            "unit": _CONSTANT_2024,
            "label": "Constant 2024 US dollars",
            "source": "default",
        }
    )
    # The series reaches no field a plan could pin.
    assert constant not in json.dumps([found, again])


async def test_a_defaulted_series_draws_a_card_that_offers_current_prices() -> None:
    """The frame a default served names the series it was fetched as, whose
    block the turn holds: a card on it starts on constant 2024 US dollars
    and offers current US dollars (`card_unit.card_unit_change`)."""
    tools, ctx, _ = await _searched_us_total(_UnitSearch())

    found = await tools["fetch"](_US_TOTAL_ID, ctx, scope=_TREND)

    (frame,) = found["frames"]
    fetched = ctx.state[ORCHESTRATOR_FRAMES_KEY][frame["frame"]]["fetch_args"]
    series = fetched["spec_id"]
    assert series != _US_TOTAL_ID
    change = card_unit.card_unit_change(
        card_unit.UnitCard(spec_id=series, args=fetched),
        ctx.state["orchestrator:specs"][series],
    )
    assert change is not None
    assert change.offer.start.model_dump(mode="json", exclude_none=True) == _CONSTANT_2024
    (usd,) = [currency for currency in change.offer.currencies if currency.code == "USD"]
    assert UnitPrices.CURRENT in usd.prices


async def test_a_defaulted_unit_is_no_reading_and_no_choice_of_the_users() -> None:
    """After a fetch defaulted the part to constant prices, the turn holds no
    reading of the series, no unit served, settled or chosen, and admission
    reads no unit the user chose: a plan proposed next states both sides in
    the prices the user left open. The user can still be asked the part's
    unit, and an answer of current prices replaces the default."""
    search = _UnitSearch()
    tools, ctx, executor = await _searched_us_total(search)
    await tools["fetch"](_US_TOTAL_ID, ctx, scope=_TREND)
    (posted,) = search.posted

    readings = [r["spec_id"] for r in ctx.state[ORCHESTRATOR_SEARCHES_KEY]]
    assert posted["spec_id"] not in readings
    assert (units_served(ctx.state), submission_service._answered_parts(ctx)) == ({}, {})
    assert unit_settled(ctx.state) == set()
    assert (spec_price_decision(ctx.state, _US_TOTAL_ID) or {}).get("source") == "default"
    asked = tools["ask_user"]([{"question": "In which prices?", "unit_of": _US_TOTAL_ID}], ctx)
    assert asked[HANDED_OFF] == "ask"

    await _answered(ctx.state, search, {"kind": "unit", "currency": "USD", "prices": "current"})
    found = await tools["fetch"](_US_TOTAL_ID, ctx, scope=_TREND)

    assert (found["spec_id"], _fetched_ids(executor)[-1]) == (_US_TOTAL_ID, _US_TOTAL_ID)
    assert "unit_served" not in found


async def _answered(state: Any, surface: _UnitSearch, answer: dict[str, Any]) -> None:
    """The user answered a unit question on US total ODA with `answer`, as the
    `ask` node reads it (`orchestrate._unit_reply`)."""
    question = AskQuestion(question="In which prices?", unit_of=_US_TOTAL_ID)
    (ask,) = unit_asks([question], state)
    assert ask is not None
    await orchestrate._unit_reply(state, surface, ask, answer, picked=[])


def _next_turn(conversation: ConversationState, state: Any, turn: int) -> OrchestratorCall:
    """Close the turn whose state is `state` on `conversation` as the Studio
    keeps it (`keep_turn_records`), and open turn `turn` as the Studio opens
    one: seeded with the prior ledger (`ConversationState.prior_ledger_state`),
    with the conversation's earlier blocks and recorded definitions in reach."""
    keep_turn_records(conversation, state)
    conversation.close_turn(final_text="Here it is.")
    conversation.begin_turn()
    current_earlier_blocks.set(conversation.earlier_blocks)
    current_recorded_identity.set(conversation.recorded_identity)
    return OrchestratorCall(
        state={
            "surface": "studio",
            ORCHESTRATOR_PRIOR_LEDGER_KEY: conversation.prior_ledger_state(),
        },
        turn_id=f"turn-{turn}",
    )


async def test_a_part_searched_in_an_earlier_turn_defaults_to_constant_prices() -> None:
    """US total ODA was searched in turn 1 and not fetched. A typed turn 2
    fetching it over several years reads its block from the definition on
    record, and serves the series in constant prices: the block's compiled
    identity with the unit stated, posted with none of the scope entries its
    reading holds (the recorded "net" measure basis), since the compiled
    identity already counts them."""
    search = _UnitSearch()
    tools, first, executor = await _searched_us_total(search)
    (reading,) = [SearchReading.model_validate(r) for r in first.state[ORCHESTRATOR_SEARCHES_KEY]]
    assert reading.scope is not None and reading.scope.entries
    second = _next_turn(ConversationState(conversation_id="c1"), first.state, 2)

    found = await tools["fetch"](_US_TOTAL_ID, second, scope=_TREND)

    (posted,) = _unit_requests(search)
    assert posted["identity"] == _in_unit(_US_TOTAL["definition"]["identity"])
    assert not posted.get("scope_entries")
    assert _fetched_ids(executor) == [posted["spec_id"]]
    assert found["spec_id"] == _US_TOTAL_ID
    assert found["unit_served"]["source"] == "default"


async def test_a_unit_the_user_chose_in_an_earlier_turn_keeps_its_part_out_of_the_default():
    """The user answered current prices for US total ODA in turn 1. A typed
    turn 2 fetching it over several years serves it in current prices, with
    no unit named, while US bilateral ODA, which the user set no unit for,
    still defaults to constant prices."""
    search = _UnitSearch()
    tools, first, executor = await _searched_us_total(search, _US_BILATERAL)
    await _answered(first.state, search, {"kind": "unit", "currency": "USD", "prices": "current"})
    second = _next_turn(ConversationState(conversation_id="c1"), first.state, 2)

    chosen = await tools["fetch"](_US_TOTAL_ID, second, scope=_TREND)
    other = await tools["fetch"](_US_BILATERAL["spec_id"], second, scope=_TREND)

    assert (chosen["spec_id"], "unit_served" in chosen) == (_US_TOTAL_ID, False)
    (posted,) = _unit_requests(search)
    assert other["spec_id"] == _US_BILATERAL["spec_id"]
    assert other["unit_served"]["source"] == "default"
    assert _fetched_ids(executor) == [_US_TOTAL_ID, posted["spec_id"]]


def test_a_turn_that_only_defaulted_a_unit_opens_a_prior_ledger() -> None:
    """An earlier turn whose record holds only the series a fetch defaulted
    still gives a later turn a prior ledger naming it."""
    conversation = ConversationState(conversation_id="c1")
    link = {"part": _US_TOTAL_ID, "unit": _CONSTANT_2024, "sibling": None, "facets": None}
    conversation.turn_unit_defaults = {"spec_series": [link]}
    conversation.close_turn(final_text="Here it is.")

    ledger = conversation.prior_ledger_state()

    assert ledger is not None
    assert ledger["unit_defaults"] == {"spec_series": [link]}


def _served_series(state: Any, found: Mapping[str, Any]) -> str:
    """The spec_id the frames of a fetch result `found` were fetched as, as
    the turn's frames record it (`fetch_args`)."""
    (series,) = {
        state[ORCHESTRATOR_FRAMES_KEY][frame["frame"]]["fetch_args"]["spec_id"]
        for frame in found["frames"]
    }
    return series


_CURRENT_USD = {"currency": "USD", "prices": "current"}


async def _decided_by(
    how: str, search: _UnitSearch, tools: dict[str, Any], first: OrchestratorCall
) -> ConversationState:
    """The conversation after turn 1 put a unit question on US total ODA's
    prices to the user `how`: skipped, answered with a unit Search refused,
    or answered in current US dollars; or after a fetch defaulted it and the
    user then changed the card drawn on that series to current US dollars
    (as `harness.studio_edit` records a card's unit change)."""
    conversation = ConversationState(conversation_id="c1")
    if how == "skipped":
        await _answered(first.state, search, {"kind": "skipped"})
    elif how == "refused-pick":
        search.refusal = {"code": "requested_option_unavailable"}
        await _answered(first.state, search, {"kind": "unit", **_CONSTANT_2024})
        search.refusal = None
    elif how == "picked-current":
        await _answered(first.state, search, {"kind": "unit", **_CURRENT_USD})
    elif how == "picked-constant":
        await _answered(first.state, search, {"kind": "unit", **_CONSTANT_2024})
    else:
        found = await tools["fetch"](_US_TOTAL_ID, first, scope=_TREND)
        keep_turn_records(conversation, first.state)
        conversation.close_turn(final_text="Here it is.")
        conversation.begin_turn()
        series = _served_series(first.state, found)
        linked = [link["part"] for link in conversation.unit_defaults()[series]]
        conversation.user_prices([series, *linked], UnitChoice.model_validate(_CURRENT_USD))
        first = OrchestratorCall(state={}, turn_id="turn-2")
    keep_turn_records(conversation, first.state)
    conversation.close_turn(final_text="Here it is.")
    conversation.begin_turn()
    return conversation


@pytest.mark.parametrize(
    ("how", "defaults"),
    [
        ("skipped", True),
        ("refused-pick", True),
        ("picked-current", False),
        ("card-change-on-default", False),
    ],
)
async def test_only_a_users_pick_keeps_the_part_out_of_a_later_turns_default(
    how: str, defaults: bool
) -> None:
    """A pick of current prices and a card unit change on the series a fetch
    defaulted each decide US total ODA's prices for the user: a typed later
    turn fetching it over several years serves it as searched, with no unit
    read and none named. A skipped unit question decides nothing, and nor
    does a pick of a unit Search refused, so that fetch defaults it to
    constant prices."""
    search = _UnitSearch()
    tools, first, executor = await _searched_us_total(search)
    conversation = await _decided_by(how, search, tools, first)
    requests = len(_unit_requests(search))
    fetched = len(_fetched_ids(executor))
    later = _next_turn(conversation, {}, 3)

    found = await tools["fetch"](_US_TOTAL_ID, later, scope=_TREND)

    assert found["spec_id"] == _US_TOTAL_ID
    assert (found.get("unit_served") or {}).get("source") == ("default" if defaults else None)
    if not defaults:
        assert len(_unit_requests(search)) == requests
        assert _fetched_ids(executor)[fetched:] == [_US_TOTAL_ID]


@pytest.mark.parametrize(
    ("how", "constant"),
    [("picked-current", False), ("picked-constant", True)],
)
async def test_a_pick_holds_a_later_search_of_the_part_under_another_window(
    how: str, constant: bool
) -> None:
    """The user picked US total ODA's prices in turn 1. Turn 3 searches it
    again, and Search answers it over other years under another spec_id,
    the same part (`harness.price_decisions.part_identity`): a fetch over
    several years serves it in the unit the pick left it in, current US
    dollars as searched, or constant 2024 US dollars through its series,
    with no default named. US bilateral ODA, searched beside it, still
    defaults."""
    window = copy.deepcopy(_US_TOTAL)
    window["definition"]["identity"]["requested_window"] = {
        "kind": "range",
        "start": 2000,
        "end": 2009,
    }
    other = spec_id_for(canonicalize(window["definition"]["identity"]))
    window["spec_id"] = window["definition"]["spec_id"] = other
    search = _UnitSearch()
    tools, first, executor = await _searched_us_total(search)
    conversation = await _decided_by(how, search, tools, first)
    later = _next_turn(conversation, {}, 3)
    again, _, _ = await _searched_parts(search, window, _US_BILATERAL, executor=executor)
    await again["search"](later, [{"variable": "US total ODA"}, {"variable": "US bilateral ODA"}])
    fetched = len(_fetched_ids(executor))

    found = await again["fetch"](other, later, scope=_TREND)
    defaulted = await again["fetch"](_US_BILATERAL["spec_id"], later, scope=_TREND)

    assert found["spec_id"] == other
    assert "unit_served" not in found
    assert (_fetched_ids(executor)[fetched] != other) is constant
    assert defaulted["unit_served"]["source"] == "default"


@pytest.mark.parametrize(
    ("scope", "settle"),
    [
        ({"window": {"kind": "range", "start_year": 2022, "end_year": 2022}}, None),
        ({**_TREND, "facets": {"unit": {"ref": "CurrencyUSD"}}}, None),
        (_TREND, {"kind": "unit", "currency": "USD", "prices": "current"}),
    ],
    ids=["one-year", "unit-in-scope", "user-answered-current"],
)
async def test_a_fetch_keeps_current_prices_over_one_year_a_scoped_unit_or_the_users_choice(
    scope: dict[str, Any], settle: dict[str, Any] | None
) -> None:
    """A single-year fetch, a fetch whose scope names the unit or binds a
    facet other than by ref, and a part the user answered in current prices
    fetch the part as asked, with no unit read and none named."""
    search = _UnitSearch()
    tools, ctx, executor = await _searched_us_total(search)
    if settle is not None:
        await _answered(ctx.state, search, settle)

    found = await tools["fetch"](_US_TOTAL_ID, ctx, scope=scope)

    assert (_unit_requests(search), _fetched_ids(executor)) == ([], [_US_TOTAL_ID])
    assert found["spec_id"] == _US_TOTAL_ID
    assert "unit_served" not in found


async def test_a_chip_turn_takes_the_default() -> None:
    """A turn applying a chip is no choice of a unit: a fetch over several
    years there still defaults to constant prices."""
    tools, ctx, executor = await _searched_us_total(_UnitSearch())
    ctx.state[APPLY_CHOICE_STATE_KEY] = {
        "choice_id": "c",
        "option_id": "o",
        "spec_id": _US_TOTAL_ID,
    }

    found = await tools["fetch"](_US_TOTAL_ID, ctx, scope=_TREND)

    assert found["unit_served"]["source"] == "default"
    assert _fetched_ids(executor) == [_served_series(ctx.state, found)]


# dev Search's block for US bilateral ODA to Kenya in current US dollars,
# which binds its provenance (`provenance/ONEDAC2aBilateral`), from the same
# recording as `_US_TOTAL`.
_US_TO_KENYA = json.loads(
    (Path(__file__).parent / "fixtures" / "share_wholes_through_search.json").read_text()
)["us_to_kenya"]["part"]


def _in_unit(
    identity: dict[str, Any],
    facets: dict[str, Any] | None = None,
    unit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """`identity` with `facets`, a scope's, in place of its own when given, and
    `unit`, a unit binding, stated: by default a request for constant 2024 US
    dollars."""
    own = identity.get("facets") or {}
    replaced = (
        {axis: {"state": "value", "ref": facet["ref"]} for axis, facet in facets.items()}
        if facets is not None
        else own
    )
    stated = unit or {"state": "value", "request": _CONSTANT_2024}
    return {**identity, "facets": {**replaced, "unit": stated}}


def _sibling_part() -> dict[str, Any]:
    """`_US_TOTAL` served in constant prices only as another reading Search
    offered beside it, whose unit id names constant 2022 US dollars."""
    block = copy.deepcopy(_US_TOTAL)
    block["resolved"].pop("unit_conversion")
    block["resolved"]["price_bases"] = [
        {"prices": "current", "via": "served"},
        {"prices": "constant", "via": "alternative"},
    ]
    identity = {
        **block["definition"]["identity"],
        "facets": {"unit": {"state": "value", "ref": "ConstantUSD_2022"}},
    }
    sibling = spec_id_for(canonicalize(identity))
    block["resolved"]["alternative_measures"] = [
        {
            "axis": "unit",
            "label": "constant prices",
            "definition": {"spec_id": sibling, "identity": identity},
        }
    ]
    return block


def _provider_entry_part() -> dict[str, Any]:
    """`_US_TOTAL` whose reading holds an explicit provider entry beside its
    "net" measure basis."""
    block = copy.deepcopy(_US_TOTAL)
    block["resolved"]["scope_choices"]["entries"].append(
        {
            "axis": "provider",
            "option_id": "provider:bilateral",
            "provenance": "explicit",
            "origin": {"kind": "text", "text": "bilateral", "start": 0, "end": 9},
        }
    )
    return block


_PROVENANCE = {"provenance": {"ref": "provenance/OECDDAC1"}}


@pytest.mark.parametrize(
    ("part", "facets"),
    [
        (_US_TOTAL, None),
        (_US_TOTAL, _PROVENANCE),
        (_sibling_part(), None),
        (_sibling_part(), _PROVENANCE),
        (_provider_entry_part(), _PROVENANCE),
        (_US_TO_KENYA, {"measurementMethod": {"ref": "dcAggregate/Sum"}}),
    ],
    ids=[
        "unit-request",
        "unit-request-provenance",
        "sibling",
        "sibling-provenance",
        "provider-entry-provenance",
        "replaces-the-part-s-facets",
    ],
)
async def test_a_defaulted_fetch_posts_the_compiled_identity_and_sends_no_facets(
    part: dict[str, Any], facets: dict[str, Any] | None
) -> None:
    """A fetch over several years defaulted to constant prices resolves the
    series from the part's compiled identity, or on the sibling route the
    constant reading's, with the scope's facets in place of its own and the
    unit stated, and no scope entries, under the spec_id that identity
    hashes to. `get_data` gets the series with the scope's window and no
    facets, and the part's reading keeps the model's arguments."""
    search = _UnitSearch()
    tools, ctx, executor = await _searched_parts(search, part)
    scope = {**_TREND, **({"facets": facets} if facets is not None else {})}

    found = await tools["fetch"](part["spec_id"], ctx, scope=scope)

    alternatives = part["resolved"].get("alternative_measures") or ()
    if alternatives:
        (alternative,) = alternatives
        identity = alternative["definition"]["identity"]
        expected = _in_unit(identity, facets, identity["facets"]["unit"])
    else:
        expected = _in_unit(part["definition"]["identity"], facets)
    (posted,) = search.posted
    assert posted["identity"] == expected
    assert posted["spec_id"] == spec_id_for(canonicalize(expected))
    assert not posted.get("scope_entries")
    ((_, args),) = [call for call in executor.calls if call[0] == "get_data"]
    assert args["spec_id"] == posted["spec_id"] == _served_series(ctx.state, found)
    assert args["scope"] == {"window": _TREND["window"]}
    (reading,) = [
        SearchReading.model_validate(r)
        for r in ctx.state[ORCHESTRATOR_SEARCHES_KEY]
        if r["spec_id"] == part["spec_id"]
    ]
    assert reading.fetch is not None
    assert reading.fetch.args == ({"scope": scope},)


_RESOLVE_AGAIN_CODES = ("definition_not_held", "upstream_version_changed", "frame_unavailable")


@pytest.mark.parametrize(
    ("code", "retry_mode"),
    [
        ("definition_not_held", "correct_and_retry"),
        ("upstream_version_changed", "refresh_then_retry"),
        ("frame_unavailable", "refresh_then_retry"),
        ("spec_not_exportable", "do_not_retry"),
        ("capability_unavailable", "do_not_retry"),
        ("facet_not_available", "correct_and_retry"),
        ("request_invalid", "correct_and_retry"),
        ("entity_not_found", "correct_and_retry"),
        ("over_ceiling", "correct_and_retry"),
        ("member_not_resolvable", "do_not_retry"),
        ("rollup_not_summable", "do_not_retry"),
        ("allowance_exhausted", "do_not_retry"),
        ("upstream_error", "retry_after_delay"),
        ("a_code_not_yet_known", "do_not_retry"),
    ],
)
async def test_a_series_whose_mint_refuses_serves_the_part_as_searched(
    code: str, retry_mode: str
) -> None:
    """`get_data` refuses the series a default chose, under any code. The
    model sees the part's outcome alone: the part is fetched as searched in
    the same call, its frames returned with `default_refused` and the
    refusal's reason naming the part, and no unavailability is recorded for
    it. A series not held or gone stale is first resolved and asked for once
    more in the same fetch. The part stays as searched for the rest of the
    turn."""
    search = _UnitSearch()
    executor = _RefusingExecutor(_US_TOTAL_ID, retry_mode=retry_mode, code=code)
    tools, ctx, _ = await _searched_parts(search, _US_TOTAL, executor=executor)

    found = await tools["fetch"](_US_TOTAL_ID, ctx, scope=_TREND)

    series = search.posted[0]["spec_id"]
    asked = [series, series] if code in _RESOLVE_AGAIN_CODES else [series]
    assert series not in json.dumps(found)
    assert _fetched_ids(executor) == [*asked, _US_TOTAL_ID]
    assert found["frames"]
    served = found["unit_served"]
    assert (served["source"], served["unit"]) == (
        "default_refused",
        {"currency": "USD", "prices": "current"},
    )
    assert f"The mint of {_US_TOTAL_ID} failed." in served["reason"]
    assert ORCHESTRATOR_UNAVAILABLE_KEY not in ctx.state
    again = await tools["fetch"](_US_TOTAL_ID, ctx, scope=_TREND)
    third = await tools["fetch"](_US_TOTAL_ID, ctx, scope=_TREND)
    assert again["unit_served"]["source"] == third["unit_served"]["source"] == "default_refused"
    assert (_fetched_ids(executor), len(search.posted)) == ([*asked, _US_TOTAL_ID], len(asked))


@pytest.mark.parametrize(
    "raised",
    [
        ToolSurfaceUnavailableError("down", retryable=True),
        MCPError.from_error_data(ErrorData(code=REQUEST_TIMEOUT, message="timed out")),
        TimeoutError(),
    ],
    ids=["unreachable", "deadline", "timeout"],
)
async def test_a_series_get_data_that_raises_serves_the_part_as_searched(
    raised: Exception,
) -> None:
    """data-mcp does not answer the fetch of the series a default chose, or
    runs past its deadline: the part is fetched as searched, its frames
    returned with `default_refused`."""
    search = _UnitSearch()
    executor = _SeriesExecutor(_US_TOTAL_ID, raises=raised)
    tools, ctx, _ = await _searched_parts(search, _US_TOTAL, executor=executor)

    found = await tools["fetch"](_US_TOTAL_ID, ctx, scope=_TREND)

    assert _fetched_ids(executor) == [search.posted[0]["spec_id"], _US_TOTAL_ID]
    assert found["frames"]
    assert found["unit_served"]["source"] == "default_refused"


async def test_a_part_refused_after_its_series_failed_is_the_models_refusal() -> None:
    """The series a default chose and then the part both refuse: the part's
    refusal is returned, under the part's spec_id, saying the default was not
    served."""
    search = _UnitSearch()
    executor = _RefusingExecutor("none", retry_mode="correct_and_retry", code="entity_not_found")
    tools, ctx, _ = await _searched_parts(search, _US_TOTAL, executor=executor)

    found = await tools["fetch"](_US_TOTAL_ID, ctx, scope=_TREND)

    assert (found["spec_id"], found["code"]) == (_US_TOTAL_ID, "entity_not_found")
    assert found["unit_served"]["source"] == "default_refused"
    assert search.posted[0]["spec_id"] not in json.dumps(found)


@pytest.mark.parametrize("left", [0.0, 5.0], ids=["none-left", "some-left"])
async def test_a_series_failure_fetches_the_part_within_what_is_left_of_the_turn(
    left: float,
) -> None:
    """The series a default chose fails. With nothing left of the request's
    wall-clock bound, the fetch returns the deadline refusal, saying the
    default was not served, and the part is not asked for; with time left,
    the part is fetched."""
    search = _UnitSearch()
    executor = _RefusingExecutor(
        _US_TOTAL_ID, retry_mode="do_not_retry", code="spec_not_exportable"
    )
    tools, ctx, _ = await _searched_parts(search, _US_TOTAL, executor=executor)
    now = [0.0]
    budget = TurnBudget(
        model_time_s=90, model_calls_max=30, wall_s=left, first_chunk_s=12, clock=lambda: now[0]
    )
    token = current_turn_budget.set(budget)
    try:
        found = await tools["fetch"](_US_TOTAL_ID, ctx, scope=_TREND)
    finally:
        current_turn_budget.reset(token)

    series = search.posted[0]["spec_id"]
    assert found["unit_served"]["source"] == "default_refused"
    if left:
        assert _fetched_ids(executor) == [series, _US_TOTAL_ID]
        assert found["frames"]
    else:
        assert _fetched_ids(executor) == [series]
        assert (found["spec_id"], found["code"]) == (_US_TOTAL_ID, "deadline_exceeded")


class _SeriesExecutor(FakeExecutor):
    """A `FakeExecutor` whose `get_data` raises `raises` for every spec_id but
    `part`, or answers every spec_id with no observations when `empty`."""

    def __init__(self, part: str, *, raises: Exception | None = None, empty: bool = False) -> None:
        super().__init__()
        self.part = part
        self.raises = raises
        self.empty = empty

    async def __call__(self, *, tool: str, args: dict[str, Any], on_progress: Any = None):
        if tool == "get_data" and self.empty:
            self.calls.append((tool, args))
            return {"outcome": "ok", "rows": 0}
        if tool == "get_data" and args["spec_id"] != self.part and self.raises is not None:
            self.calls.append((tool, args))
            raise self.raises
        return await super().__call__(tool=tool, args=args, on_progress=on_progress)


class _NamingExecutor(FakeExecutor):
    """A `FakeExecutor` whose `get_data` summary and `describe_frame` view
    name the spec_id fetched, as data-mcp's and the platform's do."""

    async def __call__(self, *, tool: str, args: dict[str, Any], on_progress: Any = None):
        data = await super().__call__(tool=tool, args=args, on_progress=on_progress)
        if tool == "get_data":
            self.fetched = args["spec_id"]
            return {**data, "summary": f"64 observations of {args['spec_id']}"}
        if tool == "describe_frame":
            return {**data, "view": {**data["view"], "spec_id": self.fetched}}
        return data


async def test_no_surface_the_model_reads_names_a_defaulted_series() -> None:
    """A fetch served US total ODA in constant prices by default, through a
    series whose summary and frame view name it. Every surface the model
    reads, the fetch result and the same fetch replayed, the frames the turn
    holds, its readings and the next turn's ledger, names the part, and none
    names the series."""
    search = _UnitSearch()
    executor = _NamingExecutor()
    tools, ctx, _ = await _searched_parts(search, _US_TOTAL, executor=executor)

    found = await tools["fetch"](_US_TOTAL_ID, ctx, scope=_TREND)
    again = await tools["fetch"](_US_TOTAL_ID, ctx, scope=_TREND)
    conversation = ConversationState(conversation_id="c1")
    keep_turn_records(conversation, ctx.state)
    conversation.close_turn(final_text="Here it is.")
    conversation.begin_turn()

    series = search.posted[0]["spec_id"]
    assert _served_series(ctx.state, found) == series
    frames = ctx.state[ORCHESTRATOR_FRAMES_KEY]
    surfaces = {
        "result": found,
        "replayed": again,
        "views": [frame["view"] for frame in frames.values()],
        "readings": ctx.state[ORCHESTRATOR_SEARCHES_KEY],
        "ledger": conversation.prior_ledger_state()["readings"],
    }
    assert {name: series in json.dumps(shown) for name, shown in surfaces.items()} == dict.fromkeys(
        surfaces, False
    )
    assert found["summary"] == f"64 observations of {_US_TOTAL_ID}"
    assert found["frames"][0]["view"]["spec_id"] == _US_TOTAL_ID


async def test_a_replayed_refusal_names_the_unit_of_the_fetch_replaying_it() -> None:
    """The series a default chose holds no observations, so the part's first
    fetch is refused as `empty_result`, served in constant prices by
    default. The user then picks those prices for the part: the same fetch
    again replays the refusal with no unit served, since the user chose it."""
    search = _UnitSearch()
    executor = _SeriesExecutor(_US_TOTAL_ID, empty=True)
    tools, ctx, _ = await _searched_parts(search, _US_TOTAL, executor=executor)
    first = await tools["fetch"](_US_TOTAL_ID, ctx, scope=_TREND)
    await _answered(ctx.state, search, {"kind": "unit", **_CONSTANT_2024})

    again = await tools["fetch"](_US_TOTAL_ID, ctx, scope=_TREND)

    assert (first["code"], first["unit_served"]["source"]) == ("empty_result", "default")
    assert (again["code"], again["same_data_as"]) == ("empty_result", _US_TOTAL_ID)
    assert "unit_served" not in again
    assert len(_fetched_ids(executor)) == 1


async def test_a_resolve_the_turn_has_no_time_for_serves_the_part_as_searched() -> None:
    """The turn has no time left to resolve the part in constant prices: the
    fetch serves it as searched, saying so, in place of a refusal to retry."""
    search = _UnitSearch(raises=NoTimeLeftError("no time left"))
    tools, ctx, executor = await _searched_us_total(search)

    found = await tools["fetch"](_US_TOTAL_ID, ctx, scope=_TREND)

    assert _fetched_ids(executor) == [_US_TOTAL_ID]
    assert found["frames"]
    assert found["unit_served"]["source"] == "default_refused"


class _WindowRefusingExecutor(FakeExecutor):
    """A `FakeExecutor` whose `get_data` refuses, not to retry, every spec_id
    but `served` fetched over a window starting in `start_year`."""

    def __init__(self, served: str, *, start_year: int) -> None:
        super().__init__()
        self.served = served
        self.start_year = start_year

    async def __call__(self, *, tool: str, args: dict[str, Any], on_progress: Any = None):
        window = (args.get("scope") or {}).get("window") or {}
        if (
            tool == "get_data"
            and args["spec_id"] != self.served
            and window.get("start_year") == self.start_year
        ):
            self.calls.append((tool, args))
            return {
                "outcome": "refusal",
                "refusal": {
                    "code": "spec_not_exportable",
                    "message": "No data in that window.",
                    "retry_mode": "do_not_retry",
                },
            }
        return await super().__call__(tool=tool, args=args, on_progress=on_progress)


async def test_a_series_refused_over_one_scope_keeps_the_part_as_searched_for_the_turn() -> None:
    """`get_data` refuses the constant series over 2010 to 2022, so that fetch
    serves US total ODA as searched. One unit per part per turn: a fetch over
    2015 to 2022 serves it as searched too, with no series asked for."""
    search = _UnitSearch()
    executor = _WindowRefusingExecutor(_US_TOTAL_ID, start_year=2010)
    envelope = {
        "status": "resolved",
        "parts": [{"status": "definite", "variable_text": "US total ODA", "spec": _US_TOTAL}],
    }
    tools = {
        fn.__name__: fn
        for fn in build_orchestrator_tools(
            resolver=_resolver(resolver_digest(envelope)),
            executor=executor,
            definition_surface=search,
        )
    }
    ctx = OrchestratorCall(state={"surface": "studio"}, turn_id="turn-1")
    await tools["search"](ctx, [{"variable": "US total ODA"}])
    refused = await tools["fetch"](_US_TOTAL_ID, ctx, scope=_TREND)
    later = {"window": {"kind": "range", "start_year": 2015, "end_year": 2022}}

    found = await tools["fetch"](_US_TOTAL_ID, ctx, scope=later)

    assert refused["unit_served"]["source"] == "default_refused"
    assert found["unit_served"]["source"] == "default_refused"
    assert _fetched_ids(executor)[-1] == _US_TOTAL_ID


async def test_a_trend_fetch_search_cannot_resolve_in_constant_prices_serves_current() -> None:
    """Search refuses the part in constant prices for good: the fetch serves
    it in current prices and says so, with the refusal's reason. The refusal
    is kept for the turn, so the same fetch again asks Search nothing and is
    answered from the first."""
    search = _UnitSearch(refusal={"code": "requested_option_unavailable"})
    tools, ctx, executor = await _searched_us_total(search)

    found = await tools["fetch"](_US_TOTAL_ID, ctx, scope=_TREND)
    again = await tools["fetch"](_US_TOTAL_ID, ctx, scope=_TREND)

    assert len(search.posted) == 1
    assert _fetched_ids(executor) == [_US_TOTAL_ID]
    served = found["unit_served"]
    assert {key: served[key] for key in ("unit", "source")} == {
        "unit": {"currency": "USD", "prices": "current"},
        "source": "default_refused",
    }
    assert served["reason"]
    assert (again["same_data_as"], again["unit_served"]) == (_US_TOTAL_ID, served)


async def test_a_trend_fetch_search_cannot_resolve_just_now_serves_the_part_for_the_turn() -> None:
    """Search cannot resolve the part in constant prices just now: the fetch
    serves the part as searched, saying so, and so does every later fetch
    of it this turn, Search asked nothing more. The next turn asks again."""
    search = _UnitSearch(
        refusal={"code": "upstream_error", "retry_mode": "retry_after_delay", "message": "busy"}
    )
    tools, ctx, executor = await _searched_us_total(search)

    found = await tools["fetch"](_US_TOTAL_ID, ctx, scope=_TREND)
    search.refusal = None
    again = await tools["fetch"](_US_TOTAL_ID, ctx, scope=_TREND)
    later = _next_turn(ConversationState(conversation_id="c1"), ctx.state, 2)
    await tools["search"](later, [{"variable": "US total ODA"}])
    next_turn = await tools["fetch"](_US_TOTAL_ID, later, scope=_TREND)

    assert (found["spec_id"], found["unit_served"]["source"]) == (_US_TOTAL_ID, "default_refused")
    assert found["frames"]
    assert again["unit_served"]["source"] == "default_refused"
    assert next_turn["unit_served"]["source"] == "default"
    assert len(search.posted) == 2
    assert _fetched_ids(executor) == [_US_TOTAL_ID, search.posted[1]["spec_id"]]


# --- one unit per part, decided by its first fetch -------------------------

_ONE_YEAR = {"window": {"kind": "range", "start_year": 2022, "end_year": 2022}}
_LATER_TREND = {"window": {"kind": "range", "start_year": 2015, "end_year": 2022}}


class _SeriesSwitch(FakeExecutor):
    """A `FakeExecutor` whose `get_data` refuses every spec_id but `part`
    under `code` while `refusing` is set, and for the next `stale` calls."""

    def __init__(self, part: str, *, code: str = "spec_not_exportable", stale: int = 0) -> None:
        super().__init__()
        self.part = part
        self.code = code
        self.stale = stale
        self.refusing = False

    async def __call__(self, *, tool: str, args: dict[str, Any], on_progress: Any = None):
        if tool == "get_data" and args["spec_id"] != self.part and (self.stale or self.refusing):
            self.calls.append((tool, args))
            self.stale = max(self.stale - 1, 0)
            return {
                "outcome": "refusal",
                "refusal": {"code": self.code, "message": f"{args['spec_id']} refused."},
            }
        return await super().__call__(tool=tool, args=args, on_progress=on_progress)


async def test_a_part_served_in_constant_prices_is_never_served_as_searched_this_turn() -> None:
    """US total ODA was served in constant prices. A fetch over other facets
    whose series Search refuses is refused, typed, with no data served as
    searched, and a later fetch over the first facets is still served in
    constant prices: one unit for the part all turn."""
    search = _UnitSearch()
    tools, ctx, executor = await _searched_us_total(search)
    first = await tools["fetch"](_US_TOTAL_ID, ctx, scope=_TREND)
    search.refusal = {"code": "requested_option_unavailable"}

    other = await tools["fetch"](
        _US_TOTAL_ID, ctx, scope={**_TREND, "facets": {"provenance": {"ref": "x/OECDDAC1"}}}
    )
    search.refusal = None
    later = await tools["fetch"](_US_TOTAL_ID, ctx, scope=_LATER_TREND)

    assert first["unit_served"]["source"] == later["unit_served"]["source"] == "default"
    assert (other["spec_id"], other["code"]) == (_US_TOTAL_ID, HarnessCode.UNIT_NOT_SERVED.value)
    assert "frames" not in other
    assert _US_TOTAL_ID not in _fetched_ids(executor)


@pytest.mark.parametrize(
    "facets", [{"unit": {"ref": "CurrencyUSD"}}, {"unit": {"ref": "ConstantUSD_2020"}}]
)
async def test_a_default_part_fetched_over_a_scope_that_states_its_unit_is_refused(
    facets: dict[str, Any],
) -> None:
    """US total ODA was served in constant 2024 US dollars by default. A
    later fetch whose scope names another unit cannot be served in that
    unit: it is refused, typed, and nothing is fetched as searched."""
    search = _UnitSearch()
    tools, ctx, executor = await _searched_us_total(search)
    await tools["fetch"](_US_TOTAL_ID, ctx, scope=_TREND)

    other = await tools["fetch"](_US_TOTAL_ID, ctx, scope={**_TREND, "facets": facets})

    assert (other["spec_id"], other["code"]) == (_US_TOTAL_ID, HarnessCode.UNIT_NOT_SERVED.value)
    assert "frames" not in other
    assert _US_TOTAL_ID not in _fetched_ids(executor)


def _other_provenance_part() -> dict[str, Any]:
    """US total ODA read from another provenance: its own spec_id, one
    identity apart in a facet a scope's facets replace."""
    part = copy.deepcopy(_US_TOTAL)
    identity = part["definition"]["identity"]
    identity["facets"] = {
        **(identity.get("facets") or {}),
        "provenance": {"state": "value", "ref": "provenance/ONEDAC2a"},
    }
    part["spec_id"] = part["definition"]["spec_id"] = spec_id_for(canonicalize(identity))
    return part


async def test_a_value_facet_fetch_of_a_part_is_served_through_its_series() -> None:
    """A trend fetch of US total ODA binds its provenance by value, a string
    for `{"ref": ...}`: the series identity binds it, and the part is served
    in constant prices by default, as a later fetch over a ref facet is."""
    search = _UnitSearch()
    tools, ctx, executor = await _searched_us_total(search)
    by_value = {**_TREND, "facets": {"provenance": "provenance/OECDDAC1"}}

    found = await tools["fetch"](_US_TOTAL_ID, ctx, scope=by_value)
    later = await tools["fetch"](_US_TOTAL_ID, ctx, scope=_PROVENANCE_SCOPE)

    assert found["unit_served"]["source"] == later["unit_served"]["source"] == "default"
    (posted,) = _unit_requests(search)
    assert posted["identity"]["facets"]["provenance"] == {
        "state": "value",
        "ref": "provenance/OECDDAC1",
    }
    assert _US_TOTAL_ID not in _fetched_ids(executor)


async def test_a_first_fetch_naming_its_unit_decides_the_part_for_the_turn() -> None:
    """The first fetch of US total ODA names current US dollars in its scope
    and is served in them. A later fetch over several years this turn is
    served as searched too, with no unit read: one unit for the part."""
    search = _UnitSearch()
    tools, ctx, executor = await _searched_us_total(search)
    named = {**_TREND, "facets": {"unit": {"ref": "CurrencyUSD"}}}

    first = await tools["fetch"](_US_TOTAL_ID, ctx, scope=named)
    later = await tools["fetch"](_US_TOTAL_ID, ctx, scope=_LATER_TREND)

    assert "unit_served" not in first
    assert later["spec_id"] == _US_TOTAL_ID
    assert _unit_requests(search) == []
    assert _fetched_ids(executor) == [_US_TOTAL_ID, _US_TOTAL_ID]


class _EmptyFrom(FakeExecutor):
    """A `FakeExecutor` whose `get_data` of any spec_id but `part` over a
    window starting at or after `year` serves no observations."""

    def __init__(self, part: str, year: int) -> None:
        super().__init__()
        self.part = part
        self.year = year

    async def __call__(self, *, tool: str, args: dict[str, Any], on_progress: Any = None):
        window = (args.get("scope") or {}).get("window") or {}
        if (
            tool == "get_data"
            and args["spec_id"] != self.part
            and window.get("start_year", 0) >= self.year
        ):
            self.calls.append((tool, args))
            return {"outcome": "ok", "rows": 0}
        return await super().__call__(tool=tool, args=args, on_progress=on_progress)


async def test_an_empty_narrower_fetch_of_a_default_part_is_its_empty_result() -> None:
    """US total ODA was served in constant prices by default. Its series
    holds nothing from 2022, so a fetch of 2022 to 2023 is refused as
    `empty_result`, the part's own answer, and the same fetch again answers
    from that, with no second `get_data`."""
    search = _UnitSearch()
    executor = _EmptyFrom(_US_TOTAL_ID, 2022)
    tools, ctx, _ = await _searched_parts(search, _US_TOTAL, executor=executor)
    await tools["fetch"](_US_TOTAL_ID, ctx, scope=_TREND)
    narrow = {"window": {"kind": "range", "start_year": 2022, "end_year": 2023}}

    empty = await tools["fetch"](_US_TOTAL_ID, ctx, scope=narrow)
    again = await tools["fetch"](_US_TOTAL_ID, ctx, scope=narrow)

    assert (empty["code"], again["code"]) == ("empty_result", "empty_result")
    assert empty["unit_served"]["source"] == "default"
    assert len(_fetched_ids(executor)) == 2


@pytest.mark.parametrize("source", ["default", "user"])
def test_a_default_or_user_decision_names_the_unit_it_serves(source: str) -> None:
    """A `default` or `user` decision with no unit is refused where it is
    built, so no writer records one; a `default_refused` decision may name
    none, as when the part's unit cannot be read."""
    with pytest.raises(ValueError):
        decided(None, source=source)  # ty: ignore[no-matching-overload] -- the refusal under test

    assert decided(None, source="default_refused", reason="unread")["unit"] is None


async def test_an_empty_default_series_on_a_first_fetch_is_the_part_s_empty_result() -> None:
    """US total ODA's first fetch decides constant prices by default, and its
    series holds nothing over the years asked. The fetch is refused as
    `empty_result` in constant prices, the part's own answer, with no fetch
    of the part as searched, and the part stays decided in them."""
    search = _UnitSearch()
    executor = _EmptyFrom(_US_TOTAL_ID, 2010)
    tools, ctx, _ = await _searched_parts(search, _US_TOTAL, executor=executor)

    empty = await tools["fetch"](_US_TOTAL_ID, ctx, scope=_TREND)

    assert (empty["code"], empty["unit_served"]["source"]) == ("empty_result", "default")
    assert _fetched_ids(executor) == [search.posted[0]["spec_id"]]
    decision = spec_price_decision(ctx.state, _US_TOTAL_ID) or {}
    assert (decision.get("source"), decision.get("unit")) == ("default", _CONSTANT_2024)


class _EmptyNaming(FakeExecutor):
    """A `FakeExecutor` whose `get_data` of any spec_id but `part` serves no
    observations, with apis' `empty_result` warning naming the spec_id."""

    def __init__(self, part: str) -> None:
        super().__init__()
        self.part = part

    async def __call__(self, *, tool: str, args: dict[str, Any], on_progress: Any = None):
        if tool == "get_data" and args["spec_id"] != self.part:
            self.calls.append((tool, args))
            warning = {"code": "empty_result", "message": f"{args['spec_id']} holds nothing"}
            return {"outcome": "ok", "rows": 0, "warnings": [warning]}
        return await super().__call__(tool=tool, args=args, on_progress=on_progress)


async def test_an_empty_series_refusal_names_the_part_never_the_series() -> None:
    """The series a default serves US total ODA through holds nothing, and
    apis' warning names it. The fetch's `empty_result` refusal names the
    part in its place, as every surface the model reads does."""
    search = _UnitSearch()
    executor = _EmptyNaming(_US_TOTAL_ID)
    tools, ctx, _ = await _searched_parts(search, _US_TOTAL, executor=executor)

    empty = await tools["fetch"](_US_TOTAL_ID, ctx, scope=_TREND)

    series = search.posted[0]["spec_id"]
    assert empty["code"] == "empty_result"
    assert _fetched_ids(executor) == [series]
    assert series not in json.dumps(empty)
    assert f"{_US_TOTAL_ID} holds nothing" in empty["refusal"]


async def test_a_conversation_with_an_old_turn_takes_no_default_but_keeps_a_new_pick() -> None:
    """A conversation holds a turn recorded before turn records kept
    `price_decisions`. A trend fetch of US total ODA is served in current
    US dollars as searched, with no default and no decision. The user then
    picks constant 2024 US dollars, and the same fetch is served in them."""
    old = ConversationState(conversation_id="c1")
    old.turns = [{"user": "Aid to Kenya?", "assistant": "Here it is."}]
    search = _UnitSearch()
    tools, ctx, executor = await _searched_us_total(search)
    ctx.state[ORCHESTRATOR_PRIOR_LEDGER_KEY] = old.prior_ledger_state()

    trend = await tools["fetch"](_US_TOTAL_ID, ctx, scope=_TREND)
    undecided = spec_price_decision(ctx.state, _US_TOTAL_ID)
    await _answered(ctx.state, search, {"kind": "unit", **_CONSTANT_2024})
    picked = await tools["fetch"](_US_TOTAL_ID, ctx, scope=_TREND)

    assert "unit_served" not in trend
    assert undecided is None
    assert _unit_requests(search)
    series = search.posted[-1]["spec_id"]
    assert _fetched_ids(executor) == [_US_TOTAL_ID, series]
    assert "unit_served" not in picked
    assert (spec_price_decision(ctx.state, _US_TOTAL_ID) or {}).get("unit") == _CONSTANT_2024


async def test_a_unit_question_left_in_an_old_conversation_writes_no_default() -> None:
    """In a conversation holding a turn recorded before price decisions, the
    user leaves a unit question on US total ODA to the agent: the part is
    re-read in the question's start unit, and no default is written."""
    old = ConversationState(conversation_id="c1")
    old.turns = [{"user": "Aid to Kenya?", "assistant": "Here it is."}]
    search = _UnitSearch()
    _, ctx, _ = await _searched_us_total(search)
    ctx.state[ORCHESTRATOR_PRIOR_LEDGER_KEY] = old.prior_ledger_state()

    await _answered(ctx.state, search, {"kind": "skipped"})

    assert spec_price_decision(ctx.state, _US_TOTAL_ID) is None


async def test_a_unit_answer_on_a_part_whose_served_unit_is_unread_decides_nothing() -> None:
    """Search refuses to read US total ODA in the constant 2024 US dollars
    the user picked, and the part's own unit cannot be read off its block:
    the unit it goes on in is not known, so no decision is written."""
    unread = copy.deepcopy(_US_TOTAL)
    unread["resolved"]["facets"]["unit"] = {"ref": "SomeUnit", "currency": "Dollarz"}
    search = _UnitSearch(refusal={"code": "requested_option_unavailable"})
    _, ctx, _ = await _searched_parts(search, unread)

    offer = unit_offer([_US_TOTAL])
    assert offer is not None
    ask = UnitAsk((_US_TOTAL_ID,), offer)
    await orchestrate._unit_reply(
        ctx.state, search, ask, {"kind": "unit", **_CONSTANT_2024}, picked=[]
    )

    assert units_served(ctx.state)[_US_TOTAL_ID].unit is None
    assert spec_price_decision(ctx.state, _US_TOTAL_ID) is None


_USER_2020 = decided({"currency": "USD", "prices": "constant", "base_year": 2020}, source="user")


def test_a_user_decision_under_either_key_wins_and_blocks_a_first_write() -> None:
    """This turn decided a part `default` under its identity, and an earlier
    turn holds the user's pick under its spec_id. The user's pick is the
    decision, and a first read's `default_refused` writes nothing over it."""
    identity, spec_id = "part_" + "a" * 32, _US_TOTAL_ID
    default = decided(_CONSTANT_2024, source="default")
    state: dict[str, Any] = {
        "orchestrator:price_decisions": {identity: default},
        ORCHESTRATOR_PRIOR_LEDGER_KEY: {"price_decisions": {spec_id: _USER_2020}},
    }
    assert price_decision(state, identity, spec_id) == _USER_2020

    fresh: dict[str, Any] = {
        ORCHESTRATOR_PRIOR_LEDGER_KEY: {"price_decisions": {spec_id: _USER_2020}}
    }
    decide_price(fresh, identity, decided(None, source="default_refused", reason="unread"), spec_id)
    assert "orchestrator:price_decisions" not in fresh


@pytest.mark.parametrize(
    ("block", "unit"),
    [
        (None, _USER_2020["unit"]),
        (_US_TOTAL, {"currency": "USD", "prices": "constant"}),
    ],
    ids=["no-block", "unit-unread"],
)
async def test_a_decided_part_the_gate_cannot_serve_in_its_unit_is_refused(
    block: dict[str, Any] | None, unit: dict[str, Any]
) -> None:
    """A part decided by the user is read with no block to resolve a series
    from, or under a decision whose unit cannot be read: the read is refused
    `unit_not_served`, with no `get_data`, never served as searched."""
    calls: list[dict[str, Any]] = []

    async def get_data(args: dict[str, Any], _seconds: float | None) -> dict[str, Any]:
        calls.append(args)
        return {"outcome": "ok", "rows": 3}

    state: dict[str, Any] = {
        "orchestrator:price_decisions": {
            _US_TOTAL_ID: {**_USER_2020, "unit": unit},
            part_identity(_US_TOTAL, _US_TOTAL_ID): {**_USER_2020, "unit": unit},
        }
    }
    gated = await serve_part(
        state,
        part=_US_TOTAL_ID,
        block=block,
        args={"spec_id": _US_TOTAL_ID, "scope": _TREND},
        surface=None,
        get_data=get_data,
        block_of=lambda _spec: None,
    )

    assert gated.refusal is not None
    assert gated.refusal["code"] == "unit_not_served"
    assert calls == []


class _SeriesRefusing(FakeExecutor):
    """A `FakeExecutor` whose `get_data` of any spec_id but `part` is refused
    under `code`, its message and fix naming the spec_id refused."""

    def __init__(self, part: str, code: str) -> None:
        super().__init__()
        self.part = part
        self.code = code

    async def __call__(self, *, tool: str, args: dict[str, Any], on_progress: Any = None):
        if tool == "get_data" and args["spec_id"] != self.part:
            self.calls.append((tool, args))
            candidates = [
                {"dcid": "country/COD", "label": "Congo (Kinshasa)", "type": "Country"},
                {"dcid": "country/COG", "label": "Congo (Brazzaville)", "type": "Country"},
            ]
            return {
                "outcome": "refusal",
                "refusal": {
                    "code": self.code,
                    "message": f"{args['spec_id']} cannot read that",
                    "retry_mode": "correct_and_retry",
                    "fix": {"candidates": candidates, "spec_id": args["spec_id"]},
                },
            }
        return await super().__call__(tool=tool, args=args, on_progress=on_progress)


@pytest.mark.parametrize(
    ("code", "own"),
    [
        ("entity_ambiguous", True),
        ("node_not_held", True),
        ("capability_unavailable", True),
        ("spec_not_exportable", False),
    ],
    ids=["scope-refusal", "node-not-held", "capability-unavailable", "series-refusal"],
)
async def test_a_series_refusal_on_a_decided_part_is_its_own_unless_it_names_the_series(
    code: str, own: bool
) -> None:
    """The user picked constant 2024 US dollars for US total ODA, and the
    series serving it in them refuses the fetch. A place the scope names
    ambiguously reaches the model as the part's own refusal, its candidates
    and mode kept and the series named as the part. A refusal of the series
    itself is `unit_not_served`. Neither is served as searched. A node not
    held and a capability switched off are the part's own too, the latter
    marking the part unavailable for the turn."""
    search = _UnitSearch()
    executor = _SeriesRefusing(_US_TOTAL_ID, code)
    tools, ctx, _ = await _searched_parts(search, _US_TOTAL, executor=executor)
    user_prices(ctx.state, [_US_TOTAL_ID], _CONSTANT_2024)

    found = await tools["fetch"](_US_TOTAL_ID, ctx, scope=_TREND)

    series = search.posted[0]["spec_id"]
    assert _fetched_ids(executor) == [series]
    assert series not in json.dumps(found)
    if own:
        assert (found["code"], found["retry_mode"]) == (code, "correct_and_retry")
        assert [c["dcid"] for c in found["fix"]["candidates"]] == ["country/COD", "country/COG"]
        assert found["fix"]["spec_id"] == _US_TOTAL_ID
    else:
        assert found["code"] == "unit_not_served"
    unavailable = ctx.state.get(ORCHESTRATOR_UNAVAILABLE_KEY) or {}
    assert list(unavailable) == ([_US_TOTAL_ID] if code == "capability_unavailable" else [])


async def test_a_unit_picked_mid_turn_reads_a_series_in_it_over_the_same_facets() -> None:
    """A trend fetch served US total ODA in constant 2024 US dollars by
    default. The user then picks constant 2020 US dollars, and the same
    fetch again is read through a series resolved in 2020 prices, never
    the one held for 2024."""
    search = _UnitSearch()
    tools, ctx, executor = await _searched_us_total(search)
    first = await tools["fetch"](_US_TOTAL_ID, ctx, scope=_TREND)
    picked = {"currency": "USD", "prices": "constant", "base_year": 2020}
    user_prices(ctx.state, [_US_TOTAL_ID], picked)

    again = await tools["fetch"](_US_TOTAL_ID, ctx, scope=_TREND)

    requested = [
        posted["identity"]["facets"]["unit"]["request"] for posted in _unit_requests(search)
    ]
    assert requested == [_CONSTANT_2024, picked]
    series = [posted["spec_id"] for posted in search.posted]
    assert len(set(series)) == 2
    assert _fetched_ids(executor) == series
    assert first["unit_served"]["source"] == "default"
    assert "unit_served" not in again


async def test_a_default_part_re_searched_with_its_prices_closed_stays_in_its_unit() -> None:
    """A trend fetch served US total ODA in constant prices by default. A
    later search answers the same part with no price bases listed, so its
    prices are no longer open: the next fetch still serves it in constant
    prices, through the series held, since the decision holds for every
    read of the part."""
    search = _UnitSearch()
    tools, ctx, executor = await _searched_us_total(search)
    first = await tools["fetch"](_US_TOTAL_ID, ctx, scope=_TREND)
    closed = copy.deepcopy(_US_TOTAL)
    del closed["resolved"]["price_bases"]
    ctx.state["orchestrator:specs"] = {**ctx.state["orchestrator:specs"], _US_TOTAL_ID: closed}

    again = await tools["fetch"](_US_TOTAL_ID, ctx, scope=_TREND)

    assert again["unit_served"]["source"] == "default"
    assert _served_series(ctx.state, again) == _served_series(ctx.state, first)
    assert _US_TOTAL_ID not in _fetched_ids(executor)


async def test_a_series_reused_by_its_link_in_a_later_turn_keeps_its_block() -> None:
    """Turn 1 served US total ODA through a series in constant prices. Turn 2
    fetches it again over the same facets through that series by its link,
    with no resolve, and holds the series' block, which a card drawn on it
    reads its changes from."""
    search = _UnitSearch()
    tools, first, _ = await _searched_us_total(search)
    found = await tools["fetch"](_US_TOTAL_ID, first, scope=_TREND)
    series = _served_series(first.state, found)
    later = _next_turn(ConversationState(conversation_id="c1"), first.state, 2)

    again = await tools["fetch"](_US_TOTAL_ID, later, scope=_TREND)

    assert _served_series(later.state, again) == series
    assert len(_unit_requests(search)) == 1
    assert series in later.state["orchestrator:specs"]


async def test_two_parts_one_series_serves_are_both_linked_to_it() -> None:
    """Two parts one provenance apart are fetched over the same provenance
    facet, so one series serves both in constant prices. `get_data` is called
    once, and the series is linked to each part."""
    other = _other_provenance_part()
    search = _UnitSearch()
    tools, ctx, executor = await _searched_parts(search, _US_TOTAL, other)

    first = await tools["fetch"](_US_TOTAL_ID, ctx, scope=_PROVENANCE_SCOPE)
    second = await tools["fetch"](other["spec_id"], ctx, scope=_PROVENANCE_SCOPE)

    series = _served_series(ctx.state, first)
    assert first["unit_served"]["source"] == second["unit_served"]["source"] == "default"
    assert _fetched_ids(executor) == [series]
    assert {link["part"] for link in unit_defaults(ctx.state)[series]} == {
        _US_TOTAL_ID,
        other["spec_id"],
    }


@pytest.mark.parametrize("code", ["definition_not_held", "upstream_version_changed"])
async def test_a_stale_series_is_resolved_again_in_the_same_fetch(code: str) -> None:
    """`get_data` refuses the series a first fetch resolved as not held or
    gone stale. The same fetch resolves it again and serves it in constant
    prices, and so does every later fetch of the part this turn."""
    search = _UnitSearch()
    executor = _SeriesSwitch(_US_TOTAL_ID, code=code, stale=1)
    tools, ctx, _ = await _searched_parts(search, _US_TOTAL, executor=executor)

    found = await tools["fetch"](_US_TOTAL_ID, ctx, scope=_TREND)
    later = await tools["fetch"](_US_TOTAL_ID, ctx, scope=_LATER_TREND)

    series = search.posted[0]["spec_id"]
    assert found["unit_served"]["source"] == later["unit_served"]["source"] == "default"
    assert len(search.posted) == 2
    assert _fetched_ids(executor) == [series, series, series]


async def test_a_headline_after_a_constant_trend_is_served_in_constant_prices() -> None:
    """A one-year fetch of a part a trend fetch served in constant prices
    follows that decision: the same series over the one year, Search asked
    nothing more."""
    search = _UnitSearch()
    tools, ctx, executor = await _searched_us_total(search)
    await tools["fetch"](_US_TOTAL_ID, ctx, scope=_TREND)

    headline = await tools["fetch"](_US_TOTAL_ID, ctx, scope=_ONE_YEAR)

    (posted,) = search.posted
    assert headline["unit_served"]["source"] == "default"
    assert _fetched_ids(executor) == [posted["spec_id"], posted["spec_id"]]


async def test_a_first_fetch_of_one_year_keeps_a_later_trend_as_searched() -> None:
    """A one-year fetch is the part's first: it decides the part is served
    as searched this turn, and a trend fetch after it is served in current
    prices, saying why, with Search asked nothing."""
    search = _UnitSearch()
    tools, ctx, executor = await _searched_us_total(search)

    headline = await tools["fetch"](_US_TOTAL_ID, ctx, scope=_ONE_YEAR)
    trend = await tools["fetch"](_US_TOTAL_ID, ctx, scope=_TREND)

    assert "unit_served" not in headline
    assert trend["unit_served"]["source"] == "default_refused"
    assert trend["unit_served"]["unit"] == {"currency": "USD", "prices": "current"}
    assert trend["unit_served"]["reason"]
    assert search.posted == []
    assert _fetched_ids(executor) == [_US_TOTAL_ID, _US_TOTAL_ID]


async def test_a_constant_default_lasts_the_conversation() -> None:
    """Turn 1 served US total ODA in constant prices. A typed turn 2's first
    fetch of it, over one year, is served in constant prices too."""
    search = _UnitSearch()
    tools, first, executor = await _searched_us_total(search)
    await tools["fetch"](_US_TOTAL_ID, first, scope=_TREND)
    second = _next_turn(ConversationState(conversation_id="c1"), first.state, 2)

    headline = await tools["fetch"](_US_TOTAL_ID, second, scope=_ONE_YEAR)

    assert headline["unit_served"]["source"] == "default"
    assert _US_TOTAL_ID not in _fetched_ids(executor)


class _GatedUnitSearch(_UnitSearch):
    """`_UnitSearch`, each resolve setting `entered` and then waiting on
    `release`."""

    def __init__(self) -> None:
        super().__init__()
        self.entered = asyncio.Event()
        self.release = asyncio.Event()

    async def call_tool(self, *, op, arguments, on_progress=None) -> ToolCallResult:
        self.entered.set()
        await self.release.wait()
        return await super().call_tool(op=op, arguments=arguments, on_progress=on_progress)


class _GatedExecutor(FakeExecutor):
    """A `FakeExecutor` whose `get_data` sets `entered` and then waits on
    `release`."""

    def __init__(self) -> None:
        super().__init__()
        self.entered = asyncio.Event()
        self.release = asyncio.Event()

    async def __call__(self, *, tool: str, args: dict[str, Any], on_progress: Any = None):
        if tool == "get_data":
            self.entered.set()
            await self.release.wait()
        return await super().__call__(tool=tool, args=args, on_progress=on_progress)


async def _settled() -> None:
    """Let every task the loop holds run until it waits on something."""
    for _ in range(50):
        await asyncio.sleep(0)


@pytest.mark.parametrize("first", ["trend", "headline"])
async def test_two_fetches_of_one_part_at_once_decide_once(first: str) -> None:
    """Two fetches of US total ODA in flight together, over several years
    and over one. Whichever reaches the decision first decides for both:
    the trend first, both are served in constant prices through one resolve;
    the headline first, both are served as searched, Search asked nothing.
    The second waits while the first is still serving its fetch."""
    search = _GatedUnitSearch()
    executor = _GatedExecutor()
    tools, ctx, _ = await _searched_parts(search, _US_TOTAL, executor=executor)
    scopes = {"trend": _TREND, "headline": _ONE_YEAR}
    second = "headline" if first == "trend" else "trend"
    gate = search if first == "trend" else executor

    leading = asyncio.create_task(tools["fetch"](_US_TOTAL_ID, ctx, scope=scopes[first]))
    await gate.entered.wait()
    trailing = asyncio.create_task(tools["fetch"](_US_TOTAL_ID, ctx, scope=scopes[second]))
    await _settled()
    assert not trailing.done()
    search.release.set()
    executor.release.set()
    found = {first: await leading, second: await trailing}

    ids = _fetched_ids(executor)
    if first == "trend":
        (posted,) = search.posted
        assert found["trend"]["unit_served"]["source"] == "default"
        assert found["headline"]["unit_served"]["source"] == "default"
        assert ids == [posted["spec_id"], posted["spec_id"]]
    else:
        assert search.posted == []
        assert "unit_served" not in found["headline"]
        assert found["trend"]["unit_served"]["source"] == "default_refused"
        assert ids == [_US_TOTAL_ID, _US_TOTAL_ID]


_PROVENANCE_SCOPE = {**_TREND, "facets": {"provenance": {"ref": "provenance/OECDDAC1"}}}


@pytest.mark.parametrize(
    ("path", "resolves", "fetched", "source"),
    [
        ("first-trend", 1, 1, "default"),
        ("first-fails", 1, 2, "default_refused"),
        ("later-headline", 0, 1, "default"),
        ("later-new-facets", 1, 1, "default"),
        ("later-fails", 1, 1, None),
        ("later-turn", 0, 1, "default"),
    ],
)
async def test_each_fetch_path_makes_the_calls_the_design_counts(
    path: str, resolves: int, fetched: int, source: str | None
) -> None:
    """The Search resolves and `get_data` calls of the fetch each path ends
    on: a first trend fetch, one whose series fails, and after a trend
    fetch served in constant prices a headline over the same facets, a fetch
    over new facets, one whose series fails, which is refused, and a later
    turn's first fetch over the same facets, served through the series the
    earlier turn resolved."""
    search = _UnitSearch()
    executor = _SeriesSwitch(_US_TOTAL_ID)
    tools, ctx, _ = await _searched_parts(search, _US_TOTAL, executor=executor)
    if path.startswith("later"):
        await tools["fetch"](_US_TOTAL_ID, ctx, scope=_TREND)
    if path == "later-turn":
        ctx = _next_turn(ConversationState(conversation_id="c1"), ctx.state, 2)
    executor.refusing = path.endswith("fails")
    posted, calls = len(search.posted), len(_fetched_ids(executor))
    scope = {"later-headline": _ONE_YEAR, "later-new-facets": _PROVENANCE_SCOPE}.get(
        path, _PROVENANCE_SCOPE if path == "later-fails" else _TREND
    )

    found = await tools["fetch"](_US_TOTAL_ID, ctx, scope=scope)

    assert (len(search.posted) - posted, len(_fetched_ids(executor)) - calls) == (
        resolves,
        fetched,
    )
    if source is None:
        assert found["code"] == HarnessCode.UNIT_NOT_SERVED.value
    else:
        assert found["unit_served"]["source"] == source


class _UndescribedExecutor(_NamingExecutor):
    """`_NamingExecutor`, whose `describe_frame` refuses, naming the spec_id
    fetched."""

    async def __call__(self, *, tool: str, args: dict[str, Any], on_progress: Any = None):
        data = await super().__call__(tool=tool, args=args, on_progress=on_progress)
        if tool == "describe_frame":
            return {"outcome": "refusal", "refusal": {"message": f"{self.fetched} not held."}}
        return data


async def test_a_describe_refusal_names_the_part_not_its_series() -> None:
    """The frame of the series a default served cannot be described, and the
    refusal names the series: the fetch's `frames_unavailable` names the
    part."""
    search = _UnitSearch()
    tools, ctx, _ = await _searched_parts(search, _US_TOTAL, executor=_UndescribedExecutor())

    found = await tools["fetch"](_US_TOTAL_ID, ctx, scope=_TREND)

    assert found["frames_unavailable"] == [f"{_US_TOTAL_ID} not held."]
    assert search.posted[0]["spec_id"] not in json.dumps(found)
