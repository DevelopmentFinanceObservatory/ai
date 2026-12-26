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
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, cast, override

import httpx2
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from analysis_mcp.runner import verbs
from analysis_mcp.runner.derived import DerivedUnread, RunnerClient, runner_holder
from common.apis.errors import LiveApisError
from common.materialisation.frame_name import KIND_COLUMNS, frame_ref_for
from common.materialisation.frame_ref import FrameRef
from common.materialisation.store import FrameExpired, FrameIntegrityError, FrameTooLarge
from common.materialisation.stores.holder import set_store
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.materialisation.trace import MaterialisationTrace
from common.mcp.refusal import RetryMode
from common.reading import breakdown_labels
from common.service.row_budget import RowBudget
from data_mcp.refusals.codes import ToolErrorCode
from data_mcp.settings import Settings as DataSettings
from data_mcp.settings import settings as data_settings
from data_mcp.upstream import holder as client_holder
from data_mcp.upstream.catalogue_counts import COUNTS_UNAVAILABLE
from data_mcp.upstream.errors import UpstreamError
from dfo_analysis_engine.vocabulary.place_type import (
    PARTY_ROLES,
    class_column,
    kind_column,
    type_column,
    whole_column,
)
from dfo_frame_grammar import Frame, FrameError
from harness.agents.orchestrator.declarations import tool_declaration
from harness.agents.orchestrator.instructions import INSTRUCTION
from harness.agents.planner.reads import reading_pins
from harness.agents.planner.submit import chain as submission_service
from harness.agents.planner.submit import held as held_
from harness.cards.charts import binding as chart_binding
from harness.cards.charts import limits as model_facing_limits
from harness.cards.charts import read_protocol
from harness.cards.charts import rows as frame_rows
from harness.cards.charts.binding import empty_select_refusal
from harness.cards.charts.cuts import CardRecord, Cut, CutTitle, Ranking
from harness.cards.charts.facts import ChartIntent, ChartRefusal, Reads, latest_window
from harness.cards.charts.reply_figures import card_result, drawn_series
from harness.cards.charts.rows import VERSION_TYPES_TOOL, KindAsk
from harness.cards.frames.legacy import derived as derived_frames
from harness.cards.frames.legacy.derived import DerivedFile
from harness.cards.frames.provenance import CardLineage, ProvenanceInput
from harness.cards.frames.ranking import PlanRanking
from harness.cards.records.plan import RecordedIdentity
from harness.cards.records.text import SearchReading, loose_match_notes, render_readings
from harness.cards.rolling.cards import CardWithheld, RollingCards
from harness.cards.units import card as card_unit
from harness.cards.units import changes as changes_
from harness.cards.units import moves
from harness.cards.units.offer import served_unit, unit_offer
from harness.cards.units.price_decisions import decided, part_identity
from harness.graph.nodes import orchestrate
from harness.graph.nodes.plan_done import HandBack
from harness.pipeline.answer_digest import answer_digest
from harness.pipeline.contracts import (
    HarnessCode,
    ResolverError,
    harness_refusal,
    reading_facts,
)
from harness.pipeline.evidence.check import check_evidence
from harness.pipeline.evidence.series import evidence_from_source
from harness.pipeline.results import ProblemCode
from harness.pipeline.stated_scope import (
    LICENCE_STATE_KEY,
    STATED_SCOPE_STATE_KEY,
    LicenceRecord,
    StatedScopeRecord,
    TextReading,
    read_stated_scope,
)
from harness.pipeline.surface.context import (
    current_conversation_id,
    current_user_message,
)
from harness.pipeline.surface.tool_surface import ToolCallResult, ToolSurfaceUnavailableError
from harness.pipeline.translation.discovery.deadline import NoTimeLeftError
from harness.plan.model.asks import AskBreakdown
from harness.plan.model.plan import Plan, plan_revision
from harness.plan.model.requirements import MAX_PLAN_ASKS, DatasetRequirement
from harness.plan.model.text import MAX_ASK_CHARS
from harness.plan.search.answer import spec_block_view
from harness.plan.search.envelope import ANSWER_ENTRY_KEY, source_from_spec_block
from harness.plan.state.held_plan import save_plan
from harness.plan.state.plan_slots import (
    SCOPE_UNREAD_BLOCK_KEY,
    WINDOWED_PINS_SLOT,
    WindowedPin,
    current_earlier_blocks,
    current_recorded_identity,
    requested_window,
)
from harness.plan.terms.licence import Licence
from harness.plan.terms.parties import BreakdownWord, PartyRole
from harness.plan.terms.records import EvidenceIssueCode, Period
from harness.settings import Settings
from harness.studio.clients.executor import McpExecutor
from harness.studio.clients.summaries import presentation_refusal_outcome, requested_spec
from harness.studio.edit import decide
from harness.studio.edit.decide import record_revision
from harness.studio.edit.gate import gated_fetch, read_change
from harness.studio.edit.reads import Read
from harness.studio.translate.recording import RecordingExecutor, current_segment
from harness.studio.translate.translator import Translator
from harness.tools import budgets
from harness.tools import charts as charts_
from harness.tools import fetch as fetch_
from harness.tools import texts as texts_
from harness.tools.asks import AskedOutput
from harness.tools.build import build_orchestrator_tools
from harness.tools.call import HANDED_OFF, OrchestratorCall
from harness.tools.charts import Chart, card_records, left_out_cards
from harness.tools.reference import CANNOT_DESCRIBE_DFO, DFO_FAQ_NOT_READ
from harness.turn.budget import TurnBudget, current_turn_budget
from harness.turn.conversation.state import (
    CardRemoval,
    ConversationState,
    apply_operations,
    land_component,
    next_manifest,
    remove_cards,
)
from harness.turn.conversation.store.convert import converted
from harness.turn.conversation.store.serialize import apply_delta, serialize_durable
from harness.turn.conversation.store.writes import keep_turn_records
from harness.turn.price_gate import serve_part
from harness.turn.slots.asks import (
    AskQuestion,
    LeftPart,
    PendingAsk,
    PendingPlan,
    UnitAsk,
    unit_asks,
)
from harness.turn.slots.budgets import BUDGETS, pending_action
from harness.turn.slots.frames import PlanStepRef, frame_id_for, register_frames
from harness.turn.slots.keys import (
    APPLY_CHOICE_STATE_KEY,
    ORCHESTRATOR_CALLS_KEY,
    ORCHESTRATOR_CURRENCIES_KEY,
    ORCHESTRATOR_FRAMES_KEY,
    ORCHESTRATOR_PENDING_KEY,
    ORCHESTRATOR_PRIOR_LEDGER_KEY,
    ORCHESTRATOR_SEARCHES_KEY,
    ORCHESTRATOR_SPECS_KEY,
    ORCHESTRATOR_UNAVAILABLE_KEY,
)
from harness.turn.slots.searches import store_search
from harness.turn.slots.units import (
    ShownMoney,
    decide_price,
    last_money,
    open_parts,
    price_decision,
    spec_price_decision,
    unit_defaults,
    unit_settled,
    units_served,
    user_prices,
)
from harness.wire.cards import (
    CompositionActor,
    CompositionBlock,
    CompositionCounts,
    CompositionManifest,
)
from harness.wire.frames import StepStatus, component_revised
from harness.wire.requests import AddOp, MutationOp
from harness.wire.units import ApplyChange, UnitChoice, UnitPrices, WindowChange
from mcp import MCPError
from mcp.types import CONNECTION_CLOSED, REQUEST_TIMEOUT, ErrorData
from presentation_mcp import tools as presentation_mcp_tools
from presentation_mcp.assembler.contract import ChartLimits, Refusal
from testkit import identity_v2
from testkit.harness.chart_limits import LIMITS, admit
from testkit.harness.data_mcp_definitions import StubDataset, serving_apis
from testkit.harness.turn_driver import unconnected_store
from testkit.stub_transport import StubTransport

from ..support import drawn_cards
from ..support.agents.route5_wholes import described, minted_id, stored_definition
from ..support.cards import row_binding
from ..support.cards.rolling_cards import (
    REPORTERS,
    Platform,
    one_reporter_ahead,
)
from ..support.cards.turn_records import (
    top_donors_plan,
)
from ..support.pipeline.converted_blocks import open_axis
from ..support.pipeline.unreachable_surface import unreachable_surface
from ..support.resolved_revision import resolved_revision
from ..support.runner_frames import hold_root
from ..support.tools.orchestrator_tools import (
    _CONSTANT_2024,
    _TREND,
    _US_TOTAL_ID,
    FRANCE_KENYA,
    FRANCE_KENYA_NET,
    NIGERIA,
    REF,
    SPEC_LIFE,
    US_BILATERAL_DEFINITION,
    US_BILATERAL_ID,
    US_BILATERAL_SENTENCE,
    US_TOTAL_DEFINITION,
    US_TOTAL_SENTENCE,
    VIEW,
    FakeExecutor,
    _answering,
    _net_family_envelope,
    _next_turn,
    _resolver,
    _searched_parts,
    _set_on,
    _unit_requests,
    _UnitSearch,
    as_asked,
    described_block,
    describing,
    in_unit,
    oda_dataset,
    other_edits,
    over_window,
    search_answer,
    stored_copies,
    us_total_part,
    window_edits,
)
from ..support.tools.orchestrator_tools import (
    fetch_edit as _edit,
)
from ..support.turn.version_1_scope import scope_search, v1_scoped_values
from ..support.years_with_data import with_years_held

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


def _block_of(part: dict[str, Any]) -> dict[str, Any]:
    """The spec block a search keeps of the `/v2` part `part` (`spec_block_view`)."""
    return spec_block_view(part)


# The spec block of a `/v2` part that `harness.plan.search.envelope.source_from_spec_block`
# reads as a family of two StatVars that sums over one open, summable axis.
FAMILY_BLOCK = _block_of(
    {
        "index": 0,
        "status": "definite",
        "dataset": {"id": SPEC_AID, "href": f"/v2/datasets/{SPEC_AID}"},
        "sentence": "Health aid to Kenya",
        "members": {"count": 2, "served": 2},
        "open_axes": [open_axis("crsPurposeCode", summable=True)],
    }
)
SINGLE_BLOCK = _block_of(
    {
        "index": 0,
        "status": "definite",
        "dataset": {"id": SPEC_LIFE, "href": f"/v2/datasets/{SPEC_LIFE}"},
        "sentence": "Life expectancy in Nigeria",
        "members": {"count": 1, "served": 1},
    }
)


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
    cut_titles=None,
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
        cut_titles=cut_titles,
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
    instruction = _word_runs(INSTRUCTION)

    shared = {name: instruction & _word_runs(text) for name, text in _declarations().items()}

    assert not any(shared.values()), shared


def test_a_search_for_names_an_earlier_turn_listed_states_their_side():
    """Search refuses a part whose names carry no role (`role_not_resolved`). The
    instruction has a refused part sent again with roles before any other retry."""
    assert "role_not_resolved" in INSTRUCTION


def test_no_tool_declaration_names_the_implementation_behind_it():
    named = {
        name: found
        for name, text in _declarations().items()
        if (found := re.findall(r"get_data|\bmint|data-mcp|data_mcp|dfo-apis|harness\.", text))
    }

    assert not named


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


@pytest.mark.parametrize("limits", [LIMITS, _LOWERED], ids=["today", "lowered"])
def test_the_chart_descriptions_state_the_admitted_caps(
    monkeypatch: pytest.MonkeyPatch, limits: ChartLimits
) -> None:
    """`make_charts` as the model is sent it states the admitted release's
    caps: 8, 24 and 2,000 today, 3, 5 and 40 under a lowered release."""
    admit(monkeypatch, limits)
    tools, _ = _tools()
    schema = tool_declaration(tools["make_charts"]).parameters_json_schema
    assert isinstance(schema, dict)
    properties = schema["$defs"]["Chart"]["properties"]

    assert f"up to {limits.line_chart_series} places" in properties["type"]["description"]
    select = properties["select_json"]["description"]
    assert f"line_chart draws at most {limits.line_chart_series} series" in select
    assert f"a bar_chart or a table at most {limits.series_per_component}," in select
    assert f"would pass {limits.table_rows:,}." in select
    assert properties["state_values_for"]["maxItems"] == limits.series_per_component


def test_no_limit_token_reaches_a_declaration() -> None:
    tools, _ = _tools()
    sent = json.dumps([tool_declaration(fn).model_dump(exclude_none=True) for fn in tools.values()])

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


# The copy of the read dataset over every year, which admission pins the plan to.
_WHOLE_COPY = "spec_" + "c" * 32
_YEARLY = {"id": "yearly", "kind": "aggregate", "reduction": "sum", "group_by": ["period"]}


def _five_year_plan() -> Plan:
    """A plan reading aid over its latest five years, 2021 to 2025, its yearly totals and
    their sum."""
    kept = [
        {
            "kind": "period_threshold",
            "op": op,
            "year": 2025 + offset,
            "rolling": {"anchor": "latest", "offset": offset},
        }
        for op, offset in (("gte", -4), ("lte", 0))
    ]
    read = {
        "id": "aid",
        "kind": "dataset",
        "measure": "aid",
        "entities": [{"name": "Kenya", "role": "recipient"}],
        "period": {"start": 2021, "end": 2025},
        "period_end_open": True,
        "source_spec_id": _WHOLE_COPY,
    }
    requirements = [
        read,
        {"id": "aid_years", "kind": "filter", "input_id": "aid", "predicates": kept},
        {**_YEARLY, "input_id": "aid_years"},
        {**_YEARLY, "id": "total", "input_id": "aid_years", "group_by": []},
    ]
    return Plan.model_validate(
        {
            "question": "q",
            "status": "pending_approval",
            "evidence_requirements": requirements,
            "first_years": [{"requirement_id": "aid", "year": 1960}],
        }
    )


def _fetched(first: int, last: int | None = None) -> dict[str, Any]:
    window = {"kind": "range", "from": first} | ({} if last is None else {"to": last})
    return {"spec_id": SPEC_LIFE, "edit": {"set": {"window": window}}}


@pytest.mark.parametrize("asked", [None, 3, 5, 9])
@pytest.mark.parametrize(
    ("step", "fetched", "years"),
    [
        ("aid_years", None, 5),
        ("yearly", None, 5),
        ("total", None, None),
        (None, _fetched(2021), 5),
        (None, _fetched(2015), None),
        (None, _fetched(2021, 2025), None),
        (None, {**_fetched(2021), "spec_id": "spec_other"}, None),
    ],
    ids=["read", "yearly", "one-total", "same-years", "earlier", "closed", "other-dataset"],
)
async def test_a_chart_of_years_the_plan_counts_draws_that_many(
    caplog: pytest.LogCaptureFixture,
    step: str | None,
    fetched: dict[str, Any] | None,
    years: int | None,
    asked: int | None,
) -> None:
    """The plan's own count sets the window and the title of a chart over its result, or
    over a fetch of the dataset it reads from the first of those years on, where the chart
    states no count or a larger one; a smaller one is drawn as stated. Any other frame takes
    the count the model states."""
    caplog.set_level(logging.INFO, logger="harness.tools.charts")
    executor = FakeExecutor()
    tools, ctx = _tools(executor=executor)
    plan = _five_year_plan()
    save_plan(ctx.state, plan)
    copy = WindowedPin(spec_id=_WHOLE_COPY, identity={}, windowed_from=SPEC_LIFE)
    WINDOWED_PINS_SLOT.write(ctx.state, [copy])
    frame = frame_id_for(REF)
    steps = {frame: PlanStepRef(plan_revision(plan), step)} if step is not None else None
    register_frames(ctx.state, [(REF, VIEW, None)], fetch_args=fetched, plan_steps=steps)
    chart = {**_one_chart(frame)[0], "type": "line_chart", "title": "Aid", "latest_periods": asked}

    await tools["make_charts"]([chart], ctx)

    [intent] = [args["intent"] for tool, args in executor.calls if tool == "write_component"]
    drawn = min((count for count in (years, asked) if count is not None), default=None)
    assert intent.get("window") == (None if drawn is None else latest_window(drawn))
    assert (f"last {drawn} " in intent["title"]) is (drawn is not None)
    logged = [r for r in caplog.records if "latest years on a" in r.getMessage()]
    assert bool(logged) is (years is not None and asked in (None, 9))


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


async def _search_operations_on_the_part(tools: dict[str, Any], ctx: Any) -> dict[str, Any]:
    part = {"variable": "aid", "operations": [{"verb": "rank", "phrase": "top 5 donors"}]}
    return await tools["search"](ctx, [part])


async def _search_string_parts(tools: dict[str, Any], ctx: Any) -> dict[str, Any]:
    return await tools["search"](ctx, ["France's total gross ODA"])


async def _search_too_many_entities(tools: dict[str, Any], ctx: Any) -> dict[str, Any]:
    part = {"variable": "population", "entities": [{"text": f"place {i}"} for i in range(17)]}
    return await tools["search"](ctx, [part])


async def _search_entity_text_too_long(tools: dict[str, Any], ctx: Any) -> dict[str, Any]:
    part = {"variable": "population", "entities": [{"text": "k" * 129}]}
    return await tools["search"](ctx, [part])


async def _fetch_unknown_edit_key(tools: dict[str, Any], ctx: Any) -> dict[str, Any]:
    return await tools["fetch"](SPEC_LIFE, ctx, edit=_edit({"places": ["Kenya"]}))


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
    return tools["plan"]("Kenya's aid", ["the total", 5], [], ctx)


async def _recall_unknown_part(tools: dict[str, Any], ctx: Any) -> dict[str, Any]:
    return await tools["recall"]("plans", ctx)


@pytest.mark.parametrize(
    ("call", "tool", "budget", "loc", "error_type"),
    [
        (_search_role_on_the_part, "search", "search", "parts.0.role", "extra_forbidden"),
        (
            _search_operations_on_the_part,
            "search",
            "search",
            "parts.0.operations",
            "extra_forbidden",
        ),
        (_search_string_parts, "search", "search", "parts.0", "model_type"),
        (_search_too_many_entities, "search", "search", "parts.0.entities", "too_long"),
        (
            _search_entity_text_too_long,
            "search",
            "search",
            "parts.0.entities.0.text",
            "string_too_long",
        ),
        (_fetch_unknown_edit_key, "fetch", "fetch", "edit.places", "extra_forbidden"),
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
    ],
    ids=["user-message", "no-message"],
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
    assert set(call) == {"parts", "context", "held"}
    assert call["parts"] == args["parts"]
    assert "invalid_arguments" not in ctx.state.get(ORCHESTRATOR_CALLS_KEY, {})


@pytest.mark.parametrize(
    ("args", "invalid"),
    [
        ({}, {"loc": "parts", "type": "missing"}),
        ({"parts": []}, {"loc": "parts", "type": "too_short"}),
        ({"parts": [_PART] * 7}, {"loc": "parts", "type": "too_long"}),
    ],
    ids=["nothing", "no-parts", "too-long"],
)
async def test_a_search_with_no_parts_is_refused(args, invalid):
    resolver = _resolver(_digest())
    tools, ctx = _tools(resolver)

    found = await tools["search"](call=ctx, **args)

    assert _stated(found) == (HarnessCode.TOOL_ARGUMENTS_INVALID, "correct_and_retry")
    assert found["invalid"] == [invalid]
    assert not resolver.calls
    assert ctx.state[ORCHESTRATOR_CALLS_KEY] == {"invalid_arguments": 1}


def test_search_declares_parts_alone_and_requires_it():
    tools, _ = _tools()

    declaration = tool_declaration(tools["search"])

    assert declaration is not None
    declaration = declaration.model_dump(exclude_none=True)
    schema = declaration.get("parameters") or declaration["parameters_json_schema"]
    assert set(schema["properties"]) == {"parts"}
    assert schema["required"] == ["parts"]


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


_YEARS_OUT = {"code": "year_unavailable", "text": "You asked for 1960 to 1970."}


@pytest.mark.parametrize(
    ("status", "reason", "departures", "step"),
    [
        ("no_data", "entity_not_resolved", [], texts_.NEXT_STEP_UNRESOLVED_ENTITY),
        ("no_data", "qualifier_not_bound", [], texts_.NEXT_STEP_UNBOUND_QUALIFIER),
        (
            "unsupported",
            "no_observations",
            [_YEARS_OUT],
            texts_.NEXT_STEP_YEAR_UNAVAILABLE,
        ),
        ("no_data", None, [], None),
        ("definite", "qualifier_not_bound", [_YEARS_OUT], None),
    ],
)
async def test_a_part_the_users_words_cannot_repair_names_its_next_search(
    status: str,
    reason: str | None,
    departures: list[dict[str, str]],
    step: str | None,
):
    reading: dict[str, Any] = {"variable": "climate finance", "status": status}
    if reason is not None:
        reading["reason"] = reason
    if departures:
        reading["departures"] = departures
    tools, ctx = _tools(_resolver(_digest(reading, reading, kind="resolution")))
    other = {**_RETRY_PART, "variable": "aid"}

    found = await tools["search"](ctx, [_RETRY_PART, other])

    assert [part.get("next_step") for part in found["parts"]] == [step, step]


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
    assert resolver.calls[0]["parts"] == [
        {"variable": "life expectancy", "entities": [{"text": "Nigeria"}]},
        {"variable": "GDP", "entities": [{"text": "Africa", "members": True}]},
    ]
    assert [part["status"] for part in found["parts"]] == ["definite", "candidates"]
    assert not any("spec_block" in part for part in found["parts"])
    assert found["skills"] == [
        {"id": f"skill-{index}", "description": f"Skill {index}"} for index in range(5)
    ]
    assert found["more_skills"] == 2
    assert found["skills_note"] == (
        "Load the relevant ones with get_skill alongside fetch, so you have more context "
        "before formulating your reply."
    )
    assert ctx.state["orchestrator:specs"] == {SPEC_LIFE: SINGLE_BLOCK}


async def test_a_parsed_search_carries_the_choices_a_route_4_reading_settled():
    """A stored reading of a route 4 part carries each rule axis the words settled
    (`settled_by` `asked`) under the part's own choice id; an axis a default rule
    settled carries nothing."""
    answer = json.loads(
        (
            Path(__file__).parents[1]
            / "fixtures/answers_v2/answer-definite-fetch.exchanges_0_response_json.json"
        ).read_text()
    )
    digest = answer_digest(answer, skill_descriptions={})
    spec_id = digest["spec_id"]
    reading = SearchReading.from_part(
        {
            "variable": "health aid",
            "status": "definite",
            "spec_id": spec_id,
            **reading_facts(digest["spec_block"]),
        }
    )
    resolver = _resolver(_digest())
    tools, ctx = _tools(resolver)
    ctx.state["orchestrator:searches"] = [reading.model_dump(mode="json")]

    await tools["search"](ctx, [{"variable": "health aid"}])

    (parsed,) = resolver.calls
    assert [
        entry.model_dump(mode="json", exclude_none=True)
        for entry in parsed["context"].carried_entries
    ] == [
        {
            "axis": "sector",
            "option_id": "sector:12220",
            "provenance": "carried",
            "origin": {"kind": "choice", "choice_id": f"{spec_id}:sector"},
        }
    ]


async def test_a_search_after_a_conversion_carries_the_scope_choice_the_conversation_stored():
    """A conversation stored with a version 1 reading whose provider the user's words
    chose (`provider:inclusive`) and whose measure basis a default settled. Once
    converted, a later search carries the provider choice under the imported
    dataset's choice id, and not the default."""
    search = scope_search()
    async with serving_apis(search):
        conversion = await converted(v1_scoped_values())
    (record,) = conversion.values.turns
    (dataset,) = conversion.aliases.values()
    resolver = _resolver(_digest())
    tools, ctx = _tools(resolver)
    ctx.state["orchestrator:prior_ledger"] = {
        "readings": record["readings"],
        "warnings": {},
        "spec_ids": [],
    }

    await tools["search"](ctx, [{"variable": "aid to Ghana"}])

    (parsed,) = resolver.calls
    assert [
        entry.model_dump(mode="json", exclude_none=True)
        for entry in parsed["context"].carried_entries
    ] == [
        {
            "axis": "provider",
            "option_id": "provider:inclusive",
            "provenance": "carried",
            "origin": {"kind": "choice", "choice_id": f"{dataset}:provider"},
        }
    ]


@pytest.mark.parametrize(
    ("planner_axes", "carried"),
    [([], ["sector"]), (["sector"], [])],
    ids=["settled-by-the-user", "settled-by-the-planner"],
)
async def test_an_axis_the_planner_settled_is_not_carried_to_a_later_search(
    planner_axes: list[str], carried: list[str]
):
    """A reading's axis the planner's own words settled (`planner_axes`) carries no entry
    to a later search. The same axis settled by the user's words carries one."""
    answer = json.loads(
        (
            Path(__file__).parents[1]
            / "fixtures/answers_v2/answer-definite-fetch.exchanges_0_response_json.json"
        ).read_text()
    )
    digest = answer_digest(answer, skill_descriptions={})
    reading = SearchReading.from_part(
        {
            "variable": "health aid",
            "status": "definite",
            "spec_id": digest["spec_id"],
            **reading_facts(digest["spec_block"]),
        }
    ).model_dump(mode="json")
    reading["planner_axes"] = planner_axes
    resolver = _resolver(_digest())
    tools, ctx = _tools(resolver)
    ctx.state["orchestrator:searches"] = [reading]

    await tools["search"](ctx, [{"variable": "US total ODA"}])

    (parsed,) = resolver.calls
    assert [entry.axis for entry in parsed["context"].carried_entries] == carried


async def test_a_search_keeps_its_reading_and_relays_its_warnings():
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

    found = await tools["search"](ctx, [{"variable": "ODA"}])

    assert found["parts"][0]["status"] == "definite"
    assert found["parts"][0]["warnings"] == [warning]
    assert ctx.state["orchestrator:specs"] == {SPEC_LIFE: SINGLE_BLOCK}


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
    assert texts_.ASK_AGAIN not in spent["error"]
    assert _stated(spent) == (HarnessCode.TOOL_BUDGET_SPENT, "do_not_retry")


# A recorded definite part: education aid to Kenya, 2015 to 2023, every donor open.
ROLE_OPEN_SPEC = json.loads(
    (Path(__file__).parents[1] / "fixtures" / "pipeline" / "search_spec_role_open.json").read_text()
)["spec"]
ROLE_OPEN_ID = ROLE_OPEN_SPEC["spec_id"]
GUESSED = {"code": "time_text_not_parsed", "severity": "degraded", "message": "time guessed"}
CLOSEST = {"code": "closest_match", "text": "These readings are the closest measures."}


def _v2_warning(warning: Mapping[str, str]) -> dict[str, str]:
    """`warning`, a digest warning, as a `/v2` part states it."""
    severity = {"degraded": "degraded", "info": "info"}.get(warning["severity"], "warn")
    return {"code": warning["code"], "severity": severity, "detail": warning["message"]}


def _dataset(spec_id: str) -> dict[str, str]:
    return {"id": spec_id, "href": f"/v2/datasets/{spec_id}"}


def _digest_of(*parts: dict[str, Any], **asked: Any) -> dict[str, Any]:
    """The digest the Studio resolver returns for a `/v2` answer holding `parts`
    (`answer_digest`), each stated at its index."""
    answer = {"parts": [{"index": index, **part} for index, part in enumerate(parts)]}
    return answer_digest(answer, skill_descriptions={}, **asked)


def _definite_part(question: str = "education aid", **fields: Any) -> dict[str, Any]:
    """The recorded definite part, education aid to Kenya with every donor open, as
    route 4 describes its dataset (`described`), asked as `question`."""
    return {**described(ROLE_OPEN_SPEC), "question": question, **fields}


_LIFE_CANDIDATE = {"dataset": _dataset(SPEC_LIFE), "sentence": "Life expectancy in Nigeria"}


def _recorded_answer() -> list[dict[str, Any]]:
    """A definite, a no_data and a candidates part, the definite one from a recorded
    block."""
    return [
        _definite_part(),
        {
            "status": "no_data",
            "question": "aid to Atlantis",
            "refusal": {"code": "role_not_resolved", "detail": "no role reads Atlantis"},
        },
        {
            "status": "candidates",
            "question": "health spending",
            "warnings": [_v2_warning(GUESSED)],
            "departures": [{"code": CLOSEST["code"], "detail": CLOSEST["text"]}],
            "candidates": [_LIFE_CANDIDATE],
        },
    ]


def _answer_digest_of(envelope: Mapping[str, Any]) -> dict[str, Any]:
    """The digest of the `/v2` answer stating each definite part of `envelope`, a
    recorded resolve envelope, as route 4 describes its dataset (`described_block`),
    with the sources its restatement names as asked or left out."""
    parts = []
    for asked in envelope["parts"]:
        part = {**described_block(asked["spec"]), "question": asked["variable_text"]}
        for mention in (asked.get("restatement") or {}).get("sources") or ():
            origin = "asked" if mention["polarity"] == "include" else "excluded"
            name = {"kind": "source", "label": mention["text"], "origin": origin}
            part["names"].append(name | ({"node": mention["ref"]} if mention["ref"] else {}))
        parts.append(part)
    return _digest_of(*parts)


@pytest.mark.parametrize(
    ("category", "shown"),
    [
        pytest.param("unresolved", ["time_text_not_parsed"], id="refused"),
        pytest.param(
            "absent", ["time_window_defaulted", "time_text_not_parsed"], id="absent-no-refusal"
        ),
    ],
)
async def test_a_no_data_part_shows_the_model_only_its_model_warnings(
    category: str, shown: list[str]
):
    """A part Search could not read shows only the warnings that explain a refusal; one it
    read and found empty, which the harness states as `unsupported`, shows every model
    warning. The stored reading keeps every warning."""
    stated = ["time_window_defaulted", "time_text_not_parsed", "skills_not_matchable"]
    code = "role_not_resolved" if category == "unresolved" else "no_observations"
    part = {
        "status": "no_data",
        "question": "aid to Atlantis",
        "warnings": [{"code": code, "severity": "info", "detail": code} for code in stated],
        "refusal": {"code": code, "detail": "nothing to read"},
    }
    tools, ctx = _tools(_resolver(_digest_of(part)))

    found = await tools["search"](ctx, [{"variable": "aid to Atlantis"}])

    (part,) = found["parts"]
    (stored,) = ctx.state["orchestrator:searches"]
    assert [w["code"] for w in part["warnings"] if w["code"] in stated] == shown
    assert [w["code"] for w in stored["warnings"] if w["code"] in stated] == stated


async def test_search_stores_a_reading_for_every_part_and_warnings_for_every_spec():
    tools, ctx = _tools(_resolver(_digest_of(*_recorded_answer())))

    found = await tools["search"](ctx, [{"variable": "education aid"}])

    # The model sees the part summaries, which carry none of the stored facts.
    assert all("coverage_kind" not in part for part in found["parts"])
    definite, no_data, candidates = (
        SearchReading.model_validate(stored) for stored in ctx.state["orchestrator:searches"]
    )
    assert (definite.status, definite.spec_id) == ("definite", ROLE_OPEN_ID)
    assert definite.coverage_kind == "exact"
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


async def test_search_stores_the_roles_a_part_binds_and_the_axes_it_leaves_open():
    """Education aid to Kenya, every donor open: the reading holds the recipient side
    bound and the donor side open with its 55 members, which a loose match's note reads
    (`harness.cards.records.text.loose_match_notes`)."""
    tools, ctx = _tools(_resolver(_digest_of(_definite_part())))

    await tools["search"](ctx, [{"variable": "education aid"}])

    (definite,) = (SearchReading.model_validate(r) for r in ctx.state["orchestrator:searches"])
    assert definite.roles == ("destination",)
    assert [(axis.column, axis.members) for axis in definite.open_axes] == [("origin", 55)]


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
    settled = _definite_part(warnings=[_v2_warning(w) for w in settled_with])
    store_search(state, _digest_of(settled))
    block = copy.deepcopy(state["orchestrator:specs"][ROLE_OPEN_ID])
    offered = {"dataset": _dataset(ROLE_OPEN_ID), "sentence": "aid offered in its place"}
    candidates = {
        "status": "candidates",
        "question": "aid",
        "warnings": [_v2_warning(w) for w in offered_with],
        "candidates": [offered, _LIFE_CANDIDATE],
    }

    store_search(state, _digest_of(candidates))

    assert state["orchestrator:specs"][ROLE_OPEN_ID] == block
    assert state["orchestrator:spec_warnings"][ROLE_OPEN_ID] == settled_with
    assert state["orchestrator:spec_warnings"][SPEC_LIFE] == offered_with


def test_comparison_intent_reaches_the_stored_search_ledger() -> None:
    state: dict[str, Any] = {}
    parts = [
        {"status": "no_data", "question": "health aid"},
        {"status": "no_data", "question": "education aid"},
    ]
    asked = [{"variable": "health aid", "separate": True}, {"variable": "education aid"}]

    store_search(state, _digest_of(*parts, request_parts=asked))
    readings = [SearchReading.model_validate(row) for row in state["orchestrator:searches"]]

    assert [reading.separate for reading in readings] == [True, False]
    assert state["orchestrator:searches"][0]["separate"] is True
    assert "separate" not in state["orchestrator:searches"][1]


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


_MENU_OTHER = "spec_" + "7" * 32


async def _menu(reason: str = "name_ambiguous") -> tuple[dict[str, Any], OrchestratorCall]:
    """The tools after a search that offered two datasets, each for `reason`."""
    other = {"dataset": _dataset(_MENU_OTHER), "sentence": "Life expectancy in Niger"}
    part = {
        "status": "candidates",
        "question": "life expectancy",
        "sentence": '"Niger" can mean two places.',
        "candidates": [{**each, "reason": reason} for each in (_LIFE_CANDIDATE, other)],
    }
    tools, ctx = _tools(_resolver(_digest_of(part)))
    await tools["search"](ctx, [{"variable": "life expectancy"}])
    return tools, ctx


_WHICH = [{"question": "Which?", "options": [{"label": "Nigeria", "spec_id": SPEC_LIFE}]}]


@pytest.mark.parametrize(
    ("reason", "before", "refused"),
    [
        pytest.param("name_ambiguous", "nothing", True, id="unasked"),
        pytest.param("name_ambiguous", "asking", True, id="asked-and-not-answered"),
        pytest.param("name_ambiguous", "answered", False, id="answered"),
        pytest.param("name_ambiguous", "searched-again", True, id="a-menu-after-the-answer"),
        pytest.param("name_ambiguous", "read-earlier", False, id="read-in-an-earlier-turn"),
        pytest.param("name_ambiguous", "no-question-left", True, id="no-question-left"),
        pytest.param("nominated", "nothing", False, id="another-reason"),
    ],
)
async def test_a_fetch_of_one_meaning_of_a_name_waits_for_the_user(
    reason: str, before: str, refused: bool
) -> None:
    tools, ctx = await _menu(reason)
    if before == "searched-again":
        menu = ctx.state.pop(ORCHESTRATOR_SEARCHES_KEY)
        assert HANDED_OFF in tools["ask_user"](_WHICH, ctx)
        ctx.state[ORCHESTRATOR_SEARCHES_KEY] = menu
    elif before in ("asking", "answered"):
        assert HANDED_OFF in tools["ask_user"](_WHICH, ctx)
    elif before == "no-question-left":
        ctx.state[ORCHESTRATOR_CALLS_KEY] = {"ask_user": 2}
    elif before == "read-earlier":
        read = SearchReading(text="life", status="definite", spec_id=SPEC_LIFE)
        ctx.state[ORCHESTRATOR_PRIOR_LEDGER_KEY] = {"readings": [read.model_dump(mode="json")]}
    if before != "asking":
        ctx.state.pop(ORCHESTRATOR_PENDING_KEY, None)

    found = await tools["fetch"](SPEC_LIFE, ctx)

    assert (found.get("code") == HarnessCode.CHOICE_IS_THE_USERS.value) is refused
    if refused:
        assert [c["spec_id"] for c in found["candidates"]] == [SPEC_LIFE, _MENU_OTHER]
        assert ctx.state.get(ORCHESTRATOR_CALLS_KEY, {}).get("fetch") is None


async def test_fetch_of_a_nearest_series_adds_a_settled_reading_for_it():
    """A `no_data` part's nearest real series is fetched as a candidate is:
    its block is stored, so the fetch adds a `chosen` reading the planner
    may pin with no second search. The stored block is marked for a scope
    read, since Search states no scope choices on a nearest series."""
    nearest = {"relation": "nearest", **_LIFE_CANDIDATE}
    part = {
        "status": "no_data",
        "question": "net flows",
        "refusal": {"code": "no_observations", "detail": "none held"},
        "alternatives": [nearest],
    }
    digest = _digest_of(part)
    tools, ctx = _tools(_resolver(digest))
    await tools["search"](ctx, [{"variable": "net flows"}])

    await tools["fetch"](SPEC_LIFE, ctx)

    readings = [SearchReading.model_validate(r) for r in ctx.state["orchestrator:searches"]]
    assert [(r.status, r.spec_id, r.text) for r in readings] == [
        ("no_data", None, "net flows"),
        ("chosen", SPEC_LIFE, "net flows"),
    ]
    assert ctx.state["orchestrator:specs"][SPEC_LIFE] == {
        **digest["part_digests"][0]["candidate_blocks"][SPEC_LIFE],
        SCOPE_UNREAD_BLOCK_KEY: True,
    }


async def test_fetch_of_a_chosen_candidate_adds_a_reading_for_it():
    asked = [{"variable": "education aid"}, {"variable": "aid to Atlantis"}]
    asked.append({"variable": "health spending", "separate": True})
    tools, ctx = _tools(_resolver(_digest_of(*_recorded_answer(), request_parts=asked)))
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


CLIMATE_TOTAL = "spec_8380f22015251b410d800a2774893073"
WEAK = "retrieval_score_weak"


async def test_a_weak_score_stays_out_of_the_model_view_and_marks_no_loose_match():
    """A search for "climate finance" offering three SDG worldwide series as candidates
    under `retrieval_score_weak`."""
    part = {
        "status": "candidates",
        "question": "climate finance",
        "warnings": [
            {"code": "place_scope_defaulted", "severity": "info", "detail": "worldwide"},
            {"code": WEAK, "severity": "info", "detail": "a weak match"},
        ],
        "candidates": [
            {"dataset": _dataset(spec_id), "sentence": sentence}
            for spec_id, sentence in (
                (CLIMATE_TOTAL, "Climate-related support, worldwide."),
                ("spec_" + "8" * 32, "Climate mitigation support, worldwide."),
                ("spec_" + "9" * 32, "Climate adaptation support, worldwide."),
            )
        ],
    }
    tools, ctx = _tools(_resolver(_digest_of(part)))

    found = await tools["search"](ctx, [{"variable": "climate finance"}])
    await tools["fetch"](CLIMATE_TOTAL, ctx)

    shown = [warning["code"] for part in found["parts"] for warning in part["warnings"]]
    stored = [
        warning["code"]
        for reading in ctx.state["orchestrator:searches"]
        for warning in reading["warnings"]
    ]
    assert "place_scope_defaulted" in shown
    assert WEAK not in shown
    assert WEAK in stored
    specs = ctx.state["orchestrator:specs"]
    assert loose_match_notes(ctx.state["orchestrator:searches"], specs=specs, plans=[]) == []


# A dataset no search of the turn named.
_SPEC_OTHER = "spec_" + "e" * 32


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
async def test_fetch_reads_a_family_and_a_single_indicator_as_stored(
    stored: dict[str, Any], earlier: dict[str, Any]
):
    """A family's fetch sends no reading, so get_data reads the dataset as stored, one
    series per indicator, whichever turn's block names it."""
    executor = FakeExecutor()
    tools, ctx = _tools(executor=executor)
    ctx.state.update(stored)
    current_earlier_blocks.set(lambda: earlier.get)
    _copying(**{_SPEC_OTHER: US_TOTAL_DEFINITION})
    copy_, _ = over_window(US_TOTAL_DEFINITION, (2015, 2020))

    aid = await tools["fetch"](SPEC_AID, ctx)
    life = await tools["fetch"](SPEC_LIFE, ctx)
    unknown = await tools["fetch"](
        _SPEC_OTHER,
        ctx,
        edit=_edit({"window": {"kind": "range", "start_year": 2015, "end_year": 2020}}),
    )

    # A window reads the dataset's copy over it, as stored.
    assert [args for tool, args in executor.calls if tool == "get_data"] == [
        {"spec_id": SPEC_AID},
        {"spec_id": SPEC_LIFE},
        {"spec_id": copy_},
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
                "spec_id": _SPEC_OTHER,
                "edit": {"set": {"window": {"kind": "range", "from": 2015, "to": 2020}}},
            },
            "part": _SPEC_OTHER,
            "years_asked": True,
        }
    }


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
    """An executor whose data-mcp calls go to `surface`, as `McpExecutor`'s do."""

    def __init__(self, surface: Any) -> None:
        super().__init__()
        self.surface = surface

    async def __call__(self, *, tool: str, args: dict[str, Any], on_progress: Any = None):
        if tool in ("get_data", VERSION_TYPES_TOOL):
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
    served = await budgets.served_pairs(
        SurfaceExecutor(surface),
        KindAsk(
            VERSION_TYPES_TOOL,
            {"frame_ref": {"spec_id": SPEC_LIFE, "content_version": "cv_" + "1" * 32}},
        ),
    )

    assert served is None


async def test_the_kind_read_of_a_frame_fetched_over_a_window_reads_its_copy_as_stored():
    """A frame a fetch over a window registered keeps that fetch's arguments, its edit
    included. `get_data` reads datasets as stored, so the frame's kinds read reads the
    dataset's copy over the window, as the fetch did."""
    _copying(**{_SPEC_OTHER: US_TOTAL_DEFINITION})
    copy_, _ = over_window(US_TOTAL_DEFINITION, (2015, 2020))
    executor = FakeExecutor()
    window = {"kind": "range", "from": 2015, "to": 2020}
    frame = {
        "ref": REF,
        "view": VIEW,
        "fetch_args": {"spec_id": _SPEC_OTHER, "edit": {"set": {"window": window}}},
    }

    await budgets.served_pairs(executor, budgets._fetched_again(frame))

    assert [args for tool, args in executor.calls if tool == "get_data"] == [
        {"spec_id": copy_, "place_types": True}
    ]


# dfo-apis' stored definition of each dataset `_role_open_block` holds a block of.
_DEFINITIONS: dict[str, dict[str, Any]] = {}


@pytest.fixture(autouse=True)
def _definitions_on_record(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fetch reads the definitions in `_DEFINITIONS`, and route 6's of any other
    dataset, which a test's `/v2` routes serve where it installs them and none
    otherwise."""
    _DEFINITIONS.clear()
    on_route_6 = fetch_.read_dataset_definition

    async def read(dataset_id: str) -> dict[str, Any] | None:
        definition = _DEFINITIONS.get(dataset_id)
        if definition is None:
            return await on_route_6(dataset_id)
        return copy.deepcopy(definition)

    monkeypatch.setattr(fetch_, "read_dataset_definition", read)


def _role_open_block(
    spec_id: str, *, held_back: Sequence[Mapping[str, Any]] = (), **identity: Any
) -> dict[str, Any]:
    """The recorded education-aid part under `spec_id` as the block a search holds, its
    coverage stating the runs `held_back` names, with dfo-apis storing the recorded
    definition for it with its identity members replaced (`stored_definition`)."""
    block = copy.deepcopy(ROLE_OPEN_SPEC)
    block["spec_id"] = spec_id
    block["definition"]["identity"].update(identity)
    _DEFINITIONS[spec_id] = stored_definition(block)
    part = described(block)
    if held_back:
        runs = [
            {key: value for key, value in run.items() if key != "kind"}
            | {"partial": run["kind"] == "partial"}
            for run in held_back
        ]
        part["coverage"] = {**part.get("coverage", {}), "held_back_runs": runs}
    return spec_block_view(part)


def _copying(**held: Mapping[str, Any]) -> _UnitSearch:
    """dfo-apis' routes holding each dataset `held` names, by id, with its definition
    (`_DEFINITIONS` holds the definition of each `_role_open_block`), so route 5
    copies it over a window a fetch asks for (`harness.pipeline.window_copy`)."""
    search = _UnitSearch()
    for dataset_id, definition in held.items():
        search.hold(oda_dataset(dataset_id, definition))
    return search


def _read_windows(search: _UnitSearch, executor: FakeExecutor) -> list[dict[str, Any]]:
    """The window each `get_data` call reads over, as a `get_data` scope states a
    window (`requested_window`): the window of the definition `search` stores for the
    dataset it reads, a copy over a window included."""
    return [
        requested_window(search.definition(args["spec_id"]).get("window")) or {}
        for tool, args in executor.calls
        if tool == "get_data"
    ]


GHANA = {"entities": {"destination": ["country/GHA"]}}
WINDOW_2023 = {"kind": "range", "start_year": 2023, "end_year": 2023}


@pytest.mark.parametrize(
    ("second", "scope", "calls"),
    [
        # The identities differ only in the window the edit sets.
        ({"requested_window": {"kind": "latest"}}, {"window": WINDOW_2023}, 1),
        # The identities differ in the places no edit sets.
        (GHANA, {"window": WINDOW_2023}, 2),
        # The edit sets the role whose places the identities differ in.
        (GHANA, {"entities": {"recipient": ["dcid:country/KEN"]}}, 1),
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
    _copying(**{spec_id: _DEFINITIONS[spec_id] for spec_id in (SPEC_AID, SPEC_LIFE)})

    first = await tools["fetch"](SPEC_AID, ctx, edit=_edit(scope))
    again = await tools["fetch"](SPEC_LIFE, ctx, edit=_edit(scope))

    assert len([tool for tool, _ in executor.calls if tool == "get_data"]) == calls
    assert again["frames"] == first["frames"]
    assert again.get("same_data_as") == (SPEC_AID if calls == 1 else None)


# A definition holding the recipient open, as route 6 stores it.
_RECIPIENT_OPEN = {"roles": {"provider": ["country/USA"]}, "open_roles": ["recipient"]}


@pytest.mark.parametrize(
    ("edit", "definition", "posted"),
    [
        pytest.param(
            {"clear": ["roles.origin"]},
            _RECIPIENT_OPEN,
            {"clear": ["roles.provider"]},
            id="clear-keyed-as-set",
        ),
        pytest.param(
            {"set": {"roles": {"destination": ["country/GHA"]}}},
            _RECIPIENT_OPEN,
            {"set": {"roles": {"recipient": ["country/GHA"]}}, "clear": ["open_roles.recipient"]},
            id="bound-role-leaves-open-roles",
        ),
        pytest.param(
            {"set": {"roles": {"recipient": ["country/GHA"]}, "open_roles": ["origin"]}},
            _RECIPIENT_OPEN,
            {"set": {"roles": {"recipient": ["country/GHA"]}, "open_roles": ["provider"]}},
            id="stated-open-roles-take-no-clear",
        ),
        pytest.param(
            {"set": {"roles": {"recipient": ["country/GHA"]}}},
            None,
            {"set": {"roles": {"recipient": ["country/GHA"]}}, "clear": ["open_roles.recipient"]},
            id="definition-unread",
        ),
        pytest.param(
            {"set": {"roles": {"provider": ["country/FRA"]}}},
            _RECIPIENT_OPEN,
            {"set": {"roles": {"provider": ["country/FRA"]}}},
            id="role-not-open",
        ),
    ],
)
def test_a_fetch_edit_is_posted_as_route_5_reads_it(
    edit: dict[str, Any], definition: dict[str, Any] | None, posted: dict[str, Any]
) -> None:
    """A fetch's edit keys every role it sets, lists open or clears by the definition's
    noun, and clears from `open_roles` a role it binds that the dataset holds open, or
    may (its definition unread), unless it states the open roles itself, which route 5
    refuses beside a clear of one."""
    stated = fetch_._edit_arg(fetch_.FetchEdit.model_validate(edit), definition)

    assert stated == posted


def _v2_block(spec_id: str) -> dict[str, Any]:
    """The recorded route 4 part answering health aid, as the block a search holds,
    under the dataset id `spec_id`."""
    answer = json.loads(
        (
            Path(__file__).parents[1]
            / "fixtures/answers_v2/answer-definite-fetch.exchanges_0_response_json.json"
        ).read_text()
    )
    (part,) = answer["parts"]
    part = {**part, "dataset": {**part["dataset"], "id": spec_id}}
    return spec_block_view(part)


def _v2_definitions(
    monkeypatch: pytest.MonkeyPatch, windows: Mapping[str, Mapping[str, Any]]
) -> None:
    """dfo-apis' stored definition of each dataset in `windows`: one health-aid
    definition with that dataset's window."""

    async def read(dataset_id: str) -> dict[str, Any] | None:
        return identity_v2.made(
            roles={"recipient": ["country/KEN"]}, open_roles=[], window=dict(windows[dataset_id])
        )

    monkeypatch.setattr(fetch_, "read_dataset_definition", read)


async def test_a_v2_fetch_with_no_window_reads_the_stored_dataset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fetch of a route 4 part with no window of its own sends no scope, so get_data
    reads the dataset as stored, over the window dfo-apis stores for it."""
    executor = FakeExecutor()
    tools, ctx = _tools(executor=executor)
    ctx.state["orchestrator:specs"] = {SPEC_AID: _v2_block(SPEC_AID)}
    _v2_definitions(
        monkeypatch,
        {SPEC_AID: {"kind": "range", "from": 2015, "to": 2022, "include": ["projected"]}},
    )

    await tools["fetch"](SPEC_AID, ctx)

    (sent,) = [args for tool, args in executor.calls if tool == "get_data"]
    assert sent == {"spec_id": SPEC_AID}


async def test_two_v2_datasets_whose_definitions_differ_in_the_scoped_window_fetch_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two route 4 datasets whose stored definitions differ only in the window a
    fetch's scope replaces retrieve the same data: the second is answered by the first."""
    executor = FakeExecutor()
    tools, ctx = _tools(executor=executor)
    ctx.state["orchestrator:specs"] = {
        SPEC_AID: _v2_block(SPEC_AID),
        SPEC_LIFE: _v2_block(SPEC_LIFE),
    }
    _v2_definitions(monkeypatch, {SPEC_AID: {"kind": "latest"}, SPEC_LIFE: {"kind": "all"}})
    _copying(
        **{
            spec_id: {**US_TOTAL_DEFINITION, "window": window}
            for spec_id, window in ((SPEC_AID, {"kind": "latest"}), (SPEC_LIFE, {"kind": "all"}))
        }
    )

    first = await tools["fetch"](SPEC_AID, ctx, edit=_edit({"window": WINDOW_2023}))
    again = await tools["fetch"](SPEC_LIFE, ctx, edit=_edit({"window": WINDOW_2023}))

    assert len([tool for tool, _ in executor.calls if tool == "get_data"]) == 1
    assert again["frames"] == first["frames"]
    assert again["same_data_as"] == SPEC_AID


_WINDOW_TO_2025 = {"kind": "range", "start_year": 2023, "end_year": 2025}
_CRS_2025 = {"kind": "partial", "source": "dfo/crs", "start_year": 2025, "end_year": 2025}
_IDS_2026 = {"kind": "projected", "source": "dfo/ids", "start_year": 2026, "end_year": 2030}


def _held_block(*held_back: dict[str, Any], **identity: Any) -> dict[str, Any]:
    """The education-aid block under `SPEC_AID`, its coverage stating `held_back`."""
    return _role_open_block(SPEC_AID, held_back=held_back, **identity)


@pytest.mark.parametrize(
    ("searched", "scope", "named_years", "projection", "sent_window"),
    [
        pytest.param(
            {"kind": "latest"},
            {"window": {**_WINDOW_TO_2025, "include": ["partial"]}},
            (),
            False,
            _WINDOW_TO_2025,
            id="a-model-window-opting-in-unnamed",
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
            {"kind": "latest"},
            {"window": {"kind": "latest", "include": ["projected"]}},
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
    """On the fetch path, the window serving 2025 came from the model's own edit,
    and the user's words do not name the year, so the fetch reads the window
    without that class and says so. A window that is
    not a range with both ends keeps no `include`, licensed or not."""
    executor = FakeExecutor()
    tools, ctx = _tools(executor=executor)
    ctx.state["orchestrator:specs"] = {
        SPEC_AID: _held_block({**_CRS_2025, "served": True}, _IDS_2026, requested_window=searched)
    }
    search = _copying(**{SPEC_AID: _DEFINITIONS[SPEC_AID]})
    words = "How much health aid went to Africa?"
    ctx.state[STATED_SCOPE_STATE_KEY] = StatedScopeRecord(
        words=words,
        readings={words: TextReading(named_years=named_years, projection=projection)},
    ).model_dump(mode="json")
    token = current_user_message.set(words)
    try:
        found = await tools["fetch"](SPEC_AID, ctx, edit=_edit(scope))
    finally:
        current_user_message.reset(token)

    # The window, with the classes kept, is the window of the copy `get_data` reads.
    assert _read_windows(search, executor) == [sent_window]
    ((_, sent),) = [call for call in executor.calls if call[0] == "get_data"]
    assert as_asked(search, sent["spec_id"]) == SPEC_AID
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
    or the projections they ask for in a window the model writes. A licensed class stays where the block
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
    search = _copying(**{SPEC_AID: _DEFINITIONS[SPEC_AID]})
    token = current_user_message.set(words)
    try:
        found = await tools["fetch"](SPEC_AID, ctx, edit=_edit({"window": window}))
    finally:
        current_user_message.reset(token)

    expected = {key: value for key, value in window.items() if key != "include"}
    assert _read_windows(search, executor) == [{**expected, "include": kept} if kept else expected]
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
    search = _copying(**{SPEC_AID: {**US_TOTAL_DEFINITION, "window": {"kind": "latest"}}})
    if on_record:
        ctx.state["orchestrator:specs"] = {
            SPEC_AID: _held_block(_CRS_2025, _IDS_2026, requested_window={"kind": "latest"})
        }
    token = current_user_message.set("Kenya ODA 2015 to 2025")
    try:
        found = await tools["fetch"](SPEC_AID, ctx, edit=_edit({"window": _BOTH_TO_2027}))
    finally:
        current_user_message.reset(token)

    assert _read_windows(search, executor) == [
        {"kind": "range", "start_year": 2023, "end_year": 2027}
    ]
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
    ctx.state["orchestrator:specs"] = {
        spec_id: _role_open_block(
            spec_id, held_back=(_CRS_2025, _IDS_2026), requested_window={"kind": "latest"}
        )
        for spec_id in (SPEC_AID, SPEC_LIFE)
    }
    search = _copying(**{spec_id: _DEFINITIONS[spec_id] for spec_id in (SPEC_AID, SPEC_LIFE)})
    found = []
    for (words, _), spec_id in zip(readings.items(), (SPEC_AID, SPEC_LIFE), strict=True):
        token = current_user_message.set(words)
        try:
            found.append(await tools["fetch"](spec_id, ctx, edit=_edit({"window": _BOTH_TO_2027})))
        finally:
            current_user_message.reset(token)

    # Turn 2 asks for the same data over the same window, so turn 1's read
    # answers it, where a window without `include` would be read again.
    assert _read_windows(search, executor) == [_BOTH_TO_2027]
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
    search = _copying(**{SPEC_AID: _DEFINITIONS[SPEC_AID]})
    token = current_user_message.set("Kenya debt service 2023 to 2027 with projections")
    try:
        found = await tools["fetch"](SPEC_AID, ctx, edit=_edit({"window": _BOTH_TO_2027}))
        with pytest.raises(ValueError):
            await read_stated_scope(ctx.state, reader)
    finally:
        current_user_message.reset(token)

    assert _read_windows(search, executor) == [
        {"kind": "range", "start_year": 2023, "end_year": 2027}
    ]
    assert "window_note" in found


async def test_fetch_of_a_dataset_with_no_definition_on_record_reads_with_no_window() -> None:
    executor = FakeExecutor()
    tools, ctx = _tools(executor=executor)
    ctx.state["orchestrator:specs"] = {SPEC_AID: _role_open_block(SPEC_AID)}
    del _DEFINITIONS[SPEC_AID]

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
    search = _copying(**{SPEC_AID: _DEFINITIONS[SPEC_AID]})
    token = current_user_message.set("Kenya debt service 2023 to 2027 with projections")
    try:
        found = [await tools["fetch"](SPEC_AID, ctx, edit=_edit({"window": w})) for w in windows]
        refusal = await read_stated_scope(ctx.state, reader)
    finally:
        current_user_message.reset(token)

    assert len(reads) == 2
    assert _read_windows(search, executor) == [
        {k: v for k, v in w.items() if k != "include"} for w in windows
    ]
    assert all("window_note" in result for result in found)
    assert refusal is not None
    assert refusal["code"] == ProblemCode.STATED_SCOPE_UNAVAILABLE.value
    assert ctx.state[LICENCE_STATE_KEY] == held


async def test_fetch_of_one_spec_with_other_arguments_retrieves_again():
    executor = FakeExecutor()
    tools, ctx = _tools(executor=executor)
    search = _copying(**{SPEC_LIFE: US_TOTAL_DEFINITION})

    await tools["fetch"](SPEC_LIFE, ctx)
    again = await tools["fetch"](SPEC_LIFE, ctx)
    await tools["fetch"](SPEC_LIFE, ctx, edit=_edit({"window": WINDOW_2023}))
    await tools["fetch"]("spec_other", ctx)

    # The window reads SPEC_LIFE's copy over 2023.
    assert _fetched_ids(executor, search) == [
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


async def test_fetch_gives_the_note_on_a_breakdown_with_one_group_each_time():
    note = "The code system has codes below it, and this data has no amounts on them."

    class Noted(FakeExecutor):
        async def __call__(self, *, tool: str, args: dict[str, Any], **kwargs: Any) -> Any:
            if tool != "get_data":
                return await super().__call__(tool=tool, args=args, **kwargs)
            self.calls.append((tool, args))
            return {
                "outcome": "ok",
                "frame_refs": [REF],
                "summary": "9 observations",
                "breakdown_note": note,
            }

    executor = Noted()
    tools, ctx = _tools(executor=executor)
    breakdown = {"code_system": "crsPurpose", "level": 3}

    found = [await tools["fetch"](SPEC_AID, ctx, breakdown=breakdown) for _ in range(2)]

    assert [result["breakdown_note"] for result in found] == [note, note]
    assert found[1]["same_data_as"] == SPEC_AID
    assert len([tool for tool, _ in executor.calls if tool == "get_data"]) == 1


@pytest.mark.parametrize(
    ("stated", "sent"),
    [
        ({"stat_vars": "separate"}, {"stat_vars": "separate"}),
        ({"stat_vars": "sum"}, {"stat_vars": "sum"}),
        # A breakdown goes as stated, with no reading added.
        (
            {"breakdown": {"code_system": "crsPurpose", "level": 0}},
            {"breakdown": {"code_system": "crsPurpose", "level": 0}},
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
        in tools["plan"](
            "Kenya's aid as a share of GDP", ["Kenya's aid as a share of GDP"], [], ctx
        )["error"]
    )
    assert pending_action(ctx.state) is None


# --- make_charts ----------------------------------------------------------


async def test_make_charts_draws_several_charts_in_one_call():
    executor = FakeExecutor()
    # Two warnings a model reads, one of them with no detail, and one only the
    # harness does.
    executor.written["warnings"] = [
        *(
            {"code": code, "severity": "warn", "detail": code, "params": {}}
            for code in ("places_or_donors_overlap", "revision_unavailable")
        ),
        {"code": "members_left_out", "severity": "warn"},
    ]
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
    read = [
        {"code": "places_or_donors_overlap", "detail": "places_or_donors_overlap"},
        {"code": "members_left_out"},
    ]
    assert [chart["warnings"] for chart in drawn["charts"]] == [read, read]
    # Asked for again, the card is read back from the canvas with its warnings.
    again = await tools["make_charts"](
        [{"frame": frame, "type": "line_chart", "title": "Over time", "select_json": select}],
        ctx,
    )
    assert "already_on_canvas" in again["charts"][0]
    assert again["charts"][0]["warnings"] == read
    # The turn keeps the part it asked charts of, and the card it read back.
    asked = {"component_id": None, "reads": [SPEC_LIFE]}
    assert ctx.state["orchestrator:charted"] == [
        asked,
        {**asked, "component_id": "cmp_01j9zc3aqwm4p7q9r1sv"},
    ]


async def test_a_chart_that_is_not_drawn_keeps_the_part_it_was_asked_of() -> None:
    tools, ctx = _tools()
    await tools["fetch"](SPEC_LIFE, ctx)
    assert "orchestrator:charted" not in ctx.state

    refused = await tools["make_charts"](
        [
            {
                "frame": frame_id_for(REF),
                "type": "line_chart",
                "title": "Over time",
                "select_json": "{",
            }
        ],
        ctx,
    )

    assert "error" in refused["charts"][0]
    assert ctx.state["orchestrator:charted"] == [{"component_id": None, "reads": [SPEC_LIFE]}]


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
    # A plan's frame names no part, since its plan names its sources.
    assert executor.landed_parts[0] is None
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
    read = charts_.card_result

    def unreadable_once(series: Any, **asked: Any) -> dict[str, Any]:
        monkeypatch.setattr(charts_, "card_result", read)
        raise TypeError("'<' not supported between instances of 'NoneType' and 'int'")

    monkeypatch.setattr(charts_, "card_result", unreadable_once)
    executor = FakeExecutor()
    tools, ctx = _tools(executor=executor)
    await tools["fetch"](SPEC_LIFE, ctx)
    chart = _one_chart(frame_id_for(REF))[0]

    with caplog.at_level(logging.ERROR, logger=charts_.__name__):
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
            transport=StubTransport(graph, apis=None),
        )
    )
    frame_reads: list[object] = []

    async def frame_work(ref: object, work: object) -> None:
        frame_reads.append(ref)

    async def read_frame(ref: object, work: object) -> frame_rows.FrameUnread:
        frame_reads.append(ref)
        return frame_rows.FrameUnread(reason="failed")

    monkeypatch.setattr(charts_, "frame_work", frame_work)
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
            transport=StubTransport(graph, apis=None),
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
    monkeypatch.setattr(charts_, "read_graph_nodes", read)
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
        patch.setattr(charts_, "read_graph_nodes", read)
        patch.setattr(charts_, "frame_work", frame_work)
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


async def test_make_charts_reads_a_derived_frame_once_a_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two cards on one quotient each read its rows for a covering select and a
    drawn period, and dfo-apis serves the file once for the whole call. A
    quotient's rows carry a composed unit, which dfo-apis serves as the JCS text
    of its object, so a quotient make_charts could not decode would be refused as
    unread; read, each empty select is written as one naming every series."""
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
        result = await verbs.quotient_of(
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
    # The quotient sums each side per period, so its one series is its own stat_var.
    writes = [
        args["intent"]["select"] for tool, args in executor.calls if tool == "write_component"
    ]
    assert writes == [{"stat_var": series}] * 2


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
    and the harness cannot read (`harness.studio.clients.summaries.withheld_card`)."""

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
    """Serves `scoped_ref` for a read of a dataset other than `SPEC_LIFE`, such as its
    copy over a window, as a narrower retrieval states its own frame."""

    def __init__(self, scoped_ref: dict[str, Any]) -> None:
        super().__init__()
        self.scoped_ref = scoped_ref

    async def __call__(self, *, tool: str, args: dict[str, Any], on_progress: Any = None):
        if tool == "get_data" and args["spec_id"] != SPEC_LIFE:
            self.calls.append((tool, args))
            return {"outcome": "ok", "frame_refs": [self.scoped_ref], "summary": "8 observations"}
        return await super().__call__(tool=tool, args=args, on_progress=on_progress)


REF_NARROW = {"spec_id": SPEC_LIFE, "content_version": "cv_2"}


async def _fetched(tools: dict[str, Any], ctx: Any, executor: FakeExecutor, ref: dict) -> None:
    """A fetch over another window, whose `get_data` of the copy over it states `ref`."""
    _copying(**{SPEC_LIFE: US_TOTAL_DEFINITION})
    window = {"kind": "range", "start_year": 2015, "end_year": 2020}
    await tools["fetch"](SPEC_LIFE, ctx, edit=_edit({"window": window}))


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
        """The write `args` refused with `refusal`, as `harness.studio.clients.executor`
        reads it."""
        self.calls.append(("write_component", args))
        self.refusals.append(refusal)
        result = presentation_mcp_tools._refusal_result(refusal, tool="write_component")
        return presentation_refusal_outcome(
            result.structured_content, result.meta, fallback_text=""
        )

    async def __call__(self, *, tool: str, args: dict[str, Any], on_progress: Any = None):
        if tool == "write_component" and (refusal := self.platform_refusal(args["intent"])):
            return self.refuse(args, refusal)
        if tool == VERSION_TYPES_TOOL:
            # A kinds read of the frame's own version, registered with its types.
            self.calls.append((tool, args))
            return {
                "outcome": "ok",
                "frame_refs": [KINDS_STORE_REF],
                "store_refs": [KINDS_STORE_REF],
            }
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


async def _draw_ten(
    monkeypatch: pytest.MonkeyPatch,
    cap: int = 2,
    *,
    values: dict[str, dict[str, float]] = TEN_PROVIDERS,
    **chart: Any,
) -> tuple[BarPlatform, OrchestratorCall]:
    """Draw `values` as one bar chart under a series cap of `cap`."""
    admit(monkeypatch, dataclasses.replace(LIMITS, series_per_component=cap))
    monkeypatch.setattr(frame_rows, "get_frame_store", lambda: RowFrames(values))
    executor = BarPlatform(values)
    tools, ctx = _tools(executor=executor)
    await tools["fetch"](SPEC_LIFE, ctx)
    await tools["make_charts"]([_wide_chart(type="bar_chart", **chart)], ctx)
    return executor, ctx


@pytest.mark.parametrize("cap", [2, 24], ids=["cut", "uncut"])
async def test_the_state_names_the_cards_make_charts_cut(
    monkeypatch: pytest.MonkeyPatch, cap: int
) -> None:
    """A card cut to its largest members is named as cut, so its years are
    not offered. A card drawn whole is not named."""
    executor, ctx = await _draw_ten(monkeypatch, cap)

    drawn = executor.written["component_id"]
    assert charts_.card_records(ctx.state).keys() == ({drawn} if cap == 2 else set())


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
    executor, _ = await _draw_ten(monkeypatch)

    (intent,) = _intents(executor)
    assert intent["select"]["financingProvider"] == ["A", "B"]
    assert intent["window"] == {"start": "2023", "end": "2023"}
    assert intent["title"] == "Aid to Kenya (2 largest of 10 in 2023)"


@pytest.mark.parametrize(
    ("order", "members", "direction", "words"),
    [
        (None, ["FALL", "P9"], "descending", "largest, positive or negative,"),
        ("largest_first", ["P9", "P8"], "descending", "highest"),
        ("smallest_first", ["FALL", "P1"], "ascending", "lowest"),
    ],
)
async def test_make_charts_keeps_the_largest_fall_unless_the_user_asks_for_an_order(
    monkeypatch: pytest.MonkeyPatch,
    order: str | None,
    members: list[str],
    direction: str,
    words: str,
) -> None:
    """Of nine rises and one deep fall the fall is drawn, unless the user asks for the
    largest first. The title says how the bars were chosen, and the card records the order
    its user asked for."""
    values = {f"P{n}": {"2023": float(n)} for n in range(1, 10)} | {"FALL": {"2023": -50.0}}

    executor, ctx = await _draw_ten(monkeypatch, values=values, order=order)

    (intent,) = _intents(executor)
    assert intent["select"]["financingProvider"] == members
    assert intent["order"] == {"by": "value", "direction": direction}
    assert intent["title"] == f"Aid to Kenya (2 {words} of 10 in 2023)"
    (record,) = charts_.card_records(ctx.state).values()
    assert record.chosen_order == (order and direction)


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


_BARS = {"type": "bar_chart", "select_json": _ten_select(["C", "D"])}


@pytest.mark.parametrize(
    ("window", "chart", "drawn"),
    [
        pytest.param({"kind": "range", "from": 2023, "to": 2025}, _BARS, "2024", id="years"),
        pytest.param({"kind": "range", "from": 2023}, _BARS, "2024", id="open-ended"),
        pytest.param(
            {"kind": "range", "from": 2023, "to": 2025},
            {"type": "bar_chart"},
            "2023",
            id="cut",
        ),
        pytest.param({"kind": "all"}, _BARS, None, id="no-years-asked"),
        pytest.param({"kind": "range", "from": 2023, "to": 2025}, {}, None, id="table"),
        pytest.param(
            {"kind": "range", "from": 2023, "to": 2025},
            {"type": "bar_chart", "select_json": _ten_select("D")},
            None,
            id="a-bar-a-year",
        ),
    ],
)
async def test_a_bar_chart_of_one_year_names_the_years_its_data_was_read_for(
    monkeypatch: pytest.MonkeyPatch,
    window: dict[str, Any],
    chart: dict[str, Any],
    drawn: str | None,
) -> None:
    """A bar chart comparing providers draws one year. On data read for several stated
    years its entry says which it drew and which the data was read for. A chart that
    draws every year, and one of data read for no years in particular, says nothing."""
    admit(monkeypatch, dataclasses.replace(LIMITS, series_per_component=2))
    monkeypatch.setattr(frame_rows, "get_frame_store", lambda: RowFrames(TEN_PROVIDERS))
    executor = WideFrameExecutor(providers=10, view=TEN_VIEW)
    tools, ctx = _tools(executor=executor)
    ctx.state["orchestrator:specs"] = {SPEC_AID: _v2_block(SPEC_AID)}
    _v2_definitions(monkeypatch, {SPEC_AID: window})
    await tools["fetch"](SPEC_AID, ctx)

    result = await tools["make_charts"]([_wide_chart(**chart)], ctx)

    (entry,) = result["charts"]
    assert "error" not in entry
    assert entry.get("one_period") == (
        None if drawn is None else {"drawn": drawn, "read_for": ["2023", "2025"]}
    )
    assert ("read for 2023 to 2025" in entry.get("note", "")) is (drawn is not None)


@pytest.mark.parametrize("rolling", [False, True])
async def test_make_charts_draws_one_bar_chart_for_each_named_year(
    monkeypatch: pytest.MonkeyPatch, rolling: bool
) -> None:
    """`period` draws the year it names, so two bar charts of one frame show two years,
    each title stating its own, on a frame that moves with the data too."""
    bars = _wide_chart(type="bar_chart", select_json=_ten_select(["C", "D"]))
    monkeypatch.setattr(frame_rows, "get_frame_store", lambda: RowFrames(TEN_PROVIDERS))
    executor = WideFrameExecutor(providers=10, view={**TEN_VIEW, "rolling": rolling})
    tools, ctx = _tools(executor=executor)
    await tools["fetch"](SPEC_LIFE, ctx)

    result = await tools["make_charts"]([bars | {"period": "2023"}, bars | {"period": "2024"}], ctx)

    assert [intent["window"] for intent in _intents(executor)] == [
        {"start": "2023", "end": "2023"},
        {"start": "2024", "end": "2024"},
    ]
    assert [card["title"] for card in result["charts"]] == [
        "Aid to Kenya, 2023",
        "Aid to Kenya, 2024",
    ]


@pytest.mark.parametrize(
    "asked",
    [{"period": "2023", "latest_periods": 2}, {"period": "2026"}, {"period": "recent"}],
    ids=["beside-latest-periods", "outside-the-frame", "no-period"],
)
async def test_make_charts_refuses_a_period_it_cannot_draw(
    monkeypatch: pytest.MonkeyPatch, asked: dict[str, Any]
) -> None:
    """A period the frame does not hold, or one beside `latest_periods`, writes no card."""
    executor, result = await _draw_wide(
        monkeypatch, RowFrames(TEN_PROVIDERS), providers=10, view=TEN_VIEW, **asked
    )

    assert result["charts"][0]["code"] == HarnessCode.TOOL_ARGUMENTS_INVALID
    assert _writes(executor) == 0


@pytest.mark.parametrize(
    ("coverage", "held"), [(["2025", "2025"], "2025"), (["2023", "2025"], "2023 to 2025")]
)
async def test_make_charts_names_the_periods_a_frame_holds(
    monkeypatch: pytest.MonkeyPatch, coverage: list[str], held: str
) -> None:
    """The refusal of a period outside the frame states one year held as that year."""
    _, result = await _draw_wide(
        monkeypatch,
        RowFrames(TEN_PROVIDERS),
        providers=10,
        view={**TEN_VIEW, "coverage": coverage},
        period="2026",
    )

    assert f"holds {held}, " in result["charts"][0]["error"]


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
    """dfo-apis' refusal `error` at `pointer`, as `harness.studio.clients.executor` reads
    presentation-mcp's answer."""
    refusal = Refusal(
        error=error, retry=RetryMode.CORRECT_AND_RETRY, detail="refused", pointer=pointer
    )
    result = presentation_mcp_tools._refusal_result(refusal, tool="write_component")
    return presentation_refusal_outcome(result.structured_content, result.meta, fallback_text="")[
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

    with caplog.at_level(logging.WARNING, logger="harness.tools.charts"):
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
    recorder = RecordingExecutor(
        _ChangeRefused(refusal, providers=1, view=view), store=unconnected_store()
    )
    recorder.open_segment("c1", segment)
    translator = Translator(conversation=ConversationState(conversation_id="c1"), recorder=recorder)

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

    with caplog.at_level(logging.WARNING, logger="harness.tools.charts"):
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
    (`harness.cards.plan_card.populations.share_wholes`) is drawn with that whole in the card's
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


@pytest.mark.parametrize(
    ("title", "drawn"),
    [
        ("Aid to Kenya", "Aid to Kenya, without France, 2023 to 2025"),
        (
            "Aid to Kenya, without France, 2023 to 2025",
            "Aid to Kenya, without France, 2023 to 2025",
        ),
        ("A" * 110, f"{'A' * 90}, without France, 2023 to 2025"),
        (
            f"{'Disbursements ' * 8}to Kenya",
            f"{('Disbursements ' * 6).strip()}, without France, 2023 to 2025",
        ),
        (
            "Change in aid to education by donor (excluding the World Bank (IBRD) and every one of its bodies)",
            "Change in aid to education by donor, without France, 2023 to 2025",
        ),
    ],
    ids=["unsaid", "copied", "long", "cut-at-a-word", "cut-in-a-bracket"],
)
async def test_a_card_of_a_total_without_a_member_says_so_in_its_title(
    monkeypatch: pytest.MonkeyPatch, title: str, drawn: str
) -> None:
    """The frame is listed with the clause its card's title gains, the title states it
    once, whole, and the drawn card is remembered with it."""
    monkeypatch.setattr(frame_rows, "get_frame_store", lambda: RowFrames(TEN_PROVIDERS))
    executor = WideFrameExecutor(providers=10, view=TEN_VIEW)
    tools, ctx = _tools(executor=executor)
    hand_back = HandBack(executor)
    await hand_back.describe(WIDE_REF, tool="aggregate", store_ref=None, left_out="without France")
    (listed,) = hand_back.listing(ctx.state, None)["frames"]
    assert listed["title_adds"] == "without France"

    await tools["make_charts"]([_wide_chart(title=title)], ctx)

    (intent,) = _intents(executor)
    assert intent["title"] == drawn
    assert list(left_out_cards(ctx.state).values()) == ["without France"]


def test_a_title_keeps_its_subject_beside_a_long_list_of_who_is_left_out() -> None:
    """Fiscal years and a cut's words leave a long clause no room, so the title says only
    that members are left out."""
    cut = Cut(drawn=24, ranking=Ranking.LOWEST, holding=53, period="2024/2025")

    title, _, _ = charts_._card_title(
        "Health aid to Africa by recipient",
        left_out="without International Development Association",
        whole=None,
        period="2015/2016 to 2024/2025",
        cut=cut,
    )

    assert title == (
        "Health aid to Africa by recipient, some members left out, 2015/2016 to 2024/2025 "
        "(24 lowest of 53 in 2024/2025)"
    )


class _NoCalls:
    """A Studio recorder for an edit that reads everything it needs from the frame store."""

    async def __call__(self, *, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        raise AssertionError(f"the edit called {tool}({args})")


async def test_a_cut_card_of_a_total_without_a_member_says_so_once_through_studios_edits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A card cut to the two members that rank first, over a total leaving one out, names
    who is left out once: as drawn, another chart given its title, and after Studio
    changes its years, its cut and both, or lists other members with no cut."""
    admit(monkeypatch, dataclasses.replace(LIMITS, series_per_component=2, line_chart_series=2))
    store = RowFrames(TEN_PROVIDERS, wide=WIDE_REF, carried=True)
    monkeypatch.setattr(frame_rows, "get_frame_store", lambda: store)
    executor = WideFrameExecutor(providers=10, view=copy.deepcopy(TEN_VIEW))
    tools, ctx = _tools(executor=executor)
    hand_back = HandBack(executor)
    await hand_back.describe(
        WIDE_REF, tool="aggregate", store_ref=WIDE_REF, left_out="without France"
    )
    hand_back.listing(ctx.state, None)
    title = "Aid to Kenya, without France, 2023 to 2025 (2 largest of 10 in 2023)"

    await tools["make_charts"]([_wide_chart(type="line_chart")], ctx)
    # The fake platform gives every card one id, so the first card's record is read here.
    (record,) = card_records(ctx.state).values()
    await tools["make_charts"]([_wide_chart(type="bar_chart", title=title)], ctx)

    drawn, copied = _intents(executor)
    barred = "Aid to Kenya, without France (2 largest of 10 in 2023)"
    assert (drawn["title"], copied["title"]) == (title, barred)

    async def edited(change: dict[str, Any]) -> str:
        nonlocal drawn, record
        draft = {**drawn, **change} if "type" in change else change
        recreate = draft if "type" in change else None
        studio = await decide.decided_edit(
            _NoCalls(),  # ty: ignore[invalid-argument-type] -- an edit that makes no call
            component_id="cmp_1",
            stored=drawn,
            edit=decide.drafted_edit(
                drawn,
                patch=None if recreate else draft,
                recreate=recreate,
                record=record,
            ),
            drafted=draft,
            recreate=recreate is not None,
            viewed={"outcome": "ok", "view": copy.deepcopy(TEN_VIEW)},
            write_deadline_s=60.0,
            record=record,
        )
        assert isinstance(studio, decide.EditDecided), studio
        drawn, record = studio.written, studio.record
        return drawn["title"]

    # An edit of the title alone is written as drafted.
    assert [
        decide.titled_draft({"title": renamed}, record)["title"]
        for renamed in ("Aid", "Aid, 2023 to 2025", title)
    ] == [
        "Aid, without France (2 largest of 10 in 2023)",
        "Aid, without France, 2023 to 2025 (2 largest of 10 in 2023)",
        title,
    ]

    every = {"stat_var": "dcid:aid", "financingRecipient": "country/KEN"}
    two = {"select": every | {"financingProvider": ["C", "D"]}}
    lowest = {"order": {"by": "value", "direction": "ascending"}}
    said = "Aid to Kenya, without France"
    assert [
        await edited({"select": every, "window": {"start": "2023", "end": "2024"}}),
        await edited({"select": every, **lowest}),
        await edited({"type": "bar_chart", "select": every, "window": None}),
        await edited({"select": every, "title": "Aid"}),
        await edited({"select": every, "title": "Aid without France"}),
        await edited({"select": every, "title": "Aid by donor " * 9}),
        await edited(two | {"title": "Aid, 2023 to 2024"}),
        await edited(two | {"title": "Aid to Kenya, without France"}),
    ] == [
        f"{said}, 2023 to 2024 (2 largest of 10 in 2023)",
        f"{said}, 2023 to 2024 (2 smallest of 10 in 2023)",
        f"{said} (2 smallest of 10 in 2023)",
        "Aid, without France (2 smallest of 10 in 2023)",
        "Aid without France (2 smallest of 10 in 2023)",
        f"{('Aid by donor ' * 6).strip()}, without France (2 smallest of 10 in 2023)",
        "Aid, without France, 2023 to 2024",
        said,
    ]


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
    executor, _ = await _draw_ten(monkeypatch)

    (payload,) = executor.payloads
    bars = {series["id"]: series["points"] for series in payload["component"]["series"]}
    assert bars == {
        "A": [{"period": "2023", "value": 100.0}],
        "B": [{"period": "2023", "value": 90.0}],
    }
    assert payload["component"]["title"]["text"].endswith("in 2023)")


def _kind_reads(executor: FakeExecutor) -> int:
    return sum(tool == VERSION_TYPES_TOOL for tool, _ in executor.calls)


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
    """The kinds read of the frame's version fails as `failure` says, until `failure`
    is None."""

    def __init__(self, failure: str | None) -> None:
        super().__init__()
        self.failure = failure

    async def __call__(self, *, tool: str, args: dict[str, Any], on_progress: Any = None):
        if self.failure is not None and tool == VERSION_TYPES_TOOL:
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


# The edit the wide retrieval was fetched under.
_WIDE_EDIT = {"set": {"roles": {"provider": ["country/FRA"], "recipient": ["country/KEN"]}}}
# The kind read of the wide retrieval, named as the dataset its copy copies.
_WIDE_KIND_READ = {"spec_id": SPEC_AID, "place_types": True}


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
            {"fetch_args": {"spec_id": SPEC_AID, "edit": _WIDE_EDIT}},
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
    by asking its fetch again, edit included, which reads route 5's copy under the
    edit as stored. A frame a plan step registered carries
    no fetch arguments: its kinds are read from its spec alone. An analysis result,
    which no retrieval serves, is not narrowed. An entry that states no store pair, or
    one with a member missing, is read from the store by its own pair."""
    monkeypatch.setattr(frame_rows, "get_frame_store", lambda: HeldFrames(wide=WIDE_REF))
    _role_open_block(SPEC_AID)
    search = _copying(**{SPEC_AID: _DEFINITIONS[SPEC_AID]})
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

    calls = [
        {**args, "spec_id": as_asked(search, args["spec_id"])}
        for tool, args in executor.calls
        if tool == "get_data"
    ]
    if asked is None:
        assert calls == []
        assert "error" in result["charts"][0]
    else:
        assert calls == [asked]
        copied = [
            args["spec_id"] != SPEC_AID for tool, args in executor.calls if tool == "get_data"
        ]
        assert copied == ["fetch_args" in stored]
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
    """`WideFrameExecutor`, which with `refuse_kinds` refuses a kinds read for now, as a
    build still running is."""

    refuse_kinds = False

    async def __call__(self, *, tool: str, args: dict[str, Any], on_progress: Any = None):
        if self.refuse_kinds and tool == VERSION_TYPES_TOOL:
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
    again, as `/mcp` refuses it: its `get_data` refused for now, or its served frame unread for rows other reads hold or a store
    error that may pass. With no time left in the turn it is refused as the turn's spent
    time is stated. A served frame larger than the whole row budget, a store error the
    same pair meets again, a read of a dataset that has moved on, which leaves a member
    out, and a read that gives the role no kinds refuse it as a chart no ranking cuts."""
    store = _KindsServedAs(fault)
    budget = RowBudget(max_rows=_KINDS_BUDGET)
    monkeypatch.setattr(frame_rows, "row_budget", lambda: budget)
    if fault == "out-of-time":
        monkeypatch.setattr(budgets, "turn_time_left", lambda: 0.0)
        monkeypatch.setattr(charts_, "turn_time_left", lambda: 0.0)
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
async def test_a_chart_over_its_cap_offers_a_cut_within_the_turns_time(
    monkeypatch: pytest.MonkeyPatch,
    providers: int,
    listed: bool,
    left_s: float | None,
    outcome: str,
) -> None:
    """A table under its cap is drawn. One listing more members of a typed role than it
    draws is refused with the offer to leave the list out, since a dataset frame's
    members' kinds can be read, and with no time left in the turn it is refused as the
    turn's spent time is stated."""
    held = HeldFrames(providers=providers)
    monkeypatch.setattr(frame_rows, "get_frame_store", lambda: held)
    monkeypatch.setattr(budgets, "turn_time_left", lambda: left_s)
    monkeypatch.setattr(charts_, "turn_time_left", lambda: left_s)
    executor = WideFrameExecutor(providers=providers, view=copy.deepcopy(WIDE_VIEW))
    frame = {"ref": WIDE_REF, "view": executor.view, "store_ref": WIDE_STORE_REF}
    state = {ORCHESTRATOR_FRAMES_KEY: {frame_id_for(WIDE_REF): frame}}
    chart = charts_.Chart.model_validate(_wide_chart())
    select: dict[str, Any] = {"financingRecipient": "country/KEN"}
    if listed:
        select["financingProvider"] = [f"donor/{number:02d}" for number in range(providers)]

    with frame_rows.frame_reads_once():
        decided = await charts_._decided(
            chart, charts_._chart_request(chart, select), frame, state, executor
        )

    if outcome == "drawn":
        assert isinstance(decided, ChartIntent), decided
        return
    assert isinstance(decided, ChartRefusal), decided
    if outcome == "offered":
        assert decided.cuts_without_show is True
        return
    assert decided.refusal["code"] == HarnessCode.DEADLINE_EXCEEDED


@pytest.mark.parametrize("ranking", [None, *Ranking])
async def test_make_charts_cut_title_carries_one_suffix(
    monkeypatch: pytest.MonkeyPatch, ranking: Ranking | None
) -> None:
    """A chart titled with the title of a card already cut, one drawn this turn or one the
    conversation holds with a cut by `ranking`, ends in one suffix."""
    monkeypatch.setattr(frame_rows, "get_frame_store", HeldFrames)
    held = CutTitle(
        subject="Aid to Kenya",
        clause=", 2019 to 2022",
        cut=Cut(drawn=8, ranking=ranking or Ranking.LARGEST, holding=30, period="2022"),
    )
    executor, tools, ctx = _landing_tools(WideFrameExecutor(), cut_titles=lambda: [held])
    await tools["fetch"](SPEC_LIFE, ctx)
    copied = held.text
    if ranking is None:
        drawn = await tools["make_charts"]([_wide_chart(type="line_chart")], ctx)
        copied = drawn["charts"][0]["title"]
        assert copied != held.text

    await tools["make_charts"]([_wide_chart(type="table", title=copied)], ctx)

    title = _intents(executor)[-1]["title"]
    assert title == "Aid to Kenya, 2023 to 2024 (24 largest of 30 in 2024)"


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
        self,
        component: dict[str, Any],
        *,
        plan_step: PlanStepRef | None = None,
        part: str | None = None,
    ) -> None:
        del plan_step, part
        land_component(self.state, component, intent=_intents(self.executor)[-1])


def _landing_tools(
    executor: FakeExecutor, **callables: Any
) -> tuple[Landing, dict[str, Any], SimpleNamespace]:
    """The tools over `executor`, its cards landing on one conversation's
    canvas, which the tools read through the Studio interfaces."""
    state = ConversationState(conversation_id="c1")
    landing = Landing(executor, state)
    tools, ctx = _tools(
        executor=landing,
        canvas_series=state.canvas_series_ids,
        canvas_cards=state.canvas_cards,
        remove_cards=_remove_callable(state),
        **callables,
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
    # The turn keeps the card's id and the record of its cut, none of its points.
    assert [set(card) for card in ctx.state["orchestrator:drawn_cards"]["drawn"].values()] == [
        {"component_id", "revision", "record"}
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
    applied = apply_operations(
        state.components, state.composition, [AddOp(op=MutationOp.ADD, component_id="cmp_01")]
    )
    assert isinstance(applied, tuple)
    state.composition = next_manifest(state.composition, applied[0], actor=CompositionActor.USER)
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
    record_revision(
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
    ("type_", "select", "named", "order"),
    [
        ("table", _LISTED, "largest_first", {"by": "value", "direction": "descending"}),
        ("line_chart", _LISTED, "smallest_first", {"by": "value", "direction": "ascending"}),
        ("bar_chart", _LISTED, "largest_first", {"by": "value", "direction": "descending"}),
        # A stat card draws one value, and its intent takes no order.
        (
            "stat_card",
            {"financingRecipient": "country/KEN", "financingProvider": "donor/00"},
            "largest_first",
            None,
        ),
    ],
)
async def test_make_charts_orders_by_value_without_reading_the_frame(
    monkeypatch: pytest.MonkeyPatch,
    type_: str,
    select: dict[str, Any],
    named: str,
    order: dict[str, str] | None,
) -> None:
    """A chart naming an `order` is written with the select as the model listed it and an
    `order` in that direction with no period, which the platform ranks at, and
    reads no frame to rank it."""
    store = CountedFrames(providers=5, carried=True)

    executor, _ = await _draw_wide(
        monkeypatch,
        store,
        providers=5,
        type=type_,
        order=named,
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

    member_cells = charts_._member_cells

    async def reading_kinds(*args: Any) -> Any:
        kind_reads.append(args[1])
        return await member_cells(*args)

    monkeypatch.setattr(frame_rows, "derived_file", derived)
    monkeypatch.setattr(frame_rows, "get_frame_store", lambda: HeldFrames(providers=20))
    monkeypatch.setattr(charts_, "_member_cells", reading_kinds)
    executor = WideFrameExecutor(providers=20, view=copy.deepcopy(WIDE_VIEW))
    chart = charts_.Chart.model_validate(
        _wide_chart(type="line_chart") | {"frame": frame_id_for(_DERIVED_REF)}
    )
    frame_id = frame_id_for(_DERIVED_REF)
    state = {
        ORCHESTRATOR_FRAMES_KEY: {frame_id: {"ref": _DERIVED_REF, "view": copy.deepcopy(WIDE_VIEW)}}
    }
    frame = state[ORCHESTRATOR_FRAMES_KEY][frame_id]
    request = charts_._chart_request(chart, {"financingRecipient": "country/KEN"})

    with frame_rows.frame_reads_once():
        plan = await charts_._decided(chart, request, frame, state, executor)

    assert len(reads) == 1
    get_data = [args for tool, args in executor.calls if tool == "get_data"]
    assert (kind_reads, get_data) == ([], [])
    if not carried:
        assert isinstance(plan, ChartRefusal), plan
        return
    assert isinstance(plan, ChartIntent), plan
    assert plan.cut is not None
    assert plan.cut.other_kinds == (1 if computed else 0)
    assert plan.select.get("financingProvider") == [
        f"donor/{number:02d}" for number in range(19, 11, -1)
    ]


_RANKED_REF = {"spec_id": "spec_" + "e" * 32, "content_version": "cv_" + "e" * 32}


@pytest.mark.parametrize(
    ("providers", "titles"),
    [
        pytest.param(
            53,
            (
                "Change (24 lowest of 53 in 2024)",
                "Change (24 of 53 in 2024, ranked by another measure)",
                "Change (24 highest of 53 in 2024)",
            ),
            id="over-the-cap",
        ),
        pytest.param(10, ("Change, 2024",) * 3, id="under-the-cap"),
    ],
)
async def test_charts_of_a_ranked_frame_keep_and_order_its_members_by_the_ranking(
    monkeypatch: pytest.MonkeyPatch, providers: int, titles: tuple[str, str, str]
) -> None:
    """A plan ranks providers by the change of their aid, lowest first, and joins the
    percent change beside it. Provider 00 fell the most and has the highest percent
    change. A chart of either value keeps the members the ranking puts first and draws them
    lowest first; the one of the other value says another measure ranked them. A chart asked
    for largest first keeps the highest, and only its card records an order its user chose.
    A title copied from a cut card loses its cut."""
    members = [f"donor/{number:02d}" for number in range(providers)]
    change = {member: float(number - 15) for number, member in enumerate(members)}
    percent = {member: float(20 - number) for number, member in enumerate(members)}
    served = _runner_file(
        [
            {
                "stat_var": "dcid:aid",
                "financingProvider": member,
                "financingProvider_party_kind": "party",
                "time_period": "2024",
                "value": values[member],
                "unit": unit,
            }
            for unit, values in (("USDollar", change), ("Percent", percent))
            for member in members
        ]
    )
    plan = PlanRanking(
        column="provider",
        direction="ascending",
        ranked_column="provider",
        ranked_frame=FrameRef(**_RANKED_REF),
    )

    async def derived(_: FrameRef) -> DerivedFile:
        return served

    async def ranking(ref: FrameRef) -> PlanRanking:
        assert ref == FrameRef(**_DERIVED_REF)
        return plan

    store = RowFrames(
        {member: {"2024": value} for member, value in change.items()}, wide=_RANKED_REF
    )
    monkeypatch.setattr(frame_rows, "derived_file", derived)
    monkeypatch.setattr(frame_rows, "plan_ranking", ranking)
    monkeypatch.setattr(frame_rows, "get_frame_store", lambda: store)
    view = {
        "dimensions": [
            {"name": "stat_var", "values": ["dcid:aid"], "plural": False, "total_count": 1},
            {
                "name": "financingProvider",
                "values": members,
                "plural": True,
                "total_count": providers,
            },
            {"name": "unit", "values": ["USDollar", "Percent"], "plural": True, "total_count": 2},
        ],
        "period_grain": "year",
        "coverage": ["2024", "2024"],
    }
    executor = FakeExecutor()
    tools, ctx = _tools(executor=executor)
    register_frames(ctx.state, [(_DERIVED_REF, view, None)])
    chart = {"frame": frame_id_for(_DERIVED_REF), "type": "bar_chart", "title": "Change"}
    cut = providers > 24
    asked = [
        {"select_json": json.dumps({"unit": "USDollar"})},
        {
            "select_json": json.dumps({"unit": "Percent"}),
            "title": titles[0] if cut else "Change",
        },
        {"select_json": json.dumps({"unit": "USDollar"}), "order": "largest_first"},
    ]

    result = await tools["make_charts"]([chart | one for one in asked], ctx)

    lowest, other, largest = intents = _intents(executor)
    assert [intent["title"] for intent in intents] == list(titles), result
    directions = [intent["order"]["direction"] for intent in intents]
    assert directions == ["ascending", "ascending", "descending"]
    records = [
        CardRecord.from_json(card.get("record"))
        for card in ctx.state["orchestrator:drawn_cards"]["drawn"].values()
    ]
    assert [record.chosen_order for record in records] == [None, None, "descending"]
    stated = [record.title for record in records if record.title is not None]
    assert [title.text for title in stated] == (list(titles) if cut else [])
    assert {title.subject for title in stated} == ({"Change"} if cut else set())
    if not cut:
        return
    assert lowest["select"]["financingProvider"] == members[:24]
    assert other["select"]["financingProvider"] == members[:24]
    assert largest["select"]["financingProvider"] == members[:28:-1]
    notes = [one["note"] for one in result["charts"]]
    assert "24 lowest" in notes[0]
    assert "ranks another value than this card shows, lowest first" in notes[1]
    assert "24 highest" in notes[2]


@pytest.mark.parametrize(
    ("ref", "stored", "carried", "offered"),
    [
        (WIDE_REF, {"store_ref": WIDE_STORE_REF}, False, True),
        (WIDE_REF, {}, False, True),
        (_DERIVED_REF, {}, False, False),
        (_DERIVED_REF, {}, True, True),
    ],
    ids=["dataset", "dataset-no-store-pair", "derived-no-kinds", "derived-kinds"],
)
async def test_every_cut_a_studio_refusal_offers_is_drawn(
    monkeypatch: pytest.MonkeyPatch,
    ref: dict[str, Any],
    stored: dict[str, Any],
    carried: bool,
    offered: bool,
) -> None:
    """A table listing thirty providers is refused `listed_over_cap`, which offers
    leaving the list out only where the chart is then cut: on a dataset frame, whose
    dataset is read again with kinds, or, with no store pair stated, whose fetch is,
    and on a derived frame whose rows carry kinds. A derived frame whose rows carry
    none is not offered it. Each offer, taken, draws the cut."""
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
    executor = WideFrameExecutor(view=copy.deepcopy(WIDE_VIEW))
    frame = {"ref": ref, "view": view, **stored}
    state = {ORCHESTRATOR_FRAMES_KEY: {frame_id_for(ref): frame}}
    chart = charts_.Chart.model_validate(_wide_chart() | {"frame": frame_id_for(ref)})
    every = [f"donor/{number:02d}" for number in range(30)]
    kenya = {"financingRecipient": "country/KEN"}

    with frame_rows.frame_reads_once():
        listed = await charts_._decided(
            chart,
            charts_._chart_request(chart, {**kenya, "financingProvider": every}),
            frame,
            state,
            executor,
        )
        unlisted = await charts_._decided(
            chart, charts_._chart_request(chart, kenya), frame, state, executor
        )

    assert isinstance(listed, ChartRefusal), listed
    assert listed.rule == "listed_over_cap"
    assert ("unbound to draw those that rank first" in listed.refusal["message"]) is offered
    assert isinstance(unlisted, ChartIntent) is offered, unlisted
    if offered:
        assert unlisted.select["financingProvider"] == every[29:5:-1]


async def test_a_cut_of_a_dataset_frame_reads_its_kinds_through_the_studio_executor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Through Studio's own executor, `McpExecutor` behind the recording wrapper, a
    table of thirty providers on a dataset frame whose rows carry no kinds reads them
    from the frame's own version with its types, and is cut to the largest 24."""
    monkeypatch.setattr(frame_rows, "get_frame_store", HeldFrames)
    studio = McpExecutor(settings=Settings())
    sent: list[dict[str, Any]] = []

    async def version_types(args: dict[str, Any], **_: Any) -> dict[str, Any]:
        sent.append(args)
        return {"outcome": "ok", "frame_refs": [KINDS_STORE_REF], "store_refs": [KINDS_STORE_REF]}

    monkeypatch.setattr(studio, "_version_types", version_types)
    executor = RecordingExecutor(studio, store=unconnected_store())
    frame_id = frame_id_for(WIDE_REF)
    view = copy.deepcopy(WIDE_VIEW)
    view["dimensions"][1]["total_count"] = 30
    frame = {"ref": WIDE_REF, "view": view, "store_ref": WIDE_STORE_REF}
    state = {ORCHESTRATOR_FRAMES_KEY: {frame_id: frame}}
    chart = charts_.Chart.model_validate(_wide_chart())
    request = charts_._chart_request(chart, {"financingRecipient": "country/KEN"})

    with frame_rows.frame_reads_once():
        plan = await charts_._decided(chart, request, frame, state, executor)

    assert sent == [{"frame_ref": dict(WIDE_STORE_REF)}]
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

    monkeypatch.setattr(read_protocol, "decide", asks_again)
    monkeypatch.setattr(charts_, "placement_facts", answer)
    chart = charts_.Chart.model_validate(
        _wide_chart(type="line_chart") | {"frame": frame_id_for(_DERIVED_REF)}
    )
    frame = {"ref": _DERIVED_REF, "view": copy.deepcopy(WIDE_VIEW)}
    request = charts_._chart_request(chart, {})

    with caplog.at_level(logging.ERROR, logger=charts_.__name__):
        decided = await charts_._decided(chart, request, frame, {}, FakeExecutor())

    assert isinstance(decided, ChartRefusal)
    assert decided.refusal["code"] == "chart_not_drawn"
    assert len(answered) == read_protocol.MOST_READS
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
    """Answers around a frame as `harness.studio.clients.executor.McpExecutor` does: a view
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
        platform = Platform()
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
    async with one_reporter_ahead(runner) as scene:
        ref, recipe = await scene.rolling()
        cards = RollingCards()
        platform = RollingPlatform(cards, ref.model_dump())
        tools, ctx = _tools(executor=platform)
        await tools["fetch"](SPEC_LIFE, ctx)
        chart = {"frame": frame_id_for(ref.model_dump()), "type": "bar_chart", "title": "Growth"}

        (refused,) = (await tools["make_charts"]([chart | {"select_json": "{}"}], ctx))["charts"]

        period = recipe["anchor"]["period"]
        every = {"reporter": list(REPORTERS)}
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
        charts_.__name__,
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
    second = tools["plan"]("Congo's GDP", ["Congo's GDP"], [], later)

    assert asked[HANDED_OFF] == "ask"
    assert HANDED_OFF not in second
    assert pending_action(ctx.state) == PendingAsk(questions=questions)
    assert "already waiting on ask" in second["error"]
    assert _stated(second) == ("hand_off_pending", "do_not_retry")


async def test_search_names_the_count_it_chose_and_the_others_by_spec_id():
    # Search's answer to "Bilateral plus imputed multilateral aid from France to
    # Kenya".
    envelope = json.loads(
        (
            Path(__file__).parents[3]
            / "data-mcp"
            / "tests"
            / "fixtures"
            / "definitions"
            / "resolve_aid_france_kenya.json"
        ).read_text()
    )
    tools, ctx = _tools(resolver=_resolver(_answer_digest_of(envelope)))

    found = await tools["search"](ctx, [{"variable": "aid"}])

    (part,) = found["parts"]
    assert part["counted_as"] == "gross disbursements"
    assert part["alternatives"] == [
        {"spec_id": "spec_c67524ce5da3bfd4d94994a76c560b28", "label": "net disbursements"}
    ]
    assert "other_prices" not in part
    assert "open_prices" not in part


SPEC_NET = "spec_" + "c" * 32
# `FAMILY_BLOCK`'s part counted as gross disbursements, offering net disbursements
# under its own dataset, as a `/v2` part's measure alternative states it.
COUNTED_BLOCK = _block_of(
    {
        **FAMILY_BLOCK[ANSWER_ENTRY_KEY],
        "names": [
            {
                "kind": "measure",
                "label": "gross disbursements",
                "node": "amount",
                "origin": "assumed",
            }
        ],
        "alternatives": [
            {
                "relation": "measure",
                "axis": "what",
                "label": "net disbursements",
                "dataset": {"id": SPEC_NET, "href": f"/v2/datasets/{SPEC_NET}"},
            }
        ],
    }
)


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
        ([_count_question("spec_" + "d" * 32)], "which no search result named this turn"),
        (
            [
                _count_question(SPEC_NET),
                {
                    "question": "In which prices?",
                    "options": [
                        {"label": "current prices", "spec_id": SPEC_AID},
                        {"label": "constant prices"},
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


async def _searched_france_kenya(
    definition_surface, envelope: dict[str, Any] = FRANCE_KENYA
) -> tuple[dict[str, Any], Any, FakeExecutor]:
    """The tools after one search for aid from France to Kenya answered by
    `envelope`, with the conversation's identities on record as
    `harness.studio` keeps them."""
    executor = FakeExecutor()
    tools = build_orchestrator_tools(
        resolver=_resolver(_answer_digest_of(envelope)),
        executor=executor,
        definition_surface=definition_surface,
    )
    by_name = {fn.__name__: fn for fn in tools}
    ctx = OrchestratorCall(state={"surface": "studio"}, turn_id="turn-1")
    conversation = ConversationState(conversation_id="c1")
    current_recorded_identity.set(conversation.recorded_identity)
    await by_name["search"](ctx, [{"variable": "aid"}])
    conversation.turn.specs = dict(ctx.state["orchestrator:specs"])
    return by_name, ctx, executor


async def test_a_fetch_of_a_count_an_earlier_turn_offered_reads_as_that_offer() -> None:
    """The gross count an earlier turn's search offered, fetched in a later
    turn that searched nothing, gains a reading linked to the earlier turn's
    reading, as a fetch in the offering turn gives it."""
    search = _UnitSearch()
    gross = _offering_the_gross_count(search)
    tools, earlier, _ = await _searched_us_total(search)
    later = _next_turn(ConversationState(conversation_id="c1"), earlier.state, 2)

    await tools["fetch"](gross, later, edit=_edit(_IN_CURRENT_USD))

    (reading,) = (SearchReading.model_validate(r) for r in later.state[ORCHESTRATOR_SEARCHES_KEY])
    assert (reading.spec_id, reading.other_count_of, reading.counted_as) == (
        gross,
        _US_TOTAL_ID,
        "gross disbursements",
    )
    assert reading.fetch is not None and reading.fetch.summary == "64 observations"


async def test_a_round_trip_through_another_count_reads_the_elected_count_as_elected() -> None:
    """Net fetched, then gross in a later turn, then net again in a third, all
    with no search: net is the count search elected, so its third-turn reading
    names no other count, and a plan pinning it from the ledger states how it is
    counted, net chosen beside gross. Gross stays the other count of net."""
    search = _UnitSearch()
    gross = _offering_the_gross_count(search)
    conversation = ConversationState(conversation_id="c1")
    tools, first, _ = await _searched_us_total(search)
    await tools["fetch"](_US_TOTAL_ID, first, edit=_edit(_IN_CURRENT_USD))
    second = _next_turn(conversation, first.state, 2)
    await tools["fetch"](gross, second, edit=_edit(_IN_CURRENT_USD))
    third = _next_turn(conversation, second.state, 3)

    await tools["fetch"](_US_TOTAL_ID, third, edit=_edit(_IN_CURRENT_USD))

    (counted,) = (SearchReading.model_validate(r) for r in second.state[ORCHESTRATOR_SEARCHES_KEY])
    (again,) = (SearchReading.model_validate(r) for r in third.state[ORCHESTRATOR_SEARCHES_KEY])
    assert (counted.other_count_of, again.other_count_of, again.counted_as) == (
        _US_TOTAL_ID,
        None,
        "net disbursements",
    )
    ledger = _next_turn(conversation, third.state, 4).state[ORCHESTRATOR_PRIOR_LEDGER_KEY]
    pins = reading_pins._pin_sources(
        [SearchReading.model_validate(r) for r in ledger["readings"]],
        [_US_TOTAL_ID],
        blocks={_US_TOTAL_ID: first.state["orchestrator:specs"][_US_TOTAL_ID]},
        earlier=(),
        warnings={},
    )
    choice = submission_service.measure_choices(pins)[_US_TOTAL_ID]
    assert (pins[_US_TOTAL_ID].other_count_of, choice.chosen) == (None, "net disbursements")
    assert choice.options == ("net disbursements", "gross disbursements")


async def test_this_turns_offer_of_another_count_outranks_an_earlier_turns_candidate() -> None:
    """An earlier turn left the count open, listing gross and net as candidates.
    This turn's search finds gross with net as another count, and a fetch of
    net reads it as that offer, the other count of gross in this turn's
    words."""
    gross = FRANCE_KENYA["parts"][0]["spec"]["spec_id"]
    surface = describing(_net_family_envelope())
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


@pytest.mark.parametrize("gross_first", [True, False], ids=["gross-first", "net-first"])
async def test_a_fetched_sibling_states_the_measure_search_elected(gross_first: bool):
    """The net count's own block names net as its measure and offers gross
    back; a plan pinning net after a fetch of it still says search elected
    gross, whichever source the planner is shown first."""
    tools, ctx, _ = await _searched_france_kenya(describing(_net_family_envelope()))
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
    assert pins[FRANCE_KENYA_NET].other_count_of == gross
    assert (decision.options, decision.chosen, decision.rationale) == (
        ("gross disbursements", "net disbursements"),
        "net disbursements",
        "Chosen in place of gross disbursements, the measure search elected.",
    )


@pytest.mark.parametrize(
    ("answer", "code"),
    [
        (
            ToolCallResult(is_error=True, structured_content={"code": "spec_not_resolvable"}),
            ToolErrorCode.DEFINITION_NOT_HELD.value,
        ),
        (
            ToolCallResult(
                is_error=False,
                structured_content={
                    "status": "definite",
                    "parts": [{**us_total_part(_US_TOTAL_ID), "index": 0}],
                },
            ),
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
async def test_a_fetch_of_a_dataset_on_record_search_cannot_read_is_refused_without_get_data(
    answer: ToolCallResult, code: str
):
    """US bilateral ODA, on record from an earlier turn and offered by no reading,
    is described again through data-mcp before it is fetched. A refusal, an answer
    describing another dataset, or Search out of reach refuses the fetch, and
    `get_data` is never called."""
    search = _UnitSearch()
    executor = FakeExecutor()
    tools = {
        fn.__name__: fn
        for fn in build_orchestrator_tools(
            resolver=_answering(search_answer(search, _US_TOTAL_ID)),
            executor=executor,
            definition_surface=FakeSurface(answer),
        )
    }
    ctx = OrchestratorCall(state={"surface": "studio"}, turn_id="turn-1")
    on_record = RecordedIdentity(identity=US_BILATERAL_DEFINITION)
    token = current_recorded_identity.set({US_BILATERAL_ID: on_record}.get)
    try:
        await tools["search"](ctx, [{"variable": "US total ODA"}])

        refused = await tools["fetch"](US_BILATERAL_ID, ctx)
    finally:
        current_recorded_identity.reset(token)

    assert refused["code"] == code
    assert US_BILATERAL_ID in refused["refusal"]
    assert not [call for call in executor.calls if call[0] == "get_data"]
    assert US_BILATERAL_ID not in ctx.state["orchestrator:specs"]


def test_plan_records_the_brief_once_per_turn():
    tools, ctx = _tools()

    first = tools["plan"](
        "Kenya's aid as a share of GDP since 2010", ["the share since 2010"], [], ctx
    )
    ctx.state["orchestrator:pending"] = None  # the workflow took it
    again = tools["plan"](
        "Kenya's aid as a share of GDP since 2010", ["the share since 2010"], [], ctx
    )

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

    refused = tools["plan"]("France's aid to Guatemala", asks, [], ctx)
    recorded = tools["plan"]("France's aid to Guatemala", [" the total since 2010 "], [], ctx)

    assert refused["code"] == ToolErrorCode.REQUEST_INVALID.value
    assert refused["legal"] == {"asks": [1, MAX_PLAN_ASKS], "ask_chars": [1, MAX_ASK_CHARS]}
    assert HANDED_OFF not in refused
    assert recorded[HANDED_OFF] == "plan"
    assert pending_action(ctx.state) == PendingPlan(
        brief="France's aid to Guatemala", left_out=[], asks=["the total since 2010"]
    )


@pytest.mark.parametrize(
    ("reading", "search", "reason"),
    [
        (
            {"status": "unsupported", "category": "absent", "reason": "no_observations"},
            " Nurses hired ",
            "search found no data for nurses hired",
        ),
        (
            {"status": "no_data", "category": "unresolved"},
            "nurses hired",
            "search found no match for nurses hired",
        ),
        ({"status": "definite", "spec_id": SPEC_AID}, "nurses hired", "no way to link them"),
        ({"status": "no_data", "category": "unresolved"}, "", "no way to link them"),
    ],
    ids=["no-data", "unread-words", "found", "no-search"],
)
async def test_plan_states_each_part_it_leaves_out_with_the_reason_search_gave(
    reading: dict[str, Any], search: str, reason: str
):
    tools, ctx = _tools(_resolver(_digest({"variable": "nurses hired", **reading})))
    await tools["search"](ctx, [{"variable": "nurses hired"}])
    part = {"text": "How many nurses were hired. ", "why": "no way to link them.", "search": search}

    tools["plan"]("Health aid", ["Health aid"], [part], ctx)

    pending = pending_action(ctx.state)
    assert isinstance(pending, PendingPlan)
    assert pending.left_out == [LeftPart(ask="How many nurses were hired", reason=reason)]


def test_plan_is_refused_until_it_says_what_it_leaves_out():
    tools, ctx = _tools()

    refused = tools["plan"](brief="Health aid", asks=["Health aid"], call=ctx)

    assert refused["invalid"] == [{"loc": "left_out", "type": "missing"}]
    assert pending_action(ctx.state) is None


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

    refused = tools["plan"]("Debt service by creditor", ["Debt service by creditor"], [], ctx)
    recorded = tools["plan"](
        "Debt service by creditor",
        [{"text": "Debt service by creditor", "by": ["creditor", "creditor"]}],
        [],
        ctx,
    )

    assert refused["invalid"] == [{"loc": "asks", "type": "breakdown_missing", "party": "creditor"}]
    assert "`by`" in refused["error"] and "`over`" in refused["error"]
    assert recorded[HANDED_OFF] == "plan"
    assert pending_action(ctx.state) == PendingPlan(
        brief="Debt service by creditor",
        left_out=[],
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

    recorded = tools["plan"]("the brief", ["the total"], [], ctx)

    assert recorded[HANDED_OFF] == "plan"
    assert pending_action(ctx.state) == PendingPlan(
        brief="the brief", left_out=[], asks=["the total"]
    )


_FROM_ANY_ORIGIN = {**_BY_CREDITOR, "open_roles": ["origin"]}


@pytest.mark.parametrize(
    "parts", [[_FROM_ANY_ORIGIN], [_FROM_ANY_ORIGIN, _BY_CREDITOR]], ids=["origin", "then-creditor"]
)
async def test_plan_takes_an_ask_naming_the_held_side_in_another_word(parts: list[dict[str, Any]]):
    tools, ctx = await _searched(parts[0])
    for part in parts[1:]:
        await tools["search"](ctx, [part])

    recorded = tools["plan"](
        "Debt service by creditor",
        [{"text": "Debt service by creditor", "by": ["creditor"]}],
        [],
        ctx,
    )

    assert recorded[HANDED_OFF] == "plan"


@pytest.mark.parametrize(
    ("held", "asks", "missing"),
    [
        (["recipient"], 1, []),
        (["debtor"], 1, []),
        (["importer"], 1, []),
        (["destination"], 1, []),
        (["recipient", "destination"], 1, []),
        (["donor"], 1, ["donor"]),
        (["origin"], 1, ["donor/creditor/exporter"]),
        (["recipient", "debtor"], 1, ["recipient", "debtor"]),
        (["recipient", "debtor"], 2, []),
    ],
)
async def test_an_ask_by_country_names_a_receiving_party_the_search_held_open(
    held: list[str], asks: int, missing: list[str]
):
    tools, ctx = await _searched({"variable": "aid", "open_roles": held[:1]})
    for role in held[1:]:
        await tools["search"](ctx, [{"variable": "external debt", "open_roles": [role]}])

    texts = ["aid by country", "debt by country"][:asks]
    result = tools["plan"](
        "aid by country", [{"text": text, "by": ["country"]} for text in texts], [], ctx
    )

    if not missing:
        assert result[HANDED_OFF] == "plan"
        assert pending_action(ctx.state) == PendingPlan(
            brief="aid by country",
            left_out=[],
            asks=texts,
            ask_breakdowns=[AskBreakdown(ask=n, by=("country",)) for n in range(asks)],
        )
        return
    assert result["invalid"] == [
        {"loc": "asks", "type": "breakdown_missing", "party": party} for party in missing
    ]
    # A giving party goes in place of "country", and a receiving one may stand beside it.
    assert ('in place of "country"' in result["error"]) is (held in (["donor"], ["origin"]))


@pytest.mark.parametrize(
    ("ask", "by", "over"),
    [
        ({"by": ["country", "recipient"]}, ("recipient",), ()),
        ({"by": ["country"], "over": ["donor"]}, ("country",), ("donor",)),
        ({"by": ["country"], "over": ["recipient"]}, None, ()),
        ({"over": ["country"]}, None, ()),
    ],
    ids=["beside-its-own-party", "donors-totalled", "listed-and-totalled", "totalled"],
)
async def test_country_is_the_receiving_party_of_an_ask_and_no_party_to_total(
    ask: dict[str, Any], by: tuple[BreakdownWord, ...] | None, over: tuple[PartyRole, ...]
):
    tools, ctx = _tools()

    result = tools["plan"]("aid", [{"text": "aid", **ask}], [], ctx)

    if by is None:
        assert [problem["loc"].startswith("asks.0") for problem in result["invalid"]] == [True]
        assert pending_action(ctx.state) is None
        return
    assert AskedOutput.model_validate({"text": "aid", **ask}).by == list(by)
    assert pending_action(ctx.state) == PendingPlan(
        brief="aid",
        left_out=[],
        asks=["aid"],
        ask_breakdowns=[AskBreakdown(ask=0, by=by, over=over)],
    )


async def test_plan_refuses_asks_naming_one_of_two_parties_two_flows_held_open():
    tools, ctx = await _searched({"variable": "aid by donor", "open_roles": ["donor"]})
    await tools["search"](ctx, [_BY_CREDITOR])

    refused = tools["plan"](
        "brief", [{"text": "aid by donor", "by": ["donor"]}, "total debt service"], [], ctx
    )

    assert refused["invalid"] == [{"loc": "asks", "type": "breakdown_missing", "party": "creditor"}]


async def test_plan_refuses_an_ask_listing_two_parties_of_one_side_and_takes_an_ask_for_each():
    tools, ctx = await _searched({"variable": "aid by donor", "open_roles": ["donor"]})
    await tools["search"](ctx, [_BY_CREDITOR])

    refused = tools["plan"](
        "brief", [{"text": "aid by donor, debt by creditor", "by": ["donor", "creditor"]}], [], ctx
    )
    recorded = tools["plan"](
        "brief",
        [{"text": "aid by donor", "by": ["donor"]}, {"text": "debt", "by": ["creditor"]}],
        [],
        ctx,
    )

    assert refused["invalid"] == [{"loc": "asks.0", "type": "value_error"}]
    assert recorded[HANDED_OFF] == "plan"
    assert pending_action(ctx.state) == PendingPlan(
        brief="brief",
        left_out=[],
        asks=["aid by donor", "debt"],
        ask_breakdowns=[
            AskBreakdown(ask=0, by=("donor",)),
            AskBreakdown(ask=1, by=("creditor",)),
        ],
    )


async def test_plan_names_the_parties_of_a_side_the_search_held_open_by_its_column():
    tools, ctx = await _searched(_FROM_ANY_ORIGIN)

    refused = tools["plan"](
        "Debt service by debtor", [{"text": "Debt service by debtor", "by": ["debtor"]}], [], ctx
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
        [],
        ctx,
    )

    assert recorded[HANDED_OFF] == "plan"
    assert pending_action(ctx.state) == PendingPlan(
        brief="Total debt service between 2015 and 2022",
        left_out=[],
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
        "Total debt service", [{"text": "Total debt service", "over": list(over)}], [], ctx
    )

    assert recorded[HANDED_OFF] == "plan"
    assert pending_action(ctx.state) == PendingPlan(
        brief="Total debt service",
        left_out=[],
        asks=["Total debt service"],
        ask_breakdowns=[AskBreakdown(ask=0, over=over)],
    )


@pytest.mark.parametrize("by", ["creditor", "donor"], ids=["one-word", "two-words-for-one-side"])
async def test_plan_refuses_an_ask_that_lists_and_totals_one_party(by: str):
    tools, ctx = await _searched(_BY_CREDITOR)

    refused = tools["plan"](
        "brief", [{"text": "Debt service", "by": [by], "over": ["creditor"]}], [], ctx
    )

    assert refused["invalid"] == [{"loc": "asks.0", "type": "value_error"}]
    assert pending_action(ctx.state) is None


async def test_the_breakdown_refusal_spends_the_invalid_argument_budget_not_the_plan():
    tools, ctx = await _searched(_BY_CREDITOR)

    for _ in range(BUDGETS["invalid_arguments"]):
        assert "invalid" in tools["plan"]("brief", ["Debt service"], [], ctx)
    spent = tools["plan"]("brief", ["Debt service"], [], ctx)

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
    """A surface whose call times out, as the per-tool timeout of
    `harness.pipeline.surface.tool_surface` raises.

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
    """The upstream client `data_mcp.upstream.catalogue_counts` reads, answering the search
    catalogue route with `body`, or raising `error`."""

    def __init__(self, body: object = None, error: Exception | None = None) -> None:
        self.v2_graph_enabled = False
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


async def test_explain_dfo_reads_the_bundled_faq_on_v2(
    search_catalogue_client: _CatalogueClient,
) -> None:
    data_settings.set(DataSettings(v2_graph_enabled=True, live_refresh_principal="refresh"))
    search_catalogue_client.v2_graph_enabled = True
    bare = FakeSurface(
        ToolCallResult(is_error=True, structured_content={"code": "skill_not_found"})
    )
    tools, _ = _tools(dfo_faq_surface=bare)

    explained = await tools["explain_dfo"]()

    assert explained["explainer"].startswith("# The Development Finance Observatory\n")
    assert "It brings data from the OECD, World Bank, IMF" in explained["explainer"]
    assert explained["counts"] == _COUNTS
    assert search_catalogue_client.requests == [("GET", "/internal/search/catalogue")]
    assert bare.calls == []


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
    plan = top_donors_plan()[1]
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
    """get_data's outcome for a version with no rows: `coverage.rows` 0 and an
    `empty_result` warning."""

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
                        "detail": "The version holds zero observations.",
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


def _source_named(node: str, label: str) -> dict[str, Any]:
    """Route 4's edit alternative re-asking aid with the wording "shared" set to the
    source `node`, labelled `label`."""
    sources = [{"text": "shared", "node": node}]
    return {
        "relation": "edit",
        "label": label,
        "ask": {"parts": [{"variable": "aid", "sources": sources}]},
    }


async def test_source_name_choices_reach_the_agent_and_saved_ledger():
    """A part refused `source_ambiguous` offers each source the wording could name as
    an edit alternative; the agent's result and the saved reading name each one."""
    part = {
        "status": "no_data",
        "question": "aid",
        "refusal": {
            "code": "source_ambiguous",
            "detail": "two sources answer to 'shared'",
            "alternatives": [
                _source_named("provenance/a", "Publisher A"),
                _source_named("provenance/b", "Publisher B"),
            ],
        },
    }
    tools, ctx = _tools(_resolver(_digest_of(part)))
    found = await tools["search"](ctx, [{"variable": "aid", "sources": [{"text": "shared"}]}])
    candidates = [
        {"ref": "provenance/a", "label": "Publisher A"},
        {"ref": "provenance/b", "label": "Publisher B"},
    ]
    assert found["parts"][0]["ambiguous_sources"] == [{"text": "shared", "candidates": candidates}]
    reading = SearchReading.model_validate(ctx.state["orchestrator:searches"][0])
    rendered = render_readings([reading], budget=10000).text
    assert "Publisher A [provenance/a]" in rendered
    assert "Publisher B [provenance/b]" in rendered


async def test_source_alias_confirmation_survives_an_orchestrator_pin():
    """Search confirms the source the user called "DAC" is OECD DAC2a, naming it as the
    source the part was asked for, so a pin of the part meets a requirement naming
    "DAC"."""
    part = {
        "status": "definite",
        "question": "aid",
        "dataset": _dataset(SPEC_LIFE),
        "sentence": "Life expectancy in Nigeria",
        "members": {"count": 1, "served": 1},
        "names": [
            {
                "kind": "source",
                "node": "provenance/OECDDAC2A",
                "label": "OECD DAC2a",
                "origin": "asked",
            }
        ],
    }
    asked = {"variable": "aid", "sources": [{"text": "DAC"}]}
    tools, ctx = _tools(_resolver(_digest_of(part, request_parts=[asked])))
    await tools["search"](ctx, [asked])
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
    """US total ODA was asked for from "DAC", which its part names as the source asked.
    A fetch of the gross count it offers, which route 4 describes with no words, keeps
    that confirmation on the count's block, so a plan pinning the count meets a
    requirement naming "DAC"."""
    search = _UnitSearch()
    gross = _offering_the_gross_count(search)
    held = search.search.datasets[_US_TOTAL_ID]
    asked = {"kind": "source", "label": "DAC", "origin": "asked"}
    search.hold(replace(held, part={**held.part, "names": [*held.part["names"], asked]}))
    mention = {"text": "DAC", "ref": None, "polarity": "include"}
    tools = {
        fn.__name__: fn
        for fn in build_orchestrator_tools(
            resolver=_answering(search_answer(search, _US_TOTAL_ID)),
            executor=FakeExecutor(),
            definition_surface=search,
        )
    }
    ctx = OrchestratorCall(state={"surface": "studio"}, turn_id="turn-1")
    await tools["search"](ctx, [{"variable": "US total ODA", "sources": [{"text": "DAC"}]}])
    elected = source_from_spec_block(ctx.state["orchestrator:specs"][_US_TOTAL_ID])
    assert [m.model_dump() for m in elected.resolved_sources] == [mention]

    await tools["fetch"](gross, ctx, edit=_edit(_IN_CURRENT_USD))

    counted = source_from_spec_block(ctx.state["orchestrator:specs"][gross])
    assert counted.resolved_sources == elected.resolved_sources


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
    # (`harness.cards.charts.rows.placement_facts`), so the frame is opened once.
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
    the placement path (`harness.cards.charts.rows.read_frame`) or any other
    (`harness.cards.charts.rows.frame_work`)."""
    cell = _CUT_CASES[case]
    store = _Counted(cell.make())
    read, read_rows = charts_.frame_work, frame_rows.read_frame
    returned: list[Any] = []

    async def reading(ref: Any, work: Any) -> Any:
        returned.append(await read(ref, work))
        return returned[-1]

    async def reading_rows(ref: Any, work: Any, **options: Any) -> Any:
        returned.append(await read_rows(ref, work, **options))
        return returned[-1]

    monkeypatch.setattr(charts_, "frame_work", reading)
    monkeypatch.setattr(frame_rows, "read_frame", reading_rows)
    refusal = _LINE_SERIES_REFUSAL if cell.type_ == "line_chart" else _TABLE_ROWS_REFUSAL
    monkeypatch.setattr(frame_rows, "read_derived_marker", _marker_of)
    derived_reads: list[Any] = []
    if cell.derived:
        rows = cell.make().rows()

        async def derived(ref: FrameRef) -> DerivedFile:
            derived_reads.append(ref)
            return _runner_file(rows)

        for module in (budgets, frame_rows):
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

    monkeypatch.setattr(charts_, "placement_facts", fails)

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
        if tool in ("write_component", VERSION_TYPES_TOOL):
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
    assert [tool for tool, _ in executor.calls if tool in ("get_data", VERSION_TYPES_TOOL)] == [
        "get_data",
        VERSION_TYPES_TOOL,
    ]
    assert budget.in_flight == 0


class ScriptedWrites(WideFrameExecutor):
    """`WideFrameExecutor` whose writes answer in turn as `answers` gives
    them: a presentation-mcp refusal as `harness.studio.clients.executor` reads it, an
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
        result = presentation_mcp_tools._refusal_result(answer, tool="write_component")
        return presentation_refusal_outcome(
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


# US total ODA's `/v2` part as the readers that read blocks hold it.
_US_TOTAL = spec_block_view(us_total_part(_US_TOTAL_ID))


def _hold_us_bilateral(search: _UnitSearch) -> str:
    """Hold US bilateral ODA, 2010 to 2023, in current US dollars, in `search`: its id."""
    return search.hold(
        oda_dataset(US_BILATERAL_ID, US_BILATERAL_DEFINITION, sentence=US_BILATERAL_SENTENCE)
    )


async def _searched_us_total(
    search: _UnitSearch, *datasets: str
) -> tuple[dict[str, Any], OrchestratorCall, FakeExecutor]:
    """The tools after one search for US total ODA answered by its `/v2` part, with a
    part for each of `datasets`, held in `search`, beside it."""
    return await _searched_parts(search, _US_TOTAL_ID, *datasets)


def _asked(search: _UnitSearch | None, args: Mapping[str, Any]) -> str:
    """The dataset a `get_data` call with `args` reads, a copy over a window `search`
    stored named as the dataset it copies (`as_asked`)."""
    return as_asked(search, args["spec_id"]) if search is not None else args["spec_id"]


def _copy_window(search: _UnitSearch, dataset_id: str) -> dict[str, Any]:
    """The `/v2` window `search` stored the dataset `dataset_id` over as a copy
    (`StubDataset.made_by`); `{}` for a dataset stored as no copy over a window."""
    held = search.search.datasets.get(dataset_id)
    for body in held.made_by if held is not None else ():
        if (window := (body.get("set") or {}).get("window")) is not None:
            return dict(window)
    return {}


def _fetched_ids(executor: FakeExecutor, search: _UnitSearch) -> list[str]:
    """The datasets `executor`'s `get_data` calls read, each copy over a window named
    as the dataset it copies (`as_asked`)."""
    return [
        as_asked(search, args["spec_id"]) for tool, args in executor.calls if tool == "get_data"
    ]


# US total ODA counted as gross disbursements: a dataset of its own, its definition one
# netting basis apart.
_US_TOTAL_GROSS_DEFINITION: dict[str, Any] = {
    **US_TOTAL_DEFINITION,
    "shape": {
        **US_TOTAL_DEFINITION["shape"],
        "slots": {**US_TOTAL_DEFINITION["shape"]["slots"], "nettingBasis": "Gross"},
    },
}


# A fetch scope naming current US dollars, so a trend reads the dataset's own series
# where an unscoped one would read its constant-price copy.
_IN_CURRENT_USD = {"facets": {"unit": {"ref": "CurrencyUSD"}}}


def _offering_the_gross_count(search: _UnitSearch) -> str:
    """Hold US total ODA counted as gross disbursements in `search`, and have each of
    US total ODA's part and the gross count's name the measure it is counted as and
    offer the other count as another measure, by its dataset alone: the gross count's
    id."""
    gross = search.hold(
        oda_dataset(
            minted_id(_US_TOTAL_GROSS_DEFINITION),
            _US_TOTAL_GROSS_DEFINITION,
            sentence=US_TOTAL_SENTENCE.replace("net", "gross"),
        )
    )
    for counted, other, label, other_label in (
        (_US_TOTAL_ID, gross, "net disbursements", "gross disbursements"),
        (gross, _US_TOTAL_ID, "gross disbursements", "net disbursements"),
    ):
        held = search.search.datasets[counted]
        offered = {
            "relation": "measure",
            "axis": "what",
            "label": other_label,
            "dataset": {"id": other, "href": f"/v2/datasets/{other}"},
        }
        measure = {"kind": "measure", "label": label, "node": "amount", "origin": "assumed"}
        part = {
            **held.part,
            "names": [*held.part["names"], measure],
            "alternatives": [*held.part["alternatives"], offered],
        }
        search.hold(replace(held, part=part))
    return gross


async def test_a_fetch_of_a_count_a_v2_part_offers_reads_the_count_s_own_part() -> None:
    """US total ODA's `/v2` part, counted as net disbursements, offers its gross count
    as another measure, by its dataset alone. A fetch of the gross count reads its
    block off route 4's part describing its dataset, fetches it, and gains a reading
    of its own, another count of the part search elected, counted as the alternative
    names it and in the elected reading's words, which a later turn renders. The fetch
    names current US dollars, so it reads the gross count's own series, where an
    unscoped trend would read its constant-price copy."""
    search = _UnitSearch()
    gross = _offering_the_gross_count(search)
    tools, ctx, executor = await _searched_us_total(search)
    assert gross not in ctx.state["orchestrator:specs"]

    found = await tools["fetch"](gross, ctx, edit=_edit(_IN_CURRENT_USD))

    assert "refusal" not in found, found
    assert gross in search.search.described()
    assert _fetched_ids(executor, search) == [gross]
    assert found["summary"] == "64 observations"
    block = ctx.state["orchestrator:specs"][gross]
    assert served_unit(block) == UnitChoice(currency="USD", prices=UnitPrices.CURRENT)
    elected, counted = (
        SearchReading.model_validate(r) for r in ctx.state[ORCHESTRATOR_SEARCHES_KEY]
    )
    assert (counted.spec_id, counted.other_count_of, counted.counted_as) == (
        gross,
        _US_TOTAL_ID,
        "gross disbursements",
    )
    assert (counted.status, counted.text) == ("chosen", elected.text)
    assert elected.counted_as == "net disbursements"
    assert counted.fetch is not None and counted.fetch.summary == "64 observations"
    assert elected.fetch is None
    rendered = render_readings([elected, counted], budget=10_000).text.splitlines()
    for line in (
        f"   counted as net disbursements; other counts: gross disbursements [{gross}]",
        f"   counted as gross disbursements, another count of {_US_TOTAL_ID}",
    ):
        assert line in rendered


async def test_the_recorded_trend_part_leaves_its_prices_open() -> None:
    """The control: the search answered by dev Search's US total ODA block
    leaves the part's prices open, and a fetch with no surface to re-read it
    on fetches it as searched."""
    search = _UnitSearch()
    _, ctx, executor = await _searched_us_total(search)
    ctx_without = OrchestratorCall(state=ctx.state, turn_id="turn-1")

    assert set(open_parts(ctx.state)) == {_US_TOTAL_ID}
    unchanged, _ = _tools(executor=executor)
    await unchanged["fetch"](_US_TOTAL_ID, ctx_without, edit=_edit(_TREND))
    assert _fetched_ids(executor, search) == [_US_TOTAL_ID]


class _RefusingExecutor(FakeExecutor):
    """A `FakeExecutor` whose `get_data` refuses every spec_id but `served` and its
    copies over a window `search` stored (`as_asked`), stating `code` and
    `retry_mode`."""

    def __init__(
        self,
        served: str,
        *,
        retry_mode: str,
        code: str = "upstream_error",
        search: _UnitSearch | None = None,
    ) -> None:
        super().__init__()
        self.served = served
        self.retry_mode = retry_mode
        self.code = code
        self.search = search

    async def __call__(self, *, tool: str, args: dict[str, Any], on_progress: Any = None):
        if tool == "get_data" and _asked(self.search, args) != self.served:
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

    found = await tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(_TREND))
    again = await tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(_TREND))

    (posted,) = _unit_requests(search)
    assert posted == {"base": _US_TOTAL_ID, "set": {"unit": _CONSTANT_2024}}
    (constant,) = stored_copies(search)
    assert constant != _US_TOTAL_ID
    assert _fetched_ids(executor, search) == [constant]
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
    and offers current US dollars (`harness.cards.units.changes.card_unit_change`)."""
    tools, ctx, _ = await _searched_us_total(_UnitSearch())

    found = await tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(_TREND))

    (frame,) = found["frames"]
    registered = ctx.state[ORCHESTRATOR_FRAMES_KEY][frame["frame"]]
    fetched = registered["fetch_args"]
    series = fetched["spec_id"]
    assert (series != _US_TOTAL_ID, registered["part"]) == (True, _US_TOTAL_ID)
    change = changes_.card_unit_change(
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
    await tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(_TREND))
    (series,) = stored_copies(search)

    readings = [r["spec_id"] for r in ctx.state[ORCHESTRATOR_SEARCHES_KEY]]
    assert series not in readings
    assert (units_served(ctx.state), held_._answered_parts(ctx)) == ({}, {})
    assert unit_settled(ctx.state) == set()
    assert (spec_price_decision(ctx.state, _US_TOTAL_ID) or {}).get("source") == "default"
    asked = tools["ask_user"]([{"question": "In which prices?", "unit_of": _US_TOTAL_ID}], ctx)
    assert asked[HANDED_OFF] == "ask"

    await _answered(ctx.state, search, {"kind": "unit", "currency": "USD", "prices": "current"})
    found = await tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(_TREND))

    assert (found["spec_id"], _fetched_ids(executor, search)[-1]) == (_US_TOTAL_ID, _US_TOTAL_ID)
    assert "unit_served" not in found


async def _answered(state: Any, surface: _UnitSearch, answer: dict[str, Any]) -> None:
    """The user answered a unit question on US total ODA with `answer`, as the
    `ask` node reads it (`orchestrate._unit_reply`)."""
    question = AskQuestion(question="In which prices?", unit_of=_US_TOTAL_ID)
    (ask,) = unit_asks([question], state)
    assert ask is not None
    await orchestrate._unit_reply(state, surface, ask, answer, picked=[])


async def test_a_part_searched_in_an_earlier_turn_defaults_to_constant_prices() -> None:
    """US total ODA was searched in turn 1 and not fetched, its part counted on the
    net measure basis its words asked for. A typed turn 2 fetching it over several
    years serves the series in constant prices: the part's dataset with the unit set,
    posted with none of the scope options its reading holds (the active net measure
    basis), since the dataset already counts them."""
    search = _UnitSearch()
    _with_net_basis(search, _US_TOTAL_ID)
    tools, first, executor = await _searched_us_total(search)
    (reading,) = [SearchReading.model_validate(r) for r in first.state[ORCHESTRATOR_SEARCHES_KEY]]
    held = [(choice.axis, choice.alternatives.active) for choice in reading.held_choices]
    assert [(axis, active.id if active else None) for axis, active in held] == [
        ("measure_basis", "measure_basis:net")
    ]
    second = _next_turn(ConversationState(conversation_id="c1"), first.state, 2)

    found = await tools["fetch"](_US_TOTAL_ID, second, edit=_edit(_TREND))

    (posted,) = _unit_requests(search)
    assert posted == {"base": _US_TOTAL_ID, "set": {"unit": _CONSTANT_2024}}
    assert _fetched_ids(executor, search) == stored_copies(search)
    assert found["spec_id"] == _US_TOTAL_ID
    assert found["unit_served"]["source"] == "default"


async def test_a_unit_the_user_chose_in_an_earlier_turn_keeps_its_part_out_of_the_default():
    """The user answered current prices for US total ODA in turn 1. A typed
    turn 2 fetching it over several years serves it in current prices, with
    no unit named, and so is US bilateral ODA, which the user set no unit for and the same
    answer shows."""
    search = _UnitSearch()
    bilateral = _hold_us_bilateral(search)
    tools, first, executor = await _searched_us_total(search, bilateral)
    await _answered(first.state, search, {"kind": "unit", "currency": "USD", "prices": "current"})
    second = _next_turn(ConversationState(conversation_id="c1"), first.state, 2)

    chosen = await tools["fetch"](_US_TOTAL_ID, second, edit=_edit(_TREND))
    other = await tools["fetch"](bilateral, second, edit=_edit(_TREND))

    assert (chosen["spec_id"], "unit_served" in chosen) == (_US_TOTAL_ID, False)
    assert (other["spec_id"], "unit_served" in other) == (bilateral, False)
    assert _unit_requests(search) == []
    assert _fetched_ids(executor, search) == [_US_TOTAL_ID, bilateral]


def test_a_turn_that_only_defaulted_a_unit_opens_a_prior_ledger() -> None:
    """An earlier turn whose record holds only the series a fetch defaulted
    still gives a later turn a prior ledger naming it."""
    conversation = ConversationState(conversation_id="c1")
    link = {"part": _US_TOTAL_ID, "unit": _CONSTANT_2024, "facets": None}
    conversation.turn.unit_defaults = {"spec_series": [link]}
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
    (as `harness.studio.edit.change` records a card's unit change)."""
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
        found = await tools["fetch"](_US_TOTAL_ID, first, edit=_edit(_TREND))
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
    fetched = len(_fetched_ids(executor, search))
    later = _next_turn(conversation, {}, 3)

    found = await tools["fetch"](_US_TOTAL_ID, later, edit=_edit(_TREND))

    assert found["spec_id"] == _US_TOTAL_ID
    assert (found.get("unit_served") or {}).get("source") == ("default" if defaults else None)
    if not defaults:
        assert len(_unit_requests(search)) == requests
        assert _fetched_ids(executor, search)[fetched:] == [_US_TOTAL_ID]


@pytest.mark.parametrize(
    ("how", "constant"),
    [("picked-current", False), ("picked-constant", True)],
)
async def test_a_pick_holds_a_later_search_of_the_part_under_another_window(
    how: str, constant: bool
) -> None:
    """The user picked US total ODA's prices in turn 1. Turn 3 searches it
    again, and Search answers it over other years under another spec_id,
    the same part (`harness.cards.units.price_decisions.part_identity`): a fetch over
    several years serves it in the unit the pick left it in, current US
    dollars as searched, or constant 2024 US dollars through its series,
    with no default named. US bilateral ODA, searched beside it, is read in
    the same unit."""
    search = _UnitSearch()
    other, definition = over_window(US_TOTAL_DEFINITION, (2000, 2009))
    search.hold(oda_dataset(other, definition, years=(2000, 2009)))
    bilateral = _hold_us_bilateral(search)
    tools, first, executor = await _searched_us_total(search)
    conversation = await _decided_by(how, search, tools, first)
    later = _next_turn(conversation, {}, 3)
    again, _, _ = await _searched_parts(search, other, bilateral, executor=executor)
    await again["search"](later, [{"variable": "US total ODA"}, {"variable": "US bilateral ODA"}])
    fetched = len(_fetched_ids(executor, search))

    found = await again["fetch"](other, later, edit=_edit(_TREND))
    defaulted = await again["fetch"](bilateral, later, edit=_edit(_TREND))

    assert found["spec_id"] == other
    assert "unit_served" not in found
    assert (_fetched_ids(executor, search)[fetched] != other) is constant
    assert ("unit_served" in defaulted) is constant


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

    found = await tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(scope))

    assert (_unit_requests(search), _fetched_ids(executor, search)) == ([], [_US_TOTAL_ID])
    assert found["spec_id"] == _US_TOTAL_ID
    assert "unit_served" not in found


async def test_a_chip_turn_takes_the_default() -> None:
    """A turn applying a chip is no choice of a unit: a fetch over several
    years there still defaults to constant prices."""
    search = _UnitSearch()
    tools, ctx, executor = await _searched_us_total(search)
    ctx.state[APPLY_CHOICE_STATE_KEY] = {
        "choice_id": "c",
        "option_id": "o",
        "spec_id": _US_TOTAL_ID,
    }

    found = await tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(_TREND))

    assert found["unit_served"]["source"] == "default"
    assert _fetched_ids(executor, search) == [_served_series(ctx.state, found)]


# The definition dfo-apis stores for US bilateral ODA to Kenya in 2019, in current US
# dollars, which binds its provenance (`provenance/ONEDAC2aBilateral`).
_US_TO_KENYA_DEFINITION: dict[str, Any] = identity_v2.made(
    facets={"provenance": "provenance/ONEDAC2aBilateral"},
    family="provenance/OECDDAC2A@FinancialFlow|amount|measuredValue|Nominal|",
    roles={"provider": ["country/USA"], "recipient": ["country/KEN"]},
    shape={
        "measure": "amount",
        "measurement_qualifier": "Nominal",
        "population_type": "FinancialFlow",
        "slots": {
            "dac2aAidType": "DAC2aAidType206",
            "financialFlowType": "Disbursement",
            "nettingBasis": "Net",
        },
        "stat_type": "measuredValue",
    },
    window={"from": 2019, "kind": "range", "to": 2019},
)
_US_TO_KENYA_ID = "spec_bb3d9a6f736e7435996fd415efa2928b"


def _with_net_basis(search: _UnitSearch, dataset_id: str) -> str:
    """Hold the dataset `dataset_id` in `search` again, its part listing the measure
    bases dfo-apis lists on an ODA flow's `measure_basis` axis: net disbursements, the
    basis its definition binds, active as the question's words asked, and gross
    disbursements with the ready route 5 edit counting it so. Returns `dataset_id`."""
    held = search.search.datasets[dataset_id]
    bases = [
        {
            "relation": "scope",
            "axis": "measure_basis",
            "id": "measure_basis:net",
            "label": "net disbursements, current USD",
            "active": True,
            "available": True,
            "settled_by": "asked",
        },
        {
            "relation": "scope",
            "axis": "measure_basis",
            "id": "measure_basis:gross",
            "label": "gross disbursements, current USD",
            "active": False,
            "available": True,
            "edit": {"base": dataset_id, "options": ["measure_basis:gross"]},
        },
    ]
    alternatives = [*held.part["alternatives"], *bases]
    return search.hold(replace(held, part={**held.part, "alternatives": alternatives}))


# US total ODA in constant 2024 US dollars, the dataset route 5 stores for the unit
# edit a price default posts on US total ODA (`in_unit`).
_US_TOTAL_2024_ID, _US_TOTAL_2024_DEFINITION = in_unit(US_TOTAL_DEFINITION, _CONSTANT_2024)


def _shown(search: _UnitSearch, how: str) -> tuple[str, ...]:
    """The datasets a search answers with, as `how` names them, held in `search`: US
    total ODA alone, beside its copy in constant 2024 US dollars (`sibling`), with the
    provider its words asked for active on its provider axis (`provider-entry`), or US
    bilateral ODA to Kenya alone. The first lists the net measure basis active
    (`_with_net_basis`)."""
    if how == "sibling":
        copy_ = oda_dataset(
            _US_TOTAL_2024_ID,
            _US_TOTAL_2024_DEFINITION,
            sentence=US_TOTAL_SENTENCE.replace("Current", "Constant 2024"),
            unit_ref="ConstantUSD_2024",
        )
        return (_with_net_basis(search, _US_TOTAL_ID), search.hold(copy_))
    if how == "provider-entry":
        held = search.search.datasets[_US_TOTAL_ID]
        provider = {
            "relation": "scope",
            "axis": "provider",
            "id": "provider:bilateral",
            "label": "bilateral",
            "active": True,
            "available": True,
            "settled_by": "asked",
        }
        alternatives = [*held.part["alternatives"], provider]
        search.hold(replace(held, part={**held.part, "alternatives": alternatives}))
    if how == "us-to-kenya":
        search.hold(
            oda_dataset(
                _US_TO_KENYA_ID,
                _US_TO_KENYA_DEFINITION,
                sentence="USA's net disbursements (bilateral flows) to Kenya for official "
                "development assistance in 2019. Current US dollars · OECD DAC2a.",
                years=(2019, 2019),
            )
        )
        return (_with_net_basis(search, _US_TO_KENYA_ID),)
    return (_with_net_basis(search, _US_TOTAL_ID),)


_PROVENANCE = {"provenance": {"ref": "provenance/OECDDAC1"}}


@pytest.mark.parametrize(
    ("how", "facets"),
    [
        ("us-total", None),
        ("us-total", _PROVENANCE),
        ("sibling", None),
        ("sibling", _PROVENANCE),
        ("provider-entry", _PROVENANCE),
        ("us-to-kenya", {"measurementMethod": {"ref": "dcAggregate/Sum"}}),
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
async def test_a_defaulted_fetch_posts_the_unit_edit_and_sends_no_facets(
    how: str, facets: dict[str, Any] | None
) -> None:
    """A fetch over several years defaulted to constant prices posts route 5 the
    part's dataset with the unit set and the edit's facets set, and reads the series
    as the dataset route 5 stored. Where the search showed the part's copy in constant
    2024 US dollars beside it, the edit setting no facet lands on that copy's dataset,
    one id per definition. `get_data` reads the series' copy over the edit's window
    (a second route 5 edit) as stored, and the part's reading, which offers chips,
    keeps the model's arguments."""
    search = _UnitSearch()
    shown = _shown(search, how)
    part = shown[0]
    tools, ctx, executor = await _searched_parts(search, *shown)
    scope = {**_TREND, **({"facets": facets} if facets is not None else {})}

    found = await tools["fetch"](part, ctx, edit=_edit(scope))

    edit = _edit(scope)
    bound = edit["set"].get("facets") or {}
    unit = {"unit": _CONSTANT_2024}
    expected = {"base": part, "set": {**unit, **({"facets": bound} if bound else {})}}
    assert other_edits(search) == [expected]
    (series,) = stored_copies(search)
    assert (series == _US_TOTAL_2024_ID) is (how in ("us-total", "sibling") and not bound)
    assert window_edits(search) == [
        {"base": series, "set": {"window": {"kind": "range", "from": 2010, "to": 2022}}}
    ]
    assert series in search.search.described()
    ((_, args),) = [call for call in executor.calls if call[0] == "get_data"]
    assert set(args) == {"spec_id"}
    assert as_asked(search, args["spec_id"]) == series == _served_series(ctx.state, found)
    (reading,) = [
        SearchReading.model_validate(r)
        for r in ctx.state[ORCHESTRATOR_SEARCHES_KEY]
        if r["spec_id"] == part
    ]
    assert reading.fetch is not None
    assert reading.fetch.args == ({"edit": edit},)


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
    executor = _RefusingExecutor(_US_TOTAL_ID, retry_mode=retry_mode, code=code, search=search)
    tools, ctx, _ = await _searched_parts(search, _US_TOTAL_ID, executor=executor)

    found = await tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(_TREND))

    series = stored_copies(search)[0]
    asked = [series, series] if code in _RESOLVE_AGAIN_CODES else [series]
    assert series not in json.dumps(found)
    assert _fetched_ids(executor, search) == [*asked, _US_TOTAL_ID]
    assert found["frames"]
    served = found["unit_served"]
    assert (served["source"], served["unit"]) == (
        "default_refused",
        {"currency": "USD", "prices": "current"},
    )
    assert f"The mint of {_US_TOTAL_ID} failed." in served["reason"]
    assert ORCHESTRATOR_UNAVAILABLE_KEY not in ctx.state
    again = await tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(_TREND))
    third = await tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(_TREND))
    assert again["unit_served"]["source"] == third["unit_served"]["source"] == "default_refused"
    assert (_fetched_ids(executor, search), len(search.posted)) == (
        [*asked, _US_TOTAL_ID],
        len(asked),
    )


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
    executor = _SeriesExecutor(_US_TOTAL_ID, raises=raised, search=search)
    tools, ctx, _ = await _searched_parts(search, _US_TOTAL_ID, executor=executor)

    found = await tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(_TREND))

    assert _fetched_ids(executor, search) == [stored_copies(search)[0], _US_TOTAL_ID]
    assert found["frames"]
    assert found["unit_served"]["source"] == "default_refused"


async def test_a_part_refused_after_its_series_failed_is_the_models_refusal() -> None:
    """The series a default chose and then the part both refuse: the part's
    refusal is returned, under the part's spec_id, saying the default was not
    served."""
    search = _UnitSearch()
    executor = _RefusingExecutor(
        "none", retry_mode="correct_and_retry", code="entity_not_found", search=search
    )
    tools, ctx, _ = await _searched_parts(search, _US_TOTAL_ID, executor=executor)

    found = await tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(_TREND))

    assert (found["spec_id"], found["code"]) == (_US_TOTAL_ID, "entity_not_found")
    assert found["unit_served"]["source"] == "default_refused"
    assert stored_copies(search)[0] not in json.dumps(found)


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
        _US_TOTAL_ID, retry_mode="do_not_retry", code="spec_not_exportable", search=search
    )
    tools, ctx, _ = await _searched_parts(search, _US_TOTAL_ID, executor=executor)
    now = [0.0]
    budget = TurnBudget(
        model_time_s=90, model_calls_max=30, wall_s=left, first_chunk_s=12, clock=lambda: now[0]
    )
    token = current_turn_budget.set(budget)
    try:
        found = await tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(_TREND))
    finally:
        current_turn_budget.reset(token)

    series = stored_copies(search)[0]
    assert found["unit_served"]["source"] == "default_refused"
    if left:
        assert _fetched_ids(executor, search) == [series, _US_TOTAL_ID]
        assert found["frames"]
    else:
        assert _fetched_ids(executor, search) == [series]
        assert (found["spec_id"], found["code"]) == (_US_TOTAL_ID, "deadline_exceeded")


class _SeriesExecutor(FakeExecutor):
    """A `FakeExecutor` whose `get_data` raises `raises` for every spec_id but
    `part` and its copies over a window `search` stored (`as_asked`), or answers every
    spec_id with no observations when `empty`."""

    def __init__(
        self,
        part: str,
        *,
        raises: Exception | None = None,
        empty: bool = False,
        search: _UnitSearch | None = None,
    ) -> None:
        super().__init__()
        self.part = part
        self.raises = raises
        self.empty = empty
        self.search = search

    async def __call__(self, *, tool: str, args: dict[str, Any], on_progress: Any = None):
        if tool == "get_data" and self.empty:
            self.calls.append((tool, args))
            return {"outcome": "ok", "rows": 0}
        if tool == "get_data" and _asked(self.search, args) != self.part and self.raises:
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


async def test_a_later_turn_reads_the_unit_of_the_last_turn_that_showed_money() -> None:
    """A fetch served a trend in constant prices; the turn after it showed no money."""
    search = _UnitSearch()
    tools, ctx, _ = await _searched_us_total(search)
    await tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(_TREND))
    conversation = ConversationState(conversation_id="c1")
    conversation.turns = [{"money_shown": [{"unit": _CURRENT_USD}], "price_decisions": {}}]
    for state in (ctx.state, {}):
        keep_turn_records(conversation, state)
        stored = ConversationState(conversation_id="c1")
        apply_delta(stored, serialize_durable(conversation))
        conversation = stored
        conversation.close_turn(final_text="Here it is.")
        conversation.begin_turn()

    later = _next_turn(conversation, {}, 4)

    assert last_money(later.state) == [ShownMoney(unit=UnitChoice.model_validate(_CONSTANT_2024))]


@pytest.mark.parametrize("together", [False, True])
async def test_the_fetches_of_one_turn_show_one_unit(together: bool) -> None:
    """A year fetched after a trend, or beside it before Search has served the trend."""
    search = _UnitSearch()
    bilateral = _hold_us_bilateral(search)
    tools, ctx, _ = await _searched_us_total(search, bilateral)
    reads = [(_US_TOTAL_ID, _TREND), (bilateral, _ONE_YEAR)]
    if together:
        calls = _sibling_calls(ctx.state, 2)
        found = await asyncio.gather(
            *(
                tools["fetch"](spec_id, call, edit=_edit(scope))
                for (spec_id, scope), call in zip(reads, calls, strict=True)
            )
        )
    else:
        found = [await tools["fetch"](one, ctx, edit=_edit(scope)) for one, scope in reads]

    assert [each["unit_served"]["unit"] for each in found] == [_CONSTANT_2024] * 2
    assert not any("prices_note" in each for each in found)


async def test_a_trend_fetched_after_a_year_in_current_prices_says_they_changed() -> None:
    search = _UnitSearch()
    tools, ctx, _ = await _searched_us_total(search)
    last = {"unit": _CURRENT_USD, "by_default": True}
    ctx.state[ORCHESTRATOR_PRIOR_LEDGER_KEY] = {"money_shown": [last]}

    found = await tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(_TREND))

    assert found["unit_served"]["unit"] == _CONSTANT_2024
    now, before = found["prices_note"].split(", while ")
    assert "constant 2024" in now and "current" in before


async def test_no_surface_the_model_reads_names_a_defaulted_series() -> None:
    """A fetch served US total ODA in constant prices by default, through a
    series whose summary and frame view name it. Every surface the model
    reads, the fetch result and the same fetch replayed, the frames the turn
    holds, its readings and the next turn's ledger, names the part, and none
    names the series."""
    search = _UnitSearch()
    executor = _NamingExecutor()
    tools, ctx, _ = await _searched_parts(search, _US_TOTAL_ID, executor=executor)

    found = await tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(_TREND))
    again = await tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(_TREND))
    conversation = ConversationState(conversation_id="c1")
    keep_turn_records(conversation, ctx.state)
    conversation.close_turn(final_text="Here it is.")
    conversation.begin_turn()

    series = stored_copies(search)[0]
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


class _SummedExecutor(WideFrameExecutor):
    """A `WideFrameExecutor` whose frame holds the sum of the dataset fetched, under a
    variable named for that dataset, as dfo-apis names one."""

    async def __call__(self, *, tool: str, args: dict[str, Any], on_progress: Any = None):
        if tool == "get_data":
            self.variable = f"dcid:{args['spec_id']}"
            self.view["dimensions"][0]["values"] = [self.variable]
        return await super().__call__(tool=tool, args=args, on_progress=on_progress)


class _SummedFrames(HeldFrames):
    """`HeldFrames`, its rows under the variable `executor` fetched."""

    def __init__(self, executor: _SummedExecutor) -> None:
        super().__init__(providers=3)
        self.executor = executor

    def rows(self) -> list[dict[str, Any]]:
        return [{**row, "stat_var": self.executor.variable} for row in super().rows()]


@pytest.mark.parametrize("bound", [True, False], ids=["variable-named", "empty-select"])
async def test_a_chart_of_a_defaulted_sum_draws_by_the_variable_its_view_names(
    monkeypatch: pytest.MonkeyPatch, bound: bool
) -> None:
    """A fetch served in constant prices by default shows the frame's variable under the
    part's name, while its rows hold the served dataset's. A select of the name shown,
    and an empty one, draw the variable the rows hold, and the answer names the part's."""
    search = _UnitSearch()
    executor = _SummedExecutor(providers=3)
    monkeypatch.setattr(frame_rows, "get_frame_store", lambda: _SummedFrames(executor))
    tools, ctx, _ = await _searched_parts(search, _US_TOTAL_ID, executor=executor)
    found = await tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(_TREND))
    (shown,) = found["frames"][0]["view"]["dimensions"][0]["values"]
    assert shown == f"dcid:{_US_TOTAL_ID}" != executor.variable
    select = {"stat_var": shown, "financingRecipient": "country/KEN"} if bound else {}

    result = await tools["make_charts"](
        [_wide_chart(select_json=json.dumps(select)), _wide_chart(select_json='{"stat_var": "x"}')],
        ctx,
    )

    (intent, *_) = _intents(executor)
    drawn, refused = result["charts"]
    assert "error" not in drawn
    assert intent["select"]["stat_var"] == executor.variable
    assert "error" in refused
    assert executor.variable not in json.dumps(result)


async def test_a_replayed_refusal_names_the_unit_of_the_fetch_replaying_it() -> None:
    """The series a default chose holds no observations, so the part's first
    fetch is refused as `empty_result`, served in constant prices by
    default. The user then picks those prices for the part: the same fetch
    again replays the refusal with no unit served, since the user chose it."""
    search = _UnitSearch()
    executor = _SeriesExecutor(_US_TOTAL_ID, empty=True)
    tools, ctx, _ = await _searched_parts(search, _US_TOTAL_ID, executor=executor)
    first = await tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(_TREND))
    await _answered(ctx.state, search, {"kind": "unit", **_CONSTANT_2024})

    again = await tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(_TREND))

    assert (first["code"], first["unit_served"]["source"]) == ("empty_result", "default")
    assert (again["code"], again["same_data_as"]) == ("empty_result", _US_TOTAL_ID)
    assert "unit_served" not in again
    assert len(_fetched_ids(executor, search)) == 1


async def test_a_resolve_the_turn_has_no_time_for_serves_the_part_as_searched() -> None:
    """The turn has no time left to resolve the part in constant prices: the
    fetch serves it as searched, saying so, in place of a refusal to retry."""
    search = _UnitSearch(raises=NoTimeLeftError("no time left"))
    tools, ctx, executor = await _searched_us_total(search)

    found = await tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(_TREND))

    assert _fetched_ids(executor, search) == [_US_TOTAL_ID]
    assert found["frames"]
    assert found["unit_served"]["source"] == "default_refused"


class _WindowRefusingExecutor(FakeExecutor):
    """A `FakeExecutor` whose `get_data` refuses, not to retry, the copy `search`
    stored over a window starting in `start_year` of every dataset but `served`."""

    def __init__(self, served: str, *, start_year: int, search: _UnitSearch) -> None:
        super().__init__()
        self.served = served
        self.start_year = start_year
        self.search = search

    async def __call__(self, *, tool: str, args: dict[str, Any], on_progress: Any = None):
        if (
            tool == "get_data"
            and _asked(self.search, args) != self.served
            and _copy_window(self.search, args["spec_id"]).get("from") == self.start_year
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
    executor = _WindowRefusingExecutor(_US_TOTAL_ID, start_year=2010, search=search)
    tools, ctx, _ = await _searched_parts(search, _US_TOTAL_ID, executor=executor)
    refused = await tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(_TREND))
    later = {"window": {"kind": "range", "start_year": 2015, "end_year": 2022}}

    found = await tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(later))

    assert refused["unit_served"]["source"] == "default_refused"
    assert found["unit_served"]["source"] == "default_refused"
    assert _fetched_ids(executor, search)[-1] == _US_TOTAL_ID


async def test_a_trend_fetch_search_cannot_resolve_in_constant_prices_serves_current() -> None:
    """Search refuses the part in constant prices for good: the fetch serves
    it in current prices and says so, with the refusal's reason. The refusal
    is kept for the turn, so the same fetch again asks Search nothing and is
    answered from the first."""
    search = _UnitSearch(refusal={"code": "requested_option_unavailable"})
    tools, ctx, executor = await _searched_us_total(search)

    found = await tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(_TREND))
    again = await tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(_TREND))

    assert len(search.posted) == 1
    assert _fetched_ids(executor, search) == [_US_TOTAL_ID]
    served = found["unit_served"]
    assert {key: served[key] for key in ("unit", "source")} == {
        "unit": {"currency": "USD", "prices": "current"},
        "source": "default_refused",
    }
    assert "requested_option_unavailable" in served["reason"]
    assert (again["same_data_as"], again["unit_served"]) == (_US_TOTAL_ID, served)


async def test_a_trend_fetch_search_cannot_resolve_just_now_serves_the_part_for_the_turn() -> None:
    """Search cannot resolve the part in constant prices just now: the fetch
    serves the part as searched, saying so, and so does every later fetch
    of it this turn, Search asked nothing more. The next turn asks again. The reason
    names no refusal code, as the reason of a refusal for good does."""
    search = _UnitSearch(
        refusal={
            "code": "service_unavailable",
            "retry_mode": "retry_after_delay",
            "message": "busy",
        }
    )
    tools, ctx, executor = await _searched_us_total(search)

    found = await tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(_TREND))
    search.refusal = None
    again = await tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(_TREND))
    later = _next_turn(ConversationState(conversation_id="c1"), ctx.state, 2)
    await tools["search"](later, [{"variable": "US total ODA"}])
    next_turn = await tools["fetch"](_US_TOTAL_ID, later, edit=_edit(_TREND))

    assert (found["spec_id"], found["unit_served"]["source"]) == (_US_TOTAL_ID, "default_refused")
    assert "service_unavailable" not in found["unit_served"]["reason"]
    assert found["frames"]
    assert again["unit_served"]["source"] == "default_refused"
    assert next_turn["unit_served"]["source"] == "default"
    assert len(search.posted) == 2
    assert _fetched_ids(executor, search) == [_US_TOTAL_ID, stored_copies(search)[0]]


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


@pytest.mark.parametrize("source", ["default", "user"])
async def test_a_fetch_its_constant_prices_do_not_reach_is_read_in_current_ones_unless_chosen(
    source: Literal["default", "user"],
) -> None:
    """US total ODA was served in constant prices. Search refuses them over other facets: a
    default gives way there to current prices, saying why, and a unit the user chose is
    refused. A later fetch over the first facets is still served in constant prices."""
    search = _UnitSearch()
    tools, ctx, executor = await _searched_us_total(search)
    first = await tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(_TREND))
    if source == "user":
        user_prices(ctx.state, [_US_TOTAL_ID], first["unit_served"]["unit"])
    search.refusal = {"code": "requested_option_unavailable"}

    other = await tools["fetch"](
        _US_TOTAL_ID, ctx, edit=_edit({**_TREND, "facets": {"provenance": {"ref": "x/OECDDAC1"}}})
    )
    search.refusal = None
    later = await tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(_LATER_TREND))

    assert later["frames"] and _fetched_ids(executor, search)[-1] == _served_series(
        ctx.state, first
    )
    if source == "user":
        assert other["code"] == HarnessCode.UNIT_NOT_SERVED.value
        assert "frames" not in other
        assert _US_TOTAL_ID not in _fetched_ids(executor, search)
    else:
        assert other["unit_served"]["unit"] == {"currency": "USD", "prices": "current"}
        assert other["unit_served"]["reason"] and other["prices_note"]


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
    await tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(_TREND))

    other = await tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit({**_TREND, "facets": facets}))

    assert (other["spec_id"], other["code"]) == (_US_TOTAL_ID, HarnessCode.UNIT_NOT_SERVED.value)
    assert "frames" not in other
    assert _US_TOTAL_ID not in _fetched_ids(executor, search)


def _hold_other_provenance(search: _UnitSearch) -> str:
    """Hold US total ODA read from another provenance in `search`: a dataset of its own,
    its definition one provenance facet apart, which a scope's facets replace. Returns
    its id."""
    definition = {**US_TOTAL_DEFINITION, "facets": {"provenance": "provenance/ONEDAC2a"}}
    return search.hold(oda_dataset(minted_id(definition), definition))


async def test_a_value_facet_fetch_of_a_part_is_served_through_its_series() -> None:
    """A trend fetch of US total ODA binds its provenance by value, a string
    for `{"ref": ...}`: the series identity binds it, and the part is served
    in constant prices by default, as a later fetch over a ref facet is."""
    search = _UnitSearch()
    tools, ctx, executor = await _searched_us_total(search)
    by_value = {**_TREND, "facets": {"provenance": "provenance/OECDDAC1"}}

    found = await tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(by_value))
    later = await tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(_PROVENANCE_SCOPE))

    assert found["unit_served"]["source"] == later["unit_served"]["source"] == "default"
    (posted,) = _unit_requests(search)
    assert posted["set"]["facets"] == {"provenance": "provenance/OECDDAC1"}
    assert _US_TOTAL_ID not in _fetched_ids(executor, search)


async def test_a_first_fetch_naming_its_unit_decides_the_part_for_the_turn() -> None:
    """The first fetch of US total ODA names current US dollars in its scope
    and is served in them. A later fetch over several years this turn is
    served as searched too, with no unit read: one unit for the part."""
    search = _UnitSearch()
    tools, ctx, executor = await _searched_us_total(search)
    named = {**_TREND, "facets": {"unit": {"ref": "CurrencyUSD"}}}

    first = await tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(named))
    later = await tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(_LATER_TREND))

    assert "unit_served" not in first
    assert later["spec_id"] == _US_TOTAL_ID
    assert _unit_requests(search) == []
    assert _fetched_ids(executor, search) == [_US_TOTAL_ID, _US_TOTAL_ID]


class _EmptyFrom(FakeExecutor):
    """A `FakeExecutor` whose `get_data` of the copy `search` stored over a window
    starting at or after `year` of any dataset but `part` serves no observations."""

    def __init__(self, part: str, year: int, *, search: _UnitSearch) -> None:
        super().__init__()
        self.part = part
        self.year = year
        self.search = search

    async def __call__(self, *, tool: str, args: dict[str, Any], on_progress: Any = None):
        if (
            tool == "get_data"
            and _asked(self.search, args) != self.part
            and _copy_window(self.search, args["spec_id"]).get("from", 0) >= self.year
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
    executor = _EmptyFrom(_US_TOTAL_ID, 2022, search=search)
    tools, ctx, _ = await _searched_parts(search, _US_TOTAL_ID, executor=executor)
    await tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(_TREND))
    narrow = {"window": {"kind": "range", "start_year": 2022, "end_year": 2023}}

    empty = await tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(narrow))
    again = await tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(narrow))

    assert (empty["code"], again["code"]) == ("empty_result", "empty_result")
    assert empty["unit_served"]["source"] == "default"
    assert len(_fetched_ids(executor, search)) == 2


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
    executor = _EmptyFrom(_US_TOTAL_ID, 2010, search=search)
    tools, ctx, _ = await _searched_parts(search, _US_TOTAL_ID, executor=executor)

    empty = await tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(_TREND))

    assert (empty["code"], empty["unit_served"]["source"]) == ("empty_result", "default")
    assert _fetched_ids(executor, search) == [stored_copies(search)[0]]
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
            warning = {"code": "empty_result", "detail": f"{args['spec_id']} holds nothing"}
            return {"outcome": "ok", "rows": 0, "warnings": [warning]}
        return await super().__call__(tool=tool, args=args, on_progress=on_progress)


async def test_an_empty_series_refusal_names_the_part_never_the_series() -> None:
    """The series a default serves US total ODA through holds nothing, and
    apis' warning names it. The fetch's `empty_result` refusal names the
    part in its place, as every surface the model reads does."""
    search = _UnitSearch()
    executor = _EmptyNaming(_US_TOTAL_ID)
    tools, ctx, _ = await _searched_parts(search, _US_TOTAL_ID, executor=executor)

    empty = await tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(_TREND))

    series = stored_copies(search)[0]
    assert empty["code"] == "empty_result"
    assert _fetched_ids(executor, search) == [series]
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

    trend = await tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(_TREND))
    undecided = spec_price_decision(ctx.state, _US_TOTAL_ID)
    await _answered(ctx.state, search, {"kind": "unit", **_CONSTANT_2024})
    picked = await tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(_TREND))

    assert "unit_served" not in trend
    assert undecided is None
    assert _unit_requests(search)
    series = stored_copies(search)[-1]
    assert _fetched_ids(executor, search) == [_US_TOTAL_ID, series]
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
    the user picked, and the part's own unit cannot be read off its part: its active
    unit option states no unit and its unit name names no currency the harness reads.
    The unit it goes on in is not known, so no decision is written."""
    search = _UnitSearch(refusal={"code": "requested_option_unavailable"})
    held = search.search.datasets[_US_TOTAL_ID]
    names = [
        {**name, "node": "SomeUnit", "label": "Dollarz"} if name["kind"] == "unit" else name
        for name in held.part["names"]
    ]
    alternatives = [
        {key: value for key, value in row.items() if key != "params"} if row["active"] else row
        for row in held.part["alternatives"]
    ]
    search.hold(replace(held, part={**held.part, "names": names, "alternatives": alternatives}))
    _, ctx, _ = await _searched_parts(search, _US_TOTAL_ID)
    assert served_unit(ctx.state["orchestrator:specs"][_US_TOTAL_ID]) is None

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
    tools, ctx, _ = await _searched_parts(search, _US_TOTAL_ID, executor=executor)
    user_prices(ctx.state, [_US_TOTAL_ID], _CONSTANT_2024)

    found = await tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(_TREND))

    series = stored_copies(search)[0]
    assert _fetched_ids(executor, search) == [series]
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
    first = await tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(_TREND))
    picked = {"currency": "USD", "prices": "constant", "base_year": 2020}
    user_prices(ctx.state, [_US_TOTAL_ID], picked)

    again = await tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(_TREND))

    requested = [posted["set"]["unit"] for posted in _unit_requests(search)]
    assert requested == [_CONSTANT_2024, picked]
    series = stored_copies(search)
    assert len(set(series)) == 2
    assert _fetched_ids(executor, search) == series
    assert first["unit_served"]["source"] == "default"
    assert "unit_served" not in again


async def test_a_default_part_re_searched_with_its_prices_closed_stays_in_its_unit() -> None:
    """A trend fetch served US total ODA in constant prices by default. Route 7 then
    lists US dollars for the part with no constant basis, so its prices are no longer
    open: the next fetch still serves it in constant prices, through the series held,
    since the decision holds for every read of the part."""
    search = _UnitSearch()
    tools, ctx, executor = await _searched_us_total(search)
    first = await tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(_TREND))
    (usd,) = search.search.datasets[_US_TOTAL_ID].currencies
    closed = {key: value for key, value in usd.items() if key != "constant"}
    ctx.state[ORCHESTRATOR_CURRENCIES_KEY] = {
        **ctx.state.get(ORCHESTRATOR_CURRENCIES_KEY, {}),
        _US_TOTAL_ID: [closed],
    }
    assert _US_TOTAL_ID not in open_parts(ctx.state)

    again = await tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(_TREND))

    assert again["unit_served"]["source"] == "default"
    assert _served_series(ctx.state, again) == _served_series(ctx.state, first)
    assert _US_TOTAL_ID not in _fetched_ids(executor, search)


async def test_a_series_reused_by_its_link_in_a_later_turn_keeps_its_block() -> None:
    """Turn 1 served US total ODA through a series in constant prices. Turn 2
    fetches it again over the same facets through that series by its link,
    with no resolve, and holds the series' block, which a card drawn on it
    reads its changes from."""
    search = _UnitSearch()
    tools, first, _ = await _searched_us_total(search)
    found = await tools["fetch"](_US_TOTAL_ID, first, edit=_edit(_TREND))
    series = _served_series(first.state, found)
    later = _next_turn(ConversationState(conversation_id="c1"), first.state, 2)

    again = await tools["fetch"](_US_TOTAL_ID, later, edit=_edit(_TREND))

    assert _served_series(later.state, again) == series
    assert len(_unit_requests(search)) == 1
    assert series in later.state["orchestrator:specs"]


async def test_two_parts_one_series_serves_are_both_linked_to_it() -> None:
    """Two parts one provenance apart are fetched over the same provenance
    facet, so one series serves both in constant prices. `get_data` is called
    once, and the series is linked to each part."""
    search = _UnitSearch()
    other = _hold_other_provenance(search)
    tools, ctx, executor = await _searched_parts(search, _US_TOTAL_ID, other)

    first = await tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(_PROVENANCE_SCOPE))
    second = await tools["fetch"](other, ctx, edit=_edit(_PROVENANCE_SCOPE))

    series = _served_series(ctx.state, first)
    assert other != _US_TOTAL_ID
    assert first["unit_served"]["source"] == second["unit_served"]["source"] == "default"
    assert _fetched_ids(executor, search) == [series]
    assert {link["part"] for link in unit_defaults(ctx.state)[series]} == {_US_TOTAL_ID, other}


@pytest.mark.parametrize("code", ["definition_not_held", "upstream_version_changed"])
async def test_a_stale_series_is_resolved_again_in_the_same_fetch(code: str) -> None:
    """`get_data` refuses the series a first fetch resolved as not held or
    gone stale. The same fetch resolves it again and serves it in constant
    prices, and so does every later fetch of the part this turn."""
    search = _UnitSearch()
    executor = _SeriesSwitch(_US_TOTAL_ID, code=code, stale=1)
    tools, ctx, _ = await _searched_parts(search, _US_TOTAL_ID, executor=executor)

    found = await tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(_TREND))
    later = await tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(_LATER_TREND))

    series = stored_copies(search)[0]
    assert found["unit_served"]["source"] == later["unit_served"]["source"] == "default"
    assert len(search.posted) == 2
    assert _fetched_ids(executor, search) == [series, series, series]


async def test_a_headline_after_a_constant_trend_is_served_in_constant_prices() -> None:
    """A one-year fetch of a part a trend fetch served in constant prices
    follows that decision: the same series over the one year, Search asked
    nothing more."""
    search = _UnitSearch()
    tools, ctx, executor = await _searched_us_total(search)
    await tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(_TREND))

    headline = await tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(_ONE_YEAR))

    (series,) = stored_copies(search)
    assert headline["unit_served"]["source"] == "default"
    assert _fetched_ids(executor, search) == [series, series]


async def test_a_first_fetch_of_one_year_keeps_a_later_trend_as_searched() -> None:
    """A one-year fetch is the part's first: it decides the part is served
    as searched this turn, and a trend fetch after it is served in current
    prices, saying why, with Search asked nothing."""
    search = _UnitSearch()
    tools, ctx, executor = await _searched_us_total(search)

    headline = await tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(_ONE_YEAR))
    trend = await tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(_TREND))

    assert "unit_served" not in headline
    assert trend["unit_served"]["source"] == "default_refused"
    assert trend["unit_served"]["unit"] == {"currency": "USD", "prices": "current"}
    assert trend["unit_served"]["reason"]
    assert search.posted == []
    assert _fetched_ids(executor, search) == [_US_TOTAL_ID, _US_TOTAL_ID]


async def test_a_constant_default_lasts_the_conversation() -> None:
    """Turn 1 served US total ODA in constant prices. A typed turn 2's first
    fetch of it, over one year, is served in constant prices too."""
    search = _UnitSearch()
    tools, first, executor = await _searched_us_total(search)
    await tools["fetch"](_US_TOTAL_ID, first, edit=_edit(_TREND))
    second = _next_turn(ConversationState(conversation_id="c1"), first.state, 2)

    headline = await tools["fetch"](_US_TOTAL_ID, second, edit=_edit(_ONE_YEAR))

    assert headline["unit_served"]["source"] == "default"
    assert _US_TOTAL_ID not in _fetched_ids(executor, search)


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
    tools, ctx, _ = await _searched_parts(search, _US_TOTAL_ID, executor=executor)
    scopes = {"trend": _TREND, "headline": _ONE_YEAR}
    second = "headline" if first == "trend" else "trend"
    gate = search if first == "trend" else executor

    leading = asyncio.create_task(tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(scopes[first])))
    await gate.entered.wait()
    trailing = asyncio.create_task(tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(scopes[second])))
    await _settled()
    assert not trailing.done()
    search.release.set()
    executor.release.set()
    found = {first: await leading, second: await trailing}

    ids = _fetched_ids(executor, search)
    if first == "trend":
        (series,) = stored_copies(search)
        assert found["trend"]["unit_served"]["source"] == "default"
        assert found["headline"]["unit_served"]["source"] == "default"
        assert ids == [series, series]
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
        ("later-fails", 1, 2, "default_refused"),
        ("later-turn", 0, 1, "default"),
    ],
)
async def test_each_fetch_path_makes_the_calls_the_design_counts(
    path: str, resolves: int, fetched: int, source: str
) -> None:
    """The Search resolves and `get_data` calls of the fetch each path ends
    on: a first trend fetch, one whose series fails, and after a trend
    fetch served in constant prices a headline over the same facets, a fetch
    over new facets, one whose series fails, read as searched, and a later
    turn's first fetch over the same facets, served through the series the
    earlier turn resolved."""
    search = _UnitSearch()
    executor = _SeriesSwitch(_US_TOTAL_ID)
    tools, ctx, _ = await _searched_parts(search, _US_TOTAL_ID, executor=executor)
    if path.startswith("later"):
        await tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(_TREND))
    if path == "later-turn":
        ctx = _next_turn(ConversationState(conversation_id="c1"), ctx.state, 2)
    executor.refusing = path.endswith("fails")
    posted, calls = len(search.posted), len(_fetched_ids(executor, search))
    scope = {"later-headline": _ONE_YEAR, "later-new-facets": _PROVENANCE_SCOPE}.get(
        path, _PROVENANCE_SCOPE if path == "later-fails" else _TREND
    )

    found = await tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(scope))

    assert (len(search.posted) - posted, len(_fetched_ids(executor, search)) - calls) == (
        resolves,
        fetched,
    )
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
    tools, ctx, _ = await _searched_parts(search, _US_TOTAL_ID, executor=_UndescribedExecutor())

    found = await tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(_TREND))

    assert found["frames_unavailable"] == [f"{_US_TOTAL_ID} not held."]
    assert stored_copies(search)[0] not in json.dumps(found)


async def test_a_fetch_over_another_window_reads_route_5_s_copy_over_it() -> None:
    """A one-year fetch of US total ODA, a dataset over 2010 to 2023: one route 5 edit
    copies it over 2022, and `get_data` reads that copy as stored, with no scope."""
    search = _UnitSearch()
    tools, ctx, executor = await _searched_us_total(search)

    found = await tools["fetch"](_US_TOTAL_ID, ctx, edit=_edit(_ONE_YEAR))

    copy, _ = over_window(US_TOTAL_DEFINITION, (2022, 2022))
    windowed = window_edits(search)
    assert windowed == [
        {"base": _US_TOTAL_ID, "set": {"window": {"kind": "range", "from": 2022, "to": 2022}}}
    ]
    assert [args for tool, args in executor.calls if tool == "get_data"] == [{"spec_id": copy}]
    assert found["spec_id"] == _US_TOTAL_ID
    assert copy not in json.dumps(found)


_EVERY_YEAR_DEFINITION = {**US_TOTAL_DEFINITION, "window": {"kind": "all"}}


@pytest.mark.parametrize(
    ("definition", "window"),
    [
        (US_TOTAL_DEFINITION, {"kind": "range", "start_year": 2010, "end_year": 2023}),
        (_EVERY_YEAR_DEFINITION, {"kind": "all"}),
    ],
    ids=["its-own-range", "every-year"],
)
async def test_a_fetch_over_the_window_its_dataset_holds_posts_no_copy(
    definition: dict[str, Any], window: dict[str, Any]
) -> None:
    """A fetch over the window the dataset's definition states, such as every year on a
    dataset over every year, reads the dataset itself: no route 5 edit sets a window,
    and `get_data` is sent no scope."""
    search = _UnitSearch()
    dataset = search.hold(oda_dataset(minted_id(definition), definition))
    tools, ctx, executor = await _searched_parts(search, dataset)

    await tools["fetch"](dataset, ctx, edit=_edit({"window": window}))

    assert window_edits(search) == []
    reads = [args for tool, args in executor.calls if tool == "get_data"]
    assert reads
    assert all("scope" not in args for args in reads), reads


def _recorded_yearly_chart() -> dict[str, Any]:
    """The recorded turn that charted ODA to Ghana from 2015 to 2022 on a search of 2022
    alone: the three datasets it read, the version and the drawn card."""
    path = Path(__file__).parents[1] / "fixtures/turn/years_of_a_priced_dataset.json"
    return json.loads(path.read_text())


class _RecordedEdits(_UnitSearch):
    """`_UnitSearch` holding the recorded datasets of ODA to Ghana. An edit of one that the
    recording lacks stores the dataset described as the recording describes one in the same
    prices, over the years and recipient the edit sets. With `held`, each dataset states
    its series hold data over those years, whatever years it reads."""

    def __init__(self, recorded: Mapping[str, Any], *, held: tuple[int, int] | None = None) -> None:
        super().__init__()

        def part(stored: dict[str, Any]) -> dict[str, Any]:
            return stored if held is None else with_years_held(stored, *held)

        self.searched, self.priced, self.copied = (
            self.hold(
                StubDataset(**{**one, "made_by": tuple(one["made_by"]), "part": part(one["part"])})
            )
            for one in recorded["datasets"]
        )

    @override
    def __call__(self, body: Mapping[str, Any]) -> StubDataset | Mapping[str, Any] | None:
        base = self.search.datasets[body["base"]]
        definition = _set_on(base.definition, body.get("set") or {}, body.get("clear") or ())
        dataset = minted_id(definition)
        part = copy.deepcopy(dict(base.part))
        if "unit" in (body.get("set") or {}):
            part = copy.deepcopy(dict(self.search.datasets[self.priced].part))
        part["dataset"] = {"id": dataset, "href": f"/v2/datasets/{dataset}"}
        window = definition["window"]
        part["coverage"] |= {"from": window["from"], "to": window["to"]}
        (place,) = definition["roles"]["recipient"]
        for name in part["names"]:
            if name["kind"] == "recipient":
                name |= {"node": place, "label": place.removeprefix("country/")}
        return StubDataset(part=part, definition=definition, made_by=(dict(body),))


_GHANA_YEARS = {"window": {"kind": "range", "start_year": 2015, "end_year": 2022}}
_TO_KENYA = {"entities": {"recipient": ["country/KEN"]}}
_BY_METHOD = {"facets": {"measurementMethod": {"ref": "dcAggregate/Sum"}}}
_IN_CURRENT = {"currency": "USD", "prices": "current"}


@pytest.mark.parametrize(
    ("scope", "unit", "years", "place"),
    [
        pytest.param(_GHANA_YEARS, _CONSTANT_2024, (2015, 2022), "country/GHA", id="years-priced"),
        pytest.param(
            {"window": {"kind": "range", "start_year": 2021, "end_year": 2021}},
            _IN_CURRENT,
            (2021, 2021),
            "country/GHA",
            id="years",
        ),
        pytest.param(_TO_KENYA, _IN_CURRENT, (2022, 2022), "country/KEN", id="places"),
        pytest.param(
            {**_GHANA_YEARS, **_TO_KENYA},
            _CONSTANT_2024,
            (2015, 2022),
            "country/KEN",
            id="places-priced",
        ),
        pytest.param(_BY_METHOD, _IN_CURRENT, (2022, 2022), "country/GHA", id="facets"),
        pytest.param(
            {**_GHANA_YEARS, **_BY_METHOD},
            _CONSTANT_2024,
            (2015, 2022),
            "country/GHA",
            id="facets-priced",
        ),
    ],
)
@pytest.mark.parametrize("held", [None, (1990, 2023)], ids=["its-own-years", "years-held"])
async def test_a_card_drawn_on_an_edited_fetch_offers_the_changes_of_the_data_it_draws(
    scope: dict[str, Any],
    unit: dict[str, Any],
    years: tuple[int, int],
    place: str,
    held: tuple[int, int] | None,
) -> None:
    """ODA to Ghana was found over 2022 alone in an earlier turn. A fetch under an edit
    reads route 5's copy, of the series in constant prices over several years. The card
    drawn on the copy offers currencies, years and places of that copy, in its prices, its
    donor too, which is the published total of official donors, and
    no search is said to have found it. The years are every one its series hold where the
    copy states them (`held`), else the copy's own. A change of its years then reads an edit
    of the copy, so it keeps the prices shown."""
    recorded = _recorded_yearly_chart()
    search = _RecordedEdits(recorded, held=held)
    tools, first, executor = await _searched_parts(search, search.searched)
    conversation = ConversationState(conversation_id="c1")
    ctx = _next_turn(conversation, first.state, 2)

    found = await tools["fetch"](search.searched, ctx, edit=_edit(scope))

    (read,) = [args for tool, args in executor.calls if tool == "get_data"]
    copied = read["spec_id"]
    assert (copied == search.copied) is (scope == _GHANA_YEARS)
    assert copied not in json.dumps(found)
    assert copied not in ctx.state.get(ORCHESTRATOR_SPECS_KEY, {})
    keep_turn_records(conversation, ctx.state)
    version, component = recorded["version"], recorded["card"]
    version["dataset"]["id"] = copied
    component["provenance"]["inputs"][0]["spec_id"] = copied
    component["fact_summary"]["window"] = {"start": str(years[0]), "end": str(years[1])}
    frame = {"spec_id": copied, "content_version": version["id"]}
    manifest = {"version": version, "frame_ref": frame, "role_keys": [], "stat_var_count": 1}
    lineage = CardLineage(
        component["component_id"],
        (copied, version["id"]),
        (ProvenanceInput(copied, version["id"], manifest, requested_spec(read)),),
    )
    blocks = card_unit.ConversationBlocks(
        conversation.turn.specs, conversation.turns, definitions=conversation.held_definition
    )
    card = card_unit.unit_card(component, lineage, blocks)
    assert card is not None
    block = blocks.get(card.spec_id)
    card = card_unit.encoded(card, block, intent=recorded["intent"], component=component)

    offered_units = changes_.card_unit_change(card, block)
    changes = changes_.card_changes(
        card, block, fact_summary=component["fact_summary"], places=True
    )

    assert offered_units is not None
    assert changes is not None
    assert offered_units.spec_id == changes.spec_id == card.drawn == copied
    assert offered_units.offer.start.model_dump(mode="json", exclude_none=True) == unit
    assert [
        (offer.role, [place.id for place in offer.chosen]) for offer in changes.places or ()
    ] == [("destination", [place]), ("origin", ["DACOfficialDonors"])]
    if held is None and years[0] == years[1]:
        assert changes.window is None
        return
    assert changes.window is not None
    assert (changes.window.start_year, changes.window.end_year) == years
    assert (changes.window.first_year, changes.window.last_year) == (held or years)

    start = 2018 if held is None else 2000
    moved = await _years_changed(search, conversation, component, card, (start, 2021))

    assert moved["roles"]["recipient"] == [place]
    assert moved["window"] == {"kind": "range", "from": start, "to": 2021}
    # The recorded dataset is served in current dollars, which its definition leaves unsaid.
    assert moved.get("unit", _IN_CURRENT) == unit


async def _years_changed(
    search: _UnitSearch,
    conversation: ConversationState,
    component: Mapping[str, Any],
    card: card_unit.UnitCard,
    years: tuple[int, int],
) -> dict[str, Any]:
    """The definition of the dataset a change of `card`, drawn as `component`, to `years`
    reads through the price gate, as the user's change of the card does."""
    component_id = component["component_id"]
    canvas = CompositionManifest(
        composition_id="cps_1",
        revision=1,
        actor=CompositionActor.MODEL,
        blocks=[
            CompositionBlock(
                component_id=component_id, revision=1, type="line_chart", title="ODA to Ghana"
            )
        ],
        counts=CompositionCounts(all=1, stats=0, tables=0, charts=1, notes=0),
    )
    entry = {
        card_unit.CARD_UNIT_KEY: card.as_json(),
        "fact_summary": component["fact_summary"],
        "type": "line_chart",
    }
    pick = ApplyChange(
        component_id=component_id,
        spec_id=card.spec_id,
        change=WindowChange(kind="window", start_year=years[0], end_year=years[1]),
    )
    move = await moves.change_move(
        canvas,
        {component_id: entry},
        conversation.turn.specs,
        conversation.turns,
        "c1",
        pick,
        reader=None,
        definitions=conversation.held_definition,
    )
    assert isinstance(move, moves.ChangeMove), move
    read = await read_change(search, move, conversation)
    assert isinstance(read, Read)
    executor = FakeExecutor()
    gated = await gated_fetch(search, executor, conversation, move, move.card, read, None)
    assert not isinstance(gated, str), gated
    (sent,) = [args for tool, args in executor.calls if tool == "get_data"]
    return search.definition(sent["spec_id"])
