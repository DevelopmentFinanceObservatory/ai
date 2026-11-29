"""The `Next:` line `get_data` appends to its digest, over recorded manifests."""

from __future__ import annotations

import asyncio
import copy
import io
import json
import logging
import re
import threading
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx2
import jsonschema
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest
from common import next_moves
from common.breakdown_labels import NO_LABELS, CellLabels
from common.call_limit import CallDeadline
from common.logging import JSON_FIELDS
from common.next_moves import JevSettings, jev_settings
from common.row_budget import RowBudget
from data_mcp import frame_materialisation, get_data_tool
from data_mcp.definition_store import StoredDefinition, canonicalize, spec_id_for
from data_mcp.frame_materialisation import (
    NEXT_LINE_FACTS_FAILED,
    NEXT_LINE_FACTS_SKIPPED,
    NEXT_LINE_FACTS_SLOW,
    UNREAD_TABLE_FACTS,
    MaterialisationOutcome,
    TableFacts,
    _read_outcome,
    _read_table_facts,
    frame_from_parquet_bytes,
    pooling_refused_by_role,
    table_facts,
)
from data_mcp.manifest import Manifest
from dfo_analysis_engine.place_type import UNTYPED
from fastmcp.client.client import CallToolResult

from .net_guard import no_network  # noqa: F401 -- imported for its autouse fixture
from .test_client import text_of
from .test_get_data_tool import _call_get_data, _StubStore, mint_pair

_FIXTURES = Path(__file__).parent / "fixtures"
_COMPOSITE = json.loads((_FIXTURES / "mint_composite_kenya_education.json").read_text())
_EVERY_PARTY = json.loads((_FIXTURES / "mint_crs_health_every_party.json").read_text())

_MANIFESTS: dict[str, dict[str, Any]] = {
    "kenya-education-composite": _COMPOSITE,
    "crs-health-every-party": _EVERY_PARTY["kinds"]["manifest"],
}


_KINDS_FRAME = (_FIXTURES / "mint_crs_health_every_party_kinds.parquet").read_bytes()


def _parquet(table: pa.Table) -> bytes:
    out = io.BytesIO()
    pq.write_table(table, out)
    return out.getvalue()


def _kenya_frame() -> bytes:
    """No frame is recorded for the Kenya mint, so this one states what reading it would:
    the manifest's 36 rows, its 18 series over 2020 and 2021, one provider, one
    recipient, and the composite's one provenance and unit."""
    rows = _COMPOSITE["coverage"]["rows"]
    series = _COMPOSITE["series_count"]
    return _parquet(
        pa.table(
            {
                "stat_var": [f"dcid:Member{at % series}" for at in range(rows)],
                "financingProvider": ["dac/donors"] * rows,
                "financingRecipient": ["country/KEN"] * rows,
                "time_period": ["2020"] * series + ["2021"] * (rows - series),
                "value": [1.0] * rows,
                "unit": ["USD"] * rows,
                "measurementMethod": pa.nulls(rows, pa.string()),
                "provenance": ["provenance/ONEBilateralAndImputedMultilateral"] * rows,
                "status": pa.nulls(rows, pa.string()),
            }
        )
    )


_FRAMES = {
    _COMPOSITE["definition"]["spec_id"]: _kenya_frame(),
    _EVERY_PARTY["kinds"]["manifest"]["definition"]["spec_id"]: _KINDS_FRAME,
}


def _outcome_for(
    manifest: Manifest, frame_bytes: bytes, *, degraded: bool = False
) -> MaterialisationOutcome:
    """What reading `frame_bytes` gives, registered or degraded at the store write."""
    frame = frame_from_parquet_bytes(frame_bytes)
    outcome = _read_outcome(
        frame,
        ref=mint_pair(manifest),
        attempts=1,
        degraded_reason="store_write" if degraded else None,
        table_facts=table_facts(frame.table),
    )
    return replace(outcome, frame_ref=mint_pair(manifest))


def _materialising(frame_bytes: bytes | None = None, *, degraded: bool = False) -> Any:
    """`materialise_and_register` reading `frame_bytes`, else the recorded frame of the
    manifest's spec."""

    async def materialise(*, manifest: Manifest, **_: Any) -> MaterialisationOutcome:
        held = _FRAMES[manifest.definition.spec_id] if frame_bytes is None else frame_bytes
        return _outcome_for(manifest, held, degraded=degraded)

    return materialise


@pytest.fixture(autouse=True)
def _stub_materialise_and_register(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(get_data_tool, "materialise_and_register", _materialising())


async def _get_data(manifest: Mapping[str, Any], **arguments: object) -> CallToolResult:
    """`get_data` against a mint answering `manifest`, a recorded one."""
    identity = manifest["definition"]["identity"]
    canonical_bytes = canonicalize(identity)
    stored = StoredDefinition(
        spec_id=manifest["definition"]["spec_id"], schema_version=1, canonical_bytes=canonical_bytes
    )
    assert spec_id_for(canonical_bytes) == stored.spec_id

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/datasets":
            return httpx2.Response(200, json=copy.deepcopy(dict(manifest)))
        return httpx2.Response(404, json={})

    result = await _call_get_data(
        handler, _StubStore(stored), {"spec_id": stored.spec_id, **arguments}
    )
    assert result.is_error is False, result.structured_content
    return result


# The line each recorded frame ends with, `{ref}` standing for its frame reference as the
# digest names it. The Kenya frame holds one provider and one recipient, so no role ranks,
# and 18 StatVars, so nothing sums or grows. The every-party frame holds 3 providers and
# 43 recipients in one year and one unit. Two roles vary, so no rank is a complete call.
# Neither recording states move facts, so neither says its values add up, and neither
# offers an aggregate or a share_of.
_EXPECTED = {
    "kenya-education-composite": "Next: compare, filter, write_component",
    "crs-health-every-party": "Next: compare, filter, write_component",
}


@pytest.mark.parametrize("name", list(_MANIFESTS))
async def test_a_get_data_digest_ends_with_the_tier_one_line_of_its_frame(name: str) -> None:
    result = await _get_data(_MANIFESTS[name])

    assert result.structured_content is not None
    ref = json.dumps(result.structured_content["frame_ref"], separators=(",", ":"))
    assert text_of(result).endswith("\n\n" + _EXPECTED[name].format(ref=ref))


@pytest.mark.parametrize("blank", ["", "   ", "\n\t"])
async def test_a_blank_goal_gives_the_frame_and_digest_an_absent_goal_does(blank: str) -> None:
    manifest = _MANIFESTS["kenya-education-composite"]
    absent = await _get_data(manifest)
    blanked = await _get_data(manifest, goal=blank)

    assert text_of(blanked) == text_of(absent)
    assert blanked.structured_content == absent.structured_content


async def test_a_goal_reorders_the_line_and_appears_nowhere_in_the_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = _MANIFESTS["crs-health-every-party"]
    goal = "which donor-xyzzy gave the most"
    questions: list[dict[str, Any]] = []

    def jev(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        questions.append(body)
        # Score `filter` above every other move.
        return httpx2.Response(
            200,
            json={
                "answers": {
                    verb: {"noul": 0.9 if verb == "filter" else 0.1} for verb in body["questions"]
                }
            },
        )

    client = httpx2.AsyncClient(transport=httpx2.MockTransport(jev))

    async def shared() -> httpx2.AsyncClient:
        return client

    monkeypatch.setattr(next_moves, "_shared_client", shared)
    monkeypatch.setattr(
        get_data_tool, "jev_settings", lambda: JevSettings(dfo_jev_api_key="test-key")
    )
    plain = await _get_data(manifest)
    asked = await _get_data(manifest, goal=goal)

    assert len(questions) == 1
    assert questions[0]["state"]["user_question"] == goal
    assert goal not in text_of(asked)
    assert goal not in json.dumps(asked.structured_content)
    assert goal not in questions[0]["state"]["frame_digest"]
    body, line = text_of(asked).rsplit("\n\n", 1)
    assert body == text_of(plain).rsplit("\n\n", 1)[0]
    assert line == "Next: filter, compare, write_component"
    assert asked.structured_content == plain.structured_content


async def test_the_next_line_waits_within_the_calls_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[CallDeadline | None] = []
    started = get_data_tool.start_next_line

    async def recording(*args: Any, deadline: CallDeadline | None, **kwargs: Any) -> Any:
        seen.append(deadline)
        return await started(*args, deadline=deadline, **kwargs)

    monkeypatch.setattr(get_data_tool, "start_next_line", recording)
    await _get_data(_MANIFESTS["crs-health-every-party"], goal="top recipients")

    [deadline] = seen
    assert deadline is not None
    assert deadline.remaining() > 0


def _adding_up(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """`manifest` with move facts stating its values add up across entities and no
    complete period, so its line offers the sums and no rank or growth year."""
    served = [manifest["coverage"]["window"]["end_year"]]
    return {
        **copy.deepcopy(dict(manifest)),
        "move_facts": _move_facts(served, complete_through=None, additive=True),
    }


def _with_recipient_kind(kind: str) -> bytes:
    """The recorded kinds frame with one recipient's kind cell replaced by `kind`."""
    table = pq.read_table(io.BytesIO(_KINDS_FRAME))
    column = "financingRecipient_party_kind"
    cells = table.column(column).to_pylist()
    cells[0] = kind
    out = io.BytesIO()
    pq.write_table(
        table.set_column(table.schema.get_field_index(column), column, pa.array(cells)), out
    )
    return out.getvalue()


async def test_recipients_mixing_countries_and_regions_pool_by_their_party_kind(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The recorded frame's 43 recipients are countries and DAC regional residuals, each
    # with a kind, so the verb layer pools them and the line offers share_of.
    monkeypatch.setattr(get_data_tool, "materialise_and_register", _materialising(_KINDS_FRAME))

    text = text_of(await _get_data(_adding_up(_EVERY_PARTY["kinds"]["manifest"])))

    line = text.rsplit("\n\n", 1)[1]
    assert line == "Next: aggregate, compare, share_of, filter, write_component"


async def test_a_recipient_with_no_kind_blocks_the_calls_that_pool_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        get_data_tool,
        "materialise_and_register",
        _materialising(_with_recipient_kind(UNTYPED)),
    )

    text = text_of(await _get_data(_adding_up(_EVERY_PARTY["kinds"]["manifest"])))

    line = text.rsplit("\n\n", 1)[1]
    assert line == "Next: aggregate, compare, filter, write_component"


@pytest.mark.parametrize(
    ("types", "refused"),
    [
        (["Country", "Country,Place"], False),
        (["Country", "UNGeoRegion"], True),
        (["Country", UNTYPED], True),
    ],
    ids=["countries", "country-and-region", "untyped-place"],
)
def test_a_place_role_is_refused_when_its_places_share_no_level(
    types: list[str], refused: bool
) -> None:
    table = pa.table(
        {
            "stat_var": ["dcid:Population"] * 2,
            "observationAbout": ["country/KEN", "wikidataId/Q1"],
            "observationAbout_type": types,
            "time_period": ["2024", "2024"],
            "value": [1.0, 2.0],
        }
    )

    assert pooling_refused_by_role(table) == {"observationAbout": refused}


def test_two_parties_without_their_kind_column_are_refused() -> None:
    # The engine refuses `place_levels_mixed` on such a role, as analysis-mcp's line
    # assumes (`common.place_type.pooling_refused_by_columns`).
    table = pa.table(
        {
            "stat_var": ["dcid:ODA"] * 2,
            "financingProvider": ["dac/USA", "dac/FRA"],
            "time_period": ["2024", "2024"],
            "value": [1.0, 2.0],
        }
    )

    assert pooling_refused_by_role(table) == {"financingProvider": True}


# A frame of every column `table_facts` reads: a whole total beside two donors, which
# refuses, a member and a residual recipient, countries of one level, two calendar years,
# and one provenance beside a null, which the engine's `_resolve_facets` passes.
_FACTS_TABLE = pa.table(
    {
        "stat_var": ["dcid:ODA"] * 4,
        "financingProvider": ["dac/USA", "dac/FRA", "dac/DAC", "dac/USA"],
        "financingProvider_party_kind": ["party", "party", "total", "party"],
        "financingProvider_party_whole": ["false", "false", "true", "false"],
        "financingRecipient": ["country/KEN", "dac/AfricaRegional"] * 2,
        "financingRecipient_party_kind": ["party", "residual"] * 2,
        "observationAbout": ["country/KEN", "country/GHA"] * 2,
        "observationAbout_type": ["Country", "Country,Place"] * 2,
        "time_period": ["2020", "2021"] * 2,
        "value": [1.0, 2.0, 3.0, 4.0],
        "provenance": ["dc/p", None, "dc/p", "dc/p"],
        "measurementMethod": pa.nulls(4, pa.string()),
    }
)
_FACTS = TableFacts(
    pooling_refused={
        "financingProvider": True,
        "financingRecipient": False,
        "observationAbout": False,
    },
    calendar_years=True,
    facets_uniform=True,
    period_count=2,
    # No 2020 entity, a donor, recipient and place together, holds rows in 2021.
    growth_ends=("2020", frozenset({"2020"})),
)


def _recoded(table: pa.Table, column: str, cells: pa.ChunkedArray) -> pa.Table:
    return table.set_column(table.schema.get_field_index(column), column, cells)


def _dictionary(column: str) -> pa.Table:
    return _recoded(_FACTS_TABLE, column, _FACTS_TABLE.column(column).dictionary_encode())


@pytest.mark.parametrize(
    "table",
    [
        pytest.param(_FACTS_TABLE, id="strings"),
        *(
            pytest.param(_dictionary(column), id=f"dictionary-{column}")
            for column in _FACTS_TABLE.schema.names
            if column not in {"value", "measurementMethod"}
        ),
        pytest.param(
            _recoded(
                _FACTS_TABLE,
                "financingProvider_party_whole",
                pa.chunked_array([pa.array([False, False, True, False])]),
            ),
            id="boolean-whole",
        ),
        pytest.param(
            _recoded(_FACTS_TABLE, "measurementMethod", pa.chunked_array([pa.nulls(4)])),
            id="null-typed-facet",
        ),
    ],
)
def test_table_facts_read_every_column_encoding_alike(table: pa.Table) -> None:
    assert table_facts(table) == _FACTS


@pytest.mark.parametrize(
    ("period", "calendar"),
    [("2025", True), ("²⁰²⁵", False), ("٢٠٢٥", False), ("2025-03", False)],
    ids=["ascii", "superscript", "arabic-indic", "monthly"],
)
def test_calendar_years_follow_the_one_calendar_year_rule(period: str, calendar: bool) -> None:
    table = _recoded(_FACTS_TABLE, "time_period", pa.chunked_array([[period] * 4]))
    assert table_facts(table).calendar_years is calendar


async def test_the_facts_are_read_off_the_event_loop_under_the_claim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = frame_from_parquet_bytes(_KINDS_FRAME)
    rows = frame.table.num_rows
    budget = RowBudget(max_rows=rows)
    seen: list[tuple[bool, int]] = []
    read = frame_materialisation.table_facts

    def recording(table: pa.Table) -> TableFacts:
        seen.append((threading.current_thread() is threading.main_thread(), budget.in_flight))
        return read(table)

    monkeypatch.setattr(frame_materialisation, "table_facts", recording)
    ref = mint_pair(Manifest.model_validate(_EVERY_PARTY["kinds"]["manifest"]))
    with budget.claim(rows) as claim:
        facts = await _read_table_facts(frame, ref=ref, claim=claim)

    assert facts == read(frame.table)
    assert seen == [(False, rows)]


@pytest.mark.parametrize(
    ("deadline_s", "code"),
    [(0.0, NEXT_LINE_FACTS_SKIPPED), (None, NEXT_LINE_FACTS_SLOW)],
    ids=["no-time-left", "slower-than-the-budget"],
)
async def test_facts_with_no_time_to_read_are_unread_and_say_why(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    deadline_s: float | None,
    code: str,
) -> None:
    frame = frame_from_parquet_bytes(_KINDS_FRAME)
    ref = mint_pair(Manifest.model_validate(_EVERY_PARTY["kinds"]["manifest"]))
    budget = RowBudget(max_rows=frame.table.num_rows)
    released = threading.Event()
    started: list[bool] = []

    def slow(table: pa.Table) -> TableFacts:
        started.append(True)
        released.wait(1.0)
        return _FACTS

    monkeypatch.setattr(frame_materialisation, "table_facts", slow)
    monkeypatch.setattr(frame_materialisation, "TABLE_FACTS_BUDGET_S", 0.05)
    deadline = None if deadline_s is None else CallDeadline.after(deadline_s)
    try:
        with (
            caplog.at_level(logging.WARNING, logger=frame_materialisation.__name__),
            budget.claim(frame.table.num_rows) as claim,
        ):
            facts = await _read_table_facts(frame, ref=ref, claim=claim, deadline=deadline)
    finally:
        released.set()

    assert facts is UNREAD_TABLE_FACTS
    assert [r.getMessage() for r in caplog.records] == [code]
    assert started == ([] if code == NEXT_LINE_FACTS_SKIPPED else [True])


@pytest.mark.parametrize(
    "error",
    [pa.ArrowNotImplementedError("Unsupported cast from struct to utf8"), RuntimeError("bug")],
    ids=["arrow", "any-other"],
)
async def test_a_frame_whose_facts_fail_registers_without_a_line(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, error: Exception
) -> None:
    def unreadable(table: pa.Table) -> TableFacts:
        raise error

    monkeypatch.setattr(frame_materialisation, "table_facts", unreadable)
    frame = frame_from_parquet_bytes(_KINDS_FRAME)
    ref = mint_pair(Manifest.model_validate(_EVERY_PARTY["kinds"]["manifest"]))
    budget = RowBudget(max_rows=frame.table.num_rows)

    with caplog.at_level(logging.WARNING, logger=frame_materialisation.__name__):
        with budget.claim(frame.table.num_rows) as claim:
            facts = await _read_table_facts(frame, ref=ref, claim=claim)
        outcome = _read_outcome(frame, ref=ref, attempts=1, table_facts=facts)

    assert (outcome.status, outcome.table_facts) == ("registered", None)
    assert [r.getMessage() for r in caplog.records] == [NEXT_LINE_FACTS_FAILED]
    assert budget.in_flight == 0


# `_every_party_over`'s default `complete_through`: the last year it serves.
_LAST_SERVED = "last-served"


def _move_facts(
    served: Sequence[int], *, complete_through: str | None, additive: bool | None = True
) -> dict[str, Any]:
    """Move facts as dfo-apis states them on a mint manifest, over the `served` years
    (`datasets_api.manifest_models.MoveFactsModel`), complete through `complete_through`
    and `additive` across entities, as a flow's amounts are. The line reads only those
    two."""
    return {
        "periods": {
            "count": len(served),
            "first": str(served[0]),
            "last": str(served[-1]),
            "complete_through": complete_through,
        },
        "units": 1,
        "stat_vars": 1,
        "facets_uniform": True,
        "additive_across_entities": additive,
        "dimensionless": None,
        "ordinal": False,
        "composed_unit": False,
        "summed_read": None,
        "sum_all": None,
        "roles": [],
    }


def _every_party_over(
    years: Sequence[int],
    *,
    served: Sequence[int] | None = None,
    unit: str = "CurrencyUSD",
    provider: str | None = None,
    held_back: Sequence[Mapping[str, Any]] = (),
    complete_through: str | None = _LAST_SERVED,
    additive: bool | None = True,
) -> tuple[dict[str, Any], bytes]:
    """The recorded every-party mint and its kinds frame, its rows repeated for each of
    `served` (all of `years` when `None`) in `unit`, kept to `provider` when one is
    named, and the manifest's coverage counting that frame over a window of `years`.

    The manifest's `move_facts` state `complete_through`, by default the last served
    year, as dfo-apis states it for a frame that serves no partial or projected year,
    and `additive`, and the manifest states no move facts when `complete_through` is
    `None`, as a dfo-apis without them answers."""
    table = pq.read_table(io.BytesIO(_KINDS_FRAME))
    if provider is not None:
        table = table.filter(pc.equal(table.column("financingProvider"), provider))
    table = table.set_column(
        table.schema.get_field_index("unit"), "unit", pa.array([unit] * table.num_rows)
    )
    served = list(years if served is None else served)
    column = table.schema.get_field_index("time_period")
    table = pa.concat_tables(
        table.set_column(column, "time_period", pa.array([str(year)] * table.num_rows))
        for year in served
    )
    manifest = copy.deepcopy(_EVERY_PARTY["kinds"]["manifest"])
    coverage = manifest["coverage"]
    coverage["rows"] = table.num_rows
    counts = {
        "financingProvider": len(table.column("financingProvider").unique()),
        "financingRecipient": len(table.column("financingRecipient").unique()),
        "years": len(served),
    }
    for dimension in coverage["dimensions"]:
        dimension["count"] = counts[dimension["label"]]
    coverage["window"] = {**coverage["window"], "start_year": years[0], "end_year": years[-1]}
    coverage["held_back"] = list(held_back)
    if complete_through is not None:
        through = str(served[-1]) if complete_through == _LAST_SERVED else complete_through
        manifest["move_facts"] = _move_facts(served, complete_through=through, additive=additive)
    for facet in manifest["trace"]["facets"]:
        if facet["axis"] == "unit":
            facet["ref"] = unit
    return manifest, _parquet(table)


async def _line_of(
    monkeypatch: pytest.MonkeyPatch, manifest: Mapping[str, Any], frame: bytes
) -> str:
    monkeypatch.setattr(get_data_tool, "materialise_and_register", _materialising(frame))
    text = text_of(await _get_data(manifest))
    return text.rsplit("\n\n", 1)[1]


async def test_a_multi_year_frame_with_enrichment_columns_offers_growth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The kind, class and whole columns are no roles, so every role count is known.
    manifest, frame = _every_party_over([2023, 2024, 2025])

    line = await _line_of(monkeypatch, manifest, frame)

    assert (
        "growth(frame_ref=" in line
        and 'window_start="2023", window_end="2025", '
        'entity_by=["financingProvider","financingRecipient"])'
        in line
    )


@pytest.mark.parametrize(
    ("unit", "expected"),
    [
        (
            "CurrencyUSD",
            'rank_by=["financingRecipient"], aggregation="sum", window_start="2025",'
            ' window_end="2025", limit=10)'
            " · also: aggregate, compare, share_of, filter, write_component",
        ),
        (
            "Percent",
            'rank_by=["financingRecipient"], aggregation="sum", window_start="2025",'
            ' window_end="2025", limit=10) · also: compare, filter, write_component',
        ),
    ],
    ids=["usd", "percent"],
)
async def test_a_percent_frame_offers_no_sum_or_share_of_it(
    monkeypatch: pytest.MonkeyPatch, unit: str, expected: str
) -> None:
    # Austria's 35 recipients in 2025. The dollar frame names an aggregate, and a sum or
    # share of shares means nothing.
    manifest, frame = _every_party_over([2025], unit=unit, provider="country/AUT")

    monkeypatch.setattr(get_data_tool, "materialise_and_register", _materialising(frame))
    result = await _get_data(manifest)

    assert result.structured_content is not None
    ref = json.dumps(result.structured_content["frame_ref"], separators=(",", ":"))
    line = text_of(result).rsplit("\n\n", 1)[1]
    assert line == f"Next: rank(frame_ref={ref}, " + expected.format(ref=ref)


_CRS_PARTIAL_2025 = {
    "kind": "partial",
    "source": "dfo/crs",
    "source_name": "OECD CRS",
    "start_year": 2025,
    "end_year": 2025,
}
_WEO_PROJECTED = {
    "kind": "projected",
    "served": True,
    "source": "dfo/weo",
    "source_name": "IMF WEO",
    "start_year": 2026,
    "end_year": 2027,
}


@pytest.mark.parametrize(
    ("years", "served", "held_back", "complete_through", "last"),
    [
        ([2023, 2024, 2025], [2023, 2024], [_CRS_PARTIAL_2025], "2024", "2024"),
        ([2023, 2024, 2025], None, [{**_CRS_PARTIAL_2025, "served": True}], "2024", "2024"),
        ([2023, 2024, 2025, 2026, 2027], None, [_WEO_PROJECTED], "2025", "2025"),
    ],
    ids=["partial-held-back", "partial-served", "projected-served"],
)
async def test_rank_and_growth_end_in_the_last_complete_served_year(
    monkeypatch: pytest.MonkeyPatch,
    years: list[int],
    served: list[int] | None,
    held_back: list[dict[str, Any]],
    complete_through: str,
    last: str,
) -> None:
    # dfo-apis states `complete_through` as the year before the first served partial or
    # projected year, and as the last served year when it serves none.
    manifest, frame = _every_party_over(
        years,
        provider="country/AUT",
        served=served,
        held_back=held_back,
        complete_through=complete_through,
    )

    line = await _line_of(monkeypatch, manifest, frame)

    assert f'window_start="{last}", window_end="{last}", limit=10)' in line
    assert "growth(frame_ref=" in line and f'window_start="2023", window_end="{last}"' in line


@pytest.mark.parametrize(
    ("complete_through", "last"),
    [("2024", "2024"), ("2030", "2025"), (None, None), ("2022", None), ("2024-06", None)],
    ids=["ends-the-window", "after-the-window", "no-move-facts", "before-the-window", "monthly"],
)
async def test_the_stated_complete_period_ends_rank_and_growth_or_blocks_them(
    monkeypatch: pytest.MonkeyPatch, complete_through: str | None, last: str | None
) -> None:
    manifest, frame = _every_party_over(
        [2023, 2024, 2025], provider="country/AUT", complete_through=complete_through
    )

    line = await _line_of(monkeypatch, manifest, frame)

    if last is None:
        assert "growth" not in line and "window_" not in line
    else:
        assert f'window_start="2023", window_end="{last}"' in line


@pytest.mark.parametrize(
    ("additive", "sums"),
    [(True, True), (False, False), (None, False)],
    ids=["adds-up", "does-not-add-up", "unstated"],
)
async def test_only_values_stated_to_add_up_offer_an_aggregate_or_share_of(
    monkeypatch: pytest.MonkeyPatch, additive: bool | None, sums: bool
) -> None:
    manifest, frame = _every_party_over([2025], provider="country/AUT", additive=additive)

    line = await _line_of(monkeypatch, manifest, frame)

    assert ("aggregate" in line, "share_of" in line) == (sums, sums)


async def test_growth_with_no_entity_at_both_ends_is_named_without_a_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Donor A reports in 2020 only and donor B in 2021 only, so no donor grows.
    manifest, frame = _every_party_over([2020, 2021])
    table = pq.read_table(io.BytesIO(frame))
    donors = sorted(set(table.column("financingProvider").to_pylist()))[:2]
    kept = pc.or_(
        pc.and_(
            pc.equal(table.column("financingProvider"), donors[0]),
            pc.equal(table.column("time_period"), "2020"),
        ),
        pc.and_(
            pc.equal(table.column("financingProvider"), donors[1]),
            pc.equal(table.column("time_period"), "2021"),
        ),
    )
    split = table.filter(kept)

    line = await _line_of(monkeypatch, manifest, _parquet(split))
    spanning = await _line_of(monkeypatch, manifest, frame)

    assert "growth(" not in line and "growth" in line
    assert "growth(frame_ref=" in spanning


async def test_jev_ranks_the_line_while_the_breakdown_labels_are_read(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Jev's answer and the label read each take 0.3 s on the line's clock, longer
    together than the 0.4 s wait, and the line still takes Jev's order: the exchange
    starts before the read and the two overlap."""
    manifest, frame = _every_party_over([2024, 2025], provider="country/AUT")
    now = [100.0]
    monkeypatch.setattr(next_moves, "_clock", lambda: now[0])
    reading = asyncio.Event()
    asked = asyncio.Event()
    read_done = asyncio.Event()
    asked_while_reading: list[bool] = []

    async def labels(*args: Any, **kwargs: Any) -> Any:
        reading.set()
        await asyncio.wait_for(asked.wait(), 5)
        reading.clear()
        read_done.set()
        return NO_LABELS

    async def jev(request: httpx2.Request) -> httpx2.Response:
        asked_while_reading.append(reading.is_set())
        asked.set()
        await asyncio.wait_for(read_done.wait(), 5)
        now[0] = 100.3
        questions = json.loads(request.content)["questions"]
        return httpx2.Response(200, json={"answers": {verb: {"noul": 0.5} for verb in questions}})

    client = httpx2.AsyncClient(transport=httpx2.MockTransport(jev))

    async def shared() -> httpx2.AsyncClient:
        return client

    monkeypatch.setattr(next_moves, "_shared_client", shared)
    monkeypatch.setattr(get_data_tool, "_fetch_breakdown_labels", labels)
    monkeypatch.setattr(
        get_data_tool, "jev_settings", lambda: JevSettings(dfo_jev_api_key="test-key")
    )
    monkeypatch.setattr(get_data_tool, "materialise_and_register", _materialising(frame))
    with caplog.at_level(logging.INFO, logger=next_moves.logger.name):
        await _get_data(manifest, goal="top recipients")

    [record] = [r for r in caplog.records if r.getMessage() == next_moves.NEXT_LINE_LOG]
    assert asked_while_reading == [True]
    assert getattr(record, JSON_FIELDS)["tier"] == 2


async def test_a_sub_annual_frame_names_no_year(monkeypatch: pytest.MonkeyPatch) -> None:
    manifest, frame = _every_party_over([2025])
    table = pq.read_table(io.BytesIO(frame))
    column = table.schema.get_field_index("time_period")
    monthly = _parquet(
        table.set_column(column, "time_period", pa.array(["2025-03"] * table.num_rows))
    )

    line = await _line_of(monkeypatch, manifest, monthly)

    assert "rank(" not in line and "window_" not in line


@pytest.mark.parametrize(
    ("cells", "across_periods"),
    [(["2015/2022"], False), (["2015-03", "2015-06"], True), (["2015", "2016"], True)],
    ids=["one-span", "two-months", "two-years"],
)
async def test_the_period_count_is_the_frames_distinct_periods(
    monkeypatch: pytest.MonkeyPatch, cells: list[str], across_periods: bool
) -> None:
    # One provider and one recipient, so only several periods give an aggregate or a
    # compare. The manifest counts the eight years 2015 to 2022 whatever the cells hold.
    manifest, frame = _every_party_over(list(range(2015, 2023)), provider="country/AUT")
    table = pq.read_table(io.BytesIO(frame))
    one = table.filter(pc.equal(table.column("financingRecipient"), "country/KEN"))
    rows = pa.concat_tables([one.slice(0, 1)] * len(cells))
    column = rows.schema.get_field_index("time_period")
    rows = rows.set_column(column, "time_period", pa.array(cells))
    for dimension in manifest["coverage"]["dimensions"]:
        if dimension["label"] == "financingRecipient":
            dimension["count"] = 1

    line = await _line_of(monkeypatch, manifest, _parquet(rows))

    assert ("aggregate" in line, "compare" in line) == (across_periods, across_periods)


async def test_a_degraded_frame_gets_no_next_line(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        get_data_tool, "materialise_and_register", _materialising(_KINDS_FRAME, degraded=True)
    )

    text = text_of(await _get_data(_EVERY_PARTY["kinds"]["manifest"]))

    assert "Next: " not in text


@pytest.mark.parametrize(
    ("degraded", "labelled", "renders"),
    [(False, False, 1), (False, True, 2), (True, False, 1)],
    ids=["unlabelled", "labelled-is-rendered-again", "degraded"],
)
async def test_the_digest_renders_twice_only_when_labels_change_it(
    monkeypatch: pytest.MonkeyPatch, degraded: bool, labelled: bool, renders: int
) -> None:
    calls: list[object] = []
    real = get_data_tool.render_get_data_digest

    def counting(**kwargs: Any) -> str:
        calls.append(kwargs.get("cell_labels"))
        return real(**kwargs)

    async def labels(*args: Any, **kwargs: Any) -> CellLabels:
        return CellLabels({("stat_var_sector", "sector/x"): "Sector"}) if labelled else NO_LABELS

    monkeypatch.setattr(get_data_tool, "render_get_data_digest", counting)
    monkeypatch.setattr(get_data_tool, "_fetch_breakdown_labels", labels)
    monkeypatch.setattr(
        get_data_tool, "materialise_and_register", _materialising(_KINDS_FRAME, degraded=degraded)
    )

    await _get_data(_EVERY_PARTY["kinds"]["manifest"])

    assert len(calls) == renders


async def test_a_fault_building_the_line_leaves_the_call_answering_without_it(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    manifest = _EVERY_PARTY["kinds"]["manifest"]
    plain = await _get_data(manifest)

    def broken(**_: object) -> None:
        raise TypeError("facts")

    monkeypatch.setattr(get_data_tool, "frame_facts", broken)
    with caplog.at_level(logging.WARNING, logger=get_data_tool.logger.name):
        faulted = await _get_data(manifest)

    assert text_of(faulted) == text_of(plain).rsplit("\n\n", 1)[0]
    assert faulted.structured_content == plain.structured_content
    warnings = [r for r in caplog.records if r.getMessage() == get_data_tool.NEXT_LINE_FAILED]
    assert len(warnings) == 1 and warnings[0].levelno == logging.WARNING


async def test_a_digest_that_cannot_render_starts_no_line_and_logs_no_failure(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def unusable(**_: object) -> str:
        raise ValueError("unusable manifest")

    manifest = _EVERY_PARTY["kinds"]["manifest"]
    identity = manifest["definition"]["identity"]
    stored = StoredDefinition(
        spec_id=manifest["definition"]["spec_id"],
        schema_version=1,
        canonical_bytes=canonicalize(identity),
    )

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/datasets":
            return httpx2.Response(200, json=copy.deepcopy(dict(manifest)))
        return httpx2.Response(404, json={})

    monkeypatch.setattr(get_data_tool, "render_get_data_digest", unusable)
    with caplog.at_level(logging.WARNING, logger=get_data_tool.logger.name):
        result = await _call_get_data(handler, _StubStore(stored), {"spec_id": stored.spec_id})

    assert result.is_error
    assert not [r for r in caplog.records if r.getMessage() == get_data_tool.NEXT_LINE_FAILED]


async def test_a_frame_of_two_provenances_offers_no_sum_rank_or_growth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest, frame = _every_party_over([2024, 2025])
    table = pq.read_table(io.BytesIO(frame))
    cells = table.column("provenance").to_pylist()
    cells[0] = "provenance/Other"
    column = table.schema.get_field_index("provenance")
    mixed = _parquet(table.set_column(column, "provenance", pa.array(cells)))

    line = await _line_of(monkeypatch, manifest, mixed)

    assert line == "Next: compare, filter, write_component"


# The tool schemas the rendered calls run against. These are analysis-mcp's pinned
# definitions, which its `test_server` holds equal to what the server registers.
_ANALYSIS_TOOL_SCHEMAS = json.loads(
    (
        Path(__file__).resolve().parents[2]
        / "analysis-mcp"
        / "tests"
        / "fixtures"
        / "tool_schemas.json"
    ).read_text()
)


async def _tool_schemas() -> dict[str, Mapping[str, Any]]:
    """Each rendered call's input schema, as analysis-mcp pins it."""
    return {name: tool["inputSchema"] for name, tool in _ANALYSIS_TOOL_SCHEMAS.items()}


def _complete_calls(line: str) -> list[tuple[str, dict[str, Any]]]:
    """Each complete call of a `Next:` line as its tool name and JSON arguments."""
    decoder = json.JSONDecoder()
    calls: list[tuple[str, dict[str, Any]]] = []
    for part in line.removeprefix("Next: ").split(" · "):
        opened = re.match(r"(\w+)\(", part)
        if opened is None:
            continue
        arguments: dict[str, Any] = {}
        at = opened.end()
        while part[at] != ")":
            name, equals, _ = part[at:].partition("=")
            assert equals and name.isidentifier(), part
            value, end = decoder.raw_decode(part, at + len(name) + 1)
            arguments[name] = value
            at = end + 2 if part[end] == "," else end
        calls.append((opened.group(1), arguments))
    return calls


def _recorded_inputs() -> dict[str, tuple[Mapping[str, Any], bytes | None]]:
    """Every recorded manifest, each with the frame it is read with (`None` for the
    frame recorded under its spec), and the every-party variants the tests above use."""
    inputs: dict[str, tuple[Mapping[str, Any], bytes | None]] = {
        name: (manifest, None) for name, manifest in _MANIFESTS.items()
    }
    inputs["every-party-kinds-frame"] = (_EVERY_PARTY["kinds"]["manifest"], _KINDS_FRAME)
    inputs["every-party-three-years"] = _every_party_over([2023, 2024, 2025])
    inputs["austria-one-year"] = _every_party_over([2025], provider="country/AUT")
    inputs["austria-percent"] = _every_party_over([2025], provider="country/AUT", unit="Percent")
    return inputs


async def _facts_of(
    monkeypatch: pytest.MonkeyPatch, manifest: Mapping[str, Any], frame: bytes | None
) -> list[Any]:
    """The `FrameFacts` `get_data` builds for `manifest` read with `frame`."""
    built: list[Any] = []
    build = get_data_tool.frame_facts

    def capture(**arguments: Any) -> Any:
        built.append(build(**arguments))
        return built[-1]

    monkeypatch.setattr(get_data_tool, "frame_facts", capture)
    if frame is not None:
        monkeypatch.setattr(get_data_tool, "materialise_and_register", _materialising(frame))
    await _get_data(manifest)
    return built


async def _rendered_calls(
    monkeypatch: pytest.MonkeyPatch, *, corrupt: str | None = None
) -> list[tuple[str, dict[str, Any]]]:
    calls: list[tuple[str, dict[str, Any]]] = []
    for manifest, frame in _recorded_inputs().values():
        for facts in await _facts_of(monkeypatch, manifest, frame):
            line = next_moves.tier_one_line(next_moves.valid_moves(facts))
            assert line is not None
            if corrupt:
                line = line.replace(corrupt, "window_begin")
            calls.extend(_complete_calls(line))
    return calls


async def test_every_complete_call_over_the_recorded_frames_validates_against_its_tool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = await _rendered_calls(monkeypatch)
    schemas = await _tool_schemas()

    assert {name for name, _ in calls} >= {"rank", "growth"}
    assert "aggregate" not in {name for name, _ in calls}
    for name, arguments in calls:
        jsonschema.validate(arguments, schemas[name])


async def test_a_recorded_call_naming_an_unknown_argument_fails_its_tool_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = await _rendered_calls(monkeypatch, corrupt="window_start")
    schemas = await _tool_schemas()

    with pytest.raises(jsonschema.ValidationError):
        for name, arguments in calls:
            jsonschema.validate(arguments, schemas[name])


def test_a_dotenv_jev_key_reaches_no_test(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / ".env").write_text("DFO_JEV_API_KEY=live-key\n")
    monkeypatch.chdir(tmp_path)
    jev_settings.cache_clear()

    assert jev_settings().dfo_jev_api_key is None
