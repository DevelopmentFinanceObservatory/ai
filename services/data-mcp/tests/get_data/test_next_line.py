"""The `Next:` line of the moves `get_data` puts in its result's `_meta`, over recorded
manifests, rendered from the moves as the result carries them, each under the verb that
names it (`common.moves.jev.start_next_line`, in `_served`). The `/mcp` parent offers
the same moves as `run_steps` operations (`harness.public_mcp.tools.steps.next_projection`). A test
that needs stated move facts takes them from the pinned engine over the frame it serves
(`_engine_facts`)."""

from __future__ import annotations

import copy
import io
import json
import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import httpx2
import jsonschema
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest
from common.materialisation.frame_name import frame_ref_for
from common.materialisation.stores.holder import set_store as set_frame_store
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.mcp.meta_keys import MOVES_META_KEY
from common.moves import jev as jev_
from common.moves import rules as next_moves
from common.moves.jev import JevSettings, jev_settings, start_next_line
from common.moves.rules import frame_moves
from common.service.lifecycle import LIFECYCLE
from data_mcp.definitions.identity import canonicalize, spec_id_for
from data_mcp.definitions.protocol import StoredDefinition
from data_mcp.frames.parse import frame_from_parquet_bytes
from data_mcp.frames.register import MaterialisationOutcome, _read_outcome
from data_mcp.get_data import mint, version_path
from data_mcp.get_data.admission import BACKGROUND_OUTCOME_KEY
from data_mcp.get_data.manifest import Manifest
from data_mcp.get_data.statistics_digest import GetDataDigest
from dfo_analysis_engine.run import checked_calls
from dfo_analysis_engine.vocabulary.place_type import UNTYPED
from fastmcp.client.client import CallToolResult
from mcp.types import TextContent
from testkit.net import no_network  # noqa: F401 -- imported for its autouse fixture

from ..support.get_data_manifest import MOVE_FACTS
from ..support.get_data_tool import (
    _BACKGROUND_META,
    _SECTOR_BREAKDOWN,
    _SECTOR_BREAKDOWN_GROUPBY,
    _WINDOWED,
    _as_the_harness,
    _call_get_data,
    _StubStore,
    mint_pair,
)
from ..support.upstream_client import text_of
from . import test_version_path as version_routes

_FIXTURES = Path(__file__).parent.parent / "fixtures"
_COMPOSITE = json.loads(
    (_FIXTURES / "get_data" / "mint_composite_kenya_education.json").read_text()
)
_EVERY_PARTY = json.loads((_FIXTURES / "get_data" / "mint_crs_health_every_party.json").read_text())

_MANIFESTS: dict[str, dict[str, Any]] = {
    "kenya-education-composite": _COMPOSITE,
    "crs-health-every-party": _EVERY_PARTY["kinds"]["manifest"],
}


_KINDS_FRAME = (_FIXTURES / "get_data" / "mint_crs_health_every_party_kinds.parquet").read_bytes()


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
    monkeypatch.setattr(mint, "materialise_and_register", _materialising())


async def _get_data(manifest: Mapping[str, Any], **arguments: object) -> CallToolResult:
    """`get_data` against a mint answering `manifest`, a recorded one. The call narrows
    its window, so it mints."""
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
        handler, _StubStore(stored), {"spec_id": stored.spec_id, "scope": _WINDOWED, **arguments}
    )
    assert result.is_error is False, result.structured_content
    # The call's lifespan closed the process lifecycle as it ended, which cancels any
    # work kept after it. The line renders as the harness renders it, in a process
    # whose lifecycle is open.
    LIFECYCLE.open()
    goal = arguments.get("goal")
    return await _served(result, goal=goal if isinstance(goal, str) else None)


async def _served(result: CallToolResult, *, goal: str | None) -> CallToolResult:
    """`result` with the `Next:` line of the moves its `_meta` carries appended to its
    digest, each move under the verb that names it."""
    text = text_of(result)
    carried = frame_moves(result.meta)
    if carried is None:
        return result
    pending = await start_next_line(
        carried.offered(),
        goal=goal,
        body=text if carried.digest is None else carried.digest,
        tool="get_data",
    )
    line = await pending.line()
    if line is None:
        return result
    return replace(
        result, content=[TextContent(type="text", text=f"{text}\n\n{line}"), *result.content[1:]]
    )


# The line each recorded frame ends with, `{ref}` standing for its frame reference as the
# digest names it. Neither recording states move facts, so each offers only the moves
# its rows allow.
_EXPECTED = {
    "kenya-education-composite": "Next: filter, write_component",
    "crs-health-every-party": "Next: filter, write_component",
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

    monkeypatch.setattr(jev_, "_shared_client", shared)
    jev_.jev_settings.set(JevSettings(dfo_jev_api_key="test-key"))
    plain = await _get_data(manifest)
    asked = await _get_data(manifest, goal=goal)

    assert len(questions) == 1
    assert questions[0]["state"]["user_question"] == goal
    assert goal not in text_of(asked)
    assert goal not in json.dumps(asked.structured_content)
    assert goal not in questions[0]["state"]["frame_digest"]
    body, line = text_of(asked).rsplit("\n\n", 1)
    assert body == text_of(plain).rsplit("\n\n", 1)[0]
    assert line == "Next: filter, write_component"
    assert asked.structured_content == plain.structured_content


async def test_a_background_mint_carries_no_moves(
    caplog: pytest.LogCaptureFixture,
) -> None:
    manifest = _MANIFESTS["kenya-education-composite"]
    stored = StoredDefinition(
        spec_id=manifest["definition"]["spec_id"],
        schema_version=1,
        canonical_bytes=canonicalize(manifest["definition"]["identity"]),
    )

    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=copy.deepcopy(dict(manifest)))

    with caplog.at_level(logging.INFO), _as_the_harness():
        result = await _call_get_data(
            handler,
            _StubStore(stored),
            {"spec_id": stored.spec_id, "goal": "x"},
            meta=_BACKGROUND_META,
        )

    assert (result.structured_content or {}).get(BACKGROUND_OUTCOME_KEY) == "minted"
    assert MOVES_META_KEY not in (result.meta or {})
    assert not [r for r in caplog.records if r.getMessage() == next_moves.NEXT_LINE_LOG]


# The same claims for an unscoped call, which reads the stored version through the `/v2`
# version routes (`data_mcp.get_data.version_path`). The version's facts state no move
# facts, so its two-row frame offers only the moves its rows allow.
_VERSION_LINE = "Next: filter, write_component"


@pytest.fixture
def stored_version(monkeypatch: pytest.MonkeyPatch) -> None:
    """dfo-apis' storage answers the version's Parquet file at its signed URL, and the
    frame store is a fresh one."""
    monkeypatch.setattr(
        version_path,
        "storage_transport",
        httpx2.MockTransport(
            lambda request: (
                httpx2.Response(200, content=version_routes._PARQUET)
                if str(request.url) == version_routes._SIGNED_URL
                else httpx2.Response(404)
            )
        ),
    )
    set_frame_store(InMemoryMaterialisationStore())


async def _get_version(
    facts: Mapping[str, Any] | None = None, **arguments: object
) -> CallToolResult:
    """`get_data` with no scope, reading the stored version of `facts`."""
    apis = version_routes._apis(
        {
            ("POST", version_routes._VERSIONS): [
                httpx2.Response(200, json=dict(facts or version_routes._facts()))
            ],
            **version_routes._STORED_FILE,
        }
    )
    result = await _call_get_data(
        apis, _StubStore(None), {"spec_id": version_routes._DATASET, **arguments}
    )
    assert result.is_error is False, result.structured_content
    LIFECYCLE.open()
    goal = arguments.get("goal")
    return await _served(result, goal=goal if isinstance(goal, str) else None)


@pytest.mark.usefixtures("stored_version")
async def test_an_unscoped_digest_ends_with_the_tier_one_line_of_its_version() -> None:
    result = await _get_version()

    assert text_of(result).endswith("\n\n" + _VERSION_LINE)
    carried = frame_moves(result.meta)
    assert carried is not None
    assert (
        carried.frame_ref.model_dump(mode="json") == (result.structured_content or {})["frame_ref"]
    )


@pytest.mark.usefixtures("stored_version")
async def test_a_one_row_version_gets_no_line() -> None:
    facts = version_routes._facts()
    facts["coverage"] = {**facts["coverage"], "rows": 1}

    assert "Next: " not in text_of(await _get_version(facts))


@pytest.mark.usefixtures("stored_version")
@pytest.mark.parametrize("blank", ["", "   "])
async def test_a_blank_goal_on_a_version_gives_what_an_absent_goal_does(blank: str) -> None:
    absent = await _get_version()
    blanked = await _get_version(goal=blank)

    assert text_of(blanked) == text_of(absent)
    assert blanked.structured_content == absent.structured_content


@pytest.mark.usefixtures("stored_version")
async def test_a_goal_on_a_version_reaches_jev_and_appears_nowhere_in_the_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    goal = "which donor-xyzzy gave the most"
    questions: list[dict[str, Any]] = []

    def jev(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        questions.append(body)
        return httpx2.Response(
            200,
            json={
                "answers": {
                    verb: {"noul": 0.9 if verb == "write_component" else 0.1}
                    for verb in body["questions"]
                }
            },
        )

    client = httpx2.AsyncClient(transport=httpx2.MockTransport(jev))

    async def shared() -> httpx2.AsyncClient:
        return client

    monkeypatch.setattr(jev_, "_shared_client", shared)
    jev_.jev_settings.set(JevSettings(dfo_jev_api_key="test-key"))
    plain = await _get_version()
    asked = await _get_version(goal=goal)

    assert len(questions) == 1
    assert questions[0]["state"]["user_question"] == goal
    assert goal not in text_of(asked)
    assert goal not in json.dumps(asked.structured_content)
    body, line = text_of(asked).rsplit("\n\n", 1)
    assert body == text_of(plain).rsplit("\n\n", 1)[0]
    assert line == "Next: write_component, filter"
    assert asked.structured_content == plain.structured_content


@pytest.mark.usefixtures("stored_version")
async def test_a_fault_building_a_versions_line_leaves_the_call_answering_without_it(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    plain = await _get_version()

    def broken(_facts: object) -> None:
        raise TypeError("facts")

    monkeypatch.setattr(mint, "moves_meta", broken)
    with caplog.at_level(logging.WARNING, logger=mint.logger.name):
        faulted = await _get_version()

    assert text_of(faulted) == text_of(plain).rsplit("\n\n", 1)[0]
    assert faulted.structured_content == plain.structured_content
    assert MOVES_META_KEY not in (faulted.meta or {})
    warnings = [r for r in caplog.records if r.getMessage() == mint.NEXT_LINE_FAILED]
    assert len(warnings) == 1 and warnings[0].levelno == logging.WARNING


def _engine_facts(
    frame: bytes,
    *,
    partial: Sequence[str] | None = None,
    dimensionless: bool = False,
    additive: bool | None = True,
) -> dict[str, Any]:
    """The move facts the pinned engine states over `frame` (`calls.move_facts`), as a
    mint manifest carries them, with `partial` the periods served partly reported or
    projected (`None` when the version states none, which leaves no period complete)."""
    facts = checked_calls.move_facts(
        frame_from_parquet_bytes(frame),
        partial_periods=partial,
        dimensionless=dimensionless,
        additive_across_entities=additive,
    )
    return json.loads(json.dumps(asdict(facts)))


def _stating(manifest: Mapping[str, Any], frame: bytes, **facts: Any) -> dict[str, Any]:
    """`manifest` stating the engine's move facts over `frame` (`_engine_facts`)."""
    return {**copy.deepcopy(dict(manifest)), "move_facts": _engine_facts(frame, **facts)}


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
    monkeypatch.setattr(mint, "materialise_and_register", _materialising(_KINDS_FRAME))

    text = text_of(await _get_data(_stating(_EVERY_PARTY["kinds"]["manifest"], _KINDS_FRAME)))

    line = text.rsplit("\n\n", 1)[1]
    assert line == "Next: aggregate, compare, share_of, filter, write_component"


async def test_a_recipient_with_no_kind_blocks_the_calls_that_pool_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = _with_recipient_kind(UNTYPED)
    monkeypatch.setattr(mint, "materialise_and_register", _materialising(frame))

    text = text_of(await _get_data(_stating(_EVERY_PARTY["kinds"]["manifest"], frame)))

    line = text.rsplit("\n\n", 1)[1]
    assert line == "Next: aggregate, compare, filter, write_component"


def _every_party_over(
    years: Sequence[int],
    *,
    served: Sequence[int] | None = None,
    unit: str = "CurrencyUSD",
    provider: str | None = None,
    held_back: Sequence[Mapping[str, Any]] = (),
    additive: bool | None = True,
) -> tuple[dict[str, Any], bytes]:
    """The recorded every-party mint and its kinds frame, its rows repeated for each of
    `served` (all of `years` when `None`) in `unit`, kept to `provider` when one is
    named, and the manifest's coverage counting that frame over a window of `years`.

    The manifest states the engine's move facts over that frame (`_engine_facts`), the
    years of each `held_back` run it serves partial, its values shares in `Percent` and
    `additive` across entities."""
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
    partial = [
        str(year)
        for run in held_back
        if run.get("served")
        for year in range(run["start_year"], run["end_year"] + 1)
    ]
    manifest["move_facts"] = _engine_facts(
        _parquet(table), partial=partial, dimensionless=unit == "Percent", additive=additive
    )
    for facet in manifest["trace"]["facets"]:
        if facet["axis"] == "unit":
            facet["ref"] = unit
    return manifest, _parquet(table)


async def _line_of(
    monkeypatch: pytest.MonkeyPatch, manifest: Mapping[str, Any], frame: bytes
) -> str:
    monkeypatch.setattr(mint, "materialise_and_register", _materialising(frame))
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
        'entity_by=["financingProvider","financingRecipient"], change="relative")'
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

    monkeypatch.setattr(mint, "materialise_and_register", _materialising(frame))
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
    ("years", "served", "held_back", "last"),
    [
        ([2023, 2024, 2025], [2023, 2024], [_CRS_PARTIAL_2025], "2024"),
        ([2023, 2024, 2025], None, [{**_CRS_PARTIAL_2025, "served": True}], "2024"),
        ([2023, 2024, 2025, 2026, 2027], None, [_WEO_PROJECTED], "2025"),
    ],
    ids=["partial-held-back", "partial-served", "projected-served"],
)
async def test_rank_and_growth_end_in_the_last_complete_served_year(
    monkeypatch: pytest.MonkeyPatch,
    years: list[int],
    served: list[int] | None,
    held_back: list[dict[str, Any]],
    last: str,
) -> None:
    # dfo-apis states `complete_through` as the year before the first served partial or
    # projected year, and as the last served year when it serves none.
    manifest, frame = _every_party_over(
        years,
        provider="country/AUT",
        served=served,
        held_back=held_back,
    )

    line = await _line_of(monkeypatch, manifest, frame)

    assert f'window_start="{last}", window_end="{last}", limit=10)' in line
    assert "growth(frame_ref=" in line and f'window_start="2023", window_end="{last}"' in line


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


async def test_a_growth_with_no_entity_at_both_ends_is_left_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Donor A reports in 2020 only and donor B in 2021 only, so no donor grows, and the
    # engine states the growth with its refusal.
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

    line = await _line_of(
        monkeypatch, _stating(manifest, _parquet(split), partial=[]), _parquet(split)
    )
    spanning = await _line_of(monkeypatch, manifest, frame)

    assert "growth" not in line
    assert "growth(frame_ref=" in spanning


async def test_a_sub_annual_frame_names_no_year(monkeypatch: pytest.MonkeyPatch) -> None:
    manifest, frame = _every_party_over([2025])
    table = pq.read_table(io.BytesIO(frame))
    column = table.schema.get_field_index("time_period")
    monthly = _parquet(
        table.set_column(column, "time_period", pa.array(["2025-03"] * table.num_rows))
    )

    line = await _line_of(monkeypatch, _stating(manifest, monthly, partial=[]), monthly)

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

    line = await _line_of(
        monkeypatch, _stating(manifest, _parquet(rows), partial=[]), _parquet(rows)
    )

    assert ("aggregate" in line, "compare" in line) == (across_periods, across_periods)


async def test_a_degraded_frame_gets_no_next_line(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        mint, "materialise_and_register", _materialising(_KINDS_FRAME, degraded=True)
    )

    text = text_of(await _get_data(_EVERY_PARTY["kinds"]["manifest"]))

    assert "Next: " not in text


async def test_a_fault_building_the_line_leaves_the_call_answering_without_it(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    manifest = _EVERY_PARTY["kinds"]["manifest"]
    plain = await _get_data(manifest)

    def broken(_facts: object) -> None:
        raise TypeError("facts")

    monkeypatch.setattr(mint, "moves_meta", broken)
    with caplog.at_level(logging.WARNING, logger=mint.logger.name):
        faulted = await _get_data(manifest)

    assert text_of(faulted) == text_of(plain).rsplit("\n\n", 1)[0]
    assert faulted.structured_content == plain.structured_content
    assert MOVES_META_KEY not in (faulted.meta or {})
    warnings = [r for r in caplog.records if r.getMessage() == mint.NEXT_LINE_FAILED]
    assert len(warnings) == 1 and warnings[0].levelno == logging.WARNING


async def test_a_digest_that_cannot_render_carries_no_moves_and_logs_no_failure(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def unusable(**_: object) -> GetDataDigest:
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

    monkeypatch.setattr(mint, "compose_get_data_digest", unusable)
    with caplog.at_level(logging.WARNING, logger=mint.logger.name):
        result = await _call_get_data(
            handler, _StubStore(stored), {"spec_id": stored.spec_id, "scope": _WINDOWED}
        )

    assert result.is_error
    assert MOVES_META_KEY not in (result.meta or {})
    assert not [r for r in caplog.records if r.getMessage() == mint.NEXT_LINE_FAILED]


async def test_a_frame_of_two_provenances_offers_no_sum_rank_or_growth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest, frame = _every_party_over([2024, 2025])
    table = pq.read_table(io.BytesIO(frame))
    cells = table.column("provenance").to_pylist()
    cells[0] = "provenance/Other"
    column = table.schema.get_field_index("provenance")
    mixed = _parquet(table.set_column(column, "provenance", pa.array(cells)))

    line = await _line_of(monkeypatch, _stating(manifest, mixed, partial=[]), mixed)

    assert line == "Next: compare, filter, write_component"


async def test_a_breakdown_line_calls_the_breakdown_frame_with_its_stated_facts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """apis states the move facts of the file a mint renders, and a breakdown mint
    renders its groupby's file, so the line's complete calls name the pair derived for
    that rendering, which the call returns as its `frame_ref`."""
    manifest = copy.deepcopy(_EVERY_PARTY["kinds"]["manifest"])
    manifest["move_facts"] = MOVE_FACTS
    spec_id = manifest["definition"]["spec_id"]
    derived = frame_ref_for(
        spec_id=spec_id,
        content_version=manifest["content_version"],
        groupby=_SECTOR_BREAKDOWN_GROUPBY,
        artifact_digest="sha256:" + "b" * 64,
    )

    async def materialise(*, manifest: Manifest, **_: Any) -> MaterialisationOutcome:
        return replace(_outcome_for(manifest, _KINDS_FRAME), frame_ref=derived)

    monkeypatch.setattr(mint, "materialise_and_register", materialise)
    stored = StoredDefinition(
        spec_id=spec_id,
        schema_version=1,
        canonical_bytes=canonicalize(manifest["definition"]["identity"]),
    )

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/datasets/capabilities":
            return httpx2.Response(200, json={"groupby_level_axes": ["crsPurpose"]})
        if request.url.path == "/api/datasets":
            return httpx2.Response(200, json=copy.deepcopy(manifest))
        return httpx2.Response(404, json={})

    result = await _served(
        await _call_get_data(
            handler, _StubStore(stored), {"spec_id": spec_id, "breakdown": _SECTOR_BREAKDOWN}
        ),
        goal=None,
    )

    assert result.is_error is False, result.structured_content
    assert result.structured_content is not None
    assert result.structured_content["frame_ref"] == derived.model_dump(mode="json")
    calls = _complete_calls(text_of(result).rsplit("\n\n", 1)[1])
    assert [name for name, _ in calls] == ["rank", "growth"]
    assert {json.dumps(arguments["frame_ref"]) for _, arguments in calls} == {
        json.dumps(derived.model_dump(mode="json"))
    }


async def test_move_facts_shaped_as_apis_states_them_give_complete_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # `MOVE_FACTS` holds every field apis' `MoveFactsModel` states and no other.
    manifest = {**copy.deepcopy(_EVERY_PARTY["kinds"]["manifest"]), "move_facts": MOVE_FACTS}

    line = await _line_of(monkeypatch, manifest, _KINDS_FRAME)

    assert [
        (name, {k: v for k, v in arguments.items() if k != "frame_ref"})
        for name, arguments in _complete_calls(line)
    ] == [
        ("rank", {**MOVE_FACTS["calls"][0]["arguments"], "limit": next_moves.RANK_LIMIT}),
        ("growth", MOVE_FACTS["calls"][1]["arguments"]),
    ]


# The tool schemas the rendered calls run against. These are analysis-mcp's pinned
# definitions, which its `test_server` holds equal to what the server registers.
_ANALYSIS_TOOL_SCHEMAS = json.loads(
    (
        Path(__file__).resolve().parents[3]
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
    moves = mint.moves_meta

    def capture(facts: Any, **kwargs: Any) -> Any:
        built.append(facts)
        return moves(facts, **kwargs)

    monkeypatch.setattr(mint, "moves_meta", capture)
    if frame is not None:
        monkeypatch.setattr(mint, "materialise_and_register", _materialising(frame))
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
    jev_settings.set(None)

    assert jev_settings().dfo_jev_api_key is None
