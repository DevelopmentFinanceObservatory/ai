"""`harness.turn.conversation.store.convert` over stored version 1 conversations.

The inputs are a conversation's stored values holding recorded version 1 spec blocks;
dfo-apis is the test kit's `SearchStub`, answering each import as dfo-apis' recorded
answer does (`recorded_import`) and describing the dataset it imports to. The version 1
fixtures of the conversion live here.
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import weakref
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any, Final

import httpx2
import pytest
from common.apis.edit import DatasetEdit
from harness.cards.frames.provenance import (
    CardLineage,
    lineage_retrieval_date,
    merged_manifest,
    retrieval_stat_var_count,
)
from harness.cards.records.text import SearchReading, aligned_bases
from harness.cards.units import card as card_unit
from harness.cards.units.moves import UnitMove
from harness.db.conversion import ConversionOutcome, StoredValues
from harness.db.migrate import _ADVISORY_LOCK_KEY as _MIGRATIONS_LOCK_KEY
from harness.db.price_key_rewrite import Outcome, convert_conversation
from harness.db.version_1 import scope_record
from harness.pipeline.surface.retrieved import parse_retrieved
from harness.plan.search.dataset_definition import CURRENCY_OFFER_UNREAD
from harness.plan.search.dataset_edit import DescribedAnswer
from harness.plan.search.envelope import ANSWER_ENTRY_KEY
from harness.plan.search.part_reads import prices_bound
from harness.studio.answers import _chip_label, canonical_request, card_move
from harness.studio.clients.summaries import retrieval_summary
from harness.turn.conversation.state import ConversationState
from harness.turn.conversation.store import convert as convert_module
from harness.turn.conversation.store import store as store_module
from harness.turn.conversation.store.convert import (
    HISTORY_ONLY,
    HISTORY_STUBS_KEY,
    IMPORT_UNAVAILABLE,
    ConversionPendingError,
    HistoryOnlyError,
    canonical_id,
    canonical_in,
    conversation_ids,
    converted,
)
from harness.turn.conversation.store.serialize import (
    KEY_ALIASES,
    KEY_CONVERTED,
    TURN_ITEM_PREFIX,
    apply_delta,
)
from harness.turn.conversation.store.store import StudioStore
from harness.wire.cards import CompositionManifest
from harness.wire.requests import TurnRequest
from harness.wire.units import ApplyChoice
from sqlalchemy import exc as sqlalchemy_exc
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncEngine
from testkit.harness.data_mcp_definitions import (
    SearchStub,
    StubDataset,
    described_part,
    problem,
    recorded_import,
    recorded_import_definition,
    serving_apis,
    v1_id,
)
from testkit.v2_contract import problem_response, search_answer

from ....support.pipeline.version_results import version_facts, version_result
from ....support.studio.apply_unit import usd_currency
from ....support.studio.store_clock import StoreClock
from ....support.turn.version_1_scope import (
    V1_SCOPED,
    scope_search,
    scoped_part,
    v1_scoped_values,
)

type _Json = dict[str, Any]
type _Request = httpx2.Request
type _Response = httpx2.Response

_FIXTURES: Final = Path(__file__).parents[3] / "fixtures"
# Imported by dfo-apis' recorded answer.
_DAC2A: Final[_Json] = json.loads(
    (_FIXTURES / "agents/dac2a_inclusive_spec_block.json").read_text()
)
# Refused by dfo-apis' recorded answer (422 `no_family`).
_REFUSED: Final[_Json] = json.loads((_FIXTURES / "turn/family_spec_blocks.json").read_text())[
    "unemployment_rate_by_sex_spain"
]["parts"][0]["candidates"]["specs"][1]
_V1: Final = _DAC2A["spec_id"]
_GONE: Final = _REFUSED["spec_id"]
_V2_HELD: Final = "spec_" + "2" * 32
# The dataset dfo-apis' recorded answer imports `_V1` to.
_IMPORTED: Final = recorded_import(_DAC2A["definition"]["identity"])
assert isinstance(_IMPORTED, StubDataset)


def _reading(block: _Json) -> _Json:
    return {
        "text": "aid",
        "status": "definite",
        "spec_id": block["spec_id"],
        "sentence": f"The reading of {block['spec_id']}",
    }


def _record(*blocks: _Json, **extra: Any) -> _Json:
    return {
        "user": "Aid to Kenya?",
        "assistant": f"Here is {blocks[0]['spec_id']}.",
        "readings": [_reading(block) for block in blocks],
        "specs": {block["spec_id"]: block for block in blocks},
        "identities": {
            block["spec_id"]: {"identity": block["definition"]["identity"]} for block in blocks
        },
        "unit_defaults": {blocks[0]["spec_id"]: [{"part": blocks[0]["spec_id"]}]},
        "imported": {blocks[0]["spec_id"]: {"dataset_id": "spec_" + "3" * 32}},
        "price_decisions": {},
        **extra,
    }


def _values(*records: _Json, open_turn: tuple[object, ...] = ()) -> StoredValues:
    return StoredValues(
        turn_state={"turn_index": len(records), "turn_recorded": True},
        turns=tuple(records),
        components={"card_1": {"type": "line_chart", "unit_card": {"spec_id": _V1}}},
        open_turn=open_turn,
    )


def _strings_and_keys(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [*value, *(s for member in value.values() for s in _strings_and_keys(member))]
    if isinstance(value, list | tuple):
        return [s for member in value for s in _strings_and_keys(member)]
    return []


def _blocks(value: Any) -> list[_Json]:
    if isinstance(value, dict):
        own = (
            [value] if "spec_id" in value and {"resolved", ANSWER_ENTRY_KEY} & value.keys() else []
        )
        return [*own, *(b for member in value.values() for b in _blocks(member))]
    if isinstance(value, list | tuple):
        return [b for member in value for b in _blocks(member)]
    return []


async def test_a_version_1_conversation_holds_v2_parts_and_aliases_only() -> None:
    search = SearchStub()
    values = _values(_record(_DAC2A))
    async with serving_apis(search):
        conversion = await converted(values)

    assert conversion.outcome is ConversionOutcome.CONVERTED
    (new_id,) = conversion.aliases.values()
    assert conversion.aliases == {_V1: new_id}
    assert search.imported == [_V1]
    assert search.described() == [new_id]
    after = conversion.values
    stored = [after.turn_state, *after.turns, *after.components.values()]
    blocks = _blocks(stored)
    assert blocks
    assert all(ANSWER_ENTRY_KEY in block for block in blocks)
    without_aliases = [{k: v for k, v in after.turn_state.items() if k != KEY_ALIASES}]
    assert _V1 not in _strings_and_keys(
        [*without_aliases, *after.turns, *after.components.values()]
    )
    assert after.turn_state[KEY_ALIASES] == {_V1: new_id}
    assert after.turn_state[KEY_CONVERTED] is True
    (record,) = after.turns
    assert "imported" not in record
    assert record["readings"][0]["spec_id"] == new_id
    assert record["unit_defaults"] == {new_id: [{"part": new_id}]}
    assert record["identities"][new_id]["identity"] == recorded_import_definition(
        _DAC2A["definition"]["identity"]
    )
    assert after.components["card_1"]["unit_card"]["spec_id"] == new_id
    # Free text keeps the id it names.
    assert record["assistant"] == f"Here is {_V1}."

    async with serving_apis(search):
        again = await converted(after)
    assert again.outcome is ConversionOutcome.STAMPED
    assert again.values == after
    assert search.imported == [_V1]


@pytest.mark.parametrize(
    ("stored", "words"),
    [
        ({}, ["Aid to Kenya in current US dollars?"]),
        ({"user_words": "Aid to Kenya?"}, ["Aid to Kenya?"]),
        ({"applied_choice": {"choice_id": "c", "option_id": "o"}}, []),
        ({"card_change": {"kind": "unit"}}, []),
        ({"user_display": "Show it as a table"}, []),
    ],
    ids=["asked", "kept", "chip", "card_change", "display_line"],
)
async def test_a_converted_turn_keeps_the_words_the_user_wrote(
    stored: _Json, words: list[str]
) -> None:
    """A later question reads the prices an earlier one named from `user_words`, which
    the release before `/v2` did not record; a message the harness wrote names none."""
    record = _record(_DAC2A, user="Aid to Kenya in current US dollars?", **stored)
    async with serving_apis(SearchStub()):
        conversion = await converted(_values(record))

    assert conversion.outcome is ConversionOutcome.CONVERTED
    conversation = ConversationState(
        conversation_id="c1", turns=[dict(turn) for turn in conversion.values.turns]
    )
    assert conversation.earlier_user_words(1) == words


async def test_a_version_1_scope_record_becomes_the_imported_parts_alternatives() -> None:
    """A reading's version 1 scope record, and a plan source's aligned basis holding
    one, become the scope alternatives of the part the dataset was imported to, which
    the strict `/v2` models read. An axis the user's words settled stays `asked` and one a
    default settled becomes `assumed`, where the describe states every axis `held`."""
    search = scope_search()
    async with serving_apis(search):
        conversion = await converted(v1_scoped_values())

    assert conversion.outcome is ConversionOutcome.CONVERTED
    (record,) = conversion.values.turns
    (stored,) = record["readings"]
    assert "scope" not in stored
    reading = SearchReading.model_validate(stored)
    assert reading.scope_options is not None
    assert {
        axis.axis: (axis.active.id, axis.active.settled_by)
        for axis in reading.scope_options.axes
        if axis.active is not None
    } == {
        "measure_basis": ("measure_basis:net", "assumed"),
        "flow_scope": ("flow_scope:inclusive", "asked"),
    }
    (source,) = record["plans"][0]["sources"]
    (basis,) = aligned_bases(record["plans"], read=())
    assert "scope" not in source["aligned_basis"]
    assert basis.scope_options == reading.scope_options


@pytest.mark.parametrize(
    ("stored", "converted"),
    [
        pytest.param(
            {"choice_id": "c", "axis": "provider"},
            {"choice_id": "c", "axis": "flow_scope"},
            id="decision",
        ),
        pytest.param(
            {"part": "aid", "axis": "provider"}, {"part": "aid", "axis": "flow_scope"}, id="whole"
        ),
        pytest.param(
            {"requested": "x", "axis": "provider"},
            {"requested": "x", "axis": "flow_scope"},
            id="dropped-choice",
        ),
        pytest.param(
            {"planner_axes": ["measure_basis", "provider"]},
            {"planner_axes": ["measure_basis", "flow_scope"]},
            id="planner-axes",
        ),
        pytest.param({"by": "x", "axis": "provider"}, {"by": "x", "axis": "provider"}, id="role"),
    ],
)
def test_a_version_1_record_takes_the_new_name_only_on_a_scope_axis(
    stored: dict[str, Any], converted: dict[str, Any]
) -> None:
    assert scope_record(stored) == converted


async def test_a_converted_reading_takes_the_options_of_its_own_dataset() -> None:
    """A reading whose version 1 scope record names another base than the dataset it
    read keeps the options of its own dataset. The user's inclusive count stays active
    and asked, where the base's default is bilateral."""
    values = v1_scoped_values()
    (record,) = values.turns
    base_identity = copy.deepcopy(record["identities"][V1_SCOPED]["identity"])
    base_identity["facets"]["provenance"]["ref"] = "provenance/ONEDAC2a"
    base = v1_id(base_identity)
    for scope in (
        record["readings"][0]["scope"],
        record["plans"][0]["sources"][0]["aligned_basis"]["scope"],
    ):
        scope["id"] = base
    record["identities"][base] = {"identity": base_identity}
    imported = recorded_import(record["identities"][V1_SCOPED]["identity"])
    assert isinstance(imported, StubDataset)
    base_id = "spec_" + "b" * 32
    bilateral = StubDataset(
        part=scoped_part(
            described_part(base_id, "Bilateral aid"), {"flow_scope": "flow_scope:bilateral"}
        ),
        definition={**imported.definition, "family": "bilateral"},
    )

    async with serving_apis(scope_search({base: bilateral})):
        conversion = await converted(values)

    assert conversion.outcome is ConversionOutcome.CONVERTED
    (stored,) = conversion.values.turns[0]["readings"]
    reading = SearchReading.model_validate(stored)
    assert reading.scope_options is not None
    active = {
        axis.axis: (axis.active.id, axis.active.settled_by)
        for axis in reading.scope_options.axes
        if axis.active is not None
    }
    assert active["flow_scope"] == ("flow_scope:inclusive", "asked")


async def test_a_chip_offered_before_the_conversion_applies_to_the_converted_reading() -> None:
    """The chip the answer offered before the conversion names the version 1 dataset
    and its choice. At ingress it names the `/v2` dataset (`canonical_request`) and the
    converted reading holds that choice, so the chip moves it with no stale note."""
    async with serving_apis(scope_search()):
        conversion = await converted(v1_scoped_values())
    conversation = ConversationState(conversation_id="c")
    values = conversion.values
    apply_delta(
        conversation,
        {
            **values.turn_state,
            **{f"{TURN_ITEM_PREFIX}{i}": record for i, record in enumerate(values.turns)},
        },
    )
    chip = ApplyChoice(
        choice_id=f"{V1_SCOPED}:provider",
        option_id="provider:bilateral",
        turn=1,
        spec_id=V1_SCOPED,
    )

    body = TurnRequest.model_validate(
        {
            "schema_version": 1,
            "kind": "turn.request",
            "conversation_id": "c",
            "apply_choice": chip.model_dump(mode="json"),
        }
    )
    request = canonical_request(conversation, body)

    assert isinstance(request, TurnRequest) and request.apply_choice is not None
    assert _chip_label(conversation, request.apply_choice) == "bilateral flows only"


def _unit_served() -> StubDataset:
    """`_IMPORTED` served in current US dollars, its described part listing constant 2024
    US dollars alone beside them, where route 7 lists every base year from 1960 to 2025."""
    current = {"currency": "USD", "prices": "current"}
    constant = {"currency": "USD", "prices": "constant", "base_year": 2024}
    shared = {"relation": "scope", "axis": "unit", "available": True}
    return replace(
        _IMPORTED,
        part={
            **_IMPORTED.part,
            "alternatives": [
                {
                    **shared,
                    "label": "Current US dollars",
                    "active": True,
                    "params": {"unit": {**current, "noun": "US dollars"}},
                },
                {
                    **shared,
                    "label": "Constant 2024 US dollars",
                    "active": False,
                    "edit": {"base": _IMPORTED.id, "set": {"unit": constant}},
                    "params": {"unit": {**constant, "noun": "US dollars"}},
                },
            ],
        },
        currencies=(usd_currency(_IMPORTED.id, (1960, 2025)),),
    )


def _unit_card_values(*records: _Json) -> StoredValues:
    """`_values` of `records`, its card one whose unit can change."""
    card = {"type": "line_chart", "unit_card": {"spec_id": _V1, "args": {}}}
    return replace(_values(*records), components={"card_1": card})


async def _moved_to_constant(values: StoredValues, base_year: int) -> object:
    """The answer to a move of the card of `values`, a converted conversation, to
    constant `base_year` US dollars: its `UnitMove`, or the HTTP refusal."""
    conversation = ConversationState(conversation_id="c")
    apply_delta(
        conversation,
        {
            **values.turn_state,
            **{f"{TURN_ITEM_PREFIX}{i}": record for i, record in enumerate(values.turns)},
        },
    )
    conversation.components = {key: dict(entry) for key, entry in values.components.items()}
    conversation.composition = CompositionManifest.model_validate(
        {
            "composition_id": "canvas",
            "revision": 1,
            "actor": "model",
            "blocks": [
                {"component_id": "card_1", "revision": 1, "type": "line_chart", "title": "Aid"}
            ],
            "counts": {"all": 1, "stats": 0, "charts": 1, "tables": 0, "notes": 0},
        }
    )
    unit = {"currency": "USD", "prices": "constant", "base_year": base_year}
    body = TurnRequest.model_validate(
        {
            "schema_version": 1,
            "kind": "turn.request",
            "conversation_id": "c",
            "apply_unit": {
                "component_id": "card_1",
                "spec_id": _IMPORTED.id,
                "turn": 1,
                "unit": unit,
            },
        }
    )
    return await card_move(conversation, body, places=None)


class _DescribedFirstStub(SearchStub):
    """A `SearchStub` noting, for each currencies read, the datasets it had answered a
    describe of."""

    def __init__(self, **held: Any) -> None:
        super().__init__(**held)
        self._answered: list[str] = []
        self.described_before: list[list[str]] = []

    async def __call__(self, request: _Request) -> _Response:
        if request.url.path.endswith("/options"):
            self.described_before.append(list(self._answered))
        response = await super().__call__(request)
        self._answered = self.described()
        return response


async def test_a_converted_card_offers_every_unit_its_dataset_converts_to() -> None:
    """The conversion reads the currencies of the imported dataset once it is described, so
    its card moves to a base year the described part does not list."""
    search = _DescribedFirstStub(imports={_V1: _unit_served()})
    async with serving_apis(search):
        conversion = await converted(_unit_card_values(_record(_DAC2A), _record(_DAC2A)))

    assert conversion.outcome is ConversionOutcome.CONVERTED
    assert search.options == [(_IMPORTED.id, "currency")]
    assert search.described_before == [[_IMPORTED.id]]
    assert ["currencies" in turn for turn in conversion.values.turns] == [False, True]
    assert isinstance(await _moved_to_constant(conversion.values, 2025), UnitMove)


@pytest.mark.parametrize(
    ("basis", "messages", "fixed"),
    [
        ("bound", ["Aid to Kenya in current dollars"], True),
        ("bound", ["Aid to Ghana in current dollars", "The same for Kenya"], True),
        ("bound", ["Aid to Kenya"], False),
        ("bound", ["Aid to Kenya in constant prices"], False),
        ("declared_default", ["Aid to Kenya in current dollars"], False),
    ],
    ids=["asked", "asked-before", "by-the-model", "other-prices", "by-default"],
)
async def test_a_converted_part_keeps_prices_the_user_named(
    basis: str, messages: list[str], fixed: bool
) -> None:
    """A described part states its unit `held`, whatever the user named, so prices they asked for
    would take the default of a later chart. The model can name prices in a search too."""
    block = copy.deepcopy(_DAC2A)
    block["resolved"]["facets"]["unit"]["request_basis"] = {"currency": "bound", "prices": basis}
    records = [_record(block, user=message) for message in messages]
    async with serving_apis(SearchStub(imports={_V1: _unit_served()})):
        conversion = await converted(_values(*records))

    assert prices_bound(conversion.values.turns[-1]["specs"][_IMPORTED.id]) is fixed


class _UnlistedStub(SearchStub):
    """A `SearchStub` whose route 7 answers 503, or, `silent`, answers nothing."""

    def __init__(self, *, silent: bool = False, **held: Any) -> None:
        super().__init__(**held)
        self._silent = silent

    async def __call__(self, request: _Request) -> _Response:
        if not request.url.path.endswith("/options"):
            return await super().__call__(request)
        if self._silent:
            await asyncio.Event().wait()
        return problem_response("upstream_unavailable")


@pytest.mark.parametrize("silent", [False, True], ids=["refused", "silent"])
async def test_a_conversation_converts_whole_without_its_currencies(
    silent: bool, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A currencies read that fails, or answers nothing within its deadline, is logged
    and leaves the conversion whole: the card moves to the unit its described part lists,
    and to no other."""
    monkeypatch.setattr(convert_module, "CURRENCY_OFFER_DEADLINE_S", 0.05)
    async with serving_apis(_UnlistedStub(silent=silent, imports={_V1: _unit_served()})):
        with caplog.at_level(logging.WARNING):
            conversion = await converted(_unit_card_values(_record(_DAC2A)))

    assert conversion.outcome is ConversionOutcome.CONVERTED
    (record,) = conversion.values.turns
    assert _IMPORTED.id in record["specs"]
    assert "currencies" not in record
    assert [
        entry.__dict__["dataset_id"]
        for entry in caplog.records
        if entry.__dict__.get("code") == CURRENCY_OFFER_UNREAD
    ] == [_IMPORTED.id]
    assert isinstance(await _moved_to_constant(conversion.values, 2024), UnitMove)
    assert not isinstance(await _moved_to_constant(conversion.values, 2025), UnitMove)


async def test_a_dataset_dfo_apis_refuses_becomes_a_history_stub() -> None:
    values = _values(_record(_DAC2A, _REFUSED))
    async with serving_apis(SearchStub()):
        conversion = await converted(values)

    assert conversion.outcome is ConversionOutcome.CONVERTED
    assert conversion.refused == {_GONE: "no_family"}
    (record,) = conversion.values.turns
    assert _GONE not in record["specs"]
    assert _GONE not in record["identities"]
    assert [reading["spec_id"] for reading in record["readings"]] == [conversion.aliases[_V1]]
    assert record[HISTORY_STUBS_KEY] == [
        {"sentence": f"The reading of {_GONE}", "spec_id": _GONE, "refused": "no_family"}
    ]


@pytest.mark.parametrize(
    ("refusal", "refused", "transient", "malformed"),
    [
        (problem(404, "dataset_unknown", "fix", "gone"), "dataset_unknown", None, None),
        (problem(503, "upstream_unavailable", "retry", "down"), None, "upstream_unavailable", None),
        (problem(429, "rate_limited", "retry", "slow down"), None, "rate_limited", None),
        # The route group serving the describe is not mounted, so `/v2` answers its own 404.
        (
            problem(404, "not_found", "stop", "no route"),
            None,
            "route_group_absent",
            "a dfo-apis that mounts no search routes answers its own `not_found`",
        ),
        (problem(403, "forbidden", "stop", "no grant"), None, "forbidden", None),
        (
            {"status": 401},
            None,
            "upstream_unavailable",
            "a proxy in front of dfo-apis answers with no problem document",
        ),
    ],
    ids=["unknown", "5xx", "429", "route-group-absent", "403", "codeless-401"],
)
async def test_a_describe_refusal_is_history_only_when_it_holds_for_the_dataset(
    refusal: _Json, refused: str | None, transient: str | None, malformed: str | None
) -> None:
    search = _UnlistedStub(
        refuse={_IMPORTED.id: refusal},
        malformed={} if malformed is None else {_IMPORTED.id: malformed},
    )
    async with serving_apis(search):
        conversion = await converted(_values(_record(_DAC2A)))

    if transient is not None:
        assert conversion.outcome is ConversionOutcome.TRANSIENT
        assert conversion.transient == {_V1: transient}
        assert conversion.refused == {}
        return
    assert conversion.outcome is ConversionOutcome.CONVERTED
    assert conversion.refused == {_V1: refused}
    (record,) = conversion.values.turns
    assert record[HISTORY_STUBS_KEY] == [
        {"sentence": f"The reading of {_V1}", "spec_id": _V1, "refused": refused}
    ]
    assert record["readings"] == []
    assert _V1 not in _strings_and_keys({k: v for k, v in record.items() if k != HISTORY_STUBS_KEY})


async def test_a_dataset_described_as_two_parts_becomes_a_history_stub() -> None:
    part = _IMPORTED.part
    two = search_answer(part, {**part, "index": 1})
    async with serving_apis(SearchStub(answer={_IMPORTED.id: two})):
        conversion = await converted(_values(_record(_DAC2A)))

    assert conversion.outcome is ConversionOutcome.CONVERTED
    assert conversion.refused == {_V1: "describe_not_definite"}


async def test_two_version_1_datasets_imported_to_one_name_it_once() -> None:
    """Two version 1 datasets that differ only by window, imported to one `/v2` dataset,
    leave one entry under its id, the first's, and a list naming both names it once."""
    other = copy.deepcopy(_DAC2A)
    identity = other["definition"]["identity"]
    identity["requested_window"] = {"end_year": 2020, "kind": "range", "start_year": 2018}
    other["spec_id"] = other["definition"]["spec_id"] = v1_id(identity)
    search = SearchStub(imports={other["spec_id"]: _IMPORTED})
    record = _record(_DAC2A, other, pinned=[_V1, other["spec_id"]])
    record["unit_defaults"] = {_V1: [{"part": "first"}], other["spec_id"]: [{"part": "second"}]}

    async with serving_apis(search):
        conversion = await converted(_values(record))

    assert conversion.aliases == {_V1: _IMPORTED.id, other["spec_id"]: _IMPORTED.id}
    (moved,) = conversion.values.turns
    assert moved["pinned"] == [_IMPORTED.id]
    assert moved["unit_defaults"] == {_IMPORTED.id: [{"part": "first"}]}
    assert list(moved["specs"]) == [_IMPORTED.id]


@pytest.mark.parametrize("holder", ["identity", "block", "keyed_block", "scope", "card"])
async def test_only_a_dataset_whose_part_the_records_use_is_described(holder: str) -> None:
    """A dataset held by its identity alone is imported, and described when a turn pins it."""
    other = copy.deepcopy(_DAC2A)
    identity = other["definition"]["identity"]
    identity["requested_window"] = {"end_year": 2020, "kind": "range", "start_year": 2018}
    held = other["spec_id"] = other["definition"]["spec_id"] = v1_id(identity)
    offered = replace(_IMPORTED, part=described_part(_V2_HELD, "Aid, 2018 to 2020"))
    record = _record(_DAC2A)
    record["identities"][held] = {"identity": identity}
    values = _values(record)
    if holder == "block":
        record["specs"][held] = other
    elif holder == "keyed_block":
        record["specs"][held] = {key: other[key] for key in other if key != "spec_id"}
    elif holder == "scope":
        scope = {"id": held, "choices": [], "compiled": held, "base": identity}
        record["readings"].append({"text": "aid", "status": "definite", "scope": scope})
    elif holder == "card":
        values = replace(values, components={"card_1": {"unit_card": {"spec_id": held}}})
    search = SearchStub(imports={held: offered})

    async with serving_apis(search):
        conversion = await converted(values)

    assert conversion.outcome is ConversionOutcome.CONVERTED
    assert conversion.aliases == {_V1: _IMPORTED.id, held: _V2_HELD}
    described = {_IMPORTED.id} if holder == "identity" else {_IMPORTED.id, _V2_HELD}
    assert set(search.described()) == described
    assert {dataset for dataset, _ in search.options} == described
    (moved,) = conversion.values.turns
    assert moved["identities"][_V2_HELD]["identity"] == offered.definition


async def test_the_conversions_hold_at_most_the_process_s_remote_permits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two version 1 datasets convert one after the other when the process holds one
    permit: their describes never overlap."""
    monkeypatch.setattr(convert_module, "REMOTE_CONCURRENCY", 1)
    monkeypatch.setattr(convert_module, "_REMOTE_PERMITS", weakref.WeakKeyDictionary())
    other = copy.deepcopy(_DAC2A)
    identity = other["definition"]["identity"]
    identity["requested_window"] = {"end_year": 2020, "kind": "range", "start_year": 2018}
    other["spec_id"] = other["definition"]["spec_id"] = v1_id(identity)
    search = SearchStub(imports={other["spec_id"]: _IMPORTED}, delay_s={_IMPORTED.id: 0.05})

    async with serving_apis(search):
        conversion = await converted(_values(_record(_DAC2A, other)))

    assert conversion.outcome is ConversionOutcome.CONVERTED
    assert len(search.spans) == 2
    assert search.peak == 1


def _windowed(start_year: int) -> _Json:
    """`_DAC2A` over a window of its own from `start_year`, a version 1 dataset of
    another id."""
    block = copy.deepcopy(_DAC2A)
    identity = block["definition"]["identity"]
    identity["requested_window"] = {
        "end_year": start_year + 2,
        "kind": "range",
        "start_year": start_year,
    }
    block["spec_id"] = block["definition"]["spec_id"] = v1_id(identity)
    return block


async def test_every_currencies_read_shares_one_deadline_and_no_permit_with_an_import(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Six datasets convert while route 7 answers nothing, one call of each kind at a time:
    the conversion waits one deadline for all six, not one each, and logs each as unread."""
    monkeypatch.setattr(convert_module, "CURRENCY_OFFER_DEADLINE_S", 0.4)
    monkeypatch.setattr(convert_module, "REMOTE_CONCURRENCY", 1)
    monkeypatch.setattr(convert_module, "CONVERSATION_CONCURRENCY", 1)
    monkeypatch.setattr(convert_module, "_REMOTE_PERMITS", weakref.WeakKeyDictionary())
    blocks = [_windowed(2000 + 3 * n) for n in range(6)]
    datasets = [
        replace(_IMPORTED, part=described_part("spec_" + str(n) * 32, "aid")) for n in range(6)
    ]
    search = _UnlistedStub(
        silent=True,
        imports={
            block["spec_id"]: dataset for block, dataset in zip(blocks, datasets, strict=True)
        },
    )

    async with serving_apis(search), asyncio.timeout(1.6):
        with caplog.at_level(logging.WARNING):
            conversion = await converted(_values(_record(*blocks)))

    assert conversion.outcome is ConversionOutcome.CONVERTED
    # Each block names the dataset it was made from too, which converts beside the six.
    imported = set(conversion.aliases.values())
    assert {dataset.id for dataset in datasets} < imported
    unread = [
        entry.__dict__["dataset_id"]
        for entry in caplog.records
        if entry.__dict__.get("code") == CURRENCY_OFFER_UNREAD
    ]
    assert sorted(unread) == sorted(imported)


async def test_a_describe_that_outlives_a_failed_conversion_starts_no_currencies_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One import raises while another waits for its answer. The conversion ends, and the
    dataset imported and described after it reads no currencies, which nothing would stop."""
    answered, described = asyncio.Event(), asyncio.Event()
    read: list[str] = []

    async def import_definition(spec_id: str, _identity: object) -> _Json:
        if spec_id != _V1:
            raise RuntimeError("an import failed")
        await answered.wait()
        return {"dataset_id": _IMPORTED.id, "definition": _IMPORTED.definition}

    async def described_answer(*_: object, **__: object) -> DescribedAnswer:
        described.set()
        return DescribedAnswer({"parts": [_IMPORTED.part]}, None)

    async def read_currency_offer(dataset_id: str) -> None:
        read.append(dataset_id)

    monkeypatch.setattr(convert_module, "import_definition", import_definition)
    monkeypatch.setattr(convert_module, "described_answer", described_answer)
    monkeypatch.setattr(convert_module, "read_currency_offer", read_currency_offer)

    with pytest.raises(RuntimeError, match="an import failed"):
        await converted(_values(_record(_DAC2A, _windowed(2000))))
    answered.set()
    async with asyncio.timeout(5):
        await described.wait()
        await asyncio.sleep(0.05)

    assert read == []


async def test_a_large_history_leaves_a_small_conversation_its_share_of_the_permits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With two process permits, one conversation holds one at most: a conversation of
    six datasets loading first leaves the other permit to a conversation of one, which
    converts while the large one still runs."""
    monkeypatch.setattr(convert_module, "REMOTE_CONCURRENCY", 2)
    monkeypatch.setattr(convert_module, "CONVERSATION_CONCURRENCY", 1)
    monkeypatch.setattr(convert_module, "_REMOTE_PERMITS", weakref.WeakKeyDictionary())
    large = [_windowed(2000 + 3 * n) for n in range(6)]
    small = _windowed(1980)
    search = SearchStub(
        imports={block["spec_id"]: _IMPORTED for block in [*large, small]},
        delay_s={_IMPORTED.id: 0.05},
    )
    ended: list[str] = []

    async def convert(name: str, values: StoredValues) -> None:
        conversion = await converted(values)
        assert conversion.outcome is ConversionOutcome.CONVERTED
        ended.append(name)

    async with serving_apis(search), asyncio.TaskGroup() as group:
        group.create_task(convert("large", _values(_record(*large))))
        await asyncio.sleep(0)
        group.create_task(convert("small", _values(_record(small))))

    assert ended == ["small", "large"]
    assert search.peak == 2


async def test_a_refused_dataset_leaves_every_structured_field_of_the_records() -> None:
    plan = {
        "sources": [
            {"spec_id": _GONE, "identity": _REFUSED["definition"]["identity"]},
            {"spec_id": _V1, "identity": _DAC2A["definition"]["identity"]},
        ],
        "evidence_requirements": [{"id": "r1", "source_spec_id": _GONE}],
    }
    record = _record(
        _DAC2A,
        _REFUSED,
        plan=plan,
        warnings={_GONE: [{"code": "w"}], _V1: [{"code": "w"}]},
        candidates=[_GONE, _V1],
    )
    record["readings"][0]["candidates"] = [_GONE, _V1]
    values = StoredValues(
        turn_state={"turn_index": 1, "turn_recorded": True, "turn_candidates": [_GONE]},
        turns=(record,),
        components={"card_1": {"type": "line_chart", "unit_card": {"spec_id": _GONE}}},
    )
    async with serving_apis(SearchStub()):
        conversion = await converted(values)

    assert conversion.refused == {_GONE: "no_family"}
    new_id = conversion.aliases[_V1]
    (moved,) = conversion.values.turns
    stubs = moved.pop(HISTORY_STUBS_KEY)
    assert [stub["spec_id"] for stub in stubs] == [_GONE]
    assert _GONE not in _strings_and_keys([moved, conversion.values.turn_state])
    assert [source["spec_id"] for source in moved["plan"]["sources"]] == [new_id]
    assert moved["plan"]["evidence_requirements"] == [{"id": "r1"}]
    assert moved["candidates"] == [new_id]
    assert moved["readings"][0]["candidates"] == [new_id]
    assert set(moved["warnings"]) == {new_id}
    # A card keeps the id; a request naming it is refused at ingress.
    assert conversion.values.components["card_1"]["unit_card"]["spec_id"] == _GONE


async def test_a_failed_import_leaves_the_conversation_unconverted() -> None:
    values = _values(_record(_DAC2A))

    conversion = await converted(values)

    assert conversion.outcome is ConversionOutcome.TRANSIENT
    assert conversion.transient == {_V1: IMPORT_UNAVAILABLE}
    assert conversion.values is values


@pytest.mark.parametrize(
    "open_turn",
    [
        ({"orchestrator:pin_sources": {_V1: _DAC2A}}, copy.deepcopy(_DAC2A)),
        # A plan awaiting approval, which the cursor holds as JSON text, pinning the
        # version 1 id: converting it would move the plan's revision under the card.
        (
            {
                "plan": json.dumps(
                    {
                        "status": "pending_approval",
                        "evidence_requirements": [{"source_spec_id": _V1}],
                    }
                )
            },
        ),
    ],
    ids=["block", "plan-pin"],
)
async def test_an_open_turn_holding_a_version_1_dataset_closes_abandoned(
    open_turn: tuple[object, ...],
) -> None:
    earlier = _record(_DAC2A)
    values = StoredValues(
        turn_state={
            "turn_index": 2,
            "turn_recorded": False,
            "turn_user_message": "And in constant prices?",
            "trace_id": "tr_open",
        },
        turns=(earlier,),
        open_turn=open_turn,
    )
    async with serving_apis(SearchStub()):
        conversion = await converted(values)

    assert conversion.abandoned
    first, closed = conversion.values.turns
    assert closed["error"] == "abandoned"
    assert closed["user"] == "And in constant prices?"
    assert conversion.values.turn_state["turn_recorded"] is True
    assert first["readings"][0]["spec_id"] == conversion.aliases[_V1]


async def test_an_abandoned_turn_keeps_its_readings_on_their_imported_datasets() -> None:
    """An open turn whose reading's block only its cursor holds (`turn_specs`) closes
    `abandoned` with the reading naming the `/v2` dataset the block's identity imports
    to, so no version 1 id is left in a record."""
    values = StoredValues(
        turn_state={
            "turn_index": 0,
            "turn_recorded": False,
            "turn_user_message": "Aid to Kenya?",
            "turn_readings": [_reading(_DAC2A)],
        },
        open_turn=({"orchestrator:searches": [_reading(_DAC2A)]}, copy.deepcopy(_DAC2A)),
    )
    async with serving_apis(SearchStub()):
        conversion = await converted(values)

    assert conversion.abandoned
    assert conversion.aliases == {_V1: _IMPORTED.id}
    (closed,) = conversion.values.turns
    assert [reading["spec_id"] for reading in closed["readings"]] == [_IMPORTED.id]
    assert _V1 not in _strings_and_keys(closed)


async def test_an_open_turn_holding_v2_parts_only_stays_open() -> None:
    values = StoredValues(
        turn_state={"turn_index": 2, "turn_recorded": False},
        turns=(_record(_DAC2A),),
        open_turn=({"orchestrator:price_decisions": {}},),
    )
    async with serving_apis(SearchStub()):
        conversion = await converted(values)

    assert not conversion.abandoned
    assert len(conversion.values.turns) == 1
    assert conversion.values.turn_state["turn_recorded"] is False


@pytest.mark.parametrize(
    ("spec_id", "answer"),
    [
        (_V1, _V2_HELD),
        (_GONE, HISTORY_ONLY),
        ("spec_" + "4" * 32, "spec_" + "4" * 32),
        (_V2_HELD, _V2_HELD),
    ],
    ids=["aliased", "history-only", "unknown", "v2"],
)
def test_canonical_id(spec_id: str, answer: str) -> None:
    conversation = ConversationState(conversation_id="c", aliases={_V1: _V2_HELD})
    conversation.turns.append(
        {HISTORY_STUBS_KEY: [{"sentence": "s", "spec_id": _GONE, "refused": "no_family"}]}
    )
    if answer == HISTORY_ONLY:
        with pytest.raises(HistoryOnlyError) as refused:
            canonical_id(conversation, spec_id)
        assert (refused.value.code, refused.value.refused) == (HISTORY_ONLY, "no_family")
        return
    assert canonical_id(conversation, spec_id) == answer


def test_conversation_ids_answer_canonical_in_as_canonical_id() -> None:
    conversation = ConversationState(conversation_id="c", aliases={_V1: _V2_HELD})
    assert conversation_ids(conversation) == {"aliases": {_V1: _V2_HELD}, "history_only": {}}
    conversation.turns.append(
        {HISTORY_STUBS_KEY: [{"sentence": "s", "spec_id": _GONE, "refused": "no_family"}]}
    )
    ids = json.loads(json.dumps(conversation_ids(conversation)))

    assert canonical_in(ids, _V1) == _V2_HELD
    with pytest.raises(HistoryOnlyError):
        canonical_in(ids, _GONE)
    assert conversation_ids(ConversationState(conversation_id="c")) is None


async def _stored(engine: AsyncEngine, conversation_id: str) -> int:
    """An unstamped conversation holding one closed turn reading the version 1 block."""
    async with engine.begin() as conn:
        pk = (
            await conn.execute(
                text(
                    "INSERT INTO conversations (principal, conversation_id, turn_state) "
                    "VALUES ('p', :id, CAST(:state AS jsonb)) RETURNING id"
                ),
                {
                    "id": conversation_id,
                    "state": json.dumps({"turn_index": 1, "turn_recorded": True}),
                },
            )
        ).scalar_one()
        await conn.execute(
            text(
                "INSERT INTO conversation_turns (conversation, position, record) "
                "VALUES (:pk, 0, CAST(:record AS jsonb))"
            ),
            {"pk": pk, "record": json.dumps(_record(_DAC2A))},
        )
    return pk


async def test_a_load_converts_an_unstamped_conversation(pg_engine: AsyncEngine) -> None:
    clock = await StoreClock.start(pg_engine)
    await _stored(pg_engine, "conv-load")
    store = StudioStore(pg_engine, **clock.store_kwargs)

    async with serving_apis(SearchStub()):
        state = await store.load("p", "conv-load")

    assert state is not None
    async with pg_engine.connect() as conn:
        turn_state = (await conn.execute(text("SELECT turn_state FROM conversations"))).scalar_one()
    (new_id,) = state.aliases.values()
    assert state.aliases == {_V1: new_id}
    assert set(state.turns[0]["specs"]) == {new_id}
    assert turn_state[KEY_CONVERTED] is True
    assert canonical_id(state, _V1) == new_id


async def test_a_load_whose_conversion_fails_serves_nothing(pg_engine: AsyncEngine) -> None:
    clock = await StoreClock.start(pg_engine)
    await _stored(pg_engine, "conv-load")
    store = StudioStore(pg_engine, **clock.store_kwargs)

    with pytest.raises(ConversionPendingError) as pending:
        await store.load("p", "conv-load")

    assert pending.value.retryable
    async with pg_engine.connect() as conn:
        turn_state = (await conn.execute(text("SELECT turn_state FROM conversations"))).scalar_one()
    assert KEY_CONVERTED not in turn_state


# A card stored before the conversion, drawing `_V1` for Uganda as the recipient
# under its version 1 scope, and the fetch a reading of `_V1` stored the same way.
_UGANDA_SCOPE: Final[_Json] = {"entities": {"destination": ["dcid:country/UGA"]}}
_SCOPED_CARD: Final[_Json] = {
    "type": "line_chart",
    "unit_card": {"spec_id": _V1, "args": {"stat_vars": "sum"}, "scope": _UGANDA_SCOPE},
    "fetched_with": {"spec_id": _V1, "stat_vars": "sum", "scope": _UGANDA_SCOPE},
}
_SCOPED_FETCH: Final[_Json] = {
    "summary": "fetched",
    "args": [{"spec_id": _V1, "stat_vars": "sum", "scope": _UGANDA_SCOPE}],
}
# The route 5 `set` and `clear` standing for `_UGANDA_SCOPE` over the definition
# `_V1` is imported to, which binds a provider and Kenya. The scope names no provider.
_UGANDA_EDIT: Final[_Json] = {
    "set": {"roles": {"recipient": ["country/UGA"]}},
    "clear": ["roles.provider"],
}
_COPY: Final = "spec_" + "c" * 32


def _uganda_copy(body: Mapping[str, Any]) -> StubDataset | None:
    """Route 5's copy of `_IMPORTED` for Uganda, for the edit `_UGANDA_EDIT` of it."""
    if dict(body) != {"base": _IMPORTED.id, **_UGANDA_EDIT}:
        return None
    definition = {**_IMPORTED.definition, "roles": {"recipient": ["country/UGA"]}}
    return StubDataset(
        part={**_IMPORTED.part, "dataset": {"id": _COPY, "href": f"/v2/datasets/{_COPY}"}},
        definition=definition,
    )


async def test_a_converted_card_and_chip_load_through_the_strict_models() -> None:
    """A card and a reading's fetch stored under a version 1 scope convert to the edit
    route 5 stores for it. The card draws the copy, with its places and its arguments
    kept, and the turn records the copy's definition. The fetch's arguments hold the
    edit, which route 5's own model takes over the imported dataset."""
    record = _record(_DAC2A)
    record["readings"][0]["fetch"] = _SCOPED_FETCH
    values = replace(_values(record), components={"card_1": _SCOPED_CARD})
    search = SearchStub(edits=_uganda_copy)
    async with serving_apis(search):
        conversion = await converted(values)

    assert conversion.outcome is ConversionOutcome.CONVERTED
    new_id = conversion.aliases[_V1]
    assert [body for body in search.edited() if "base" in body] == [
        {"base": new_id, **_UGANDA_EDIT}
    ]
    card = card_unit.UnitCard.from_json(conversion.values.components["card_1"]["unit_card"])
    assert card is not None
    assert (card.spec_id, card.dataset_id, card.places, card.args) == (
        new_id,
        _COPY,
        {"destination": ["country/UGA"]},
        {"stat_vars": "sum"},
    )
    (turn,) = conversion.values.turns
    assert turn["identities"][_COPY] == {"identity": dict(_uganda_copy_definition())}
    reading = SearchReading.model_validate(turn["readings"][0])
    assert reading.fetch is not None
    (args,) = reading.fetch.args
    assert args == {"spec_id": new_id, "stat_vars": "sum", "edit": _UGANDA_EDIT}
    # The card's fetch, which the next turn's model reads, holds the same edit.
    assert conversion.values.components["card_1"]["fetched_with"] == args
    edit = DatasetEdit.model_validate({"base": args["spec_id"], **args["edit"]})
    assert edit.body() == {"base": new_id, **_UGANDA_EDIT}


def _uganda_copy_definition() -> Mapping[str, Any]:
    copied = _uganda_copy({"base": _IMPORTED.id, **_UGANDA_EDIT})
    assert copied is not None
    return copied.definition


@pytest.mark.parametrize("down", ["route-5", "route-6"])
async def test_a_card_whose_copy_route_5_or_6_fails_to_store_loads_retryable(
    pg_engine: AsyncEngine, down: str, caplog: pytest.LogCaptureFixture
) -> None:
    """A stored card under a version 1 scope whose copy route 5 fails to store, or route
    6 fails to define, is not converted. The load refuses it retryable, leaves the
    conversation unstamped, and keeps the card's scope for a later load."""
    clock = await StoreClock.start(pg_engine)
    pk = await _stored(pg_engine, "conv-card")
    async with pg_engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO conversation_components (conversation, component_id, entry) "
                "VALUES (:pk, 'card_1', CAST(:entry AS jsonb))"
            ),
            {"pk": pk, "entry": json.dumps(_SCOPED_CARD)},
        )
    store = StudioStore(pg_engine, **clock.store_kwargs)
    unavailable = problem(503, "upstream_unavailable", "retry", "down")
    if down == "route-5":
        search = SearchStub(edits=lambda _: unavailable)
    else:
        # Route 5 stores the copy and only route 6's read of its definition fails.
        search = SearchStub(edits=_uganda_copy, refuse={_COPY: unavailable})

    async with serving_apis(search):
        with (
            caplog.at_level(logging.WARNING, logger="harness.turn.conversation.store.store"),
            pytest.raises(ConversionPendingError) as pending,
        ):
            await store.load("p", "conv-card")

    assert pending.value.retryable
    assert pending.value.outcome == "transient"
    [left] = [r for r in caplog.records if hasattr(r, "transient")]
    assert left.transient == {"card_1": "upstream_unavailable"}
    assert [body["base"] for body in search.edited() if "base" in body] == [_IMPORTED.id]
    assert (_COPY in search.read) is (down == "route-6")
    async with pg_engine.connect() as conn:
        turn_state = (await conn.execute(text("SELECT turn_state FROM conversations"))).scalar_one()
        entry = (await conn.execute(text("SELECT entry FROM conversation_components"))).scalar_one()
    assert KEY_CONVERTED not in turn_state
    assert entry == _SCOPED_CARD


async def test_a_load_converts_under_its_row_lock_alone(pg_engine: AsyncEngine) -> None:
    """The load's conversion takes no DDL and not the migrations' advisory lock: it
    converts while another session holds that lock, and under an event trigger
    refusing any DDL."""
    clock = await StoreClock.start(pg_engine)
    await _stored(pg_engine, "conv-load")
    store = StudioStore(pg_engine, **clock.store_kwargs)
    async with pg_engine.begin() as conn:
        await conn.execute(
            text(
                "CREATE FUNCTION refuse_ddl() RETURNS event_trigger LANGUAGE plpgsql AS "
                "$$ BEGIN RAISE EXCEPTION 'DDL on the request path'; END $$"
            )
        )
        await conn.execute(
            text(
                "CREATE EVENT TRIGGER refuse_ddl ON ddl_command_start EXECUTE FUNCTION refuse_ddl()"
            )
        )
    try:
        async with pg_engine.connect() as holder:
            await holder.execute(
                text("SELECT pg_advisory_lock(:key)"), {"key": _MIGRATIONS_LOCK_KEY}
            )
            try:
                async with serving_apis(SearchStub()):
                    state = await asyncio.wait_for(store.load("p", "conv-load"), timeout=30)
            finally:
                await holder.execute(
                    text("SELECT pg_advisory_unlock(:key)"), {"key": _MIGRATIONS_LOCK_KEY}
                )
    finally:
        async with pg_engine.begin() as conn:
            await conn.execute(text("DROP EVENT TRIGGER refuse_ddl"))
            await conn.execute(text("DROP FUNCTION refuse_ddl()"))

    assert state is not None
    assert state.converted
    assert set(state.aliases) == {_V1}


class _LockProbe(SearchStub):
    """A `SearchStub` that, at each describe, reads the locks other sessions hold on the
    `conversations` table and whether conversation `pk`'s row can be locked at once."""

    def __init__(self, engine: AsyncEngine, pk: int) -> None:
        super().__init__()
        self._engine, self._pk = engine, pk
        self.seen: list[tuple[int, bool]] = []

    async def _describe(self, dataset_id: str) -> Any:
        async with self._engine.connect() as conn:
            held = (
                await conn.execute(
                    text(
                        "SELECT count(*) FROM pg_locks "
                        "WHERE relation = 'conversations'::regclass "
                        "AND pid <> pg_backend_pid()"
                    )
                )
            ).scalar_one()
            try:
                await conn.execute(
                    text("SELECT id FROM conversations WHERE id = :pk FOR UPDATE NOWAIT"),
                    {"pk": self._pk},
                )
                free = True
            except DBAPIError:
                free = False
            await conn.rollback()
        self.seen.append((held, free))
        return await super()._describe(dataset_id)


@pytest.mark.parametrize("read", ["load", "peek"])
async def test_a_load_asks_dfo_apis_holding_no_lock_or_transaction(
    pg_engine: AsyncEngine, read: str
) -> None:
    """While the conversion's describe runs, no other session holds any lock on the
    `conversations` table, so no transaction is open on it and its row locks at once."""
    clock = await StoreClock.start(pg_engine)
    pk = await _stored(pg_engine, "conv-load")
    store = StudioStore(pg_engine, **clock.store_kwargs)
    probe = _LockProbe(pg_engine, pk)

    async with serving_apis(probe):
        if read == "load":
            assert await store.load("p", "conv-load") is not None
        else:
            assert await store.peek("p", "conv-load") is not None

    assert probe.seen == [(0, True)]
    async with pg_engine.connect() as conn:
        turn_state = (await conn.execute(text("SELECT turn_state FROM conversations"))).scalar_one()
    assert turn_state[KEY_CONVERTED] is True


@pytest.mark.parametrize("changes", [1, 2])
async def test_a_conversation_changed_while_it_converts_converts_again(
    pg_engine: AsyncEngine, changes: int
) -> None:
    """A write landing between the conversion's read and its lock sends the conversion
    round once more. A second such write leaves the conversation `busy`, unwritten."""
    pk = await _stored(pg_engine, "conv-load")
    calls = 0

    async def convert(values: StoredValues) -> Any:
        nonlocal calls
        calls += 1
        conversion = await converted(values)
        if calls <= changes:
            async with pg_engine.begin() as conn:
                await conn.execute(
                    text("UPDATE conversations SET version = version + 1 WHERE id = :pk"),
                    {"pk": pk},
                )
        return conversion

    async with serving_apis(SearchStub()):
        rewritten = await convert_conversation(pg_engine, pk, convert=convert, deadline_s=30)

    assert calls == 2
    async with pg_engine.connect() as conn:
        turn_state = (await conn.execute(text("SELECT turn_state FROM conversations"))).scalar_one()
    if changes == 1:
        assert rewritten.outcome is Outcome.REWRITTEN
        assert turn_state[KEY_CONVERTED] is True
    else:
        assert rewritten.outcome is Outcome.BUSY
        assert KEY_CONVERTED not in turn_state


async def test_a_conversion_past_its_deadline_is_refused_retryable(
    pg_engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = await StoreClock.start(pg_engine)
    await _stored(pg_engine, "conv-load")
    store = StudioStore(pg_engine, **clock.store_kwargs)
    monkeypatch.setattr(store_module, "CONVERSION_DEADLINE_S", 0.2)

    async with serving_apis(SearchStub(delay_s={_IMPORTED.id: 5.0})):
        with pytest.raises(ConversionPendingError) as pending:
            await asyncio.wait_for(store.load("p", "conv-load"), timeout=4)

    assert pending.value.retryable
    assert pending.value.outcome == "deadline"
    async with pg_engine.connect() as conn:
        turn_state = (await conn.execute(text("SELECT turn_state FROM conversations"))).scalar_one()
    assert KEY_CONVERTED not in turn_state


@pytest.mark.parametrize(
    "error",
    [
        sqlalchemy_exc.TimeoutError("pool exhausted"),
        sqlalchemy_exc.OperationalError("", {}, OSError()),
    ],
    ids=["pool-timeout", "connect-failed"],
)
async def test_a_pool_or_connect_failure_is_refused_retryable(
    pg_engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    clock = await StoreClock.start(pg_engine)
    await _stored(pg_engine, "conv-load")
    store = StudioStore(pg_engine, **clock.store_kwargs)

    async def failing(*_args: object, **_kwargs: object) -> Any:
        raise error

    monkeypatch.setattr(store_module, "convert_conversation", failing)

    with pytest.raises(ConversionPendingError) as pending:
        await store.load("p", "conv-load")

    assert pending.value.retryable
    assert pending.value.outcome == "error"


# A card's stored lineage: the one retrieval of the sum by year of health aid to Kenya, as
# a plan run recorded it, its version 1 manifest minted for `definition`'s dataset.
_RECORDED_LINEAGE: Final[_Json] = json.loads(
    (_FIXTURES / "cards/recorded_plan_sum_card.json").read_text()
)["lineage"][0]
_FRAME_VERSION: Final = _RECORDED_LINEAGE["content_version"]


def _v1_lineage(block: _Json) -> _Json:
    """The recorded card lineage row, its retrieval minted for `block`'s dataset."""
    spec_id = block["spec_id"]
    manifest = copy.deepcopy(_RECORDED_LINEAGE["manifest"])
    manifest["definition"] = copy.deepcopy(block["definition"]) | {"spec_id": spec_id}
    manifest["frame_ref"]["spec_id"] = spec_id
    member = {
        "spec_id": spec_id,
        "content_version": _FRAME_VERSION,
        "manifest": manifest,
        "requested_spec_id": spec_id,
    }
    return {"spec_id": spec_id, "requested_spec_id": spec_id, "members": [member]}


async def test_a_card_lineage_holds_the_version_result_of_its_stored_version() -> None:
    """A converted lineage keeps the version 1 pair the version was stored under, which
    dfo-apis' version routes serve it at. Only the dataset the retrieval asked for moves
    to the `/v2` dataset it was imported to."""
    stored = _v1_lineage(_DAC2A)
    values = replace(_values(_record(_DAC2A)), lineages={"card_1": stored})
    async with serving_apis(SearchStub()):
        conversion = await converted(values)

    new_id = conversion.aliases[_V1]
    lineage = conversion.values.lineages["card_1"]
    (member,) = lineage["members"]
    retrieved = parse_retrieved(member["manifest"])
    assert (lineage["spec_id"], lineage["requested_spec_id"]) == (_V1, _V1)
    assert (member["spec_id"], member["content_version"]) == (_V1, _FRAME_VERSION)
    assert member["requested_spec_id"] == new_id
    assert (retrieved.version.dataset.id, retrieved.version.id) == (
        _V1,
        stored["members"][0]["manifest"]["content_version"],
    )
    assert (retrieved.frame_ref.spec_id, retrieved.frame_ref.content_version) == (
        _V1,
        _FRAME_VERSION,
    )
    assert {d.name: d.axis for d in retrieved.version.dimensions} == {
        "financingProvider": "origin",
        "financingRecipient": "destination",
        "years": None,
    }


async def test_a_lineage_mixing_stored_shapes_is_converted_whole() -> None:
    """An entry holding a version 1 manifest beside a version result that names its dataset
    by a bare id is kept, with both members read as version results."""
    stored = _v1_lineage(_DAC2A)
    result = version_result(version_facts(dataset=_V1, version=_FRAME_VERSION))
    bare = {**result, "version": {**result["version"], "dataset": _V1}}
    stored["members"].append({"spec_id": _V1, "content_version": _FRAME_VERSION, "manifest": bare})
    values = replace(_values(_record(_DAC2A)), lineages={"card_1": stored})
    async with serving_apis(SearchStub()):
        conversion = await converted(values)

    members = conversion.values.lineages["card_1"]["members"]
    assert [parse_retrieved(m["manifest"]).version.dataset.id for m in members] == [_V1, _V1]


async def test_a_frame_pair_keeps_its_version_1_dataset() -> None:
    """A `spec_id` beside a `content_version` names a stored version, which dfo-apis
    serves at the pair it was minted as. The card's own dataset moves."""
    pair = {"spec_id": _V1, "content_version": _FRAME_VERSION}
    values = replace(
        _values(_record(_DAC2A)),
        components={
            "card_1": {
                "unit_card": {"spec_id": _V1},
                "provenance": {"inputs": [dict(pair)]},
                "frame_ref": dict(pair),
            }
        },
    )
    async with serving_apis(SearchStub()):
        conversion = await converted(values)

    card = conversion.values.components["card_1"]
    assert card["unit_card"]["spec_id"] == conversion.aliases[_V1]
    assert card["provenance"]["inputs"] == [pair]
    assert card["frame_ref"] == pair


async def test_a_card_lineage_of_a_refused_dataset_is_left_out() -> None:
    values = replace(
        _values(_record(_DAC2A, _REFUSED)),
        lineages={"card_1": _v1_lineage(_DAC2A), "card_2": _v1_lineage(_REFUSED)},
    )
    async with serving_apis(SearchStub()):
        conversion = await converted(values)

    assert conversion.refused == {_GONE: "no_family"}
    assert set(conversion.values.lineages) == {"card_1"}


async def _store_lineage(engine: AsyncEngine, pk: int, component_id: str, row: _Json) -> None:
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO conversation_card_lineage (conversation, component_id, spec_id, "
                "content_version, requested_spec_id, requested_content_version, members) "
                "VALUES (:pk, :component_id, :spec_id, :cv, :spec_id, :cv, CAST(:members AS json))"
            ),
            {
                "pk": pk,
                "component_id": component_id,
                "spec_id": row["spec_id"],
                "cv": _FRAME_VERSION,
                "members": json.dumps(row["members"]),
            },
        )


async def _loaded_lineage(
    pg_engine: AsyncEngine,
) -> tuple[str, CardLineage, ConversationState]:
    clock = await StoreClock.start(pg_engine)
    pk = await _stored(pg_engine, "conv-load")
    await _store_lineage(pg_engine, pk, "card_1", _v1_lineage(_DAC2A))
    store = StudioStore(pg_engine, **clock.store_kwargs)
    async with serving_apis(SearchStub()):
        state = await store.load("p", "conv-load")
    assert state is not None
    (new_id,) = state.aliases.values()
    lineage = await store.card_lineage("p", "conv-load", frame=(_V1, _FRAME_VERSION))
    assert lineage is not None
    return new_id, lineage, state


def _unit_card_nouns(lineage: CardLineage) -> dict[str, Any]:
    (member,) = lineage.lineage
    card = card_unit._retrieval_card(
        member, member.served_ref["spec_id"] or "", None, fact_summary=None
    )
    assert card is not None
    nouns = card.nouns or {}
    return {
        "origin": nouns["origin"]["plural"],
        "destination": nouns["destination"]["plural"],
        "place_types": card.args.get("place_types"),
    }


# Each reader of a card's lineage, with what it states of the recorded retrieval once the
# load converted it.
_READERS: Final = {
    "served_ref": (
        lambda lineage: lineage.lineage[0].served_ref,
        {"spec_id": _V1, "content_version": "cv_5c02a17be8c52d628d546bd285a8ab5c"},
    ),
    "citation": (
        lambda lineage: merged_manifest(lineage.lineage)["citation"]["text"],
        "OECD Creditor Reporting System (CRS)",
    ),
    "end_year": (
        lambda lineage: merged_manifest(lineage.lineage)["coverage"],
        {"window": {"end_year": 2020}},
    ),
    "retrieval_date": (
        lambda lineage: lineage_retrieval_date(lineage.lineage).isoformat(),
        "2026-11-27",
    ),
    "stat_var_count": (lambda lineage: retrieval_stat_var_count(lineage.lineage), 1),
    "summary": (
        lambda lineage: retrieval_summary(lineage.lineage[0].manifest),
        "353 observations, 2010\N{EN DASH}2020 \N{MIDDLE DOT} OECD Creditor Reporting System (CRS)"
        " \N{MIDDLE DOT} 47 series",
    ),
    "unit_card": (
        _unit_card_nouns,
        {"origin": "providers", "destination": "recipients", "place_types": True},
    ),
}


@pytest.mark.parametrize("reader", list(_READERS))
async def test_each_reader_of_a_loaded_card_lineage_states_its_converted_retrieval(
    pg_engine: AsyncEngine, reader: str
) -> None:
    """A conversation stored with a card whose lineage holds a version 1 manifest loads
    with that lineage holding a version result, which each reader states."""
    _, lineage, _ = await _loaded_lineage(pg_engine)
    read, expected = _READERS[reader]

    assert read(lineage) == expected
    assert lineage.frame == (_V1, _FRAME_VERSION)


async def test_a_converted_card_changes_the_v2_dataset_its_stored_version_was_imported_to(
    pg_engine: AsyncEngine,
) -> None:
    """The card on a converted lineage reads its stored version at the version 1 pair and
    changes the `/v2` dataset. The served version's dataset has no block, and its
    definition on record is the one it was imported to, so the card draws that dataset
    over the imported one's block."""
    new_id, lineage, state = await _loaded_lineage(pg_engine)
    blocks = card_unit.ConversationBlocks(
        state.turn.specs, state.turns, definitions=state.held_definition
    )
    component = {"provenance": {"inputs": [{"spec_id": _V1, "content_version": _FRAME_VERSION}]}}

    card = card_unit.unit_card(component, lineage, blocks)

    assert card is not None
    # The card draws the served version's dataset, which binds no other places.
    served = parse_retrieved(lineage.lineage[0].manifest).version.dataset.id
    assert (card.spec_id, card.dataset_id, card.places) == (new_id, served, None)


async def test_a_load_deletes_the_card_lineage_of_a_refused_dataset(
    pg_engine: AsyncEngine,
) -> None:
    clock = await StoreClock.start(pg_engine)
    pk = await _stored(pg_engine, "conv-load")
    await _store_lineage(pg_engine, pk, "card_2", _v1_lineage(_REFUSED))
    store = StudioStore(pg_engine, **clock.store_kwargs)
    async with serving_apis(SearchStub()):
        state = await store.load("p", "conv-load")

    assert state is not None
    assert await store.card_lineage("p", "conv-load", component_id="card_2") is None
    async with pg_engine.connect() as conn:
        backed_up = (
            await conn.execute(
                text(
                    "SELECT count(*) FROM plan_rewrite_backup "
                    "WHERE table_name = 'conversation_card_lineage'"
                )
            )
        ).scalar_one()
    assert backed_up == 1
