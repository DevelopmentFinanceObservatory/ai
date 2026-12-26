"""Tests for `harness.cards.units.card`: which cards can change unit, and how their frame and title
move."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx2
import pytest
from common.apis.client import LiveApisClient
from common.apis.edit import DatasetEdit
from common.apis.errors import ROUTE_GROUP_ABSENT, LiveApisError
from common.apis.identity_view import without_window
from common.apis.models import PlaceListing
from common.service.call_limit import CallDeadline, current_call_deadline, use_call_deadline
from common.service.caller import in_shared_work
from common.service.lifecycle import LIFECYCLE
from data_mcp.settings import Settings as DataSettings
from data_mcp.upstream.client import UpstreamClient
from data_mcp.upstream.holder import set_client as set_data_client
from harness.cards.charts import binding as chart_binding
from harness.cards.frames.legacy import derived as derived_frames
from harness.cards.frames.provenance import (
    CardLineage,
    ProvenanceInput,
    lineage_from_json,
    lineage_json,
)
from harness.cards.units import card as card_unit
from harness.cards.units import changes, moves, place_options
from harness.cards.units.card import unit_card
from harness.cards.units.moves import retitled
from harness.db import version_1
from harness.pipeline.surface.retrieved import Retrieved
from harness.plan.search.answer import spec_block_view
from harness.studio.routes.reads import _read_card_change
from harness.studio.translate.recording import RecordingExecutor
from harness.studio.translate.translator import Translator
from harness.turn.conversation.state import ConversationState
from harness.wire.frames import component_created
from harness.wire.units import (
    CardChanges,
    PlaceOption,
    PlacesChange,
    PlacesOffer,
    UnitChoice,
    UnitCurrency,
    UnitOffer,
    UnitPrices,
    WindowChange,
    WindowOffer,
)
from opentelemetry import trace
from presentation_mcp.assembler.contract import ChartLimits
from pydantic import ValidationError
from testkit import identity_v2, v2_contract
from testkit.harness.chart_limits import LIMITS, admit
from testkit.harness.data_mcp_definitions import described_part
from testkit.harness.turn_driver import unconnected_store
from testkit.stub_transport import StubTransport, checked_body
from testkit.v2_contract import check_body, dataset

from ...support.pipeline.version_results import version_facts, version_result
from ...support.years_with_data import with_years_held

_SPEC = "spec_" + "b" * 32
_CV = "cv_" + "2" * 32


def _component(spec_id: str = _SPEC) -> dict[str, Any]:
    return {"provenance": {"inputs": [{"spec_id": spec_id, "content_version": _CV}]}}


def _lineage(frame: tuple[str, str], members: int = 1) -> CardLineage:
    """A card's lineage of `members` reads of version `_CV` of dataset `_SPEC`."""
    result = version_result(version_facts(dataset=_SPEC, version=_CV))
    return CardLineage(
        component_id="cmp_1",
        frame=frame,
        lineage=tuple(ProvenanceInput(_SPEC, _CV, result) for _ in range(members)),
    )


@pytest.mark.parametrize(
    ("lineage", "spec_id", "readable"),
    [
        (_lineage((_SPEC, _CV)), _SPEC, True),
        (_lineage(("spec_" + "d" * 32, "ocv_1")), _SPEC, False),
        (_lineage((_SPEC, _CV), members=2), _SPEC, False),
        (_lineage((_SPEC, _CV)), "spec_" + "e" * 32, False),
        (None, _SPEC, False),
    ],
    ids=["retrieval-frame", "derived-frame", "several-retrievals", "other-input", "no-lineage"],
)
def test_only_a_card_on_one_retrievals_own_frame_can_change_unit(
    lineage: CardLineage | None, spec_id: str, readable: bool
) -> None:
    card = unit_card(_component(spec_id), lineage)
    assert (card is not None) is readable
    if card is not None:
        assert (card.spec_id, card.args) == (_SPEC, {})


_OFFER = UnitOffer(
    currencies=[
        UnitCurrency(
            code="USD",
            name="US dollars",
            prices=[UnitPrices.CURRENT, UnitPrices.CONSTANT],
            base_years=[{"from": 2000, "to": 2023}],
        ),
        UnitCurrency(code="EUR", name="euros", prices=[UnitPrices.CURRENT]),
    ],
    presets=["USD"],
    start=UnitChoice(currency="USD", prices=UnitPrices.CURRENT),
)
_CURRENT_USD = UnitChoice(currency="USD", prices=UnitPrices.CURRENT)
_CONSTANT_2022_USD = UnitChoice(currency="USD", prices=UnitPrices.CONSTANT, base_year=2022)
_CONSTANT_2023_USD = UnitChoice(currency="USD", prices=UnitPrices.CONSTANT, base_year=2023)
_CURRENT_EUR = UnitChoice(currency="EUR", prices=UnitPrices.CURRENT)


@pytest.mark.parametrize(
    ("title", "old", "new", "expected"),
    [
        (
            "Aid to Kenya, current US dollars",
            _CURRENT_USD,
            _CONSTANT_2023_USD,
            "Aid to Kenya, constant 2023 US dollars",
        ),
        (
            "Aid to Kenya (constant 2022 prices)",
            _CONSTANT_2022_USD,
            _CONSTANT_2023_USD,
            "Aid to Kenya (constant 2023 prices)",
        ),
        (
            "Aid to Kenya in 2022 prices",
            _CONSTANT_2022_USD,
            _CURRENT_USD,
            "Aid to Kenya in current prices",
        ),
        (
            "Aid to Kenya at current prices, USD",
            _CURRENT_USD,
            _CONSTANT_2023_USD,
            "Aid to Kenya at constant 2023 prices, USD",
        ),
        ("Aid to Kenya, USD billions", _CURRENT_USD, _CURRENT_EUR, "Aid to Kenya, EUR billions"),
        ("Aid to Kenya in 2022", _CONSTANT_2022_USD, _CONSTANT_2023_USD, "Aid to Kenya in 2022"),
        ("Aid to Kenya", _CURRENT_USD, _CONSTANT_2023_USD, "Aid to Kenya"),
        ("Aid to Kenya in euros", _CURRENT_EUR, _CURRENT_USD, "Aid to Kenya in US dollars"),
        ("Aid to Kenya in US dollars", _CURRENT_USD, _CURRENT_EUR, "Aid to Kenya in euros"),
        ("Euros to Kenya", _CURRENT_EUR, _CURRENT_USD, "US dollars to Kenya"),
        (
            "Aid to Kenya in current USD",
            _CURRENT_USD,
            _CONSTANT_2023_USD,
            "Aid to Kenya in constant 2023 USD",
        ),
        (
            "Aid to Kenya (constant US dollars)",
            _CONSTANT_2023_USD,
            _CURRENT_EUR,
            "Aid to Kenya (current euros)",
        ),
        (
            "Constant 2023 US dollars to Kenya",
            _CONSTANT_2023_USD,
            _CURRENT_EUR,
            "Current euros to Kenya",
        ),
        (
            "Aid to Kenya, constant 2022 USD",
            _CONSTANT_2022_USD,
            _CURRENT_EUR,
            "Aid to Kenya, current EUR",
        ),
        (
            "ODA to Kenya (constant 2022, USD millions)",
            _CONSTANT_2022_USD,
            _CONSTANT_2023_USD,
            "ODA to Kenya (constant 2023, USD millions)",
        ),
        ("ODA to Kenya, constant 2022", _CONSTANT_2022_USD, _CURRENT_USD, "ODA to Kenya, current"),
        (
            "ODA to Kenya in current prices, 2010 prices",
            _CURRENT_USD,
            _CONSTANT_2023_USD,
            "ODA to Kenya in constant 2023 prices, 2010 prices",
        ),
        (
            "ODA to Kenya in current prices, 2010 prices",
            _CONSTANT_2022_USD,
            _CONSTANT_2023_USD,
            "ODA to Kenya in current prices, 2010 prices",
        ),
    ],
    ids=[
        "whole-unit",
        "constant-prices",
        "year-prices-to-current",
        "current-prices",
        "currency-code",
        "a-year-alone-stands",
        "no-unit-words",
        "euros-to-us-dollars",
        "us-dollars-to-euros",
        "name-opens-the-title",
        "current-currency-code",
        "basis-without-year-and-currency",
        "unit-words-open-the-title",
        "basis-and-code-to-another-currency",
        "basis-alone-before-a-currency",
        "basis-alone-to-current",
        "another-year-before-prices-stands",
        "another-basis-stands",
    ],
)
def test_a_title_names_the_new_unit_where_it_named_the_old(
    title: str, old: UnitChoice, new: UnitChoice, expected: str
) -> None:
    assert retitled(title, old=old, new=new, offer=_OFFER) == expected


_BASE = "spec_" + "a" * 32


def _asked(kind: str, column: str, node: str, label: str) -> dict[str, str]:
    """A `/v2` part's name of a place the question asked for, on `column`."""
    return {"kind": kind, "label": label, "node": node, "origin": "asked", "about": f"{column}:"}


_KENYA = _asked("recipient", "destination", "country/KEN", "Kenya")
_FRANCE = _asked("provider", "origin", "country/FRA", "France")


def _part_block(
    spec_id: str, *names: dict[str, str], years: tuple[int, int] = (1978, 2024)
) -> dict[str, Any]:
    """The block a search keeps (`spec_block_view`) of the route 4 part describing
    `spec_id` over `years`, naming `names`."""
    part = described_part(spec_id, "Aid", rows=years[1] - years[0] + 1, years=years)
    part["names"] = list(names)
    return spec_block_view(part)


# The `/v2` definition dfo-apis stores for `_BASE`: France's aid to Kenya, 2015 to 2023.
_BASE_DEFINITION: dict[str, Any] = identity_v2.made(
    family="provenance/OECDDAC2A@FinancialFlow|amount|measuredValue|Nominal|",
    roles={"provider": ["country/FRA"], "recipient": ["country/KEN"]},
    shape={"measure": "amount", "slots": {"a": "A2", "b": "B1"}},
    window={"kind": "range", "from": 2015, "to": 2023},
)


def _blocks(
    definitions: Mapping[str, Mapping[str, Any]], **blocks: dict[str, Any]
) -> card_unit.ConversationBlocks:
    """The conversation's `blocks`, by spec_id, with the `/v2` definitions on record
    for their datasets, `definitions`, by dataset id."""
    return card_unit.ConversationBlocks(blocks, [], definitions=definitions.get)


_KENYA_OPEN_PROVIDER = {
    **_BASE_DEFINITION,
    "roles": {"recipient": ["country/KEN"]},
    "open_roles": ["provider"],
}
_IN_USD = {**_BASE_DEFINITION, "facets": {"unit": "USD"}}
_UGANDA = {"provider": ["country/FRA"], "recipient": ["country/UGA"]}
_DCID_UGANDA = {"entities": {"destination": ["dcid:country/UGA"], "origin": ["dcid:country/FRA"]}}


@pytest.mark.parametrize(
    ("base", "names", "served", "spec_id", "scope", "drawn"),
    [
        (
            _BASE_DEFINITION,
            (_KENYA, _FRANCE),
            {
                **_BASE_DEFINITION,
                "roles": _UGANDA,
                "window": {"kind": "range", "from": 2010, "to": 2024},
            },
            _BASE,
            {
                **_DCID_UGANDA,
                "window": {"kind": "range", "start_year": 2010, "end_year": 2024},
            },
            {},
        ),
        (
            _BASE_DEFINITION,
            (_KENYA, _FRANCE),
            {**_BASE_DEFINITION, "shape": {"measure": "other"}},
            _SPEC,
            None,
            {},
        ),
        (
            _KENYA_OPEN_PROVIDER,
            (_KENYA,),
            _BASE_DEFINITION,
            _BASE,
            {"entities": {"destination": ["dcid:country/KEN"], "origin": ["dcid:country/FRA"]}},
            {},
        ),
        (
            {**_BASE_DEFINITION, "roles": {}, "open_roles": ["provider", "recipient"]},
            (),
            {
                **_BASE_DEFINITION,
                "roles": {"provider": ["country/FRA"]},
                "open_roles": ["recipient"],
            },
            _BASE,
            {"entities": {"origin": ["dcid:country/FRA"]}},
            {},
        ),
        (
            _KENYA_OPEN_PROVIDER,
            (_asked("debtor", "debtor", "country/KEN", "Kenya"),),
            {
                **_BASE_DEFINITION,
                "roles": {"recipient": ["country/KEN"], "provider": ["country/CHN"]},
            },
            _BASE,
            {"entities": {"debtor": ["dcid:country/KEN"], "origin": ["dcid:country/CHN"]}},
            {},
        ),
        (
            _KENYA_OPEN_PROVIDER,
            (_KENYA,),
            {**_BASE_DEFINITION, "roles": {"recipient": ["country/UGA"]}},
            _SPEC,
            None,
            {},
        ),
        (
            _IN_USD,
            (_KENYA, _FRANCE),
            {**_BASE_DEFINITION, "roles": _UGANDA, "facets": {"unit": "USD", "provenance": "CRS"}},
            _BASE,
            _DCID_UGANDA,
            {"provenance": "dcid:CRS", "unit": "dcid:USD"},
        ),
        (
            _IN_USD,
            (_KENYA, _FRANCE),
            {**_BASE_DEFINITION, "roles": _UGANDA, "facets": {"unit": "USD", "provenance": "CRS"}},
            _SPEC,
            None,
            {"unit": "dcid:USD"},
        ),
        (
            _IN_USD,
            (_KENYA, _FRANCE),
            {**_BASE_DEFINITION, "roles": _UGANDA},
            _SPEC,
            None,
            {},
        ),
        (
            _BASE_DEFINITION,
            (_KENYA, _FRANCE),
            {**_BASE_DEFINITION, "unit": {"currency": "EUR", "prices": "current"}},
            _SPEC,
            None,
            {},
        ),
    ],
    ids=[
        "scoped-retrieval-of-the-block",
        "another-indicator",
        "places-close-the-open-role",
        "places-close-one-of-two-open-roles",
        "the-blocks-own-role-keys-its-places",
        "an-open-role-the-places-leave-open-is-dropped",
        "facets-bound-by-ref",
        "a-facet-the-drawn-facets-leave-unbound",
        "a-facet-of-the-block-dropped",
        "another-unit-requested",
    ],
)
def test_a_card_on_a_scoped_retrieval_reads_its_block_with_the_scope(
    base: dict[str, Any],
    names: tuple[dict[str, str], ...],
    served: dict[str, Any],
    spec_id: str,
    scope: dict[str, Any] | None,
    drawn: dict[str, str],
) -> None:
    """A retrieval served under its own spec reads back as the Search block it
    scoped, with the places and window its definition changed from the one on record
    for the block's dataset, as the datasets API applies a scope: places close the
    open roles they bind, and are keyed by the role the block names them under, else
    by their axis; and a fetch binding the card's drawn facets by ref binds the
    dataset's own alike. A facet the served fetch bound beyond the dataset's that the
    card's drawn facets (`drawn`, every series' coordinates) do not bind matches no
    block, since a later fetch would leave it unbound. One that differs from every
    block elsewhere reads its own spec."""
    lineage = _lineage((_SPEC, _CV))
    blocks = _blocks({_BASE: base, _SPEC: served}, **{_BASE: _part_block(_BASE, *names)})

    component = {**_component(), "fact_summary": {"series": [{"coordinates": drawn}]}}

    card = unit_card(component, lineage, blocks)

    # The card reads the block's spec and draws the served copy, with the places the
    # copy binds where they are not the block's. A card matching no block draws its own.
    places = {
        role: [ref.removeprefix("dcid:") for ref in refs]
        for role, refs in (scope or {}).get("entities", {}).items()
    }
    assert card is not None
    assert (card.spec_id, card.dataset_id, card.places) == (
        spec_id,
        _SPEC if scope is not None else None,
        places or None,
    )


_OTHER_BASE = "spec_" + "c" * 32


@pytest.mark.parametrize("reversed_blocks", [False, True], ids=["in-order", "reversed"])
@pytest.mark.parametrize(
    ("requested", "spec_id"),
    [(_OTHER_BASE, _OTHER_BASE), (_BASE, _BASE), (None, _SPEC)],
    ids=["asked-for-the-second", "asked-for-the-first", "unrecorded-and-ambiguous"],
)
def test_a_scoped_retrieval_reads_the_spec_it_asked_for(
    requested: str | None, spec_id: str, reversed_blocks: bool
) -> None:
    """Two blocks match the served definition outside its places. The card reads
    the one its retrieval asked for, in whatever order the conversation keeps
    them; a retrieval that recorded none reads its own spec and offers no
    change, since either block could be the one."""
    lineage = _lineage((_SPEC, _CV))
    (member,) = lineage.lineage
    lineage = CardLineage(
        component_id="cmp_1",
        frame=lineage.frame,
        lineage=(ProvenanceInput(_SPEC, _CV, member.manifest, requested),),
    )
    uganda = _asked("recipient", "destination", "country/UGA", "Uganda")
    held = {
        _BASE: _part_block(_BASE, _KENYA, _FRANCE),
        _OTHER_BASE: _part_block(_OTHER_BASE, uganda),
    }
    if reversed_blocks:
        held = dict(reversed(held.items()))
    definitions = {
        _BASE: _BASE_DEFINITION,
        _OTHER_BASE: {**_BASE_DEFINITION, "roles": {"recipient": ["country/UGA"]}},
        _SPEC: {
            **_BASE_DEFINITION,
            "roles": {"provider": ["country/FRA"], "recipient": ["country/TGO"]},
        },
    }

    card = unit_card(_component(), lineage, _blocks(definitions, **held))

    assert card is not None
    assert card.spec_id == spec_id
    assert (card.dataset_id is None) is (requested is None)


def test_a_lineage_keeps_the_spec_its_retrieval_asked_for() -> None:
    lineage = (ProvenanceInput(_SPEC, _CV, {"definition": {"spec_id": _SPEC}}, _BASE),)

    assert lineage_from_json(json.loads(json.dumps(lineage_json(lineage)))) == lineage


def test_a_card_offers_the_places_it_draws_of_its_frame() -> None:
    """The frame holds Kenya and Uganda and the chart draws Kenya: Kenya is
    the place shown, and adding Uganda is a change."""
    block = _france_kenya_block()
    scoped = card_unit.UnitCard(
        spec_id=block["spec_id"],
        args={},
        places={"destination": ["country/KEN", "country/UGA"]},
        labels={"country/KEN": "Kenya", "country/UGA": "Uganda"},
    )
    intent = {"type": "line_chart", "select": {"destination": "dcid:country/KEN"}}
    card = card_unit.encoded(scoped, block, intent=intent)

    offer = changes.card_changes(
        card_unit.UnitCard.from_json(card.as_json()) or card,
        block,
        fact_summary=_FETCHED_2016_2024,
        places=True,
    )

    assert offer is not None
    (destination,) = [p for p in offer.places or () if p.role == "destination"]
    assert [o.id for o in destination.chosen] == ["country/KEN"]
    both = PlacesChange(kind="places", role="destination", entities=["country/KEN", "country/UGA"])
    assert moves._places_refusal(offer, both) is None


_DATASET = f"spec_{'f' * 32}"


def _pick(ref: str, role: str = "recipient", base: str = _DATASET) -> dict[str, Any]:
    """The route 5 edit route 7 writes for picking `ref` on `role` of `base`."""
    return {"base": base, "set": {"roles": {role: [ref]}}}


def _set(ref: str) -> list[dict[str, Any]]:
    """An entity's `edits` holding its `set` edit alone."""
    return [{"label": ref, "change": "set", "edit": _pick(ref)}]


class _Door:
    """Route 7's places: lists `listed` places, fails with `fail`, and with `stall`
    waits past the deadline."""

    def __init__(self, listed: int = 2, *, fail: bool = False, stall: bool = False) -> None:
        self.listed, self.fail, self.stall = listed, fail, stall

    async def __call__(
        self, *, dataset_id: str, role: str
    ) -> tuple[tuple[place_options.PlaceItem, ...], bool]:
        del dataset_id, role
        if self.stall:
            await asyncio.sleep(60)
        if self.fail:
            raise LiveApisError(status=503, code=None, retryable=True)
        return tuple(
            (f"country/C{n}", f"Place {n}", _pick(f"country/C{n}")) for n in range(self.listed)
        ), False


@pytest.mark.parametrize(
    "door", [_Door(fail=True), _Door(stall=True)], ids=["door-fails", "door-misses-deadline"]
)
async def test_a_place_read_that_fails_or_misses_its_deadline_is_unavailable(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, door: _Door
) -> None:
    """The read is refused, and the warning names the conversation and card."""
    monkeypatch.setattr(place_options, "PLACE_OPTIONS_DEADLINE_S", 0.05)

    with caplog.at_level(logging.WARNING), pytest.raises(place_options.PlacesUnavailableError):
        await place_options.read_role_places(
            door,
            dataset_id=_DATASET,
            role="destination",
            conversation_id="conv_1",
            component_id="cmp_1",
        )

    (warned,) = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert warned.args[:2] == ("conv_1", "cmp_1")


async def test_a_place_read_keeps_the_cap_and_says_it_cut_the_list() -> None:
    read = await place_options.read_role_places(
        _Door(place_options.PLACE_OPTIONS_CAP + 1), dataset_id=_DATASET, role="destination"
    )

    assert (len(read.places), read.truncated) == (place_options.PLACE_OPTIONS_CAP, True)


class _Client:
    """A `LiveApisClient` stand-in serving route 7's places, `items` for any dataset
    and role, or the failure `fails` names."""

    def __init__(self) -> None:
        self.items: list[dict[str, Any]] = [
            {"kind": "entity", "id": "country/UGA", "label": "Uganda", "edits": _set("country/UGA")}
        ]
        self.fails: BaseException | None = None
        self.partial = False
        # Set, the reason `items` are outside the contract on purpose.
        self.off_contract: str | None = None
        self.asked = 0
        # The dataset and role of each read, in order.
        self.asked_for: list[tuple[str, str]] = []
        # Set, a read waits for it before it answers.
        self.held: asyncio.Event | None = None
        # The reads running now, and how many were running at each close.
        self.reading = 0
        self.reading_at_close: list[int] = []

    async def read_place_options(self, *, dataset_id: str, role: str, limit: int) -> PlaceListing:
        self.asked += 1
        self.asked_for.append((dataset_id, role))
        self.reading += 1
        try:
            if self.held is not None:
                await self.held.wait()
        finally:
            self.reading -= 1
        if self.fails is not None:
            raise self.fails
        page = {"items": self.items[:limit], "partial": self.partial}
        path = f"/v2/datasets/{dataset_id}/options"
        checked = checked_body("GET", path, 200, page, off_contract_reason=self.off_contract)
        return PlaceListing(
            items=checked["items"], more=len(self.items) > limit, partial=checked["partial"]
        )

    async def aclose(self) -> None:
        self.reading_at_close.append(self.reading)


_NOT_FOUND = LiveApisError(status=404, code="not_found", retryable=False)


def _reader(client: _Client, now: list[float]) -> place_options.ApisPlaceOptions:
    return place_options.ApisPlaceOptions(
        base_url="http://apis.test",
        client=client,  # ty: ignore[invalid-argument-type] -- the one read the reader makes
        clock=lambda: now[0],
    )


async def _read(reader: place_options.ApisPlaceOptions, role: str = "destination") -> object:
    return await place_options.read_role_places(reader, dataset_id=_DATASET, role=role)


async def test_the_shutdown_ends_the_place_lookups_before_the_client_closes() -> None:
    """A lookup no read waits on any longer still runs at shutdown. The process
    lifecycle's close ends it before the reader's `aclose` closes the client the lookup
    reads through."""
    client = _Client()
    client.held = asyncio.Event()
    reader = _reader(client, [0.0])
    read = asyncio.create_task(_read(reader))
    while client.asked == 0:
        await asyncio.sleep(0)
    read.cancel()
    await asyncio.gather(read, return_exceptions=True)

    await LIFECYCLE.close()
    await reader.aclose()

    assert client.reading_at_close == [0]


@pytest.mark.parametrize(("read", "asked"), [("after", 0), ("waiting", 1)])
async def test_a_read_that_meets_the_closed_place_reader_is_places_not_read(
    caplog: pytest.LogCaptureFixture, read: str, asked: int
) -> None:
    """The process lifecycle closes at shutdown, before the reader's client closes, and
    ends the lookup a read still waits on. A read after it starts no lookup. Either read raises
    `PlacesUnavailableError`, logged as places not read, which every reader of places
    answers as places not read; it is not `PlacesNotServedError`, since apis may still
    serve the door."""
    client = _Client()
    client.held = asyncio.Event()
    reader = _reader(client, [0.0])
    waiting = asyncio.create_task(_read(reader)) if read == "waiting" else None
    while client.asked < asked:
        await asyncio.sleep(0)

    with caplog.at_level(logging.WARNING, logger=place_options.__name__):
        await LIFECYCLE.close()
        with pytest.raises(place_options.PlacesUnavailableError) as raised:
            await (waiting if waiting is not None else _read(reader))

    assert type(raised.value) is place_options.PlacesUnavailableError
    assert client.asked == asked
    assert [r.getMessage() for r in caplog.records if r.name == place_options.__name__] == [
        "places not read: role=destination: the place reader is closed"
    ]


async def test_an_apis_mounting_no_datasets_routes_stops_the_offers_until_the_ttl_runs_out() -> (
    None
):
    """A `route_group_absent` stops the offers, and reads are refused without a call,
    until the TTL runs out and the next read finds the routes back."""
    now = [0.0]
    client = _Client()
    client.fails = LiveApisError(status=404, code=ROUTE_GROUP_ABSENT, retryable=False)
    reader = _reader(client, now)

    with pytest.raises(place_options.PlacesNotServedError):
        await _read(reader)
    offered_after_404 = place_options.places_offered(reader)
    with pytest.raises(place_options.PlacesNotServedError):
        await _read(reader, "origin")
    asked_while_off = client.asked
    now[0] = place_options.PLACE_OPTIONS_TTL_S + 1
    client.fails = None
    offered_after_ttl = place_options.places_offered(reader)
    read = await _read(reader)

    assert (offered_after_404, asked_while_off, offered_after_ttl) == (False, 1, True)
    assert read == place_options.RolePlaces(
        places=(("country/UGA", "Uganda"),),
        truncated=False,
        edits={"country/UGA": _pick("country/UGA")},
    )


class _Route7:
    """dfo-apis' route 7 as the contract serves a bound role: two pages of same-type
    places with data, each with its coverage and the route 5 edit picking it. Any other
    request, the version 1 options door's body among them, answers 422."""

    def __init__(self) -> None:
        self.requests: list[httpx2.Request] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        if request.method != "GET" or request.url.path != f"/v2/datasets/{_DATASET}/options":
            return v2_contract.problem_response("request_invalid")
        role = request.url.params["axis"]

        def item(ref: str, label: str) -> dict[str, Any]:
            edit = {"base": _DATASET, "set": {"roles": {role: [ref]}}}
            coverage = {"from": 2000, "to": 2023}
            edits = [{"label": label, "change": "set", "edit": edit}]
            return {
                "kind": "entity",
                "id": ref,
                "label": label,
                "coverage": coverage,
                "edits": edits,
            }

        if "page_token" not in request.url.params:
            page = {"items": [item("country/UGA", "Uganda")], "partial": False}
            page["next_page_token"] = "p2"
        else:
            page = {"items": [item("country/KEN", "Kenya")], "partial": False}
        v2_contract.check_body("OptionPage", page)
        return httpx2.Response(200, json=page)


async def test_a_roles_places_are_read_from_route_7_by_the_cards_dataset() -> None:
    """The reader asks route 7 for the card's dataset and the role's definition noun,
    page by page, posts nothing, and keeps the route 5 edit route 7 wrote for each
    place, which names the card's dataset as its base."""
    apis = _Route7()
    reader = place_options.ApisPlaceOptions(
        base_url="http://apis.test",
        client=LiveApisClient(
            base_url="http://apis.test",
            transport=StubTransport(apis, apis="http://apis.test"),
            max_attempts=1,
        ),
    )
    try:
        read = await _read(reader)
    finally:
        await reader.aclose()

    assert read == place_options.RolePlaces(
        places=(("country/KEN", "Kenya"), ("country/UGA", "Uganda")),
        truncated=False,
        edits={"country/KEN": _pick("country/KEN"), "country/UGA": _pick("country/UGA")},
    )
    assert [(r.method, r.url.path, r.url.params["axis"]) for r in apis.requests] == [
        ("GET", f"/v2/datasets/{_DATASET}/options", "recipient")
    ] * 2


async def test_a_role_is_read_from_route_7_under_its_definition_noun() -> None:
    """A card's role key is asked under the noun the dataset's definition names it by.
    An item outside the contract, one with no `edits` among them, and one whose `edits`
    is empty are left out while the rest stay readable."""
    client = _Client()
    client.items = [
        {"kind": "entity", "id": "country/UGA", "label": "Uganda", "edits": _set("country/UGA")},
        {"kind": "entity", "id": "", "label": "No node", "edits": _set("country/X")},
        {"kind": "entity", "id": "country/TZA", "label": 7, "edits": _set("country/TZA")},
        {"kind": "entity", "id": "country/BDI", "label": "Burundi"},
        {"kind": "entity", "id": "country/KEN", "label": "Kenya", "edits": []},
        {"kind": "entity", "id": "country/RWA", "edits": _set("country/RWA")},
    ]
    client.off_contract = "a label that is no string and one that is missing"
    reader = _reader(client, [0.0])

    read = await _read(reader)

    assert client.asked_for == [(_DATASET, "recipient")]
    assert read == place_options.RolePlaces(
        places=(("country/RWA", "country/RWA"), ("country/UGA", "Uganda")),
        truncated=False,
        edits={"country/RWA": _pick("country/RWA"), "country/UGA": _pick("country/UGA")},
    )


@pytest.mark.parametrize(
    "failure",
    [OSError("connection refused"), LiveApisError(status=503, code=None, retryable=True)],
    ids=["unreachable", "unavailable"],
)
async def test_an_apis_unreachable_at_first_costs_nothing_once_it_is_back(
    failure: BaseException,
) -> None:
    """A read that cannot reach apis is refused to retry and leaves the offers
    on, and the next read once apis is back answers."""
    now = [0.0]
    client = _Client()
    client.fails = failure
    reader = _reader(client, now)

    with pytest.raises(place_options.PlacesUnavailableError) as refused:
        await _read(reader)
    client.fails = None
    read = await _read(reader)

    assert not isinstance(refused.value, place_options.PlacesNotServedError)
    assert place_options.places_offered(reader)
    assert read.places == (("country/UGA", "Uganda"),)


@pytest.mark.parametrize(
    "refusal",
    [
        LiveApisError(status=404, code="not_found", retryable=False),
        LiveApisError(status=400, code="request_invalid", retryable=False),
    ],
    ids=["derived-dataset", "role-not-taken"],
)
async def test_a_route_7_refusal_is_refused_for_good_and_leaves_the_offers_on(
    refusal: LiveApisError,
) -> None:
    client = _Client()
    client.fails = refusal
    reader = _reader(client, [0.0])

    with pytest.raises(place_options.PlacesRefusedError):
        await _read(reader)

    assert place_options.places_offered(reader)


async def test_a_lookup_reads_join_holds_nothing_of_the_read_that_started_it() -> None:
    """Reads of every conversation join one lookup, so it runs on no caller's deadline,
    in shared work, and on no turn's trace."""
    seen: list[tuple[bool, object, bool]] = []

    class Seen(_Client):
        async def read_place_options(
            self, *, dataset_id: str, role: str, limit: int
        ) -> PlaceListing:
            span = trace.get_current_span().get_span_context()
            seen.append((in_shared_work(), current_call_deadline(), span.is_valid))
            return await super().read_place_options(dataset_id=dataset_id, role=role, limit=limit)

    reader = _reader(Seen(), [0.0])
    with (
        use_call_deadline(CallDeadline.after(30.0)),
        trace.get_tracer(__name__).start_as_current_span("turn"),
    ):
        await reader(dataset_id=_DATASET, role="destination")

    assert seen == [(True, None, False)]


def test_a_roles_places_are_read_once_a_minute() -> None:
    """A picker's read and the change applied from it make one call."""
    now = [0.0]
    client = _Client()
    reader = _reader(client, now)

    async def read(role: str = "destination") -> object:
        return await reader(dataset_id=_DATASET, role=role)

    async def reads() -> None:
        await read()
        now[0] = place_options.PLACE_OPTIONS_TTL_S - 1
        await read()
        await read("origin")
        now[0] = place_options.PLACE_OPTIONS_TTL_S + 1
        await read()

    asyncio.run(reads())

    assert client.asked == 3


async def test_a_partial_list_of_places_is_served_and_read_again() -> None:
    client = _Client()
    client.partial = True
    reader = _reader(client, [0.0])

    partial = await reader(dataset_id=_DATASET, role="destination")
    client.partial = False
    for _ in range(2):
        assert await reader(dataset_id=_DATASET, role="destination") == partial

    assert [ref for ref, _, _ in partial[0]] == ["country/UGA"]
    assert client.asked == 2


@pytest.mark.parametrize("fails", [False, True], ids=["answers", "fails"])
async def test_concurrent_reads_of_one_role_make_one_call(fails: bool) -> None:
    """Twenty reads of one role while its lookup runs wait on that lookup. A
    failed lookup raises in every one of them and is kept for none, so the
    next read asks again."""
    client = _Client()
    client.held = asyncio.Event()
    client.fails = _NOT_FOUND if fails else None
    reader = _reader(client, [0.0])

    reads = [
        asyncio.create_task(reader(dataset_id=_DATASET, role="destination")) for _ in range(20)
    ]
    await asyncio.sleep(0)
    client.held.set()
    answers = await asyncio.gather(*reads, return_exceptions=True)

    assert client.asked == 1
    if fails:
        assert all(isinstance(a, LiveApisError) for a in answers)
        client.fails = None
        await reader(dataset_id=_DATASET, role="destination")
        assert client.asked == 2
    else:
        assert answers == [((("country/UGA", "Uganda", _pick("country/UGA")),), False)] * 20


@pytest.mark.parametrize(
    ("start", "end", "periods"),
    [
        ("2015", "2024", 10),
        ("2015-01", "2024-12", 120),
        # 400 calendar days, and seven days the calendar lacks that the frame
        # may hold: 2023-02-29 to 2023-02-31 and the 31st of April, June,
        # September and November.
        ("2023-01-01", "2024-02-04", 407),
        ("2015-Q1", "2024-Q4", None),
    ],
    ids=["years", "months", "days", "quarters"],
)
def test_a_tables_place_limit_counts_the_periods_it_draws(
    start: str, end: str, periods: int | None
) -> None:
    """A table draws its places' rows at every period of its window, so the
    most places it can draw is the most whose rows at every period fit the
    row cap, months counted as months, and no more series than a component
    draws. The card's frame is not read, so a day window counts every day the
    calendar lacks that the frame may hold, and the places it states fit
    whichever it holds. A window whose periods the harness cannot count states
    no limit."""
    card = card_unit.UnitCard(spec_id="spec_x", args={}, roles={"destination": True})
    component = {"fact_summary": {"window": {"start": start, "end": end}}}

    drawn = card_unit.encoded(card, None, intent={"type": "table"}, component=component)

    most = (drawn.most or {}).get("destination")
    if periods is None:
        assert most is None
        return
    assert most is not None
    assert most <= LIMITS.series_per_component
    assert most * periods <= LIMITS.table_rows
    assert most == LIMITS.series_per_component or ((most + 1) * periods > LIMITS.table_rows)


@pytest.mark.parametrize(
    ("limits", "most"),
    [
        (LIMITS, 24),
        (
            ChartLimits(
                line_chart_series=3, series_per_component=5, table_rows=40, points_per_series=7
            ),
            5,
        ),
    ],
    ids=["today", "lowered"],
)
def test_a_one_period_tables_place_limit_is_the_released_series_per_component(
    monkeypatch: pytest.MonkeyPatch, limits: ChartLimits, most: int
) -> None:
    """A table of one period draws as many places as one component draws under
    the admitted release, its one row per place within the row cap."""
    admit(monkeypatch, limits)
    card = card_unit.UnitCard(spec_id="spec_x", args={}, roles={"destination": True})
    component = {"fact_summary": {"window": {"start": "2024", "end": "2024"}}}

    drawn = card_unit.encoded(card, None, intent={"type": "table"}, component=component)

    assert drawn.most == {"destination": most}


async def test_a_read_arriving_as_a_lookup_fails_starts_a_lookup_of_its_own() -> None:
    """A read woken in the same loop pass as the lookup that fails, after it
    but before any callback the failure schedules, starts a new lookup and
    never receives the old failure."""
    client = _Client()
    client.held = asyncio.Event()
    client.fails = _NOT_FOUND
    reader = _reader(client, [0.0])
    first = asyncio.create_task(reader(dataset_id=_DATASET, role="destination"))
    await asyncio.sleep(0)

    async def late() -> object:
        assert client.held is not None
        await client.held.wait()
        return await reader(dataset_id=_DATASET, role="destination")

    second = asyncio.create_task(late())
    await asyncio.sleep(0)
    client.held.set()
    await asyncio.gather(first, second, return_exceptions=True)

    assert client.asked == 2


@pytest.mark.parametrize(
    ("noun", "nouns"),
    [
        (
            {"singular": "debtor", "plural": "debtors"},
            {"singular": "debtor", "plural": "debtors"},
        ),
        ({"singular": "debtor", "plural": ""}, {"singular": "debtor"}),
        ("debtor", None),
        (None, None),
    ],
    ids=["both", "one-form", "not-a-mapping", "none"],
)
def test_a_roles_noun_is_the_one_its_coverage_states(noun: object, nouns: object) -> None:
    """The forms a coverage entry's noun states, under its axis and its own
    label; a role whose entry states none has no noun."""
    entry: dict[str, object] = {"label": "debtorCountry", "count": 3, "axis": "destination"}
    if noun is not None:
        entry["noun"] = noun
    entry["name"] = entry.pop("label")
    facts = version_facts(dataset=_SPEC, version=_CV, dimensions=[entry, {"name": "years"}])
    found = card_unit.role_nouns(Retrieved.model_validate(version_result(facts)))

    assert found == ({"debtorCountry": nouns, "destination": nouns} if nouns else None)
    card = card_unit.UnitCard(spec_id="spec_x", args={}, nouns=found)
    assert card_unit.UnitCard.from_json(card.as_json()) == card


_KENYA_ROLES = {"recipient": ["country/KEN"]}
_V2_YEARS = {"kind": "range", "from": 2015, "to": 2020}
_V2_BASE = identity_v2.edited("no-family", roles=_KENYA_ROLES, window=_V2_YEARS)


@pytest.mark.parametrize(
    ("served", "places"),
    [
        (
            identity_v2.edited(
                "no-family", roles=_KENYA_ROLES, window={"kind": "range", "from": 2010, "to": 2023}
            ),
            {},
        ),
        (without_window(_V2_BASE), {}),
        (
            identity_v2.edited("no-family", roles={"recipient": ["country/UGA"]}, window=_V2_YEARS),
            {"destination": ["country/UGA"]},
        ),
        (
            identity_v2.edited(
                "no-family",
                roles=_KENYA_ROLES,
                window=_V2_YEARS,
                facets={"measurement_method": "OECD"},
            ),
            None,
        ),
    ],
    ids=["window", "window-cleared", "places", "facets"],
)
def test_a_version_2_card_is_served_over_its_window_and_places_alone(
    served: dict[str, Any], places: dict[str, list[str]] | None
) -> None:
    """Route 5's copy of a card's `/v2` definition over other years, a cleared window
    reading as every year, matches the card's block with no places of its own; over
    other places it names them under the card's role; over another facet, an edit only
    Search makes, it matches no block."""
    assert card_unit._places_over(_V2_BASE, served, bound={}, roles={}) == places


@pytest.mark.parametrize(
    ("entities", "refused"),
    [(["country/UGA", "country/KEN"], True), (["country/KEN", "country/TZA"], False)],
    ids=["same-places-reordered", "other-places"],
)
def test_the_same_places_in_another_order_are_no_change(entities: list[str], refused: bool) -> None:
    offer = CardChanges(
        spec_id=_BASE,
        places=[
            PlacesOffer(
                role="destination",
                multiple=True,
                chosen=[
                    PlaceOption(id="country/KEN", label="Kenya"),
                    PlaceOption(id="country/UGA", label="Uganda"),
                ],
            )
        ],
    )
    change = PlacesChange(kind="places", role="destination", entities=entities)

    assert (moves._places_refusal(offer, change) is not None) is refused


def test_a_stored_card_change_mark_that_does_not_validate_is_dropped_and_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        mark = _read_card_change({"component_id": "cmp_1", "kind": "later_kind"})

    assert mark is None
    assert caplog.records


@pytest.mark.parametrize(
    ("kind", "select", "several"),
    [
        ("line_chart", {"stat_var": "dcid:Aid"}, True),
        ("line_chart", {"stat_var": "dcid:Aid", "recipient": "country/KEN"}, True),
        ("line_chart", {"stat_var": ["dcid:Aid", "dcid:Loans"], "recipient": "country/KEN"}, False),
        ("bar_chart", {"stat_var": "dcid:Aid", "recipient": "country/KEN"}, False),
        ("bar_chart", {"stat_var": "dcid:Aid", "recipient": ["country/KEN"]}, True),
        ("bar_chart", {"stat_var": ["dcid:Aid", "dcid:Loans"], "recipient": "country/KEN"}, False),
        ("table", {"stat_var": ["dcid:Aid", "dcid:Loans"], "recipient": "country/KEN"}, True),
        ("stat_card", {"stat_var": "dcid:Aid", "recipient": "country/KEN"}, False),
    ],
    ids=[
        "line-place-unbound",
        "line-one-place",
        "line-listing-another-dimension",
        "bar-over-time",
        "bar-one-bar-per-place",
        "bar-listing-another-dimension",
        "table",
        "key-number",
    ],
)
def test_a_role_takes_several_places_where_each_draws_its_own_series(
    kind: str, select: dict[str, Any], several: bool
) -> None:
    """dfo-apis' assembler draws a line chart over Kenya and Uganda as two
    series, from a select listing both or leaving the place unbound. It
    refuses a line or bar chart listing two dimensions. It draws a bar chart
    of two places as one bar each at one period, so a bar chart over time
    keeps one."""
    intent = {"type": kind, "select": select}

    assert card_unit.takes_several(intent, ["country/KEN"]) is several


_G7 = ["country/USA", "country/JPN", "country/DEU", "country/FRA"]


@pytest.mark.parametrize(
    ("select", "others", "several"),
    [
        ({"stat_var": "dcid:Aid", "recipient": "country/KEN"}, [_G7], False),
        ({"stat_var": "dcid:Aid", "recipient": "country/KEN"}, [["country/FRA"]], True),
        (
            {"stat_var": "dcid:Aid", "recipient": "country/KEN", "donor": "country/FRA"},
            [["country/FRA"]],
            True,
        ),
        ({"stat_var": "dcid:Aid", "recipient": "country/KEN", "donor": _G7}, [_G7], False),
    ],
    ids=[
        "other-role-unbound-over-several",
        "other-role-one-place",
        "other-role-pinned",
        "other-role-listed",
    ],
)
def test_a_role_beside_one_drawing_several_series_keeps_one_place(
    select: dict[str, Any], others: list[list[str]], several: bool
) -> None:
    """A line chart whose donors draw seven series cannot draw a second
    recipient as well."""
    intent = {"type": "line_chart", "select": select}

    assert card_unit.takes_several(intent, ["country/KEN"], others) is several


def _france_kenya_block(years: tuple[int, int] = (1978, 2024)) -> dict[str, Any]:
    """The block of France's aid to Kenya, whose part covers `years`."""
    return _part_block("spec_85bd3b844a3a080e524ee49dfd344bba", _KENYA, _FRANCE, years=years)


# The `/v2` definition dfo-apis stores for France's aid to Kenya: every year it holds.
_FK_DEFINITION: dict[str, Any] = {**_BASE_DEFINITION, "window": {"kind": "all"}}


_FETCHED_2016_2024 = {"window": {"start": "2016", "end": "2024"}}


@pytest.mark.parametrize(
    ("intent", "drawn", "window"),
    [
        (
            {"type": "stat_card", "select": {"stat_var": "dcid:Aid"}},
            {"type": "stat_card", "period": "2023"},
            (2023, 2023, True),
        ),
        (
            {"type": "bar_chart", "select": {"destination": ["country/KEN", "country/UGA"]}},
            {"type": "bar_chart", "category_axis": {"mode": "entity", "period": "2021"}},
            (2021, 2021, True),
        ),
        (
            {"type": "bar_chart", "select": {"stat_var": "dcid:Aid"}},
            {"type": "bar_chart", "category_axis": {"mode": "entity", "period": "2021"}},
            (2021, 2021, True),
        ),
        (
            {"type": "bar_chart", "select": {"stat_var": "dcid:Aid"}},
            {
                "type": "bar_chart",
                "category_axis": {"mode": "period", "window": {"start": "2016", "end": "2024"}},
            },
            (2016, 2024, None),
        ),
        ({"type": "stat_card", "select": {"stat_var": "dcid:Aid"}}, {"type": "stat_card"}, None),
        (
            {"type": "line_chart", "select": {"stat_var": "dcid:Aid"}},
            {"type": "line_chart"},
            (2016, 2024, None),
        ),
        (
            {"type": "table", "select": {"destination": ["country/KEN", "country/UGA"]}},
            {"type": "table"},
            (2016, 2024, None),
        ),
    ],
    ids=[
        "key-number",
        "bar-per-listed-member",
        "bar-per-unbound-member",
        "bar-per-year",
        "key-number-period-unread",
        "line-chart",
        "table",
    ],
)
def test_a_card_showing_one_value_offers_the_year_it_draws(
    intent: dict[str, Any], drawn: dict[str, Any], window: tuple[int, int, bool | None] | None
) -> None:
    """Fetched over 2016 to 2024, a card showing one value per series draws
    one year, which its offer names as both bounds, read off the drawn
    payload, since the platform's fact summary states no window for it. One
    whose drawn year cannot be read offers no years. Other cards offer the
    years their fact summary states. A change to a range is refused exactly
    where the offer is of one year at a time."""
    block = _france_kenya_block()
    card = card_unit.encoded(
        card_unit.UnitCard(spec_id=block["spec_id"], args={}),
        block,
        intent=intent,
        component={"payload": {"component": drawn}},
    )

    offer = changes.card_changes(card, block, fact_summary=_FETCHED_2016_2024)

    offered = offer.window if offer is not None else None
    got = (offered.start_year, offered.end_year, offered.single) if offered else None
    assert got == window
    if offered is not None and offered.single:
        assert offered.start_year == offered.end_year == card.drawn_year
    if offer is not None:
        change = WindowChange(kind="window", start_year=2016, end_year=2021)
        moved = moves._window_move(card, None, offer, change)
        one_year = ("change_not_offered", "This card shows one year at a time.")
        assert (moved == one_year) is (offered is not None and offered.single is True)


@pytest.mark.parametrize(
    ("held", "intent", "window"),
    [
        pytest.param(
            (2001, 2024, []), "line_chart", (2020, 2020, 2001, 2024, None, None), id="one-year-line"
        ),
        pytest.param(
            (2001, 2024, []), "stat_card", (2020, 2020, 2001, 2024, None, True), id="key-number"
        ),
        pytest.param(
            (2001, 2024, [2003, 2007]),
            "line_chart",
            (2020, 2020, 2001, 2024, [2003, 2007], None),
            id="gap-years",
        ),
        pytest.param(
            (2001, 2024, None),
            "line_chart",
            (2020, 2020, 2001, 2024, None, None),
            id="gaps-unknown",
        ),
        pytest.param((2020, 2020, []), "line_chart", None, id="one-year-of-data"),
        pytest.param(None, "line_chart", None, id="states-no-years-with-data"),
    ],
)
def test_a_card_of_one_year_offers_the_years_its_series_hold(
    held: tuple[int, int, list[int] | None] | None,
    intent: str,
    window: tuple[int, int, int, int, list[int] | None, bool | None] | None,
) -> None:
    """A part read over 2020 alone serves that year and states the years its series hold
    data in, which are the ones its card can change to. One holding no other year, or
    stating none, offers no years."""
    part = described_part(_BASE, "Aid", years=(2020, 2020))
    part["names"] = [_KENYA, _FRANCE]
    if held is not None:
        part = with_years_held(part, *held)
    check_body("Coverage", part["coverage"])
    block = spec_block_view(part)
    card = card_unit.encoded(
        card_unit.UnitCard(spec_id=_BASE, args={}),
        block,
        intent={"type": intent, "select": {"stat_var": "dcid:Aid"}},
        component={"payload": {"component": {"type": intent, "period": "2020"}}},
    )

    offer = changes.card_changes(
        card, block, fact_summary={"window": {"start": "2020", "end": "2020"}}
    )

    offered = offer.window if offer is not None else None
    assert (
        offered
        and (
            offered.start_year,
            offered.end_year,
            offered.first_year,
            offered.last_year,
            offered.missing_years,
            offered.single,
        )
    ) == window


@pytest.mark.parametrize(
    ("served", "last_held"),
    [
        pytest.param((1980, 2030), 2024, id="projections"),
        pytest.param((1980, 2025), 2024, id="partial-last-year"),
    ],
)
def test_a_narrowed_card_offers_the_years_its_dataset_serves_beyond_the_reported(
    served: tuple[int, int], last_held: int
) -> None:
    """The years with data leave out the projected and partly reported ones, which the
    dataset serves. A card of it narrowed to 2020 to 2024 offers them, and a change
    outside the offer is refused with the span the offer names."""
    part = with_years_held(described_part(_BASE, "Aid", years=served), 1980, last_held, [1988])
    part["names"] = [_KENYA, _FRANCE]
    block = spec_block_view(part)
    card = card_unit.encoded(
        card_unit.UnitCard(spec_id=_BASE, args={}),
        block,
        intent={"type": "line_chart", "select": {"stat_var": "dcid:Aid"}},
        component={"payload": {"component": {"type": "line_chart"}}},
    )
    offer = changes.card_changes(
        card, block, fact_summary={"window": {"start": "2020", "end": "2024"}}
    )

    assert offer is not None
    assert offer.window is not None
    assert (offer.window.first_year, offer.window.last_year) == served
    assert offer.window.missing_years == [1988]

    def moved(start: int, end: int) -> tuple[Any, str]:
        change = WindowChange(kind="window", start_year=start, end_year=end)
        return moves._window_move(card, None, offer, change)

    edit, words = moved(2020, served[1])
    assert isinstance(edit, DatasetEdit)
    assert words == f"2020 to {served[1]}"
    assert moved(1980, served[1] + 1) == (
        "change_not_offered",
        f"The data runs from {served[0]} to {served[1]}.",
    )
    assert moved(1988, 1988) == ("change_no_data", "The data holds no figures for 1988.")


@pytest.mark.parametrize(
    ("held", "served", "run", "years"),
    [
        pytest.param(
            (1980, 2010, [1988]),
            (2013, 2030),
            None,
            (1980, 2030, [1988, 2011, 2012]),
            id="served-after-the-held",
        ),
        pytest.param(
            (2013, 2024, []),
            (2009, 2010),
            None,
            (2009, 2024, [2011, 2012]),
            id="served-before-the-held",
        ),
        pytest.param((1980, 2010, []), (2011, 2030), None, (1980, 2030, []), id="touching"),
        pytest.param(
            (1980, 2024, [1988, 2022]),
            (1980, 2024),
            (2022, True),
            (1980, 2024, [1988]),
            id="partial-year-served",
        ),
        pytest.param(
            (1980, 2024, [1988, 2022]),
            (1980, 2024),
            (2022, False),
            (1980, 2024, [1988, 2022]),
            id="partial-year-left-out",
        ),
    ],
)
def test_the_missing_years_are_those_neither_span_holds(
    held: tuple[int, int, list[int]],
    served: tuple[int, int],
    run: tuple[int, bool] | None,
    years: tuple[int, int, list[int]],
) -> None:
    """The years between two spans that do not touch hold nothing the part states. A
    partly reported year is no year with data, so the gaps list it, and the part holds
    figures for it where its read serves it."""
    part = with_years_held(described_part(_BASE, "Aid", years=served), *held)
    if run is not None:
        partial, drawn = run
        part["coverage"]["held_back_runs"] = [
            {
                "start_year": partial,
                "end_year": partial,
                "partial": True,
                "served": drawn,
                "source": "dc/base/Aid",
            }
        ]
    check_body("Coverage", part["coverage"])

    assert changes.years_held(spec_block_view(part)) == years


_PROJECTED = {"kind": "all", "include": ["projected"]}


@pytest.mark.parametrize(
    ("drawn", "years", "drawn_window", "pinned"),
    [
        (
            {"type": "stat_card", "period": "2023"},
            (2023, 2023),
            None,
            {"kind": "range", "from": 2023, "to": 2023},
        ),
        (
            {"type": "stat_card", "period": "2023"},
            None,
            _PROJECTED,
            {"kind": "range", "from": 2023, "to": 2023, "include": ["projected"]},
        ),
        (
            {"type": "stat_card", "period": "2020"},
            None,
            {"kind": "range", "from": 2015, "to": 2020, "include": ["partial"]},
            {"kind": "range", "from": 2020, "to": 2020, "include": ["partial"]},
        ),
        ({"type": "line_chart"}, None, None, None),
    ],
    ids=[
        "key-number-on-one-year-of-data",
        "key-number-whose-dataset-asks-for-projected-years",
        "key-number-on-a-copy-keeps-its-include",
        "line-chart-reads-the-dataset-as-it-stands",
    ],
)
@pytest.mark.parametrize(
    ("unit", "unit_set"),
    [
        ("dcid:USD", {"facets": {"provenance": "CRS", "unit": "USD"}}),
        (
            "USD/constant/2024/donor",
            {
                "facets": {"provenance": "CRS"},
                "unit": {"currency": "USD", "prices": "constant", "base_year": 2024},
            },
        ),
    ],
    ids=["unit-node", "converted-unit"],
)
async def test_the_picker_and_a_change_of_places_read_one_dataset(
    monkeypatch: pytest.MonkeyPatch,
    drawn: dict[str, Any],
    years: tuple[int, int] | None,
    drawn_window: dict[str, Any] | None,
    pinned: dict[str, Any] | None,
    unit: str,
    unit_set: dict[str, Any],
) -> None:
    """The picker lists places from route 7 for the dataset the card draws, posting
    only the one edit that pins what the card shows and its definition leaves unstated:
    the year a key number draws, with the `include` of the window it reads, the
    facets the card was drawn with, and a converted unit it was drawn in as route 5's
    `set.unit`, which is no facet node. A change of places posts the edit route 7 wrote for
    the place picked, of that same dataset, and draws the places picked beside the
    other role's. A card whose definition states it all lists the places of its own
    dataset and posts nothing."""
    block = _france_kenya_block(years or (1978, 2024))
    definition = {**_FK_DEFINITION, **({"window": drawn_window} if drawn_window else {})}
    card = card_unit.encoded(
        card_unit.UnitCard(spec_id=block["spec_id"], args={}, dataset_id=_COPY),
        block,
        intent={"type": drawn["type"], "select": {"stat_var": "dcid:Aid"}},
        component={"payload": {"component": drawn}},
    )
    card = replace(card, facets={"provenance": "dcid:CRS", "unit": unit})
    offer = changes.card_changes(card, block, fact_summary=_FETCHED_2016_2024, places=True)
    assert offer is not None
    posted: list[DatasetEdit] = []

    class Apis:
        async def post_dataset_edit(self, *, edit: DatasetEdit) -> dict[str, Any]:
            posted.append(edit)
            return checked_body("POST", "/v2/datasets", 201, dataset(_PINNED))

    monkeypatch.setattr(place_options, "record_lookup_client", Apis)
    asked: list[str] = []

    async def door(*, dataset_id: str, role: str) -> Any:
        asked.append(dataset_id)
        return (("country/UGA", "Uganda", _pick("country/UGA", base=dataset_id)),), False

    facets = card_unit.bound_facets(card, definition)
    listed = await place_options.read_role_places(
        door,
        dataset_id=await place_options.drawn_dataset(
            card.drawn, changes.drawn_set(card, definition, facets)
        ),
        role="destination",
    )
    change = PlacesChange(kind="places", role="destination", entities=["country/UGA"])
    moved = moves._places_move("cmp_1", "Aid to Kenya", card, block, offer, change, listed)
    assert isinstance(moved, moves.ChangeMove)

    expected = {**({"window": pinned} if pinned is not None else {}), **unit_set}
    assert [edit.body() for edit in posted] == [{"base": _COPY, "set": expected}]
    assert asked == [_PINNED]
    assert moved.edit.body() == _pick("country/UGA", base=_PINNED)
    assert moved.places == {"destination": ["country/UGA"], "origin": ["country/FRA"]}


@pytest.mark.parametrize(("include", "refused"), [(["projected"], False), (["estimated"], True)])
def test_a_years_change_keeps_the_include_on_record_or_is_refused(
    include: list[str], refused: bool
) -> None:
    """A change of years keeps the window `include` the definition on record states. One
    outside route 5's contract refuses the change, which the route answers as one not
    offered."""
    card = card_unit.UnitCard(spec_id=_SPEC, args={})
    offer = CardChanges(
        spec_id=_SPEC,
        window=WindowOffer(start_year=2015, end_year=2023, first_year=1978, last_year=2024),
    )
    # Spread rather than `edited`, since the schema refuses an `include` outside route 5's
    # contract, which a definition on record can still state.
    definition = {**identity_v2.vector("no-family"), "window": {"kind": "all", "include": include}}
    change = WindowChange(kind="window", start_year=2010, end_year=2020)

    edit, words = moves._window_move(card, definition, offer, change)

    if refused:
        assert (edit, words) == ("change_not_offered", "This card's years cannot change.")
    else:
        assert isinstance(edit, DatasetEdit)
        assert edit.body()["set"]["window"]["include"] == include


async def test_a_card_its_definition_states_lists_its_own_places_and_posts_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A line chart drawn with the facets its dataset's definition binds pins nothing.
    The picker reads route 7 on the card's own dataset id and posts no edit."""
    card = card_unit.UnitCard(
        spec_id=_SPEC, args={}, dataset_id=_COPY, facets={"provenance": "dcid:CRS"}
    )
    definition = {**_FK_DEFINITION, "facets": {"provenance": "CRS"}}

    def no_client() -> None:
        raise AssertionError("posted an edit")

    monkeypatch.setattr(place_options, "record_lookup_client", no_client)

    dataset = await place_options.drawn_dataset(
        card.drawn,
        changes.drawn_set(card, definition, card_unit.bound_facets(card, definition)),
    )

    assert dataset == _COPY


def test_a_pick_of_several_places_posts_one_edit_holding_each_place_listed() -> None:
    """Each route 7 item's edit binds the role to its one place and closes the role the
    dataset holds open. A pick of two posts one edit binding both, in pick order, with
    the role closed once."""
    opened = {"clear": ["open_roles.recipient"]}
    listed = place_options.RolePlaces(
        places=(("country/KEN", "Kenya"), ("country/UGA", "Uganda")),
        truncated=False,
        edits={
            "country/KEN": {**_pick("country/KEN"), **opened},
            "country/UGA": {**_pick("country/UGA"), **opened},
        },
    )

    one = place_options.picked_edit(listed, ["country/KEN"])
    both = place_options.picked_edit(listed, ["country/UGA", "country/KEN"])

    assert one.body() == {**_pick("country/KEN"), **opened}
    assert both.body() == {
        "base": _DATASET,
        "set": {"roles": {"recipient": ["country/UGA", "country/KEN"]}},
        "clear": ["open_roles.recipient"],
    }


def test_a_single_window_naming_a_range_is_refused_on_the_wire() -> None:
    with pytest.raises(ValidationError):
        WindowOffer(start_year=2016, end_year=2024, first_year=1970, last_year=2024, single=True)


async def test_a_roles_places_are_listed_by_label() -> None:
    """Search lists places by ref; a reader reads them by name, accents and
    case ignored."""
    listed = (
        ("country/ABW", "Aruba"),
        ("country/AFG", "Afghanistan"),
        ("country/CIV", "Côte d'Ivoire"),
        ("country/TUR", "Türkiye"),
        ("country/TZA", "Tanzania"),
        ("country/ZAF", "south Africa"),
        ("country/CMR", "Cameroon"),
    )

    async def door(**_: Any) -> tuple[tuple[place_options.PlaceItem, ...], bool]:
        return tuple((ref, label, _pick(ref)) for ref, label in listed), False

    read = await place_options.read_role_places(door, dataset_id=_DATASET, role="destination")

    assert [label for _, label in read.places] == [
        "Afghanistan",
        "Aruba",
        "Cameroon",
        "Côte d'Ivoire",
        "south Africa",
        "Tanzania",
        "Türkiye",
    ]


# --- a card on a sum of its one retrieval -----------------------------------

_OPS = ("ops_" + "c" * 32, "ocv_" + "3" * 32)
_SUM = {"aggregation": "sum", "group_by": ["time_period", "financingRecipient"]}
_LEFT_OUT = {"column": "financingProvider", "values": ["country/USA"]}


def _sum_node(parameters: Mapping[str, Any], inputs: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "frame": {"spec_id": _OPS[0], "content_version": _OPS[1]},
        "op_spec": {
            "identity_version": "ops1",
            "verb": "aggregate",
            "frame_ref": {"spec_id": _SPEC, "content_version": _CV},
            "parameters": dict(parameters),
        },
        "inputs": dict(inputs),
    }


# The tree node of the one root a sum reads, as the runner stores it
# (`common.apis.recipe`).
_ROOT_NODE = {"frame": {"spec_id": _SPEC, "content_version": _CV}, "root": 0}
_INPUT = {"frame_ref": _ROOT_NODE}


def _root(spec_id: str = _SPEC) -> dict[str, Any]:
    pair = {"spec_id": spec_id, "content_version": _CV}
    return {"schema_version": 1, "frame": pair, "dataset": pair, "options": {}, "scope": {}}


def _sum_recipe(**changed: Any) -> dict[str, Any]:
    """The recipe dfo-apis' runner stores for a sum by year of one
    retrieval, with the members `changed` names in place."""
    return {
        "schema_version": 1,
        "tree": _sum_node(_SUM, {"frame_ref": _ROOT_NODE}),
        "roots": [_root()],
        "anchor": None,
        "left_out": None,
        **changed,
    }


@pytest.mark.parametrize("fault", [None, "other-drawing", "other-recipe"])
async def test_a_native_card_uses_the_archived_sum_only_for_its_certified_pair(
    fault: str | None,
) -> None:
    canonical = ("spec_" + "e" * 32, "cv_" + "e" * 32)
    lineage = replace(_lineage(canonical), requested=_OPS)
    path = f"/internal/presentation/datasets/{_OPS[0]}/versions/{_OPS[1]}"
    asked: list[str] = []

    def reply(request: httpx2.Request) -> httpx2.Response:
        assert request.method == "GET"
        assert request.headers["x-dfo-principal"] == "refresh"
        assert not request.url.query
        asked.append(request.url.path)
        if request.url.path == f"{path}/reference":
            return httpx2.Response(
                200,
                json={
                    "dataset": canonical[0],
                    "version": _CV if fault == "other-drawing" else canonical[1],
                },
            )
        assert request.url.path == f"{path}/recipe"
        return httpx2.Response(
            200,
            json={
                "dataset": _OPS[0],
                "version": "ocv_" + "0" * 32 if fault == "other-recipe" else _OPS[1],
                "recipe": _sum_recipe(
                    normal_form_hash="rnf_" + "3" * 32,
                    replay_key="rpk_" + "3" * 32,
                    execution_identity="analysis-1",
                ),
            },
        )

    settings = DataSettings(v2_graph_enabled=True, live_refresh_principal="refresh")
    async with UpstreamClient(
        settings=settings, transport=StubTransport(reply, apis=settings.dfo_apis_url)
    ) as upstream:
        set_data_client(upstream)
        try:
            total = await card_unit.read_summed_frame(lineage)
        finally:
            set_data_client(None)

    if fault is None:
        assert total == card_unit.SummedFrame(
            frame=canonical, root=(_SPEC, _CV), served=(_SPEC, _CV), parameters=_SUM
        )
        assert unit_card(_component(canonical[0]), lineage, total=total) is not None
    else:
        assert total is None
    assert asked == [f"{path}/reference", *([f"{path}/recipe"] if fault != "other-drawing" else [])]


@pytest.mark.parametrize(
    ("recipe", "summed"),
    [
        (_sum_recipe(), True),
        (
            _sum_recipe(
                tree=_sum_node(
                    _SUM
                    | {
                        "leave_out": [
                            _LEFT_OUT
                            | {
                                "covered": {
                                    "country/USA": {"refs": ["country/USA"], "group": False}
                                }
                            }
                        ]
                    },
                    {"frame_ref": _ROOT_NODE},
                )
            ),
            True,
        ),
        (_sum_recipe(roots=[_root(), _root("spec_" + "f" * 32)]), False),
        (_sum_recipe(anchor={"period": "2023", "rule": "half", "left_out": []}), False),
        (
            _sum_recipe(
                tree=_sum_node(
                    {"aggregation": "sum", "group_by": ["financingRecipient"]},
                    {"frame_ref": _ROOT_NODE},
                )
            ),
            False,
        ),
        (
            _sum_recipe(tree=_sum_node(_SUM | {"aggregation": "mean"}, {"frame_ref": _ROOT_NODE})),
            False,
        ),
        (
            _sum_recipe(
                tree=_sum_node(_SUM, {"frame_ref": _sum_node(_SUM, {"frame_ref": _ROOT_NODE})})
            ),
            False,
        ),
        (
            _sum_recipe(tree=_sum_node(_SUM | {"anchor_key": "k"}, {"frame_ref": _ROOT_NODE})),
            False,
        ),
        (_sum_recipe(roots=[_root() | {"scope": {"columns": ["party_kind"]}}]), False),
        (_sum_recipe(tree=_sum_node(_SUM | {"unit": "dcid:CurrencyUSD"}, _INPUT)), True),
        (
            _sum_recipe(
                tree=_sum_node(_SUM | {"unit": {"base": "CurrencyUSD", "year": 2020}}, _INPUT)
            ),
            False,
        ),
        (
            _sum_recipe(
                tree=_sum_node(
                    _SUM,
                    {
                        "frame_ref": _ROOT_NODE
                        | {"frame": {"spec_id": _OPS[0], "content_version": _OPS[1]}}
                    },
                )
            ),
            False,
        ),
    ],
    ids=[
        "one-sum-by-year",
        "leaves-one-out",
        "two-roots",
        "anchor",
        "no-period",
        "another-function",
        "two-nodes",
        "unknown-parameter",
        "unknown-root-scope",
        "unit-ref-pin",
        "converted-unit-pin",
        "input-names-another-frame",
    ],
)
async def test_only_one_sum_by_year_of_one_retrieval_can_change(
    monkeypatch: pytest.MonkeyPatch, recipe: dict[str, Any], summed: bool
) -> None:
    """A card on a derived frame reads its recipe once, and changes only when
    the recipe is one `aggregate` sum by year over the card's one retrieval:
    the card then reads the retrieval as a plain card does, keeping the sum,
    and stores it where a release that reads no sum finds no arguments."""
    read: list[object] = []

    async def recipe_of(ref: object) -> dict[str, Any]:
        read.append(ref)
        return recipe

    monkeypatch.setattr(card_unit, "derived_recipe", recipe_of)
    lineage = _lineage(_OPS)

    total = await card_unit.read_summed_frame(lineage)
    card = unit_card(_component(_OPS[0]), lineage, total=total)

    assert len(read) == 1
    assert (card is not None) is summed
    if card is not None:
        recorded = recipe["tree"]["op_spec"]["parameters"]
        sent = recorded | ({"leave_out": [_LEFT_OUT]} if "leave_out" in recorded else {})
        assert (card.spec_id, card.args, card.total) == (
            _SPEC,
            {},
            card_unit.SummedFrame(
                frame=_OPS,
                root=(_SPEC, _CV),
                served=(_SPEC, _CV),
                parameters=sent,
            ),
        )
        stored = card.as_json()
        assert "args" not in stored
        assert card_unit.UnitCard.from_json(stored) == card


def _f91b184f_from_json(stored: Any) -> tuple[str, dict[str, Any]] | None:
    """A frozen copy of `UnitCard.from_json` at commit f91b184f, the release a
    rollback returns to, giving the `spec_id` and `args` of the card it reads.
    That release fetches a unit change with `args` and ignores every other
    key."""
    if not isinstance(stored, Mapping):
        return None
    spec_id, args = stored.get("spec_id"), stored.get("args")
    if not isinstance(spec_id, str) or not spec_id or not isinstance(args, Mapping):
        return None
    return spec_id, dict(args)


_ARGS = {"breakdown": {"code_system": "crsPurpose", "level": 0}}
_COPY = "spec_" + "d" * 32
# The dataset route 5 stores for the edit pinning what a card shows.
_PINNED = "spec_" + "e" * 32
_PLACES = {"destination": ["country/UGA", "country/KEN"]}


def _drawn_on_a_scoped_retrieval() -> card_unit.UnitCard:
    """A card as first drawn from a retrieval that named a scope over its
    Search block (`_retrieval_card`)."""
    lineage = _lineage((_SPEC, _CV))
    blocks = _blocks(
        {_BASE: _BASE_DEFINITION, _SPEC: {**_BASE_DEFINITION, "roles": _UGANDA}},
        **{_BASE: _part_block(_BASE, _KENYA, _FRANCE)},
    )
    card = unit_card(_component(), lineage, blocks)
    assert card is not None
    assert card.dataset_id == _SPEC
    return card


def _summed_and_scoped() -> card_unit.UnitCard:
    """A card on a sum whose years changed."""
    return card_unit.UnitCard(
        spec_id=_SPEC,
        args=_ARGS,
        dataset_id=_COPY,
        total=card_unit.SummedFrame(
            frame=_OPS, root=(_SPEC, _CV), served=(_SPEC, _CV), parameters=_SUM
        ),
        left_out="without France",
    )


@pytest.mark.parametrize(
    ("build", "offered"),
    [
        (lambda: card_unit.UnitCard(spec_id=_SPEC, args=_ARGS, dataset_id=_COPY), False),
        (
            lambda: card_unit.UnitCard(spec_id=_SPEC, args=_ARGS, dataset_id=_COPY, places=_PLACES),
            False,
        ),
        (_drawn_on_a_scoped_retrieval, False),
        (_summed_and_scoped, False),
        (lambda: card_unit.UnitCard(spec_id=_SPEC, args=_ARGS), True),
    ],
    ids=["years-change", "places-change", "drawn-scoped", "summed-and-scoped", "unscoped"],
)
def test_the_rolled_back_release_offers_no_unit_change_on_a_card_drawing_a_copy(
    build: Any, offered: bool
) -> None:
    """A card drawing route 5's copy of its spec, whether a change made it or its
    retrieval read it, is stored where the f91b184f reader finds no arguments, so that
    release, which fetches a unit change of the spec as stored, offers the card
    none. A card on a sum is stored under `summed` whatever it draws. A card
    drawing its spec keeps the shape that release reads. This harness reads
    each record back as the card it stored."""
    card = build()
    stored = json.loads(json.dumps(card.as_json()))

    assert _f91b184f_from_json(stored) == ((card.spec_id, card.args) if offered else None)
    if card.total is not None:
        assert "args" not in stored
        assert "scoped" not in stored
    assert card_unit.UnitCard.from_json(stored) == card


@pytest.mark.parametrize("places", [None, _PLACES], ids=["years-change", "places-change"])
def test_a_card_drawing_a_copy_stored_with_its_arguments_at_the_top_level_reads_back(
    places: dict[str, list[str]] | None,
) -> None:
    """A record of a card drawing a copy whose arguments sit at the top level beside
    its `dataset_id` reads as the same card."""
    stored = {
        "spec_id": _SPEC,
        "args": _ARGS,
        "dataset_id": _COPY,
        **({"places": places} if places else {}),
    }

    assert card_unit.UnitCard.from_json(stored) == card_unit.UnitCard(
        spec_id=_SPEC, args=_ARGS, dataset_id=_COPY, places=places
    )


_RECORDED_SUM = json.loads(
    (Path(__file__).parents[2] / "fixtures" / "cards" / "recorded_summed_manifest.json").read_text()
)


async def test_the_recorded_sum_of_health_aid_to_kenya_reads_as_one_sum_by_year(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The recorded manifest of the sum by year and recipient of health aid
    to Kenya. Its tree names each node's frame, the root node's
    among them, and its root is stored under a pair of its own beside the
    pair the data API serves (`dataset`). The card's lineage holds the
    retrieval under the frame key the harness recorded for it
    (`cv_28dd…`), a third pair. The card reads it as one sum of that
    retrieval, matched by the served pair, and keeps the served pair to
    describe it by."""
    manifest = _RECORDED_SUM
    tree, (root,) = manifest["recipe"]["tree"], manifest["recipe"]["roots"]
    assert tree["inputs"]["frame_ref"] == {"root": 0, "frame": root["frame"]}
    assert root["frame"] != root["dataset"]
    ops = (manifest["spec_id"], manifest["content_version"])
    stored = (root["frame"]["spec_id"], root["frame"]["content_version"])
    served = (root["dataset"]["spec_id"], root["dataset"]["content_version"])

    async def manifest_of(ref: Any) -> dict[str, Any]:
        assert (ref.spec_id, ref.content_version) == ops
        return manifest

    monkeypatch.setattr(derived_frames, "read_derived_manifest", manifest_of)
    retrieval = version_result(version_facts(dataset=served[0], version=served[1]))
    keyed = (served[0], "cv_28dd5e9a76102736b2088a5eb928979a")
    assert keyed not in {stored, served}
    lineage = CardLineage(
        component_id="cmp_1", frame=ops, lineage=(ProvenanceInput(*keyed, retrieval),)
    )

    total = await card_unit.read_summed_frame(lineage)

    assert total == card_unit.SummedFrame(
        frame=ops, root=stored, served=served, parameters=tree["op_spec"]["parameters"]
    )


_PLAN_SUM_CARD = json.loads(
    (Path(__file__).parents[2] / "fixtures" / "cards" / "recorded_plan_sum_card.json").read_text()
)


@pytest.mark.xfail(
    strict=True,
    reason="summed frame recipe: the recorded derived manifest's root names the version 1 "
    "pair its retrieval was served under, which a converted lineage serves under the /v2 "
    "dataset; sums on /v2 are a route 5 derive, not yet built",
)
async def test_a_plan_runs_recorded_sum_offers_its_years_and_its_one_recipient(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A plan run drew the sum by year of health aid to Kenya. The runner
    recorded the retrieval it summed under a frame pair of its own, which
    differs from the lineage's frame key and from the store's, and all three
    name the pair the data API serves. The card is read as the plan path reads it
    (`read_summed_frame`, then `harness.studio.translate.translator.Translator._changeable_card`)
    and offers
    its years and its one recipient."""
    recorded = _PLAN_SUM_CARD
    manifest = recorded["derived_manifest"]
    (root,) = manifest["recipe"]["roots"]
    (stored,) = lineage_from_json(recorded["lineage"])
    # The lineage as a load converts it: its dataset imported to a `/v2` dataset.
    imported = "spec_" + "9" * 32
    member = ProvenanceInput(
        imported,
        stored.content_version,
        version_1.version_result(
            stored.manifest, dataset_id=imported, aliases={str(stored.spec_id): imported}
        ),
    )
    assert (member.spec_id, member.content_version) != tuple(root["frame"].values())
    assert member.served_ref == root["dataset"]
    ops = (manifest["spec_id"], manifest["content_version"])

    async def manifest_of(ref: Any) -> dict[str, Any]:
        assert (ref.spec_id, ref.content_version) == ops
        return manifest

    monkeypatch.setattr(derived_frames, "read_derived_manifest", manifest_of)
    component = recorded["component"]
    lineage = CardLineage(component_id=component["component_id"], frame=ops, lineage=(member,))
    # The recorded resolve block's dataset, its recipient and the years it holds, as
    # the block of a route 4 part describing it.
    recorded_block = recorded["search_block"]
    held = recorded_block["resolved"]["years_with_data"]
    block = _part_block(
        recorded_block["spec_id"],
        _KENYA,
        years=(held["start_year"], held["end_year"]),
    )
    conversation = ConversationState(conversation_id="c1")
    conversation.turn.specs = {block["spec_id"]: block}
    translator = Translator(
        conversation=conversation,
        recorder=RecordingExecutor(_no_call, store=unconnected_store()),
        places=True,
    )
    created = component_created(component, step_id="s1")

    card = translator._changeable_card(
        component,
        lineage,
        created=created,
        intent=recorded["stored_intent"],
        total=await card_unit.read_summed_frame(lineage),
    )

    assert card is not None and created.card_changes is not None
    window = created.card_changes.window
    drawn = component["fact_summary"]["window"]
    assert window is not None
    assert (str(window.start_year), str(window.end_year)) == (drawn["start"], drawn["end"])
    (places,) = created.card_changes.places or ()
    assert [place.id for place in places.chosen] == recorded_block["definition"]["identity"][
        "entities"
    ]["destination"]


async def _no_call(*, tool: str, args: dict[str, Any], **_: Any) -> dict[str, Any]:
    raise AssertionError(f"no tool call expected, got {tool}")


async def test_a_card_on_its_retrievals_own_frame_reads_no_recipe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only a derived frame resting on one retrieval has its recipe read."""

    async def recipe_of(ref: object) -> dict[str, Any]:
        raise AssertionError(f"read the recipe of {ref}")

    monkeypatch.setattr(card_unit, "derived_recipe", recipe_of)

    assert await card_unit.read_summed_frame(_lineage((_SPEC, _CV))) is None
    assert await card_unit.read_summed_frame(_lineage(_OPS, members=2)) is None


def _summed_card(shown: dict[str, list[str]], *, cut: bool = False) -> card_unit.UnitCard:
    """A line chart on the sum by year and recipient of France to Kenya,
    showing the places `shown` names."""
    block = _france_kenya_block()
    return card_unit.UnitCard(
        spec_id=block["spec_id"],
        args={},
        places={role: list(refs) for role, refs in shown.items()},
        labels={"country/KEN": "Kenya", "country/FRA": "France", "country/DEU": "Germany"},
        roles=dict.fromkeys(shown, True),
        shown=shown,
        most=dict.fromkeys(shown, 10),
        cut=cut,
        years=card_unit.ScopeYears(
            spec_id=block["spec_id"],
            entities=shown,
            first=1978,
            last=2024,
        ),
        total=card_unit.SummedFrame(
            frame=_OPS, root=(_SPEC, _CV), served=(_SPEC, _CV), parameters=_SUM
        ),
    )


@pytest.mark.parametrize(
    ("donors", "left_out", "offered"),
    [
        (
            ["country/FRA"],
            {"group_by": [*_SUM["group_by"], "financingProvider"], "leave_out": [_LEFT_OUT]},
            {"destination": (True, 10)},
        ),
        (["country/FRA"], {}, {"destination": (True, 10), "origin": (False, 1)}),
        (["country/FRA"], {"leave_out": [_LEFT_OUT]}, {"destination": (True, 10)}),
        (["country/FRA", "country/DEU"], {}, {"destination": (True, 10)}),
    ],
    ids=["a-list-without-a-donor", "one-donor", "a-donor-left-out", "summed-donors"],
)
def test_a_sum_offers_the_places_it_keeps_apart_and_not_the_ones_it_adds_up(
    donors: list[str], left_out: dict[str, Any], offered: dict[str, tuple[bool, int]]
) -> None:
    """The sum keeps each recipient apart and adds up the donors. The
    recipient changes as on a plain card. One donor changes only to one other,
    so the sum still runs over one donor; two donors summed offer no change,
    since others would give another sum under the same title, and nor does a
    side the sum leaves a donor out of. A card holding no words for who its sum
    leaves out offers nothing. Its unit cannot change."""
    block = _france_kenya_block()
    card = _summed_card({"destination": ["country/KEN"], "origin": donors})
    assert card.total is not None
    total = replace(card.total, parameters=_SUM | left_out)
    card = replace(card, total=total, left_out="without United States" if left_out else None)

    offer = changes.card_changes(card, block, fact_summary=_FETCHED_2016_2024, places=True)

    assert offer is not None and offer.window is not None
    assert {p.role: (p.multiple, p.max) for p in offer.places or ()} == offered
    assert changes.card_unit_change(card, block) is None
    unsaid = changes.card_changes(
        replace(card, left_out=None), block, fact_summary=_FETCHED_2016_2024, places=True
    )
    assert (unsaid is None) is bool(left_out)


def test_a_sum_cut_to_its_largest_members_offers_nothing() -> None:
    block = _france_kenya_block()
    card = _summed_card({"destination": ["country/KEN"], "origin": ["country/FRA"]}, cut=True)

    assert changes.card_changes(card, block, fact_summary=_FETCHED_2016_2024, places=True) is None


# --- recorded cards: a select is keyed by the frame's columns ----------------

_RECORDED = json.loads(
    (Path(__file__).parents[2] / "fixtures" / "cards" / "recorded_card_selects.json").read_text()
)
_RECORDED_CARDS = [name for name in _RECORDED if not name.startswith("_")]


@pytest.mark.parametrize("name", _RECORDED_CARDS)
def test_a_recorded_select_is_keyed_by_its_frames_columns(name: str) -> None:
    """The control every recorded-card test rests on. The select the card
    wrote, and the one the platform resolved from it, name the columns its
    series carry, a flow role's places under the party column."""
    card = _RECORDED[name]
    columns = {key for series in card["fact_summary"]["series"] for key in series["coordinates"]}

    for select in (card["select"], card["written_select"]):
        assert set(select) <= columns
        assert not {"destination", "origin"} & set(select)


def test_a_recorded_card_offers_the_places_its_select_draws() -> None:
    """Health aid to Kenya by provider, as recorded, has a frame holding
    Kenya, Tanzania and Uganda and a select drawing Kenya under
    `financingRecipient`. The offer names Kenya alone."""
    card = _RECORDED["health_aid_kenya_by_provider"]
    (recorded,) = card["card_changes"]["places"]
    held = {"destination": [place["id"] for place in recorded["chosen"]]}
    assert held == {"destination": ["country/KEN", "country/TZA", "country/UGA"]}
    select = card["written_select"]
    assert select["financingRecipient"] == "country/KEN"

    shown = card_unit._selected_places(held, {"type": card["type"], "select": select})

    assert shown == {"destination": ["country/KEN"]}


def test_a_summed_card_keeps_several_places_where_the_sum_adds_up_another_role() -> None:
    """The recorded sum of health aid to Kenya, its written select and type,
    over a frame whose providers (France and Germany) the sum adds up. The
    providers draw no series of their own on the sum, so the recipient takes
    several places as on a line chart of one role."""
    recorded = _RECORDED["health_aid_kenya_summed"]
    block = _france_kenya_block()
    card = card_unit.UnitCard(
        spec_id=block["spec_id"],
        args={},
        places={"destination": ["country/KEN"], "origin": ["country/FRA", "country/DEU"]},
        labels={"country/KEN": "Kenya", "country/FRA": "France", "country/DEU": "Germany"},
        total=card_unit.SummedFrame(
            frame=_OPS, root=(_SPEC, _CV), served=(_SPEC, _CV), parameters=_SUM
        ),
    )
    intent = {"type": recorded["type"], "select": recorded["written_select"]}

    encoded = card_unit.encoded(card, block, intent=intent, component={"fact_summary": {}})

    assert encoded.roles is not None and encoded.roles["destination"] is True
    offer = changes.card_changes(encoded, block, fact_summary=recorded["fact_summary"], places=True)
    assert offer is not None
    assert [(p.role, p.multiple) for p in offer.places or ()] == [("destination", True)]


def test_a_place_role_beside_a_list_of_one_value_takes_one_place() -> None:
    """A card reads its written select (`stored_intent`), and the recorded
    health aid to Kenya by provider writes its recipient as one value beside
    its providers' list. Cut to one provider, as a change of providers writes
    it, the providers stay a list. The platform binds a line chart's list of
    one value as a listed dimension, so a second recipient listed beside it
    would be refused, and the recipient takes one place."""
    recorded = _RECORDED["health_aid_kenya_by_provider"]
    written = recorded["written_select"]
    one = {**written, "financingProvider": written["financingProvider"][:1]}
    kind = recorded["type"]
    assert chart_binding.select_binding_ok(type_=kind, select=one, view={}) is None
    several = {**one, "financingRecipient": ["country/KEN", "country/UGA"]}
    assert chart_binding.select_binding_ok(type_=kind, select=several, view={}) is not None

    takes = card_unit.takes_several(
        {"type": kind, "select": one},
        [written["financingRecipient"]],
        [one["financingProvider"]],
        role="destination",
        other_roles=["origin"],
    )

    assert takes is False


@pytest.mark.parametrize(
    ("select", "several"),
    [
        ({"stat_var": ["dcid:X"]}, True),
        ({"stat_var": "dcid:X"}, True),
        ({"stat_var": ["dcid:X", "dcid:Y"]}, False),
    ],
    ids=["one-value-list", "one-value", "two-value-list"],
)
def test_a_role_its_select_leaves_unbound_offers_the_places_it_draws(
    select: dict[str, Any], several: bool
) -> None:
    """A line chart drawing Kenya and Uganda through a recipient column its
    select leaves unbound. A change of the role writes no entry for it (as
    the recorded debt card's redraw wrote none), so a list of one value
    beside it stays the redraw's one listed dimension, and the role takes
    several places. Beside a list of two values the role takes one, and a
    card that draws two places for it offers none for it, so no offer
    shows more places than its `max`."""
    block = _france_kenya_block()
    card = card_unit.UnitCard(
        spec_id=block["spec_id"],
        args={},
        places={"destination": ["country/KEN", "country/UGA"]},
        labels={"country/KEN": "Kenya", "country/UGA": "Uganda", "country/FRA": "France"},
    )
    intent = {"type": "line_chart", "select": select}

    drawn = card_unit.encoded(card, block, intent=intent, component={"fact_summary": {}})
    offer = changes.card_changes(drawn, block, fact_summary=_FETCHED_2016_2024, places=True)

    places = {entry.role: entry for entry in (offer.places or () if offer else ())}
    assert all(entry.max is None or len(entry.chosen) <= entry.max for entry in places.values())
    assert ("destination" in places) is several
    if several:
        assert places["destination"].multiple
        assert [p.id for p in places["destination"].chosen] == ["country/KEN", "country/UGA"]


def test_a_truncated_fact_summary_binds_no_facet_and_its_card_offers_no_change() -> None:
    """The recorded health aid to Kenya by provider lists every series it
    draws. Marked truncated, the facets its listed series share may not be
    the cut ones', so none is bound, the redraw cannot be checked, and a card
    on the retrieval's own frame offers no change."""
    recorded = _RECORDED["health_aid_kenya_by_provider"]
    whole = recorded["fact_summary"]
    cut = {**whole, "series_truncated": {"showing": len(whole["series"]), "total": 36}}
    assert card_unit.drawn_facets(whole) == {
        "provenance": "provenance/OECDCreditorReportingSystem",
        "unit": "CurrencyUSD",
    }

    assert card_unit.drawn_facets(cut) == {}
    block = _france_kenya_block()
    card = card_unit.encoded(
        card_unit.UnitCard(spec_id=block["spec_id"], args={}),
        block,
        intent={"type": recorded["type"], "select": recorded["written_select"]},
        component={"fact_summary": cut},
    )
    assert changes.card_changes(card, block, fact_summary=cut, places=True) is None


# A key number for 2022 compared with 2021, as `decide` stores a headline with a change.
_KEY_NUMBER = {
    "type": "stat_card",
    "window": {"start": "2021", "end": "2022"},
    "change": {"derivation": "difference", "basis": ["2021", "2022"]},
}
_LAST_TWO = [{"anchor": "latest", "offset": -1}, {"anchor": "latest", "offset": 0}]


def _one_year(year: int) -> dict[str, Any]:
    return {"kind": "range", "start_year": year, "end_year": year, "include": ["estimates"]}


@pytest.mark.parametrize(
    ("stored", "window", "years_moved", "start"),
    [
        pytest.param(_KEY_NUMBER, _one_year(2022), False, 2021, id="places-basis"),
        pytest.param(
            {**_KEY_NUMBER, "window": {"start": "2018", "end": "2022"}},
            _one_year(2022),
            False,
            2018,
            id="places-window-wider-than-basis",
        ),
        pytest.param(
            {"type": "stat_card", "change": {"derivation": "difference"}},
            _one_year(2022),
            False,
            2021,
            id="places-no-period-stated",
        ),
        pytest.param(
            {
                "type": "stat_card",
                "change": {
                    "derivation": "difference",
                    "basis": [_LAST_TWO[0] | {"offset": -3}, _LAST_TWO[1]],
                },
            },
            _one_year(2022),
            False,
            2019,
            id="places-basis-from-the-latest",
        ),
        pytest.param(
            {
                "type": "stat_card",
                "change": {"derivation": "difference", "basis": ["2022-Q3", "2022-Q4"]},
            },
            _one_year(2022),
            False,
            2022,
            id="places-quarters-inside-the-year",
        ),
        pytest.param(
            {
                "type": "stat_card",
                "change": {"derivation": "difference", "basis": ["2023", "2024"]},
            },
            _one_year(2022),
            False,
            2022,
            id="places-basis-after-the-year",
        ),
        pytest.param({"type": "stat_card"}, _one_year(2022), False, 2022, id="no-change"),
        pytest.param(
            {"type": "bar_chart", "window": {"start": "2022", "end": "2022"}},
            _one_year(2022),
            False,
            2022,
            id="listed-bar",
        ),
        pytest.param(_KEY_NUMBER, _one_year(2020), True, 2019, id="years-one-year-basis"),
        pytest.param(
            {
                **_KEY_NUMBER,
                "window": {"start": "2015", "end": "2022"},
                "change": {"derivation": "difference", "basis": ["2015", "2022"]},
            },
            _one_year(2020),
            True,
            2015,
            id="years-keeps-its-start",
        ),
        pytest.param(
            {
                **_KEY_NUMBER,
                "window": {"start": "2015", "end": "2022"},
                "change": {"derivation": "difference", "basis": ["2015", "2022"]},
            },
            _one_year(2015),
            True,
            2014,
            id="years-at-its-start",
        ),
        pytest.param(
            {"type": "stat_card", "change": {"derivation": "difference", "basis": _LAST_TWO}},
            _one_year(2020),
            True,
            2019,
            id="years-basis-from-the-latest",
        ),
        pytest.param(
            {
                "type": "stat_card",
                "window": {"start": {"anchor": "latest", "offset": -4}, "end": _LAST_TWO[1]},
                "change": {"derivation": "difference"},
            },
            _one_year(2020),
            True,
            2016,
            id="years-window-from-the-latest",
        ),
    ],
)
def test_a_key_numbers_fetch_starts_at_the_first_period_its_change_compares(
    stored: dict[str, Any], window: dict[str, Any], years_moved: bool, start: int
) -> None:
    """A key number's change of places or years fetches from the first period its
    change compares to the year it draws, which stays the end, with the window's
    `include`. A card with no change, a basis after the year drawn, and quarters
    inside it fetch the one year."""
    end = window["end_year"]

    widened = changes.basis_window(window, stored, years_moved=years_moved, first_year=1990)

    assert widened == {**window, "start_year": start, "end_year": end}


def test_a_window_with_no_years_is_fetched_as_given() -> None:
    window = {"kind": "range", "include": ["estimates"]}

    widened = changes.basis_window(window, _KEY_NUMBER, years_moved=False, first_year=1990)

    assert widened == window


@pytest.mark.parametrize(
    ("offset", "first_year", "start"),
    [
        pytest.param(-9999, 1990, 1990, id="past-the-first-year"),
        pytest.param(-3, 2020, 2020, id="past-a-later-first-year"),
        pytest.param(-1, None, 2021, id="no-first-year"),
        pytest.param(-3, None, 2019, id="no-first-year-further-back"),
        pytest.param(-9999, None, 1972, id="no-first-year-past-the-floor"),
    ],
)
def test_a_basis_from_the_latest_is_fetched_no_further_back_than_the_data(
    offset: int, first_year: int | None, start: int
) -> None:
    """An end counted from the latest is fetched from no earlier than the first year
    the card's data holds, and from its own offset, no more than fifty years back,
    when that year is unknown."""
    stored = {
        "type": "stat_card",
        "change": {"derivation": "difference", "basis": [_LAST_TWO[0] | {"offset": offset}]},
    }

    widened = changes.basis_window(
        _one_year(2022), stored, years_moved=False, first_year=first_year
    )

    assert widened["start_year"] == start


@pytest.mark.parametrize(
    ("stored", "year", "kept"),
    [
        pytest.param(
            {**_KEY_NUMBER, "change": {"derivation": "difference", "basis": ["2015", "2022"]}},
            2020,
            {"start": "2015", "end": "2020"},
            id="since-2015",
        ),
        pytest.param(
            {
                "type": "stat_card",
                "window": {"start": "2015", "end": "2022"},
                "change": {"derivation": "difference"},
            },
            2020,
            {"start": "2015", "end": "2020"},
            id="since-the-windows-start",
        ),
        pytest.param(
            {**_KEY_NUMBER, "change": {"derivation": "difference", "basis": ["2015", "2022"]}},
            2015,
            None,
            id="at-its-start",
        ),
        pytest.param(_KEY_NUMBER, 2020, None, id="year-on-year"),
        pytest.param(
            {
                "type": "stat_card",
                "window": {"start": _LAST_TWO[0] | {"offset": -4}, "end": _LAST_TWO[1]},
                "change": {"derivation": "difference"},
            },
            2020,
            {"start": _LAST_TWO[0] | {"offset": -4}, "end": _LAST_TWO[1]},
            id="from-the-latest",
        ),
        pytest.param(
            {
                "type": "stat_card",
                "window": {"start": _LAST_TWO[0], "end": _LAST_TWO[0]},
                "change": {"derivation": "difference"},
            },
            2020,
            None,
            id="ending-before-the-latest",
        ),
        pytest.param(
            {
                "type": "stat_card",
                "change": {"derivation": "difference", "basis": ["2015-Q1", "2022-Q4"]},
            },
            2020,
            None,
            id="quarters",
        ),
        pytest.param({**_KEY_NUMBER, "type": "bar_chart"}, 2020, None, id="no-key-number"),
    ],
)
def test_a_key_number_moved_to_another_year_keeps_the_start_it_compares_from(
    stored: dict[str, Any], year: int, kept: dict[str, Any] | None
) -> None:
    """A key number "since 2015" moved to 2020 compares 2020 with 2015, and one counted
    from the latest keeps its window. One moved to its start, one comparing the year
    before, and one of quarters compare the year before, as a new key number does."""
    assert changes.kept_window(stored, year) == kept


_FACETS = {"provenance": "provenance/OECDDAC2A", "measurementMethod": "GrantEquivalent"}


@pytest.mark.parametrize(
    ("card", "definition", "held"),
    [
        pytest.param(card_unit.UnitCard(spec_id="s", args={}), None, True, id="no-drawn-facets"),
        pytest.param(
            card_unit.UnitCard(spec_id="s", args={}, facets=_FACETS),
            _BASE_DEFINITION,
            True,
            id="every-facet-bound",
        ),
        pytest.param(
            card_unit.UnitCard(spec_id="s", args={}, facets=_FACETS),
            {**_BASE_DEFINITION, "unit": {"currency": "USD", "prices": "constant"}},
            False,
            id="unit-request",
        ),
    ],
)
def test_a_fetch_widens_only_where_it_binds_every_drawn_facet(
    card: card_unit.UnitCard, definition: dict[str, Any] | None, held: bool
) -> None:
    """A fetch over more years than a card draws can elect another source or method
    unless it binds every facet the card was drawn with, over the `/v2` definition on
    record for its dataset."""
    assert changes.facets_held(card, definition) is held
