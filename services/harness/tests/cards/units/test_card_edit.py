"""`harness.cards.units.card_edit`: a card's stored scope written as route 5's edit, and
the places picker reading route 7 for the dataset that edit stores."""

from __future__ import annotations

from typing import Any

import httpx2
import pytest
from common.apis.client import LiveApisClient
from common.materialisation.records.record_lookup import reset_record_lookup, set_record_lookup
from harness.cards.units import place_options
from harness.cards.units.card_edit import card_edit, card_read
from harness.pipeline.window_copy import WindowNotCopiedError

_BASE = f"spec_{'0' * 32}"
_COPY = f"spec_{'c' * 32}"
_DEFINITION = {
    "identity_version": 2,
    "roles": {"provider": ["country/FRA"], "recipient": ["country/KEN"]},
    "open_roles": ["sector"],
    "facets": {"provenance": "provenance/A", "measurement_method": "method/M"},
    "window": {"kind": "range", "from": 2015, "to": 2020},
}


@pytest.mark.parametrize(
    ("scope", "edit"),
    [
        pytest.param(
            {"entities": {"destination": ["dcid:country/UGA"], "origin": ["dcid:country/FRA"]}},
            {"set": {"roles": {"recipient": ["country/UGA"], "provider": ["country/FRA"]}}},
            id="places-by-definition-noun",
        ),
        pytest.param(
            {"entities": {"recipient": ["dcid:country/UGA"], "sector": ["dcid:S1"]}},
            {
                "set": {"roles": {"recipient": ["country/UGA"], "sector": ["S1"]}},
                "clear": ["roles.provider", "open_roles.sector"],
            },
            id="places-replace-whole",
        ),
        pytest.param(
            # The card's drawn facets by frame column beside the definition's own
            # (`harness.cards.units.card.bound_facets`).
            {
                "facets": {
                    "provenance": {"ref": "provenance/B"},
                    "measurementMethod": {"ref": "method/M"},
                    "measurement_method": {"ref": "method/M"},
                }
            },
            {"set": {"facets": {"provenance": "provenance/B", "measurement_method": "method/M"}}},
            id="method-facet-by-contract-key",
        ),
        pytest.param(
            {"window": {"kind": "range", "start_year": 2010, "end_year": 2024}},
            {"set": {"window": {"kind": "range", "from": 2010, "to": 2024}}},
            id="window",
        ),
    ],
)
def test_a_card_scope_is_written_as_the_edit_route_5_takes(
    scope: dict[str, Any], edit: dict[str, Any]
) -> None:
    """Each scope member replaces that member of the definition: roles by the noun the
    definition names them under, facets by the contract's axis key, the window as a
    `/v2` window, and what the scope leaves out cleared."""
    written = card_edit(_BASE, scope, _DEFINITION)

    assert written is not None
    assert written.body() == {"base": _BASE, **edit}


def test_a_scope_restating_the_definition_writes_no_edit() -> None:
    scope = {
        "entities": {"recipient": ["dcid:country/KEN"], "provider": ["dcid:country/FRA"]},
        "facets": {
            "provenance": {"ref": "provenance/A"},
            "measurementMethod": {"ref": "method/M"},
        },
        "window": {"kind": "range", "start_year": 2015, "end_year": 2020},
    }

    assert card_edit(_BASE, scope, _DEFINITION) is None


@pytest.mark.parametrize(
    "scope",
    [
        pytest.param({"entities": {"recipient": ["Uganda"]}}, id="place-by-name"),
        pytest.param({"facets": {"observationPeriod": {"ref": "P1Y"}}}, id="unkeyed-facet"),
    ],
)
def test_a_scope_route_5_cannot_read_raises(scope: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        card_edit(_BASE, scope, _DEFINITION)


class _Apis:
    """dfo-apis answering route 6 with `definition` or the problem `refused`, and route
    5 with `_COPY` or the problem `edit_refused`, recording each request."""

    def __init__(
        self,
        *,
        refused: dict[str, Any] | None = None,
        edit_refused: dict[str, Any] | None = None,
    ) -> None:
        self.refused, self.edit_refused = refused, edit_refused
        self.requests: list[tuple[str, str]] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append((request.method, request.url.path))
        if request.method == "GET":
            if self.refused is not None:
                return httpx2.Response(self.refused["status"], json=self.refused)
            return httpx2.Response(200, json={"id": _BASE, "definition": _DEFINITION})
        if self.edit_refused is not None:
            return httpx2.Response(self.edit_refused["status"], json=self.edit_refused)
        return httpx2.Response(201, json={"id": _COPY})


@pytest.fixture
def apis() -> Any:
    def install(double: _Apis) -> _Apis:
        set_record_lookup(
            LiveApisClient(
                base_url="http://apis.test", transport=httpx2.MockTransport(double), max_attempts=1
            )
        )
        return double

    yield install


@pytest.fixture(autouse=True)
async def _reset() -> Any:
    yield
    await reset_record_lookup()


_UGANDA = {"spec_id": _BASE, "scope": {"entities": {"recipient": ["dcid:country/UGA"]}}}


async def test_a_card_read_with_no_definition_on_record_reads_route_6(apis: Any) -> None:
    double = apis(_Apis())

    read = await card_read(_UGANDA, None)

    assert read == {
        "spec_id": _BASE,
        "edit": {
            "set": {"roles": {"recipient": ["country/UGA"]}},
            "clear": ["roles.provider"],
        },
    }
    assert double.requests == [("GET", f"/v2/datasets/{_BASE}")]


async def test_a_card_read_whose_definition_route_6_did_not_serve_is_not_copied(
    apis: Any,
) -> None:
    """A transient route 6 failure fails the read as retryable; the edit is never
    built over an empty definition."""
    double = apis(_Apis(refused={"status": 503, "code": "upstream_unavailable"}))

    with pytest.raises(WindowNotCopiedError) as raised:
        await card_read(_UGANDA, None)

    assert raised.value.retryable
    assert [method for method, _ in double.requests] == ["GET"]


class _Door:
    """Route 7: lists one place for any dataset, recording the datasets it was asked
    for."""

    def __init__(self) -> None:
        self.asked: list[str] = []

    async def __call__(
        self, *, dataset_id: str, role: str
    ) -> tuple[tuple[tuple[str, str], ...], bool]:
        del role
        self.asked.append(dataset_id)
        return (("country/UGA", "Uganda"),), False


async def test_the_picker_lists_the_places_of_the_dataset_route_5_stores_for_the_card(
    apis: Any,
) -> None:
    apis(_Apis())
    door = _Door()

    read = await place_options.read_role_places(
        door,
        dataset_id=_BASE,
        role="destination",
        scope={"window": {"kind": "range", "start_year": 2018, "end_year": 2020}},
        definition=_DEFINITION,
    )

    assert (door.asked, read.places) == ([_COPY], (("country/UGA", "Uganda"),))


@pytest.mark.parametrize(
    ("double", "raised"),
    [
        pytest.param(
            _Apis(edit_refused={"status": 404, "code": "route_group_absent"}),
            place_options.PlacesNotServedError,
            id="route-5-absent",
        ),
        pytest.param(None, place_options.PlacesNotServedError, id="no-client"),
        pytest.param(_Apis(), place_options.PlacesRefusedError, id="place-by-name"),
    ],
)
async def test_a_picker_whose_card_dataset_is_not_copied_lists_nothing(
    apis: Any, double: _Apis | None, raised: type[Exception]
) -> None:
    """A deployment with no `/v2` datasets routes, or no dfo-apis client, is not
    served; a scope route 5 cannot read is refused. Route 7 is never read for the
    dataset as stored in its place."""
    if double is not None:
        apis(double)
    door = _Door()
    entities = ["Uganda"] if raised is place_options.PlacesRefusedError else ["dcid:country/UGA"]

    with pytest.raises(raised):
        await place_options.read_role_places(
            door,
            dataset_id=_BASE,
            role="destination",
            scope={"entities": {"recipient": entities}},
        )

    assert door.asked == []
