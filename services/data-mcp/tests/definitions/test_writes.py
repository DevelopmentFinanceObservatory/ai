"""Tests for definition writes: the definitions a Search envelope carries, the check a caller's definition passes, and an identity over other years."""

from __future__ import annotations

import copy
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from data_mcp.definitions.holder import get_store, set_store
from data_mcp.definitions.identity import IdentityMismatch, canonicalize, spec_id_for
from data_mcp.definitions.memory import InMemoryDefinitionStore
from data_mcp.definitions.protocol import DefinitionStoreUnavailable, StoredDefinition
from data_mcp.definitions.writes import (
    MAX_IDENTITY_BYTES,
    Copy,
    EditNeedsServer,
    IdentityUnusable,
    Same,
    WindowEditNeedsServer,
    caller_definition,
    put_definitions,
    stored_definition,
    unit_identity,
    window_edit,
    windowed_identity,
)
from testkit import identity_v2

_FIXTURES = Path(__file__).parent.parent / "fixtures"


@pytest.fixture(autouse=True)
def _memory_store() -> Any:
    set_store(InMemoryDefinitionStore())
    yield
    set_store(None)


class _FailingStore:
    """A store whose backend is unreachable."""

    async def put_many(self, definitions: Sequence[StoredDefinition]) -> None:
        raise DefinitionStoreUnavailable("backend unreachable")

    async def get(self, spec_id: str, *, schema_version: int) -> StoredDefinition | None:
        raise DefinitionStoreUnavailable("backend unreachable")

    async def aclose(self) -> None:
        pass


def _spec(fixture: str) -> dict[str, Any]:
    """The definite Spec block of a recorded Search API answer; its identity hashes to its spec_id."""
    return json.loads((_FIXTURES / fixture).read_text())["parts"][0]["spec"]


async def test_a_searched_definition_is_stored_as_its_identity_alone() -> None:
    spec = _spec("definitions/resolve_health_spending_broad.json")

    definition = stored_definition(spec)
    assert definition is not None
    assert await put_definitions([definition]) is None
    held = await get_store().get(spec["spec_id"], schema_version=1)

    assert held == StoredDefinition(
        spec_id=spec["spec_id"],
        schema_version=1,
        canonical_bytes=canonicalize(spec["definition"]["identity"]),
    )


def test_a_block_without_a_definition_stores_nothing() -> None:
    spec = _spec("definitions/resolve_population_guatemala.json")

    assert stored_definition({**spec, "definition": None}) is None
    assert stored_definition({**spec, "definition": {"schema_version": 1}}) is None


def test_a_definition_that_does_not_hash_to_its_spec_id_is_refused() -> None:
    spec = copy.deepcopy(_spec("definitions/resolve_population_guatemala.json"))
    spec["definition"]["identity"]["requested_window"] = {"kind": "latest"}

    with pytest.raises(IdentityMismatch) as refused:
        stored_definition(spec)

    assert refused.value.expected_spec_id == spec["spec_id"]


async def test_an_unreachable_store_refuses_retryably() -> None:
    set_store(_FailingStore())
    definition = stored_definition(_spec("definitions/resolve_population_guatemala.json"))
    assert definition is not None

    result = await put_definitions([definition])

    assert result is not None
    assert result.structured_content is not None
    assert result.structured_content["code"] == "service_unavailable"


async def test_nothing_to_write_never_reaches_the_store() -> None:
    set_store(_FailingStore())

    assert await put_definitions([]) is None


def test_a_searched_definition_is_its_identity_alone() -> None:
    spec = _spec("definitions/resolve_health_spending_broad.json")

    assert stored_definition(spec) == caller_definition(spec["definition"])


def test_a_caller_definition_that_does_not_hash_to_its_spec_id_is_refused() -> None:
    spec = copy.deepcopy(_spec("definitions/resolve_population_guatemala.json"))
    spec["definition"]["identity"]["requested_window"] = {"kind": "latest"}

    with pytest.raises(IdentityMismatch):
        caller_definition(spec["definition"])


def _hashed(identity: dict[str, Any]) -> dict[str, Any]:
    """A `{schema_version, spec_id, identity}` sidecar carrying `identity`."""
    return {
        "schema_version": 1,
        "spec_id": spec_id_for(canonicalize(identity)),
        "identity": identity,
    }


def test_a_caller_identity_past_the_registry_cap_is_refused() -> None:
    """The apis service's registry refuses an identity past 65,536 bytes of compact JSON."""
    identity = {"identity_version": "spec1", "padding": "x" * MAX_IDENTITY_BYTES}

    with pytest.raises(IdentityUnusable, match="past the 65,536-byte cap"):
        caller_definition(_hashed(identity))


def test_a_caller_identity_at_the_registry_cap_is_taken() -> None:
    bare = {"identity_version": "spec1", "padding": ""}
    room = MAX_IDENTITY_BYTES - len(json.dumps(bare, separators=(",", ":")).encode())
    identity = {**bare, "padding": "x" * room}

    definition = caller_definition(_hashed(identity))

    assert len(definition.canonical_bytes) == MAX_IDENTITY_BYTES


def test_a_caller_identity_with_no_canonical_form_is_refused() -> None:
    """RFC 8785 has no form for an integer past 2**53, so no spec_id can be computed."""
    definition = {
        "schema_version": 1,
        "spec_id": "spec_" + "0" * 32,
        "identity": {"identity_version": "spec1", "count": 2**70},
    }

    with pytest.raises(IdentityUnusable, match="no canonical JSON form"):
        caller_definition(definition)


def test_a_windowed_identity_hashes_as_the_scope_surgery_would() -> None:
    spec = _spec("definitions/resolve_health_spending_broad.json")
    window = {"kind": "range", "start_year": 2024, "end_year": 2024}

    spec_id, identity = windowed_identity(spec["definition"]["identity"], window)

    # The apis service's `apply_scope_surgery` replaces `requested_window` whole and
    # hashes the result, so this is the spec_id `get_data`'s scope mints.
    expected = {**spec["definition"]["identity"], "requested_window": window}
    assert identity == expected
    assert spec_id == spec_id_for(canonicalize(expected))
    assert spec_id != spec["spec_id"]


@pytest.mark.parametrize(
    "answer",
    json.loads((_FIXTURES / "definitions" / "scoped_mint_2024.json").read_text())["answers"],
    ids=["education-aid-to-kenya", "education-aid-every-donor"],
)
def test_a_windowed_identity_is_the_one_dfo_apis_mints_for_the_scoped_seed(
    answer: dict[str, Any],
) -> None:
    """Recorded from the dev apis: `get_data(seed, scope={"window": 2024})`.

    The Kenya mint answered its definition. The every-donor mint refused
    `entities_unbound` after apis registered the scoped definition, so
    only its spec_id is recorded: the dev registry answers 422 for that id,
    and 404 for one it never registered.
    """
    window = json.loads((_FIXTURES / "definitions" / "scoped_mint_2024.json").read_text())["window"]

    spec_id, identity = windowed_identity(answer["seed"]["identity"], window)

    assert spec_id == answer["minted"]["spec_id"]
    if answer["minted"]["identity"] is not None:
        assert identity == answer["minted"]["identity"]


@pytest.mark.parametrize(
    ("fixture", "start_year", "minted"),
    [
        (
            "definitions/resolve_health_spending_broad.json",
            2000,
            "spec_45564d96005936f5ee6d649e84d6df64",
        ),
        (
            "definitions/resolve_gdp_per_capita_guatemala.json",
            1990,
            "spec_184dd9f8d800d0a2059882c1c381b50f",
        ),
    ],
)
def test_an_identity_over_a_range_with_no_end_year_is_the_one_dfo_apis_serves(
    fixture: str, start_year: int, minted: str
) -> None:
    """A range stating `start_year` alone hashes as apis hashes `scope.window` without `end_year`.

    Each `minted` id is what the apis repository at b1bb24896 (dfo-spec-kit adbebda, the
    commit this repository pins) computes for the fixture's identity under
    `Scope(window=WindowRange(start_year=start_year))`, by the steps of
    `datasets_api.kinds.spec_id._served_identity`: `apply_scope_surgery`,
    whose `window_to_identity` writes no `end_year` key, then
    `code_index.members.canonical_identity` over the packaged code index,
    then `spec_registry.recompute_identity(...).spec_id`.
    """
    seed = _spec(fixture)["definition"]["identity"]
    window = {"kind": "range", "start_year": start_year}

    spec_id, identity = windowed_identity(seed, window)

    assert spec_id == minted
    assert identity["requested_window"] == window


def test_a_unit_identity_is_the_one_dfo_apis_serves_for_a_unit_resubmit() -> None:
    """Recorded from the dev API: `unitAid` resubmitted with `facets.unit` EUR, constant, 2024."""
    recorded = json.loads((_FIXTURES / "definitions" / "unit_conversion_aid.json").read_text())

    spec_id, identity = unit_identity(recorded["identity"], recorded["unit"])

    assert spec_id == recorded["minted"]
    assert identity == recorded["minted_identity"]


@pytest.mark.parametrize(
    "unit",
    [
        {"currency": "eur", "prices": "current"},
        {"currency": "EUR", "prices": "constant"},
        {"currency": "EUR", "prices": "constant", "base_year": "2024"},
        {"currency": "EUR", "prices": "current", "base_year": 2024},
        {"currency": "EUR", "prices": "real"},
    ],
)
def test_a_unit_outside_the_normal_form_is_refused(unit: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        unit_identity({"identity_version": "spec1"}, unit)


def test_a_current_price_unit_replaces_a_bound_unit_whole() -> None:
    identity = {"facets": {"unit": {"state": "value", "ref": "x"}, "other": 1}}

    _, edited = unit_identity(identity, {"currency": "USD", "prices": "current"})

    assert edited["facets"] == {
        "unit": {"state": "value", "request": {"currency": "USD", "prices": "current"}},
        "other": 1,
    }


_V2_IDENTITY: dict[str, Any] = identity_v2.vector("no-family")


@pytest.mark.parametrize(
    ("edit", "refused"),
    [
        (
            lambda: windowed_identity(
                _V2_IDENTITY, {"kind": "range", "start_year": 2020, "end_year": 2022}
            ),
            WindowEditNeedsServer,
        ),
        (
            lambda: unit_identity(_V2_IDENTITY, {"currency": "EUR", "prices": "current"}),
            EditNeedsServer,
        ),
    ],
    ids=["window", "unit"],
)
def test_an_edit_of_a_version_2_identity_needs_the_server(
    edit: Any, refused: type[ValueError]
) -> None:
    with pytest.raises(refused):
        edit()


@pytest.mark.parametrize(
    ("identity", "window"),
    [
        (identity_v2.vector("no-family"), {"kind": "all"}),
        (
            identity_v2.vector("conversion-and-window"),
            {"kind": "range", "start_year": 2020, "include": ["partial", "projected"]},
        ),
        (
            identity_v2.vector("conversion-and-window"),
            {"kind": "range", "start_year": 2020, "include": ["projected", "partial"]},
        ),
        (
            identity_v2.edited("no-family", window={"kind": "all", "include": []}),
            {"kind": "all"},
        ),
        # dfo-apis reads a version 2 identity stating no window as one over every year.
        (
            {k: v for k, v in identity_v2.vector("no-family").items() if k != "window"},
            {"kind": "all"},
        ),
    ],
    ids=["all", "range", "range-include-as-posted", "empty-include", "no-window"],
)
def test_a_version_2_identity_already_over_the_window_is_the_same(
    identity: dict[str, Any], window: dict[str, Any]
) -> None:
    identity_v2.validate(identity)
    assert window_edit(identity, window) == Same()


def test_a_version_2_identity_over_other_years_needs_the_server() -> None:
    identity = identity_v2.vector("no-family")
    window = {"kind": "range", "start_year": 2020, "end_year": 2022}

    with pytest.raises(WindowEditNeedsServer) as refused:
        window_edit(identity, window)

    assert refused.value.code == "window_edit_needs_server"
    assert refused.value.edit.identity["window"] == {"kind": "range", "from": 2020, "to": 2022}
    identity_v2.validate(refused.value.edit.identity)


def test_a_version_1_window_edit_copies_under_the_requested_window() -> None:
    identity = {"identity_version": "spec1", "requested_window": {"kind": "all"}}
    window = {"kind": "range", "start_year": 2020, "end_year": 2022}

    edit = window_edit(identity, window)

    assert isinstance(edit, Copy)
    assert edit.identity == {"identity_version": "spec1", "requested_window": window}
    assert window_edit(edit.identity, window) == Same()
