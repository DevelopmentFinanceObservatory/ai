"""`get_data` with a `scope`, a sum or a `breakdown` (`data_mcp.get_data.asked`): the edit and
the calculation it posts, the dataset it then reads, and its refusals."""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any

import httpx2
import pytest
from common.materialisation.frame_codec import (
    frame_from_verified_parquet_bytes,
    frame_to_parquet_bytes,
)
from common.materialisation.frame_ref import FrameRef
from common.materialisation.stores.holder import set_store as set_frame_store
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.materialisation.trace import MaterialisationTrace
from common.mcp.meta_keys import MINT_ADMISSION_META_KEY
from common.mcp.refusal import SERIES_COUNTED_TWICE
from data_mcp.get_data import version_path
from data_mcp.get_data.admission import background_outcome
from dfo_frame_grammar import Frame, frame_sha256
from fastmcp.client.client import CallToolResult
from testkit.identity_v2 import edited
from testkit.net import no_network  # noqa: F401 -- imported for its autouse fixture
from testkit.stub_transport import StubTransport
from testkit.v2_contract import (
    base_as_input,
    dataset,
    dataset_created,
    job,
    problem,
    problem_response,
)
from testkit.v2_contract import version_facts as contract_facts

from ..support.get_data_tool import _BACKGROUND_META, _as_the_harness, _call_get_data
from ..support.node_fixtures import typed_nodes_handler
from ..support.resolve_results import resolve_result, resolved_result
from ..support.upstream_client import text_of

_BASE = "spec_" + "a" * 32
_EDITED = "spec_" + "b" * 32
_DERIVED = "spec_" + "d" * 32
_READ, _BUILT, _SUMMED = ("cv_" + letter * 32 for letter in "123")
_SECTORS = {"set": ["CRSPurposeCode110", "CRSPurposeCode120"]}
_AID: dict[str, Any] = edited(
    "no-family",
    family="provenance/OECDCreditorReportingSystem@FinancialFlow|amount|measuredValue|Nominal|",
    shape={
        "measure": "amount",
        "measurement_qualifier": "Nominal",
        "population_type": "FinancialFlow",
        "stat_type": "measuredValue",
        "slots": {"crsPurpose": _SECTORS, "nettingBasis": "Gross"},
    },
    roles={"provider": ["country/FRA"], "recipient": ["country/KEN"]},
    facets={"provenance": "provenance/OECDCreditorReportingSystem"},
    window={"kind": "range", "from": 2018, "to": 2022},
)


def _aid(**members: Any) -> dict[str, Any]:
    """The definition of aid from France to Kenya for two sectors, with `members` over its own
    and those set to `None` left out."""
    return {key: value for key, value in {**_AID, **members}.items() if value is not None}


def _slots(**slots: Any) -> dict[str, Any]:
    return {**_AID["shape"], "slots": slots}


def _parquet(*variables: str, roles: tuple[str, ...]) -> bytes:
    rows = [
        {
            "stat_var": f"dcid:{variable}",
            **dict.fromkeys(roles, "country/KEN"),
            "time_period": "2022",
            "value": 3.0,
            "unit": "CurrencyUSD",
        }
        for variable in variables
    ]
    return frame_to_parquet_bytes(Frame.build(role_keys=list(roles), rows=rows))


_FLOW = ("financingProvider", "financingRecipient")
# What dfo-apis says of the calculation.
_SENTENCE = "Summed two sectors of aid from France to Kenya."


# Each code by its parent: health sits under social infrastructure, above basic health.
_SOCIAL, _HEALTH, _BASIC = (f"CRSPurposeCode{code}" for code in ("100", "120", "122"))
_HIERARCHY = {_SOCIAL: None, _HEALTH: _SOCIAL, _BASIC: _HEALTH}
# A code the graph holds and its system's listing lacks.
_UNLISTED = "CRSPurposeCode998"


def _codes_listed() -> list[dict[str, Any]]:
    return [
        {"id": code, "label": "health", "code": code[-3:], "parent": parent}
        for code, parent in _HIERARCHY.items()
    ]


def _code_node(code: str) -> dict[str, Any]:
    """The node batch entry of `code`."""
    if code not in {*_HIERARCHY, _UNLISTED}:
        return {"ref": code, "status": "not_held"}
    parent = _HIERARCHY.get(code)
    return {
        "ref": code,
        "kind": "code",
        "label": f"{code} (CRS Purpose)",
        "types": ["CRSPurposeCodeEnum"],
        "description": None,
        "links": {},
        "gaps": [],
        "built_from": {},
        "code": {
            "code_system": {"ref": "CRSPurposeCodeEnum", "label": "CRS Purpose"},
            "property": "crsPurpose",
            "code": code[-3:],
            "parent": parent and {"ref": parent, "label": parent},
            "synonyms": [],
        },
    }


class _Apis:
    """dfo-apis holding one base dataset, `definition`. An edit makes `_EDITED`, and a
    calculation over either makes `_DERIVED`. Every dataset is stored at `_BUILT`, the
    calculation at `_SUMMED`. A dataset that names no role has the column `place` with
    `places` alone, and its latest version states how many `variables` it has. Its versions count
    `count` members on each of `sides`, and a calculation states the group totals `left_out` of it
    and `warnings`. The base states `base_warnings`. The graph holds `_HIERARCHY`.
    Without `public` the base states no definition, as one of identity version 1."""

    def __init__(
        self,
        definition: dict[str, Any] | None = None,
        *,
        latest: str | None = _BUILT,
        files: Mapping[str, bytes] | None = None,
        count: int | None = 1,
        places: bool = False,
        dimensions: bool = True,
        sides: tuple[str, ...] = _FLOW,
        left_out: list[dict[str, Any]] | None = None,
        warnings: Sequence[dict[str, Any]] = (),
        base_warnings: Sequence[dict[str, Any]] = (),
        variables: int | None = None,
        public: bool = True,
    ) -> None:
        self.definition = definition or _aid()
        self.latest = latest
        self.files = {
            _BASE: _parquet("One", "Two", roles=_FLOW),
            _EDITED: _parquet("One", "Two", roles=_FLOW),
            _DERIVED: _parquet(_BASE, roles=_FLOW),
            **(files or {}),
        }
        self.count = count
        self.places = places
        self.as_input = base_as_input(self.definition, places=places)
        self.dimensions = dimensions
        self.stated = {} if variables is None else {"variables": variables}
        self.public = public
        self.sides = sides
        self.left_out = left_out
        self.warnings = warnings
        self.base_warnings = base_warnings
        self.replies: dict[str, httpx2.Response] = {}
        # No file is served until this is set.
        self.rows_served = asyncio.Event()
        self.rows_served.set()
        self.calls: list[httpx2.Request] = []

    def posted(self, member: str) -> list[dict[str, Any]]:
        """The bodies posted to route 5 that hold `member`."""
        bodies = [
            json.loads(call.content)
            for call in self.calls
            if (call.method, call.url.path) == ("POST", "/v2/datasets")
        ]
        return [body for body in bodies if member in body]

    def _facts(self, dataset_id: str, cv: str | None = None) -> dict[str, Any]:
        derived = dataset_id == _DERIVED
        data = self.files[dataset_id]
        cv = cv or (_SUMMED if derived else _BUILT)
        frame = frame_from_verified_parquet_bytes(data)
        cited = [{"source": "OECD CRS", "level": "official", "licence": "CC-BY-4.0"}]
        made: dict[str, Any] = {
            "inputs": {"data": _BUILT},
            "warnings": list(self.warnings),
            "sentence": _SENTENCE,
            "citation": cited,
        }
        if self.left_out is not None:
            made["party_totals_left_out"] = self.left_out
        base: dict[str, Any] = {
            "sentence": "Aid from France to Kenya for two sectors",
            "citation": [{**cited[0], "source": "The dataset under the total"}],
            "warnings": list(self.base_warnings),
        }
        if self.dimensions:
            counted = {} if self.count is None else {"count": self.count}
            axes = dict(zip(_FLOW, ("origin", "destination"), strict=True))
            base["dimensions"] = [
                {"name": name, **({"axis": axes[name]} if name in axes else {}), **counted}
                for name in self.sides
            ]
        return contract_facts(
            dataset_id,
            cv,
            rows_sha256=frame_sha256(frame),
            coverage={"from": 2022, "to": 2022, "series": 1, "rows": frame.num_rows},
            files={
                "parquet": {
                    "href": f"/v2/datasets/{dataset_id}/versions/{cv}/data?format=parquet",
                    "bytes": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "state": "stored",
                }
            },
            **(made if derived else base),
        )

    def _stored(self, body: dict[str, Any]) -> httpx2.Response:
        kind = "derive" if "derive" in body else "edit"
        if (reply := self.replies.get(kind)) is not None:
            return reply
        if kind == "edit":
            return dataset_created(_EDITED, definition=self.definition, as_input=self.as_input)
        return dataset_created(
            _DERIVED, kind="derived", definition=edited("groupby-level", **body["derive"])
        )

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.calls.append(request)
        path = request.url.path
        body = json.loads(request.content) if request.content else {}
        if path == "/v2/datasets":
            return self._stored(body)
        graph = {
            "/v2/graph/node/members": lambda _: httpx2.Response(
                200, json={"items": _codes_listed()}
            ),
            "/internal/graph/nodes": typed_nodes_handler(_code_node),
        }
        if path in graph:
            return graph[path](request)
        dataset_id = path.split("/")[3]
        if path.endswith("/versions"):
            facts = self._facts(dataset_id)
            location = f"{path}/{facts['id']}"
            return self.replies.get("version") or httpx2.Response(
                201, json=facts, headers={"Location": location}
            )
        if path.endswith("/data"):
            return httpx2.Response(302, headers={"Location": f"https://storage.test/{dataset_id}"})
        if "/versions/" in path:
            self.rows_served.set()
            return httpx2.Response(200, json=self._facts(dataset_id, path.split("/")[-1]))
        latest = self.latest and {
            "id": self.latest,
            "built_at": "2026-12-15T00:00:00Z",
            "stale": False,
            "retention": "temporary",
            "expires_at": "2027-01-15T00:00:00Z",
            "href": f"{path}/versions/{self.latest}",
        }
        return self.replies.get("dataset") or httpx2.Response(
            200,
            json=dataset(
                dataset_id,
                **({"definition": self.definition} if self.public else {}),
                as_input=self.as_input,
                latest_version=latest,
                **self.stated,
            ),
        )


@pytest.fixture
def frames() -> InMemoryMaterialisationStore:
    store = InMemoryMaterialisationStore()
    set_frame_store(store)
    return store


@pytest.fixture
def ask(monkeypatch: pytest.MonkeyPatch, frames: InMemoryMaterialisationStore) -> Any:
    async def call(
        apis: _Apis, meta: dict[str, Any] | None = None, **arguments: Any
    ) -> CallToolResult:
        async def stored(request: httpx2.Request) -> httpx2.Response:
            if isinstance(apis, _Apis):
                async with asyncio.timeout(5):
                    await apis.rows_served.wait()
            return httpx2.Response(200, content=apis.files[request.url.path.strip("/")])

        monkeypatch.setattr(version_path, "storage_transport", StubTransport(stored, apis=None))
        with _as_the_harness():
            return await _call_get_data(
                apis,
                {"spec_id": _BASE, **arguments},
                meta=meta,
                routes_nodes="breakdown" in arguments,
            )

    return call


def _content(result: CallToolResult) -> dict[str, Any]:
    assert result.structured_content is not None, text_of(result)
    return result.structured_content


_KENYA, _GHANA, _FRANCE = "country/KEN", "country/GHA", "country/FRA"


@pytest.mark.parametrize(
    ("definition", "scope", "edit"),
    [
        pytest.param(
            _aid(),
            {"entities": {"provider": [_FRANCE], "recipient": [_KENYA, _GHANA, _KENYA]}},
            {"set": {"roles": {"provider": [_FRANCE], "recipient": [_KENYA, _GHANA]}}},
            id="places",
        ),
        pytest.param(
            _aid(),
            {"entities": {"donor": [_FRANCE], "financingRecipient": [_GHANA]}},
            {"set": {"roles": {"provider": [_FRANCE], "recipient": [_GHANA]}}},
            id="other-role-names",
        ),
        pytest.param(
            _aid(),
            {"entities": {"recipient": [_GHANA]}},
            {
                "set": {"roles": {"recipient": [_GHANA]}, "open_roles": ["provider"]},
                "clear": ["roles.provider"],
            },
            id="a-party-left-out-is-opened",
        ),
        pytest.param(
            _aid(party_totals="kept"),
            {"entities": {"provider": [_FRANCE]}},
            {
                "set": {"roles": {"provider": [_FRANCE]}, "open_roles": ["recipient"]},
                "clear": ["roles.recipient"],
            },
            id="a-party-is-opened-with-its-group-totals",
        ),
        pytest.param(
            _aid(roles={"provider": [_FRANCE]}, open_roles=["recipient"]),
            {"entities": {"recipient": [_GHANA]}},
            {
                "set": {"roles": {"recipient": [_GHANA]}, "open_roles": ["provider"]},
                "clear": ["roles.provider", "open_roles.recipient"],
            },
            id="an-open-party-is-closed",
        ),
        pytest.param(
            _aid(roles={"place": [_KENYA]}),
            {"entities": {}},
            {"clear": ["roles.place"]},
            id="places-cleared",
        ),
        pytest.param(
            _aid(),
            {"window": {"kind": "range", "start_year": 2015, "include": ["partial"]}},
            {"set": {"window": {"kind": "range", "from": 2015, "include": ["partial"]}}},
            id="years",
        ),
        pytest.param(
            _aid(),
            {"facets": {"measurementMethod": {"ref": "OECD"}}},
            {"set": {"facets": {"measurement_method": "OECD"}}, "clear": ["facets.provenance"]},
            id="facets",
        ),
    ],
)
async def test_a_scope_reads_the_dataset_its_edit_stores(
    ask: Any, definition: dict[str, Any], scope: dict[str, Any], edit: dict[str, Any]
) -> None:
    roles = ("observationAbout",) if "place" in definition["roles"] else _FLOW
    apis = _Apis(definition, files={_EDITED: _parquet("One", roles=roles)})

    result = await ask(apis, scope=scope)

    assert _content(result)["frame_ref"] == {"spec_id": _EDITED, "content_version": _BUILT}
    assert apis.posted("base") == [{"base": _BASE, **edit}]
    assert apis.posted("derive") == []
    left_out = [path.removeprefix("roles.") for path in edit.get("clear", ()) if "roles." in path]
    opened = [role for role in left_out if f"covers every {role}" in text_of(result)]
    assert opened == [role for role in left_out if not role.startswith("open_")]
    totals = [role for role in left_out if f"Totals for groups of {role}s" in text_of(result)]
    kept = definition.get("party_totals") == "kept"
    assert totals == [role for role in opened if role != "place" and not kept]


_DOLLARS = {"currency": "USD", "prices": "constant", "base_year": 2022}


@pytest.mark.parametrize(
    ("held", "facets", "edit"),
    [
        (
            {"unit": _DOLLARS},
            {"provenance": {"ref": "provenance/OECDDAC1"}},
            {
                "set": {"facets": {"provenance": "provenance/OECDDAC1"}},
                "clear": ["facets.unit"],
            },
        ),
        (
            {"unit": _DOLLARS, "facets": None},
            {},
            {"clear": ["facets.unit"]},
        ),
        (
            {"unit": _DOLLARS},
            {"unit": {"currency": "EUR", "prices": "current"}},
            {
                "set": {"unit": {"currency": "EUR", "prices": "current"}},
                "clear": ["facets.provenance"],
            },
        ),
        (
            {"facets": {"unit": "USDollar"}},
            {"unit": {**_DOLLARS, "currency": {"role": "destination"}}},
            {"set": {"unit": {**_DOLLARS, "currency": {"role": "recipient"}}}},
        ),
        (
            {"facets": None},
            {"unit": {"national_currency": {"role": "observationAbout"}}},
            {"set": {"facets": {"unit": {"national_currency": {"role": "place"}}}}},
        ),
        (
            {"facets": None},
            {"unit": {"ref": None}, "measurementMethod": {"ref": None}},
            {"set": {"facets": {"unit": None, "measurement_method": None}}},
        ),
    ],
    ids=[
        "another-source-drops-the-conversion",
        "none-drops-the-conversion",
        "a-conversion",
        "a-conversion-by-role",
        "a-national-currency",
        "no-value-stated",
    ],
)
async def test_facets_replace_the_unit_with_the_rest(
    ask: Any, held: dict[str, Any], facets: dict[str, Any], edit: dict[str, Any]
) -> None:
    apis = _Apis(_aid(**held))

    result = await ask(apis, scope={"facets": facets})

    assert _content(result)["frame_ref"]["spec_id"] == _EDITED
    assert apis.posted("base") == [{"base": _BASE, **edit}]


async def test_a_scope_resolves_names_and_labels_their_places(ask: Any) -> None:
    apis = _Apis()

    def resolving(request: httpx2.Request) -> httpx2.Response:
        if request.url.path != "/internal/graph/names":
            return apis(request)
        assert request.method == "GET"
        assert request.headers["x-dfo-principal"] == "offline-refresh"
        assert request.url.params["expand_members"] == "true"

        def country(id_: str, label: str) -> dict[str, str]:
            return {
                "id": id_,
                "label": label,
                "kind": "place",
                "entity_kind": "country",
                "origin": "base",
            }

        ghana = country(_GHANA, "Ghana")
        congo = [
            country(ref, label)
            for ref, label in (("country/COD", "DR Congo"), ("country/COG", "Congo"))
        ]
        # The resolution items carry the Graph match, plus its exact resolver facts.
        matches = [{"ref": node["id"], "label": node["label"], "kind": "country"} for node in congo]
        answers = {
            "Ghana": {
                "name": "Ghana",
                "status": "found",
                "node": ghana,
                "resolution": {**resolved_result("Ghana", _GHANA), "status": "found"},
            },
            "Congo": {
                "name": "Congo",
                "status": "ambiguous",
                "choices": congo,
                "resolution": resolve_result("Congo", "ambiguous", candidates=matches),
            },
            "Ghanna": {
                "name": "Ghanna",
                "status": "not_held",
                "near_matches": [{"id": _GHANA, "label": "Ghana"}],
                "resolution": resolve_result("Ghanna", "not_found"),
            },
        }
        texts = request.url.params.get_list("name")
        return httpx2.Response(
            200, json={"mode": "lookup", "items": [answers[text] for text in texts]}
        )

    resolving.files = apis.files  # type: ignore[attr-defined]
    entities = {"provider": [_FRANCE], "recipient": ["Ghana"]}
    named = _content(await ask(resolving, scope={"entities": entities}))
    ambiguous = _content(await ask(resolving, scope={"entities": {"recipient": ["Congo"]}}))
    unknown = _content(await ask(resolving, scope={"entities": {"recipient": ["Ghanna"]}}))

    assert named["entity_labels"] == {_GHANA: "Ghana"}
    assert len(apis.posted("base")) == 1
    assert ambiguous["code"] == "entity_ambiguous"
    assert [c["entity"] for c in ambiguous["fix"]["candidates"]] == [
        "dcid:country/COD",
        "dcid:country/COG",
    ]
    assert unknown["code"] == "entity_not_found"
    assert unknown["fix"]["near_matches"] == ["Ghana"]


_BY_PARTIES = ["provider", "recipient"]


@pytest.mark.parametrize(
    ("definition", "arguments", "by"),
    [
        (_aid(), {"stat_vars": "sum"}, _BY_PARTIES),
        (
            _aid(),
            {"breakdown": {"code_system": "crsPurpose", "level": 0}},
            [*_BY_PARTIES, {"role": "crsPurpose", "level": 0}],
        ),
        (_aid(roles={"provider": [_FRANCE]}, open_roles=["recipient"]), {"stat_vars": "sum"}, None),
        (
            _aid(shape=_slots(nettingBasis="Gross")),
            {"breakdown": {"code_system": "crsPurpose", "level": 0}},
            [*_BY_PARTIES, {"role": "crsPurpose", "level": 0}],
        ),
        *(
            (
                _aid(shape=_slots(crsPurpose=binding)),
                {"breakdown": {"code_system": "crsPurpose", "level": 2}},
                [*_BY_PARTIES, {"role": "crsPurpose", "level": 2}],
            )
            for binding in (_HEALTH, {"set": [_HEALTH]})
        ),
    ],
    ids=[
        "sum",
        "breakdown",
        "an-open-party",
        "codes-the-definition-leaves-out",
        "the-codes-below-its-only-code",
        "the-codes-below-a-set-of-one",
    ],
)
async def test_a_sum_or_a_breakdown_reads_a_calculation_over_the_dataset(
    ask: Any,
    frames: InMemoryMaterialisationStore,
    definition: dict[str, Any],
    arguments: dict[str, Any],
    by: list[Any] | None,
) -> None:
    apis = _Apis(definition)

    result = await ask(apis, **arguments)

    [posted] = apis.posted("derive")
    step = {"as": "total", "op": "aggregate", "input": "data", "by": by or _BY_PARTIES}
    # Years and parties with no figure refuse no read of the dataset's own rows.
    step["allow_sparse"] = True
    assert posted == {"derive": {"inputs": {"data": _BASE}, "steps": [step]}}
    assert apis.posted("base") == []
    content = _content(result)
    ref = FrameRef(spec_id=_DERIVED, content_version=_SUMMED)
    assert content["frame_ref"] == ref.model_dump()
    held = await frames.get(ref)
    assert held is not None
    assert isinstance(held[1], MaterialisationTrace)
    assert held[1].derivation == {"inputs": {"data": _BUILT}}
    derived = content["derived"]
    assert (derived["dataset_id"], derived["version_id"]) == (_DERIVED, _SUMMED)
    assert derived["keys"] == list(_FLOW)
    # The harness reads which calculation this is from the steps dfo-apis stored.
    assert derived["steps"] == [step]
    assert derived["unit"] == "CurrencyUSD"
    assert set(derived["columns"]) == set(held[0].columns)
    assert text_of(result).startswith(_SENTENCE)
    assert "OECD CRS" in text_of(result)
    assert "The dataset under the total" not in text_of(result)


@pytest.mark.parametrize("population", ["FinancialFlow", "FinancialObligation", "Person"])
@pytest.mark.parametrize(
    ("sides", "places"),
    [((), False), ((), True), (("observationAbout",), True), (_FLOW, False)],
    ids=["one-total", "every-place", "places-stated", "flow-stated"],
)
@pytest.mark.parametrize("broken_down", [False, True], ids=["sum", "breakdown"])
async def test_a_calculation_over_a_dataset_that_names_no_role_keeps_the_places_it_has(
    ask: Any,
    population: str,
    sides: tuple[str, ...],
    places: bool,
    broken_down: bool,
) -> None:
    shape = {**_AID["shape"], "population_type": population}
    apis = _Apis(_aid(roles=None, shape=shape), places=places, sides=sides)
    level = {"code_system": "crsPurpose", "level": 0}

    result = await ask(apis, **({"breakdown": level} if broken_down else {"stat_vars": "sum"}))

    assert _content(result)["frame_ref"]["spec_id"] == _DERIVED
    codes = [{"role": "crsPurpose", "level": 0}] if broken_down else []
    asked = [body["derive"]["steps"][0]["by"] for body in apis.posted("derive")]
    kept, whole = ["place", *codes], codes or ["period"]
    assert asked == [kept if places else whole]


@pytest.mark.parametrize(
    ("code", "level"),
    [(_HEALTH, 1), (_BASIC, 2), (_BASIC, 9)],
    ids=["its-own-level", "the-lowest-level", "below-the-lowest-level"],
)
async def test_a_breakdown_of_one_code_is_the_datasets_own_rows(
    ask: Any, code: str, level: int
) -> None:
    apis = _Apis(_aid(shape=_slots(crsPurpose=code)))

    result = await ask(apis, breakdown={"code_system": "crsPurpose", "level": level})

    assert _content(result)["frame_ref"]["spec_id"] == _BASE
    assert apis.posted("derive") == []
    told = f"one crsPurpose code, «health» ({code}), at level {min(level, 2)}"
    assert told in text_of(result)
    note = _content(result)["breakdown_note"]
    assert note in text_of(result)
    assert ("has codes below it, at level 2" in note) == (code == _HEALTH)
    assert ("has no codes below it" in note) == (code == _BASIC)


@pytest.mark.parametrize(
    ("held", "noted"),
    [((_HEALTH,), True), ((_BASIC,), False), ((_HEALTH, _BASIC), False)],
    ids=["on-the-code-itself", "on-a-code-below", "on-both"],
)
async def test_a_breakdown_whose_rows_are_all_on_the_code_itself_says_so(
    ask: Any, held: tuple[str, ...], noted: bool
) -> None:
    rows = [
        {
            "stat_var": f"dcid:{_BASE}",
            **dict.fromkeys(_FLOW, "country/KEN"),
            "stat_var_crsPurpose": code,
            "time_period": "2022",
            "value": 3.0,
            "unit": "CurrencyUSD",
        }
        for code in held
    ]
    frame = Frame.build(role_keys=[*_FLOW, "stat_var_crsPurpose"], rows=rows)
    apis = _Apis(
        _aid(shape=_slots(crsPurpose=_HEALTH)), files={_DERIVED: frame_to_parquet_bytes(frame)}
    )

    result = await ask(apis, breakdown={"code_system": "crsPurpose", "level": 2})

    assert _content(result)["frame_ref"]["spec_id"] == _DERIVED
    note = _content(result).get("breakdown_note")
    assert (note is not None) == noted
    if note is not None:
        assert _HEALTH in note and "this data has no amounts on them" in note
        assert note in text_of(result)


@pytest.mark.parametrize(
    ("code", "level", "field", "told"),
    [
        (_HEALTH, 0, "breakdown.level", "Use level 1"),
        ("CRSPurposeCode999", 0, "breakdown.code_system", "Leave breakdown out"),
        (_UNLISTED, 0, "breakdown.code_system", "Leave breakdown out"),
    ],
    ids=["its-group", "a-code-the-graph-lacks", "an-unlisted-code"],
)
async def test_a_breakdown_of_one_code_that_is_no_group_is_refused(
    ask: Any, code: str, level: int, field: str, told: str
) -> None:
    apis = _Apis(_aid(shape=_slots(crsPurpose=code)))

    content = _content(await ask(apis, breakdown={"code_system": "crsPurpose", "level": level}))

    assert content["code"] == "request_invalid"
    [stated] = content["fix"]["problems"]
    assert stated.startswith(f"{field}: ")
    assert told in stated
    assert apis.posted("derive") == []


async def test_a_breakdown_by_codes_that_do_not_add_up_is_refused_by_its_system(ask: Any) -> None:
    apis = _Apis(_aid(roles={"recipient": [_KENYA]}))

    content = _content(await ask(apis, breakdown={"code_system": "idsCreditorType", "level": 0}))

    assert content["code"] == "request_invalid"
    [stated] = content["fix"]["problems"]
    assert stated.startswith("breakdown.code_system: ")
    assert "crsPurpose" not in stated
    assert apis.posted("derive") == []


@pytest.mark.parametrize(
    "asked",
    [{"stat_vars": "sum"}, {"breakdown": {"code_system": "crsPurpose", "level": 0}}],
    ids=["sum", "breakdown"],
)
async def test_a_dataset_no_calculation_can_read_has_no_total(
    ask: Any, asked: dict[str, Any]
) -> None:
    apis = _Apis()
    unread = dataset(_BASE, definition=apis.definition)
    del unread["as_input"]
    apis.replies["dataset"] = httpx2.Response(200, json=unread)

    content = _content(await ask(apis, **asked))

    assert content["code"] == "request_invalid"
    assert content["fix"]["problems"][0].startswith("spec_id: ")
    assert apis.posted("derive") == []


@pytest.mark.parametrize(
    ("arguments", "by"),
    [
        ({"stat_vars": "sum"}, _BY_PARTIES),
        (
            {"breakdown": {"code_system": "crsPurpose", "level": 0}},
            [*_BY_PARTIES, {"role": "crsPurpose", "level": 0}],
        ),
    ],
    ids=["sum", "breakdown"],
)
async def test_a_dataset_that_states_no_definition_is_added_up_by_what_a_calculation_reads(
    ask: Any, arguments: dict[str, Any], by: list[Any]
) -> None:
    apis = _Apis(variables=2, public=False)

    result = await ask(apis, **arguments)

    assert _content(result)["frame_ref"]["spec_id"] == _DERIVED
    [posted] = apis.posted("derive")
    assert posted["derive"]["steps"][0]["by"] == by


@pytest.mark.parametrize(
    ("scope", "edit"),
    [
        (
            {"window": {"kind": "latest"}},
            {"set": {"window": {"kind": "latest"}}},
        ),
        (
            {"entities": {"recipient": [_GHANA]}},
            {
                "set": {"roles": {"recipient": [_GHANA]}, "open_roles": ["provider"]},
                "clear": ["roles.provider"],
            },
        ),
        (
            {"facets": {"measurementMethod": {"ref": "OECD"}}},
            {
                "set": {"facets": {"measurement_method": "OECD"}},
                "clear": ["facets.provenance", "facets.unit"],
            },
        ),
    ],
    ids=["window", "entities", "facets"],
)
async def test_a_scope_edits_a_dataset_that_states_no_definition(
    ask: Any, scope: dict[str, Any], edit: dict[str, Any]
) -> None:
    apis = _Apis(public=False)

    result = await ask(apis, scope=scope)

    assert _content(result)["frame_ref"]["spec_id"] == _EDITED
    assert apis.posted("base") == [{"base": _BASE, **edit}]


@pytest.mark.parametrize(
    ("entities", "edit"),
    [
        (
            {"provider": [_FRANCE], "recipient": [_GHANA]},
            {
                "set": {"roles": {"provider": [_FRANCE], "recipient": [_GHANA]}},
                "clear": ["open_roles.provider"],
            },
        ),
        (
            {"recipient": [_GHANA]},
            {
                "set": {"roles": {"recipient": [_GHANA]}, "open_roles": ["provider"]},
                "clear": ["roles.provider"],
            },
        ),
    ],
    ids=["both-sides", "one-side"],
)
async def test_a_side_that_may_be_open_is_closed_when_named_and_is_not_called_left_out(
    ask: Any, entities: dict[str, Any], edit: dict[str, Any]
) -> None:
    open_side = _aid(roles={"recipient": ["country/KEN"]}, open_roles=["provider"])
    apis = _Apis(open_side, public=False)

    result = await ask(apis, scope={"entities": entities})

    assert apis.posted("base") == [{"base": _BASE, **edit}]
    assert "the providers the dataset named" not in text_of(result)


async def test_the_places_of_a_dataset_that_states_nothing_of_them_are_not_replaced(
    ask: Any,
) -> None:
    apis = _Apis()
    apis.replies["dataset"] = httpx2.Response(200, json=dataset(_BASE))

    content = _content(await ask(apis, scope={"entities": {"recipient": [_GHANA]}}))

    assert content["code"] == "request_invalid"
    assert content["fix"]["problems"][0].startswith("scope.entities: ")
    assert apis.posted("base") == []


async def test_a_calculation_with_a_scope_is_over_the_edited_dataset(ask: Any) -> None:
    apis = _Apis()

    result = await ask(apis, stat_vars="sum", scope={"window": {"kind": "latest"}})

    assert result.is_error is False, text_of(result)
    [posted] = apis.posted("derive")
    assert posted["derive"]["inputs"] == {"data": _EDITED}


@pytest.mark.parametrize("stated", [True, False], ids=["stated", "not-stated"])
@pytest.mark.parametrize("variables", [("One",), ("One", "Two")])
async def test_a_sum_is_a_calculation_only_where_the_dataset_has_several_variables(
    ask: Any, variables: tuple[str, ...], stated: bool
) -> None:
    apis = _Apis(
        _aid(shape=_slots(crsPurpose="CRSPurposeCode110")),
        files={_BASE: _parquet(*variables, roles=_FLOW)},
        variables=len(variables) if stated else None,
    )

    result = await ask(apis, stat_vars="sum")

    several = len(variables) > 1
    assert _content(result)["frame_ref"]["spec_id"] == (_DERIVED if several else _BASE)
    assert len(apis.posted("derive")) == several
    # The dataset's own rows are read where they are the answer, or to count the variables.
    built = [call for call in apis.calls if call.url.path == f"/v2/datasets/{_BASE}/versions"]
    assert len(built) == (not (several and stated))


@pytest.mark.parametrize(("latest", "moved"), [(_READ, True), (_BUILT, False), (None, False)])
async def test_a_calculation_says_that_its_source_moved(
    ask: Any, latest: str | None, moved: bool
) -> None:
    result = await ask(_Apis(latest=latest), stat_vars="sum")

    [source] = _content(result)["derived"]["inputs"]
    assert source["moved"] is moved
    assert (source["read"], source["built"]) == (latest, _BUILT)
    assert ("Tell the user the data was updated" in text_of(result)) is moved


@pytest.mark.parametrize("arguments", [{"stat_vars": "sum"}, {"scope": {"entities": {}}}])
async def test_a_background_call_starts_the_build_and_reads_nothing(
    ask: Any, arguments: dict[str, Any]
) -> None:
    apis = _Apis()

    result = await ask(apis, _BACKGROUND_META, **arguments)

    assert background_outcome(_content(result)) == "minted"
    target = _DERIVED if "stat_vars" in arguments else _EDITED
    assert apis.calls[-1].url.path == f"/v2/datasets/{target}/versions"
    assert apis.calls[-1].headers["Prefer"] == "wait=0"


async def test_an_early_load_of_a_calculation_waits_for_no_build(ask: Any) -> None:
    apis = _Apis()
    apis.replies["version"] = httpx2.Response(
        202,
        json=job("queued", done=False),
        headers={"Location": "/v2/jobs/x", "Retry-After": "1"},
    )

    result = await ask(apis, {MINT_ADMISSION_META_KEY: "background_load"}, stat_vars="sum")

    assert _content(result)["code"] == "operation_still_processing"
    assert json.loads(apis.calls[-1].content) == {"priority": "background"}


@pytest.mark.parametrize(
    ("definition", "arguments", "field"),
    [
        (_aid(), {"scope": {"entities": {"place": [_KENYA]}}}, "scope.entities.place"),
        (
            _aid(roles={"place": [_KENYA]}),
            {"scope": {"entities": {"donor": [_FRANCE]}}},
            "scope.entities.donor",
        ),
        (_aid(), {"scope": {"entities": {"sector": ["x/y"]}}}, "scope.entities.sector"),
        (
            _aid(),
            {"scope": {"entities": {"donor": [_FRANCE], "provider": [_KENYA]}}},
            "scope.entities.provider",
        ),
        (
            _aid(),
            {"scope": {"window": {"kind": "range", "start_year": 2030, "end_year": 2020}}},
            "scope.window",
        ),
        (_aid(), {"scope": {"window": {"years": 3}}}, "scope.window"),
        (_aid(), {"scope": {"facets": {"sector": {"ref": "x"}}}}, "scope.facets.sector"),
        (_aid(), {"scope": {"facets": {"unit": {"code": "x"}}}}, "scope.facets.unit"),
        (
            _aid(),
            {"scope": {"facets": {"unit": {"currency": "USD", "prices": "constant"}}}},
            "scope.facets.unit",
        ),
        (
            _aid(),
            {"scope": {"facets": {"provenance": {"national_currency": {"role": "place"}}}}},
            "scope.facets.provenance",
        ),
        (
            _aid(shape=_slots(crsPurpose=None)),
            {"breakdown": {"code_system": "crsPurpose", "level": 0}},
            "breakdown.code_system",
        ),
    ],
)
async def test_an_argument_the_dataset_cannot_take_is_refused_before_it_is_posted(
    ask: Any, definition: dict[str, Any], arguments: dict[str, Any], field: str
) -> None:
    apis = _Apis(definition)

    content = _content(await ask(apis, **arguments))

    assert content["code"] == "request_invalid"
    assert content["fix"]["problems"][0].startswith(f"{field}: ")
    assert [call.method for call in apis.calls] == ["GET"]


@pytest.mark.parametrize(
    ("reply", "pointer", "field"),
    [
        ("edit", "/set/facets/measurement_method", "scope.facets.measurementMethod"),
        ("edit", "/set/window/from", "scope.window"),
        ("edit", "/set/roles/recipient/0", "scope.entities.recipient"),
        ("edit", "/set", "scope"),
        ("edit", "/set/unit/currency/role", "scope.facets.unit"),
        ("edit", "/base", "spec_id"),
        ("edit", "/facets/unit", "scope"),
        ("derive", "/derive/steps/0/by/2/level", "breakdown.level"),
    ],
)
async def test_a_problem_dfo_apis_answers_is_told_in_the_tools_arguments(
    ask: Any, reply: str, pointer: str, field: str
) -> None:
    apis = _Apis()
    apis.replies[reply] = problem_response(
        "requested_option_unavailable",
        detail="No data holds X. GET /v2/datasets/{id}/options lists what does.",
        pointer=pointer,
    )

    content = _content(
        await ask(
            apis,
            scope={"window": {"kind": "latest"}},
            breakdown={"code_system": "crsPurpose", "level": 0},
        )
    )

    assert content["code"] == "request_invalid"
    assert content["retry_mode"] == "correct_and_retry"
    [stated] = content["fix"]["problems"]
    assert stated.startswith(f"{field}: ")
    # What dfo-apis says is quoted whole, and its route is no advice of this tool.
    assert "«No data holds X. GET /v2/datasets/{id}/options lists what does.»" in stated
    assert ("Search again" in stated) is (field == "spec_id")


@pytest.mark.parametrize("built", [False, True], ids=["posted", "built"])
@pytest.mark.parametrize(
    ("cause", "field"),
    [
        ("role_ambiguous", "stat_vars"),
        ("coverage_insufficient", "scope"),
        ("unit_heterogeneous", "scope.facets.unit"),
        ("facet_heterogeneous", "scope.facets"),
        ("stat_var_unresolved", "stat_vars"),
        ("mixed_time_grain", "stat_vars"),
        ("composed_unit_sum_unsupported", "stat_vars"),
        ("non_finite_result", None),
        ("series_counted_twice", None),
    ],
)
async def test_series_that_do_not_add_up_refuse_in_the_tools_own_words(
    ask: Any, cause: str, field: str | None, built: bool
) -> None:
    apis = _Apis()
    stated = {
        "detail": "The step total fails. Add a filter step.",
        "cause": cause,
        "pointer": "/derive/steps/0/by",
    }
    if built:
        failed = job("failed", done=True, problem=problem("derive_step_invalid", **stated))
        apis.replies["version"] = httpx2.Response(
            202, json=failed, headers={"Location": "/v2/jobs/x", "Retry-After": "1"}
        )
    else:
        apis.replies["derive"] = problem_response("derive_step_invalid", **stated)

    content = _content(await ask(apis, stat_vars="sum"))

    assert content["code"] == ("rollup_not_summable" if field is None else "request_invalid")
    assert " step" not in json.dumps(content)
    twice = cause == "series_counted_twice"
    assert (content["fix"].get("kind") == SERIES_COUNTED_TWICE) is twice
    if field is not None:
        assert content["fix"]["problems"][0].startswith(f"{field}: ")


@pytest.mark.parametrize("count", [9, None], ids=["several", "not-counted"])
@pytest.mark.parametrize("latest", [_BUILT, None], ids=["stored", "not-built"])
async def test_a_total_over_places_it_cannot_keep_apart_is_refused(
    ask: Any, count: int | None, latest: str | None
) -> None:
    definition = _aid(roles={"provider": [_FRANCE]})
    apis = _Apis(definition, count=count, latest=latest, sides=("observationAbout",))

    content = _content(await ask(apis, stat_vars="sum"))

    assert content["code"] == "request_invalid"
    assert content["fix"]["problems"][0].startswith("stat_vars: ")
    # A dataset with a stored version is refused before the total is posted.
    assert bool(apis.posted("derive")) is (latest is None)


@pytest.mark.parametrize(
    "asked",
    [{"stat_vars": "sum"}, {"breakdown": {"code_system": "crsPurpose", "level": 0}}],
    ids=["sum", "breakdown"],
)
@pytest.mark.parametrize("latest", [_BUILT, None], ids=["stored", "not-built"])
@pytest.mark.parametrize(
    "left_out",
    [[{"id": "DACCountriesTotal", "label": "DAC countries, total"}], [], None],
    ids=["group-totals", "none-held", "read-with-them"],
)
async def test_a_provider_the_dataset_leaves_unstated_is_added_up_and_said(
    ask: Any, asked: dict[str, Any], latest: str | None, left_out: list[dict[str, Any]] | None
) -> None:
    apis = _Apis(
        _aid(roles={"recipient": [_KENYA]}),
        count=40,
        latest=latest,
        left_out=left_out,
        files={_DERIVED: _parquet(_BASE, roles=("financingRecipient",))},
    )

    result = await ask(apis, **asked)

    assert _content(result)["frame_ref"]["spec_id"] == _DERIVED
    [posted] = apis.posted("derive")
    assert posted["derive"]["steps"][0]["by"][0] == "recipient"
    told = text_of(result)
    assert ("adds up every provider" in told) is (left_out is not None)
    # No row names the providers, so the result states how many the total adds up.
    added_up = {"name": "financingProvider", "axis": "origin", "count": 40}
    assert _content(result)["derived"]["added_up"] == [added_up]
    assert "every recipient" not in told
    # Said of the group totals the version states, and of none beside them.
    assert ("DAC countries, total" in told) is bool(left_out)
    assert ("group total" in told.lower()) is bool(left_out)


async def test_a_total_of_data_that_does_not_state_its_dimensions_is_refused(ask: Any) -> None:
    content = _content(await ask(_Apis(dimensions=False), stat_vars="sum"))

    assert content["code"] == "upstream_error"
    assert "dimensions" in json.dumps(content)


@pytest.mark.parametrize("latest", [_BUILT, None], ids=["stored", "not-built"])
async def test_the_source_of_a_total_is_read_once_and_beside_its_rows(
    ask: Any, latest: str | None
) -> None:
    apis = _Apis(latest=latest)
    apis.rows_served.clear()

    result = await ask(apis, stat_vars="sum")

    assert _content(result)["frame_ref"]["spec_id"] == _DERIVED
    paths = [call.url.path for call in apis.calls]
    assert paths.count(f"/v2/datasets/{_BASE}/versions/{_BUILT}") == 1


async def test_a_total_says_the_warnings_its_version_states_alone(ask: Any) -> None:
    source = "dataset/InternationalAidTransparencyInitiative"
    aid = _aid(family=f"{source}@FinancialFlow|amount|measuredValue|Nominal|", facets=None)
    warning = {"code": "reporters_summed", "severity": "warn", "detail": "Counted twice."}

    stated = await ask(_Apis(aid, warnings=[warning]), stat_vars="sum")
    unstated = await ask(_Apis(aid), stat_vars="sum")

    assert text_of(stated).count("Counted twice.") == 1
    assert [each["code"] for each in _content(stated)["derived"]["warnings"]] == [warning["code"]]
    assert _content(unstated)["derived"]["warnings"] == []


async def test_a_total_says_a_caution_its_version_passes_on_once(ask: Any) -> None:
    caution = {
        "code": "years_not_final",
        "severity": "warn",
        "detail": "2025 is an estimate.",
        "params": {"projected_years": [2025]},
    }
    passed_on = {**caution, "detail": f"In the data used here: {caution['detail']}"}

    said = await ask(_Apis(warnings=[passed_on], base_warnings=[caution]), stat_vars="sum")

    assert text_of(said).count(caution["detail"]) == 1


async def test_a_role_the_frame_has_no_column_for_is_refused(ask: Any) -> None:
    apis = _Apis(
        _aid(roles={"provider": [_FRANCE]}),
        files={_EDITED: _parquet("One", roles=("financingProvider",))},
    )

    entities = {"provider": [_FRANCE], "recipient": [_KENYA]}
    content = _content(await ask(apis, scope={"entities": entities}))

    assert content["code"] == "request_invalid"
    assert content["fix"]["problems"][0].startswith("scope.entities.recipient: ")


async def test_an_unknown_or_a_calculated_spec_id_is_refused(ask: Any) -> None:
    unknown, calculated = _Apis(), _Apis()
    unknown.replies["dataset"] = problem_response("dataset_unknown", detail="No such dataset.")
    step = {"as": "total", "op": "aggregate", "input": "data", "by": ["period"]}
    calculated.replies["dataset"] = httpx2.Response(
        200,
        json=dataset(
            _BASE,
            kind="derived",
            definition=edited("groupby-level", inputs={"data": _EDITED}, steps=[step]),
        ),
    )

    assert _content(await ask(unknown, stat_vars="sum"))["code"] == "definition_not_held"
    refused = _content(await ask(calculated, stat_vars="sum"))
    assert refused["code"] == "request_invalid"
    assert _EDITED in refused["fix"]["problems"][0]


async def test_a_problem_with_a_refusal_of_its_own_keeps_it(ask: Any) -> None:
    apis = _Apis()
    apis.replies["edit"] = problem_response(
        "facet_not_available",
        detail="No data was measured that way.",
        pointer="/set/facets/measurement_method",
    )

    facets = {"measurementMethod": {"ref": "OECD"}}
    content = _content(await ask(apis, scope={"facets": facets}))

    assert content["code"] == "facet_not_available"
    assert content["fix"]["pointer"] == "/scope/facets/measurementMethod"
    assert "measurementMethod" in content["message"]


async def test_a_scope_over_replaced_data_is_sent_back_to_search(ask: Any) -> None:
    apis = _Apis()
    apis.replies["edit"] = problem_response("version_replaced")

    content = _content(await ask(apis, scope={"facets": {"measurementMethod": {"ref": "OECD"}}}))

    assert content["code"] == "snapshot_revoked"
    assert content["fix"] == {"next_step": "search"}
