"""`get_data` with a `scope`, a sum or a `breakdown` (`data_mcp.get_data.asked`): the edit and
the calculation it posts, the dataset it then reads, and its refusals."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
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
from data_mcp.get_data import version_path
from data_mcp.get_data.admission import background_outcome
from dfo_frame_grammar import Frame, frame_sha256
from fastmcp.client.client import CallToolResult
from testkit.net import no_network  # noqa: F401 -- imported for its autouse fixture
from testkit.stub_transport import StubTransport
from testkit.v2_contract import dataset, dataset_created, job, problem, problem_response
from testkit.v2_contract import version_facts as contract_facts

from ..support.get_data_tool import _BACKGROUND_META, _as_the_harness, _call_get_data, _StubStore
from ..support.resolve_results import resolve_result, resolved_result
from ..support.upstream_client import text_of

_BASE = "spec_" + "a" * 32
_EDITED = "spec_" + "b" * 32
_DERIVED = "spec_" + "d" * 32
_READ, _BUILT, _SUMMED = ("cv_" + letter * 32 for letter in "123")
_SECTORS = {"set": ["CRSPurposeCode110", "CRSPurposeCode120"]}
_AID: dict[str, Any] = {
    "identity_version": 2,
    "family": "provenance/OECDCreditorReportingSystem@FinancialFlow|amount|measuredValue|Nominal|",
    "shape": {
        "measure": "amount",
        "measurement_qualifier": "Nominal",
        "population_type": "FinancialFlow",
        "stat_type": "measuredValue",
        "slots": {"crsPurpose": _SECTORS, "nettingBasis": "Gross"},
    },
    "roles": {"provider": ["country/FRA"], "recipient": ["country/KEN"]},
    "facets": {"provenance": "provenance/OECDCreditorReportingSystem"},
    "window": {"kind": "range", "from": 2018, "to": 2022},
}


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


class _Apis:
    """dfo-apis holding one base dataset, `definition`. An edit makes `_EDITED`, and a
    calculation over either makes `_DERIVED`. Every dataset is stored at `_BUILT`, the
    calculation at `_SUMMED`."""

    def __init__(
        self,
        definition: dict[str, Any] | None = None,
        *,
        latest: str | None = _BUILT,
        files: Mapping[str, bytes] | None = None,
        count: int = 1,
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
        self.replies: dict[str, httpx2.Response] = {}
        self.calls: list[httpx2.Request] = []

    def posted(self, member: str) -> list[dict[str, Any]]:
        """The bodies posted to route 5 that hold `member`."""
        bodies = [
            json.loads(call.content)
            for call in self.calls
            if (call.method, call.url.path) == ("POST", "/v2/datasets")
        ]
        return [body for body in bodies if member in body]

    def _facts(self, dataset_id: str) -> dict[str, Any]:
        derived = dataset_id == _DERIVED
        data = self.files[dataset_id]
        cv = _SUMMED if derived else _BUILT
        frame = frame_from_verified_parquet_bytes(data)
        made = {"inputs": {"data": _BUILT}}
        base = {
            "sentence": "Aid from France to Kenya for two sectors",
            "citation": [{"source": "OECD CRS", "level": "official", "licence": "CC-BY-4.0"}],
            "dimensions": [
                {"name": name, "axis": axis, "count": self.count}
                for name, axis in zip(_FLOW, ("origin", "destination"), strict=True)
            ],
        }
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
            return dataset_created(_EDITED, definition=self.definition)
        return dataset_created(
            _DERIVED, kind="derived", definition={"identity_version": 2, **body["derive"]}
        )

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.calls.append(request)
        path = request.url.path
        body = json.loads(request.content) if request.content else {}
        if path == "/v2/datasets":
            return self._stored(body)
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
            return httpx2.Response(200, json=self._facts(dataset_id))
        latest = self.latest and {
            "id": self.latest,
            "built_at": "2026-12-15T00:00:00Z",
            "stale": False,
            "retention": "temporary",
            "expires_at": "2027-01-15T00:00:00Z",
            "href": f"{path}/versions/{self.latest}",
        }
        return self.replies.get("dataset") or httpx2.Response(
            200, json=dataset(dataset_id, definition=self.definition, latest_version=latest)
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
        def stored(request: httpx2.Request) -> httpx2.Response:
            return httpx2.Response(200, content=apis.files[request.url.path.strip("/")])

        monkeypatch.setattr(version_path, "storage_transport", StubTransport(stored, apis=None))
        with _as_the_harness():
            return await _call_get_data(
                apis, _StubStore(None), {"spec_id": _BASE, **arguments}, meta=meta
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


async def test_a_scope_resolves_names_and_labels_their_places(ask: Any) -> None:
    apis = _Apis()

    def resolving(request: httpx2.Request) -> httpx2.Response:
        if request.url.path != "/api/graph/resolve":
            return apis(request)
        congo = [
            {"ref": ref, "label": label, "kind": "country"}
            for ref, label in (("country/COD", "DR Congo"), ("country/COG", "Congo"))
        ]
        near = [{"ref": _GHANA, "label": "Ghana", "kind": "country"}]
        answers = {
            "Ghana": resolved_result("Ghana", _GHANA),
            "Congo": resolve_result("Congo", "ambiguous", candidates=congo),
            "Ghanna": resolve_result("Ghanna", "not_found", near_matches=near),
        }
        texts = json.loads(request.content)["texts"]
        return httpx2.Response(200, json={"results": [answers[text] for text in texts]})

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
        (_aid(roles=None), {"stat_vars": "sum"}, ["period"]),
        (
            _aid(roles=None, shape={**_AID["shape"], "population_type": "Person"}),
            {"stat_vars": "sum"},
            ["place"],
        ),
    ],
    ids=["sum", "breakdown", "an-open-party", "no-party", "every-place"],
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
    assert derived["unit"] == "CurrencyUSD"
    assert set(derived["columns"]) == set(held[0].columns)
    assert "Aid from France to Kenya for two sectors" in text_of(result)
    assert "OECD CRS" in text_of(result)


async def test_a_calculation_with_a_scope_is_over_the_edited_dataset(ask: Any) -> None:
    apis = _Apis()

    result = await ask(apis, stat_vars="sum", scope={"window": {"kind": "latest"}})

    assert result.is_error is False, text_of(result)
    [posted] = apis.posted("derive")
    assert posted["derive"]["inputs"] == {"data": _EDITED}


@pytest.mark.parametrize("variables", [("One",), ("One", "Two")])
async def test_a_sum_is_a_calculation_only_where_the_dataset_has_several_variables(
    ask: Any, variables: tuple[str, ...]
) -> None:
    apis = _Apis(
        _aid(shape=_slots(crsPurpose="CRSPurposeCode110")),
        files={_BASE: _parquet(*variables, roles=_FLOW)},
    )

    result = await ask(apis, stat_vars="sum")

    several = len(variables) > 1
    assert _content(result)["frame_ref"]["spec_id"] == (_DERIVED if several else _BASE)
    assert len(apis.posted("derive")) == several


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
            _aid(shape=_slots(crsPurpose="CRSPurposeCode110")),
            {"breakdown": {"code_system": "crsPurpose", "level": 0}},
            "breakdown.code_system",
        ),
        (
            _aid(),
            {"breakdown": {"code_system": "idsCreditorType", "level": 0}},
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
        ("edit", "/base", "spec_id"),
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
    assert "No data holds X" in stated
    assert "/v2/" not in content["message"]


@pytest.mark.parametrize("built", [False, True], ids=["posted", "built"])
@pytest.mark.parametrize(
    ("cause", "code"),
    [("unit_heterogeneous", "rollup_not_summable"), ("role_ambiguous", "request_invalid")],
)
async def test_series_that_do_not_add_up_refuse_as_a_sum(
    ask: Any, cause: str, code: str, built: bool
) -> None:
    apis = _Apis()
    stated = {"detail": "d mixes units.", "cause": cause, "pointer": "/derive/steps/0/by"}
    if built:
        failed = job("failed", done=True, problem=problem("derive_step_invalid", **stated))
        apis.replies["version"] = httpx2.Response(
            202, json=failed, headers={"Location": "/v2/jobs/x", "Retry-After": "1"}
        )
    else:
        apis.replies["derive"] = problem_response("derive_step_invalid", **stated)

    content = _content(await ask(apis, stat_vars="sum"))

    assert content["code"] == code


async def test_a_total_over_places_the_call_did_not_name_is_refused(ask: Any) -> None:
    content = _content(await ask(_Apis(_aid(roles=None), count=9), stat_vars="sum"))

    assert content["code"] == "request_invalid"
    assert content["fix"]["problems"][0].startswith("stat_vars: ")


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
            definition={"identity_version": 2, "inputs": {"data": _EDITED}, "steps": [step]},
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
    assert [issue["axis"] for issue in content["fix"]["issues"]] == ["measurementMethod"]
