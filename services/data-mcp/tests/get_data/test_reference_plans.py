"""Each reference plan's calculations over the datasets `get_data` gives them.

`get_data` reads every frame of a plan from a stand-in for dfo-apis, with the sum or the
breakdown the plan asks for, so a frame it refuses or cannot build fails the plan here. The
verbs then compile over the datasets it answered with, whose lines `analysis_mcp` reads from
their stored definitions as it does for a call."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import httpx2
import pytest
from analysis_mcp.derive.compile import Derive, DeriveRefusal, Reason, VerbStep, compile_derive
from analysis_mcp.derive.lines import column_word
from analysis_mcp.derive.sources import DerivedApis, read_source
from analysis_mcp.runner.verbs import op_spec_of
from common.apis.client import LiveApisClient
from common.materialisation.frame_codec import frame_to_parquet_bytes
from common.materialisation.frame_ref import FrameRef
from common.materialisation.stores.holder import set_store as set_frame_store
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.service.call_limit import CallDeadline
from data_mcp.get_data import version_path
from dfo_frame_grammar import Frame, frame_sha256
from testkit.identity_v2 import edited
from testkit.net import no_network  # noqa: F401 -- imported for its autouse fixture
from testkit.stub_transport import StubTransport
from testkit.v2_contract import dataset, dataset_created, problem_response, version_facts

from ..support.get_data_tool import _as_the_harness, _call_get_data, _StubStore

_APIS = "http://apis.test"
_ANALYSIS_TESTS = Path(__file__).parents[3] / "analysis-mcp" / "tests"
# Each plan's calculations as the harness compiles the plan: the datasets it reads with their
# definitions, the `get_data` reading of each, and the verbs over them.
_PLANS: list[dict[str, Any]] = json.loads(
    (_ANALYSIS_TESTS / "fixtures" / "reference_plan_calculations.json").read_text()
)
# The calculations that keep the places of one level, which `/v2` has no step for.
_ONE_LEVEL = {
    ("growth-dac-countries-cut-oda-2020-2024", "oda_cut_countries"),
    ("growth-dac-countries-cut-oda-2024-2025", "cut_countries"),
    ("rank-fastest-gdp-growth", "fastest"),
    ("rank-gdp-every-country-2022", "top"),
    ("rank-top-gdp-2022", "top"),
    ("rank-us-top-recipients-2023", "top_10_recipients"),
    ("share-gdp-each-country-of-world-2022", "share"),
    ("quotient-gdp-per-person-every-country-2022", "per_person"),
    ("quotient-oda-per-person-every-recipient-2021", "per_person"),
    ("filter-gdp-above-trillion-2022", "above_trillion"),
}
_ROLES = {"origin", "destination", "observationAbout"}
# The code systems whose codes add up, which a step may name where the definition does not.
_ADDITIVE = {"crsPurpose", "financeType", "flowType"}
_SEVERAL = 40


def _words(definition: Mapping[str, Any]) -> set[str]:
    """The columns a definition states."""
    slots = (definition.get("shape") or {}).get("slots") or {}
    return {*(definition.get("roles") or {}), *(definition.get("open_roles") or ()), *slots}


def _unit_facet(unit: str | None) -> dict[str, Any]:
    """A version's trace of the one `unit` of its values."""
    return {
        "axis": "unit",
        "ref": unit,
        "basis": "deployment_fallback",
        "selection_reason": "sole_candidate",
        "default_policy": "dfo/facet-policy/most-observations",
        "default_policy_version": "1",
        "dispatch_facet_id": "1",
    }


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:32]


class _Apis:
    """dfo-apis holding the datasets of one plan and the totals `get_data` stores over them.

    A dataset the plan reads as a sum has two variables. A total may keep apart a column its
    dataset's definition states, a place where the definition names no role, or the codes of a
    system in `_ADDITIVE`. Any other is refused."""

    def __init__(self, plan: Mapping[str, Any]) -> None:
        self.definitions: dict[str, dict[str, Any]] = {}
        self.columns: dict[str, tuple[str, ...]] = {}
        self.units: dict[str, Any] = {}
        self.summed: set[str] = set()
        for frame in plan["frames"].values():
            name, stored = frame["dataset"], plan["datasets"][frame["dataset"]]
            definition = stored["definition"]
            columns = tuple(column for column in frame["columns"] if column in _ROLES)
            self.definitions[name], self.columns[name] = definition, columns
            self.units[name] = stored["unit"]
            if frame["stat_vars"] is not None:
                self.summed.add(name)

    def file(self, request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, content=self._parquet(request.url.path.strip("/")))

    def _parquet(self, dataset_id: str) -> bytes:
        return frame_to_parquet_bytes(self._frame(dataset_id))

    def _frame(self, dataset_id: str) -> Frame:
        columns = self.columns[dataset_id]
        rows = [
            {
                "stat_var": f"dcid:{variable}",
                **dict.fromkeys(columns, "country/KEN"),
                "time_period": "2022",
                "value": 3.0,
                "unit": self.units[dataset_id] or "CurrencyUSD",
            }
            for variable in ("One", "Two")[: 1 + (dataset_id in self.summed)]
        ]
        return Frame.build(role_keys=list(columns), rows=rows)

    def _facts(self, dataset_id: str) -> dict[str, Any]:
        version_id, frame = f"cv_{_digest(dataset_id)}", self._frame(dataset_id)
        definition, data = self.definitions[dataset_id], self._parquet(dataset_id)
        if "steps" in definition:
            inputs = definition["inputs"].items()
            made: dict[str, Any] = {
                "inputs": {name: f"cv_{_digest(source)}" for name, source in inputs}
            }
        else:
            bound = definition.get("roles") or {}
            made = {
                "sentence": "The figures of the dataset",
                "trace": {
                    "release": "0" * 64,
                    "sources": [],
                    "facets": [_unit_facet(self.units[dataset_id])],
                },
                "citation": [{"source": "OECD", "level": "official", "licence": "CC-BY-4.0"}],
                "dimensions": [
                    {
                        "name": column,
                        **({} if column == "observationAbout" else {"axis": column}),
                        "count": len(bound.get(column_word(column), range(_SEVERAL))),
                    }
                    for column in self.columns[dataset_id]
                ],
            }
        return version_facts(
            dataset_id,
            version_id,
            rows_sha256=frame_sha256(frame),
            coverage={"from": 2022, "to": 2022, "series": 1, "rows": frame.num_rows},
            files={
                "parquet": {
                    "href": f"/v2/datasets/{dataset_id}/versions/{version_id}/data?format=parquet",
                    "bytes": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "state": "stored",
                }
            },
            **made,
        )

    def _total(self, derive: Mapping[str, Any]) -> httpx2.Response:
        """The dataset of the total `derive` states, or the refusal of a column it lacks."""
        [source], [posted] = derive["inputs"].values(), derive["steps"]
        # A stored definition writes the operation out.
        step = {"operation": "sum", **posted}
        stated = _words(self.definitions[source]) | _ADDITIVE
        if not self.definitions[source].get("roles") and "observationAbout" in self.columns[source]:
            stated.add("place")
        by = [item["role"] if isinstance(item, dict) else item for item in step["by"]]
        for position, word in enumerate(by):
            if word not in stated | {"period"}:
                return problem_response(
                    "derive_step_invalid",
                    detail=f"data has no column {word}.",
                    cause="role_ambiguous",
                    pointer=f"/derive/steps/0/by/{position}",
                )
        made = f"spec_{_digest(derive)}"
        parties = {column_word(column): column for column in self.columns[source]}
        self.definitions[made] = edited("groupby-level", inputs=derive["inputs"], steps=[step])
        self.columns[made] = tuple(
            parties.get(word, f"stat_var_{word}") for word in by if word != "period"
        )
        self.units[made] = self.units[source]
        return dataset_created(made, kind="derived", definition=self.definitions[made])

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        path = request.url.path
        if path == "/v2/datasets":
            return self._total(json.loads(request.content)["derive"])
        dataset_id = path.split("/")[3]
        if path.endswith("/data"):
            return httpx2.Response(302, headers={"Location": f"https://storage.test/{dataset_id}"})
        if path.endswith("/versions"):
            facts = self._facts(dataset_id)
            return httpx2.Response(201, json=facts, headers={"Location": f"{path}/{facts['id']}"})
        if "/versions/" in path:
            return httpx2.Response(200, json=self._facts(dataset_id))
        definition = self.definitions[dataset_id]
        kind = "derived" if "steps" in definition else "base"
        return httpx2.Response(200, json=dataset(dataset_id, kind=kind, definition=definition))


async def _read(apis: _Apis, plan: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    """The reference `get_data` gives each frame of `plan`."""
    refs: dict[str, dict[str, str]] = {}
    for name, frame in plan["frames"].items():
        asked = {key: frame[key] for key in ("stat_vars", "breakdown") if frame[key] is not None}
        arguments = {"spec_id": frame["dataset"], **asked}
        with _as_the_harness():
            result = await _call_get_data(apis, _StubStore(None), arguments)
        assert result.structured_content is not None, result
        assert "frame_ref" in result.structured_content, result.structured_content
        refs[name] = result.structured_content["frame_ref"]
    return refs


async def _compiled(
    apis: _Apis, plan: Mapping[str, Any], read: Mapping[str, dict[str, str]], result: str
) -> Derive | DeriveRefusal:
    """The calculation `result` of `plan` over the datasets `read` names."""
    refs = dict(read) | {
        step["id"]: {"spec_id": f"ops_{index:032x}", "content_version": "ocv_" + "0" * 32}
        for index, step in enumerate(plan["steps"])
    }
    async with LiveApisClient(
        base_url=_APIS, transport=StubTransport(apis, apis=_APIS), max_attempts=1
    ) as client:
        held = DerivedApis(client=client, max_rows=100, timeout_s=5.0)
        frames = {}
        for ref in read.values():
            pair = ref["spec_id"], ref["content_version"]
            source = await read_source(held, *pair, deadline=CallDeadline.after(5.0))
            frames[pair] = source.frame
    steps = [
        VerbStep(
            ref=FrameRef(**refs[step["id"]]),
            op_spec=op_spec_of(
                step["verb"],
                step["arguments"] | {slot: refs[name] for slot, name in step["reads"].items()},
            ),
        )
        for step in plan["steps"]
    ]
    return compile_derive(steps, frames=frames, result=FrameRef(**refs[result]))


@pytest.mark.parametrize("plan", [pytest.param(plan, id=plan["plan"]) for plan in _PLANS])
async def test_a_reference_plan_compiles_over_the_datasets_get_data_reads(
    plan: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    set_frame_store(InMemoryMaterialisationStore())

    apis = _Apis(plan)
    monkeypatch.setattr(version_path, "storage_transport", StubTransport(apis.file, apis=None))
    refs = await _read(apis, plan)

    for result in plan["results"]:
        outcome = await _compiled(apis, plan, refs, result)
        if (plan["plan"], result) in _ONE_LEVEL:
            assert isinstance(outcome, DeriveRefusal)
            assert outcome.reason == Reason.PLACE_LEVEL
        else:
            assert isinstance(outcome, Derive), outcome
