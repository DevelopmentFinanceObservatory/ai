"""dfo-apis' `/v2` routes Studio calls, served from recorded answers and a test's datasets, and
data-mcp's `resolve_definition` called in process over them.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncGenerator, Callable, Generator, Iterable, Mapping
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import httpx2
from common.apis.client import LiveApisClient
from common.materialisation.records.record_lookup import reset_record_lookup, set_record_lookup
from data_mcp.server import mcp as data_mcp
from data_mcp.settings import Settings as DataMcpSettings
from data_mcp.upstream import holder as client_holder
from data_mcp.upstream.client import UpstreamClient
from dfo_spec_kit.identity import IdentityError, spec_id_from_value
from fastmcp.exceptions import ToolError
from harness.pipeline.surface.tool_surface import ProgressCallback, ToolCallResult, ToolSchema
from mcp.types import TextContent
from pydantic import ValidationError

from testkit.stub_transport import Handler, StubTransport, off_contract
from testkit.v2_contract import RELEASE, check_body, dataset, dataset_created, search_answer

_RECORDED = Path(__file__).parent / "recorded_v2"
# dfo-apis' answers to the import of every version 1 definition the repo's JSON fixtures have,
# recorded before dfo-apis dropped version 1.
IMPORTS_PATH = Path(__file__).parents[5] / "services/data-mcp/tests/fixtures-v2/imports.json"

ANSWER_PATH = "/v2/search/resolve"
DATASETS_PATH = "/v2/datasets"
IMPORT_PATH = "/internal/datasets/imports"
IMPORT_PRINCIPAL = "live-refresh-principal"


def recorded_answer(name: str) -> dict[str, Any]:
    return json.loads((_RECORDED / f"{name}.json").read_text())


def recorded_part(name: str, dataset_id: str) -> dict[str, Any]:
    return next(
        part
        for part in recorded_answer(name)["parts"]
        if (part.get("dataset") or {}).get("id") == dataset_id
    )


@cache
def recorded_imports() -> Mapping[str, Any]:
    return json.loads(IMPORTS_PATH.read_text())


def v1_id(definition: Mapping[str, Any]) -> str:
    """The id dfo-apis computes for a version 1 `definition`. Raises `IdentityError` when the
    identity core refuses it.
    """
    return spec_id_from_value(dict(definition))


def recorded_import(definition: Mapping[str, Any]) -> StubDataset | dict[str, Any] | None:
    """dfo-apis' recorded answer to the import of `definition`: the dataset, or the problem body it
    refuses the definition with. `None` where no answer is recorded.
    """
    try:
        old_id = v1_id(definition)
    except IdentityError as exc:
        return problem(400, "request_invalid", "fix", str(exc), pointer="/import")
    recorded = recorded_imports()
    answer = recorded["imports"].get(old_id)
    if answer is None:
        return None
    if answer["status"] != 201:
        code = answer["code"]
        return problem(
            int(answer["status"]), code, "stop", f"The importer refuses {old_id}: {code}."
        )
    dataset_id = answer["dataset"]
    return StubDataset(
        part=described_part(dataset_id, f"The dataset {old_id} imports to"),
        definition=recorded["datasets"][dataset_id],
    )


def recorded_import_definition(definition: Mapping[str, Any]) -> dict[str, Any] | None:
    imported = recorded_import(definition)
    return dict(imported.definition) if isinstance(imported, StubDataset) else None


def problem(status: int, code: str, action: str, detail: str, **members: Any) -> dict[str, Any]:
    return {
        "type": f"https://docs.developmentfinance.org/codes/{code}",
        "title": code.replace("_", " ").capitalize(),
        "status": status,
        "code": code,
        "action": action,
        "detail": detail,
        **members,
    }


def dataset_unknown(dataset_id: str) -> dict[str, Any]:
    return problem(
        404,
        "dataset_unknown",
        "fix",
        f"No stored definition has the id {dataset_id}. Store the definition again to get "
        "the same id.",
        next=[{"method": "POST", "href": DATASETS_PATH, "body_schema": "DatasetCreateRequest"}],
    )


def price_edit(prices: str, edit: Mapping[str, Any]) -> dict[str, Any]:
    return {"label": f"{prices} prices", "change": "set", "prices": prices, "edit": dict(edit)}


@dataclass(frozen=True)
class StubDataset:
    """One dataset a `SearchStub` has. `made_by` are the route 5 bodies that store it."""

    part: Mapping[str, Any]
    definition: Mapping[str, Any]
    made_by: tuple[Mapping[str, Any], ...] = ()
    currencies: tuple[Mapping[str, Any], ...] = ()

    @property
    def id(self) -> str:
        return str(self.part["dataset"]["id"])

    @property
    def seed(self) -> dict[str, Any]:
        return {"dataset": {"id": self.id, "href": f"/v2/datasets/{self.id}"}}


def described_part(
    dataset_id: str, sentence: str, *, rows: int = 1, years: tuple[int, int] = (2010, 2024)
) -> dict[str, Any]:
    return {
        "index": 0,
        "status": "definite",
        "dataset": {"id": dataset_id, "href": f"{DATASETS_PATH}/{dataset_id}"},
        "sentence": sentence,
        "coverage": {"kind": "exact", "from": years[0], "to": years[1], "rows": rows},
        "members": {"count": 1, "exact": True},
        "names": [],
        "alternatives": [],
    }


def _edit_key(body: Mapping[str, Any]) -> str:
    return json.dumps(body, sort_keys=True)


def _option_page(items: list[dict[str, Any]]) -> httpx2.Response:
    page = {"items": items, "partial": False}
    check_body("OptionPage", page)
    return httpx2.Response(200, json=page)


def _problem_response(body: Mapping[str, Any]) -> httpx2.Response:
    """The contract requires `Retry-After` of a 429 and a 503."""
    status = int(body["status"])
    wait = {"retry-after": "1"} if status in (429, 503) else {}
    return httpx2.Response(
        status,
        json=dict(body),
        headers={"content-type": "application/problem+json", **wait},
    )


class SearchStub:
    """dfo-apis' `/v2` routes Studio calls, answering from `datasets`. It has no versions.

    An edit that no dataset is `made_by` is a 422 unless `edits` answers it. An import answers from
    `imports`, else from the recorded answer. `answer` replaces a describe by dataset id, and
    `refuse` answers every route about an id with a problem body. `malformed` says, by id, why the
    contract does not admit one of these. `peak` is the most describes at once.
    """

    def __init__(
        self,
        datasets: Iterable[StubDataset] = (),
        *,
        questions: Iterable[Mapping[str, Any]] = (),
        answer: Mapping[str, Mapping[str, Any]] | None = None,
        malformed: Mapping[str, str] | None = None,
        refuse: Mapping[str, Mapping[str, Any]] | None = None,
        delay_s: Mapping[str, float] | None = None,
        edits: Callable[[Mapping[str, Any]], StubDataset | Mapping[str, Any] | None] | None = None,
        imports: Mapping[str, StubDataset | Mapping[str, Any]] | None = None,
    ) -> None:
        self.datasets: dict[str, StubDataset] = {}
        self._edits = edits
        self._imports = dict(imports or {})
        self.imported: list[str] = []
        self.options: list[tuple[str, str | None]] = []
        self._made: dict[str, str] = {}
        for held in datasets:
            self.hold(held)
        self._questions = list(questions)
        self._answer = dict(answer or {})
        self._malformed = dict(malformed or {})
        self._refuse = dict(refuse or {})
        self._delay_s = dict(delay_s or {})
        self._held = 0
        self.peak = 0
        self.posted: list[tuple[str, dict[str, Any]]] = []
        self.read: list[str] = []
        self.spans: list[tuple[float, float]] = []

    def hold(self, dataset: StubDataset) -> None:
        self.datasets[dataset.id] = dataset
        self._made |= {_edit_key(edit): dataset.id for edit in dataset.made_by}

    def edited(self) -> list[dict[str, Any]]:
        return [body for path, body in self.posted if path == DATASETS_PATH]

    def described(self) -> list[str]:
        return [
            body["base"] for path, body in self.posted if path == ANSWER_PATH and "base" in body
        ]

    async def __call__(self, request: httpx2.Request) -> httpx2.Response:
        path = request.url.path
        if request.method == "GET":
            return self._read(path, request.url.params)
        assert request.method == "POST", request
        body = json.loads(request.content)
        self.posted.append((path, body))
        if path == ANSWER_PATH and "base" in body:
            return await self._describe(str(body["base"]))
        if path == ANSWER_PATH:
            return self._question()
        if path == IMPORT_PATH:
            assert request.headers.get("x-dfo-principal") == IMPORT_PRINCIPAL
            return self._import(body["import"])
        assert path == DATASETS_PATH, path
        return self._edit(body)

    def _read(self, path: str, params: httpx2.QueryParams) -> httpx2.Response:
        assert path.startswith(f"{DATASETS_PATH}/"), path
        dataset_id, _, below = path.removeprefix(f"{DATASETS_PATH}/").partition("/")
        if below == "options":
            return self._options(dataset_id, params.get("axis"), params.get("currency"))
        if below.startswith("versions/"):
            return _problem_response(
                problem(404, "version_unknown", "fix", f"The stub holds no version at {path}.")
            )
        assert not below, path
        return self._stored(dataset_id)

    def _import(self, definition: Mapping[str, Any]) -> httpx2.Response:
        try:
            old_id = v1_id(definition)
        except IdentityError as exc:
            return _problem_response(
                problem(400, "request_invalid", "fix", str(exc), pointer="/import")
            )
        self.imported.append(old_id)
        held = self._imports.get(old_id) or recorded_import(definition)
        if held is None:
            return _problem_response(
                problem(
                    422,
                    "placement_error",
                    "stop",
                    f"No import of {old_id} is recorded in {IMPORTS_PATH.name}.",
                )
            )
        if not isinstance(held, StubDataset):
            return _problem_response(held)
        status = 200 if held.id in self.datasets else 201
        self.hold(held)
        created = dataset_created(held.id, definition=dict(held.definition))
        return created if status == 201 else httpx2.Response(200, json=created.json())

    def _options(self, dataset_id: str, axis: str | None, currency: str | None) -> httpx2.Response:
        self.options.append((dataset_id, axis))
        if (refused := self._refused(dataset_id)) is not None:
            return refused
        currencies = self.datasets[dataset_id].currencies
        if axis == "currency":
            return _option_page([{"kind": "currency", **item} for item in currencies])
        if axis == "base_year":
            return self._base_years(dataset_id, currencies, currency)
        return _problem_response(
            problem(400, "request_invalid", "fix", "The stub lists axis=currency and base_year.")
        )

    @staticmethod
    def _base_years(
        dataset_id: str, currencies: Iterable[Mapping[str, Any]], currency: str | None
    ) -> httpx2.Response:
        held = next((item for item in currencies if item.get("id") == currency), None)
        if held is None:
            return _problem_response(
                problem(
                    400,
                    "request_invalid",
                    "fix",
                    f"This dataset does not convert to {currency}.",
                    parameter="currency",
                )
            )
        spans = (held.get("constant") or {}).get("base_years") or []
        years = [year for span in spans for year in range(span["from"], span["to"] + 1)]
        return _option_page(
            [
                {
                    "kind": "base_year",
                    "id": str(year),
                    "label": str(year),
                    "active": False,
                    "edits": [
                        {
                            "label": f"Constant {year} {held['label']}",
                            "change": "set",
                            "prices": "constant",
                            "edit": {
                                "base": dataset_id,
                                "set": {
                                    "unit": {
                                        "currency": currency,
                                        "prices": "constant",
                                        "base_year": year,
                                    }
                                },
                            },
                        }
                    ],
                }
                for year in years
            ]
        )

    def _marked(self, dataset_id: str, reply: httpx2.Response) -> httpx2.Response:
        why = self._malformed.get(dataset_id)
        return reply if why is None else off_contract(reply, reason=why)

    def _refused(self, dataset_id: str) -> httpx2.Response | None:
        if dataset_id in self._refuse:
            return self._marked(dataset_id, _problem_response(self._refuse[dataset_id]))
        if dataset_id not in self.datasets and dataset_id not in self._answer:
            return _problem_response(dataset_unknown(dataset_id))
        return None

    async def _describe(self, dataset_id: str) -> httpx2.Response:
        received = time.monotonic()
        self._held += 1
        self.peak = max(self.peak, self._held)
        try:
            await asyncio.sleep(self._delay_s.get(dataset_id, 0.0))
        finally:
            self._held -= 1
            self.spans.append((received, time.monotonic()))
        if (refused := self._refused(dataset_id)) is not None:
            return refused
        if dataset_id in self._answer:
            return self._marked(dataset_id, httpx2.Response(200, json=self._answer[dataset_id]))
        part = dict(self.datasets[dataset_id].part)
        described = search_answer(part, release=RELEASE, sentence=part["sentence"])
        return httpx2.Response(200, json=described)

    def _question(self) -> httpx2.Response:
        if not self._questions:
            return _problem_response(
                problem(500, "internal_error", "retry", "the stub holds no answer for a question")
            )
        return httpx2.Response(200, json=self._questions.pop(0))

    def _edit(self, body: Mapping[str, Any]) -> httpx2.Response:
        base = str(body.get("base"))
        if (refused := self._refused(base)) is not None:
            return refused
        made = self._made.get(_edit_key(body))
        minted = self._edits(body) if made is None and self._edits is not None else None
        if isinstance(minted, StubDataset):
            self.hold(minted)
            self._made[_edit_key(body)] = made = minted.id
        elif minted is not None:
            return _problem_response(minted)
        if made is None:
            return _problem_response(
                problem(
                    422,
                    "requested_option_unavailable",
                    "fix",
                    f"The dataset {base} does not offer this edit.",
                )
            )
        return dataset_created(made)

    def _stored(self, dataset_id: str) -> httpx2.Response:
        self.read.append(dataset_id)
        if dataset_id in self._refuse:
            return self._marked(dataset_id, _problem_response(self._refuse[dataset_id]))
        held = self.datasets.get(dataset_id)
        if held is None:
            return _problem_response(dataset_unknown(dataset_id))
        stored = dataset(
            dataset_id,
            sentence=held.part.get("sentence"),
            definition=dict(held.definition),
        )
        return httpx2.Response(200, json=stored)


@asynccontextmanager
async def serving_apis[Apis: Handler](search: Apis) -> AsyncGenerator[Apis]:
    """`search` as the process's dfo-apis client while the block runs, so the harness's reads of
    dfo-apis reach it.
    """
    set_record_lookup(
        LiveApisClient(
            base_url="http://apis.test",
            transport=StubTransport(search, apis="http://apis.test"),
            max_attempts=1,
            live_refresh_principal=IMPORT_PRINCIPAL,
        )
    )
    try:
        yield search
    finally:
        await reset_record_lookup()


@contextmanager
def search_api(search: SearchStub) -> Generator[None]:
    client_holder.set_client(
        UpstreamClient(
            settings=DataMcpSettings(),
            transport=StubTransport(search, apis=DataMcpSettings().dfo_apis_url),
        )
    )
    try:
        yield
    finally:
        client_holder.set_client(None)


class DataMcpDefinitions:
    """A `ToolSurface` that calls data-mcp's `resolve_definition` in process, with its middleware
    and argument checks. It opens no client session, so calls run side by side as the seed node
    makes them.
    """

    def __init__(
        self, *, served: Iterable[StubDataset] = (), search: SearchStub | None = None
    ) -> None:
        self.search = search or SearchStub(served)
        self._upstream = UpstreamClient(
            settings=DataMcpSettings(),
            transport=StubTransport(self.search, apis=DataMcpSettings().dfo_apis_url),
        )
        self._running = 0
        self.calls: list[dict[str, Any]] = []

    async def list_tools(self) -> list[ToolSchema]:
        return []

    @contextmanager
    def _installed(self) -> Generator[None]:
        if self._running == 0:
            client_holder.set_client(self._upstream)
        self._running += 1
        try:
            yield
        finally:
            self._running -= 1
            if self._running == 0:
                client_holder.set_client(None)

    async def call_tool(
        self,
        *,
        op: str,
        arguments: Mapping[str, object],
        on_progress: ProgressCallback | None = None,
    ) -> ToolCallResult:
        del on_progress
        assert op == "resolve_definition", op
        self.calls.append(dict(arguments))
        with self._installed():
            try:
                result = await data_mcp.call_tool(op, dict(arguments))
            except (ToolError, ValidationError) as exc:
                return ToolCallResult(is_error=True, text=str(exc))
        structured = result.structured_content
        return ToolCallResult(
            is_error=bool(result.is_error),
            structured_content=dict(structured) if isinstance(structured, Mapping) else None,
            text="\n".join(
                block.text for block in result.content if isinstance(block, TextContent)
            ),
            meta=dict(result.meta) if result.meta else None,
        )
