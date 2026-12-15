"""dfo-apis' `/v2` routes Studio calls, served from recorded answers and a test's datasets,
and data-mcp's `resolve_definition` called in process over them.

`harness.graph`'s `seed` node describes each seed's dataset through data-mcp's
`resolve_definition`, which posts route 4's `{"base": id}` (after route 5's edit, for an
edit), and reads the dataset's stored definition from route 6 through the process's
dfo-apis client (`harness.plan.search.dataset_definition.read_dataset_definition`).
`SearchStub` stands in for those routes: `POST /v2/search/resolve` with a question or a
base, `POST /v2/datasets` with an edit (`{base, options?, set?, clear?}`), a whole
(`{base, whole}`) or an import (`{import}`), `GET /v2/datasets/{id}`, and
`GET /v2/datasets/{id}/options?role=currency`. `DataMcpDefinitions` runs data-mcp's
tool over a stub, and `serving_apis` installs a stub as the process's dfo-apis client.

The answers are dfo-apis' own, recorded in its client scenarios and copied unchanged into
`recorded_v2/` (`recorded_answer`), or a test's datasets (`StubDataset`).
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncGenerator, Callable, Generator, Iterable, Mapping
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx2
from common.apis.client import LiveApisClient
from common.materialisation.records.record_lookup import reset_record_lookup, set_record_lookup
from data_mcp.definitions.writes import edited_spec_id
from data_mcp.server import mcp as data_mcp
from data_mcp.settings import Settings as DataMcpSettings
from data_mcp.upstream import holder as client_holder
from data_mcp.upstream.client import UpstreamClient
from fastmcp.exceptions import ToolError
from harness.pipeline.surface.tool_surface import ProgressCallback, ToolCallResult, ToolSchema
from mcp.types import TextContent
from pydantic import ValidationError

_RECORDED = Path(__file__).parent / "recorded_v2"

ANSWER_PATH = "/v2/search/resolve"
DATASETS_PATH = "/v2/datasets"

# The release every describe the stub answers is stamped with.
RELEASE = "b" * 64


def recorded_answer(name: str) -> dict[str, Any]:
    """The route 4 answer recorded as `recorded_v2/<name>.json`, as dfo-apis served it."""
    return json.loads((_RECORDED / f"{name}.json").read_text())


def recorded_part(name: str, dataset_id: str) -> dict[str, Any]:
    """The part of the recorded answer `name` (`recorded_answer`) naming `dataset_id`."""
    return next(
        part
        for part in recorded_answer(name)["parts"]
        if (part.get("dataset") or {}).get("id") == dataset_id
    )


def problem(status: int, code: str, action: str, detail: str, **members: Any) -> dict[str, Any]:
    """A `/v2` problem body, as the contract's routes refuse with."""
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
    """Route 4, 5 and 6's 404 for an id dfo-apis holds no dataset under."""
    return problem(
        404,
        "dataset_unknown",
        "fix",
        f"No stored definition has the id {dataset_id}. Store the definition again to get "
        "the same id.",
        next=[{"method": "POST", "href": DATASETS_PATH}],
    )


@dataclass(frozen=True)
class StubDataset:
    """One dataset a `SearchStub` holds: the part route 4 describes it with, the definition
    route 6 stores for it, the route 5 bodies that store it (`made_by`), each as
    posted, and the currencies route 7 lists for it (`currencies`, each a `role=currency`
    option item as the contract states it)."""

    part: Mapping[str, Any]
    definition: Mapping[str, Any]
    made_by: tuple[Mapping[str, Any], ...] = ()
    currencies: tuple[Mapping[str, Any], ...] = ()

    @property
    def id(self) -> str:
        return str(self.part["dataset"]["id"])

    @property
    def seed(self) -> dict[str, Any]:
        """The seed a browser hands this dataset over with, before its operations: its id."""
        return {"dataset_id": self.id}


def described_part(
    dataset_id: str, sentence: str, *, rows: int = 1, years: tuple[int, int] = (2010, 2024)
) -> dict[str, Any]:
    """A `definite` route 4 part describing `dataset_id` with `sentence`, over `years`."""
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


def _problem_response(body: Mapping[str, Any]) -> httpx2.Response:
    return httpx2.Response(
        int(body["status"]),
        json=dict(body),
        headers={"content-type": "application/problem+json"},
    )


class SearchStub:
    """dfo-apis' `/v2` routes Studio calls, answering from `datasets`.

    `POST /v2/search/resolve` with `{"base": id}` answers one `definite` part describing
    the dataset (`StubDataset.part`), stamped `RELEASE`; with a question, the next of
    `questions`, in order. `POST /v2/datasets` answers an edit or a whole that one of
    `datasets` is made by with that dataset's id, 201, and any other edit of a held base
    with the 422 `requested_option_unavailable`, unless `edits` answers it: with a dataset,
    which the stub then holds as made by that edit, or with a problem body, which refuses
    the edit at its `status`. `POST /v2/datasets` with `{"import": definition}` answers
    the dataset `imports` holds under the version 1 spec_id `definition` hashes to, 200,
    which the stub then holds, or refuses it with the problem body `imports` holds there
    (such as a 422 `no_family`), or with a 422 `placement_error` where it holds neither.
    `GET /v2/datasets/{id}` answers the dataset with its `definition`, and
    `GET /v2/datasets/{id}/options?role=currency` its `currencies`, every one on one
    page, and `role=base_year&currency=` one item per year of that currency's constant
    `base_years`, each with the edit `{base, set: {unit}}` stating it; another role, or a
    currency it does not list, answers 400 `request_invalid`. An id the stub holds no dataset
    under is refused with the contract's 404 `dataset_unknown` on every route.

    `answer` replaces the describe of a dataset id with a whole answer, and `refuse`
    answers every route asked about that id (a describe, an edit of it as base, a read)
    with the problem body given, at its `status`. `delay_s` holds each describe of an id
    for that long. `posted` records each POST as `(path, body)`, `read` each id route 6
    was asked for, `spans` when each describe was received and answered
    (`time.monotonic`), and `peak` the most describes held at once. `imported` records
    the version 1 spec_id of each import posted, and `options` each id route 7 was asked
    about, with its role.
    """

    def __init__(
        self,
        datasets: Iterable[StubDataset] = (),
        *,
        questions: Iterable[Mapping[str, Any]] = (),
        answer: Mapping[str, Mapping[str, Any]] | None = None,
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
        for dataset in datasets:
            self.hold(dataset)
        self._questions = list(questions)
        self._answer = dict(answer or {})
        self._refuse = dict(refuse or {})
        self._delay_s = dict(delay_s or {})
        self._held = 0
        self.peak = 0
        self.posted: list[tuple[str, dict[str, Any]]] = []
        self.read: list[str] = []
        self.spans: list[tuple[float, float]] = []

    def hold(self, dataset: StubDataset) -> None:
        """Hold `dataset` beside the stub's others, made by its `made_by` bodies."""
        self.datasets[dataset.id] = dataset
        self._made |= {_edit_key(edit): dataset.id for edit in dataset.made_by}

    def edited(self) -> list[dict[str, Any]]:
        """Each route 5 body posted, in order."""
        return [body for path, body in self.posted if path == DATASETS_PATH]

    def described(self) -> list[str]:
        """The id each `{"base": id}` describe asked for, in order."""
        return [
            body["base"] for path, body in self.posted if path == ANSWER_PATH and "base" in body
        ]

    async def __call__(self, request: httpx2.Request) -> httpx2.Response:
        path = request.url.path
        if request.method == "GET" and path.endswith("/options"):
            dataset_id = path.removeprefix(f"{DATASETS_PATH}/").removesuffix("/options")
            params = request.url.params
            return self._options(dataset_id, params.get("role"), params.get("currency"))
        if request.method == "GET" and path.startswith(f"{DATASETS_PATH}/"):
            return self._stored(path.removeprefix(f"{DATASETS_PATH}/"))
        assert request.method == "POST", request
        body = json.loads(request.content)
        self.posted.append((path, body))
        if path == ANSWER_PATH and "base" in body:
            return await self._describe(str(body["base"]))
        if path == ANSWER_PATH:
            return self._question()
        assert path == DATASETS_PATH, path
        if set(body) == {"import"}:
            return self._import(body["import"])
        return self._edit(body)

    def _import(self, definition: Mapping[str, Any]) -> httpx2.Response:
        old_id = edited_spec_id(definition)
        self.imported.append(old_id)
        held = self._imports.get(old_id)
        if held is None:
            return _problem_response(
                problem(422, "placement_error", "stop", f"The importer holds {old_id}.")
            )
        if not isinstance(held, StubDataset):
            return _problem_response(held)
        self.hold(held)
        return httpx2.Response(
            200, json={"id": held.id, "kind": "base", "definition": dict(held.definition)}
        )

    def _options(self, dataset_id: str, role: str | None, currency: str | None) -> httpx2.Response:
        self.options.append((dataset_id, role))
        if (refused := self._refused(dataset_id)) is not None:
            return refused
        currencies = self.datasets[dataset_id].currencies
        if role == "currency":
            return httpx2.Response(200, json={"items": [dict(item) for item in currencies]})
        if role == "base_year":
            return self._base_years(dataset_id, currencies, currency)
        return _problem_response(
            problem(400, "request_invalid", "fix", "The stub lists role=currency and base_year.")
        )

    @staticmethod
    def _base_years(
        dataset_id: str, currencies: Iterable[Mapping[str, Any]], currency: str | None
    ) -> httpx2.Response:
        """Route 7's `role=base_year` items for `currency`: one per year of its constant
        `base_years`, each with the edit stating constant prices at that year."""
        held = next((item for item in currencies if item.get("id") == currency), None)
        if held is None:
            return _problem_response(
                problem(
                    400,
                    "request_invalid",
                    "fix",
                    f"This dataset does not convert to {currency}.",
                    pointer="/currency",
                )
            )
        years = (held.get("constant") or {}).get("base_years") or {}
        span = range(years["from"], years["to"] + 1) if years else range(0)
        return httpx2.Response(
            200,
            json={
                "items": [
                    {
                        "id": str(year),
                        "label": str(year),
                        "active": False,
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
                    for year in span
                ]
            },
        )

    def _refused(self, dataset_id: str) -> httpx2.Response | None:
        if dataset_id in self._refuse:
            return _problem_response(self._refuse[dataset_id])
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
            return httpx2.Response(200, json=self._answer[dataset_id])
        part = dict(self.datasets[dataset_id].part)
        return httpx2.Response(
            200,
            json={
                "status": "definite",
                "release": RELEASE,
                "sentence": part.get("sentence"),
                "parts": [part],
            },
        )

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
        return httpx2.Response(201, json={"id": made, "kind": "base"})

    def _stored(self, dataset_id: str) -> httpx2.Response:
        self.read.append(dataset_id)
        if dataset_id in self._refuse:
            return _problem_response(self._refuse[dataset_id])
        dataset = self.datasets.get(dataset_id)
        if dataset is None:
            return _problem_response(dataset_unknown(dataset_id))
        return httpx2.Response(
            200,
            json={
                "id": dataset_id,
                "kind": "base",
                "sentence": dataset.part.get("sentence"),
                "definition": dict(dataset.definition),
            },
        )


@asynccontextmanager
async def serving_apis(search: SearchStub) -> AsyncGenerator[SearchStub]:
    """`search` as the process's dfo-apis client
    (`common.materialisation.records.record_lookup.record_lookup_client`) while the block
    runs, so the harness's own reads of dfo-apis, route 6 among them, reach it."""
    set_record_lookup(
        LiveApisClient(
            base_url="http://apis.test", transport=httpx2.MockTransport(search), max_attempts=1
        )
    )
    try:
        yield search
    finally:
        await reset_record_lookup()


@contextmanager
def search_api(search: SearchStub) -> Generator[None]:
    """`search` as the dfo-apis data-mcp's tools post to while the block runs.

    For a test that reaches data-mcp's `resolve_definition` through a surface
    of its own; `DataMcpDefinitions` installs its own.
    """
    client_holder.set_client(
        UpstreamClient(settings=DataMcpSettings(), transport=httpx2.MockTransport(search))
    )
    try:
        yield
    finally:
        client_holder.set_client(None)


class DataMcpDefinitions:
    """A `ToolSurface` that calls data-mcp's `resolve_definition` in process.

    Each call runs the tool through data-mcp's server object, with its
    middleware and argument checks and without a client session, so calls
    run side by side as the seed node makes them. `search` answers the
    upstream dfo-apis routes, a `SearchStub` over `served` when not given.
    The upstream client is installed while any call runs, and the process
    holds none once the last one ends. `calls` records each call's arguments.
    """

    def __init__(
        self, *, served: Iterable[StubDataset] = (), search: SearchStub | None = None
    ) -> None:
        self.search = search or SearchStub(served)
        self._upstream = UpstreamClient(
            settings=DataMcpSettings(), transport=httpx2.MockTransport(self.search)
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
