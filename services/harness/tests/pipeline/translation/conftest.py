"""Fixtures for the translator suite: a canned data server and a draft plan.

`data_server` is a `FastMCP` named `data-mcp` whose `search` answers by the
`variable` it is asked about -- the requirement's own `measure`, since
`discover_source` never takes one as an argument any more -- so a test states
which answer it wants by the measure the requirement it discovers on carries.
It answers as data-mcp does, with dfo-apis' route 4 answer under
`SEARCH_ANSWER_META_KEY` (`answered`). Its definite part names Kenya alone, exactly
as wide as the shared `requirement`, since the compiler refuses a source resolving an
entity the requirement never named. A phrase in `WARNING_PHRASES` adds that warning to
whatever the answer is, so a test can have an answer arrive with a dropped
role or an advisory note. It is served over `fastmcp.Client`'s in-memory
transport, so the discovery tools are exercised through the MCP protocol.
`get_data` is there to show no translator tool wraps it.

The agent tests compile against the real tool schemas, read once from the real
in-memory servers, with canned answers for the calls a test makes.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import pytest
from analysis_mcp.server import mcp as analysis_mcp
from common.mcp.meta_keys import SEARCH_ANSWER_META_KEY
from data_mcp.search.answer_route import structured_answer
from data_mcp.server import mcp as data_mcp
from fastmcp import FastMCP
from fastmcp.tools import ToolResult
from harness.agents.host.surface import child_executor
from harness.agents.planner.call import Step
from harness.pipeline.surface.parent import ParentSurface
from harness.pipeline.surface.tool_surface import ToolSchema
from harness.plan.model.decisions import Decision, PlanStatus
from harness.plan.model.plan import Plan
from harness.plan.model.requirements import EvidenceRequirement
from harness.plan.search.answer import spec_block_view
from harness.plan.state.plan_slots import PLAN_STATE_KEY
from testkit import identity_v2
from testkit.harness.data_mcp_definitions import SearchStub, StubDataset, serving_apis

from ...support.pipeline.described_nodes import stat_var_node

SPEC_KENYA = "spec_" + "a" * 32
SPEC_OTHER = "spec_" + "b" * 32
SPEC_THIRD = "spec_" + "c" * 32

# A phrase in the variable asked about, and the warning `search` attaches to
# its answer when it sees one. The first two are the codes under which part
# of the ask was dropped; the third is advisory.
WARNING_PHRASES: dict[str, str] = {
    "dropped role": "role_text_not_recognised",
    "dropped time": "time_text_not_parsed",
    "undeclared default": "default_not_declared",
}


def answer_part(
    spec_id: str,
    sentence: str,
    *,
    years: tuple[int, int] = (2010, 2024),
    source: tuple[str, str] | None = None,
    places: Sequence[tuple[str, str]] = (("Kenya", "country/KEN"),),
    members: Mapping[str, Any] | None = None,
    coverage: Mapping[str, Any] | None = None,
    names: Sequence[Mapping[str, Any]] = (),
    entity_axes: Sequence[Mapping[str, Any]] = (),
    status: str = "definite",
) -> dict[str, Any]:
    """The route 4 part describing the dataset `spec_id` with `sentence`, served over
    `years` (an `exact` coverage, unless `coverage` states another) for `places` (each a
    label and its node; Kenya by default) in US dollars, counting `members` (one StatVar,
    served, by default), and published by `source` (its node and label) where given.
    `names` follow the part's own, and `entity_axes` states the member count of each
    entity axis the part leaves open."""
    names_of_part: list[dict[str, Any]] = [
        {"about": "where:", "kind": "recipient", "label": label, "node": node, "origin": "asked"}
        for label, node in places
    ]
    names_of_part.append(
        {
            "about": "unit:",
            "kind": "unit",
            "label": "US dollars",
            "node": "usd",
            "origin": "assumed",
        }
    )
    names_of_part.extend(dict(name) for name in names)
    if source is not None:
        node, label = source
        names_of_part.append(
            {"about": "source:", "kind": "source", "label": label, "node": node, "origin": "served"}
        )
    part: dict[str, Any] = {
        "index": 0,
        "status": status,
        "dataset": {"id": spec_id, "href": f"/v2/datasets/{spec_id}"},
        "sentence": sentence,
        "coverage": dict(
            coverage or {"kind": "exact", "from": years[0], "to": years[1], "rows": 15}
        ),
        "members": dict(members or {"count": 1, "exact": True, "served": 1}),
        "names": names_of_part,
        "alternatives": [],
        "warnings": [],
    }
    if entity_axes:
        part["entity_axes"] = [dict(axis) for axis in entity_axes]
    return part


def held_block(
    spec_id: str,
    sentence: str,
    *,
    years: tuple[int, int] = (2010, 2024),
    source: tuple[str, str] | None = None,
    places: Sequence[tuple[str, str]] = (("Kenya", "country/KEN"),),
    members: Mapping[str, Any] | None = None,
    coverage: Mapping[str, Any] | None = None,
    names: Sequence[Mapping[str, Any]] = (),
    entity_axes: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """The spec block the harness holds for `answer_part`'s part (`spec_block_view`)."""
    part = answer_part(
        spec_id,
        sentence,
        years=years,
        source=source,
        places=places,
        members=members,
        coverage=coverage,
        names=names,
        entity_axes=entity_axes,
    )
    return spec_block_view(part)


# The reason the canned search refuses each `source_code` with: IDS files one
# StatVar under both `DT.NFL` codes, and no dataset holds the third.
CODE_REFUSALS = {
    "DT.NFL.MIDA.CD": "source_code_shares_variable",
    "DT.NFL.IMFC.CD": "source_code_shares_variable",
    "DT.NFL.NONE.CD": "source_code_not_held",
}


# The measures the canned search answers without reading, or giving, all the data: each
# one's refusal code and warnings. Its detail says there is none.
NOT_READ_IN_FULL: dict[str, tuple[str, tuple[str, ...]]] = {
    "slow ask": ("timed_out", ()),
    "unread ask": ("no_observations", ("un_system_unavailable",)),
    "withheld ask": ("no_observations", ("withheld_by_registry",)),
}


def answer(part: dict[str, Any], warnings: Sequence[dict[str, str]] = ()) -> dict[str, Any]:
    """A single-part route 4 answer: `part`, with `warnings` as its own."""
    return {
        "status": part["status"],
        "release": "b" * 64,
        "parts": [{**part, "warnings": [*part.get("warnings", []), *warnings]}],
    }


def _refused_part(status: str, code: str, detail: str | None = None) -> dict[str, Any]:
    """A route 4 part of `status` refusing with `code`, naming no dataset."""
    refusal: dict[str, Any] = {"code": code}
    if detail is not None:
        refusal["detail"] = detail
    return {"index": 0, "status": status, "names": [], "alternatives": [], "refusal": refusal}


def _warnings_for(variable: str) -> list[dict[str, str]]:
    """The part warnings the phrases in `variable` ask for."""
    return [
        {"code": code, "severity": "warning", "detail": f"{phrase} in {variable!r}"}
        for phrase, code in WARNING_PHRASES.items()
        if phrase in variable
    ]


def answered(variable: str, part: dict[str, Any]) -> dict[str, Any]:  # noqa: PLR0911 -- one answer per ask
    """The route 4 answer `data_server` gives for an ask about `variable`."""
    warnings = _warnings_for(variable)
    if (code_refusal := CODE_REFUSALS.get(str(part.get("source_code")))) is not None:
        return answer(_refused_part("no_data", code_refusal), warnings)
    if (unread := NOT_READ_IN_FULL.get(variable)) is not None:
        code, codes = unread
        stated = [{"code": c, "severity": "warn", "detail": c} for c in codes]
        return answer(_refused_part("no_data", code, "none has data at Kenya"), stated)
    if variable == "garbage":
        return answer(_refused_part("partial", "unknown"), warnings)
    if "unsupported" in variable:
        return answer(
            _refused_part("unsupported", "request_unsupported", "cannot serve this ask"), warnings
        )
    if "unicorn" in variable:
        # A `no_data` answer for a reason a rewording cannot fix: the entity itself
        # never resolved, so no nearest series is offered either.
        return answer(_refused_part("no_data", "entity_not_resolved"), warnings)
    if "nearly" in variable:
        # No data at the resolved entity, but a real series nearby: the one place a
        # `no_data` answer names a dataset, for the referral to carry as its nearest
        # series.
        nearest = {
            "relation": "nearest",
            "label": "total debt service paid by Kenya",
            "dataset": {"id": SPEC_OTHER, "href": f"/v2/datasets/{SPEC_OTHER}"},
        }
        refused = _refused_part("no_data", "no_observations")
        return answer({**refused, "alternatives": [nearest]}, warnings)
    if variable.startswith("aid"):
        candidates = [
            {
                "dataset": {"id": spec_id, "href": f"/v2/datasets/{spec_id}"},
                "sentence": sentence,
            }
            for spec_id, sentence in ((SPEC_OTHER, "aid from France"), (SPEC_THIRD, "aid to Togo"))
        ]
        return answer(
            {"index": 0, "status": "candidates", "names": [], "candidates": candidates},
            warnings,
        )
    return answer(answer_part(SPEC_KENYA, "debt service paid by Kenya"), warnings)


# The definition dfo-apis stores for each dataset `data_server` answers with, which
# discovery reads from route 6 (`harness.plan.search.dataset_definition`): a debt service
# series over Kenya, 2010 to 2024.
DEFINITION: dict[str, Any] = identity_v2.made(
    family="provenance/WorldBankIDS@FinancialFlow|amount|measuredValue|Nominal|",
    roles={"recipient": ["country/KEN"]},
    shape={"measure": "amount", "population_type": "DebtService"},
    window={"kind": "range", "from": 2010, "to": 2024},
)


@pytest.fixture(autouse=True)
async def stored_definitions() -> AsyncIterator[SearchStub]:
    """dfo-apis' routes serving `DEFINITION` for every dataset `data_server` answers
    with, as the process's dfo-apis client while the test runs (`serving_apis`)."""
    held = [
        StubDataset(part=answer_part(spec_id, "debt service paid by Kenya"), definition=DEFINITION)
        for spec_id in (SPEC_KENYA, SPEC_OTHER, SPEC_THIRD)
    ]
    async with serving_apis(SearchStub(held)) as stub:
        yield stub


@pytest.fixture
def search_calls() -> list[dict[str, Any]]:
    """Every argument set `data_server`'s `search` received, in order."""
    return []


@pytest.fixture
def data_server(search_calls: list[dict[str, Any]]) -> FastMCP:
    """A `data-mcp` stand-in whose `search` answers by the variable asked about."""
    server = FastMCP(name="data-mcp")

    @server.tool(name="search")
    async def search(parts: list[dict[str, Any]]) -> ToolResult:
        """Find what data exists for the ask."""
        search_calls.append({"parts": parts})
        (part,) = parts
        variable = str(part["variable"])
        if variable == "refuse":
            return ToolResult(
                content="refused",
                structured_content={"code": "request_invalid", "retry_mode": "correct_and_retry"},
                is_error=True,
            )
        answered_with = answered(variable, part)
        return ToolResult(
            content=f"digest for {variable}",
            structured_content=structured_answer(answered_with),
            meta={SEARCH_ANSWER_META_KEY: answered_with},
        )

    @server.tool(name="describe")
    async def describe(ids: list[str]) -> ToolResult:
        """Describe graph identifiers; refuses every id "refuse" among them, naming it in `fix`.

        Mirrors `data_mcp.describe.tool.describe`'s own shape for a mixed
        batch: any "refuse" id in the call makes the whole `ToolResult`
        `is_error=True`, with `fix.dcids` naming every such id -- not only
        the ones actually held are described in a retry-usable form.
        """
        unheld = [dcid for dcid in ids if dcid == "refuse"]
        if unheld:
            return ToolResult(
                content="refused",
                structured_content={
                    "code": "node_not_held",
                    "retry_mode": "correct_and_retry",
                    "fix": {"dcids": unheld},
                },
                is_error=True,
            )
        nodes = [
            stat_var_node(dcid, label=dcid, description="d", roles=("recipient",)) for dcid in ids
        ]
        return ToolResult(content="nodes", structured_content={"nodes": nodes})

    @server.tool(name="get_data")
    async def get_data(spec_id: str, scope: dict[str, Any] | None = None) -> str:
        """Retrieve observations. Only a rolling workflow's newest-year read reaches this
        (`harness.pipeline.execution.entry.read_anchors`), and no plan of this suite rolls."""
        return "observations"

    return server


@pytest.fixture
def surface(data_server: FastMCP) -> ParentSurface:
    """The canned data server, reached over the MCP protocol in-process."""
    return ParentSurface(servers=(data_server,), executor=child_executor)


@pytest.fixture
async def real_schemas() -> list[ToolSchema]:
    """The real servers' tool schemas, which the capability table is pinned to."""
    return await ParentSurface(
        servers=(data_mcp, analysis_mcp), executor=child_executor
    ).list_tools()


@pytest.fixture
def draft(
    decision: Callable[..., Decision],
    requirements: tuple[EvidenceRequirement, ...],
) -> Callable[..., Plan]:
    """Return a factory for a draft plan with one decision and the `requirements` pair.

    `requirements` is the shared, minimal, valid pair: a dataset requirement
    and the aggregate that reads it. A test wanting different requirements
    passes its own `evidence_requirements`, built from the `requirement` and
    `derived_requirement` factories.
    """

    def _draft(**overrides: Any) -> Plan:
        fields: dict[str, Any] = {
            "question": "How much does Kenya pay to service its debt each year?",
            "decisions": [decision()],
            "evidence_requirements": list(requirements),
            "status": PlanStatus.DRAFT,
        }
        return Plan(**(fields | overrides))

    return _draft


@dataclass
class FakeCall:
    """A minimal `harness.agents.planner.call.PlannerCall`: the translator reads only `state`."""

    state: dict[str, str]
    call_id: str | None = None

    def steps(self) -> Sequence[Step]:
        return ()

    def records_read(self) -> int:
        return 0


class FakeToolContext:
    """A session state holder: only `.state` is read."""

    def __init__(self) -> None:
        self.state: dict[str, str] = {}


@pytest.fixture
def empty_context() -> FakeToolContext:
    """A tool context holding no plan."""
    return FakeToolContext()


@pytest.fixture
def context_holding() -> Callable[[Plan], FakeToolContext]:
    """Return a factory for a tool context holding `plan` in session state."""

    def _holding(plan: Plan) -> FakeToolContext:
        context = FakeToolContext()
        context.state[PLAN_STATE_KEY] = plan.model_dump_json()
        return context

    return _holding
