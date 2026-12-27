"""Coverage that exercises the rollback readers."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from typing import Any, cast

import httpx2
import pytest
from analysis_mcp.frames.seed import seed_fixture_store
from analysis_mcp.runner.legacy.tree import root_node
from common.apis.client import LiveApisClient
from common.apis.move_facts import MoveFacts
from common.materialisation.frame_name import frame_ref_for
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.mint_record import MintRecord
from common.materialisation.records.record_lookup import FrameNotNamed, set_record_lookup
from common.materialisation.records.record_verdict import (
    RecordVerdict,
    Verdict,
    verdict_of,
)
from common.materialisation.stores.holder import frame_mint_record
from common.materialisation.stores.holder import get_store as get_frame_store
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.mcp.meta_keys import STEPS_META_KEY
from common.moves.rules import FrameFacts, moves_meta
from data_mcp.upstream import holder as client_holder
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
from harness.public_mcp.catalogue import Catalogue
from harness.public_mcp.ops.executor import OpResult, verb_handler
from harness.public_mcp.server.parent import _RecordReads
from harness.public_mcp.tools.steps import macros
from harness.public_mcp.tools.steps.macros import macro_handlers, stated_facts
from harness.public_mcp.tools.steps.run import FrameNotHeld, run_steps
from harness.server import create_app
from harness.settings import Settings
from mcp.types import TextContent
from testkit.stub_transport import StubTransport
from testkit.v2_contract import problem_response

from ...support.public_mcp.public_mcp_macros import (
    DIGEST,
    ETH,
    PROVIDER,
    RENDERING,
    RecordingExecutor,
    apis_path,
    ops_frame,
    rendering_record,
    snapshot_body,
    snapshot_entry,
    stated_move_facts,
)
from ...support.public_mcp.public_mcp_server import (  # noqa: F401  # the autouse fixture
    COMBINED,
    serve_recorded_release,
)
from .test_macros import (
    SHARE,
    WHOLE,
    _share_executor,
)
from .test_macros import (
    catalogue as catalogue,  # noqa: PLC0414 -- register the shared pytest fixture
)

TOKEN = "test-token"


_LOGGER = logging.getLogger(__name__)


class _Snapshot:
    """dfo-apis' snapshot route, answering every pair with `payload`."""

    def __init__(self, payload: Mapping[str, Any]) -> None:
        self.payload = payload
        self.paths: list[str] = []

    async def request(self, method: str, path: str, **_: Any) -> Any:
        self.paths.append(path)
        payload = self.payload

        class _Response:
            def json(self) -> Mapping[str, Any]:
                return payload

        return _Response()

    async def aclose(self) -> None:
        pass


@pytest.fixture
def snapshot() -> Any:
    def install(payload: Mapping[str, Any]) -> _Snapshot:
        fake = _Snapshot(payload)
        # A stand-in for the snapshot route alone, not a whole UpstreamClient.
        client_holder.set_client(fake)  # ty: ignore[invalid-argument-type]
        return fake

    yield install
    client_holder.set_client(None)


OTHER_DIGEST = "sha256:" + "e" * 64


_CUT = stated_move_facts(roles=((PROVIDER, 4),))


def _derived(move_facts: MoveFacts | None) -> dict[str, Any]:
    return {
        "spec_id": WHOLE["spec_id"],
        "content_version": WHOLE["content_version"],
        "recipe": None,
        "roots": [],
        "anchor": None,
        "left_out": None,
        "left_out_complete": None,
        "move_facts": None if move_facts is None else move_facts.model_dump(mode="json"),
    }


@pytest.mark.parametrize("stated", [stated_move_facts(), None], ids=["stated", "null"])
async def test_stated_facts_of_a_derived_frame_read_its_derived_manifest(
    apis: Any, stated: MoveFacts | None
) -> None:
    requested = apis({apis_path(WHOLE, derived=True): _derived(stated)})

    assert await stated_facts(WHOLE) == stated
    assert requested == [apis_path(WHOLE, derived=True)]


_NO_RECORD = "no record"


@pytest.mark.parametrize(
    ("digest", "body", "expected"),
    [
        pytest.param(
            _NO_RECORD,
            snapshot_body([snapshot_entry(DIGEST, stated_move_facts())], stated_move_facts()),
            FrameNotHeld(),
            id="no-record",
        ),
        pytest.param(
            None,
            snapshot_body([snapshot_entry(DIGEST, stated_move_facts())], stated_move_facts()),
            None,
            id="record-names-no-file",
        ),
        pytest.param(
            DIGEST,
            snapshot_body([snapshot_entry(OTHER_DIGEST, stated_move_facts())], stated_move_facts()),
            None,
            id="file-unlisted-though-the-version-states-facts",
        ),
        pytest.param(
            DIGEST,
            snapshot_body(
                [snapshot_entry(OTHER_DIGEST, stated_move_facts()), snapshot_entry(DIGEST, None)],
                stated_move_facts(),
            ),
            None,
            id="file-listed-with-no-facts",
        ),
        pytest.param(
            DIGEST,
            snapshot_body(
                [snapshot_entry(OTHER_DIGEST, stated_move_facts()), snapshot_entry(DIGEST, _CUT)],
                stated_move_facts(),
            ),
            _CUT,
            id="the-records-file-though-another-differs",
        ),
    ],
)
async def test_stated_facts_of_a_spec_frame_read_only_the_file_its_mint_record_names(
    apis: Any,
    records: InMemoryMaterialisationStore,
    digest: str | None,
    body: dict[str, Any],
    expected: MoveFacts | FrameNotHeld | None,
) -> None:
    """A frame `get_data` fetched with columns is held under a pair apis never stored;
    its mint record names the dataset version and the file whose facts apply. With a
    record naming no file no snapshot is read, and the version's own `move_facts` are
    read in no case. With no record the pair is read as given, as a verb sends it, and
    apis, which never stored it, does not hold it."""
    if digest != _NO_RECORD:
        await records.put_mint_record(rendering_record(RENDERING, digest))
    requested = apis({apis_path(ETH): body})

    assert await stated_facts(RENDERING) == expected
    assert requested == (
        [apis_path(ETH)]
        if digest == DIGEST
        else [apis_path(RENDERING)]
        if digest == _NO_RECORD
        else []
    )


@pytest.mark.usefixtures("records")
@pytest.mark.parametrize("held", [True, False], ids=["held-unnamed", "neither-held-nor-named"])
async def test_a_spec_frame_nothing_names_is_not_held_only_where_dfo_apis_lacks_its_pair(
    apis: Any, held: bool
) -> None:
    """With no mint record and no record dfo-apis names, every verb sends the pair as
    given (`analysis_mcp.runner.legacy.tree.root_node`), and dfo-apis reads it or refuses it as
    not held. The facts read asks dfo-apis the same question at the same pair: a pair it
    holds has no facts to offer, so a macro names the verb to call directly, and a pair
    it lacks is not held."""
    body = snapshot_body([snapshot_entry(DIGEST, stated_move_facts())], stated_move_facts())
    requested = apis({apis_path(RENDERING): body} if held else {})

    assert await stated_facts(RENDERING) == (None if held else FrameNotHeld())
    assert requested == [apis_path(RENDERING)]


async def test_a_spec_frame_without_its_mint_record_goes_to_apis_under_a_pair_it_never_stored(
    records: InMemoryMaterialisationStore,
) -> None:
    """A public `get_data` frame is held under a pair of its own: the enrichment columns
    it names give its `content_version`. Every verb sends it to apis as the dataset pair
    its mint record names (`holder.frame_mint_record`, `analysis_mcp.runner.legacy.tree.root_node`), so without
    the record no verb can send apis a pair it holds, and `stated_facts` has no facts
    for a macro to offer."""
    rendering = frame_ref_for(
        spec_id=ETH["spec_id"], content_version=ETH["content_version"], columns=(PROVIDER,)
    ).model_dump()
    assert rendering != ETH

    root = await root_node(FrameRef.model_validate(rendering))
    assert isinstance(root, tuple)
    unrecorded = await frame_mint_record(
        rendering["spec_id"], rendering["content_version"], logger=_LOGGER
    )
    await records.put_mint_record(rendering_record(rendering, DIGEST))
    held = await frame_mint_record(
        rendering["spec_id"], rendering["content_version"], logger=_LOGGER
    )

    assert unrecorded == FrameNotNamed()
    assert root[1] == tuple(rendering.values())
    assert isinstance(held, MintRecord)
    assert held.dataset == FrameRef(**ETH)
    assert await stated_facts(rendering) is None


@pytest.mark.parametrize(
    ("stated", "state"),
    [
        pytest.param(stated_move_facts(), "ok", id="stated"),
        pytest.param(None, "refused", id="none"),
    ],
)
async def test_filter_then_total_by_reads_the_filter_steps_facts_and_no_snapshot(
    snapshot: Any, catalogue: Catalogue, stated: MoveFacts | None, state: str
) -> None:
    """A frame an earlier step produced has the facts that step stated, none included:
    `total_by` reads them and asks dfo-apis for nothing."""
    filtered = ops_frame(5)
    kept = OpResult(
        op="filter",
        content=[TextContent(type="text", text="filter digest")],
        frame_ref=filtered,
        meta=moves_meta(
            FrameFacts(frame_ref=FrameRef.model_validate(filtered), rows=4, move_facts=stated)
        ),
        expansion=("filter",),
    )
    executor = RecordingExecutor({"filter": kept})
    fake = snapshot({})
    plan = {
        "steps": [
            {"id": "f", "op": "filter", "args": {"frame_ref": ETH, "predicates": []}},
            {"id": "t", "op": "total_by", "args": {"frame_ref": "f"}},
        ]
    }
    result = await run_steps(
        plan,
        catalogue=catalogue,
        handlers={"filter": verb_handler("filter"), **macro_handlers(facts_of=stated_facts)},
        executor=executor,
    )

    steps = (result.meta or {})[STEPS_META_KEY]
    assert [(s["id"], s["state"]) for s in steps] == [("f", "ok"), ("t", state)]
    sums = [{"frame_ref": filtered, "aggregation": "sum", "group_by": ["time_period"]}]
    assert executor.sent("aggregate") == (sums if stated is not None else [])
    if stated is None:
        assert steps[1]["code"] == "facts_unavailable"
    assert fake.paths == []


async def test_total_by_over_a_derived_frame_whose_manifest_states_none_refuses_facts_unavailable(
    apis: Any,
) -> None:
    """A derived frame no stored analysis answer states facts for has none, and the
    refusal names the verb to call directly."""
    requested = apis({apis_path(WHOLE, derived=True): _derived(None)})
    executor = RecordingExecutor()
    handler = macro_handlers(facts_of=stated_facts)["total_by"]

    result = await handler({"frame_ref": WHOLE}, executor)

    assert result.code == "facts_unavailable"
    assert (result.refusal or {})["fix"]["verb"] == "aggregate"
    assert executor.calls == []
    assert requested == [apis_path(WHOLE, derived=True)]


async def test_total_by_over_a_derived_frame_dfo_apis_does_not_hold_refuses_frame_not_held(
    apis: Any,
) -> None:
    """dfo-apis answers 404 for the frame's manifest: no frame has that pair, so the
    refusal sends the caller to get_data for a pair it holds."""
    requested = apis({})
    executor = RecordingExecutor()
    handler = macro_handlers(facts_of=stated_facts)["total_by"]

    result = await handler({"frame_ref": WHOLE}, executor)

    assert result.code == "frame_not_held"
    assert (result.refusal or {})["fix"] == {**WHOLE, "next_step": "get_data"}
    assert executor.calls == []
    assert requested == [apis_path(WHOLE, derived=True)]


async def test_total_by_runs_through_mcp_on_the_recorded_runner(
    monkeypatch: pytest.MonkeyPatch,
    snapshot: Any,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    """`total_by` over a seeded frame whose file's snapshot entry states additive values
    runs its `aggregate` sum in process on analysis-mcp against the recorded runner
    replies. The frame's mint record is read by `stated_facts` alone, so the tree sent
    to the runner is the one recorded. The line of the frame the plan returns reads that
    frame's derived manifest, as a macro over it in a later call does."""
    fake = snapshot(
        snapshot_body([snapshot_entry(DIGEST, stated_move_facts(roles=(("reporter", 5),)))])
    )

    async def verdict(spec_id: str, content_version: str, **_: Any) -> RecordVerdict:
        return verdict_of(
            rendering_record({"spec_id": spec_id, "content_version": content_version}, DIGEST)
        )

    monkeypatch.setattr(macros, "frame_verdict", verdict)
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))

    async with running_lifespan(app):
        handles = await seed_fixture_store(get_frame_store())
        plan = {
            "steps": [
                {
                    "id": "tot",
                    "op": "total_by",
                    "args": {
                        "frame_ref": handles.plain_single_unit,
                        "by": ["reporter"],
                    },
                }
            ]
        }
        async with Client(mounted_mcp_transport(app, COMBINED, token=TOKEN)) as client:
            result = await client.call_tool("run_steps", plan, raise_on_error=False)

    assert result.is_error is False, result.content[0].text
    [step] = (result.meta or {})[STEPS_META_KEY]
    assert {k: v for k, v in step.items() if k != "handle"} == {
        "id": "tot",
        "op": "total_by",
        "state": "ok",
        "code": None,
        "expansion": ["aggregate"],
    }
    assert step["handle"]["spec_id"].startswith("ops_")
    # The one returned step prints as its block, with no count line before it.
    assert result.content[0].text.startswith("[tot]\nSum by reporter value and period: ")
    [read, derived] = fake.paths
    assert read == apis_path(ETH)
    assert derived.startswith("/api/datasets/derived/ops_")


class _ShareRunsTheRoot(RecordingExecutor):
    """`_share_executor(None)`, whose `share_of` child writes a mint record of the part's
    frame mid-call, then reads the frame's root as analysis-mcp's in-process verb does
    (`analysis_mcp.runner.legacy.tree.root_node`), keeping the pair the root names."""

    def __init__(self, store: InMemoryMaterialisationStore, written: MintRecord) -> None:
        super().__init__(_share_executor(None).answers)
        self.store = store
        self.written = written
        self.roots: list[object] = []

    async def call(self, tool: str, arguments: Mapping[str, Any]) -> OpResult:
        if tool == "share_of":
            await self.store.put_mint_record(self.written)
            root = await root_node(FrameRef.model_validate(arguments["frame_ref"]))
            self.roots.append(root[1] if isinstance(root, tuple) else root)
        return await super().call(tool, arguments)


async def test_share_of_total_reads_a_store_miss_frame_once_per_public_call(
    records: InMemoryMaterialisationStore, snapshot: Any
) -> None:
    """The macro's facts read and its in-process `share_of` child read one verdict under
    the public call's `lookups_for_call`: dfo-apis names the frame once, and a record
    written between the two reads leaves the verdict as first read."""
    part = frame_ref_for(
        spec_id=ETH["spec_id"],
        content_version=ETH["content_version"],
        columns=(PROVIDER,),
        artifact_digest=DIGEST,
    )
    name = {
        "spec_id": part.spec_id,
        "frame_version": part.content_version,
        "content_version": ETH["content_version"],
        "rendering": {"columns": [PROVIDER]},
        "artifact_digest": DIGEST,
        "enrichment_stamp": None,
        "artifact_rendering": {
            "format": "parquet",
            "bundle": False,
            "layout": "frame",
            "columns": [PROVIDER],
        },
        "current": True,
        "created_at": None,
    }
    asked: list[str] = []

    def apis_name(request: httpx2.Request) -> httpx2.Response:
        if request.url.path.startswith("/v2/datasets/"):
            # The `/v2` version route, asked first of a pair the store lacks, serves no
            # version under the pair.
            return problem_response("version_unknown")
        asked.append(request.url.path)
        return httpx2.Response(200, json=name)

    set_record_lookup(
        LiveApisClient(
            base_url="http://apis.test",
            transport=StubTransport(apis_name, apis="http://apis.test"),
            max_attempts=1,
        )
    )
    snapshot(snapshot_body([snapshot_entry(DIGEST, stated_move_facts())]))
    other = FrameRef(spec_id=ETH["spec_id"], content_version="cv_" + "b" * 32)
    executor = _ShareRunsTheRoot(
        records, MintRecord(frame=part, dataset=other, options={"columns": [PROVIDER]})
    )
    handler = macro_handlers(facts_of=stated_facts)["share_of_total"]

    async def call_next(_: object) -> OpResult:
        return await handler({**SHARE, "frame_ref": part.model_dump()}, executor)

    result = await _RecordReads().on_call_tool(cast(Any, None), cast(Any, call_next))

    assert isinstance(result, OpResult)
    assert result.expansion == ("describe_frame", "share_of")
    assert executor.roots == [(ETH["spec_id"], ETH["content_version"])]
    assert len(asked) == 1


@pytest.mark.usefixtures("records")
@pytest.mark.parametrize(
    ("status", "code", "expected"),
    [
        (410, "artifact_expired", RecordVerdict(verdict=Verdict.GONE)),
        (410, "snapshot_revoked", RecordVerdict(verdict=Verdict.REVOKED)),
        (503, "service_unavailable", RecordVerdict(verdict=Verdict.RETRY, service="dfo-apis")),
        (404, "snapshot_not_found", FrameNotHeld()),
    ],
    ids=["gone", "revoked", "unread", "not-named"],
)
async def test_a_spec_frame_whose_record_read_refuses_states_its_verdict(
    apis: Any, status: int, code: str, expected: RecordVerdict | FrameNotHeld
) -> None:
    """The store holds no record and dfo-apis' name of the frame answers `code`: a
    refusing verdict is the facts' answer and reads no snapshot. A frame nothing names
    is read as given, as a verb sends it, and apis here holds no pair."""
    requested = apis({})
    body = {"code": code, "retryable": status == 503, "detail": code}

    def lookup(request: httpx2.Request) -> httpx2.Response:
        if request.url.path.startswith("/v2/"):
            return problem_response("version_unknown")
        return httpx2.Response(status, json=body)

    set_record_lookup(
        LiveApisClient(
            base_url="http://apis.test",
            transport=StubTransport(lookup, apis="http://apis.test"),
            max_attempts=1,
        )
    )

    assert await stated_facts(RENDERING) == expected
    assert requested == ([apis_path(RENDERING)] if code == "snapshot_not_found" else [])
