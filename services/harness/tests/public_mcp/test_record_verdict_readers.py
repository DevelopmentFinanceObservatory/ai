"""What a cold chart row reader answers for each outcome of reading a `spec_` frame's mint
record (`common.materialisation.records.record_verdict`), and the modules that read one.
A new outcome fails `test_the_table_covers_every_outcome`, and a new reader fails
`test_every_reader_of_a_verdict_is_known`."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, get_args

import httpx2
import pytest
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records import record_verdict
from common.materialisation.records.mint_record import DEFAULT_MINT_OPTIONS, MintRecord
from common.materialisation.records.record_lookup import (
    FrameNotNamed,
    NameOutsideContract,
    NameUnread,
)
from common.materialisation.records.record_verdict import RecordOutcome
from common.materialisation.stores.holder import RecordUndecodable, StoreUnread
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from data_mcp.settings import Settings as DataMcpSettings
from data_mcp.upstream import holder as client_holder
from data_mcp.upstream.client import UpstreamClient
from harness.cards.charts import rows
from testkit.stub_transport import StubTransport
from testkit.v2_contract import problem_response

_SPEC = "spec_" + "3" * 32
_REF = FrameRef(spec_id=_SPEC, content_version="cv_" + "4" * 32)
_DATASET = FrameRef(spec_id=_SPEC, content_version="cv_" + "5" * 32)
_SAVED_REFERENCE = (
    f"/internal/presentation/datasets/{_SPEC}/versions/{_REF.content_version}/reference"
)


def _record(**options: object) -> MintRecord:
    return MintRecord(
        frame=_REF,
        dataset=_DATASET,
        options={**DEFAULT_MINT_OPTIONS, **options},
        artifact_digest="sha256:" + "6" * 64,
    )


# Each outcome, and the reason the rows are not read. Only a record that names a possible
# historical pair lets the reader ask for its certification, which this service refuses.
_TABLE: dict[str, tuple[RecordOutcome, str]] = {
    "read": (_record(), "version_unknown"),
    "unknown-rendering": (_record(currency="EUR"), "version_unknown"),
    "not-named": (FrameNotNamed(), "not_held"),
    "outside-contract": (NameOutsideContract(), "not_held"),
    "undecodable": (RecordUndecodable(reason="sha256 mismatch"), "not_held"),
    "store-unread": (StoreUnread(), "not_held"),
    "name-unread": (NameUnread(), "not_held"),
}


@pytest.fixture
def _client() -> Any:
    yield
    client_holder.set_client(None)


@pytest.mark.usefixtures("_client")
@pytest.mark.parametrize("outcome", list(_TABLE))
async def test_native_rows_answer_every_outcome_as_the_table_says(
    monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    read, reason = _TABLE[outcome]
    requested: list[str] = []
    settings = DataMcpSettings(live_refresh_principal="test-refresh")

    def reply(request: httpx2.Request) -> httpx2.Response:
        requested.append(request.url.path)
        assert (request.method, request.url.path) == ("GET", _SAVED_REFERENCE)
        assert request.headers["x-dfo-principal"] == "test-refresh"
        return problem_response("version_unknown")

    async def mint_record(spec_id: str, content_version: str, **options: object) -> RecordOutcome:
        assert (spec_id, content_version) == (_REF.spec_id, _REF.content_version)
        return read

    def unexpected(_: rows.FrameRows) -> None:
        pytest.fail("the service held no rows for this frame")

    monkeypatch.setattr(record_verdict, "frame_mint_record", mint_record)
    empty = InMemoryMaterialisationStore()
    monkeypatch.setattr(rows, "get_frame_store", lambda: empty)
    async with UpstreamClient(
        settings=settings, transport=StubTransport(reply, apis=settings.dfo_apis_url)
    ) as client:
        client_holder.set_client(client)
        unread = await rows.read_frame(_REF.model_dump(), unexpected)

    assert isinstance(unread, rows.FrameUnread)
    assert (unread.upstream_code or unread.reason, unread.passes) == (reason, False)
    assert requested == ([_SAVED_REFERENCE] if reason == "version_unknown" else [])


def test_the_table_covers_every_outcome() -> None:
    assert {type(read) for read, _ in _TABLE.values()} == set(get_args(RecordOutcome.__value__))


def test_every_reader_of_a_verdict_is_known() -> None:
    """A module that reads a frame's record reads its verdict, and no outcome itself."""
    root = Path(__file__).resolve().parents[4]
    readers: set[str] = set()
    outcome_readers: set[str] = set()
    store_readers: set[str] = set()
    for path in [*root.glob("services/*/src/**/*.py"), *root.glob("packages/*/src/**/*.py")]:
        text = path.read_text()
        name = path.relative_to(root).as_posix()
        if re.search(r"\bframe_verdict\(", text):
            readers.add(name)
        if re.search(r"\b(frame_mint_record|named_record)\(", text):
            outcome_readers.add(name)
        if re.search(r"\bstored_mint_record\(", text):
            store_readers.add(name)

    assert store_readers == {"packages/common/src/common/materialisation/stores/holder.py"}
    assert readers == {
        "services/analysis-mcp/src/analysis_mcp/runner/frames.py",
        "services/harness/src/harness/public_mcp/tools/steps/macros.py",
        "services/harness/src/harness/public_mcp/tools/chart/run.py",
        "services/harness/src/harness/cards/charts/rows.py",
        "services/presentation-mcp/src/presentation_mcp/assembler/client.py",
        "packages/common/src/common/materialisation/records/record_verdict.py",
    }
    assert outcome_readers == {
        "packages/common/src/common/materialisation/stores/holder.py",
        "packages/common/src/common/materialisation/records/record_verdict.py",
    }
