"""Every reader of a `spec_` frame's mint record answers each outcome of reading it
(`common.materialisation.records.record_verdict`) as this table says: analysis-mcp's root and its
rebuild, presentation-mcp's send, the `run_steps` macros, `chart`, cold chart rows, and the
window both surfaces judge a card's relative period by (`RollingCards.window`).
A new outcome fails `test_the_table_covers_every_outcome`, and a new reader fails
`test_every_reader_of_a_verdict_is_in_the_table`."""

from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from typing import Any, get_args

import httpx2
import pytest
from analysis_mcp.errors.refusal import ToolRefusal as AnalysisRefusal
from analysis_mcp.runner import frames
from common.apis.move_facts import MoveFacts
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records import record_verdict
from common.materialisation.records.mint_record import DEFAULT_MINT_OPTIONS, MintRecord
from common.materialisation.records.record_lookup import (
    FrameGone,
    FrameNotNamed,
    FrameRevoked,
    NameOutsideContract,
    NameUnread,
)
from common.materialisation.records.record_verdict import RecordOutcome
from common.materialisation.stores.holder import RecordUndecodable, StoreUnread
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.service.settings import Readers
from common.service.settings import readers as service_readers
from data_mcp.definitions.holder import set_store as set_definition_store
from data_mcp.definitions.protocol import StoredDefinition
from data_mcp.settings import Settings as DataMcpSettings
from data_mcp.upstream import holder as client_holder
from data_mcp.upstream.client import UpstreamClient
from harness.cards.charts import rows
from harness.cards.rolling.cards import RollingCards, WindowUnread
from harness.public_mcp.ops.executor import OpResult
from harness.public_mcp.tools.chart.run import run_chart
from harness.public_mcp.tools.steps import run as steps
from harness.public_mcp.tools.steps.macros import macro_handlers, stated_facts
from presentation_mcp.assembler.client import PlatformAssembler
from presentation_mcp.assembler.contract import Refusal
from presentation_mcp.settings import Settings as PresentationSettings
from testkit.stub_transport import StubTransport
from testkit.v2_contract import problem_response

_SPEC = "spec_" + "3" * 32
_REF = FrameRef(spec_id=_SPEC, content_version="cv_" + "4" * 32)
_DATASET = FrameRef(spec_id=_SPEC, content_version="cv_" + "5" * 32)
_DIGEST = "sha256:" + "6" * 64
_SAVED_REFERENCE = (
    f"/internal/presentation/datasets/{_SPEC}/versions/{_REF.content_version}/reference"
)

# `None` where the reader goes on to read the frame; else the code and retry mode it
# refuses with.
type Answer = tuple[str, str] | None

_CAR = "correct_and_retry"
_RAD = "retry_after_delay"
_DNR = "do_not_retry"

_READERS = (
    "analysis_root",
    "analysis_selection",
    "analysis_rebuild",
    "presentation_send",
    "macros",
    "chart",
    "chart_held",
    "chart_rows",
    "card_window",
)

# Each outcome, and what each reader answers it with.
_TABLE: dict[str, tuple[RecordOutcome, dict[str, Answer]]] = {
    "read": (
        MintRecord(
            frame=_REF,
            dataset=_DATASET,
            options=dict(DEFAULT_MINT_OPTIONS),
            artifact_digest=_DIGEST,
        ),
        {
            "analysis_root": None,
            "analysis_rebuild": None,
            "presentation_send": None,
            # dfo-apis states no facts for the file here.
            "macros": ("facts_unavailable", _CAR),
            "chart": None,
            "card_window": None,
        },
    ),
    "unknown-rendering": (
        MintRecord(
            frame=_REF,
            dataset=_DATASET,
            options={**DEFAULT_MINT_OPTIONS, "currency": "EUR"},
            artifact_digest=_DIGEST,
        ),
        {
            "analysis_root": ("rendering_not_recorded", _CAR),
            "analysis_rebuild": ("rendering_not_recorded", _CAR),
            "presentation_send": ("rendering_not_recorded", _CAR),
            "macros": ("rendering_not_recorded", _CAR),
            "chart": ("rendering_not_recorded", _CAR),
            # The window is the definition's, whatever the rendering; the write refuses it.
            "card_window": None,
        },
    ),
    # dfo-apis states facts for the file in the rows below: a record that reads reads
    # them, and one naming an option no read carries refuses all the same.
    "read-stated": (
        MintRecord(
            frame=_REF,
            dataset=_DATASET,
            options=dict(DEFAULT_MINT_OPTIONS),
            artifact_digest=_DIGEST,
        ),
        {
            "analysis_root": None,
            "analysis_rebuild": None,
            "presentation_send": None,
            # The facts read: they state no sum, which only facts read can say.
            "macros": ("sum_unstated", _CAR),
            "chart": None,
            "card_window": None,
        },
    ),
    "unknown-rendering-stated": (
        MintRecord(
            frame=_REF,
            dataset=_DATASET,
            options={**DEFAULT_MINT_OPTIONS, "currency": "EUR"},
            artifact_digest=_DIGEST,
        ),
        {
            "analysis_root": ("rendering_not_recorded", _CAR),
            "analysis_rebuild": ("rendering_not_recorded", _CAR),
            "presentation_send": ("rendering_not_recorded", _CAR),
            "macros": ("rendering_not_recorded", _CAR),
            "chart": ("rendering_not_recorded", _CAR),
            "card_window": None,
        },
    ),
    "not-named": (
        FrameNotNamed(),
        {
            "analysis_root": None,
            "analysis_rebuild": ("frame_not_held", _CAR),
            "presentation_send": None,
            # A pair nothing names goes to dfo-apis as given, as a verb sends it, and
            # dfo-apis here holds no frame under it.
            "macros": ("frame_not_held", _CAR),
            "chart": None,
            "card_window": None,
        },
    ),
    "outside-contract": (
        NameOutsideContract(),
        {
            "analysis_root": None,
            "analysis_rebuild": ("frame_not_held", _CAR),
            "presentation_send": None,
            # A pair nothing names goes to dfo-apis as given, as a verb sends it, and
            # dfo-apis here holds no frame under it.
            "macros": ("frame_not_held", _CAR),
            "chart": None,
            "card_window": None,
        },
    ),
    "undecodable": (
        RecordUndecodable(reason="sha256 mismatch"),
        {
            "analysis_root": ("frame_integrity_failed", _DNR),
            "analysis_rebuild": ("frame_integrity_failed", _DNR),
            "presentation_send": None,
            "macros": ("facts_unavailable", _CAR),
            "chart": None,
            # With no record to read, the frame's own stored definition states the window.
            "card_window": None,
        },
    ),
    "store-unread": (
        StoreUnread(),
        {
            "analysis_root": ("service_unavailable", _RAD),
            "analysis_rebuild": ("service_unavailable", _RAD),
            "presentation_send": ("transient_unavailable", _RAD),
            "macros": ("service_unavailable", _RAD),
            "chart": ("service_unavailable", _RAD),
            "card_window": ("service_unavailable", _RAD),
        },
    ),
    "name-unread": (
        NameUnread(),
        {
            "analysis_root": ("service_unavailable", _RAD),
            "analysis_rebuild": ("service_unavailable", _RAD),
            "presentation_send": ("transient_unavailable", _RAD),
            "macros": ("service_unavailable", _RAD),
            "chart": ("service_unavailable", _RAD),
            "card_window": ("service_unavailable", _RAD),
        },
    ),
    "gone": (
        FrameGone(),
        {
            "analysis_root": ("frame_expired", _CAR),
            "analysis_rebuild": ("frame_expired", _CAR),
            "presentation_send": ("frame_unavailable", _CAR),
            "macros": ("frame_expired", _CAR),
            "chart": ("frame_expired", _CAR),
            "card_window": ("frame_expired", _CAR),
        },
    ),
    "revoked": (
        FrameRevoked(),
        {
            "analysis_root": ("snapshot_revoked", _CAR),
            "analysis_rebuild": ("snapshot_revoked", _CAR),
            "presentation_send": ("frame_unavailable", _CAR),
            "macros": ("snapshot_revoked", _CAR),
            "chart": ("snapshot_revoked", _CAR),
            "card_window": ("snapshot_revoked", _CAR),
        },
    ),
}


# A chart over a frame an earlier step stated facts over reads the frame's verdict as a new
# chart does.
for _outcome, (_, _answers) in _TABLE.items():
    _answers |= {"chart_held": _answers["chart"]}
    # A missing or revoked legacy frame reaches the old runner, which supplies the refusal.
    _answers["analysis_selection"] = (
        None if _outcome in {"gone", "revoked"} else _answers["analysis_root"]
    )

    # Only a record that names a possible historical pair allows a cold row reader
    # to ask for certification. The test service cannot certify any such pair.
    _answers["chart_rows"] = (
        "version_unknown"
        if _outcome in {"read", "read-stated", "unknown-rendering", "unknown-rendering-stated"}
        else "not_held",
        _DNR,
    )


def _analysis(answer: object) -> Answer:
    if isinstance(answer, AnalysisRefusal):
        return str(answer.code), answer.retry_mode.value
    return None


async def _analysis_selection() -> Answer:
    _, refusal = await frames._placed(_REF, newest=())
    return _analysis(refusal)


async def _analysis_root() -> Answer:
    from analysis_mcp.runner.legacy import tree  # noqa: PLC0415 -- rollback reader

    return _analysis(await tree.root_node(_REF))


async def _analysis_rebuild() -> Answer:
    from analysis_mcp.runner.legacy import tree  # noqa: PLC0415 -- rollback reader

    return _analysis(await tree.spec_root(_REF))


async def _presentation_send() -> Answer:
    assembler = PlatformAssembler(
        settings=PresentationSettings(),
        transport=StubTransport(
            lambda _: httpx2.Response(500), apis=PresentationSettings().dfo_apis_url
        ),
    )
    try:
        answer = await assembler._platform_pair(_REF.spec_id, _REF.content_version)
    finally:
        await assembler.aclose()
    if isinstance(answer, Refusal):
        return answer.error, answer.retry.value
    return None


class _ProceededError(Exception):
    """A reader went on to its first child call."""


class _NoCalls:
    async def call(self, tool: str, arguments: Mapping[str, Any]) -> OpResult:
        raise _ProceededError(tool)


async def _macros() -> Answer:
    handler = macro_handlers(facts_of=stated_facts)["total_by"]
    try:
        result = await handler({"frame_ref": _REF.model_dump()}, _NoCalls())
    except _ProceededError:
        return None
    refusal = result.refusal
    if refusal is None:
        return None
    return refusal["code"], refusal["retry_mode"]


class _FirstCallStops:
    """Stops at the first child call."""

    async def call(self, tool: str, arguments: Mapping[str, Any]) -> OpResult:
        raise _ProceededError(tool)


async def _chart() -> Answer:
    try:
        result = await run_chart({"frame_ref": _REF.model_dump()}, _FirstCallStops())
    except _ProceededError:
        return None
    refusal = result.refusal or {}
    return refusal["code"], refusal["retry_mode"]


async def _chart_held() -> Answer:
    held = {(_REF.spec_id, _REF.content_version): MoveFacts.model_validate({"version": 2})}
    token = steps._STEP_FACTS.set(held)
    try:
        return await _chart()
    finally:
        steps._STEP_FACTS.reset(token)


async def _chart_rows() -> Answer:
    def unexpected(_: rows.FrameRows) -> None:
        pytest.fail("the service held no rows for this frame")

    read = await rows.read_frame(_REF.model_dump(), unexpected)
    assert isinstance(read, rows.FrameUnread)
    return read.upstream_code or read.reason, _RAD if read.passes else _DNR


class _OpenDefinitions:
    """A definition store holding, under every id, a definition whose window is open."""

    async def get(self, spec_id: str, *, schema_version: int) -> StoredDefinition:
        identity = {"requested_window": {"kind": "range", "start_year": 2010}}
        return StoredDefinition(
            spec_id=spec_id,
            schema_version=schema_version,
            canonical_bytes=json.dumps(identity).encode(),
        )


async def _card_window() -> Answer:
    """The window both surfaces judge a card stating a relative period by
    (`RollingCards.window`), with the definition the record names stored."""
    set_definition_store(_OpenDefinitions())
    try:
        await RollingCards().window(_REF.model_dump())
    except WindowUnread as unread:
        return unread.refusal["code"], unread.refusal["retry_mode"]
    finally:
        set_definition_store(None)
    return None


_READ_BY: dict[str, Callable[[], Awaitable[Answer]]] = {
    "analysis_root": _analysis_root,
    "analysis_selection": _analysis_selection,
    "analysis_rebuild": _analysis_rebuild,
    "presentation_send": _presentation_send,
    "macros": _macros,
    "chart": _chart,
    "chart_held": _chart_held,
    "chart_rows": _chart_rows,
    "card_window": _card_window,
}


def _snapshot(stated: bool) -> httpx2.Response:
    """dfo-apis's answer to a snapshot read: the dataset version listing `_DIGEST` with
    facts when `stated`, else 404."""
    if not stated:
        return httpx2.Response(404, json={"code": "snapshot_not_found"})
    facts = {"version": 2}
    return httpx2.Response(
        200, json={"artifacts": [{"artifact_digest": _DIGEST, "move_facts": facts}]}
    )


@pytest.fixture
def _snapshots() -> Any:
    yield
    client_holder.set_client(None)


@pytest.mark.usefixtures("_snapshots")
@pytest.mark.parametrize("outcome", list(_TABLE))
async def test_native_rows_answer_every_outcome_as_the_table_says(
    monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    await _check_reader(monkeypatch, outcome, "chart_rows")


async def _check_reader(monkeypatch: pytest.MonkeyPatch, outcome: str, reader: str) -> None:
    read, answers = _TABLE[outcome]
    requested: list[str] = []
    if reader == "chart_rows":
        service_readers.set(Readers(native=True))
    settings = DataMcpSettings(live_refresh_principal="test-refresh")

    def reply(request: httpx2.Request) -> httpx2.Response:
        if reader != "chart_rows":
            return _snapshot(outcome.endswith("-stated"))
        requested.append(request.url.path)
        assert (request.method, request.url.path) == ("GET", _SAVED_REFERENCE)
        assert request.headers["x-dfo-principal"] == "test-refresh"
        return problem_response("version_unknown")

    async def mint_record(spec_id: str, content_version: str, **options: object) -> RecordOutcome:
        assert (spec_id, content_version) == (_REF.spec_id, _REF.content_version)
        if reader == "chart_rows":
            assert options["v2_enabled"] is True
        return read

    monkeypatch.setattr(record_verdict, "frame_mint_record", mint_record)
    if reader == "chart_rows":
        empty = InMemoryMaterialisationStore()
        monkeypatch.setattr(rows, "get_frame_store", lambda: empty)
    async with UpstreamClient(
        settings=settings, transport=StubTransport(reply, apis=settings.dfo_apis_url)
    ) as client:
        client_holder.set_client(client)
        assert await _READ_BY[reader]() == answers[reader]

    assert requested == (
        [_SAVED_REFERENCE]
        if reader == "chart_rows" and answers[reader] == ("version_unknown", _DNR)
        else []
    )


def test_the_table_covers_every_outcome() -> None:
    covered = {type(read) for read, _ in _TABLE.values()}
    assert covered == set(get_args(RecordOutcome.__value__))
    assert all(set(answers) == set(_READERS) for _, answers in _TABLE.values())


def test_every_reader_of_a_verdict_is_in_the_table() -> None:
    """The modules that read a frame's verdict are those this table walks; a module that
    reads an outcome itself would answer outside it."""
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
    legacy_readers = {
        path
        for path in (
            "services/analysis-mcp/src/analysis_mcp/runner/legacy/tree.py",
            "services/harness/src/harness/cards/rolling/legacy/cards.py",
        )
        if (root / path).is_file()
    }
    assert readers == legacy_readers | {
        "services/analysis-mcp/src/analysis_mcp/runner/frames.py",
        "services/harness/src/harness/public_mcp/tools/steps/macros.py",
        "services/harness/src/harness/public_mcp/tools/chart/run.py",
        "services/harness/src/harness/cards/charts/rows.py",
        "services/presentation-mcp/src/presentation_mcp/assembler/client.py",
        "packages/common/src/common/materialisation/records/record_verdict.py",
    }
    named_record_path = "packages/common/src/common/materialisation/records/legacy/named_record.py"
    legacy_outcomes = {named_record_path} if (root / named_record_path).is_file() else set()
    assert outcome_readers == legacy_outcomes | {
        "packages/common/src/common/materialisation/stores/holder.py",
        "packages/common/src/common/materialisation/records/record_verdict.py",
    }
