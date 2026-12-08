"""Every reader of a `spec_` frame's mint record answers each outcome of reading it
(`common.materialisation.records.record_verdict`) as this table says: analysis-mcp's root and its
rebuild, `export_data`, presentation-mcp's send, the `run_steps` macros, `chart`, the
window both surfaces judge a card's relative period by (`RollingCards.window`), and the
kinds read both surfaces cut a typed role by (`harness.cards.charts.rows.member_kinds`). A new
outcome fails `test_the_table_covers_every_outcome`, and a new reader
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
from analysis_mcp.runner import tree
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
from common.mcp.meta_keys import COMPONENT_REPLY_META_KEY
from data_mcp.definitions.holder import set_store as set_definition_store
from data_mcp.definitions.protocol import StoredDefinition
from data_mcp.export import tool as export_data_tool
from data_mcp.refusals.refusal import ToolRefusal as DataRefusal
from data_mcp.settings import Settings as DataMcpSettings
from data_mcp.upstream import holder as client_holder
from data_mcp.upstream.client import UpstreamClient
from harness.cards.charts import rows as frame_rows
from harness.cards.charts.rows import KindsUnread
from harness.cards.rolling.cards import RollingCards, WindowUnread
from harness.public_mcp.ops.executor import OpResult
from harness.public_mcp.tools.chart.run import run_chart
from harness.public_mcp.tools.steps import run as steps
from harness.public_mcp.tools.steps.macros import macro_handlers, stated_facts
from harness.tools import charts
from mcp.types import TextContent
from presentation_mcp.assembler.client import PlatformAssembler
from presentation_mcp.assembler.contract import Refusal
from presentation_mcp.settings import Settings as PresentationSettings

_SPEC = "spec_" + "3" * 32
_REF = FrameRef(spec_id=_SPEC, content_version="cv_" + "4" * 32)
_DATASET = FrameRef(spec_id=_SPEC, content_version="cv_" + "5" * 32)
_DIGEST = "sha256:" + "6" * 64

# `None` where the reader goes on to read the frame; else the code and retry mode it
# refuses with.
type Answer = tuple[str, str] | None

_CAR = "correct_and_retry"
_RAD = "retry_after_delay"
_DNR = "do_not_retry"
# `export_data`'s mode for every frame it cannot export, a store hit dfo-apis refuses
# included: fetch the frame again, then retry.
_RTR = "refresh_then_retry"
# The kinds read's answer where it has no read to send: a chart over the cap that no
# ranking cuts, which no repeat mends.
_UNCUT = ("show_over_cap", _CAR)
# Its answer to a read that failed for now, in Studio's words (`_kinds_unread`).
_KINDS_RETRY = ("transient_unavailable", _RAD)

_READERS = (
    "analysis_root",
    "analysis_rebuild",
    "export",
    "presentation_send",
    "macros",
    "chart",
    "chart_revise",
    "chart_held",
    "card_window",
    "chart_kinds",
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
            "export": None,
            "presentation_send": None,
            # dfo-apis states no facts for the file here.
            "macros": ("facts_unavailable", _CAR),
            "chart": None,
            "card_window": None,
            "chart_kinds": None,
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
            "export": ("rendering_not_recorded", _CAR),
            "presentation_send": ("rendering_not_recorded", _CAR),
            "macros": ("rendering_not_recorded", _CAR),
            "chart": ("rendering_not_recorded", _CAR),
            # The window is the definition's, whatever the rendering; the write refuses it.
            "card_window": None,
            # The record names an option no root is read with, so no kinds read can be built.
            "chart_kinds": _UNCUT,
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
            "export": None,
            "presentation_send": None,
            # The facts read: they state no sum, which only facts read can say.
            "macros": ("sum_unstated", _CAR),
            "chart": None,
            "card_window": None,
            "chart_kinds": None,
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
            "export": ("rendering_not_recorded", _CAR),
            "presentation_send": ("rendering_not_recorded", _CAR),
            "macros": ("rendering_not_recorded", _CAR),
            "chart": ("rendering_not_recorded", _CAR),
            "card_window": None,
            "chart_kinds": _UNCUT,
        },
    ),
    "not-named": (
        FrameNotNamed(),
        {
            "analysis_root": None,
            "analysis_rebuild": ("frame_not_held", _CAR),
            "export": None,
            "presentation_send": None,
            # A pair nothing names goes to dfo-apis as given, as a verb sends it, and
            # dfo-apis here holds no frame under it.
            "macros": ("frame_not_held", _CAR),
            "chart": None,
            "card_window": None,
            # No record names the retrieval to read the kinds from.
            "chart_kinds": _UNCUT,
        },
    ),
    "outside-contract": (
        NameOutsideContract(),
        {
            "analysis_root": None,
            "analysis_rebuild": ("frame_not_held", _CAR),
            "export": None,
            "presentation_send": None,
            # A pair nothing names goes to dfo-apis as given, as a verb sends it, and
            # dfo-apis here holds no frame under it.
            "macros": ("frame_not_held", _CAR),
            "chart": None,
            "card_window": None,
            "chart_kinds": _UNCUT,
        },
    ),
    "undecodable": (
        RecordUndecodable(reason="sha256 mismatch"),
        {
            "analysis_root": ("frame_integrity_failed", _DNR),
            "analysis_rebuild": ("frame_integrity_failed", _DNR),
            "export": ("frame_integrity_failed", _DNR),
            "presentation_send": None,
            "macros": ("facts_unavailable", _CAR),
            "chart": None,
            # With no record to read, the frame's own stored definition states the window.
            "card_window": None,
            "chart_kinds": _UNCUT,
        },
    ),
    "store-unread": (
        StoreUnread(),
        {
            "analysis_root": ("service_unavailable", _RAD),
            "analysis_rebuild": ("service_unavailable", _RAD),
            "export": ("service_unavailable", _RAD),
            "presentation_send": ("transient_unavailable", _RAD),
            "macros": ("service_unavailable", _RAD),
            "chart": ("service_unavailable", _RAD),
            "card_window": ("service_unavailable", _RAD),
            "chart_kinds": _KINDS_RETRY,
        },
    ),
    "name-unread": (
        NameUnread(),
        {
            "analysis_root": ("service_unavailable", _RAD),
            "analysis_rebuild": ("service_unavailable", _RAD),
            "export": ("service_unavailable", _RAD),
            "presentation_send": ("transient_unavailable", _RAD),
            "macros": ("service_unavailable", _RAD),
            "chart": ("service_unavailable", _RAD),
            "card_window": ("service_unavailable", _RAD),
            "chart_kinds": _KINDS_RETRY,
        },
    ),
    "gone": (
        FrameGone(),
        {
            "analysis_root": ("frame_expired", _CAR),
            "analysis_rebuild": ("frame_expired", _CAR),
            "export": ("frame_unavailable", _RTR),
            "presentation_send": ("frame_unavailable", _CAR),
            "macros": ("frame_expired", _CAR),
            "chart": ("frame_expired", _CAR),
            "card_window": ("frame_expired", _CAR),
            "chart_kinds": _UNCUT,
        },
    ),
    "revoked": (
        FrameRevoked(),
        {
            "analysis_root": ("snapshot_revoked", _CAR),
            "analysis_rebuild": ("snapshot_revoked", _CAR),
            "export": ("frame_unavailable", _RTR),
            "presentation_send": ("frame_unavailable", _CAR),
            "macros": ("snapshot_revoked", _CAR),
            "chart": ("snapshot_revoked", _CAR),
            "card_window": ("snapshot_revoked", _CAR),
            "chart_kinds": _UNCUT,
        },
    ),
}


# A revise that draws its values again, and a chart over a frame an earlier step stated facts over,
# read the frame's verdict as a new chart does.
for _, _answers in _TABLE.values():
    _answers |= {"chart_revise": _answers["chart"], "chart_held": _answers["chart"]}


def _analysis(answer: object) -> Answer:
    if isinstance(answer, AnalysisRefusal):
        return str(answer.code), answer.retry_mode.value
    return None


async def _analysis_root() -> Answer:
    return _analysis(await tree.root_node(_REF))


async def _analysis_rebuild() -> Answer:
    return _analysis(await tree.spec_root(_REF))


async def _export() -> Answer:
    answer = await export_data_tool._exported_pair(_REF.spec_id, _REF.content_version)
    if isinstance(answer, DataRefusal):
        return str(answer.code), answer.retry_mode.value
    return None


async def _presentation_send() -> Answer:
    assembler = PlatformAssembler(
        settings=PresentationSettings(),
        transport=httpx2.MockTransport(lambda _: httpx2.Response(500)),
    )
    try:
        answer = await assembler._platform_pair(_REF.spec_id, _REF.content_version)
    finally:
        await assembler.aclose()
    if isinstance(answer, Refusal):
        return answer.error, answer.retry.value
    return None


class _ProceededError(Exception):
    """The macro or `chart` went on to its first child call."""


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
    """Stops at the first child call, after answering `describe_component` with a
    stored line chart over `_REF` when `stored` is set."""

    def __init__(self, *, stored: bool = False) -> None:
        self.stored = stored

    async def call(self, tool: str, arguments: Mapping[str, Any]) -> OpResult:
        if self.stored and tool == "describe_component":
            intent = {"type": "line_chart", "frame_ref": _REF.model_dump(), "select": {}}
            body = {"component_id": "cmp_1", "stored_intent": intent}
            return OpResult(
                op=tool,
                content=[TextContent(type="text", text="Line chart.")],
                meta={COMPONENT_REPLY_META_KEY: body},
            )
        raise _ProceededError(tool)


async def _charted(arguments: Mapping[str, Any], *, stored: bool = False) -> Answer:
    try:
        result = await run_chart(arguments, _FirstCallStops(stored=stored))
    except _ProceededError:
        return None
    refusal = result.refusal or {}
    return refusal["code"], refusal["retry_mode"]


async def _chart() -> Answer:
    return await _charted({"frame_ref": _REF.model_dump()})


async def _chart_revise() -> Answer:
    """A revise of a stored chart over the frame that draws its values again."""
    return await _charted(
        {"component_id": "cmp_1", "write_token": "cmw_1", "window": {"start": "2020"}},
        stored=True,
    )


async def _chart_held() -> Answer:
    held = {(_REF.spec_id, _REF.content_version): MoveFacts.model_validate({"version": 2})}
    token = steps._STEP_FACTS.set(held)
    try:
        return await _chart()
    finally:
        steps._STEP_FACTS.reset(token)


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
        await RollingCards(replay=None).window(_REF.model_dump())
    except WindowUnread as unread:
        return unread.refusal["code"], unread.refusal["retry_mode"]
    finally:
        set_definition_store(None)
    return None


# A view listing a typed role with no kind column, so a cut of it reads the kinds.
_UNKINDED_VIEW = {"dimensions": [{"name": "financingProvider"}]}


async def _chart_kinds() -> Answer:
    """The kinds read of a cut of a typed role (`harness.cards.charts.rows.member_kinds`): a read
    it sends proceeds, a read that fails for now refuses as Studio refuses it
    (`harness.tools.charts._kinds_unread`), and with no read to send the cut is refused as
    one no ranking cuts. Whether a cut is offered (`frame_rows.reads_kinds`) agrees: it is
    offered wherever the read is not refused for good."""

    async def send(arguments: dict[str, Any]) -> list[dict[str, Any]] | None:
        raise _ProceededError("get_data")

    answer: Answer
    try:
        kinds = await frame_rows.member_kinds(_REF.model_dump(), send)
    except _ProceededError:
        answer = None
    except KindsUnread:
        refusal = charts._kinds_unread().refusal
        answer = refusal["code"], refusal["retry_mode"]
    else:
        assert kinds is None
        answer = _UNCUT
    assert await frame_rows.reads_kinds(_REF.model_dump(), _UNKINDED_VIEW) is (answer != _UNCUT)
    return answer


_READ_BY: dict[str, Callable[[], Awaitable[Answer]]] = {
    "analysis_root": _analysis_root,
    "analysis_rebuild": _analysis_rebuild,
    "export": _export,
    "presentation_send": _presentation_send,
    "macros": _macros,
    "chart": _chart,
    "chart_revise": _chart_revise,
    "chart_held": _chart_held,
    "card_window": _card_window,
    "chart_kinds": _chart_kinds,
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
@pytest.mark.parametrize("reader", _READERS)
@pytest.mark.parametrize("outcome", list(_TABLE))
async def test_every_reader_answers_every_outcome_as_the_table_says(
    monkeypatch: pytest.MonkeyPatch, outcome: str, reader: str
) -> None:
    read, answers = _TABLE[outcome]
    stated = outcome.endswith("-stated")
    client_holder.set_client(
        UpstreamClient(
            settings=DataMcpSettings(),
            transport=httpx2.MockTransport(lambda _: _snapshot(stated)),
        )
    )

    async def mint_record(spec_id: str, content_version: str, **_: object) -> RecordOutcome:
        assert (spec_id, content_version) == (_REF.spec_id, _REF.content_version)
        return read

    monkeypatch.setattr(record_verdict, "frame_mint_record", mint_record)

    assert await _READ_BY[reader]() == answers[reader]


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
    for path in [*root.glob("services/*/src/**/*.py"), *root.glob("packages/*/src/**/*.py")]:
        text = path.read_text()
        name = path.relative_to(root).as_posix()
        if re.search(r"\bframe_verdict\(", text):
            readers.add(name)
        if re.search(r"\b(frame_mint_record|named_record)\(", text):
            outcome_readers.add(name)

    assert readers == {
        "services/analysis-mcp/src/analysis_mcp/runner/tree.py",
        "services/data-mcp/src/data_mcp/export/tool.py",
        "services/presentation-mcp/src/presentation_mcp/assembler/client.py",
        "services/harness/src/harness/public_mcp/tools/steps/macros.py",
        "services/harness/src/harness/public_mcp/tools/chart/run.py",
        "services/harness/src/harness/cards/rolling/cards.py",
        "services/harness/src/harness/cards/charts/rows.py",
        "packages/common/src/common/materialisation/records/record_verdict.py",
    }
    assert outcome_readers == {
        "packages/common/src/common/materialisation/stores/holder.py",
        "packages/common/src/common/materialisation/records/record_lookup.py",
        "packages/common/src/common/materialisation/records/record_verdict.py",
    }
