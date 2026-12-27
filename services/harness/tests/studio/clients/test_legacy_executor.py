"""Studio executor controls over the rollback readers."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import pytest
from analysis_mcp.runner.derived import DerivedUnread
from common.materialisation.frame_ref import FrameRef
from common.service.settings import Readers
from common.service.settings import readers as service_readers
from data_mcp.definitions.holder import set_store as set_definition_store
from data_mcp.definitions.protocol import DefinitionStoreUnavailable
from harness.cards.frames.provenance import ProvenanceStore
from harness.pipeline.contracts import HarnessCode
from harness.pipeline.surface.context import current_conversation_id
from harness.settings import Settings
from harness.studio.clients import resolver as resolver__
from harness.studio.clients import summaries
from harness.studio.clients.executor import McpExecutor

from ...support.cards.rolling_cards import WindowDefinitions
from ...support.resolved_revision import resolved_revision
from .test_executor import (
    _COVERAGE_GAP,
    _LEAVES_OUT_FRANCE,
    _LEAVES_OUT_ITALY,
    _ONE_YEAR_MEMBERS,
    _REPORTERS_SUMMED,
    _assembled_component,
    _children_answer_as_the_stand_in,  # noqa: F401
    _ScriptedMcpClient,
    _Sleeps,
    _tool_result,
    _warned,
)
from .test_executor import (
    scripted_presentation_client as scripted_presentation_client,  # noqa: PLC0414
)

_READ_FAILS = DerivedUnread(code="upstream_error", retryable=True, detail="no answer")


@pytest.fixture(autouse=True)
def _rollback() -> None:
    service_readers.set(Readers(native=False))


class _UnreachableDefinitions:
    """A definition store whose backend cannot be reached."""

    async def get(self, spec_id: str, *, schema_version: int) -> None:
        raise DefinitionStoreUnavailable(spec_id)


@pytest.mark.parametrize(
    ("store", "code", "message"),
    [
        pytest.param("held", HarnessCode.RELATIVE_PERIOD_ON_CLOSED_WINDOW, None, id="held"),
        pytest.param(
            "missing",
            "frame_unavailable",
            resolver__.WINDOW_UNKNOWN_MESSAGE,
            id="nothing-held",
        ),
        pytest.param(
            "unreachable",
            "service_unavailable",
            resolver__.WINDOW_PENDING_MESSAGE,
            id="store-unreachable",
        ),
    ],
)
async def test_a_card_after_a_restart_meets_the_closed_window(
    scripted_presentation_client: Callable[[list[Any]], _ScriptedMcpClient],
    store: str,
    code: str,
    message: str | None,
) -> None:
    """An executor that never saw the frame fetched, as after a restart or on another
    instance, reads the frame's window from the stored definition. A relative period on a
    definition ending at 2020 is refused before any write. With no stored object stating
    the window the card is refused in Studio's words for a window not known, and with a
    store that cannot be read in its words for one to ask about again shortly."""
    frame_ref = {"spec_id": "spec_" + "1" * 32, "content_version": "cv_" + "1" * 32}
    closed = {"kind": "range", "start_year": 2010, "end_year": 2020}
    client = scripted_presentation_client([])
    set_definition_store(
        _UnreachableDefinitions()
        if store == "unreachable"
        else WindowDefinitions(closed, held=store == "held")
    )
    try:
        result = await McpExecutor(settings=Settings())(
            tool="write_component",
            args={
                "intent": {
                    "type": "line_chart",
                    "frame_ref": frame_ref,
                    "window": {
                        "start": {"anchor": "latest", "offset": -4},
                        "end": {"anchor": "latest", "offset": 0},
                    },
                }
            },
        )
    finally:
        set_definition_store(None)

    assert client.calls == []
    assert result["outcome"] == "refusal"
    assert result["refusal"]["code"] == code
    if message is not None:
        assert result["refusal"]["message"] == message


async def test_describe_frame_refuses_a_frame_whose_recipe_read_may_mend_as_transient(
    scripted_presentation_client: Callable[[list[Any]], _ScriptedMcpClient],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Whether a derived frame rolls is unknown while its recipe read fails in a
    way a retry may mend, so the description is refused as a transient failure of
    the description, not of a card."""

    async def unread(ref: Any) -> None:
        raise DerivedUnread(code="upstream_error", retryable=True, detail="dfo-apis timed out")

    monkeypatch.setattr("harness.cards.rolling.legacy.cards.derived_recipe", unread)
    scripted_presentation_client([_tool_result({"columns": []}) for _ in range(5)])
    # The executor retries a refusal of this mode; the sleeps are not waited.
    executor = McpExecutor(settings=Settings(), sleep=_Sleeps())
    frame_ref = {"spec_id": "ops_" + "1" * 32, "content_version": "ocv_" + "1" * 32}

    result = await executor(tool="describe_frame", args={"frame_ref": frame_ref})

    assert result["outcome"] == "refusal"
    refusal = result["refusal"]
    assert (refusal["code"], refusal["retry_mode"]) == (
        "transient_unavailable",
        "retry_after_delay",
    )
    assert "card" not in refusal["message"]


async def test_describe_frame_refuses_a_rolling_frame_with_no_anchor_as_a_card_on_it(
    scripted_presentation_client: Callable[[list[Any]], _ScriptedMcpClient],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rolling recipe with a null anchor is refused for good to a card written
    on it (`RollingCards.frame`), and its description meets the same refusal."""
    spec = "spec_" + "a" * 32
    root = {"spec_id": spec, "content_version": "cv_" + "1" * 32}
    recipe = {
        "tree": {
            "op_spec": {
                "verb": "filter",
                "parameters": {"rolling": {"population": [{"spec_id": spec, "bindings": {}}]}},
            },
            "inputs": {"frame_ref": {"root": 0, "frame": root}},
        },
        "roots": [{"dataset": root, "frame": root, "options": {}}],
        "anchor": None,
    }

    async def anchorless(ref: Any) -> dict[str, Any]:
        del ref
        return recipe

    monkeypatch.setattr("harness.cards.rolling.legacy.cards.derived_recipe", anchorless)
    scripted_presentation_client([_tool_result({"columns": []})])
    executor = McpExecutor(settings=Settings())
    frame_ref = {"spec_id": "ops_" + "1" * 32, "content_version": "ocv_" + "1" * 32}

    result = await executor(tool="describe_frame", args={"frame_ref": frame_ref})

    assert result["outcome"] == "refusal"
    assert result["refusal"]["code"] == "rolling_replay_refused"
    written = await executor(tool="write_component", args={"intent": {"frame_ref": frame_ref}})
    assert written["refusal"]["code"] == result["refusal"]["code"]


@pytest.mark.parametrize(
    ("retrieval_warnings", "recorded", "served", "codes"),
    [
        pytest.param([], [], [_REPORTERS_SUMMED], ["reporters_summed"], id="frame-warns"),
        pytest.param([_COVERAGE_GAP], [], [], ["coverage_gap"], id="frame-warns-none"),
        pytest.param(
            [_REPORTERS_SUMMED, _COVERAGE_GAP],
            [],
            [_REPORTERS_SUMMED],
            ["reporters_summed", "coverage_gap"],
            id="both-raise-the-code",
        ),
        pytest.param([_COVERAGE_GAP], [], _READ_FAILS, ["coverage_gap"], id="read-fails"),
        pytest.param(
            [_COVERAGE_GAP],
            [_REPORTERS_SUMMED],
            _READ_FAILS,
            ["coverage_gap", "reporters_summed"],
            id="read-fails-step-raised",
        ),
        pytest.param(
            [],
            [_REPORTERS_SUMMED],
            [_REPORTERS_SUMMED],
            ["reporters_summed"],
            id="step-and-manifest-raise-the-code",
        ),
        pytest.param(
            [_COVERAGE_GAP],
            [_REPORTERS_SUMMED, _ONE_YEAR_MEMBERS],
            [],
            ["one_year_members", "coverage_gap", "reporters_summed"],
            id="one-year-members-first",
        ),
        pytest.param(
            [],
            [_LEAVES_OUT_FRANCE, _LEAVES_OUT_ITALY],
            [_LEAVES_OUT_FRANCE],
            ["leave_out_notes", "leave_out_notes"],
            id="notes-on-two-sums",
        ),
    ],
)
async def test_a_card_over_a_derived_frame_states_the_warnings_its_manifest_serves(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    retrieval_warnings: list[dict[str, Any]],
    recorded: list[dict[str, Any]],
    served: list[dict[str, Any]] | DerivedUnread,
    codes: list[str],
) -> None:
    """A card over an analysis (`ops_`) frame states the warnings dfo-apis serves
    in the frame's derived manifest, then those the step that produced the
    frame raised, after its retrievals' own, each code and message once, reading the
    manifest once. That a change rests on one-year members comes before them all. A failed
    read still renders the card, with its retrievals'
    warnings and the step's, and logs the frame."""
    retrieval = {"spec_id": "spec_" + "1" * 32, "content_version": "cv_" + "1" * 32}
    derived = {"spec_id": "ops_" + "2" * 32, "content_version": "ocv_" + "2" * 32}
    store = ProvenanceStore()
    conversation = current_conversation_id.get()
    store.put(
        conversation=conversation, manifest=_warned(retrieval, retrieval_warnings), **retrieval
    )
    assert store.alias(
        conversation=conversation,
        sources=[(retrieval["spec_id"], retrieval["content_version"])],
        warnings=recorded,
        **derived,
    )
    reads: list[FrameRef] = []

    async def read_manifest(ref: FrameRef) -> dict[str, Any]:
        reads.append(ref)
        if isinstance(served, DerivedUnread):
            raise served
        return {"recipe": None, "warnings": served}

    monkeypatch.setattr("harness.cards.frames.legacy.derived.read_derived_manifest", read_manifest)
    executor = McpExecutor(settings=Settings(), provenance=store)
    envelope = resolved_revision("line_chart", component_id="cmp_1", revision=1, frame_ref=derived)

    with caplog.at_level(logging.WARNING, logger=summaries.logger.name):
        component = await _assembled_component(
            executor, reply={"component_id": "cmp_1", "revision": 1}, envelope=envelope
        )

    assert component is not None
    assert [warning["code"] for warning in component["provenance"]["warnings"]] == codes
    assert reads == [FrameRef.model_validate(derived)]
    logged = [record for record in caplog.records if derived["spec_id"] in record.getMessage()]
    assert bool(logged) is isinstance(served, DerivedUnread)
