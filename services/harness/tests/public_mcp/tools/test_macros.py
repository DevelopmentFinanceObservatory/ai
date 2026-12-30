"""The `run_steps` macros (`harness.public_mcp.tools.steps.macros`): the calls each sends over a
frame of a `/v2` dataset version, the `share_of_total` whole rule, the refusal of a frame
that holds no version, the path a refusal keeps, and how `frame_state` tells frames apart."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

import httpx2
import pytest
from analysis_mcp.server import mcp as analysis_mcp
from common.apis.client import LiveApisClient
from common.apis.frame_reference import read_saved_frame
from common.apis.parsers import DEFAULT_RETRY_AFTER_S
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.record_verdict import (
    RecordVerdict,
    Verdict,
    lookups_for_call,
)
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.materialisation.trace import MaterialisationTrace
from common.mcp.echoed_text import MAX_LABEL_CHARS
from common.mcp.meta_keys import REFUSAL_META_KEY, STEPS_META_KEY
from common.mcp.refusal import RefusalEnvelope, RetryMode
from common.mcp.refusal_result import refusal_result
from dfo_frame_grammar import Frame
from fastmcp.tools.base import ToolResult
from harness.public_mcp.catalogue import Catalogue, read_catalogue
from harness.public_mcp.combined import CHILDREN, HANDLERS
from harness.public_mcp.ops.executor import ChildExecutor, OpResult, op_result
from harness.public_mcp.ops.refusals import narrowed, public_envelope, public_message, stamped
from harness.public_mcp.ops.stated import PickRefusal, resolve
from harness.public_mcp.server.middleware import public_tool
from harness.public_mcp.tools.steps import macros
from harness.public_mcp.tools.steps import run as steps_run
from harness.public_mcp.tools.steps.macros import frame_state, macro_handlers
from harness.public_mcp.tools.steps.run import FrameNotHeld, FrameState, VersionFrame, run_steps
from mcp.types import TextContent
from testkit.apis_clients import only_v2_apis_requests
from testkit.derives import recording
from testkit.stub_transport import StubTransport

from ...support.public_mcp.public_mcp_macros import (
    DIGEST,
    ETH,
    PROVIDER,
    RECIPIENT,
    RENDERING,
    RecordingExecutor,
    ops_frame,
    rendering_record,
    state_source,
)
from ...support.public_mcp.public_mcp_server import (  # noqa: F401  # the autouse fixture
    COMBINED,
    serve_recorded_release,
)
from ...support.version_frames import AID_FRAME, TOTALS_FRAME, recorded_version_frames

WHOLE = {"spec_id": "ops_" + "9" * 32, "content_version": "ocv_" + "9" * 32}
_USA_SHARE = {"part": {"donor": "country/USA"}, "over": "donor"}
SHARE_ARGS = {"frame_ref": ETH, **_USA_SHARE}


async def _run(
    op: str,
    args: Mapping[str, Any],
    state: FrameState | None,
    executor: RecordingExecutor,
) -> OpResult:
    handler = macro_handlers(state_of=state_source(state))[op]
    return await handler(args, executor)


# ----------------------------------------------------------------------------
# Refusals


_VERSION_VIEW = {
    "coverage": ["2018", "2023"],
    "dimensions": [
        {"name": "stat_var", "values": ["dcid:Aid"], "total_count": 1},
        {"name": PROVIDER, "values": ["country/DEU", "country/USA"], "total_count": 2},
        {"name": RECIPIENT, "values": ["country/ETH"], "total_count": 1},
        {"name": f"{PROVIDER}_party_whole", "values": ["false", "true"], "total_count": 2},
        {"name": "provenance", "values": ["a", "b"], "total_count": 2},
    ],
}
_MACRO_VERB = {"top_n": "rank", "change_over": "growth", "total_by": "aggregate"}


@pytest.mark.parametrize(
    ("op", "args", "verb"),
    [
        ("top_n", {"frame_ref": ETH, "by": "donor", "n": 5}, "rank"),
        ("change_over", {"frame_ref": ETH, "by": "donor"}, "growth"),
        ("total_by", {"frame_ref": ETH}, "aggregate"),
        ("share_of_total", SHARE_ARGS, "share_of"),
    ],
)
async def test_every_macro_over_a_frame_with_no_version_refuses_naming_its_verb_and_sends_nothing(
    op: str, args: dict[str, Any], verb: str
) -> None:
    executor = RecordingExecutor()
    result = await _run(op, args, None, executor)

    assert result.op == op
    assert result.expansion == ()
    assert result.code == "facts_unavailable"
    assert (result.refusal or {})["fix"]["verb"] == verb
    message = (result.refusal or {})["message"]
    assert f"Call {verb} directly" in message
    assert f"describe op:{verb}" in message
    assert executor.calls == []


_ONE_DONOR_VIEW = {
    "dimensions": [
        {"name": "stat_var", "values": ["dcid:Aid"], "total_count": 1},
        {"name": PROVIDER, "values": ["country/USA"], "total_count": 1},
    ],
}


@pytest.mark.parametrize(
    ("op", "args", "code", "fix", "said"),
    [
        pytest.param(
            "total_by",
            {"by": ["recipient"]},
            "role_unresolved",
            {"columns": [PROVIDER, "time_period"]},
            '"recipient" names none of the columns this call can be over. Name the '
            "provider (financingProvider) or the period (time_period).",
            id="role-unresolved",
        ),
        pytest.param(
            "top_n",
            {"by": "donor", "window_end": 2019},
            "move_unstated",
            {"verb": "rank"},
            "window_end alone does not say where the ranking starts.",
            id="window-with-no-start",
        ),
        pytest.param(
            "change_over",
            {},
            "move_unstated",
            {"verb": "growth"},
            "This frame holds no calendar year to start from.",
            id="no-calendar-year",
        ),
    ],
)
async def test_a_macros_own_refusal_says_in_words_why(
    op: str, args: dict[str, Any], code: str, fix: dict[str, Any], said: str
) -> None:
    """A macro that sends no call says why in plain words, with no internal service name or
    bare refusal code."""
    executor = RecordingExecutor({"describe_frame": _ONE_DONOR_VIEW})
    result = await _run(op, {"frame_ref": ETH, **args}, VersionFrame(), executor)

    assert result.code == code
    assert (result.refusal or {})["fix"] == fix
    message = (result.refusal or {})["message"]
    assert said in message
    assert "dfo-apis" not in message
    assert not re.search(r"\{\w+\}", message)
    assert f" {result.code}" not in message
    assert [tool for tool, _ in executor.calls] == ["describe_frame"]


@pytest.mark.parametrize(
    ("columns", "column"),
    [([PROVIDER, "lender"], PROVIDER), (["lender"], "lender")],
    ids=["the-first-candidate", "a-later-candidate"],
)
def test_a_role_word_names_its_first_candidate_among_the_columns(
    columns: list[str], column: str
) -> None:
    assert resolve("creditor", columns) == column


async def test_change_over_refused_inside_its_expansion_names_the_verb_and_its_data() -> None:
    refusal = op_result(
        "growth",
        refusal_result(
            RefusalEnvelope(
                code="growth_gap_year",
                retry_mode=RetryMode.CORRECT_AND_RETRY,
                message="2015 holds no value.",
                fix={"window_start": "2016", "reason": "2015 holds no value"},
            )
        ),
    )
    executor = RecordingExecutor({"describe_frame": _VERSION_VIEW, "growth": refusal})
    args = {"frame_ref": ETH, "by": "donor", "window_start": "2015", "window_end": "2022"}
    result = await _run("change_over", args, VersionFrame(), executor)

    assert result.code == "growth_gap_year"
    assert result.op == "change_over"
    assert result.expansion == ("describe_frame", "growth")
    envelope = result.refusal or {}
    assert envelope["retry_mode"] == "correct_and_retry"
    assert envelope["fix"] == {"window_start": "2016", "verb": "growth"}
    stated = {
        "code": "growth_gap_year",
        "retry_mode": "correct_and_retry",
        "fix": {"window_start": "2016"},
    }
    written = public_envelope(narrowed("growth", stated, upstream_code=None), name="change_over")
    # The message names the verb `fix` adds.
    assert envelope["message"] == f"{written['message']} change_over calls growth."
    assert "2016" in envelope["message"]
    assert "2015 holds no value." not in result.text


async def test_a_rank_top_n_sends_refusing_names_the_rank_and_none_of_its_arguments() -> None:
    """The refused `rank` takes arguments `top_n` does not: the refusal names the verb
    to call directly and passes none of the rank's problems or arguments."""
    refusal = op_result(
        "rank",
        refusal_result(
            RefusalEnvelope(
                code="request_invalid",
                retry_mode=RetryMode.CORRECT_AND_RETRY,
                message="The arguments to rank do not match: rank_by is no column.",
                fix={
                    "tool": "rank",
                    "argument": "rank_by",
                    "problems": ["rank_by: no such column"],
                    "accepted": ["rank_by"],
                },
            )
        ),
    )
    executor = RecordingExecutor({"describe_frame": _VERSION_VIEW, "rank": refusal})

    result = await _run(
        "top_n", {"frame_ref": ETH, "by": "donor", "n": 5}, VersionFrame(), executor
    )

    envelope = result.refusal or {}
    assert envelope["fix"] == {"verb": "rank"}
    assert envelope["message"] == (
        public_message("rank", "request_invalid", name="top_n") + " top_n calls rank."
    )


async def test_a_refusal_no_corrected_call_mends_names_no_verb_to_call() -> None:
    """The verb refuses as DFO's own fault, so calling it directly mends nothing."""
    refusal = op_result(
        "rank",
        refusal_result(
            RefusalEnvelope(
                code="new_engine_code",
                retry_mode=RetryMode.CORRECT_AND_RETRY,
                message="rank refused.",
                fix={},
            )
        ),
    )
    executor = RecordingExecutor({"describe_frame": _VERSION_VIEW, "rank": refusal})

    result = await _run("top_n", {"frame_ref": ETH, "by": "donor"}, VersionFrame(), executor)

    envelope = result.refusal or {}
    assert (envelope["code"], envelope["retry_mode"]) == ("internal_error", "do_not_retry")
    assert envelope["fix"] == {}
    assert "rank" not in envelope["message"]


async def test_share_of_total_refused_reading_the_frame_names_no_child_tool() -> None:
    """The read of the frame's dimensions is no op `/mcp` lists, so its refusal names
    the macro alone, in its message and envelope."""
    refusal = op_result(
        "describe_frame",
        refusal_result(
            RefusalEnvelope(
                code="frame_unavailable",
                retry_mode=RetryMode.REFRESH_THEN_RETRY,
                message="describe_frame could not load the frame.",
                fix={"frame_ref": ETH},
            )
        ),
    )
    executor = RecordingExecutor({"describe_frame": refusal})

    result = await _run("share_of_total", SHARE_ARGS, VersionFrame(), executor)

    envelope = result.refusal or {}
    assert result.code == "frame_unavailable"
    assert envelope["message"] == (
        public_message("describe_frame", "frame_unavailable", name="share_of_total")
        + " share_of_total calls share_of."
    )
    assert envelope["fix"] == {"verb": "share_of"}


_EVERY_MACRO = pytest.mark.parametrize(
    ("op", "args"),
    [
        ("top_n", {"frame_ref": ETH, "by": "donor", "n": 5}),
        ("change_over", {"frame_ref": ETH, "by": "donor"}),
        ("total_by", {"frame_ref": ETH}),
        ("share_of_total", SHARE_ARGS),
    ],
)


@_EVERY_MACRO
@pytest.mark.parametrize(
    ("read", "code", "retry_mode", "retry_after_s", "next_step"),
    [
        (
            RecordVerdict(verdict=Verdict.RETRY, service="dfo-apis"),
            "service_unavailable",
            RetryMode.RETRY_AFTER_DELAY,
            DEFAULT_RETRY_AFTER_S,
            None,
        ),
        (FrameNotHeld(), "frame_not_held", RetryMode.CORRECT_AND_RETRY, None, "get_data"),
    ],
    ids=["retry", "not-held"],
)
async def test_every_macro_over_a_frame_whose_record_read_refuses_refuses_as_it_says(
    op: str,
    args: dict[str, Any],
    read: RecordVerdict | FrameNotHeld,
    code: str,
    retry_mode: RetryMode,
    retry_after_s: float | None,
    next_step: str | None,
) -> None:
    """A transient record read refuses retryably and a frame no longer held as such,
    pointing at get_data on the public envelope, never as a frame with no version,
    and the macro sends nothing."""
    executor = RecordingExecutor()
    result = await _run(op, args, read, executor)

    envelope = stamped(result.refusal or {}, kind="op", name=op, accepted=list(args))
    assert (
        envelope["code"],
        envelope["retry_mode"],
        envelope.get("retry_after_s"),
        envelope["fix"].get("next_step"),
    ) == (code, retry_mode.value, retry_after_s, next_step)
    if retry_after_s is not None:
        # The message states the service the read failed at and the wait in words.
        assert envelope["fix"]["service"] == "dfo-apis"
        assert "from the data service just now" in envelope["message"]
        assert f"Wait {retry_after_s:g} seconds, then repeat the call." in envelope["message"]
    assert executor.calls == []


# ----------------------------------------------------------------------------
# share_of_total


async def _hold(
    records: InMemoryMaterialisationStore, members: Mapping[str, tuple[str, str]]
) -> dict[str, Any]:
    """Store `ETH`'s rows, one for each donor of `members` with its kind and whole mark, and
    return the view `describe_frame` gives of them."""
    trace = MaterialisationTrace(
        upstream_trace={},
        options={},
        dataset_content_version=ETH["content_version"],
        v2_version=True,
        **ETH,
    )
    await records.put(FrameRef(**ETH), frame=_aid_from(members), trace=trace, writer="")
    cells = sorted({whole for _, whole in members.values()})
    return {
        "coverage": ["2022", "2022"],
        "dimensions": [
            {"name": PROVIDER, "values": list(members), "total_count": len(members)},
            {"name": f"{PROVIDER}_party_whole", "values": cells, "total_count": len(cells)},
        ],
    }


@pytest.mark.parametrize(
    ("tool", "frame"),
    [("rank", ETH), ("describe_frame", None)],
)
def test_a_result_names_the_frame_its_verbs_structured_content_names(
    tool: str, frame: dict[str, str] | None
) -> None:
    """An analysis verb's frame is the pair its `structuredContent` names, with no moves
    `_meta`; a read such as `describe_frame` names the frame it read and produces none."""
    result = op_result(tool, ToolResult(content="digest", structured_content=ETH, meta=None))

    assert result.frame_ref == frame


async def test_share_of_total_divides_by_a_filtered_whole_whose_moves_meta_is_none(
    records: InMemoryMaterialisationStore,
) -> None:
    """The filter's frame comes from its `structuredContent`; its moves `_meta`, which
    a fault leaves `None`, only feeds the `Next:` line."""
    filtered = ops_frame(7)
    view = await _hold(records, {**_PARTIES, "DAC": ("total", "true")})
    kept = ToolResult(content="filter digest", structured_content=filtered, meta=None)
    executor = RecordingExecutor({"describe_frame": view, "filter": op_result("filter", kept)})
    result = await _run("share_of_total", SHARE_ARGS, VersionFrame(), executor)

    assert result.ok
    assert executor.sent("share_of")[0]["denominator_frame_ref"] == filtered
    # The graph names no label for DAC here, so its id stays in the sentence.
    assert result.text.endswith("\nThe total is DAC, the group total the source publishes.")


async def test_share_of_total_takes_an_explicit_whole_over_any_in_the_frame(
    records: InMemoryMaterialisationStore,
) -> None:
    wholes = dict.fromkeys(("DAC", "AllDonors"), ("total", "true"))
    executor = RecordingExecutor({"describe_frame": await _hold(records, {**_PARTIES, **wholes})})
    result = await _run(
        "share_of_total", {**SHARE_ARGS, "whole_frame_ref": WHOLE}, VersionFrame(), executor
    )

    assert result.ok
    assert result.expansion == ("describe_frame", "share_of")
    assert executor.sent("share_of") == [
        {
            "frame_ref": ETH,
            "numerator_entity": {PROVIDER: "country/USA"},
            "denominator_frame_ref": WHOLE,
        }
    ]
    assert result.text.endswith("\nThe total is the frame passed as whole_frame_ref.")


@pytest.mark.parametrize("explicit", [True, False], ids=["explicit-whole", "marked-whole"])
@pytest.mark.parametrize(
    ("state", "code"), [(None, "facts_unavailable"), (FrameNotHeld(), "frame_not_held")]
)
async def test_share_of_total_refuses_a_whole_frame_that_holds_no_version(
    records: InMemoryMaterialisationStore, explicit: bool, state: FrameState | None, code: str
) -> None:
    """The frame that divides is read as the part's is, the part's first."""
    read: list[Mapping[str, str]] = []

    async def state_of(frame: Mapping[str, str]) -> FrameState | None:
        read.append(dict(frame))
        return VersionFrame() if frame == ETH else state

    view = await _hold(records, {**_PARTIES, "DAC": ("total", "true")})
    executor = RecordingExecutor({"describe_frame": view})
    args = {**SHARE_ARGS, "whole_frame_ref": WHOLE} if explicit else SHARE_ARGS
    result = await macro_handlers(state_of=state_of)["share_of_total"](args, executor)

    assert result.code == code
    assert read == [ETH, WHOLE if explicit else ops_frame(2)]
    assert executor.sent("share_of") == []


# ----------------------------------------------------------------------------
# Inside run_steps


@pytest.fixture
async def catalogue() -> Catalogue:
    return await read_catalogue(CHILDREN, shape=public_tool)


async def test_a_refused_macro_step_names_its_op_and_the_verb_in_the_plan(
    catalogue: Catalogue,
) -> None:
    refusal = op_result(
        "growth",
        refusal_result(
            RefusalEnvelope(
                code="growth_gap_year",
                retry_mode=RetryMode.CORRECT_AND_RETRY,
                message="2015 holds no value.",
                fix={},
            )
        ),
    )
    ranked = op_result("rank", ToolResult(content="digest", structured_content=ops_frame(1)))
    plan = {
        "steps": [
            {"id": "t", "op": "top_n", "args": {"frame_ref": ETH, "by": "donor", "n": 5}},
            {
                "id": "g",
                "op": "change_over",
                "args": {"frame_ref": ETH, "window_start": "2015", "window_end": "2022"},
            },
        ]
    }
    result = await run_steps(
        plan,
        catalogue=catalogue,
        handlers=macro_handlers(state_of=state_source(VersionFrame())),
        executor=RecordingExecutor(
            {"describe_frame": _VERSION_VIEW, "growth": refusal, "rank": ranked}
        ),
    )

    assert (result.meta or {})[STEPS_META_KEY] == [
        {
            "id": "t",
            "op": "top_n",
            "state": "ok",
            "code": None,
            "expansion": ["rank"],
            "handle": ops_frame(1),
        },
        {
            "id": "g",
            "op": "change_over",
            "state": "refused",
            "code": "growth_gap_year",
            "expansion": ["growth"],
            "handle": None,
        },
    ]
    text = result.content[0].text
    message = public_message("growth", "growth_gap_year", name="change_over")
    assert f"\n- g (change_over) refused: {message} change_over calls growth.\n" in text
    envelope = result.structured_content
    assert envelope is not None
    assert [(s["id"], s["fix"]) for s in envelope["steps"]] == [
        (
            "g",
            {
                "op": "change_over",
                "accepted": ["frame_ref", "window_start", "window_end", "by", "change"],
                "verb": "growth",
            },
        )
    ]
    # A plan with a step that did not end `ok` is an error, which names the steps that
    # did, so a retry resends only the others.
    assert result.is_error is True
    assert result.structured_content == envelope
    assert envelope["code"] == "growth_gap_year"
    assert set(envelope["completed"]) == {"t"}
    assert envelope["fix"] == {"resend": ["g"]}
    assert (result.meta or {})[REFUSAL_META_KEY]["code"] == "growth_gap_year"


# ----------------------------------------------------------------------------
# What a frame holds


@pytest.mark.parametrize("held", [False, True], ids=["fetched", "of-an-earlier-step"])
async def test_a_frame_of_a_v2_version_is_told_apart_and_reads_no_snapshot(
    apis: Any, records: InMemoryMaterialisationStore, monkeypatch: pytest.MonkeyPatch, held: bool
) -> None:
    """A frame the store holds with no mint record under a trace naming a `/v2` version was
    read from that version, whether `get_data` fetched it or an earlier step computed it. No
    snapshot is read."""
    requested = apis({})

    async def get_trace(ref: FrameRef) -> MaterialisationTrace | None:
        return MaterialisationTrace(
            upstream_trace={},
            spec_id=ref.spec_id,
            content_version=ref.content_version,
            dataset_content_version=ETH["content_version"],
            v2_version=True,
        )

    monkeypatch.setattr(records, "get_trace", get_trace)
    pair = (RENDERING["spec_id"], RENDERING["content_version"])
    token = steps_run._STEP_FRAMES.set({pair} if held else None)
    try:
        assert await frame_state(RENDERING) == VersionFrame()
    finally:
        steps_run._STEP_FRAMES.reset(token)
    assert requested == []


@pytest.mark.parametrize("held", [False, True], ids=["passed-in", "of-an-earlier-step"])
async def test_a_stored_calculation_is_read_as_a_version_with_no_request(
    apis: Any, held: bool
) -> None:
    requested = apis({})
    token = steps_run._STEP_FRAMES.set(
        {(WHOLE["spec_id"], WHOLE["content_version"])} if held else None
    )
    try:
        assert await frame_state(WHOLE) == VersionFrame()
    finally:
        steps_run._STEP_FRAMES.reset(token)
    assert requested == []


async def test_a_macro_over_an_earlier_steps_frame_that_holds_no_version_refuses(
    catalogue: Catalogue, apis: Any, records: InMemoryMaterialisationStore
) -> None:
    """The step answered a frame the store holds no version of, so no version is read for it."""
    apis({})
    made = RENDERING
    filtered = OpResult(
        op="filter",
        content=[TextContent(type="text", text="filter digest")],
        frame_ref=made,
        expansion=("filter",),
    )
    executor = RecordingExecutor({"filter": filtered, "describe_frame": _VERSION_VIEW})
    plan = {
        "steps": [
            {"id": "f", "op": "filter", "args": {"frame_ref": ETH}},
            {"id": "t", "op": "top_n", "args": {"frame_ref": "f", "by": "donor"}},
        ]
    }
    result = await run_steps(
        plan,
        catalogue=catalogue,
        handlers={**HANDLERS, **macro_handlers(state_of=frame_state)},
        executor=executor,
    )

    accounts = {step["id"]: step for step in (result.meta or {})[STEPS_META_KEY]}
    assert accounts["f"]["handle"] == made
    assert accounts["t"]["code"] == "facts_unavailable"
    assert [tool for tool, _ in executor.calls] == ["filter"]


_NEWEST = {"anchor": "latest", "offset": 0}


@pytest.mark.parametrize(
    ("op", "args", "sent"),
    [
        pytest.param(
            "top_n",
            {"by": "donor", "n": 5},
            {
                "rank_by": [PROVIDER],
                "window_start": _NEWEST,
                "window_end": _NEWEST,
                "limit": 5,
            },
            id="top-n-of-the-latest-year",
        ),
        pytest.param(
            "top_n",
            {"by": "recipient", "window_start": 2019, "place_level": "Country"},
            {
                "rank_by": [RECIPIENT],
                "window_start": "2019",
                "window_end": _NEWEST,
                "limit": 10,
                "aggregation": "sum",
                "place_level": "Country",
            },
            id="top-n-from-a-year-to-the-latest",
        ),
        pytest.param(
            "top_n",
            {"by": "donor", "window_start": 2019, "window_end": "2019"},
            {"rank_by": [PROVIDER], "window_start": "2019", "window_end": "2019", "limit": 10},
            id="top-n-of-one-year",
        ),
        pytest.param(
            "change_over",
            {},
            {
                "entity_by": [PROVIDER],
                "window_start": "2018",
                "window_end": _NEWEST,
                "change": "relative",
            },
            id="change-since-the-first-year",
        ),
        pytest.param(
            "total_by",
            {"by": ["time_period", "recipient"]},
            {"group_by": [RECIPIENT, "time_period"], "aggregation": "sum"},
            id="total-by-side-and-period",
        ),
        pytest.param(
            "total_by",
            {},
            {"group_by": ["time_period"], "aggregation": "sum"},
            id="total-by-period",
        ),
        pytest.param(
            "total_by",
            {"by": ["donor", "recipient", "donor"], "place_level": "Country"},
            {
                "group_by": [PROVIDER, RECIPIENT, "time_period"],
                "aggregation": "sum",
                "place_level": "Country",
            },
            id="total-by-two-sides-at-one-place-level",
        ),
        pytest.param(
            "change_over",
            {"by": "recipient", "window_start": "2019", "window_end": "2022", "change": "absolute"},
            {
                "entity_by": [RECIPIENT],
                "window_start": "2019",
                "window_end": "2022",
                "change": "absolute",
            },
            id="absolute-change-of-one-side-over-a-window",
        ),
        pytest.param(
            "share_of_total",
            {"part": {"donor": "country/USA"}, "over": "donor", "whole_frame_ref": WHOLE},
            {"numerator_entity": {PROVIDER: "country/USA"}, "denominator_frame_ref": WHOLE},
            id="share-of-a-frame",
        ),
    ],
)
async def test_a_macro_over_a_v2_frame_sends_one_call_written_from_its_dimensions(
    op: str, args: dict[str, Any], sent: dict[str, Any]
) -> None:
    executor = RecordingExecutor({"describe_frame": _VERSION_VIEW})

    result = await _run(op, {"frame_ref": ETH, **args}, VersionFrame(), executor)

    assert result.ok
    verb = {**_MACRO_VERB, "share_of_total": "share_of"}[op]
    assert executor.calls == [
        ("describe_frame", {"frame_ref": ETH}),
        (verb, {"frame_ref": ETH, **sent}),
    ]
    assert result.expansion == ("describe_frame", verb)


async def test_change_over_a_v2_frame_of_one_series_is_over_no_side() -> None:
    executor = RecordingExecutor({"describe_frame": _ONE_DONOR_VIEW})
    args = {"frame_ref": ETH, "window_start": "2016", "window_end": "2022"}

    await _run("change_over", args, VersionFrame(), executor)

    [growth] = executor.sent("growth")
    assert growth["entity_by"] == []


@pytest.mark.parametrize("frame", [ETH, WHOLE], ids=["stored-spec", "stored-calculation"])
async def test_a_saved_frame_macro_uses_v2_children_with_the_original_pair(
    frame: dict[str, str],
    records: InMemoryMaterialisationStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if frame == ETH:
        await records.put_mint_record(rendering_record(frame, DIGEST))
    executor = RecordingExecutor({"describe_frame": _VERSION_VIEW})

    with only_v2_apis_requests() as paths:
        result = await macro_handlers(state_of=frame_state)["total_by"](
            {"frame_ref": frame, "by": ["donor"]}, executor
        )

    assert result.ok
    assert executor.sent("describe_frame") == [{"frame_ref": frame}]
    assert executor.sent("aggregate")[0]["frame_ref"] == frame
    assert paths == []


async def test_top_n_over_a_v2_frame_refuses_a_window_with_no_start() -> None:
    """The frame states no first year to count from, and a ranking of the end alone would read
    as one of a span."""
    executor = RecordingExecutor({"describe_frame": _VERSION_VIEW})
    args = {"frame_ref": ETH, "by": "donor", "window_end": 2019}

    result = await _run("top_n", args, VersionFrame(), executor)

    assert result.code == "move_unstated"
    assert (result.refusal or {})["fix"]["verb"] == "rank"
    assert "window_start" in (result.refusal or {})["message"]
    assert executor.sent("rank") == []


@pytest.mark.parametrize("by", [None, "sector"])
async def test_change_over_a_v2_frame_sums_several_measures_first(by: str | None) -> None:
    """Without `by` the measures are added up, and with a column that tells them apart kept."""
    measures = {"values": ["dcid:Health", "dcid:Water"], "total_count": 2}
    view = {
        **_VERSION_VIEW,
        "dimensions": [
            {"name": "stat_var", **measures},
            {"name": "stat_var_crsPurpose", **measures},
            {"name": PROVIDER, "values": ["country/DEU"], "total_count": 1},
            {"name": RECIPIENT, "values": ["country/ETH", "country/KEN"], "total_count": 2},
        ][: 4 if by is None else 3],
    }
    column = [RECIPIENT] if by is None else ["stat_var_crsPurpose"]
    executor = RecordingExecutor({"describe_frame": view})

    result = await _run("change_over", {"frame_ref": ETH, "by": by}, VersionFrame(), executor)

    assert result.ok
    assert executor.sent("aggregate") == [
        {"frame_ref": ETH, "group_by": [*column, "time_period"], "aggregation": "sum"}
    ]
    [growth] = executor.sent("growth")
    assert growth["entity_by"] == column
    assert growth["frame_ref"] == ops_frame(2)


@pytest.mark.parametrize(
    ("op", "by"),
    [("top_n", "place"), ("change_over", "place"), ("change_over", ""), ("total_by", ["place"])],
)
async def test_a_macro_over_a_v2_frame_refuses_a_side_the_frame_lacks(op: str, by: Any) -> None:
    executor = RecordingExecutor({"describe_frame": _VERSION_VIEW})

    result = await _run(op, {"frame_ref": ETH, "by": by}, VersionFrame(), executor)

    assert result.code == "role_unresolved"
    assert result.op == op
    period = ["time_period"] if op == "total_by" else []
    assert (result.refusal or {})["fix"]["columns"] == [PROVIDER, RECIPIENT, *period]
    assert [tool for tool, _ in executor.calls] == ["describe_frame"]


def _aid_from(members: Mapping[str, tuple[str, str]]) -> Frame:
    """One donor row for each of `members`, with the kind and whole mark `get_data` gives it."""
    kind_column, whole_column = f"{PROVIDER}_party_kind", f"{PROVIDER}_party_whole"
    return Frame.build(
        role_keys=[PROVIDER, kind_column, whole_column],
        rows=[
            {
                "stat_var": "dcid:Aid",
                PROVIDER: member,
                kind_column: kind,
                whole_column: whole,
                "time_period": "2022",
                "value": 1.0,
            }
            for member, (kind, whole) in members.items()
        ],
    )


_PARTIES = {"country/DEU": ("party", "false"), "country/USA": ("party", "false")}
_PART_OF_WHOLE = {"DACEUMembers": ("total", "false")}


@pytest.mark.parametrize(
    ("wholes", "says"),
    [
        (
            [],
            "The total is the sum of every provider in the data, leaving out group totals, so it "
            "can differ from the total the source publishes.",
        ),
        (["DAC"], "The total is DAC, the group total the source publishes."),
        (["AllDonors", "DAC"], "2 whole totals"),
    ],
    ids=["none", "one", "several"],
)
async def test_share_of_total_over_a_v2_frame_divides_by_the_total_version_1_divided_by(
    records: InMemoryMaterialisationStore, wholes: list[str], says: str
) -> None:
    """A published whole total divides where the frame marks one, kept by its member, since a
    derived dataset filters by members; the parties' sum divides where it marks none, and the
    answer says which. A total of some of the parties is no whole."""
    marked = {**_PARTIES, **_PART_OF_WHOLE, **dict.fromkeys(wholes, ("total", "true"))}
    view = await _hold(records, marked)
    executor = RecordingExecutor({"describe_frame": view})

    result = await _run(
        "share_of_total", {"frame_ref": ETH, **_USA_SHARE}, VersionFrame(), executor
    )

    part = {"frame_ref": ETH, "numerator_entity": {PROVIDER: "country/USA"}}
    keep = {"kind": "category_match", "column": PROVIDER, "values": wholes}
    assert executor.sent("filter") == (
        [{"frame_ref": ETH, "predicates": [keep]}] if len(wholes) == 1 else []
    )
    assert (
        executor.sent("share_of")
        == {
            0: [part],
            1: [{**part, "denominator_frame_ref": ops_frame(2)}],
            2: [],
        }[len(wholes)]
    )
    assert (
        result.expansion
        == {
            0: ("describe_frame", "share_of"),
            1: ("describe_frame", "filter", "share_of"),
            2: ("describe_frame",),
        }[len(wholes)]
    )
    if len(wholes) > 1:
        assert result.code == "whole_ambiguous"
        assert says in (result.refusal or {})["message"]
        assert (result.refusal or {})["fix"]["wholes"] == wholes
    else:
        assert result.ok
        assert result.text.endswith(f"\n{says}")


async def test_saved_share_reads_the_certified_local_rows_without_legacy_file(
    records: InMemoryMaterialisationStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    await records.put(
        FrameRef(**ETH),
        frame=_aid_from({**_PARTIES, "DAC": ("total", "true")}),
        trace=MaterialisationTrace(
            upstream_trace={},
            v2_version=True,
            dataset_content_version=ETH["content_version"],
            **ETH,
        ),
        writer="",
    )

    async def no_legacy_file(*_args: Any) -> None:
        pytest.fail("a certified frame cannot read the legacy artifact")

    async def unchanged_label(value: str, _: str) -> str:
        return value

    from harness.cards.charts import rows as chart_rows  # noqa: PLC0415 -- probe the available reader

    if hasattr(chart_rows, "derived_file"):
        monkeypatch.setattr(chart_rows, "derived_file", no_legacy_file)
    monkeypatch.setattr(macros, "_label", unchanged_label)
    asked: list[str] = []
    reference = (
        f"/internal/presentation/datasets/{WHOLE['spec_id']}"
        f"/versions/{WHOLE['content_version']}/reference"
    )

    def reply(request: httpx2.Request) -> httpx2.Response:
        asked.append(request.url.path)
        assert request.url.path == reference
        assert request.headers["x-dfo-principal"] == "refresh"
        return httpx2.Response(
            200, json={"dataset": ETH["spec_id"], "version": ETH["content_version"]}
        )

    class WithDrawing(RecordingExecutor):
        async def call(self, tool: str, arguments: Mapping[str, Any]) -> OpResult:
            if tool == "describe_frame":
                await read_saved_frame(
                    client, FrameRef(**WHOLE), headers={"x-dfo-principal": "refresh"}
                )
            return await super().call(tool, arguments)

    executor = WithDrawing(
        {
            "describe_frame": {
                "dimensions": [
                    {"name": PROVIDER, "values": [*list(_PARTIES), "DAC"]},
                    {"name": f"{PROVIDER}_party_whole", "values": ["true", "false"]},
                ]
            }
        }
    )
    async with LiveApisClient(
        base_url="http://apis.test", transport=StubTransport(reply, apis="http://apis.test")
    ) as client:
        with lookups_for_call(), only_v2_apis_requests():
            result = await _run(
                "share_of_total", {"frame_ref": WHOLE, **_USA_SHARE}, VersionFrame(), executor
            )

    assert result.ok, result.text
    assert asked == [reference]
    assert executor.sent("filter") == [
        {
            "frame_ref": WHOLE,
            "predicates": [{"kind": "category_match", "column": PROVIDER, "values": ["DAC"]}],
        }
    ]


@pytest.mark.parametrize("word", ["donor", "Provider", "creditor"])
async def test_rank_takes_the_role_words_of_the_macros(word: str) -> None:
    executor = RecordingExecutor({"describe_frame": _VERSION_VIEW})

    await HANDLERS["rank"]({"frame_ref": ETH, "rank_by": [word], "limit": 5}, executor)

    assert executor.sent("rank") == [{"frame_ref": ETH, "rank_by": [PROVIDER], "limit": 5}]


async def test_rank_refuses_a_role_word_the_frame_has_no_column_for() -> None:
    executor = RecordingExecutor({"describe_frame": _VERSION_VIEW})

    result = await HANDLERS["rank"]({"frame_ref": ETH, "rank_by": ["place"]}, executor)

    assert result.code == "role_unresolved"
    assert executor.sent("rank") == []


class _OverRecordedVersions:
    """analysis-mcp in process, with the view a macro reads first taken from `view`."""

    def __init__(self, view: Mapping[str, Any]) -> None:
        self._child = ChildExecutor(servers=(analysis_mcp,))
        self._reading = RecordingExecutor({"describe_frame": view})

    async def call(self, tool: str, arguments: Mapping[str, Any]) -> OpResult:
        reads = tool == "describe_frame"
        return await (self._reading if reads else self._child).call(tool, arguments)


@pytest.mark.parametrize(
    ("op", "frame", "args", "name", "said"),
    [
        ("total_by", AID_FRAME, {"by": ["recipient"]}, "call_aggregate", "country/GHA, 2018"),
        (
            "change_over",
            TOTALS_FRAME,
            {"window_start": {"anchor": "latest", "offset": -3}},
            "call_growth",
            "2022",
        ),
        (
            "top_n",
            TOTALS_FRAME,
            {
                "by": "recipient",
                "n": 3,
                "window_start": {"anchor": "latest", "offset": -2},
                "window_end": {"anchor": "latest", "offset": 0},
            },
            "call_rolling_rank",
            "2022",
        ),
    ],
)
async def test_a_macro_over_a_v2_frame_answers_the_derived_dataset(
    op: str, frame: dict[str, str], args: dict[str, Any], name: str, said: str
) -> None:
    """The macro, analysis-mcp's verb and dfo-apis' recorded build, one after the other: the
    result is a `/v2` dataset version, which the next step reads by the same pair."""
    view = {
        **_VERSION_VIEW,
        "dimensions": [
            {"name": PROVIDER, "values": ["country/DEU", "country/USA"], "total_count": 2},
            {"name": RECIPIENT, "values": ["country/GHA", "country/KEN"], "total_count": 2},
        ][frame == TOTALS_FRAME :],
    }
    with only_v2_apis_requests() as paths:
        async with recorded_version_frames():
            handler = macro_handlers(state_of=frame_state)[op]
            result = await handler({"frame_ref": frame, **args}, _OverRecordedVersions(view))

            held = recording(name)
            assert result.ok, result.text
            assert result.frame_ref is not None
            assert (result.frame_ref["spec_id"], result.frame_ref["content_version"]) == (
                held.dataset_id,
                held.version_id,
            )
            assert said in result.text
            assert await frame_state(result.frame_ref) == VersionFrame()
    assert "/v2/datasets" in paths
    assert "/internal/graph/nodes" in paths


def test_an_unresolved_side_word_is_echoed_capped() -> None:
    refusal = resolve("x" * 5000, [PROVIDER])

    assert isinstance(refusal, PickRefusal)
    assert "...(truncated)" in refusal.message
    assert len(refusal.message) < MAX_LABEL_CHARS + 200
