"""The `run_steps` macros (`harness.public_mcp.tools.steps.macros`): the stated call each selects from
the frame's move facts (`harness.public_mcp.ops.stated.choose`), the `share_of_total` whole
rule, the path a refusal keeps, and where `stated_facts` reads the facts."""

from __future__ import annotations

import logging
import re
from collections import Counter
from collections.abc import Callable, Mapping
from typing import Any, cast

import httpx2
import pytest
from analysis_mcp.frames.seed import seed_fixture_store
from analysis_mcp.runner.legacy.tree import root_node
from analysis_mcp.server import mcp as analysis_mcp
from common.apis.client import LiveApisClient
from common.apis.frame_reference import read_saved_frame
from common.apis.move_facts import MoveFacts
from common.apis.parsers import DEFAULT_RETRY_AFTER_S
from common.materialisation.frame_name import frame_ref_for
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.mint_record import MintRecord
from common.materialisation.records.record_lookup import FrameNotNamed, set_record_lookup
from common.materialisation.records.record_verdict import (
    RecordVerdict,
    Verdict,
    lookups_for_call,
    verdict_of,
)
from common.materialisation.stores.holder import frame_mint_record
from common.materialisation.stores.holder import get_store as get_frame_store
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.materialisation.trace import MaterialisationTrace
from common.mcp.echoed_text import MAX_LABEL_CHARS
from common.mcp.meta_keys import REFUSAL_META_KEY, STEPS_META_KEY
from common.mcp.refusal import RefusalEnvelope, RetryMode
from common.mcp.refusal_result import refusal_result
from common.moves.rules import FrameFacts, moves_meta
from data_mcp.settings import Settings as DataSettings
from data_mcp.upstream import holder as client_holder
from dfo_frame_grammar import Frame
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
from fastmcp.tools.base import ToolResult
from harness.public_mcp.catalogue import Catalogue, read_catalogue
from harness.public_mcp.combined import CHILDREN, HANDLERS
from harness.public_mcp.ops.executor import ChildExecutor, OpResult, op_result, verb_handler
from harness.public_mcp.ops.refusals import narrowed, public_envelope, public_message, stamped
from harness.public_mcp.ops.stated import PickRefusal, _phrase, resolve
from harness.public_mcp.server.middleware import public_tool
from harness.public_mcp.server.parent import _RecordReads
from harness.public_mcp.tools.steps import macros
from harness.public_mcp.tools.steps import run as steps_run
from harness.public_mcp.tools.steps.macros import macro_handlers, stated_facts
from harness.public_mcp.tools.steps.run import FrameNotHeld, StatedFacts, VersionFrame, run_steps
from harness.server import create_app
from harness.settings import Settings
from mcp.types import TextContent
from testkit.apis_clients import only_v2_apis_requests
from testkit.derives import recording
from testkit.stub_transport import StubTransport
from testkit.v2_contract import problem_response

from ...support.public_mcp.move_facts_cases import move_facts_cases
from ...support.public_mcp.public_mcp_macros import (
    DIGEST,
    ETH,
    PROVIDER,
    RECIPIENT,
    RENDERING,
    RecordingExecutor,
    apis_path,
    facts_source,
    ops_frame,
    oracle_runs,
    rendering_record,
    snapshot_body,
    snapshot_entry,
    stated_move_facts,
)
from ...support.public_mcp.public_mcp_server import (  # noqa: F401  # the autouse fixture
    COMBINED,
    serve_recorded_release,
)
from ...support.version_frames import AID_FRAME, TOTALS_FRAME, recorded_version_frames

TOKEN = "test-token"
_LOGGER = logging.getLogger(__name__)
WHOLE = {"spec_id": "ops_" + "9" * 32, "content_version": "ocv_" + "9" * 32}
SHARE_ARGS = {"frame_ref": ETH, "part": {"donor": "country/USA"}, "over": "donor"}


async def _run(
    op: str,
    args: Mapping[str, Any],
    facts: StatedFacts | None,
    executor: RecordingExecutor,
) -> OpResult:
    handler = macro_handlers(facts_of=facts_source(facts))[op]
    return await handler(args, executor)


# ----------------------------------------------------------------------------
# Every macro sends a stated call that runs, or nothing


# Role words, the frame's columns, a column also a role word, a column no role names,
# the period, and a word naming nothing.
_WORDS = (
    "donor",
    "Recipient",
    "creditor",
    "lender",
    PROVIDER,
    RECIPIENT,
    "channel",
    "time_period",
    "junk",
)
# The model's choices each macro is run with: one word, none, duplicates and two sides.
_CHOICES: dict[str, list[dict[str, Any]]] = {
    "top_n": [{"by": word} for word in _WORDS],
    "change_over": [{}, *({"by": word} for word in _WORDS)],
    "total_by": [
        {},
        {"by": []},
        *({"by": [word]} for word in _WORDS),
        {"by": ["donor", "donor"]},
        {"by": ["donor", PROVIDER]},
        {"by": [PROVIDER, RECIPIENT]},
        {"by": ["donor", "time_period"]},
        {"by": ["time_period", "time_period"]},
    ],
}
_MACRO_VERB = {"top_n": "rank", "change_over": "growth", "total_by": "aggregate"}


async def test_every_macro_sends_nothing_or_one_stated_call_that_runs() -> None:
    """Over seeded facts payloads, malformed ones included, `top_n`, `change_over` and
    `total_by` with no window and no `place_level` either refuse having sent nothing, or
    send exactly one call that the raw facts state and say runs (`oracle_runs`)."""
    faults: list[tuple[str, dict[str, Any], Any]] = []
    sent: Counter[str] = Counter()
    for case in move_facts_cases(seed=47, count=600):
        payload = case.payload
        facts = MoveFacts.model_validate(payload)
        runs = oracle_runs(payload)
        for op, choices in _CHOICES.items():
            for choice in choices:
                executor = RecordingExecutor()
                await _run(op, {"frame_ref": ETH, **choice}, facts, executor)
                if not executor.calls:
                    sent["nothing"] += 1
                    continue
                calls = [
                    (tool, {k: v for k, v in arguments.items() if k not in ("frame_ref", "limit")})
                    for tool, arguments in executor.calls
                ]
                if len(calls) != 1 or calls[0][0] != _MACRO_VERB[op] or calls[0] not in runs:
                    faults.append((op, choice, calls))
                sent[op] += 1

    assert faults == [], f"{len(faults)} faults, the first {faults[:3]}"
    assert all(sent[key] > 0 for key in (*_CHOICES, "nothing")), sent


# ----------------------------------------------------------------------------
# top_n


@pytest.mark.parametrize("additive", [True, False])
async def test_top_n_is_the_stated_rank_and_sums_only_additive_values(additive: bool) -> None:
    executor = RecordingExecutor()
    result = await _run(
        "top_n",
        {"frame_ref": ETH, "by": "donor", "n": 5},
        stated_move_facts(additive=additive),
        executor,
    )

    assert result.ok
    assert result.expansion == ("rank",)
    assert executor.sent("rank") == [
        {
            "frame_ref": ETH,
            "rank_by": [PROVIDER],
            **({"aggregation": "sum"} if additive else {}),
            "window_start": "2023",
            "window_end": "2023",
            "limit": 5,
        }
    ]


@pytest.mark.parametrize(
    ("op", "args", "verb"),
    [
        ("top_n", {"frame_ref": ETH, "by": "donor", "n": 5}, "rank"),
        ("change_over", {"frame_ref": ETH, "by": "donor"}, "growth"),
        ("total_by", {"frame_ref": ETH}, "aggregate"),
        ("share_of_total", SHARE_ARGS, "share_of"),
    ],
)
async def test_every_macro_without_facts_refuses_naming_its_verb_and_sends_nothing(
    op: str, args: dict[str, Any], verb: str
) -> None:
    """A frame whose facts cannot be read states no call, so no macro sends one, even
    `top_n`, which would otherwise rank without the stated aggregation."""
    executor = RecordingExecutor()
    result = await _run(op, args, None, executor)

    assert result.code == "facts_unavailable"
    assert (result.refusal or {})["fix"]["verb"] == verb
    message = (result.refusal or {})["message"]
    assert f"Call {verb} directly" in message
    assert f"describe op:{verb}" in message
    assert executor.calls == []


@pytest.mark.parametrize(
    ("op", "args", "facts", "said"),
    [
        pytest.param(
            "total_by",
            {},
            stated_move_facts(additive=None),
            "values add up across its places and parties is not recorded",
            id="additivity-unknown",
        ),
        pytest.param(
            "total_by",
            {},
            stated_move_facts(checked=False),
            "Which totals run over this frame was not checked",
            id="sums-unchecked",
        ),
        pytest.param(
            "total_by",
            {"by": ["donor", "recipient"]},
            stated_move_facts(),
            "Whether a total by provider, recipient, and period runs",
            id="two-sides",
        ),
        pytest.param(
            "change_over",
            {},
            stated_move_facts(growth=False),
            "Whether a growth calculation runs",
            id="no-growth",
        ),
        pytest.param(
            "top_n",
            {"by": "recipient"},
            stated_move_facts(rank_code="coverage_insufficient"),
            "A ranking of recipients over this frame was refused. Too few cells",
            id="stated-code",
        ),
        pytest.param(
            "top_n",
            {"by": "recipient"},
            stated_move_facts(rank_code="place_levels_mixed"),
            "Set place_level to keep one level of place, or call rank directly.",
            id="mixed-levels",
        ),
        pytest.param(
            "top_n",
            {"by": "recipient"},
            stated_move_facts(rank_code="upstream_error"),
            "A ranking of recipients over this frame was refused.",
            id="row-with-a-retry-placeholder",
        ),
        pytest.param(
            "total_by",
            {"by": ["recipient"]},
            stated_move_facts(roles=((PROVIDER, 30),)),
            '"recipient" names none of the columns this call can be over. Name the '
            "provider (financingProvider) or the period (time_period).",
            id="role-unresolved",
        ),
    ],
)
async def test_a_macros_stated_refusal_says_in_words_why_and_what_to_call(
    op: str, args: dict[str, Any], facts: MoveFacts, said: str
) -> None:
    """A macro refused by the frame's stated facts says why in plain words, with no
    internal service name or bare refusal code, and names the verb its `fix` holds."""
    result = await _run(op, {"frame_ref": ETH, **args}, facts, RecordingExecutor())

    refusal = result.refusal or {}
    message = refusal["message"]
    assert said in message
    assert "dfo-apis" not in message
    assert not re.search(r"\{\w+\}", message)
    assert result.code is None or f" {result.code}" not in message
    if (verb := refusal["fix"].get("verb")) is not None:
        assert f"all {verb} directly" in message


@pytest.mark.parametrize(
    ("window", "sent", "code"),
    [
        ({}, ("2023", "2023"), None),
        ({"window_start": "2023", "window_end": "2023"}, ("2023", "2023"), None),
        ({"window_end": 2023}, ("2023", "2023"), None),
        ({"window_start": "2018", "window_end": "2022"}, None, "move_unstated"),
        ({"window_start": {"anchor": "latest", "offset": 0}}, None, "move_unstated"),
    ],
)
async def test_top_n_narrows_only_inside_the_stated_window(
    window: dict[str, Any], sent: tuple[str, str] | None, code: str | None
) -> None:
    executor = RecordingExecutor()
    result = await _run(
        "top_n", {"frame_ref": ETH, "by": PROVIDER, **window}, stated_move_facts(), executor
    )

    assert result.code == code
    if sent is None:
        assert executor.calls == []
        assert (result.refusal or {})["fix"] == {
            "verb": "rank",
            "window_start": "2023",
            "window_end": "2023",
        }
    else:
        [rank] = executor.sent("rank")
        assert (rank["window_start"], rank["window_end"], rank["aggregation"]) == (*sent, "sum")


@pytest.mark.parametrize(
    ("op", "args", "facts", "code"),
    [
        pytest.param(
            "top_n",
            {"frame_ref": ETH, "by": "donor"},
            stated_move_facts(rank_code="stat_var_unresolved"),
            "stat_var_unresolved",
            id="top-n-stated-rank-refuses",
        ),
        pytest.param(
            "change_over",
            {"frame_ref": ETH, "by": "donor"},
            stated_move_facts(growth_code="growth_gap_year"),
            "growth_gap_year",
            id="change-over-stated-growth-refuses",
        ),
        pytest.param(
            "change_over",
            {"frame_ref": ETH, "by": "recipient"},
            stated_move_facts(),
            "role_unresolved",
            id="change-over-stated-growth-over-another-side",
        ),
        pytest.param(
            "change_over",
            {"frame_ref": ETH, "by": ""},
            stated_move_facts(),
            "role_unresolved",
            id="change-over-empty-side-names-none",
        ),
    ],
)
async def test_a_macro_refuses_a_stated_call_that_refuses_or_is_over_another_side(
    op: str, args: dict[str, Any], facts: MoveFacts, code: str
) -> None:
    """A stated call that refuses is no call the macro sends, and a side no stated call
    of the macro's verb is over names none of the columns the facts state it over."""
    executor = RecordingExecutor()
    result = await _run(op, args, facts, executor)

    assert result.code == code
    assert executor.calls == []
    assert result.op == op


@pytest.mark.parametrize(
    ("stated", "sent", "mode", "direct"),
    [
        ("snapshot_not_found", "frame_not_held", "correct_and_retry", True),
        ("verify_not_permitted", "forbidden", "do_not_retry", False),
        ("new_engine_code", "internal_error", "do_not_retry", False),
    ],
)
async def test_a_stated_code_not_defined_for_tools_is_replaced_as_a_childs_is(
    stated: str, sent: str, mode: str, direct: bool
) -> None:
    """The refusal keeps the stated code as `upstream_code`, and names the verb to call
    directly only where a corrected call can run."""
    facts = stated_move_facts(rank_code=stated)

    result = await _run("top_n", {"frame_ref": ETH, "by": "recipient"}, facts, RecordingExecutor())

    refusal = result.refusal or {}
    assert (refusal["code"], refusal["retry_mode"]) == (sent, mode)
    assert result.upstream_code == stated
    assert ("verb" in refusal["fix"]) is direct
    assert ("rank directly" in refusal["message"]) is direct


def _two_creditor_ranks(lender_code: str | None) -> MoveFacts:
    """Facts stating a refused rank over the provider column, the first column a
    creditor names, and a rank over `lender`, refusing `lender_code`."""
    window = {"aggregation": "sum", "window_start": "2023", "window_end": "2023"}
    calls = [
        {
            "verb": "rank",
            "arguments": {"rank_by": [PROVIDER], **window},
            "code": "non_finite_result",
        },
        {"verb": "rank", "arguments": {"rank_by": ["lender"], **window}, "code": lender_code},
    ]
    payload = stated_move_facts(roles=((PROVIDER, 4), ("lender", 3))).model_dump(mode="json")
    return MoveFacts.model_validate({**payload, "calls": calls})


@pytest.mark.parametrize(
    ("lender_code", "code", "sent"),
    [
        pytest.param(None, None, ["lender"], id="runnable-candidate-over-the-refused-first"),
        pytest.param("stat_var_unresolved", "non_finite_result", [], id="none-runs-first-refusal"),
    ],
)
async def test_a_role_word_reaches_a_runnable_call_over_a_later_candidate(
    lender_code: str | None, code: str | None, sent: list[str]
) -> None:
    """`creditor` names the provider column first and `lender` after it. When only the
    rank over `lender` runs, `top_n` sends it; when neither runs, the refusal is the
    first candidate's own."""
    executor = RecordingExecutor()
    facts = _two_creditor_ranks(lender_code)
    result = await _run("top_n", {"frame_ref": ETH, "by": "creditor"}, facts, executor)

    assert result.code == code
    assert [rank["rank_by"][0] for rank in executor.sent("rank")] == sent


@pytest.mark.parametrize(
    ("window", "code"),
    [({}, None), ({"window_start": "2023", "window_end": "2023"}, "move_unstated")],
)
async def test_top_n_over_a_stated_rank_with_no_window_runs_with_none(
    window: dict[str, Any], code: str | None
) -> None:
    executor = RecordingExecutor()
    facts = stated_move_facts(windowed=False)
    result = await _run("top_n", {"frame_ref": ETH, "by": PROVIDER, **window}, facts, executor)

    assert result.code == code
    expected = [{"frame_ref": ETH, "rank_by": [PROVIDER], "aggregation": "sum", "limit": 10}]
    assert executor.sent("rank") == (expected if code is None else [])


@pytest.mark.parametrize(
    ("place_level", "rank_code", "code", "sent_level"),
    [
        ("Country", "place_levels_mixed", None, "Country"),
        (None, "place_levels_mixed", "place_levels_mixed", None),
        ("Country", "stat_var_unresolved", "stat_var_unresolved", None),
        ("Country", None, None, "Country"),
    ],
)
async def test_top_n_place_level_leaves_a_stated_mixed_levels_refusal_to_the_engine(
    place_level: str | None, rank_code: str, code: str | None, sent_level: str | None
) -> None:
    executor = RecordingExecutor()
    args = {"frame_ref": ETH, "by": PROVIDER, "place_level": place_level}
    result = await _run("top_n", args, stated_move_facts(rank_code=rank_code), executor)

    assert result.code == code
    assert [rank.get("place_level") for rank in executor.sent("rank")] == (
        [] if code else [sent_level]
    )


# ----------------------------------------------------------------------------
# change_over


async def test_change_over_single_series_is_the_stated_growth_over_the_named_window() -> None:
    executor = RecordingExecutor()
    args = {"frame_ref": ETH, "window_start": "2016", "window_end": "2022"}
    result = await _run("change_over", args, stated_move_facts(roles=((PROVIDER, 1),)), executor)

    assert result.expansion == ("growth",)
    assert executor.calls == [
        (
            "growth",
            {
                "frame_ref": ETH,
                "window_start": "2016",
                "window_end": "2022",
                "entity_by": [],
                "change": "relative",
            },
        )
    ]


@pytest.mark.parametrize(
    ("args", "facts", "entity_by", "code"),
    [
        pytest.param({}, stated_move_facts(), [PROVIDER], None, id="no-by-the-stated-growth"),
        pytest.param(
            {"window_end": "2024"}, stated_move_facts(), None, "move_unstated", id="past-the-span"
        ),
        pytest.param(
            {"change": "absolute"}, stated_move_facts(), None, "move_unstated", id="unstated-change"
        ),
        pytest.param(
            {"window_start": "2019", "window_end": "2019"},
            stated_move_facts(),
            None,
            "move_unstated",
            id="one-year-window",
        ),
        pytest.param(
            {"by": "donor"},
            stated_move_facts(roles=((PROVIDER, 30), (RECIPIENT, 12))),
            None,
            "move_unstated",
            id="by-one-of-two-plural-roles",
        ),
        pytest.param(
            {}, stated_move_facts(growth=False), None, "move_unstated", id="no-stated-growth"
        ),
    ],
)
async def test_change_over_runs_only_the_stated_growth(
    args: dict[str, Any], facts: MoveFacts, entity_by: list[str] | None, code: str | None
) -> None:
    """A growth whose rows under each entity span another plural role, or over the
    whole frame as one entity, is no growth the engine stated."""
    executor = RecordingExecutor()
    result = await _run("change_over", {"frame_ref": ETH, **args}, facts, executor)

    assert result.code == code
    assert [growth["entity_by"] for growth in executor.sent("growth")] == (
        [] if entity_by is None else [entity_by]
    )
    if code is not None:
        assert (result.refusal or {})["fix"]["verb"] == "growth"


async def test_change_over_of_several_stat_vars_sends_one_growth_and_no_sum() -> None:
    """dfo-apis reads a root of several StatVars summed before the growth, so the macro
    sends one `growth` and no `aggregate`."""
    executor = RecordingExecutor()
    args = {"frame_ref": ETH, "window_start": "2015", "window_end": "2022"}
    result = await _run("change_over", args, stated_move_facts(stat_vars=4), executor)

    assert result.expansion == ("growth",)
    assert [tool for tool, _ in executor.calls] == ["growth"]
    assert executor.sent("growth")[0]["entity_by"] == [PROVIDER]
    assert executor.sent("growth")[0]["change"] == "relative"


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
    executor = RecordingExecutor({"growth": refusal})
    args = {"frame_ref": ETH, "by": "donor", "window_start": "2015", "window_end": "2022"}
    result = await _run("change_over", args, stated_move_facts(), executor)

    assert result.code == "growth_gap_year"
    assert result.op == "change_over"
    assert result.expansion == ("growth",)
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
    executor = RecordingExecutor({"rank": refusal})

    result = await _run(
        "top_n", {"frame_ref": ETH, "by": "donor", "n": 5}, stated_move_facts(), executor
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
    executor = RecordingExecutor({"rank": refusal})

    result = await _run("top_n", {"frame_ref": ETH, "by": "donor"}, stated_move_facts(), executor)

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

    result = await _run("share_of_total", SHARE, stated_move_facts(), executor)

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
        (
            RecordVerdict(verdict=Verdict.GONE),
            "frame_expired",
            RetryMode.CORRECT_AND_RETRY,
            None,
            "get_data",
        ),
        (
            RecordVerdict(verdict=Verdict.REVOKED),
            "snapshot_revoked",
            RetryMode.CORRECT_AND_RETRY,
            None,
            "get_data",
        ),
        (FrameNotHeld(), "frame_not_held", RetryMode.CORRECT_AND_RETRY, None, "get_data"),
    ],
    ids=["retry", "gone", "revoked", "not-held"],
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
    pointing at get_data on the public envelope, never as facts that cannot be read,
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
# total_by


@pytest.mark.parametrize(
    ("facts", "code"),
    [
        (stated_move_facts(additive=True), None),
        (stated_move_facts(additive=False), "sum_not_additive"),
        (stated_move_facts(additive=None), "sum_unstated"),
        (stated_move_facts(checked=False), "sum_unstated"),
        (stated_move_facts(sum_all="unit_heterogeneous"), "unit_heterogeneous"),
        (stated_move_facts(sum_all="move_facts_unread"), "sum_unstated"),
        (stated_move_facts(stat_vars=2), "sum_not_additive"),
        (None, "facts_unavailable"),
    ],
)
async def test_total_by_sums_only_where_values_add_across_entities(
    facts: MoveFacts | None, code: str | None
) -> None:
    executor = RecordingExecutor()
    result = await _run("total_by", {"frame_ref": ETH}, facts, executor)

    assert result.code == code
    if code is None:
        assert executor.calls == [
            ("aggregate", {"frame_ref": ETH, "aggregation": "sum", "group_by": ["time_period"]})
        ]
        assert result.expansion == ("aggregate",)
    else:
        assert executor.calls == []
        assert result.expansion == ()
        assert result.op == "total_by"


@pytest.mark.parametrize(
    ("by", "facts", "code"),
    [
        (["recipient"], stated_move_facts(), None),
        (["recipient"], stated_move_facts(sum_over="unit_heterogeneous"), "unit_heterogeneous"),
        (["recipient"], stated_move_facts(sum_over="move_facts_unread"), "sum_unstated"),
        (["recipient"], stated_move_facts(roles=((PROVIDER, 30),)), "role_unresolved"),
        (["donor", "recipient"], stated_move_facts(), "sum_unstated"),
    ],
)
async def test_total_by_groups_by_one_side_only_where_its_stated_sum_runs(
    by: list[str], facts: MoveFacts, code: str | None
) -> None:
    executor = RecordingExecutor()
    result = await _run("total_by", {"frame_ref": ETH, "by": by}, facts, executor)

    assert result.code == code
    if code is None:
        assert executor.sent("aggregate")[0]["group_by"] == [RECIPIENT, "time_period"]
    else:
        assert executor.calls == []
        assert result.op == "total_by"


@pytest.mark.parametrize(
    ("place_level", "sum_all", "code"),
    [
        ("Country", "place_levels_mixed", None),
        (None, "place_levels_mixed", "place_levels_mixed"),
        ("Country", "unit_heterogeneous", "unit_heterogeneous"),
    ],
)
async def test_total_by_place_level_leaves_a_stated_mixed_levels_refusal_to_the_engine(
    place_level: str | None, sum_all: str, code: str | None
) -> None:
    """`place_level` filters the input to one level, so the whole frame's
    `place_levels_mixed` does not describe the sum that runs; the engine decides."""
    executor = RecordingExecutor()
    args = {"frame_ref": ETH, "place_level": place_level}
    result = await _run("total_by", args, stated_move_facts(sum_all=sum_all), executor)

    assert result.code == code
    if code is None:
        assert executor.sent("aggregate") == [
            {
                "frame_ref": ETH,
                "aggregation": "sum",
                "group_by": ["time_period"],
                "place_level": "Country",
            }
        ]
    else:
        assert executor.calls == []
        if code == "place_levels_mixed":
            assert (result.refusal or {})["fix"]["argument"] == "place_level"


# ----------------------------------------------------------------------------
# share_of_total


def _view(*, wholes: list[str] | None) -> dict[str, Any]:
    """describe_frame's structural view, marking a whole total on the provider side
    when `wholes` is not `None`."""
    whole_values = ["false", "true"] if wholes else ["false"]
    return {
        "dimensions": [
            {"name": PROVIDER, "values": ["country/USA", "country/DEU"], "total_count": 2},
            {"name": f"{PROVIDER}_party_whole", "values": whole_values, "total_count": 2},
        ]
    }


def _share_executor(wholes: list[str] | None) -> RecordingExecutor:
    return RecordingExecutor(
        {
            "describe_frame": [
                _view(wholes=wholes),
                {"dimension": PROVIDER, "values": wholes or [], "total_count": len(wholes or [])},
            ]
        }
    )


SHARE = SHARE_ARGS


async def test_share_of_total_divides_by_the_one_whole_total_filtered_into_its_own_frame() -> None:
    executor = _share_executor(["DAC"])
    result = await _run("share_of_total", SHARE, stated_move_facts(), executor)

    assert result.ok
    assert result.expansion == ("describe_frame", "filter", "describe_frame", "share_of")
    [kept] = executor.sent("filter")
    assert kept["predicates"] == [
        {"kind": "category_match", "column": f"{PROVIDER}_party_kind", "values": ["total"]},
        {"kind": "category_match", "column": f"{PROVIDER}_party_whole", "values": ["true"]},
    ]
    filtered = ops_frame(2)
    assert executor.sent("describe_frame")[1] == {"frame_ref": filtered, "dimension": PROVIDER}
    assert executor.sent("share_of") == [
        {
            "frame_ref": ETH,
            "numerator_entity": {PROVIDER: "country/USA"},
            "denominator_frame_ref": filtered,
        }
    ]
    # The graph names no label for DAC here, so its id stays in the sentence.
    assert result.text.endswith("\nThe total is DAC, the group total the source publishes.")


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


async def test_share_of_total_divides_by_a_filtered_whole_whose_moves_meta_is_none() -> None:
    """The filter's frame comes from its `structuredContent`; its moves `_meta`, which
    a fault leaves `None`, only feeds the `Next:` line."""
    filtered = ops_frame(7)
    executor = _share_executor(["DAC"])
    executor.answers["filter"] = op_result(
        "filter",
        ToolResult(content="filter digest", structured_content=filtered, meta=None),
    )
    result = await _run("share_of_total", SHARE, stated_move_facts(), executor)

    assert result.ok
    assert executor.sent("share_of")[0]["denominator_frame_ref"] == filtered
    # The graph names no label for DAC here, so its id stays in the sentence.
    assert result.text.endswith("\nThe total is DAC, the group total the source publishes.")


async def test_share_of_total_refuses_several_whole_totals_and_lists_them() -> None:
    executor = _share_executor(["DAC", "AllDonors"])
    result = await _run("share_of_total", SHARE, stated_move_facts(), executor)

    assert result.code == "whole_ambiguous"
    assert (result.refusal or {})["fix"]["wholes"] == ["DAC", "AllDonors"]
    assert result.expansion == ("describe_frame", "filter", "describe_frame")
    assert executor.sent("share_of") == []


async def test_share_of_total_without_a_whole_total_divides_by_parties_and_residuals() -> None:
    executor = _share_executor(None)
    result = await _run("share_of_total", SHARE, stated_move_facts(), executor)

    assert result.expansion == ("describe_frame", "share_of")
    assert executor.sent("share_of") == [
        {"frame_ref": ETH, "numerator_entity": {PROVIDER: "country/USA"}}
    ]
    assert result.text.endswith(
        "\nThe total is the sum of every provider in the data, leaving out group totals, so it "
        "can differ from the total the source publishes."
    )


async def test_share_of_total_takes_an_explicit_whole_over_any_in_the_frame() -> None:
    executor = _share_executor(["DAC", "AllDonors"])
    result = await _run(
        "share_of_total", {**SHARE, "whole_frame_ref": WHOLE}, stated_move_facts(), executor
    )

    assert result.ok
    assert result.expansion == ("share_of",)
    assert executor.sent("share_of") == [
        {
            "frame_ref": ETH,
            "numerator_entity": {PROVIDER: "country/USA"},
            "denominator_frame_ref": WHOLE,
        }
    ]
    assert result.text.endswith("\nThe total is the frame passed as whole_frame_ref.")


@pytest.mark.parametrize(
    ("facts", "code"),
    [
        (stated_move_facts(additive=False), "sum_not_additive"),
        (stated_move_facts(sum_all="unit_heterogeneous"), "unit_heterogeneous"),
        (stated_move_facts(sum_all="place_levels_mixed"), "place_levels_mixed"),
        (stated_move_facts(checked=False), "sum_unstated"),
        (stated_move_facts(stat_vars=2), "sum_not_additive"),
    ],
)
async def test_share_of_total_is_guarded_by_sum_all_and_additivity(
    facts: MoveFacts, code: str
) -> None:
    """`share_of` with no key pools every role into one total per period, the sum
    `sum_all` states; a frame mixing places with their regional totals refuses, since
    that sum counts a place twice. The frame's dimensions are read first, to find the
    frame that divides."""
    executor = _share_executor(None)
    result = await _run("share_of_total", SHARE, facts, executor)

    assert result.code == code
    assert result.expansion == ("describe_frame",)
    assert executor.sent("share_of") == []


@pytest.mark.parametrize(
    ("explicit", "part", "whole", "code"),
    [
        pytest.param(
            True,
            stated_move_facts(),
            stated_move_facts(sum_all="place_levels_mixed"),
            "place_levels_mixed",
            id="explicit-whole-refuses",
        ),
        pytest.param(
            True,
            stated_move_facts(additive=False),
            stated_move_facts(),
            "sum_not_additive",
            id="explicit-part-refuses",
        ),
        pytest.param(
            False,
            stated_move_facts(stat_vars=2),
            stated_move_facts(),
            "sum_not_additive",
            id="marked-part-refuses",
        ),
        pytest.param(
            False,
            stated_move_facts(),
            stated_move_facts(sum_all="unit_heterogeneous"),
            "unit_heterogeneous",
            id="marked-whole-refuses",
        ),
    ],
)
async def test_share_of_total_over_a_whole_frame_reads_the_part_and_the_wholes_own_facts(
    explicit: bool, part: MoveFacts, whole: MoveFacts, code: str
) -> None:
    """The part is pooled over its own frame and the whole over its, so both frames'
    facts decide whether the share runs, the part's first."""
    read: list[Mapping[str, str]] = []

    async def facts_of(frame: Mapping[str, str]) -> MoveFacts:
        read.append(dict(frame))
        return part if frame == ETH else whole

    executor = RecordingExecutor() if explicit else _share_executor(["DAC"])
    handler = macro_handlers(facts_of=facts_of)["share_of_total"]
    args = {**SHARE, "whole_frame_ref": WHOLE} if explicit else SHARE
    result = await handler(args, executor)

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
        handlers=macro_handlers(facts_of=facts_source(stated_move_facts())),
        executor=RecordingExecutor({"growth": refusal}),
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
# The facts source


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


@pytest.mark.parametrize("held", [False, True], ids=["fetched", "of-an-earlier-step"])
async def test_a_frame_of_a_v2_version_is_told_apart_and_reads_no_snapshot(
    apis: Any, records: InMemoryMaterialisationStore, monkeypatch: pytest.MonkeyPatch, held: bool
) -> None:
    """A frame the store holds with no mint record under a trace naming a `/v2` version was
    read from that version, whether `get_data` fetched it or an earlier step computed it. No
    version 1 route states its facts."""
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
    token = steps_run._STEP_FACTS.set({pair: None} if held else None)
    try:
        assert await stated_facts(RENDERING) == VersionFrame()
    finally:
        steps_run._STEP_FACTS.reset(token)
    assert requested == []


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
_NEWEST = {"anchor": "latest", "offset": 0}
_USA_SHARE = {"part": {"donor": "country/USA"}, "over": "donor"}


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


@pytest.mark.parametrize("frame", [ETH, WHOLE], ids=["stored-spec", "stored-calculation"])
async def test_a_saved_frame_macro_uses_v2_children_with_the_original_pair(
    frame: dict[str, str],
    records: InMemoryMaterialisationStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        macros,
        "data_settings",
        lambda: DataSettings(v2_graph_enabled=True, live_refresh_principal="refresh-grant"),
    )
    if frame == ETH:
        await records.put_mint_record(rendering_record(frame, DIGEST))
    executor = RecordingExecutor({"describe_frame": _VERSION_VIEW})

    with only_v2_apis_requests() as paths:
        result = await macro_handlers(facts_of=stated_facts)["total_by"](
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


async def test_a_macro_over_a_v2_frame_refuses_a_side_the_frame_lacks() -> None:
    executor = RecordingExecutor({"describe_frame": _VERSION_VIEW})

    result = await _run("top_n", {"frame_ref": ETH, "by": "place"}, VersionFrame(), executor)

    assert result.code == "role_unresolved"
    assert (result.refusal or {})["fix"]["columns"] == [PROVIDER, RECIPIENT]
    assert executor.sent("rank") == []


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
        ([], "the sum of every provider in the data"),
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
    trace = MaterialisationTrace(
        upstream_trace={},
        options={},
        dataset_content_version=ETH["content_version"],
        v2_version=True,
        **ETH,
    )
    await records.put(FrameRef(**ETH), frame=_aid_from(marked), trace=trace, writer="")
    cells = ["false", "true"] if wholes else ["false"]
    view = {
        "coverage": ["2022", "2022"],
        "dimensions": [
            {"name": PROVIDER, "values": list(marked), "total_count": len(marked)},
            {"name": f"{PROVIDER}_party_whole", "values": cells, "total_count": len(cells)},
        ],
    }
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
    if len(wholes) > 1:
        assert result.code == "whole_ambiguous"
        assert (result.refusal or {})["fix"]["wholes"] == wholes
    else:
        assert result.ok
        assert says in result.text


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
    monkeypatch.setattr(
        macros,
        "data_settings",
        lambda: DataSettings(v2_graph_enabled=True, live_refresh_principal="refresh"),
    )

    async def no_legacy_file(*_args: Any) -> None:
        pytest.fail("a certified frame cannot read the legacy artifact")

    async def unchanged_label(value: str, _: str) -> str:
        return value

    monkeypatch.setattr("harness.cards.charts.rows.derived_file", no_legacy_file)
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
        async with recorded_version_frames(v2_graph_enabled=True):
            handler = macro_handlers(facts_of=stated_facts)[op]
            result = await handler({"frame_ref": frame, **args}, _OverRecordedVersions(view))

            held = recording(name)
            assert result.ok, result.text
            assert result.frame_ref is not None
            assert (result.frame_ref["spec_id"], result.frame_ref["content_version"]) == (
                held.dataset_id,
                held.version_id,
            )
            assert said in result.text
            assert await stated_facts(result.frame_ref) == VersionFrame()
    assert "/v2/datasets" in paths
    assert "/internal/graph/nodes" in paths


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


def test_an_unresolved_side_word_is_echoed_capped() -> None:
    refusal = resolve("x" * 5000, [PROVIDER])

    assert isinstance(refusal, PickRefusal)
    assert "...(truncated)" in refusal.message
    assert len(refusal.message) < MAX_LABEL_CHARS + 200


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


@pytest.mark.parametrize(
    ("verb", "columns", "phrase"),
    [
        ("rank", ("financingProvider",), "ranking of providers"),
        ("rank", ("sector",), "ranking of sector"),
        ("aggregate", ("sector",), "total by sector and period"),
    ],
    ids=["role column", "column with no role", "aggregate over a column with no role"],
)
def test_a_stated_call_reads_a_column_with_no_role_by_its_key(
    verb: Any, columns: tuple[str, ...], phrase: str
) -> None:
    assert _phrase(verb, columns) == phrase
