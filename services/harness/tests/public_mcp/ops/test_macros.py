"""The `run_steps` macros (`harness.public_mcp.macros`): the stated call each selects from
the frame's move facts (`harness.public_mcp.stated.choose`), the `share_of_total` whole
rule, the path a refusal keeps, and where `stated_facts` reads the facts."""

from __future__ import annotations

import json
import logging
from collections import Counter
from collections.abc import Callable, Mapping
from typing import Any, cast

import httpx2
import pytest
from analysis_mcp.frames.seed import seed_fixture_store
from analysis_mcp.runner.tree import root_node
from common.apis.client import LiveApisClient
from common.apis.derived_replay import DEFAULT_RETRY_AFTER_S
from common.apis.move_facts import MoveFacts
from common.materialisation.frame_name import frame_ref_for
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.mint_record import MintRecord
from common.materialisation.records.record_lookup import FrameNotNamed, set_record_lookup
from common.materialisation.records.record_verdict import RecordVerdict, Verdict, verdict_of
from common.materialisation.stores.holder import frame_mint_record, set_store
from common.materialisation.stores.holder import get_store as get_frame_store
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.mcp.echoed_text import MAX_LABEL_CHARS
from common.mcp.refusal import REFUSAL_META_KEY, RetryMode
from common.mcp.refusal_result import refusal_result
from common.moves.rules import FrameFacts, moves_meta
from data_mcp.settings import Settings as DataMcpSettings
from data_mcp.upstream import holder as client_holder
from data_mcp.upstream.client import UpstreamClient
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
from fastmcp.tools.base import ToolResult
from harness.public_mcp.catalogue import Catalogue, read_catalogue
from harness.public_mcp.ops import macros
from harness.public_mcp.ops.macros import macro_handlers, stated_facts
from harness.public_mcp.ops.ops import OpResult, op_result, verb_handler
from harness.public_mcp.ops.refusals import public_message, stamped
from harness.public_mcp.ops.stated import PickRefusal, resolve
from harness.public_mcp.server.combined import CHILDREN
from harness.public_mcp.server.middleware import public_tool
from harness.public_mcp.server.parent import _RecordReads
from harness.public_mcp.tools.steps.run import STEPS_META_KEY, run_steps
from harness.server import create_app
from harness.settings import Settings
from mcp.types import TextContent

from ...move_facts_cases import move_facts_cases
from ..server.test_parent import COMBINED, _recorded_platform  # noqa: F401  # the autouse fixture

TOKEN = "test-token"
_LOGGER = logging.getLogger(__name__)
ETH = {"spec_id": "spec_" + "7" * 32, "content_version": "cv_" + "7" * 32}
WHOLE = {"spec_id": "ops_" + "9" * 32, "content_version": "ocv_" + "9" * 32}
PROVIDER = "financingProvider"
RECIPIENT = "financingRecipient"
SHARE_ARGS = {"frame_ref": ETH, "part": {"donor": "country/USA"}, "over": "donor"}


def _facts(
    *,
    additive: bool | None = True,
    checked: bool = True,
    sum_all: str | None = None,
    sum_over: str | None = None,
    roles: tuple[tuple[str, int], ...] = ((PROVIDER, 30), (RECIPIENT, 1)),
    stat_vars: int = 1,
    periods: tuple[int, str, str] = (9, "2015", "2023"),
    rank_code: str | None = None,
    growth_code: str | None = None,
    growth: bool = True,
    windowed: bool = True,
) -> MoveFacts:
    """Move facts as dfo-apis states them, with the calls the engine states: a `rank`
    per role summing only when `additive` and refusing `rank_code`, and, with `growth`,
    one `growth` over every role holding more than one value refusing `growth_code`.
    Unless `windowed`, the rank states no window, as over a frame of one span."""
    count, first, last = periods
    rank_sum = {"aggregation": "sum"} if additive else {}
    window = {"window_start": last, "window_end": last} if windowed else {}
    calls = [
        {
            "verb": "rank",
            "arguments": {"rank_by": [column], **rank_sum, **window},
            "code": rank_code,
        }
        for column, _ in roles
    ]
    if growth:
        calls.append(
            {
                "verb": "growth",
                "arguments": {
                    "window_start": first,
                    "window_end": last,
                    "entity_by": [column for column, n in roles if n > 1],
                    "change": "relative",
                },
                "code": growth_code,
            }
        )
    return MoveFacts.model_validate(
        {
            "version": 2,
            "checked": checked,
            "periods": {"count": count, "first": first, "last": last, "complete_through": last},
            "units": 1,
            "stat_vars": stat_vars,
            "facets_uniform": True,
            "composed_unit": False,
            "ordinal": False,
            "dimensionless": False,
            "additive_across_entities": additive,
            "sum_all": sum_all,
            "roles": [{"column": c, "count": n, "sum_over": sum_over} for c, n in roles],
            "calls": calls,
        }
    )


def _of(facts: MoveFacts | RecordVerdict | None) -> Callable[[Mapping[str, str]], Any]:
    async def facts_of(frame: Mapping[str, str]) -> MoveFacts | RecordVerdict | None:
        return facts

    return facts_of


def _frame(n: int) -> dict[str, str]:
    return {"spec_id": "ops_" + str(n) * 32, "content_version": "ocv_" + str(n) * 32}


class _Recorded:
    """An executor answering each tool from `answers`, a frame each call otherwise, and
    recording every call it ran."""

    def __init__(self, answers: Mapping[str, Any] | None = None) -> None:
        self.answers = dict(answers or {})
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def call(self, tool: str, arguments: Mapping[str, Any]) -> OpResult:
        self.calls.append((tool, dict(arguments)))
        answer = self.answers.get(tool)
        if isinstance(answer, list):
            answer = answer.pop(0)
        if isinstance(answer, OpResult):
            return answer
        if isinstance(answer, dict):
            text = json.dumps(answer)
            return OpResult(
                op=tool, content=[TextContent(type="text", text=text)], expansion=(tool,)
            )
        return OpResult(
            op=tool,
            content=[TextContent(type="text", text=f"{tool} digest")],
            frame_ref=_frame(len(self.calls)),
            expansion=(tool,),
        )

    def sent(self, tool: str) -> list[dict[str, Any]]:
        return [arguments for name, arguments in self.calls if name == tool]


async def _run(
    op: str, args: Mapping[str, Any], facts: MoveFacts | RecordVerdict | None, executor: _Recorded
) -> OpResult:
    handler = macro_handlers(facts_of=_of(facts))[op]
    return await handler(args, executor)


# ----------------------------------------------------------------------------
# Every macro sends a stated call that runs, or nothing


# The facts that say a sum's values add up, as `_oracle_runs` reads them.
_ADDS_UP: dict[str, Any] = {
    "units": 1,
    "stat_vars": 1,
    "facets_uniform": True,
    "composed_unit": False,
    "ordinal": False,
    "dimensionless": False,
    "additive_across_entities": True,
}


def _names_columns(value: object) -> bool:
    return isinstance(value, str) or (
        isinstance(value, list) and all(isinstance(column, str) for column in value)
    )


def _reads_true(value: object) -> bool:
    """Whether a JSON boolean fact is `true`."""
    return value is True


def _oracle_runs(payload: Mapping[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """The calls the raw facts `payload` state and that run, each as its verb and every
    argument but the frame, read with no code of `harness.public_mcp.stated`.

    Facts the engine checked (`checked` absent or reading true) of version 2 state each `calls`
    entry of verb `rank` or `growth` whose `code` is null, a rank's `rank_by` naming its
    columns. Checked facts whose values add up (`_ADDS_UP`) state the sum per period
    when `sum_all` is null, and the sum per period of a role when its `sum_over` is null
    and every role entry is well formed."""
    if not _reads_true(payload.get("checked", True)):
        return []
    runs: list[tuple[str, dict[str, Any]]] = []
    version = payload.get("version")
    calls = payload.get("calls")
    if type(version) is int and version >= 2 and isinstance(calls, list):
        for entry in calls:
            if not isinstance(entry, dict) or "code" not in entry or entry["code"] is not None:
                continue
            verb, arguments = entry.get("verb"), entry.get("arguments")
            if verb not in ("rank", "growth") or not isinstance(arguments, dict):
                continue
            if verb == "rank" and not _names_columns(arguments.get("rank_by")):
                continue
            runs.append((verb, arguments))
    if any(
        type(payload.get(key)) is not type(value) or payload.get(key) != value
        for key, value in _ADDS_UP.items()
    ):
        return runs
    if "sum_all" in payload and payload["sum_all"] is None:
        runs.append(("aggregate", {"aggregation": "sum", "group_by": ["time_period"]}))
    roles = payload.get("roles")
    if isinstance(roles, list) and all(
        isinstance(role, dict)
        and isinstance(role.get("column"), str)
        and type(role.get("count")) is int
        for role in roles
    ):
        for role in roles:
            if "sum_over" in role and role["sum_over"] is None:
                grouping = [role["column"], "time_period"]
                runs.append(("aggregate", {"aggregation": "sum", "group_by": grouping}))
    return runs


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
    send exactly one call that the raw facts state and say runs (`_oracle_runs`)."""
    faults: list[tuple[str, dict[str, Any], Any]] = []
    sent: Counter[str] = Counter()
    for case in move_facts_cases(seed=47, count=600):
        payload = case.payload
        facts = MoveFacts.model_validate(payload)
        runs = _oracle_runs(payload)
        for op, choices in _CHOICES.items():
            for choice in choices:
                executor = _Recorded()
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
    executor = _Recorded()
    result = await _run(
        "top_n", {"frame_ref": ETH, "by": "donor", "n": 5}, _facts(additive=additive), executor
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
    executor = _Recorded()
    result = await _run(op, args, None, executor)

    assert result.code == "facts_unavailable"
    assert (result.refusal or {})["fix"]["verb"] == verb
    assert executor.calls == []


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
    executor = _Recorded()
    result = await _run("top_n", {"frame_ref": ETH, "by": PROVIDER, **window}, _facts(), executor)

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
            _facts(rank_code="stat_var_unresolved"),
            "stat_var_unresolved",
            id="top-n-stated-rank-refuses",
        ),
        pytest.param(
            "change_over",
            {"frame_ref": ETH, "by": "donor"},
            _facts(growth_code="growth_gap_year"),
            "growth_gap_year",
            id="change-over-stated-growth-refuses",
        ),
        pytest.param(
            "change_over",
            {"frame_ref": ETH, "by": "recipient"},
            _facts(),
            "role_unresolved",
            id="change-over-stated-growth-over-another-side",
        ),
        pytest.param(
            "change_over",
            {"frame_ref": ETH, "by": ""},
            _facts(),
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
    executor = _Recorded()
    result = await _run(op, args, facts, executor)

    assert result.code == code
    assert executor.calls == []
    assert result.op == op


def _two_creditor_ranks(lender_code: str | None) -> MoveFacts:
    """Facts stating a refused rank over the provider column, the first column a
    creditor names, and a rank over `lender`, refusing `lender_code`."""
    window = {"aggregation": "sum", "window_start": "2023", "window_end": "2023"}
    calls = [
        {"verb": "rank", "arguments": {"rank_by": [PROVIDER], **window}, "code": "rank_ties"},
        {"verb": "rank", "arguments": {"rank_by": ["lender"], **window}, "code": lender_code},
    ]
    payload = _facts(roles=((PROVIDER, 4), ("lender", 3))).model_dump(mode="json")
    return MoveFacts.model_validate({**payload, "calls": calls})


@pytest.mark.parametrize(
    ("lender_code", "code", "sent"),
    [
        pytest.param(None, None, ["lender"], id="runnable-candidate-over-the-refused-first"),
        pytest.param("stat_var_unresolved", "rank_ties", [], id="none-runs-first-refusal"),
    ],
)
async def test_a_role_word_reaches_a_runnable_call_over_a_later_candidate(
    lender_code: str | None, code: str | None, sent: list[str]
) -> None:
    """`creditor` names the provider column first and `lender` after it. When only the
    rank over `lender` runs, `top_n` sends it; when neither runs, the refusal is the
    first candidate's own."""
    executor = _Recorded()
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
    executor = _Recorded()
    facts = _facts(windowed=False)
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
    executor = _Recorded()
    args = {"frame_ref": ETH, "by": PROVIDER, "place_level": place_level}
    result = await _run("top_n", args, _facts(rank_code=rank_code), executor)

    assert result.code == code
    assert [rank.get("place_level") for rank in executor.sent("rank")] == (
        [] if code else [sent_level]
    )


# ----------------------------------------------------------------------------
# change_over


async def test_change_over_single_series_is_the_stated_growth_over_the_named_window() -> None:
    executor = _Recorded()
    args = {"frame_ref": ETH, "window_start": "2016", "window_end": "2022"}
    result = await _run("change_over", args, _facts(roles=((PROVIDER, 1),)), executor)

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
        pytest.param({}, _facts(), [PROVIDER], None, id="no-by-the-stated-growth"),
        pytest.param({"window_end": "2024"}, _facts(), None, "move_unstated", id="past-the-span"),
        pytest.param({"change": "absolute"}, _facts(), None, "move_unstated", id="unstated-change"),
        pytest.param(
            {"window_start": "2019", "window_end": "2019"},
            _facts(),
            None,
            "move_unstated",
            id="one-year-window",
        ),
        pytest.param(
            {"by": "donor"},
            _facts(roles=((PROVIDER, 30), (RECIPIENT, 12))),
            None,
            "move_unstated",
            id="by-one-of-two-plural-roles",
        ),
        pytest.param({}, _facts(growth=False), None, "move_unstated", id="no-stated-growth"),
    ],
)
async def test_change_over_runs_only_the_stated_growth(
    args: dict[str, Any], facts: MoveFacts, entity_by: list[str] | None, code: str | None
) -> None:
    """A growth whose rows under each entity span another plural role, or over the
    whole frame as one entity, is no growth the engine stated."""
    executor = _Recorded()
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
    executor = _Recorded()
    args = {"frame_ref": ETH, "window_start": "2015", "window_end": "2022"}
    result = await _run("change_over", args, _facts(stat_vars=4), executor)

    assert result.expansion == ("growth",)
    assert [tool for tool, _ in executor.calls] == ["growth"]
    assert executor.sent("growth")[0]["entity_by"] == [PROVIDER]
    assert executor.sent("growth")[0]["change"] == "relative"


async def test_change_over_refused_inside_its_expansion_names_the_verb_and_its_data() -> None:
    refusal = op_result(
        "growth",
        refusal_result(
            code="growth_gap_year",
            retry_mode=RetryMode.CORRECT_AND_RETRY,
            message="2015 holds no value.",
            fix={"window_start": "2016", "reason": "2015 holds no value"},
        ),
    )
    executor = _Recorded({"growth": refusal})
    args = {"frame_ref": ETH, "by": "donor", "window_start": "2015", "window_end": "2022"}
    result = await _run("change_over", args, _facts(), executor)

    assert result.code == "growth_gap_year"
    assert result.op == "change_over"
    assert result.expansion == ("growth",)
    envelope = result.refusal or {}
    assert envelope["retry_mode"] == "correct_and_retry"
    assert envelope["fix"] == {"window_start": "2016", "verb": "growth"}
    assert envelope["message"] == public_message("growth", "growth_gap_year", name="change_over")
    assert "2015 holds no value." not in result.text


async def test_a_rank_top_n_sends_refusing_names_the_rank_and_none_of_its_arguments() -> None:
    """The refused `rank` takes arguments `top_n` does not: the refusal names the verb
    to call directly and passes none of the rank's problems or arguments."""
    refusal = op_result(
        "rank",
        refusal_result(
            code="request_invalid",
            retry_mode=RetryMode.CORRECT_AND_RETRY,
            message="The arguments to rank do not match: rank_by is no column.",
            fix={
                "tool": "rank",
                "argument": "rank_by",
                "problems": ["rank_by: no such column"],
                "accepted": ["rank_by"],
            },
        ),
    )
    executor = _Recorded({"rank": refusal})

    result = await _run("top_n", {"frame_ref": ETH, "by": "donor", "n": 5}, _facts(), executor)

    envelope = result.refusal or {}
    assert envelope["fix"] == {"verb": "rank"}
    assert envelope["message"] == public_message("rank", "request_invalid", name="top_n")


async def test_share_of_total_refused_reading_the_frame_names_no_child_tool() -> None:
    """The read of the frame's dimensions is no op `/mcp` lists, so its refusal names
    the macro alone, in its message and envelope."""
    refusal = op_result(
        "describe_frame",
        refusal_result(
            code="frame_unavailable",
            retry_mode=RetryMode.REFRESH_THEN_RETRY,
            message="describe_frame could not load the frame.",
            fix={"frame_ref": ETH},
        ),
    )
    executor = _Recorded({"describe_frame": refusal})

    result = await _run("share_of_total", SHARE, _facts(), executor)

    envelope = result.refusal or {}
    assert result.code == "frame_unavailable"
    assert envelope["message"] == public_message(
        "describe_frame", "frame_unavailable", name="share_of_total"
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
    ],
    ids=["retry", "gone", "revoked"],
)
async def test_every_macro_over_a_frame_whose_record_read_refuses_refuses_as_it_says(
    op: str,
    args: dict[str, Any],
    read: RecordVerdict,
    code: str,
    retry_mode: RetryMode,
    retry_after_s: float | None,
    next_step: str | None,
) -> None:
    """A transient record read refuses retryably and a frame no longer held as such,
    pointing at get_data on the public envelope, never as facts that cannot be read,
    and the macro sends nothing."""
    executor = _Recorded()
    result = await _run(op, args, read, executor)

    envelope = stamped(result.refusal or {}, kind="op", name=op, accepted=list(args))
    assert (
        envelope["code"],
        envelope["retry_mode"],
        envelope.get("retry_after_s"),
        envelope["fix"].get("next_step"),
    ) == (code, retry_mode.value, retry_after_s, next_step)
    assert executor.calls == []


# ----------------------------------------------------------------------------
# total_by


@pytest.mark.parametrize(
    ("facts", "code"),
    [
        (_facts(additive=True), None),
        (_facts(additive=False), "sum_not_additive"),
        (_facts(additive=None), "sum_unstated"),
        (_facts(checked=False), "sum_unstated"),
        (_facts(sum_all="unit_heterogeneous"), "unit_heterogeneous"),
        (_facts(sum_all="move_facts_unread"), "sum_unstated"),
        (_facts(stat_vars=2), "sum_not_additive"),
        (None, "facts_unavailable"),
    ],
)
async def test_total_by_sums_only_where_values_add_across_entities(
    facts: MoveFacts | None, code: str | None
) -> None:
    executor = _Recorded()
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
        (["recipient"], _facts(), None),
        (["recipient"], _facts(sum_over="unit_heterogeneous"), "unit_heterogeneous"),
        (["recipient"], _facts(sum_over="move_facts_unread"), "sum_unstated"),
        (["recipient"], _facts(roles=((PROVIDER, 30),)), "role_unresolved"),
        (["donor", "recipient"], _facts(), "sum_unstated"),
    ],
)
async def test_total_by_groups_by_one_side_only_where_its_stated_sum_runs(
    by: list[str], facts: MoveFacts, code: str | None
) -> None:
    executor = _Recorded()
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
    executor = _Recorded()
    args = {"frame_ref": ETH, "place_level": place_level}
    result = await _run("total_by", args, _facts(sum_all=sum_all), executor)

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


def _share_executor(wholes: list[str] | None) -> _Recorded:
    return _Recorded(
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
    result = await _run("share_of_total", SHARE, _facts(), executor)

    assert result.ok
    assert result.expansion == ("describe_frame", "filter", "describe_frame", "share_of")
    [kept] = executor.sent("filter")
    assert kept["predicates"] == [
        {"kind": "category_match", "column": f"{PROVIDER}_party_kind", "values": ["total"]},
        {"kind": "category_match", "column": f"{PROVIDER}_party_whole", "values": ["true"]},
    ]
    filtered = _frame(2)
    assert executor.sent("describe_frame")[1] == {"frame_ref": filtered, "dimension": PROVIDER}
    assert executor.sent("share_of") == [
        {
            "frame_ref": ETH,
            "numerator_entity": {PROVIDER: "country/USA"},
            "denominator_frame_ref": filtered,
        }
    ]
    assert result.text.endswith("Divisor: DAC, the whole total of financingProvider.")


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
    filtered = _frame(7)
    executor = _share_executor(["DAC"])
    executor.answers["filter"] = op_result(
        "filter",
        ToolResult(content="filter digest", structured_content=filtered, meta=None),
    )
    result = await _run("share_of_total", SHARE, _facts(), executor)

    assert result.ok
    assert executor.sent("share_of")[0]["denominator_frame_ref"] == filtered
    assert result.text.endswith("Divisor: DAC, the whole total of financingProvider.")


async def test_share_of_total_refuses_several_whole_totals_and_lists_them() -> None:
    executor = _share_executor(["DAC", "AllDonors"])
    result = await _run("share_of_total", SHARE, _facts(), executor)

    assert result.code == "whole_ambiguous"
    assert (result.refusal or {})["fix"]["wholes"] == ["DAC", "AllDonors"]
    assert result.expansion == ("describe_frame", "filter", "describe_frame")
    assert executor.sent("share_of") == []


async def test_share_of_total_without_a_whole_total_divides_by_parties_and_residuals() -> None:
    executor = _share_executor(None)
    result = await _run("share_of_total", SHARE, _facts(), executor)

    assert result.expansion == ("describe_frame", "share_of")
    assert executor.sent("share_of") == [
        {"frame_ref": ETH, "numerator_entity": {PROVIDER: "country/USA"}}
    ]
    assert "Divisor: the sum of the frame's financingProvider parties and residuals" in result.text


async def test_share_of_total_takes_an_explicit_whole_over_any_in_the_frame() -> None:
    executor = _share_executor(["DAC", "AllDonors"])
    result = await _run("share_of_total", {**SHARE, "whole_frame_ref": WHOLE}, _facts(), executor)

    assert result.ok
    assert result.expansion == ("share_of",)
    assert executor.sent("share_of") == [
        {
            "frame_ref": ETH,
            "numerator_entity": {PROVIDER: "country/USA"},
            "denominator_frame_ref": WHOLE,
        }
    ]
    assert f"Divisor: the frame given as whole_frame_ref, {WHOLE['spec_id']}." in result.text


@pytest.mark.parametrize(
    ("facts", "code"),
    [
        (_facts(additive=False), "sum_not_additive"),
        (_facts(sum_all="unit_heterogeneous"), "unit_heterogeneous"),
        (_facts(sum_all="place_levels_mixed"), "place_levels_mixed"),
        (_facts(checked=False), "sum_unstated"),
        (_facts(stat_vars=2), "sum_not_additive"),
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
            _facts(),
            _facts(sum_all="place_levels_mixed"),
            "place_levels_mixed",
            id="explicit-whole-refuses",
        ),
        pytest.param(
            True, _facts(additive=False), _facts(), "sum_not_additive", id="explicit-part-refuses"
        ),
        pytest.param(
            False, _facts(stat_vars=2), _facts(), "sum_not_additive", id="marked-part-refuses"
        ),
        pytest.param(
            False,
            _facts(),
            _facts(sum_all="unit_heterogeneous"),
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

    executor = _Recorded() if explicit else _share_executor(["DAC"])
    handler = macro_handlers(facts_of=facts_of)["share_of_total"]
    args = {**SHARE, "whole_frame_ref": WHOLE} if explicit else SHARE
    result = await handler(args, executor)

    assert result.code == code
    assert read == [ETH, WHOLE if explicit else _frame(2)]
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
            code="growth_gap_year",
            retry_mode=RetryMode.CORRECT_AND_RETRY,
            message="2015 holds no value.",
            fix={},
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
        handlers=macro_handlers(facts_of=_of(_facts())),
        executor=_Recorded({"growth": refusal}),
    )

    assert (result.meta or {})[STEPS_META_KEY] == [
        {"id": "t", "op": "top_n", "state": "ok", "code": None, "expansion": ["rank"]},
        {
            "id": "g",
            "op": "change_over",
            "state": "refused",
            "code": "growth_gap_year",
            "expansion": ["growth"],
        },
    ]
    text = result.content[0].text
    message = public_message("growth", "growth_gap_year", name="change_over")
    assert f"g change_over refused (growth_gap_year): {message}" in text
    envelope = json.loads(text.rsplit("\n\n", 1)[-1])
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


# dfo-apis' answers as its conformance clauses C191 and C192 state them: the derived
# manifest states `move_facts`, null when no stored answer states any; the snapshot
# states each listed file's own `move_facts` on its `artifacts[]` entry, and the
# version's only when the files agree.
DIGEST = "sha256:" + "d" * 64
OTHER_DIGEST = "sha256:" + "e" * 64
RENDERING = {"spec_id": ETH["spec_id"], "content_version": "cv_" + "a" * 32}
_CUT = _facts(roles=((PROVIDER, 4),))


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


def _entry(digest: str, move_facts: MoveFacts | None) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "artifact_digest": digest,
        "format": "parquet",
        "bundle": False,
        "layout": "frame",
    }
    if move_facts is not None:
        entry["move_facts"] = move_facts.model_dump(mode="json")
    return entry


def _snapshot_body(
    entries: list[dict[str, Any]], move_facts: MoveFacts | None = None
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "definition": {"spec_id": ETH["spec_id"]},
        "content_version": ETH["content_version"],
        "artifacts": entries,
    }
    if move_facts is not None:
        body["move_facts"] = move_facts.model_dump(mode="json")
    return body


@pytest.fixture
def apis() -> Any:
    """dfo-apis answering each path with the JSON `answers` holds for it, and 404
    otherwise, through a real `UpstreamClient`."""

    def install(answers: Mapping[str, Any]) -> list[str]:
        requested: list[str] = []

        def handler(request: httpx2.Request) -> httpx2.Response:
            requested.append(request.url.path)
            if request.url.path in answers:
                return httpx2.Response(200, json=answers[request.url.path])
            return httpx2.Response(404, json={"code": "snapshot_not_found"})

        client_holder.set_client(
            UpstreamClient(settings=DataMcpSettings(), transport=httpx2.MockTransport(handler))
        )
        return requested

    yield install
    client_holder.set_client(None)


def _path(frame: Mapping[str, str], *, derived: bool = False) -> str:
    door = "/api/datasets/derived" if derived else "/api/datasets"
    return f"{door}/{frame['spec_id']}/{frame['content_version']}"


@pytest.fixture
async def records() -> Any:
    """A materialisation store of its own, holding no mint record until a test puts one."""
    store = InMemoryMaterialisationStore()
    previous = get_frame_store()
    set_store(store)
    yield store
    set_store(previous)


def _record(frame: Mapping[str, str], digest: str | None) -> MintRecord:
    """The mint record of a rendering of `ETH`'s dataset version fetched with columns,
    read from the file `digest` names."""
    return MintRecord(
        frame=FrameRef.model_validate(frame),
        dataset=FrameRef.model_validate(ETH),
        options={"columns": ["financingProvider"]},
        artifact_digest=digest,
    )


@pytest.mark.parametrize("stated", [_facts(), None], ids=["stated", "null"])
async def test_stated_facts_of_a_derived_frame_read_its_derived_manifest(
    apis: Any, stated: MoveFacts | None
) -> None:
    requested = apis({_path(WHOLE, derived=True): _derived(stated)})

    assert await stated_facts(WHOLE) == stated
    assert requested == [_path(WHOLE, derived=True)]


_NO_RECORD = "no record"


@pytest.mark.parametrize(
    ("digest", "body", "expected"),
    [
        pytest.param(
            _NO_RECORD,
            _snapshot_body([_entry(DIGEST, _facts())], _facts()),
            None,
            id="no-record",
        ),
        pytest.param(
            None,
            _snapshot_body([_entry(DIGEST, _facts())], _facts()),
            None,
            id="record-names-no-file",
        ),
        pytest.param(
            DIGEST,
            _snapshot_body([_entry(OTHER_DIGEST, _facts())], _facts()),
            None,
            id="file-unlisted-though-the-version-states-facts",
        ),
        pytest.param(
            DIGEST,
            _snapshot_body([_entry(OTHER_DIGEST, _facts()), _entry(DIGEST, None)], _facts()),
            None,
            id="file-listed-with-no-facts",
        ),
        pytest.param(
            DIGEST,
            _snapshot_body([_entry(OTHER_DIGEST, _facts()), _entry(DIGEST, _CUT)], _facts()),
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
    expected: MoveFacts | None,
) -> None:
    """A frame `get_data` fetched with columns is held under a pair apis never stored;
    its mint record names the dataset version and the file whose facts apply. With no
    record, or a record naming no file, no snapshot is read, and the version's own
    `move_facts` are read in no case."""
    if digest != _NO_RECORD:
        await records.put_mint_record(_record(RENDERING, digest))
    requested = apis({_path(ETH): body})

    assert await stated_facts(RENDERING) == expected
    assert requested == ([_path(ETH)] if digest == DIGEST else [])


@pytest.mark.usefixtures("records")
@pytest.mark.parametrize(
    ("status", "code", "expected"),
    [
        (410, "artifact_expired", RecordVerdict(verdict=Verdict.GONE)),
        (410, "snapshot_revoked", RecordVerdict(verdict=Verdict.REVOKED)),
        (503, "service_unavailable", RecordVerdict(verdict=Verdict.RETRY, service="dfo-apis")),
        (404, "snapshot_not_found", None),
    ],
    ids=["gone", "revoked", "unread", "not-named"],
)
async def test_a_spec_frame_whose_record_read_refuses_states_its_verdict(
    apis: Any, status: int, code: str, expected: RecordVerdict | None
) -> None:
    """The store holds no record and dfo-apis' name of the frame answers `code`: a
    refusing verdict is the facts' answer, and a frame nothing names has no facts. No
    snapshot is read in any case."""
    requested = apis({})
    body = {"code": code, "retryable": status == 503, "detail": code}
    set_record_lookup(
        LiveApisClient(
            base_url="http://apis.test",
            transport=httpx2.MockTransport(lambda _: httpx2.Response(status, json=body)),
            max_attempts=1,
        )
    )

    assert await stated_facts(RENDERING) == expected
    assert requested == []


async def test_a_spec_frame_without_its_mint_record_goes_to_apis_under_a_pair_it_never_stored(
    records: InMemoryMaterialisationStore,
) -> None:
    """A public `get_data` frame is held under a pair of its own: the enrichment columns
    it names give its `content_version`. Every verb sends it to apis as the dataset pair
    its mint record names (`holder.frame_mint_record`, `analysis_mcp.runner.tree.root_node`), so without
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
    await records.put_mint_record(_record(rendering, DIGEST))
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
    [pytest.param(_facts(), "ok", id="stated"), pytest.param(None, "refused", id="none")],
)
async def test_filter_then_total_by_reads_the_filter_steps_facts_and_no_snapshot(
    snapshot: Any, catalogue: Catalogue, stated: MoveFacts | None, state: str
) -> None:
    """A frame an earlier step produced has the facts that step stated, none included:
    `total_by` reads them and asks dfo-apis for nothing."""
    filtered = _frame(5)
    kept = OpResult(
        op="filter",
        content=[TextContent(type="text", text="filter digest")],
        frame_ref=filtered,
        meta=moves_meta(
            FrameFacts(frame_ref=FrameRef.model_validate(filtered), rows=4, move_facts=stated)
        ),
        expansion=("filter",),
    )
    executor = _Recorded({"filter": kept})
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
    requested = apis({_path(WHOLE, derived=True): _derived(None)})
    executor = _Recorded()
    handler = macro_handlers(facts_of=stated_facts)["total_by"]

    result = await handler({"frame_ref": WHOLE}, executor)

    assert result.code == "facts_unavailable"
    assert (result.refusal or {})["fix"]["verb"] == "aggregate"
    assert executor.calls == []
    assert requested == [_path(WHOLE, derived=True)]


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
    fake = snapshot(_snapshot_body([_entry(DIGEST, _facts(roles=(("reporter", 5),)))]))

    async def verdict(spec_id: str, content_version: str, **_: Any) -> RecordVerdict:
        return verdict_of(_record({"spec_id": spec_id, "content_version": content_version}, DIGEST))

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
    assert (result.meta or {})[STEPS_META_KEY] == [
        {"id": "tot", "op": "total_by", "state": "ok", "code": None, "expansion": ["aggregate"]}
    ]
    assert result.content[0].text.startswith("run_steps: 1 ok.\n- tot total_by ok: ")
    [read, derived] = fake.paths
    assert read == _path(ETH)
    assert derived.startswith("/api/datasets/derived/ops_")


def test_an_unresolved_side_word_is_echoed_capped() -> None:
    refusal = resolve("x" * 5000, [PROVIDER])

    assert isinstance(refusal, PickRefusal)
    assert "...(truncated)" in refusal.message
    assert len(refusal.message) < MAX_LABEL_CHARS + 200


class _ShareRunsTheRoot(_Recorded):
    """`_share_executor(None)`, whose `share_of` child writes a mint record of the part's
    frame mid-call, then reads the frame's root as analysis-mcp's in-process verb does
    (`analysis_mcp.runner.tree.root_node`), keeping the pair the root names."""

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
        asked.append(request.url.path)
        return httpx2.Response(200, json=name)

    set_record_lookup(
        LiveApisClient(
            base_url="http://apis.test", transport=httpx2.MockTransport(apis_name), max_attempts=1
        )
    )
    snapshot(_snapshot_body([_entry(DIGEST, _facts())]))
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
