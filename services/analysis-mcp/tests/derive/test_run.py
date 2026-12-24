"""Verb calls over `/v2` frames, answered by dfo-apis' recorded derived datasets
(`testkit.derives`)."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Iterator, Mapping
from dataclasses import replace
from typing import Any

import httpx2
import pytest
from analysis_mcp.derive.compile import SourceFrame
from analysis_mcp.derive.lines import Lines
from analysis_mcp.derive.sources import DerivedApis, Source, derived_apis_holder
from analysis_mcp.runner import verbs
from analysis_mcp.runner.derived import RunnerClient, runner_holder
from common.apis.client import LiveApisClient
from common.materialisation.frame_codec import frame_from_verified_parquet_bytes
from common.materialisation.frame_ref import FrameRef
from common.materialisation.stores.holder import set_store
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.materialisation.trace import MaterialisationTrace
from common.mcp.meta_keys import RESULT_CAVEATS_META_KEY
from common.moves.rules import frame_moves
from common.reading.breakdown_labels import NODES_PATH
from fastmcp.tools import ToolResult
from testkit.derives import APIS, RecordedDerives, recording
from testkit.derives.record import CALLS
from testkit.stub_transport import StubTransport, off_contract
from testkit.v2_contract import problem_response

_READ = recording("sources").read
_AID, _TOTALS = _READ
_AID_FRAME = {"spec_id": _AID, "content_version": _READ[_AID]}
_TOTALS_FRAME = {"spec_id": _TOTALS, "content_version": _READ[_TOTALS]}
_PROVIDER, _RECIPIENT = "financingProvider", "financingRecipient"
_GHANA, _KENYA = "country/GHA", "country/KEN"
_POST = ("POST", "/v2/datasets")
_VERSIONS = "/v2/datasets/{id}/versions"
_VERSION = f"{_VERSIONS}/{{cv}}"
_DATA = f"{_VERSION}/data"

type Verb = Callable[..., Awaitable[ToolResult]]
_LABELS = {"country/DEU": "Germany", "country/JPN": "Japan", "country/USA": "United States"}


def _latest(offset: int) -> dict[str, Any]:
    return {"anchor": "latest", "offset": offset}


_FILTER = {
    "frame_ref": _AID_FRAME,
    "predicates": [
        {"kind": "category_match", "column": _RECIPIENT, "values": [_KENYA]},
        {"kind": "ordered_threshold", "column": "value", "op": "gt", "value": 2e7},
    ],
}
_RANK = {"frame_ref": _AID_FRAME, "rank_by": [_PROVIDER], "aggregation": "sum", "limit": 3}
_IN_2022 = {**_RANK, "window_start": "2022", "window_end": "2022"}
_LAST_THREE = {
    **_RANK,
    "frame_ref": _TOTALS_FRAME,
    "rank_by": [_RECIPIENT],
    "window_start": _latest(-2),
    "window_end": _latest(0),
}
_SHARE = {
    "frame_ref": _AID_FRAME,
    "denominator_frame_ref": _TOTALS_FRAME,
    "numerator_entity": {_RECIPIENT: _GHANA},
    "denominator_entity": {_RECIPIENT: _GHANA},
    "numerator_by": [_PROVIDER],
}
_COMPARE = {
    "frame_ref": _AID_FRAME,
    "left_entity": {_RECIPIENT: _GHANA},
    "right_entity": {_RECIPIENT: _KENYA},
    "on": [_PROVIDER],
}
_AGGREGATE = {
    "frame_ref": _AID_FRAME,
    "aggregation": "sum",
    "group_by": [_RECIPIENT, "time_period"],
}
_GROWTH = {
    "frame_ref": _TOTALS_FRAME,
    "entity_by": [_RECIPIENT],
    "window_start": _latest(-3),
    "window_end": _latest(0),
}


@pytest.fixture
def apis() -> Iterator[RecordedDerives]:
    """dfo-apis for the derives and, for the reads the runner's client makes, the
    datasets and the labels of places."""
    recorded = RecordedDerives()
    definitions = {
        exchange["path"]: exchange["reply"]
        for exchange in recording("sources").exchanges
        if exchange["path"].count("/") == 3
    }

    def runner(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == NODES_PATH:
            asked = json.loads(request.content)["dcids"]
            nodes = [
                {"ref": dcid, "kind": "country", "label": _LABELS.get(dcid, dcid)} for dcid in asked
            ]
            return httpx2.Response(200, json={"nodes": nodes})
        reply = definitions.get(request.url.path)
        if reply is None:
            return problem_response("dataset_unknown")
        return httpx2.Response(reply["status"], json=reply["body"])

    async def no_token() -> Mapping[str, str]:
        return {}

    runner_holder.set(
        RunnerClient(
            base_url=APIS,
            timeout_s=5.0,
            read_timeout_s=5.0,
            caller_principal=None,
            auth=no_token,
            transport=StubTransport(runner, apis=APIS),
        )
    )
    derived_apis_holder.set(
        DerivedApis(
            client=LiveApisClient(base_url=APIS, transport=recorded.transport, max_attempts=1),
            max_rows=10_000,
            timeout_s=30.0,
            storage=recorded.storage,
        )
    )
    yield recorded
    derived_apis_holder.set(None)


@pytest.fixture
async def store() -> InMemoryMaterialisationStore:
    """A store holding both frames as `get_data` puts a `/v2` version's."""
    held = InMemoryMaterialisationStore()
    set_store(held)
    for ref in (_AID_FRAME, _TOTALS_FRAME):
        await _put(held, ref)
    return held


async def _put(
    held: InMemoryMaterialisationStore, ref: Mapping[str, str], *, v2_version: bool = True
) -> None:
    trace = MaterialisationTrace(
        upstream_trace={},
        options={},
        dataset_content_version=ref["content_version"],
        v2_version=v2_version,
        **ref,
    )
    # No call reads a stored frame's rows, so both pairs hold the same ones.
    [data] = recording("sources").files.values()
    frame = frame_from_verified_parquet_bytes(data)
    await held.put(FrameRef(**ref), frame=frame, trace=trace, writer="test")


def _facts(name: str, path: str) -> dict[str, Any]:
    """The version facts the recording `name` holds as the answer at `path`."""
    [facts] = [
        exchange["reply"]["body"]
        for exchange in recording(name).exchanges
        if exchange["path"] == path
    ]
    return facts


def _facts_reply(facts: Mapping[str, Any]) -> httpx2.Response:
    return off_contract(
        httpx2.Response(200, json=facts), reason="the pinned contract states no `frame` file"
    )


def _text(result: ToolResult) -> str:
    return "\n".join(block.text for block in result.content)


def _answered(result: ToolResult) -> dict[str, Any]:
    assert result.is_error is False, _text(result)
    assert result.structured_content is not None
    return result.structured_content


def _refused(result: ToolResult) -> dict[str, Any]:
    assert result.is_error is True, _text(result)
    assert result.structured_content is not None
    return result.structured_content


_CALLS = [
    pytest.param(verbs.filter_verb, _FILTER, "call_filter", id="filter"),
    pytest.param(verbs.rank, _IN_2022, "call_rank", id="rank"),
    pytest.param(verbs.rank, _LAST_THREE, "call_rolling_rank", id="rolling-rank"),
    pytest.param(verbs.share_of, _SHARE, "call_share", id="share"),
    pytest.param(verbs.compare, _COMPARE, "call_compare", id="compare"),
    pytest.param(verbs.aggregate, _AGGREGATE, "call_aggregate", id="aggregate"),
    pytest.param(verbs.growth, _GROWTH, "call_growth", id="growth"),
]


@pytest.mark.parametrize(("verb", "arguments", "name"), _CALLS)
async def test_a_call_over_v2_frames_is_one_derived_dataset(
    apis: RecordedDerives,
    store: InMemoryMaterialisationStore,
    verb: Verb,
    arguments: dict[str, Any],
    name: str,
) -> None:
    result = await verb(**arguments)

    answer = _answered(result)
    held = recording(name)
    assert (answer["spec_id"], answer["content_version"]) == (held.dataset_id, held.version_id)
    [posted] = [json.loads(call.content) for call in apis.calls if call.url.path == _POST[1]]
    assert posted == {"derive": held.derive}
    [facts] = [
        exchange["reply"]["body"]
        for exchange in held.exchanges
        if exchange["path"].endswith("/versions")
    ]
    assert answer["rows"] == facts["coverage"]["rows"]
    assert facts["cite_as"] in _text(result)
    moves = frame_moves(result.meta)
    assert moves is not None
    assert moves.frame_ref == FrameRef(**_pair(answer))


def test_each_recorded_call_is_one_a_verb_makes() -> None:
    """The tests above post the bodies the compiler writes, so a call that is recorded and
    matches none of them is stale."""
    refused = {"call_share_of_own_total", "call_join"}

    assert {case.values[2] for case in _CALLS} | refused == CALLS.keys()
    assert all(recording(name).derive == derive for name, derive in CALLS.items())


def _pair(answer: Mapping[str, Any]) -> dict[str, str]:
    return {name: answer[name] for name in ("spec_id", "content_version")}


async def test_a_ranking_lists_its_rows_in_rank_order_with_labels_and_unit(
    apis: RecordedDerives, store: InMemoryMaterialisationStore
) -> None:
    lines = _text(await verbs.rank(**_IN_2022)).splitlines()

    assert [line for line in lines if line.startswith("  - ")] == [
        "  - United States: US$752.1 million",
        "  - Japan: US$247.7 million",
        "  - Germany: US$176.3 million",
    ]


async def test_relative_years_state_the_years_used(
    apis: RecordedDerives, store: InMemoryMaterialisationStore
) -> None:
    path = f"/v2/datasets/{recording('call_growth').dataset_id}/versions"
    facts = _facts("call_growth", path)
    left_out = [{"input": "in0", "label": "Ghana"}, {"input": "in0", "label": "Kenya"}]
    resolved = facts["resolved_periods"] | {"left_out": left_out}
    apis.answer_next("POST", _VERSIONS, _facts_reply(facts | {"resolved_periods": resolved}))

    result = await verbs.growth(**_GROWTH)

    time = _answered(result)["time"]
    assert (time["kind"], time["start"], time["end"]) == ("interval", "2019", "2022")
    assert "The latest year is 2022" in _text(result)
    assert "2 series have no value for it" in _text(result)


async def test_a_result_is_read_by_its_dataset_in_a_later_call(apis: RecordedDerives) -> None:
    """The later call finds the result in the store, and reads no definition, version or
    file of it again."""
    store = InMemoryMaterialisationStore()
    set_store(store)
    await _put(store, _AID_FRAME)
    first = _pair(_answered(await verbs.aggregate(**_AGGREGATE)))
    held = await store.get(FrameRef(**first))
    assert held is not None
    assert held[0].num_rows == 10
    assert first == _TOTALS_FRAME
    before = len(apis.calls)

    grown = _answered(await verbs.growth(**{**_GROWTH, "frame_ref": first}))

    assert grown["spec_id"] == recording("call_growth").dataset_id
    assert apis.routes()[before:] == ["POST /v2/datasets", f"POST {_VERSIONS}", f"GET {_DATA}"]


async def test_a_derived_frame_no_call_of_this_process_built_is_read_through_its_inputs(
    apis: RecordedDerives, store: InMemoryMaterialisationStore
) -> None:
    result = await verbs.growth(**_GROWTH)

    assert _answered(result)["role_keys"] == [_RECIPIENT]
    read = [call.url.path for call in apis.calls if call.method == "GET"]
    assert f"/v2/datasets/{_TOTALS}" in read
    assert f"/v2/datasets/{_AID}" in read


async def test_a_frame_the_store_does_not_take_is_still_answered(
    apis: RecordedDerives, store: InMemoryMaterialisationStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def failing(*_: Any, **__: Any) -> None:
        raise OSError("storage unreachable")

    monkeypatch.setattr(store, "put", failing)

    assert _answered(await verbs.aggregate(**_AGGREGATE))["rows"] == 10


async def test_a_bare_dataset_id_is_read_at_its_latest_version(
    apis: RecordedDerives, store: InMemoryMaterialisationStore
) -> None:
    result = await verbs.filter_verb(**{**_FILTER, "frame_ref": {"spec_id": _AID}})

    assert _answered(result)["spec_id"] == recording("call_filter").dataset_id
    assert _text(result).startswith(
        f"{_AID} was read at its newest version, {_AID_FRAME['content_version']}."
    )


async def test_an_input_that_moved_is_stated(
    apis: RecordedDerives, store: InMemoryMaterialisationStore
) -> None:
    older = {"spec_id": _AID, "content_version": "cv_" + "1" * 32}
    await _put(store, older)
    facts = _facts("sources", _VERSIONS.replace("{id}", _AID))
    apis.answer_next("GET", _VERSION, _facts_reply(facts | {"id": older["content_version"]}))

    result = await verbs.aggregate(**{**_AGGREGATE, "frame_ref": older})

    _answered(result)
    assert result.meta is not None
    [caveat] = result.meta[RESULT_CAVEATS_META_KEY]
    assert _AID_FRAME["content_version"] in caveat
    assert older["content_version"] in caveat
    assert caveat in _text(result)


async def test_unmatched_members_are_counted_on_the_side_the_call_names(
    apis: RecordedDerives, store: InMemoryMaterialisationStore
) -> None:
    """The derive subtracts the call's left side, `frame_ref`, from its right one."""
    held = recording("call_compare")
    last = held.derive["steps"][-1]
    pair = [{"id": _GHANA, "label": "Ghana"}, {"id": _KENYA, "label": "Kenya"}]
    warnings = [
        {
            "code": "members_left_out",
            "severity": "warn",
            "detail": f"The step {last['as']} leaves out {count} members of {last[side]}.",
            "params": {"kind": kind, "step": last["as"], "input": last[side], **named},
        }
        for side, count, kind, named in (
            ("input", 2, "unmatched", {"members": pair, "count": 2}),
            ("of", 1, "zero_denominator", {"combinations": [pair], "count": 1}),
            ("of", 2, "period_unmatched", {"combinations": [pair, pair]}),
            # A kind this service has no rule for is no unmatched member, and is still stated.
            ("of", 4, "withheld", {"members": pair, "count": 4}),
        )
    ]
    facts = _facts("call_compare", f"/v2/datasets/{held.dataset_id}/versions")
    apis.answer_next("POST", _VERSIONS, _facts_reply(facts | {"warnings": warnings}))

    result = await verbs.compare(**_COMPARE)

    answer = _answered(result)
    assert (answer["dropped_key_count"], answer["right_dropped_key_count"]) == (3, 2)
    assert [warning["message"] for warning in answer["warnings"]] == [
        "The step compare leaves out 2 members of the right side.",
        "The step compare leaves out 1 members of the left side.",
        "The step compare leaves out 2 members of the left side.",
        "The step compare leaves out 4 members of the left side.",
    ]


async def test_a_frame_of_each_kind_is_refused(
    apis: RecordedDerives, store: InMemoryMaterialisationStore
) -> None:
    older = {"spec_id": "ops_" + "1" * 32, "content_version": "ocv_" + "1" * 32}

    refusal = _refused(await verbs.share_of(**{**_SHARE, "denominator_frame_ref": older}))

    assert (refusal["code"], refusal["retry_mode"]) == (
        "derived_dataset_unavailable",
        "correct_and_retry",
    )
    assert refusal["fix"] == {"spec_id": older["spec_id"]}
    assert apis.calls == []


async def test_an_unread_frame_beside_a_v2_frame_is_retried(
    apis: RecordedDerives, store: InMemoryMaterialisationStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A frame whose record the store failed to read is not said to be of another kind."""
    unread = {"spec_id": _TOTALS, "content_version": "cv_" + "1" * 32}
    get_trace = store.get_trace

    async def failing(ref: FrameRef) -> Any:
        if ref.content_version == unread["content_version"]:
            raise OSError("storage unreachable")
        return await get_trace(ref)

    monkeypatch.setattr(store, "get_trace", failing)

    refusal = _refused(await verbs.share_of(**{**_SHARE, "denominator_frame_ref": unread}))

    assert (refusal["code"], refusal["retry_mode"]) == ("service_unavailable", "retry_after_delay")


async def test_an_anchor_over_a_v2_frame_is_refused_for_relative_years(
    apis: RecordedDerives, store: InMemoryMaterialisationStore
) -> None:
    refusal = _refused(
        await verbs.resolve_anchor(
            populations=[{"spec_id": _AID, "bindings": {}}], roots=[_AID_FRAME]
        )
    )

    assert refusal["code"] == "derived_dataset_unavailable"
    assert '{"anchor": "latest", "offset": 0}' in refusal["message"]


async def test_a_place_level_is_refused_with_the_filter_that_stands_in(
    apis: RecordedDerives, store: InMemoryMaterialisationStore
) -> None:
    refusal = _refused(await verbs.aggregate(**_AGGREGATE, place_level="Country"))

    assert (refusal["code"], refusal["fix"]["reason"]) == ("op_spec_invalid", "place_level")
    assert f"category_match on {_RECIPIENT}" in refusal["message"]
    assert _POST[1] not in [call.url.path for call in apis.calls]


async def test_a_form_v2_lacks_is_refused_by_the_argument_that_states_it(
    apis: RecordedDerives, store: InMemoryMaterialisationStore
) -> None:
    refusal = _refused(await verbs.share_of(**{**_SHARE, "denominator_frame_ref": None}))

    assert refusal["upstream_code"] == "request_invalid"
    assert refusal["retry_mode"] == "correct_and_retry"
    assert refusal["fix"]["parameter"] == "denominator_by"


async def test_rows_that_repeat_a_member_are_refused_by_the_columns_argument(
    apis: RecordedDerives, store: InMemoryMaterialisationStore
) -> None:
    refusal = _refused(
        await verbs.join(
            frame_ref=_AID_FRAME, right_frame_ref=_TOTALS_FRAME, join_keys=[_RECIPIENT]
        )
    )

    assert (refusal["code"], refusal["retry_mode"]) == ("role_ambiguous", "correct_and_retry")
    assert "Change join_keys" in refusal["message"]


@pytest.mark.parametrize(
    ("verb", "arguments", "pointer", "argument"),
    [
        (verbs.aggregate, _AGGREGATE, "/derive/steps/0/by", "group_by"),
        (verbs.aggregate, _AGGREGATE, "/derive/inputs/in0", "frame_ref"),
        (verbs.filter_verb, _FILTER, "/derive/steps/1/where/value", "predicates"),
        (verbs.rank, _IN_2022, "/derive/steps/1/by", "rank_by"),
        (verbs.rank, _LAST_THREE, "/derive/steps/0/period", "window_start"),
        (verbs.growth, _GROWTH, "/derive/steps/0/period/to", "window_end"),
        (verbs.share_of, _SHARE, "/derive/steps/1/where", "numerator_entity"),
        (verbs.share_of, _SHARE, "/derive/steps/2/of", "denominator_frame_ref"),
        (verbs.compare, _COMPARE, "/derive/steps/4/by", "on"),
    ],
)
async def test_a_refused_step_names_the_calls_own_argument(
    apis: RecordedDerives,
    store: InMemoryMaterialisationStore,
    verb: Verb,
    arguments: dict[str, Any],
    pointer: str,
    argument: str,
) -> None:
    apis.answer_next(*_POST, _step_refused("role_ambiguous", pointer=pointer))

    refusal = _refused(await verb(**arguments))

    assert (refusal["code"], refusal["retry_mode"]) == ("role_ambiguous", "correct_and_retry")
    assert refusal["fix"]["parameter"] == argument
    assert _PROVIDER in refusal["fix"]["detail"]
    assert "in0" not in refusal["message"]


def _step_refused(cause: str, *, pointer: str) -> httpx2.Response:
    return problem_response(
        "derive_step_invalid",
        cause=cause,
        pointer=pointer,
        detail="in0 has no column crsPurpose. Its columns: provider, recipient.",
    )


async def test_mixed_place_levels_are_mended_by_a_filter(
    apis: RecordedDerives, store: InMemoryMaterialisationStore
) -> None:
    apis.answer_next(*_POST, _step_refused("place_levels_mixed", pointer="/derive/steps/0/by"))

    refusal = _refused(await verbs.aggregate(**_AGGREGATE))

    assert refusal["code"] == "place_levels_mixed"
    assert "category_match" in refusal["message"]


async def test_a_calculation_over_rank_positions_is_refused_as_version_1_does(
    apis: RecordedDerives, store: InMemoryMaterialisationStore
) -> None:
    """Whether the compiler finds it or dfo-apis does, code and edit are the same."""
    # A process holds the lines of each dataset it built, which say the values are positions.
    lines = Lines(keys=frozenset({"recipient"}), positions=True)
    derived_apis_holder.get().keep(
        Source(
            frame=SourceFrame(
                dataset_id=_TOTALS, version_id=_TOTALS_FRAME["content_version"], lines=lines
            ),
            columns={"recipient": _RECIPIENT},
        )
    )
    compiled = _refused(await verbs.growth(**_GROWTH))
    assert apis.calls == []

    derived_apis_holder.get().keep(
        Source(
            frame=SourceFrame(
                dataset_id=_TOTALS,
                version_id=_TOTALS_FRAME["content_version"],
                lines=replace(lines, positions=False),
            ),
            columns={"recipient": _RECIPIENT},
        )
    )
    apis.answer_next(
        *_POST, _step_refused("derived_input_ordinal", pointer="/derive/steps/0/input")
    )
    posted = _refused(await verbs.growth(**_GROWTH))

    for refusal in (compiled, posted):
        assert (refusal["code"], refusal["retry_mode"]) == (
            "derived_input_ordinal",
            "correct_and_retry",
        )
        assert 'change="absolute"' in refusal["message"]


async def test_a_growth_that_starts_after_the_latest_year_names_its_window(
    apis: RecordedDerives, store: InMemoryMaterialisationStore
) -> None:
    apis.answer_next(
        "POST",
        _VERSIONS,
        problem_response(
            "derive_step_invalid",
            cause="stat_var_unresolved",
            detail="The period of the step step0 ends before it starts, counted from the latest "
            "period of the inputs. Choose an earlier from or a later to.",
        ),
    )

    refusal = _refused(await verbs.growth(**_GROWTH))

    assert refusal["code"] == "stat_var_unresolved"
    assert "window_start or window_end" in refusal["message"]
    assert "step0" not in refusal["message"]


async def test_too_sparse_a_side_is_refused_with_the_filter_that_mends_it(
    apis: RecordedDerives, store: InMemoryMaterialisationStore
) -> None:
    """dfo-apis checks the coverage of a step the call did not write."""
    apis.answer_next(
        "POST",
        _VERSIONS,
        problem_response(
            "derive_step_invalid",
            cause="coverage_insufficient",
            detail="The step step3 would read too few of the values its members and periods "
            "should have.",
        ),
    )

    refusal = _refused(await verbs.compare(**_COMPARE))

    assert refusal["code"] == "coverage_insufficient"
    assert "The left side would read" in refusal["message"]
    assert "Filter the frame" in refusal["message"]


async def test_a_busy_dfo_apis_is_refused_with_its_wait(
    apis: RecordedDerives, store: InMemoryMaterialisationStore
) -> None:
    apis.answer_next(*_POST, problem_response("rate_limited"))

    refusal = _refused(await verbs.aggregate(**_AGGREGATE))

    assert refusal["retry_mode"] == "retry_after_delay"
    assert refusal["retry_after_s"] > 0
