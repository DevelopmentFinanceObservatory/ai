"""`resolve_labels`: a step's entity bindings named by label become the frame's values."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any

import httpx2
import pytest
from analysis_mcp.digest.shared import PRIVATE_TAG, cell_label, key_text
from analysis_mcp.runner.derived import (
    DerivedUnread,
    RunnerClient,
    read_graph_nodes,
    runner_holder,
)
from common.mcp.refusal import RetryMode
from common.reading.breakdown_labels import MAX_LABELLED_CELLS, NODE_BATCH_DCIDS, label_cells
from common.service.settings import Readers
from fastmcp.tools.base import ToolResult
from harness.public_mcp.ops.answers import refused_op
from harness.public_mcp.ops.executor import OpResult, op_result
from harness.public_mcp.tools.steps import labels as labels_module
from harness.public_mcp.tools.steps.labels import (
    BATCHES_IN_FLIGHT,
    MAX_LABELLED_VALUES,
    UNMATCHED,
    resolve_labels,
)
from mcp.types import TextContent
from presentation_mcp.assembler.contract import Refusal
from presentation_mcp.tools import _refusal_result
from testkit.stub_transport import StubTransport
from testkit.v2_contract import problem, problem_response

_FRAME = {"spec_id": "ops_" + "1" * 32, "content_version": "ocv_" + "1" * 32}
_RIGHT = {"spec_id": "ops_" + "2" * 32, "content_version": "ocv_" + "2" * 32}
_DONORS = ("country/USA", "country/GBR", "country/US2")
_LABELS = {
    "country/USA": "United States",
    "country/GBR": "United Kingdom",
    # A second value under the label of another, as a source can name two parties alike.
    "country/US2": "United States",
}


@pytest.fixture(autouse=True)
def _no_cached_labels() -> Iterator[None]:
    """Each test reads labels the process has not kept from another."""
    labels_module._LABELS_CACHE.clear()
    yield
    labels_module._LABELS_CACHE.clear()
    assert dict(labels_module._LABEL_READS) == {}


def _undeclared() -> OpResult:
    """`describe_frame`'s refusal of a dimension the frame does not declare, as
    presentation-mcp renders dfo-apis' problem."""
    stated = problem("request_invalid", parameter="dimension")
    refusal = Refusal(
        error=stated["code"],
        retry=RetryMode.CORRECT_AND_RETRY,
        detail=stated["detail"],
        parameter=stated["parameter"],
    )
    return op_result("describe_frame", _refusal_result(refusal, tool="describe_frame"))


class _Described:
    """An executor answering `describe_frame` with `values` per frame, or `refusal`;
    `view` adds keys to each view. A dimension outside `columns`, when given, is
    refused as undeclared."""

    def __init__(
        self,
        values: Mapping[str, Sequence[str]],
        refusal: OpResult | None = None,
        view: Mapping[str, Any] | None = None,
        columns: Sequence[str] | None = None,
    ) -> None:
        self.values = values
        self.refusal = refusal
        self.view = view or {}
        self.columns = columns
        self.calls: list[tuple[str, str]] = []

    async def call(self, tool: str, arguments: Mapping[str, Any]) -> OpResult:
        assert tool == "describe_frame"
        spec_id = arguments["frame_ref"]["spec_id"]
        self.calls.append((spec_id, arguments["dimension"]))
        if self.refusal is not None:
            return self.refusal
        if self.columns is not None and arguments["dimension"] not in self.columns:
            return _undeclared()
        view = {
            "dimension": arguments["dimension"],
            "values": list(self.values[spec_id]),
            **self.view,
        }
        return op_result(
            tool,
            ToolResult(content=[TextContent(type="text", text="view")], structured_content=view),
        )


class _Labels:
    """Graph labels by value, recording each read; a read that `fails` answers `None`,
    as `_graph_labels` does when a batch fails."""

    def __init__(self, *, fails: bool = False) -> None:
        self.reads: list[str] = []
        self.fails = fails

    async def __call__(
        self, cells: Sequence[tuple[str, str]], column: str
    ) -> Mapping[str, str] | None:
        self.reads.append(column)
        if self.fails:
            return None
        return {value: _LABELS[value] for _, value in cells if value in _LABELS}


@pytest.mark.parametrize(
    ("given", "resolved", "label_reads"),
    [
        ("UNITED KINGDOM", "country/GBR", 1),
        ("country/GBR", "country/GBR", 0),
        # A digest prints a private party's label with `PRIVATE_TAG` after it.
        (f"United Kingdom{PRIVATE_TAG}", "country/GBR", 1),
    ],
    ids=["label", "id", "private-tag"],
)
async def test_a_binding_named_by_its_label_becomes_the_frames_value(
    given: str, resolved: str, label_reads: int
) -> None:
    """An exact, case-folded label match replaces the value, as does the label a digest
    prints for a private party; a value the frame holds is sent as given with no label
    read."""
    executor = _Described({_FRAME["spec_id"]: _DONORS})
    labels = _Labels()

    arguments = await resolve_labels(
        "compare",
        {"frame_ref": _FRAME, "left_entity": {"donor": given}},
        executor,
        read_labels=labels,
    )

    assert arguments == {"frame_ref": _FRAME, "left_entity": {"donor": resolved}}
    assert len(labels.reads) == label_reads


async def test_each_binding_reads_the_frame_it_binds_against_and_each_column_once() -> None:
    """`right_entity` binds against `right_frame_ref`, and each `category_match`
    predicate's values against `frame_ref`, whose column was read for `left_entity`."""
    executor = _Described({_FRAME["spec_id"]: _DONORS, _RIGHT["spec_id"]: ("country/FRA",)})

    arguments = await resolve_labels(
        "compare",
        {
            "frame_ref": _FRAME,
            "right_frame_ref": _RIGHT,
            "left_entity": {"donor": "United Kingdom"},
            "right_entity": {"donor": "country/FRA"},
            "predicates": [
                {"kind": "category_match", "column": "donor", "values": ["united kingdom"]},
                {"kind": "ordered_threshold", "column": "value", "op": "gt", "value": 1},
            ],
        },
        executor,
        read_labels=_Labels(),
    )

    assert isinstance(arguments, dict)
    assert arguments["left_entity"] == {"donor": "country/GBR"}
    assert arguments["right_entity"] == {"donor": "country/FRA"}
    assert arguments["predicates"][0]["values"] == ["country/GBR"]
    assert arguments["predicates"][1] == {
        "kind": "ordered_threshold",
        "column": "value",
        "op": "gt",
        "value": 1,
    }
    assert executor.calls == [(_FRAME["spec_id"], "donor"), (_RIGHT["spec_id"], "donor")]


async def test_a_label_naming_two_values_refuses_naming_both() -> None:
    executor = _Described({_FRAME["spec_id"]: _DONORS})

    refused = await resolve_labels(
        "share_of_total",
        {"frame_ref": _FRAME, "part": {"donor": "United States"}},
        executor,
        read_labels=_Labels(),
    )

    assert isinstance(refused, OpResult)
    assert refused.code == "entity_label_ambiguous"
    assert refused.refusal is not None
    assert refused.refusal["fix"] == {
        "column": "donor",
        "values": ["country/USA", "country/US2"],
    }


async def test_a_refused_column_read_is_the_steps_refusal() -> None:
    """A step whose frame cannot be described is refused as the read was, with no label
    read, as a macro answers a child's refusal."""
    refusal = refused_op(
        "describe_frame",
        code="frame_not_held",
        retry_mode=RetryMode.CORRECT_AND_RETRY,
        message="Not held.",
        fix={},
    )
    labels = _Labels()

    refused = await resolve_labels(
        "compare",
        {"frame_ref": _FRAME, "left_entity": {"donor": "United Kingdom"}},
        _Described({}, refusal=refusal),
        read_labels=labels,
    )

    assert refused is refusal
    assert labels.reads == []


_MANY = tuple(f"country/C{number:03d}" for number in range(MAX_LABELLED_CELLS + 1))


@pytest.mark.parametrize(
    ("column", "plural"),
    [("origin", "providers"), ("destination", "recipients"), ("donor", "members")],
)
@pytest.mark.parametrize(
    ("values", "given", "shown", "reads", "how"),
    [
        (
            _DONORS,
            "united states of america",
            '"united states of america"',
            1,
            "nor the label of any",
        ),
        # A quote inside the value is escaped, so it cannot close the quotation.
        (_DONORS, 'the "US"', '"the \\"US\\""', 1, "nor the label of any"),
        # A column of more values than a digest labels at once is matched all the same.
        (_MANY, "Kenya", '"Kenya"', 1, "nor the label of any"),
    ],
    ids=["no-label-matches", "quoted-value", "many-values"],
)
async def test_a_value_no_member_matches_refuses_naming_it(
    values: tuple[str, ...],
    given: str,
    shown: str,
    reads: int,
    how: str,
    column: str,
    plural: str,
) -> None:
    """A value neither among the column's values nor any one's label refuses before
    the op runs: `filter` would keep no row and say nothing, and `compare` and
    `share_of` would refuse by periods alone. The message names the column's members
    by their role noun, and the column itself only as describe's argument."""
    labels = _Labels()

    refused = await resolve_labels(
        "filter",
        {
            "frame_ref": _FRAME,
            "predicates": [{"kind": "category_match", "column": column, "values": [given]}],
        },
        _Described({_FRAME["spec_id"]: values}),
        read_labels=labels,
    )

    assert isinstance(refused, OpResult)
    assert (refused.code, (refused.refusal or {}).get("fix")) == (
        "entity_value_unmatched",
        {"column": column, "value": given},
    )
    message = str((refused.refusal or {}).get("message"))
    assert message.startswith(f"No member matched {shown}: it is not one of the {plural} ")
    assert how.format(plural=plural) in message
    # /mcp lists describe, which reads a frame's column through `dimension`.
    assert message.endswith(
        f'Call describe with the frame as ref and dimension "{column}" for its values.'
    )
    assert len(labels.reads) == reads


@pytest.mark.parametrize(
    "view", [{"truncated": True}, {"total_count": 9}], ids=["truncated", "counted-past-the-list"]
)
async def test_a_column_listed_only_in_part_sends_the_value_as_given(
    view: Mapping[str, Any],
) -> None:
    """A value missing from a list that holds only part of the column may be in the
    rest, so it is sent as given for the op to answer."""
    labels = _Labels()

    arguments = await resolve_labels(
        "compare",
        {"frame_ref": _FRAME, "left_entity": {"donor": "Kenya"}},
        _Described({_FRAME["spec_id"]: _DONORS}, view=view),
        read_labels=labels,
    )

    assert arguments == {"frame_ref": _FRAME, "left_entity": {"donor": "Kenya"}}
    assert labels.reads == []


async def test_a_failed_label_read_refuses_to_retry_and_names_no_mismatch() -> None:
    """A label read that fails may have missed a correct label, so the step refuses to
    be sent again after a wait, stating the column and the value its `fix` holds."""
    refused = await resolve_labels(
        "compare",
        {"frame_ref": _FRAME, "left_entity": {"donor": "United Kingdom"}},
        _Described({_FRAME["spec_id"]: _DONORS}),
        read_labels=_Labels(fails=True),
    )

    assert isinstance(refused, OpResult)
    envelope = refused.refusal or {}
    assert (refused.code, envelope["retry_mode"], envelope["fix"]) == (
        "service_unavailable",
        RetryMode.RETRY_AFTER_DELAY.value,
        {"column": "donor", "value": "United Kingdom"},
    )
    assert envelope["retry_after_s"] > 0
    assert '"United Kingdom"' in envelope["message"]
    assert "No member matched" not in envelope["message"]


async def test_a_role_word_key_reads_the_column_it_names() -> None:
    """`share_of_total`'s `part` names its column by a role word, which the frame
    declares no dimension for, so the label resolves against the role's column, and
    the binding keeps the role word for the op to resolve."""
    executor = _Described({_FRAME["spec_id"]: _DONORS}, columns=["financingProvider"])

    arguments = await resolve_labels(
        "share_of_total",
        {"frame_ref": _FRAME, "part": {"donor": "United Kingdom"}, "over": "donor"},
        executor,
        read_labels=_Labels(),
    )

    assert arguments == {
        "frame_ref": _FRAME,
        "part": {"donor": "country/GBR"},
        "over": "donor",
    }
    assert executor.calls == [
        (_FRAME["spec_id"], "donor"),
        (_FRAME["spec_id"], "financingProvider"),
    ]


@pytest.mark.parametrize(
    ("key", "given"), [("sector", "Health"), ("donor", "")], ids=["no-such-column", "empty"]
)
async def test_a_value_no_column_read_can_check_is_sent_as_given(key: str, given: str) -> None:
    """A key that names no column of the frame, even as a role word, and an empty value
    are sent as given, for the op to answer in its own words."""
    labels = _Labels()

    arguments = await resolve_labels(
        "compare",
        {"frame_ref": _FRAME, "left_entity": {key: given}},
        _Described({_FRAME["spec_id"]: _DONORS}, columns=["donor"]),
        read_labels=labels,
    )

    assert arguments == {"frame_ref": _FRAME, "left_entity": {key: given}}
    assert labels.reads == []


async def _no_token() -> dict[str, str]:
    return {}


def _graph(answer: Callable[[httpx2.Request], httpx2.Response]) -> RunnerClient:
    """The dfo-apis client `read_graph_nodes` sends through, answering by `answer`."""
    return RunnerClient(
        base_url="http://apis.test",
        timeout_s=1.0,
        read_timeout_s=1.0,
        caller_principal=None,
        auth=_no_token,
        live_refresh_principal="refresh",
        api_readers=Readers(native=True),
        transport=StubTransport(answer, apis="http://apis.test"),
    )


def _times_out(request: httpx2.Request) -> httpx2.Response:
    raise httpx2.ReadTimeout("no answer", request=request)


def _country(ref: str, label: str) -> dict[str, Any]:
    return {
        "id": ref,
        "kind": "place",
        "label": label,
        "origin": "base",
        "detail": {
            "ref": ref,
            "kind": "country",
            "label": label,
            "types": ["Country"],
            "description": None,
            "links": {},
            "gaps": [],
            "built_from": {},
            "country": {"contained_in": [], "membership": None},
        },
    }


_USA = {"ref": "country/USA", "kind": "country", "label": "United States"}


@pytest.mark.parametrize(
    ("answer", "read"),
    [
        (
            lambda _: httpx2.Response(
                200, json={"mode": "batch", "items": [_country("country/USA", "United States")]}
            ),
            {"country/USA": "United States"},
        ),
        (
            lambda _: httpx2.Response(
                200, json={"mode": "batch", "items": [{"id": "country/USA", "status": "not_held"}]}
            ),
            {},
        ),
        (lambda _: problem_response("service_unavailable", retry_after=1), None),
        (lambda _: problem_response("rate_limited", retry_after=1), None),
        (_times_out, None),
    ],
    ids=["named", "not-in-the-graph", "503", "429", "timeout"],
)
async def test_the_graph_label_read_tells_a_failed_read_from_an_empty_one(
    answer: Callable[[httpx2.Request], httpx2.Response], read: Mapping[str, str] | None
) -> None:
    """The real `read_graph_nodes` over dfo-apis: a node the graph lacks labels
    nothing, and a read dfo-apis refuses or does not answer is `None`, so the label
    refuses `service_unavailable` rather than calling a correct value unmatched."""
    runner_holder.set(_graph(answer))
    try:
        labels = await labels_module.graph_labels([("donor", "country/USA")], "donor")
    finally:
        runner_holder.set(None)

    assert labels == read


def _countries(count: int) -> dict[str, str]:
    """`count` country dcids and their graph labels, past what one label read of a
    digest covers."""
    return {f"country/C{number:03d}": f"Country {number}" for number in range(count)}


def _graph_of(labels: Mapping[str, str], batches: list[list[str]]) -> RunnerClient:
    """dfo-apis' graph answering each node read from `labels`, recording each batch."""

    def answer(request: httpx2.Request) -> httpx2.Response:
        assert (request.method, request.url.path) == ("GET", "/internal/graph/nodes")
        dcids = request.url.params.get_list("id")
        batches.append(dcids)
        nodes = [_country(dcid, labels[dcid]) for dcid in dcids]
        return httpx2.Response(200, json={"mode": "batch", "items": nodes})

    return _graph(answer)


async def _printed(cell: tuple[str, str]) -> str:
    """The text an analysis digest prints for `cell` as a key: its label, read as the
    runner reads the labels of the cells a digest names
    (`analysis_mcp.runner.pipeline`), through `key_text`."""
    labels = await label_cells(
        [cell], read_nodes=read_graph_nodes, entity_columns=(cell[0],), expected=(DerivedUnread,)
    )
    token = cell_label.set(labels.label)
    try:
        return key_text([cell])
    finally:
        cell_label.reset(token)


async def test_a_label_a_digest_prints_for_a_frame_of_many_values_resolves_in_a_filter() -> None:
    """A digest prints a country by its label alone (`key_text`), so the filter step
    that follows names it by that label. Every value of a column of more than
    `MAX_LABELLED_CELLS` countries is labelled, in batches of `NODE_BATCH_DCIDS`, so the
    label resolves to the frame's value."""
    countries = _countries(MAX_LABELLED_CELLS + 40)
    values = tuple(countries)
    batches: list[list[str]] = []
    runner_holder.set(_graph_of(countries, batches))
    try:
        printed = await _printed(("donor", values[-1]))
        batches.clear()
        arguments = await resolve_labels(
            "filter",
            {
                "frame_ref": _FRAME,
                "predicates": [{"kind": "category_match", "column": "donor", "values": [printed]}],
            },
            _Described({_FRAME["spec_id"]: values}),
        )
    finally:
        runner_holder.set(None)

    assert printed == countries[values[-1]]
    assert isinstance(arguments, dict)
    assert arguments["predicates"][0]["values"] == [values[-1]]
    assert sorted(dcid for batch in batches for dcid in batch) == sorted(values)
    assert max(len(batch) for batch in batches) <= NODE_BATCH_DCIDS


@pytest.mark.parametrize("fails", [False, True], ids=["read", "failed"])
async def test_a_frames_column_labels_are_read_once_for_the_process(fails: bool) -> None:
    """A content version's values keep their labels, so a second step naming a label in
    the same frame column reads none; a failed read is kept for no later step."""
    labels = _Labels(fails=fails)
    for _ in range(2):
        await resolve_labels(
            "compare",
            {"frame_ref": _FRAME, "left_entity": {"donor": "United Kingdom"}},
            _Described({_FRAME["spec_id"]: _DONORS}),
            read_labels=labels,
        )

    assert labels.reads == ["donor"] * (2 if fails else 1)


class _GatedLabels(_Labels):
    """`_Labels` whose reads wait for `opened`, so concurrent callers all start before
    any read ends."""

    def __init__(self, *, fails: bool = False) -> None:
        super().__init__(fails=fails)
        self.opened = asyncio.Event()

    async def __call__(
        self, cells: Sequence[tuple[str, str]], column: str
    ) -> Mapping[str, str] | None:
        self.reads.append(column)
        await self.opened.wait()
        if self.fails:
            return None
        return {value: _LABELS[value] for _, value in cells if value in _LABELS}


@pytest.mark.parametrize("fails", [False, True], ids=["read", "failed"])
async def test_concurrent_steps_naming_one_frame_column_share_one_label_read(
    fails: bool,
) -> None:
    """Eight steps naming a label in one frame column at once wait on one graph read,
    and all get its answer; a failed read is shared too but kept for no later step,
    which reads again."""
    labels = _GatedLabels(fails=fails)

    async def step() -> dict[str, Any] | OpResult:
        return await resolve_labels(
            "compare",
            {"frame_ref": _FRAME, "left_entity": {"donor": "United Kingdom"}},
            _Described({_FRAME["spec_id"]: _DONORS}),
            read_labels=labels,
        )

    steps = [asyncio.create_task(step()) for _ in range(8)]
    while not labels.reads:
        await asyncio.sleep(0)
    for _ in range(20):
        await asyncio.sleep(0)
    labels.opened.set()
    answers = await asyncio.gather(*steps)

    assert labels.reads == ["donor"]
    if fails:
        assert {answer.code for answer in answers if isinstance(answer, OpResult)} == {
            "service_unavailable"
        }
        assert len([a for a in answers if isinstance(a, OpResult)]) == 8
        labels.fails = False
        again = await step()
        assert labels.reads == ["donor", "donor"]
        assert isinstance(again, dict)
        assert again["left_entity"] == {"donor": "country/GBR"}
    else:
        assert all(
            isinstance(a, dict) and a["left_entity"] == {"donor": "country/GBR"} for a in answers
        )


class _RaisingLabels(_GatedLabels):
    """`_GatedLabels` whose read raises once `opened` is set."""

    async def __call__(
        self, cells: Sequence[tuple[str, str]], column: str
    ) -> Mapping[str, str] | None:
        await super().__call__(cells, column)
        raise RuntimeError("graph read broke")


async def test_a_label_read_that_raises_after_every_step_left_is_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A step cancelled while it waits leaves the read running; when the read then
    raises with no step waiting on it, the failure is logged naming the column."""
    labels = _RaisingLabels()
    step = asyncio.create_task(
        resolve_labels(
            "compare",
            {"frame_ref": _FRAME, "left_entity": {"donor": "United Kingdom"}},
            _Described({_FRAME["spec_id"]: _DONORS}),
            read_labels=labels,
        )
    )
    while not labels.reads:
        await asyncio.sleep(0)
    step.cancel()
    with pytest.raises(asyncio.CancelledError):
        await step
    (read,) = labels_module._LABEL_READS.values()

    with caplog.at_level(logging.WARNING, logger=labels_module.__name__):
        labels.opened.set()
        with pytest.raises(RuntimeError):
            await read

    assert [
        (r.getMessage(), r.exc_info is not None)
        for r in caplog.records
        if r.name == labels_module.__name__
    ] == [("labels not read: column=donor", True)]


async def test_a_column_past_the_label_cap_refuses_with_no_read() -> None:
    """A column of more than `MAX_LABELLED_VALUES` values is too many to match by label,
    so the step refuses, asking for the value as the frame lists it, and reads none."""
    labels = _Labels()
    values = tuple(_countries(MAX_LABELLED_VALUES + 1))

    refused = await resolve_labels(
        "compare",
        {"frame_ref": _FRAME, "left_entity": {"donor": "United Kingdom"}},
        _Described({_FRAME["spec_id"]: values}),
        read_labels=labels,
    )

    assert isinstance(refused, OpResult)
    envelope = refused.refusal or {}
    assert (refused.code, envelope["retry_mode"], envelope["fix"]) == (
        UNMATCHED,
        RetryMode.CORRECT_AND_RETRY.value,
        {"column": "donor", "value": "United Kingdom"},
    )
    assert labels.reads == []


async def test_the_graph_label_read_keeps_a_few_batches_in_flight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A column of many values is read in batches with at most `BATCHES_IN_FLIGHT` in
    flight, and every value is labelled."""
    countries = _countries(NODE_BATCH_DCIDS * BATCHES_IN_FLIGHT * 3)
    in_flight, most = 0, 0

    async def read(dcids: list[str]) -> list[dict[str, str]]:
        nonlocal in_flight, most
        in_flight += 1
        most = max(most, in_flight)
        await asyncio.sleep(0.01)
        in_flight -= 1
        return [{"ref": dcid, "kind": "country", "label": countries[dcid]} for dcid in dcids]

    monkeypatch.setattr(labels_module, "read_graph_nodes", read)

    labels = await labels_module.graph_labels([("donor", dcid) for dcid in countries], "donor")

    assert most == BATCHES_IN_FLIGHT
    assert labels == countries


async def test_a_batch_the_deadline_ends_while_queued_leaves_the_column_unread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A batch the deadline cancels while it waits for a place in flight labels
    nothing, so the column's labels are unread: the read answers `None`, the step
    refuses `service_unavailable` and the process keeps no labels for the column.
    With no place in flight every batch waits, so no batch reads whatever order the
    loop runs its callbacks in."""
    countries = _countries(NODE_BATCH_DCIDS * 2)
    values = tuple(countries)
    read_dcids: list[str] = []

    async def read(dcids: list[str]) -> list[dict[str, str]]:
        read_dcids.extend(dcids)
        return [{"ref": dcid, "kind": "country", "label": countries[dcid]} for dcid in dcids]

    monkeypatch.setattr(labels_module, "read_graph_nodes", read)
    monkeypatch.setattr(labels_module, "BATCHES_IN_FLIGHT", 0)
    monkeypatch.setattr(labels_module, "_read_deadline_s", lambda _: 0.01)

    labels = await labels_module.graph_labels([("donor", dcid) for dcid in values], "donor")
    refused = await resolve_labels(
        "compare",
        {"frame_ref": _FRAME, "left_entity": {"donor": countries[values[-1]]}},
        _Described({_FRAME["spec_id"]: values}),
    )

    assert labels is None
    assert read_dcids == []
    assert isinstance(refused, OpResult)
    assert refused.code == "service_unavailable"
    assert dict(labels_module._LABELS_CACHE) == {}


@pytest.mark.parametrize(("failures", "read"), [(1, True), (2, False)], ids=["once", "twice"])
async def test_a_batch_that_fails_once_is_read_again(
    monkeypatch: pytest.MonkeyPatch, failures: int, read: bool
) -> None:
    """A batch read that fails is read once more; one that fails again makes the
    column's labels unread (`None`)."""
    calls = 0

    async def flaky(dcids: list[str]) -> list[dict[str, str]]:
        nonlocal calls
        calls += 1
        if calls <= failures:
            raise DerivedUnread(code="upstream_error", retryable=True, detail="no answer")
        return [_USA]

    monkeypatch.setattr(labels_module, "read_graph_nodes", flaky)

    labels = await labels_module.graph_labels([("donor", "country/USA")], "donor")

    assert labels == ({"country/USA": "United States"} if read else None)
