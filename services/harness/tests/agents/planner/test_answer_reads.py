"""The planner's searches read a `/v2` answer, as data-mcp's `search` answers with
`search_reads_v2_answer` on, over the generated `/v2` answers data-mcp's tests hold."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import httpx2
import pytest
from common.apis.client import LiveApisClient
from common.materialisation.records.record_lookup import reset_record_lookup, set_record_lookup
from common.mcp.meta_keys import SEARCH_ANSWER_META_KEY
from harness.agents.planner.reads import source_reads
from harness.agents.planner.submit import chain
from harness.agents.planner.submit.alignment.bases import (
    SourceReadings,
    pin_exact_codes,
    stated_drop_held,
)
from harness.agents.planner.submit.alignment.pins import ScopeRead, Unpinned, searched_pins
from harness.agents.planner.submit.chain import measure_choices, scope_choice_decisions
from harness.pipeline.evidence.entities import bound_refs_of
from harness.pipeline.prices import answer_measure_key
from harness.pipeline.surface.tool_surface import ToolCallResult
from harness.pipeline.translation.stated_drop import ACCEPTED_DROPS_SLOT, STATED_DROP_STATUS
from harness.plan.checks.references import AnswerMode
from harness.plan.model.decisions import ResolvedBy
from harness.plan.model.requirements import (
    DatasetRequirement,
    Entity,
    RequirementSide,
    ShareOfRequirement,
)
from harness.plan.search.alternatives import (
    SETTLED_AXES_BLOCK_KEY,
    SWITCHED,
    answered_part,
    part_alternatives,
)
from harness.plan.search.answer import block_source, dataset_id, offered_block_view, spec_block_view
from harness.plan.search.scope_choices import planner_axes
from harness.plan.state.plan_slots import (
    PIN_SOURCES_SLOT,
    SCOPE_UNREAD_BLOCK_KEY,
    FullHistory,
    PinSource,
    aligned_pins,
    answer_full_history,
    identity_or_refusal,
    scope_unread,
)
from harness.plan.state.standing import held_sources
from harness.plan.terms.records import Period
from harness.plan.terms.workflow import BoundEntity
from testkit import identity_v2
from testkit.harness.data_mcp_definitions import SearchStub, StubDataset, serving_apis
from testkit.stub_transport import StubTransport
from testkit.v2_contract import dataset as v2_dataset
from testkit.v2_contract import dataset_created, search_answer

from ...support.agents.decision_drafts import drafts
from ...support.agents.planner_agent import _FakeToolContext
from ...support.agents.planner_tools import call_planner_tool, planner_tools

_FIXTURES = Path(__file__).parents[4] / "data-mcp/tests/fixtures-v2"
_SCENARIOS = Path(__file__).parents[2] / "fixtures" / "answers_v2"


def _definite(*, stated_drop: bool) -> dict[str, Any]:
    """The first generated single-part definite answer whose part states a
    `stated_choice_not_applied` departure, or states none."""
    for path in sorted(_FIXTURES.glob("*envelope.json")):
        answer = json.loads(path.read_text())
        if answer.get("status") == "declined" or len(answer["parts"]) != 1:
            continue
        (part,) = answer["parts"]
        dropped = any(
            d.get("code") == "stated_choice_not_applied" for d in part.get("departures", [])
        )
        if part["status"] == "definite" and dropped is stated_drop:
            return answer
    raise AssertionError("no generated answer of that shape")


class _Answering:
    """A surface whose `search` answers `answer` as the `/v2` answer."""

    def __init__(self, answer: dict[str, Any]) -> None:
        self.answer = answer

    async def call_tool(self, **_: Any) -> ToolCallResult:
        return ToolCallResult(is_error=False, meta={SEARCH_ANSWER_META_KEY: self.answer})


def _unpinned() -> Unpinned:
    return Unpinned(
        requirement_id="r",
        step_id="s",
        requirement_key="k",
        part={},
        asked_roles=(),
        open_roles=(),
    )


async def _held(answer: dict[str, Any]) -> dict[str, Any]:
    read = await source_reads.pin_by_search(cast(Any, _Answering(answer)), _unpinned())
    state: dict[str, Any] = {}
    assert read is not None
    assert read(state) is None
    return state


async def test_a_definite_answer_is_shown_and_held_as_its_part() -> None:
    answer = _definite(stated_drop=False)
    (part,) = answer["parts"]
    spec_id = part["dataset"]["id"]

    state = await _held(answer)

    shown = PIN_SOURCES_SLOT.read(state)[spec_id]
    assert shown.answer == part
    assert answered_part(shown.block) == part
    assert shown.settled is True
    assert shown.warnings == tuple(
        w["code"] for w in [*answer.get("warnings", []), *part.get("warnings", [])]
    )
    (held,) = searched_pins(state)
    assert (held.status, held.spec_id, held.answer) == ("definite", spec_id, part)
    assert held.digest is not None
    assert held.digest["spec_id"] == spec_id
    assert stated_drop_held(held, state=state) is None


async def test_a_held_search_keeps_the_rows_its_words_bound() -> None:
    # "G7" names the Group of Seven only through the row Search bound for the word; no
    # label of the part reads "G7".
    answer = json.loads(
        (
            _FIXTURES
            / "aggregate--aggregate-cumulative-oda-g7-africa--recording.searches_0_envelope.json"
        ).read_text()
    )
    unpinned = _unpinned().model_copy(
        update={"part": {"entities": [{"text": "G7", "role": "from"}]}}
    )
    read = await source_reads.pin_by_search(cast(Any, _Answering(answer)), unpinned)
    state: dict[str, Any] = {}
    assert read is not None
    read(state)

    (held,) = searched_pins(state)
    assert held.digest is not None
    source = block_source(held.digest["spec_block"])
    assert bound_refs_of(Entity(name="G7", role="donor"), source) == ("GroupOfSeven",)


def _scenario_part(name: str, index: int = 0) -> dict[str, Any]:
    """Part `index` of the route 4 answer dfo-apis' client scenario `name` records
    (`tests/fixtures/answers_v2`)."""
    answer = json.loads((_SCENARIOS / f"{name}_response_json.json").read_text())
    return answer["parts"][index]


async def test_a_part_that_left_out_a_stated_choice_is_held_until_the_drop_is_accepted() -> None:
    part = _scenario_part("answer-several-readings-folded.exchanges_0")
    (departure,) = [d for d in part["departures"] if d["code"] == "stated_choice_not_applied"]
    requested, served = departure["asked"]["id"], departure["served"]["id"]
    axis = requested.partition(":")[0]

    state = await _held({"status": "complete", "parts": [part]})

    (held,) = searched_pins(state)
    assert held.status == STATED_DROP_STATUS
    dropped = stated_drop_held(held, state=state)
    assert dropped is not None
    assert [(d.axis, d.requested, d.served) for d in dropped.drops] == [(axis, requested, served)]
    assert dropped.labels[served] == departure["served"]["label"]
    ACCEPTED_DROPS_SLOT.write(state, [[axis, requested, served]])
    assert stated_drop_held(held, state=state) is None


def test_a_v2_pin_states_a_scope_decision_per_rule_axis_with_other_options() -> None:
    part = _scenario_part("choose-part-by-mention.exchanges_1")
    spec_id = part["dataset"]["id"]

    decisions = scope_choice_decisions({spec_id: PinSource(answer=part, settled=True)})

    by_axis = {d.scope.axis: d for d in decisions[spec_id] if d.scope is not None}
    assert set(by_axis) == {"measure_basis", "flow_scope"}
    provider = by_axis["flow_scope"]
    listed = [a for a in part["alternatives"] if a.get("axis") == "flow_scope"]
    assert provider.scope is not None
    assert [o.option_id for o in provider.scope.options] == [a["id"] for a in listed]
    assert [o.status for o in provider.scope.options] == ["available", "available", "unavailable"]
    assert (provider.chosen, provider.resolved_by) == (
        listed[0]["label"],
        ResolvedBy.PLANNER_DEFAULT,
    )


def test_an_axis_a_switch_moved_is_the_users_choice_on_the_plan() -> None:
    part = _scenario_part("choose-part-by-mention.exchanges_1")
    spec_id = part["dataset"]["id"]
    block = {**spec_block_view(part), SETTLED_AXES_BLOCK_KEY: {"flow_scope": SWITCHED}}

    decisions = scope_choice_decisions({spec_id: PinSource(block=block, settled=True)})

    (provider,) = [d for d in decisions[spec_id] if d.scope and d.scope.axis == "flow_scope"]
    assert provider.resolved_by is ResolvedBy.USER
    assert provider.rationale.endswith("on the plan.")


@pytest.mark.parametrize("how", [SWITCHED, "asked", "carried"])
def test_a_basis_the_user_chose_claims_no_choice_of_the_prices_in_its_label(how: str) -> None:
    part = _scenario_part("choose-part-by-mention.exchanges_1")
    spec_id = part["dataset"]["id"]
    block = {**spec_block_view(part), SETTLED_AXES_BLOCK_KEY: {"measure_basis": how}}

    decisions = scope_choice_decisions({spec_id: PinSource(block=block, settled=True)})

    (basis,) = [d for d in decisions[spec_id] if d.scope and d.scope.axis == "measure_basis"]
    assert basis.resolved_by is ResolvedBy.USER
    assert "USD" in basis.chosen
    assert basis.chosen.split(",")[0] in basis.rationale and "USD" not in basis.rationale


class _NoPicks:
    """A session in which the user picked no spec_id answering an ask."""

    def elected_spec_ids(self) -> frozenset[str]:
        return frozenset()


@pytest.mark.parametrize(
    ("name", "named"),
    [("fetch-spec-narrowed.exchanges_1", True), ("search-sources-offered.exchanges_1", False)],
    ids=["asked", "assumed"],
)
def test_the_measure_the_words_named_is_the_users(name: str, named: bool) -> None:
    part = _scenario_part(name)
    spec_id = part["dataset"]["id"]
    shown = {spec_id: PinSource(answer=part, settled=True)}
    measures = measure_choices(shown)
    assert spec_id in measures

    settled = chain._user_settled_measures(measures, cast(Any, _NoPicks()), shown)

    assert settled == ({spec_id: chain.UserChoice.NAMED} if named else {})


async def test_a_no_data_answer_settles_on_nothing() -> None:
    answer = {
        "status": "no_data",
        "parts": [
            {
                "index": 0,
                "status": "no_data",
                "sentence": "Lighthouses in Malawi.",
                "tokens": [],
                "names": [],
                "refusal": {"code": "variable_not_resolved", "action": "fix"},
            }
        ],
    }

    state = await _held(answer)

    (held,) = searched_pins(state)
    assert (held.status, held.spec_id, held.answer) == ("no_data", None, None)
    assert PIN_SOURCES_SLOT.read(state) == {}


async def test_the_planner_reads_a_shown_part_as_its_source() -> None:
    answer = _definite(stated_drop=False)
    (part,) = answer["parts"]
    spec_id = part["dataset"]["id"]
    state = await _held(answer)

    source = SourceReadings.of_shown(PIN_SOURCES_SLOT.read(state)).get(spec_id)

    assert source is not None
    assert (source.spec_id, source.sentence) == (spec_id, part["sentence"])


def test_a_shown_part_reads_with_the_rows_its_block_binds() -> None:
    """A shown part's source keeps the rows the search that carried it bound
    (`_bound_refs`), so a set named by the user's words, "DAC countries", binds its
    ref at admission as it does in the block's own source."""
    (part,) = _definite(stated_drop=False)["parts"]
    spec_id = part["dataset"]["id"]
    row = BoundEntity(
        identity="DACCountries", text="DAC countries", role="from", refs=("dc/g/DACCountries",)
    )
    block = {**spec_block_view(part), "_bound_refs": [row.model_dump(mode="json")]}
    shown = {spec_id: PinSource(block=block, answer=dict(part), settled=True)}

    source = SourceReadings.of_shown(shown).get(spec_id)

    assert source is not None
    assert source.bound_refs == (row,)


# A base definition as dfo-apis' route 6 serves it (`read_dataset_definition`).
_DEFINITION: dict[str, Any] = identity_v2.made(
    shape={"measure": "dcid:Amount", "population_type": "dcid:ODA"},
    roles={"provider": ["country/GBR"]},
    window={"kind": "all"},
    unit={"currency": "USD", "prices": "constant", "base_year": 2022},
)


@pytest.mark.parametrize("definition", [_DEFINITION, None], ids=["read", "unread"])
async def test_a_held_part_puts_its_datasets_stored_definition_on_record(
    definition: dict[str, Any] | None,
) -> None:
    answer = _definite(stated_drop=False)
    (part,) = answer["parts"]
    spec_id = part["dataset"]["id"]
    held = () if definition is None else (StubDataset(part=part, definition=definition),)

    async with serving_apis(SearchStub(held)) as apis:
        shown = PIN_SOURCES_SLOT.read(await _held(answer))

    assert apis.read == [spec_id]
    assert apis.options == [(spec_id, "currency")]
    assert shown[spec_id].definition == definition
    on_record = identity_or_refusal(spec_id, shown=shown)
    source = SourceReadings.of_shown(shown).get(spec_id)
    assert source is not None
    if definition is None:
        assert on_record == (None, None)
        assert source.identity is None
    else:
        assert on_record.definition is not None
        assert on_record.definition.identity == definition
        assert source.identity == definition


def _with(part: dict[str, Any], **members: Any) -> dict[str, Any]:
    return {**part, **members}


def test_a_part_over_no_window_states_its_full_history() -> None:
    (part,) = _definite(stated_drop=False)["parts"]
    part = _with(part, coverage={"kind": "exact", "from": 2005, "to": 2023, "rows": 1900})
    windowed = {**_DEFINITION, "window": {"kind": "range", "from": 2010, "to": 2020}}

    assert answer_full_history(part, _DEFINITION) == FullHistory(first_year=2005, rows=1900)
    assert answer_full_history(part, windowed) is None
    assert answer_full_history(part, None) is None


def test_a_shown_part_is_exactly_the_codes_its_exact_code_names_state() -> None:
    (part,) = _definite(stated_drop=False)["parts"]
    part = _with(
        part,
        names=[
            *part.get("names", []),
            {"kind": "code", "text": " 1a ", "exact": True},
            {"kind": "code", "text": "2B", "exact": False},
        ],
    )

    shown = {"spec": PinSource(answer=part)}

    assert pin_exact_codes("spec", shown) == {"1A"}
    assert pin_exact_codes("other", shown) == frozenset()


def test_a_parts_measure_key_leaves_out_its_window_and_prices() -> None:
    (part,) = _definite(stated_drop=False)["parts"]
    current = {
        **_DEFINITION,
        "window": {"kind": "latest"},
        "unit": {"currency": "USD", "prices": "current"},
    }
    other_measure = {**_DEFINITION, "shape": {"measure": "dcid:Count"}}

    key = answer_measure_key(part, _DEFINITION)

    assert key is not None
    assert json.loads(key)[1] == "USD"
    assert answer_measure_key(part, current) == key
    assert answer_measure_key(part, other_measure) != key
    assert answer_measure_key(part, None) is None


class _NoSearch:
    """A surface no call may reach: every read the test makes goes to dfo-apis."""

    async def call_tool(self, **call: Any) -> ToolCallResult:
        raise AssertionError(f"unexpected search: {call}")


async def test_an_alignment_on_a_v2_pin_posts_the_options_edit_and_pins_the_described_part(
    decision: Any,
) -> None:
    """A share of a gross basic-health-care part over a part a search answered on net,
    neither basis stated: alignment reads both `/v2` parts through the typed reader,
    moves the second onto the first's gross, and compiles it by posting the edit its
    gross alternative carries, then describing the stored dataset; the plan pins the
    described dataset."""
    health = _scenario_part("answer-definite-fetch.exchanges_0")
    total = _scenario_part("choose-part-by-mention.exchanges_1")
    described = search_answer(
        {
            **total,
            "dataset": {**total["dataset"], "id": "spec_" + "e" * 32},
            "alternatives": [
                {**alt, "active": alt.get("id") == "measure_basis:gross"}
                if alt.get("axis") == "measure_basis"
                else alt
                for alt in total["alternatives"]
            ],
        }
    )
    requests: list[httpx2.Request] = []

    # Over the years the requirements read, so no copy over them is asked for.
    window = {"kind": "range", "from": 2015, "to": 2022}
    stored = identity_v2.made(shape={"measure": "amount"}, window=window)

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        if request.method == "GET":
            return httpx2.Response(200, json=v2_dataset("spec_" + "e" * 32, definition=stored))
        if request.url.path == "/v2/datasets":
            return dataset_created("spec_" + "e" * 32)
        return httpx2.Response(200, json=described)

    set_record_lookup(
        LiveApisClient(
            base_url="http://apis.test",
            transport=StubTransport(handler, apis="http://apis.test"),
            max_attempts=1,
        )
    )
    ctx = _FakeToolContext()
    PIN_SOURCES_SLOT.write(
        ctx.state,
        {
            dataset_id(part): PinSource(answer=part, settled=True)
            for part in (health, total)
            if dataset_id(part) is not None
        },
    )

    def dataset(requirement_id: str, part: dict[str, Any]) -> DatasetRequirement:
        return DatasetRequirement(
            id=requirement_id,
            decision_ids=["measure"],
            measure=requirement_id,
            entities=[Entity(name="Germany", role="donor")],
            period=Period(start=2015, end=2022),
            source_spec_id=dataset_id(part),
        )

    try:
        result = await call_planner_tool(
            planner_tools(surface=cast(Any, _NoSearch()))["propose_plan"],
            question="What share of German aid goes to basic health care?",
            answer_mode=AnswerMode.COMPUTED,
            decisions=drafts([decision()]),
            evidence_requirements=[
                dataset("health", health),
                dataset("total", total),
                ShareOfRequirement(
                    id="share",
                    decision_ids=["measure"],
                    numerator=RequirementSide(input_id="health"),
                    denominator=RequirementSide(input_id="total"),
                ),
            ],
            tool_context=ctx,
        )
    finally:
        await reset_record_lookup()

    gross = part_alternatives(total).option("measure_basis:gross")
    assert gross is not None
    post, describe, definition = requests
    assert json.loads(post.content) == gross.edit
    assert json.loads(describe.content) == {"base": "spec_" + "e" * 32}
    assert (definition.method, definition.url.path) == ("GET", "/v2/datasets/spec_" + "e" * 32)
    assert result["outcome"] == "ok", result
    (pin,) = aligned_pins(ctx.state)
    assert (pin.origin, pin.option_ids, pin.spec_id, pin.definition) == (
        dataset_id(total),
        ("measure_basis:gross",),
        "spec_" + "e" * 32,
        stored,
    )


async def test_a_search_in_the_planners_words_marks_the_axes_its_words_settled() -> None:
    """The planner's own search answers basic health care, an axis its words settled,
    and the measure basis and provider by default: the held part's block marks the
    sector alone as the planner's, so no scope decision states it as the user's."""
    answer = json.loads(
        (_SCENARIOS / "answer-definite-fetch.exchanges_0_response_json.json").read_text()
    )
    (part,) = answer["parts"]

    state = await _held(answer)

    shown = PIN_SOURCES_SLOT.read(state)[dataset_id(part) or ""]
    assert planner_axes(shown.block) == {"sector"}
    (held,) = searched_pins(state)
    assert planner_axes((held.digest or {}).get("spec_block")) == {"sector"}


def test_a_definite_part_states_its_scope_and_an_entry_it_offers_does_not() -> None:
    """A `/v2` part lists every rule axis it offers, so its block says how its series is
    counted and is never marked unread; a candidate it offers states no alternatives,
    so its block is marked unread and its scope is read by describing it."""
    answer = _definite(stated_drop=False)
    (part,) = answer["parts"]
    entry = {"dataset": dict(part["dataset"])}

    assert SCOPE_UNREAD_BLOCK_KEY not in scope_unread(spec_block_view(part))
    assert scope_unread(offered_block_view(entry))[SCOPE_UNREAD_BLOCK_KEY]


async def test_a_candidate_pin_is_read_by_describing_its_dataset() -> None:
    """A share input pinned to a `/v2` candidate, whose part states no scope
    alternatives: its scope is read by one describe of the candidate's dataset on
    route 4 and one read of its definition on route 6, and the described part stands
    in its block, unmarked, held with that definition."""
    candidate_id = f"spec_{'c' * 32}"
    entry = {"dataset": {"id": candidate_id, "href": f"/v2/datasets/{candidate_id}"}}
    block = scope_unread(offered_block_view(entry))
    described = json.loads(json.dumps(_definite(stated_drop=False)))
    (part,) = described["parts"]
    part["dataset"] = dict(entry["dataset"])
    definition = identity_v2.made(family="oda")
    asked: list[tuple[str, str, Any]] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        if request.method == "GET":
            asked.append((request.method, request.url.path, None))
            return httpx2.Response(200, json=v2_dataset(candidate_id, definition=definition))
        asked.append((request.method, request.url.path, json.loads(request.content)))
        return httpx2.Response(200, json=described)

    state: dict[str, Any] = {}
    held = {candidate_id: PinSource(block=block, settled=True)}
    PIN_SOURCES_SLOT.write(cast(Any, state), held)
    set_record_lookup(
        LiveApisClient(
            base_url="http://apis.test",
            transport=StubTransport(handle, apis="http://apis.test"),
            max_attempts=1,
        )
    )
    try:
        read = await source_reads.read_scope(
            cast(Any, None),
            ScopeRead(spec_id=candidate_id, requirement_id="health", step_id="share"),
            held=held,
            state=cast(Any, state),
        )
    finally:
        await reset_record_lookup()

    assert sorted(asked) == [
        ("GET", f"/v2/datasets/{candidate_id}", None),
        ("POST", "/v2/search/resolve", {"base": candidate_id}),
    ]
    assert read(cast(Any, state)) is None
    source = held_sources(cast(Any, state))[candidate_id]
    stood = source.spec_block(candidate_id)
    assert stood is not None
    assert answered_part(stood) == part
    assert SCOPE_UNREAD_BLOCK_KEY not in stood
    assert source.definition == definition
