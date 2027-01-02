"""`harness.wire` against the contract's own fixtures.

The fixtures in `wire_fixtures/studio/` are the studio payload fixtures
the frontend team builds against. Three things are pinned here: every event
fixture round-trips bit-for-bit through `STUDIO_FRAME_ADAPTER` (parse, then
`model_dump(mode="json", exclude_unset=True)` reproduces the fixture
exactly); every request fixture parses through `STUDIO_REQUEST_ADAPTER`
and round-trips exactly; and the boundary refuses what the contract says it refuses: unknown
members, unknown discriminators, out-of-vocabulary enum values.
"""

from __future__ import annotations

import copy
import json
import logging
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from harness.cards.units.offer import unit_option_id, unit_words, whole_units
from harness.wire.base import SpecRef
from harness.wire.frames import (
    STUDIO_FRAME_ADAPTER,
    ActivityStep,
    ComponentCreated,
    ComponentRevised,
    CompositionUpdated,
    ConversationRead,
    Done,
    ElicitationRequest,
    ErrorFrame,
    MessageComplete,
    MessageDelta,
    PlanApproved,
    PlanDecision,
    PlanOperation,
    PlanProposed,
    PlanRequirement,
    PlanStep,
    PlanVersioned,
    SessionTitle,
    Suggestions,
    component_fault,
)
from harness.wire.requests import (
    MAX_SEED_SPEC_BYTES,
    STUDIO_REQUEST_ADAPTER,
    CancelRequest,
    ClientFeature,
    CompositionMutation,
    InterruptResponse,
    OptionAnswer,
    ResumeRequest,
    SkippedAnswer,
    Surface,
    TextAnswer,
    TurnRequest,
    declared_features,
)
from harness.wire.seed import (
    MAX_OPERATION_PHRASE_CHARS,
    MAX_SEED_COUNT,
    MAX_SEED_ENTITIES,
    MAX_SEED_LIST_ITEMS,
    MAX_SEED_OPERATIONS,
    MAX_SEED_ROLES,
    MAX_SEED_SENTENCE_CHARS,
    MAX_SEED_TEXT_CHARS,
    OperationAxis,
    OperationVerb,
    Seed,
    SpecBlock,
    check_resolved_bounds,
)
from harness.wire.units import CardChanges, PlacesOptions, UnitOffer
from pydantic import ValidationError

FIXTURES = Path(__file__).parents[1] / "wire_fixtures" / "studio"

EVENT_FIXTURES = {
    "event-01-message-delta.json": MessageDelta,
    "event-02-message-complete.json": MessageComplete,
    "event-03-plan-proposed.json": PlanProposed,
    "event-04-plan-versioned.json": PlanVersioned,
    "event-05-activity-step-running.json": ActivityStep,
    "event-06-component-created.json": ComponentCreated,
    "event-07-component-revised.json": ComponentRevised,
    "event-08-composition-updated.json": CompositionUpdated,
    "event-09-elicitation-request.json": ElicitationRequest,
    "event-10-suggestions.json": Suggestions,
    "event-11-error.json": ErrorFrame,
    "event-12-done.json": Done,
    "event-13-elicitation-skippable.json": ElicitationRequest,
    "event-14-elicitation-questions.json": ElicitationRequest,
    "event-15-suggestions-apply-choice.json": Suggestions,
    "event-16-plan-approved.json": PlanApproved,
    "event-17-plan-proposed-switch-failed.json": PlanProposed,
    "event-18-elicitation-unit.json": ElicitationRequest,
    "event-19-component-unit-change.json": ComponentCreated,
    "event-20-elicitation-multi-select.json": ElicitationRequest,
    "event-21-elicitation-unit-pick.json": ElicitationRequest,
    "event-22-plan-proposed-unit.json": PlanProposed,
    "event-23-component-card-changes.json": ComponentCreated,
    "event-24-activity-step-coming-cards.json": ActivityStep,
    "event-25-activity-step-expected-cards.json": ActivityStep,
    "event-26-session-title.json": SessionTitle,
}

REQUEST_FIXTURES = {
    "request-01-turn.json": TurnRequest,
    "request-02-turn-card-scoped.json": TurnRequest,
    "request-03-interrupt-approve.json": InterruptResponse,
    "request-04-interrupt-amend.json": InterruptResponse,
    "request-05-composition-mutate.json": CompositionMutation,
    "request-06-turn-no-auto-add.json": TurnRequest,
    "request-07-interrupt-skip.json": InterruptResponse,
    "request-08-composition-add.json": CompositionMutation,
    "request-09-composition-set-card-meta.json": CompositionMutation,
    "request-10-cancel.json": CancelRequest,
    "request-11-turn-seeded.json": TurnRequest,
    "request-12-interrupt-answers.json": InterruptResponse,
    "request-13-turn-apply-choice.json": TurnRequest,
    "request-14-resume.json": ResumeRequest,
    "request-15-interrupt-unit.json": InterruptResponse,
    "request-16-turn-apply-unit.json": TurnRequest,
    "request-17-interrupt-options.json": InterruptResponse,
    "request-18-interrupt-unit-pick.json": InterruptResponse,
    "request-19-turn-client-features.json": TurnRequest,
    "request-20-interrupt-switch-unit.json": InterruptResponse,
    "request-21-cancel-turn.json": CancelRequest,
    "request-22-turn-apply-change-window.json": TurnRequest,
    "request-23-turn-apply-change-places.json": TurnRequest,
    "request-24-turn-authored.json": TurnRequest,
}


# The answers of the read routes, by fixture.
RESPONSE_FIXTURES = {
    "response-01-places-options.json": PlacesOptions,
    "response-02-state-card-change.json": ConversationRead,
}


def _load(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text())


def test_every_contract_fixture_is_covered() -> None:
    """A fixture file added to the contract without a pin here fails this test."""
    on_disk = {p.name for p in FIXTURES.glob("*.json")}
    assert on_disk == set(EVENT_FIXTURES) | set(REQUEST_FIXTURES) | set(RESPONSE_FIXTURES)


@pytest.mark.parametrize("name", sorted(RESPONSE_FIXTURES))
def test_response_fixture_round_trips_exactly(name: str) -> None:
    raw = _load(name)

    answer = RESPONSE_FIXTURES[name].model_validate(raw)

    assert answer.model_dump(mode="json", exclude_unset=True) == raw


@pytest.mark.parametrize("name", sorted(EVENT_FIXTURES))
def test_event_fixture_round_trips_exactly(name: str) -> None:
    raw = _load(name)

    frame = STUDIO_FRAME_ADAPTER.validate_python(raw)

    assert type(frame) is EVENT_FIXTURES[name]
    assert frame.model_dump(mode="json", exclude_unset=True) == raw


@pytest.mark.parametrize("name", sorted(REQUEST_FIXTURES))
def test_request_fixture_round_trips_exactly(name: str) -> None:
    raw = _load(name)

    request = STUDIO_REQUEST_ADAPTER.validate_python(raw)

    assert type(request) is REQUEST_FIXTURES[name]
    assert request.model_dump(mode="json", exclude_unset=True) == raw


def test_fixtures_that_omit_optional_flags_parse_to_the_contract_defaults() -> None:
    """`exclude_unset` round-trips hide defaults, so pin them here: a turn
    adds its card to the canvas unless told otherwise, and an elicitation's
    question is a closed single choice unless it says it takes free text or
    a skip, as is the pause as a whole."""
    turn = STUDIO_REQUEST_ADAPTER.validate_python(_load("request-01-turn.json"))
    assert isinstance(turn, TurnRequest)
    assert turn.auto_add is True
    no_auto_add = STUDIO_REQUEST_ADAPTER.validate_python(_load("request-06-turn-no-auto-add.json"))
    assert isinstance(no_auto_add, TurnRequest)
    assert no_auto_add.auto_add is False

    closed = STUDIO_FRAME_ADAPTER.validate_python(_load("event-09-elicitation-request.json"))
    assert isinstance(closed, ElicitationRequest)
    assert closed.questions[0].allow_free_text is False
    assert closed.questions[0].skippable is False
    assert closed.skippable is False
    open_ended = STUDIO_FRAME_ADAPTER.validate_python(_load("event-13-elicitation-skippable.json"))
    assert isinstance(open_ended, ElicitationRequest)
    assert open_ended.questions[0].allow_free_text is True
    assert open_ended.questions[0].skippable is False
    assert open_ended.skippable is True


@pytest.mark.parametrize("name", ["request-01-turn.json", "request-12-interrupt-answers.json"])
def test_a_request_without_client_features_states_none(name: str) -> None:
    """A client that predates `client_features` sends none, which leaves the
    conversation's set as it was (`harness.studio`)."""
    request = STUDIO_REQUEST_ADAPTER.validate_python(_load(name))

    assert isinstance(request, TurnRequest | InterruptResponse)
    assert request.client_features is None


def test_a_feature_the_harness_does_not_know_is_ignored() -> None:
    raw = {**_load("request-19-turn-client-features.json")}
    raw["client_features"] = [*raw["client_features"], "charts_in_3d"]

    request = STUDIO_REQUEST_ADAPTER.validate_python(raw)

    assert isinstance(request, TurnRequest)
    assert declared_features(request.client_features) == {
        ClientFeature.UNIT_QUESTION,
        ClientFeature.MULTI_SELECT,
        ClientFeature.SESSION_TITLE,
    }


def test_the_unit_pick_fixture_offers_the_unit_fixture_s_whole_units() -> None:
    """The unit question a client without `unit_question` gets names the
    whole units of the typed question's start currency, the start first."""
    offer = UnitOffer.model_validate(_unit_question()["unit"])
    (pick,) = _load("event-21-elicitation-unit-pick.json")["questions"]

    assert [(option["id"], option["label"]) for option in pick["options"]] == [
        (option_id, unit_words(unit, offer)) for option_id, unit in whole_units(offer).items()
    ]


def test_the_unit_row_fixture_offers_its_whole_units_the_start_active() -> None:
    """The plan card's row for a unit question's whole unit carries the offer,
    starting on the unit the parts are in, and as options the whole units of
    that currency, which a client that renders no unit picker switches between.
    Its `chosen` and `alternatives` are those options' labels, as the
    harness words them."""
    card = PlanProposed.model_validate(_load("event-22-plan-proposed-unit.json"))
    (row,) = card.decisions
    assert row.unit is not None and row.options is not None

    assert row.active_option_id == unit_option_id(row.unit.start)
    assert [(option.option_id, option.label) for option in row.options] == [
        (option_id, unit_words(unit, row.unit)) for option_id, unit in whole_units(row.unit).items()
    ]
    assert row.chosen == unit_words(row.unit.start, row.unit)
    assert row.alternatives == [option.label for option in row.options]


def test_the_unit_switch_fixture_names_its_unit_as_the_option() -> None:
    """A unit switch's `option_id` names the unit it carries, as the row's
    whole units are named, so an old client's pick and a new client's unit
    reach the harness alike."""
    switch = InterruptResponse.model_validate(_load("request-20-interrupt-switch-unit.json"))
    assert switch.unit is not None

    assert switch.option_id == unit_option_id(switch.unit)


def test_turn_request_surface_defaults_to_studio() -> None:
    """`surface` is optional on `turn.request` and defaults to Studio."""
    request = STUDIO_REQUEST_ADAPTER.validate_python(_load("request-01-turn.json"))

    assert isinstance(request, TurnRequest)
    assert request.surface is Surface.STUDIO


@pytest.mark.parametrize("name", sorted(REQUEST_FIXTURES))
def test_a_request_naming_its_conversation_session_id_is_refused(name: str) -> None:
    """`session_id`, the conversation id's earlier name, is an unknown
    member of every request that names a conversation."""
    raw = _load(name)
    raw["session_id"] = raw.pop("conversation_id")

    with pytest.raises(ValidationError):
        STUDIO_REQUEST_ADAPTER.validate_python(raw)


def _unit_question() -> dict[str, Any]:
    return _load("event-18-elicitation-unit.json")["questions"][0]


def _with(raw: dict[str, Any], path: tuple[str, ...], value: Any) -> dict[str, Any]:
    raw = copy.deepcopy(raw)
    node = raw
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    return raw


@pytest.mark.parametrize(
    "fault",
    [
        pytest.param(lambda q: {**q, "unit": None}, id="unit-input-without-offer"),
        pytest.param(lambda q: {**q, "input": "single_select"}, id="offer-on-another-input"),
        pytest.param(lambda q: {**q, "allow_free_text": True}, id="unit-with-free-text"),
        pytest.param(
            lambda q: {**q, "options": [{"id": "o1", "label": "x"}]}, id="unit-with-options"
        ),
        pytest.param(
            lambda q: _with(q, ("unit", "start", "base_year"), None), id="constant-without-year"
        ),
        pytest.param(
            lambda q: _with(q, ("unit", "start", "prices"), "current"), id="current-with-year"
        ),
        pytest.param(
            lambda q: _with(q, ("unit", "currencies", 0, "base_year_max"), None),
            id="bounds-not-together",
        ),
        pytest.param(
            lambda q: _with(
                _with(q, ("unit", "currencies", 2, "base_year_min"), 2000),
                ("unit", "currencies", 2, "base_year_max"),
                2020,
            ),
            id="bounds-on-current-only-currency",
        ),
    ],
)
def test_a_malformed_unit_question_is_refused(fault: Callable[[dict[str, Any]], Any]) -> None:
    raw = _load("event-18-elicitation-unit.json")
    raw["questions"][0] = fault(copy.deepcopy(_unit_question()))

    with pytest.raises(ValidationError):
        STUDIO_FRAME_ADAPTER.validate_python(raw)


@pytest.mark.parametrize(
    "answer",
    [
        {"kind": "options", "option_ids": []},
        {"kind": "options", "option_ids": ["o1", "o1"]},
        {"kind": "unit", "currency": "EUR", "prices": "constant"},
        {"kind": "unit", "currency": "EUR", "prices": "current", "base_year": 2023},
    ],
)
def test_a_malformed_answer_is_refused(answer: dict[str, Any]) -> None:
    raw = _with(_load("request-15-interrupt-unit.json"), ("answers", "q1"), answer)

    with pytest.raises(ValidationError):
        STUDIO_REQUEST_ADAPTER.validate_python(raw)


_ABSENT = object()
_STREAMING_REQUESTS = [
    "request-01-turn.json",
    "request-03-interrupt-approve.json",
    "request-14-resume.json",
]


@pytest.mark.parametrize("name", _STREAMING_REQUESTS)
@pytest.mark.parametrize(
    ("value", "held"),
    [(_ABSENT, False), (False, False), (True, True), ("true", None), (1, None), (None, None)],
    ids=["absent", "false", "true", "string", "number", "null"],
)
def test_a_streaming_request_takes_hold_removals_only_as_a_boolean(
    name: str, value: object, held: bool | None
) -> None:
    """`hold_removals` on a turn, an interrupt answer and a resume: absent
    is false, a boolean is taken, and anything else is refused."""
    raw = _load(name)
    if value is not _ABSENT:
        raw["hold_removals"] = value

    if held is None:
        with pytest.raises(ValidationError):
            STUDIO_REQUEST_ADAPTER.validate_json(json.dumps(raw))
        return
    request = STUDIO_REQUEST_ADAPTER.validate_json(json.dumps(raw))
    assert isinstance(request, TurnRequest | InterruptResponse | ResumeRequest)
    assert request.hold_removals is held


@pytest.mark.parametrize("turn_index", [0, 2**31], ids=["zero", "past-postgres-int"])
def test_a_cancel_naming_a_turn_out_of_range_is_refused(turn_index: int) -> None:
    raw = {**_load("request-21-cancel-turn.json"), "turn_index": turn_index}

    with pytest.raises(ValidationError):
        STUDIO_REQUEST_ADAPTER.validate_python(raw)


@pytest.mark.parametrize(
    "fixture", ["request-16-turn-apply-unit.json", "request-22-turn-apply-change-window.json"]
)
def test_a_card_change_comes_alone(fixture: str) -> None:
    raw = {**_load(fixture), "message": "hello"}

    with pytest.raises(ValidationError):
        STUDIO_REQUEST_ADAPTER.validate_python(raw)


@pytest.mark.parametrize(
    "fixture",
    [
        "request-13-turn-apply-choice.json",
        "request-16-turn-apply-unit.json",
        "request-22-turn-apply-change-window.json",
    ],
)
def test_authored_does_not_come_with_a_chip(fixture: str) -> None:
    raw = {**_load(fixture), "authored": {"message": "And to Kenya?", "earlier": []}}

    with pytest.raises(ValidationError):
        STUDIO_REQUEST_ADAPTER.validate_python(raw)


def test_apply_unit_and_apply_change_do_not_come_together() -> None:
    raw = {
        **_load("request-16-turn-apply-unit.json"),
        "apply_change": _load("request-22-turn-apply-change-window.json")["apply_change"],
    }

    with pytest.raises(ValidationError):
        STUDIO_REQUEST_ADAPTER.validate_python(raw)


@pytest.mark.parametrize(
    "change",
    [
        {"kind": "window", "start_year": 2024, "end_year": 2023},
        {"kind": "places", "role": "observationAbout", "entities": []},
        {"kind": "places", "role": "observationAbout", "entities": [""]},
        {"kind": "breakdown", "level": "sector"},
    ],
    ids=["reversed-years", "no-places", "blank-place", "unknown-kind"],
)
def test_a_card_change_that_names_no_change_is_refused(change: dict[str, Any]) -> None:
    raw = _load("request-22-turn-apply-change-window.json")
    raw["apply_change"]["change"] = change

    with pytest.raises(ValidationError):
        STUDIO_REQUEST_ADAPTER.validate_python(raw)


def test_apply_unit_and_apply_choice_do_not_come_together() -> None:
    raw = {
        **_load("request-16-turn-apply-unit.json"),
        "apply_choice": _load("request-13-turn-apply-choice.json")["apply_choice"],
    }

    with pytest.raises(ValidationError):
        STUDIO_REQUEST_ADAPTER.validate_python(raw)


def test_an_unknown_frame_member_is_refused() -> None:
    raw = _load("event-01-message-delta.json")
    raw["surprise"] = True

    with pytest.raises(ValidationError):
        STUDIO_FRAME_ADAPTER.validate_python(raw)


@pytest.mark.parametrize(
    "offer",
    [{"label": {}}, {"label": {"singular": ""}}, {"max": 0}],
    ids=["label-naming-no-form", "label-empty-form", "max-below-one"],
)
def test_a_places_offer_with_an_empty_label_or_max_is_refused(offer: dict[str, Any]) -> None:
    raw = _load("event-23-component-card-changes.json")
    raw["card_changes"]["places"][0].update(offer)

    with pytest.raises(ValidationError):
        STUDIO_FRAME_ADAPTER.validate_python(raw)


_PER_HEAD = {"stat_var": "dcid:Count_Person", "label": "Total population"}
_CONSTANT_USD = {"currency": "USD", "prices": "constant", "base_year": 2023}
_DONOR_USD = {**_CONSTANT_USD, "deflation_basis": "donor"}


def _written_component(unit: object) -> dict[str, Any]:
    """A `write_component` result's `component` whose fact summary states `unit`."""
    component = _load("event-06-component-created.json")
    del component["event"], component["seq"]
    component["fact_summary"]["unit"] = unit
    return component


@pytest.mark.parametrize("unit", [None, "US Dollar"], ids=["none", "name"])
def test_a_component_is_usable_with_a_unit_name_or_none(unit: object) -> None:
    assert component_fault(_written_component(unit)) is None


@pytest.mark.parametrize("unit", ["", 7, ["US Dollar"]], ids=["empty-name", "number", "list"])
def test_a_component_whose_unit_is_not_a_name_or_an_object_is_not_usable(unit: object) -> None:
    assert component_fault(_written_component(unit)) is not None


@pytest.mark.parametrize(
    "unit",
    [
        _CONSTANT_USD,
        _DONOR_USD,
        {"magnitude": "trillions"},
        {"numerator": "US Dollar", "denominator": _PER_HEAD},
        {"numerator": _CONSTANT_USD, "denominator": "Square Kilometer"},
        {**_CONSTANT_USD, "recipe": "r"},
        {**_CONSTANT_USD, "deflation_basis": "creditor"},
        {"currency": "usd", "magnitude": "quadrillions"},
        {"numerator": "US Dollar", "denominator": _PER_HEAD, "label": "per head"},
        {},
    ],
    ids=[
        "structured",
        "structured-with-basis",
        "one-member",
        "per-stat-var",
        "structured-per-name",
        "new-member",
        "new-basis",
        "new-magnitude",
        "new-composed-member",
        "empty-object",
    ],
)
def test_a_unit_object_the_platform_states_is_forwarded_unchanged(unit: dict[str, Any]) -> None:
    component = _written_component(unit)
    assert component_fault(component) is None
    frame = ComponentCreated.model_validate(
        {**component, "event": "component.created", "seq": 0, "created_from": {"step_id": "_"}}
    )
    assert frame.model_dump(mode="json")["fact_summary"]["unit"] == unit


def test_an_unknown_event_discriminator_is_refused() -> None:
    with pytest.raises(ValidationError):
        STUDIO_FRAME_ADAPTER.validate_python({"event": "message.finished", "seq": 0, "text": "x"})


def test_an_unknown_request_kind_is_refused() -> None:
    with pytest.raises(ValidationError):
        STUDIO_REQUEST_ADAPTER.validate_python(
            {"kind": "turn.start", "schema_version": 1, "conversation_id": "s", "message": "m"}
        )


def test_an_out_of_vocabulary_error_code_is_refused() -> None:
    raw = _load("event-11-error.json")
    raw["error"]["error"] = "catastrophic_failure"

    with pytest.raises(ValidationError):
        STUDIO_FRAME_ADAPTER.validate_python(raw)


def test_a_wrong_schema_version_is_refused() -> None:
    raw = _load("request-01-turn.json")
    raw["schema_version"] = 2

    with pytest.raises(ValidationError):
        STUDIO_REQUEST_ADAPTER.validate_python(raw)


def test_component_revised_requires_at_least_one_changed_field() -> None:
    raw = _load("event-07-component-revised.json")
    raw["changed"] = []

    with pytest.raises(ValidationError):
        STUDIO_FRAME_ADAPTER.validate_python(raw)


@pytest.mark.parametrize("offers", ["absent", "none", "some"])
def test_a_revised_frame_tells_no_offers_from_offers_it_does_not_carry(offers: str) -> None:
    """The stream drops `None` members, and a revised card offering nothing
    reaches the page as `card_changes: null`, while a frame that did not work
    the offers out again carries no member."""
    offered = _load("event-23-component-card-changes.json")["card_changes"]
    frame = STUDIO_FRAME_ADAPTER.validate_python(_load("event-07-component-revised.json"))
    expected = {"absent": {}, "none": {"card_changes": None}, "some": {"card_changes": offered}}
    if offers != "absent":
        frame = frame.model_copy(
            update={
                "card_changes": CardChanges.model_validate(offered) if offers == "some" else None
            }
        )

    dumped = json.loads(frame.model_dump_json(exclude_none=True))

    assert {k: v for k, v in dumped.items() if k == "card_changes"} == expected[offers]


def test_a_mutation_op_missing_its_required_field_is_refused() -> None:
    """Operations are op-discriminated: an `add` without its
    component_id (or a `set_card_meta` without `meta`) must not parse."""
    base = {
        "kind": "composition.mutate",
        "schema_version": 1,
        "conversation_id": "conv_x",
        "operations": [{"op": "add"}],
    }
    with pytest.raises(ValidationError):
        STUDIO_REQUEST_ADAPTER.validate_python(base)
    with pytest.raises(ValidationError):
        STUDIO_REQUEST_ADAPTER.validate_python(
            {**base, "operations": [{"op": "set_card_meta", "component_id": "cmp_1"}]}
        )


def test_a_mutation_op_carrying_a_foreign_field_is_refused() -> None:
    with pytest.raises(ValidationError):
        STUDIO_REQUEST_ADAPTER.validate_python(
            {
                "kind": "composition.mutate",
                "schema_version": 1,
                "conversation_id": "conv_x",
                "operations": [{"op": "pin", "component_id": "cmp_1", "order": ["cmp_1"]}],
            }
        )


def test_a_plan_proposed_without_the_new_fields_still_validates() -> None:
    """`plan.proposed`'s plan-detail fields and `PlanStep.args` are optional: a
    plan.proposed without them still parses."""
    raw = _load("event-03-plan-proposed.json")
    for step in raw["steps"]:
        del step["args"]
    del raw["requirements"]
    del raw["operations"]
    del raw["revision"]

    frame = STUDIO_FRAME_ADAPTER.validate_python(raw)

    assert isinstance(frame, PlanProposed)
    assert frame.revision is None
    assert frame.requirements is None
    assert frame.operations is None
    assert all(step.args is None for step in frame.steps)


_SCOPE_ROW: dict[str, Any] = {
    "id": "scope_sector_spec_a",
    "question": "Which sector codes the figures count.",
    "chosen": "health (CRS 120)",
    "reason": "The user's question asked for health (CRS 120).",
    "resolved_by": "user",
    "alternatives": ["health incl. population and reproductive health", "health (CRS 120)"],
    "choice_id": "spec_base:sector",
    "active_option_id": "sector:120",
    "options": [
        {"option_id": "sector:120+130", "label": "health incl. population", "status": "available"},
        {
            "option_id": "sector:120",
            "label": "health (CRS 120)",
            "status": "partial",
            "reason": "imputed multilateral aid covers only some years",
            "years": [[2011, 2024]],
        },
    ],
}


def test_a_plan_proposed_carries_a_scope_decision_with_its_choice_and_options() -> None:
    raw = _load("event-03-plan-proposed.json")
    raw["decisions"].append(_SCOPE_ROW)

    raw["actions"].append("switch")
    raw["moved"] = [
        {
            "choice_id": "spec_base:region",
            "from_label": "Africa incl. regional buckets",
            "to_label": "Africa's countries only",
            "reason": "Regional buckets apply only to a summed region.",
        }
    ]

    frame = STUDIO_FRAME_ADAPTER.validate_python(raw)

    assert isinstance(frame, PlanProposed)
    assert frame.model_dump(mode="json", exclude_unset=True) == raw
    assert all(d.choice_id is None for d in frame.decisions[:-1])


@pytest.mark.parametrize("new_plan", [None, False])
def test_a_plan_card_without_new_plan_dumps_without_the_member(new_plan: bool | None) -> None:
    """A stored card reads as before in an older release that forbids the member."""
    raw = json.loads((FIXTURES / "event-03-plan-proposed.json").read_text())
    card = PlanProposed.model_validate({**raw, "new_plan": new_plan})

    assert "new_plan" not in card.model_dump(mode="json")
    assert PlanProposed.model_validate({**raw, "new_plan": True}).model_dump(mode="json")[
        "new_plan"
    ]


@pytest.mark.parametrize(
    "change",
    [
        {"choice_id": None},
        {"active_option_id": None},
        {"options": None},
        {"active_option_id": "sector:999"},
        {"options": [{**_SCOPE_ROW["options"][0], "status": "maybe"}]},
    ],
    ids=["no-choice", "no-active", "no-options", "active-not-offered", "unknown-status"],
)
def test_a_scope_decision_missing_or_misstating_a_member_is_refused(
    change: dict[str, Any],
) -> None:
    with pytest.raises(ValidationError):
        PlanDecision.model_validate({**_SCOPE_ROW, **change})


_ROW_MEMBERS = ("choice_id", "active_option_id", "options")


def test_a_decision_offering_a_unit_without_its_row_is_refused() -> None:
    """Only a row a switch can name carries a unit offer."""
    (row,) = _load("event-22-plan-proposed-unit.json")["decisions"]
    plain = {key: value for key, value in row.items() if key not in _ROW_MEMBERS}

    assert PlanDecision.model_validate(row).unit is not None
    with pytest.raises(ValidationError):
        PlanDecision.model_validate(plain)


def test_studio_frame_adapter_still_discriminates_plan_proposed() -> None:
    frame = STUDIO_FRAME_ADAPTER.validate_python(_load("event-03-plan-proposed.json"))

    assert isinstance(frame, PlanProposed)
    assert frame.event == "plan.proposed"
    assert frame.revision == "rev_01j9ze2k7c"
    assert [r.id for r in frame.requirements or []] == ["req1"]
    assert [o.id for o in frame.operations or []] == ["op1"]


def test_a_plan_proposed_carrying_an_unknown_field_is_refused() -> None:
    """`extra="forbid"` on `WireModel` is what makes "additive" mean
    something: a field the contract doesn't name still fails loudly."""
    raw = _load("event-03-plan-proposed.json")
    raw["surprise"] = True

    with pytest.raises(ValidationError):
        STUDIO_FRAME_ADAPTER.validate_python(raw)


def test_plan_requirement_and_plan_operation_refuse_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        PlanRequirement.model_validate(
            {"id": "r1", "kind": "dataset", "sentence": "x", "surprise": True}
        )
    with pytest.raises(ValidationError):
        PlanOperation.model_validate(
            {"id": "o1", "kind": "growth", "sentence": "x", "surprise": True}
        )


def test_plan_requirement_decision_ids_defaults_to_empty() -> None:
    requirement = PlanRequirement(id="r1", kind="dataset", sentence="x")

    assert requirement.decision_ids == []


def test_plan_step_args_defaults_to_none() -> None:
    step = PlanStep(id="s1", label="Fetch")

    assert step.args is None


def test_an_interrupt_payload_must_be_text() -> None:
    answer = {
        "kind": "interrupt.response",
        "schema_version": 1,
        "conversation_id": "conv_x",
        "interrupt_id": "int_1",
        "decision": "answer",
        "payload": "spec_1",
    }

    accepted = STUDIO_REQUEST_ADAPTER.validate_python(answer)
    assert isinstance(accepted, InterruptResponse)
    assert accepted.payload == "spec_1"

    # The same answer with a structured payload is refused for the payload's
    # shape, the one member that differs.
    with pytest.raises(ValidationError):
        STUDIO_REQUEST_ADAPTER.validate_python({**answer, "payload": {"spec_id": "spec_1"}})


_CHIP = {
    "kind": "turn.request",
    "schema_version": 1,
    "conversation_id": "conv_x",
    "apply_choice": {
        "choice_id": "spec_base:sector",
        "option_id": "sector:120",
        "turn": 1,
        "spec_id": "spec_pin",
    },
}


@pytest.mark.parametrize(
    "change",
    [
        pytest.param({"message": "health aid"}, id="with-message"),
        pytest.param({"apply_choice": None}, id="neither-message-nor-chip"),
        pytest.param(
            {"component_ref": {"component_id": "cmp_1", "intent": "follow_up"}}, id="with-card"
        ),
        pytest.param({"apply_choice": {"choice_id": "spec_base:sector"}}, id="without-option"),
        pytest.param(
            {"apply_choice": {**_CHIP["apply_choice"], "choice_id": ""}}, id="empty-choice"
        ),
        pytest.param(
            {"apply_choice": {k: v for k, v in _CHIP["apply_choice"].items() if k != "turn"}},
            id="without-turn",
        ),
        pytest.param({"apply_choice": {**_CHIP["apply_choice"], "turn": 0}}, id="turn-zero"),
        pytest.param(
            {"apply_choice": {k: v for k, v in _CHIP["apply_choice"].items() if k != "spec_id"}},
            id="without-reading",
        ),
    ],
)
def test_a_chip_comes_alone_with_its_choice_option_and_origin(change: dict[str, Any]) -> None:
    accepted = STUDIO_REQUEST_ADAPTER.validate_python(_CHIP)

    assert isinstance(accepted, TurnRequest)
    assert accepted.apply_choice is not None and accepted.message == ""
    with pytest.raises(ValidationError):
        STUDIO_REQUEST_ADAPTER.validate_python({**_CHIP, **change})


_SWITCH = {
    "kind": "interrupt.response",
    "schema_version": 1,
    "conversation_id": "conv_x",
    "interrupt_id": "plan_1",
    "decision": "switch",
    "choice_id": "spec_base:sector",
    "option_id": "sector:120+130",
    "plan_revision": "rev_1",
}


_UNIT = {"currency": "EUR", "prices": "constant", "base_year": 2015}


def test_a_switch_names_its_choice_option_and_plan_revision() -> None:
    accepted = STUDIO_REQUEST_ADAPTER.validate_python(_SWITCH)

    assert isinstance(accepted, InterruptResponse)
    assert (accepted.decision, accepted.choice_id, accepted.option_id, accepted.plan_revision) == (
        "switch",
        "spec_base:sector",
        "sector:120+130",
        "rev_1",
    )


@pytest.mark.parametrize(
    "change",
    [
        pytest.param({"choice_id": None}, id="switch-without-choice"),
        pytest.param({"option_id": None}, id="switch-without-option"),
        pytest.param({"plan_revision": None}, id="switch-without-revision"),
        pytest.param({"option_id": ""}, id="switch-with-empty-option"),
        pytest.param({"decision": "approve"}, id="approve-with-switch-members"),
        pytest.param(
            {"decision": "amend", "payload": "x", "choice_id": None}, id="amend-with-some"
        ),
        pytest.param({"option_id": None, "unit": _UNIT}, id="unit-switch-without-option"),
        pytest.param(
            {"decision": "approve", "choice_id": None, "option_id": None, "unit": _UNIT},
            id="approve-with-unit",
        ),
        pytest.param(
            {
                "decision": "amend",
                "payload": "x",
                "choice_id": None,
                "option_id": None,
                "plan_revision": None,
                "unit": _UNIT,
            },
            id="amend-with-unit",
        ),
        pytest.param(
            {
                "decision": "reject",
                "choice_id": None,
                "option_id": None,
                "plan_revision": None,
                "unit": _UNIT,
            },
            id="reject-with-unit",
        ),
    ],
)
def test_switch_members_come_together_and_only_with_switch(change: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        STUDIO_REQUEST_ADAPTER.validate_python({**_SWITCH, **change})


@pytest.mark.parametrize(
    ("decision", "accepted"),
    [("approve", True), ("amend", False), ("reject", False)],
)
def test_only_an_approve_may_name_the_plan_revision_alone(decision: str, accepted: bool) -> None:
    body = {
        **_SWITCH,
        "decision": decision,
        "choice_id": None,
        "option_id": None,
        "payload": "x" if decision == "amend" else None,
    }
    if accepted:
        parsed = STUDIO_REQUEST_ADAPTER.validate_python(body)
        assert isinstance(parsed, InterruptResponse)
        assert parsed.plan_revision == "rev_1"
    else:
        with pytest.raises(ValidationError):
            STUDIO_REQUEST_ADAPTER.validate_python(body)


_ANSWER = {
    "kind": "interrupt.response",
    "schema_version": 1,
    "conversation_id": "conv_x",
    "interrupt_id": "int_1",
    "decision": "answer",
}


def test_interrupt_answers_parse_by_kind() -> None:
    accepted = STUDIO_REQUEST_ADAPTER.validate_python(
        {
            **_ANSWER,
            "answers": {
                "q1": {"kind": "option", "option_id": "spec_1"},
                "q2": {"kind": "text", "text": "constant prices"},
                "q3": {"kind": "skipped"},
            },
        }
    )

    assert isinstance(accepted, InterruptResponse)
    assert accepted.answers == {
        "q1": OptionAnswer(kind="option", option_id="spec_1"),
        "q2": TextAnswer(kind="text", text="constant prices"),
        "q3": SkippedAnswer(kind="skipped"),
    }


@pytest.mark.parametrize(
    "answer",
    [
        pytest.param({"kind": "option"}, id="option-without-id"),
        pytest.param({"kind": "option", "option_id": "a", "text": "b"}, id="option-and-text"),
        pytest.param({"kind": "text", "text": ""}, id="empty-text"),
        pytest.param({"kind": "skipped", "option_id": "a"}, id="skipped-with-id"),
        pytest.param({"kind": "delegated"}, id="unknown-kind"),
        pytest.param({"option_id": "a"}, id="no-kind"),
    ],
)
def test_an_interrupt_answer_is_exactly_one_of_its_kinds(answer: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        STUDIO_REQUEST_ADAPTER.validate_python({**_ANSWER, "answers": {"q1": answer}})


def _questions(*ids: str) -> list[dict[str, Any]]:
    return [{"id": id_, "question": "Which?", "input": "single_select"} for id_ in ids]


@pytest.mark.parametrize(
    "questions",
    [
        pytest.param([], id="none"),
        pytest.param(_questions("q1", "q2", "q3", "q4"), id="four"),
        pytest.param(_questions("q1", "q1"), id="repeated-id"),
    ],
)
def test_an_elicitation_holds_one_to_three_distinct_questions(
    questions: list[dict[str, Any]],
) -> None:
    frame = {"event": "elicitation.request", "seq": 0, "interrupt_id": "int_1"}
    STUDIO_FRAME_ADAPTER.validate_python({**frame, "questions": _questions("q1", "q2", "q3")})

    with pytest.raises(ValidationError):
        STUDIO_FRAME_ADAPTER.validate_python({**frame, "questions": questions})


def test_a_seeded_turn_carries_each_search_spec_and_its_operations() -> None:
    request = STUDIO_REQUEST_ADAPTER.validate_python(_load("request-11-turn-seeded.json"))

    assert isinstance(request, TurnRequest)
    assert request.seed_spec is not None
    (raw,) = request.seed_spec
    seed = Seed.model_validate(raw)
    assert seed.spec.spec_id == seed.spec.definition.spec_id
    assert [(op.verb, op.over) for op in seed.operations] == [
        (OperationVerb.RANK, OperationAxis.PLACE)
    ]


def test_a_seed_keeps_only_the_spec_id_the_identity_and_the_operations() -> None:
    """Every other member of the block the browser posts, `resolved` whole among
    them, is dropped as the seed is read."""
    raw = _load("request-11-turn-seeded.json")["seed_spec"][0]
    assert raw["spec"]["resolved"]["rendered_sentence"]

    kept = Seed.model_validate(raw).model_dump(mode="json", exclude_none=True)

    assert kept == {
        "spec": {"spec_id": raw["spec"]["spec_id"], "definition": raw["spec"]["definition"]},
        "operations": raw["operations"],
    }


def test_a_seed_posted_with_the_member_list_search_served_before_reads_the_same() -> None:
    """A tab opened before Search stopped listing members posts its block with
    `resolved.stat_vars.items`, `truncated` and a member digest; the seed reads
    it as it reads one without them."""
    raw = _load("request-11-turn-seeded.json")["seed_spec"][0]
    listed = copy.deepcopy(raw)
    listed["spec"]["resolved"]["stat_vars"] = {
        "items": [{"ref": "Count_Person", "slot_values": []}],
        "member_count": 1,
        "truncated": False,
    }
    listed["spec"]["resolved"]["shape"] = {"member_digest": "0" * 64}

    assert Seed.model_validate(listed) == Seed.model_validate(raw)


def test_a_turn_without_seeds_parses_to_none() -> None:
    request = STUDIO_REQUEST_ADAPTER.validate_python(_load("request-01-turn.json"))

    assert isinstance(request, TurnRequest)
    assert request.seed_spec is None


def _seeded_with(change: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
    """The seeded request fixture with `change` applied to its one seed."""
    raw = _load("request-11-turn-seeded.json")
    change(raw["seed_spec"][0])
    return raw


def _rename_definition(seed: dict[str, Any]) -> None:
    seed["spec"]["definition"]["spec_id"] = "spec_" + "0" * 32


def _unknown_verb(seed: dict[str, Any]) -> None:
    seed["operations"][0]["verb"] = "summarise"


def _unknown_member(seed: dict[str, Any]) -> None:
    seed["resolved_stat_var_dcids"] = ["Count_Person"]


def _past_the_cap(seed: dict[str, Any]) -> None:
    seed["spec"]["trace"] = {"padding": "x" * MAX_SEED_SPEC_BYTES}


def _spec_not_an_object(seed: dict[str, Any]) -> None:
    seed["spec"] = "education aid to Kenya"


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (_rename_definition, "the definition names"),
        (_unknown_verb, "verb"),
        (_unknown_member, "resolved_stat_var_dcids"),
        (_past_the_cap, r"past the 1,048,576-byte cap on one seed"),
        (_spec_not_an_object, "valid dictionary"),
    ],
    ids=[
        "definition-names-another-spec",
        "unknown-verb",
        "unknown-member",
        "past-the-cap",
        "spec-not-an-object",
    ],
)
def test_a_seed_the_harness_cannot_use_is_refused_on_its_own_and_the_request_stands(
    change: Callable[[dict[str, Any]], None], reason: str
) -> None:
    """The request parses; `harness.graph`'s `seed` node refuses the seed."""
    raw = _seeded_with(change)

    request = STUDIO_REQUEST_ADAPTER.validate_python(raw)

    assert isinstance(request, TurnRequest)
    assert request.seed_spec is not None
    with pytest.raises(ValidationError, match=reason):
        Seed.model_validate(request.seed_spec[0])


@pytest.mark.parametrize("count", [0, 7])
def test_seed_spec_holds_one_to_six_seeds(count: int) -> None:
    raw = _load("request-11-turn-seeded.json")
    raw["seed_spec"] = raw["seed_spec"] * count

    with pytest.raises(ValidationError):
        STUDIO_REQUEST_ADAPTER.validate_python(raw)


def test_seeds_cannot_ride_a_card_edit() -> None:
    """The edit route runs no graph, so its seeds would go unread."""
    raw = _load("request-11-turn-seeded.json")
    raw["component_ref"] = {"component_id": "cmp_1", "revision": 1, "intent": "edit"}

    with pytest.raises(ValidationError, match="cannot edit a card"):
        STUDIO_REQUEST_ADAPTER.validate_python(raw)


def test_seed_spec_takes_a_list_of_seeds_or_the_reserved_single_reference() -> None:
    """A request carrying one `{spec_id, content_version}`, the shape the
    member was reserved with, still parses; it carries no block, so
    `harness.graph`'s `seed` node reports it unused. A list is the seeds."""
    raw = _load("request-01-turn.json")
    reference = {"spec_id": "spec_" + "0" * 32, "content_version": "cv_" + "0" * 32}

    referenced = STUDIO_REQUEST_ADAPTER.validate_python({**raw, "seed_spec": reference})
    seeded = STUDIO_REQUEST_ADAPTER.validate_python(_load("request-11-turn-seeded.json"))
    absent = STUDIO_REQUEST_ADAPTER.validate_python({**raw, "seed_spec": None})

    assert isinstance(referenced, TurnRequest)
    assert referenced.seed_spec == SpecRef(**reference)
    assert isinstance(seeded, TurnRequest)
    assert isinstance(seeded.seed_spec, list)
    assert isinstance(absent, TurnRequest)
    assert absent.seed_spec is None


def test_a_reference_may_ride_a_card_edit_as_it_could_while_reserved() -> None:
    raw = _load("request-01-turn.json")
    raw["component_ref"] = {"component_id": "cmp_1", "revision": 1, "intent": "edit"}
    raw["seed_spec"] = {"spec_id": "spec_" + "0" * 32, "content_version": "cv_" + "0" * 32}

    assert isinstance(STUDIO_REQUEST_ADAPTER.validate_python(raw), TurnRequest)


@pytest.mark.parametrize(
    "seed_spec",
    [{"spec_id": "spec_" + "0" * 32}, {"spec": {}}, "spec_" + "0" * 32, ["a seed"], [None]],
    ids=["half-a-reference", "one-seed-outside-a-list", "a-string", "a-text-item", "a-null-item"],
)
def test_any_other_seed_spec_shape_is_refused(seed_spec: object) -> None:
    raw = _load("request-01-turn.json")

    with pytest.raises(ValidationError):
        STUDIO_REQUEST_ADAPTER.validate_python({**raw, "seed_spec": seed_spec})


def _resolved(seed: dict[str, Any]) -> dict[str, Any]:
    return seed["spec"]["resolved"]


def _entity(label: str = "Kenya") -> dict[str, Any]:
    return {"ref": "country/KEN", "label": label, "role": "destination"}


# A member of Search's answer past its bound refuses the answer
# (`SpecBlock`), as the seed node reads it.
_ANSWER_OVER_CAP: dict[str, tuple[Callable[[dict[str, Any]], None], str]] = {
    "sentence": (
        lambda seed: _resolved(seed).update(rendered_sentence="x" * (MAX_SEED_SENTENCE_CHARS + 1)),
        r"resolved\.rendered_sentence is 2,001 characters, past the cap of 2,000",
    ),
    "entities": (
        lambda seed: _resolved(seed).update(entities=[_entity()] * (MAX_SEED_ENTITIES + 1)),
        r"resolved\.entities holds 1,025 items, past the cap of 1,024",
    ),
    "entity-label": (
        lambda seed: _resolved(seed).update(entities=[_entity("x" * (MAX_SEED_TEXT_CHARS + 1))]),
        r"resolved\.entities\[0\]\.label is 257 characters",
    ),
    "unit-label": (
        lambda seed: _resolved(seed).update(
            facets={"unit": {"ref": "USD", "label": "x" * (MAX_SEED_TEXT_CHARS + 1)}}
        ),
        r"resolved\.facets\.unit\.label is 257 characters",
    ),
    "provenance-label": (
        lambda seed: _resolved(seed).update(
            facets={"provenance": {"label": "x" * (MAX_SEED_TEXT_CHARS + 1)}}
        ),
        r"resolved\.facets\.provenance\.label is 257 characters",
    ),
    "coverage-dimensions": (
        lambda seed: _resolved(seed).update(
            coverage={"dimensions": [{"label": "x", "count": 1}] * (MAX_SEED_LIST_ITEMS + 1)}
        ),
        r"resolved\.coverage\.dimensions holds 65 items",
    ),
    "coverage-label": (
        lambda seed: _resolved(seed).update(
            coverage={"dimensions": [{"label": "x" * (MAX_SEED_TEXT_CHARS + 1), "count": 1}]}
        ),
        r"resolved\.coverage\.dimensions\[0\]\.label is 257 characters",
    ),
    "coverage-count": (
        lambda seed: _resolved(seed).update(
            coverage={"dimensions": [{"label": "x", "count": MAX_SEED_COUNT + 1}]}
        ),
        r"resolved\.coverage\.dimensions\[0\]\.count is a number past the cap",
    ),
    "served-count": (
        lambda seed: _resolved(seed).update(stat_vars={"served_count": MAX_SEED_COUNT + 1}),
        r"resolved\.stat_vars\.served_count is a number past the cap",
    ),
    "slots": (
        lambda seed: _resolved(seed).update(slots=[{}] * (MAX_SEED_LIST_ITEMS + 1)),
        r"resolved\.slots holds 65 items",
    ),
    "slot-property": (
        lambda seed: _resolved(seed).update(
            slots=[{"key": {"property": {"ref": "x" * (MAX_SEED_TEXT_CHARS + 1)}}}]
        ),
        r"resolved\.slots\[0\]\.key\.property\.ref is 257 characters",
    ),
    "role-axis-fact": (
        lambda seed: _resolved(seed).update(
            role_axis_facts=[{"role": "x" * (MAX_SEED_TEXT_CHARS + 1), "member_count": 1}]
        ),
        r"resolved\.role_axis_facts\[0\]\.role is 257 characters",
    ),
    "scope-axis": (
        lambda seed: _resolved(seed).update(scope={"axis": "x" * (MAX_SEED_TEXT_CHARS + 1)}),
        r"resolved\.scope\.axis is 257 characters",
    ),
    "headline": (
        lambda seed: _resolved(seed).update(headline={"year": 2024, "observations": 10**30}),
        r"resolved\.headline\.observations is a number past the cap",
    ),
}

# A member of the seed past its bound refuses the seed (`Seed`).
_SEED_OVER_CAP: dict[str, tuple[Callable[[dict[str, Any]], None], str]] = {
    "window-kind": (
        lambda seed: seed["spec"]["definition"]["identity"].update(
            requested_window={"kind": "x" * (MAX_SEED_TEXT_CHARS + 1)}
        ),
        r"definition\.identity\.requested_window\.kind is 257 characters",
    ),
    "window-year": (
        lambda seed: seed["spec"]["definition"]["identity"].update(
            requested_window={"kind": "range", "start_year": "x" * 5000, "end_year": 2024}
        ),
        r"definition\.identity\.requested_window\.start_year is not a year",
    ),
    "roles": (
        lambda seed: seed["spec"]["definition"]["identity"].update(
            entities={f"role{index}": ["x"] for index in range(MAX_SEED_ROLES + 1)}
        ),
        r"definition\.identity\.entities names 17 roles, past the cap of 16",
    ),
    "role": (
        lambda seed: seed["spec"]["definition"]["identity"].update(
            entities={"x" * (MAX_SEED_TEXT_CHARS + 1): ["x"]}
        ),
        r"definition\.identity\.entities is 257 characters",
    ),
    "shape-kind": (
        lambda seed: seed["spec"]["definition"]["identity"].update(
            shape={"kind": "x" * (MAX_SEED_TEXT_CHARS + 1)}
        ),
        r"definition\.identity\.shape\.kind is 257 characters",
    ),
    "target-year-on-a-rank": (
        lambda seed: seed["operations"][0].update(target_year=2050),
        "target_year is set only on a forecast",
    ),
    "spec-id": (
        lambda seed: seed["spec"].update(spec_id="spec_" + "0" * 300),
        "spec_id",
    ),
    "phrase": (
        lambda seed: seed["operations"][0].update(phrase="x" * (MAX_OPERATION_PHRASE_CHARS + 1)),
        "phrase",
    ),
    "blank-phrase": (lambda seed: seed["operations"][0].update(phrase=""), "phrase"),
    "operations": (
        lambda seed: seed.update(operations=seed["operations"] * (MAX_SEED_OPERATIONS + 1)),
        "operations",
    ),
}


@pytest.mark.parametrize("member", sorted(_SEED_OVER_CAP))
def test_a_seed_with_a_member_past_its_bound_is_refused_whole(member: str) -> None:
    """A seed is browser input, and what the harness keeps of it goes on to
    Search and into state. Nothing is cut to fit."""
    change, reason = _SEED_OVER_CAP[member]
    raw = _seeded_with(change)

    with pytest.raises(ValidationError, match=reason):
        Seed.model_validate(raw["seed_spec"][0])


@pytest.mark.parametrize("member", sorted(_ANSWER_OVER_CAP))
def test_an_answer_with_a_member_past_its_bound_is_refused_whole(member: str) -> None:
    """Search's answer for a seed's identity goes on into state, tool results and
    the planner's brief, so each member the harness reads is held to its bound."""
    change, reason = _ANSWER_OVER_CAP[member]
    raw = _seeded_with(change)

    with pytest.raises(ValidationError, match=reason):
        SpecBlock.model_validate(raw["seed_spec"][0]["spec"])


@pytest.mark.parametrize("member", sorted(_ANSWER_OVER_CAP))
def test_a_seed_ignores_a_member_it_does_not_keep_whatever_its_size(member: str) -> None:
    """The browser's own `resolved` is dropped as the seed is read, so the size of
    its members refuses nothing."""
    change, _ = _ANSWER_OVER_CAP[member]
    raw = _seeded_with(change)

    Seed.model_validate(raw["seed_spec"][0])


def test_a_seed_at_every_bound_is_taken() -> None:
    def at_the_caps(seed: dict[str, Any]) -> None:
        _resolved(seed).update(
            rendered_sentence="x" * MAX_SEED_SENTENCE_CHARS,
            entities=[_entity("x" * MAX_SEED_TEXT_CHARS)] * MAX_SEED_ENTITIES,
        )
        seed["operations"] = [
            {"verb": "rank", "phrase": "x" * MAX_OPERATION_PHRASE_CHARS}
        ] * MAX_SEED_OPERATIONS

    raw = _seeded_with(at_the_caps)["seed_spec"][0]
    seed = Seed.model_validate(raw)

    assert len(seed.operations) == MAX_SEED_OPERATIONS
    SpecBlock.model_validate(raw["spec"])


def test_every_recorded_search_block_is_within_the_seed_bounds() -> None:
    """The bounds are for what Search serves: each Spec block recorded from the
    Search API, in either service's fixtures, passes them."""

    def blocks(value: object) -> Iterator[dict[str, Any]]:
        if isinstance(value, dict):
            if isinstance(value.get("resolved"), dict) and "spec_id" in value:
                yield value
            for member in value.values():
                yield from blocks(member)
        elif isinstance(value, list):
            for member in value:
                yield from blocks(member)

    services = Path(__file__).parents[3]
    seen = 0
    for path in sorted(services.glob("*/tests/**/*.json")):
        try:
            recorded = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue
        for block in blocks(recorded):
            check_resolved_bounds(block["resolved"])
            seen += 1
    assert seen >= 10


def _forecast(target_year: object) -> dict[str, Any]:
    return {"verb": "forecast", "phrase": "forecast aid to 2050", "target_year": target_year}


def test_a_seed_operation_carries_the_year_a_forecast_projects_to() -> None:
    """Search states `target_year` on a forecast; the model forbids unknown members."""
    raw = _seeded_with(lambda seed: seed["operations"].append(_forecast(2050)))

    seed = Seed.model_validate(raw["seed_spec"][0])

    assert [operation.target_year for operation in seed.operations] == [None, 2050]


@pytest.mark.parametrize("target_year", [999, 2201, "soon", "2050", 2050.0, True])
def test_a_target_year_outside_search_s_bounds_refuses_its_seed(target_year: object) -> None:
    raw = _seeded_with(lambda seed: seed["operations"].append(_forecast(target_year)))

    with pytest.raises(ValidationError, match="target_year"):
        Seed.model_validate(raw["seed_spec"][0])


def _region_members_block() -> dict[str, Any]:
    """The spec block for health expenditure per capita over Africa's countries."""
    fixture = Path(__file__).parents[1] / "fixtures" / "turn" / "search_spec_region_members.json"
    return json.loads(fixture.read_text())["spec"]


def test_a_seed_keeps_the_set_its_places_were_asked_for_as() -> None:
    """A block whose role was asked for as a set ("African countries") hands the set
    over beside the identity, so the seed's resubmit asks Search for it again."""
    seed = Seed.model_validate({"spec": _region_members_block(), "operations": []})

    assert seed.spec.entity_groups is not None
    assert {
        role: group.model_dump(exclude_none=True) for role, group in seed.spec.entity_groups.items()
    } == {"observationAbout": {"ref": "africa", "label": "Africa", "entity_type": "Continent"}}


@pytest.mark.parametrize(
    ("group", "kept"),
    [
        (
            {"label": "all donors", "total": "DACOfficialDonors", "whole_of": ["official"]},
            {"label": "all donors", "total": "DACOfficialDonors", "whole_of": ("official",)},
        ),
        (
            {
                "label": "all donors including private",
                "total": None,
                "whole_of": ["official", "private"],
            },
            {"label": "all donors including private", "whole_of": ("official", "private")},
        ),
        ({"label": "Africa", "ref": "africa"}, {"label": "Africa", "ref": "africa"}),
        ({"label": "Africa", "whole_of": []}, {"label": "Africa"}),
        (
            {
                "label": "all donors",
                "total": "DACOfficialDonors",
                "whole_of": ["official"],
                "side_classes": ["official", "private", "residual"],
            },
            {
                "label": "all donors",
                "total": "DACOfficialDonors",
                "whole_of": ("official",),
                "side_classes": ("official", "private", "residual"),
            },
        ),
        (
            {
                "label": "Africa",
                "ref": "africa",
                "left_out": ["Africa, unallocated by country (DAC)"],
                "sum_differs": True,
            },
            {
                "label": "Africa",
                "ref": "africa",
                "left_out": ("Africa, unallocated by country (DAC)",),
                "sum_differs": True,
            },
        ),
        (
            {"label": "Asia", "group_id": "groups/OECD.DAC.Region.Asia", "left_out": []},
            {"label": "Asia", "group_id": "groups/OECD.DAC.Region.Asia", "left_out": ()},
        ),
    ],
    ids=[
        "single-total",
        "set-of-totals",
        "without-the-field",
        "empty-field-is-absent",
        "with-the-sides-classes",
        "members-leaving-out-residuals",
        "registry-set-leaving-nothing-out",
    ],
)
def test_a_seed_carries_the_classes_a_whole_total_holds(
    group: object, kept: dict[str, Any]
) -> None:
    block = _region_members_block()
    block["resolved"]["entity_groups"] = {"observationAbout": group}

    seed = Seed.model_validate({"spec": block, "operations": []})

    assert seed.spec.entity_groups is not None
    assert seed.spec.entity_groups["observationAbout"].model_dump(exclude_none=True) == kept


# A dcid past the 256 characters of any other seed text, within the 1,024 apis
# bounds every identity string at.
_LONG_REF = "dcid:" + "x" * 900


@pytest.mark.parametrize(
    "group",
    [
        {"label": "Africa", "ref": _LONG_REF},
        {"label": "DAC countries", "total": "DACCountriesTotal", "members": [_LONG_REF]},
        {"label": "Africa", "ref": "africa", "left_out": ["L" * 2_000]},
    ],
    ids=["long-ref", "long-member", "long-left-out-label"],
)
def test_a_set_within_search_s_own_bounds_seeds_whole(group: dict[str, Any]) -> None:
    """A set Search's `EntityGroup` can serve seeds with every key as served: refs
    and members up to apis' 1,024-character identity strings, and residual labels,
    which apis does not bound."""
    block = _region_members_block()
    block["resolved"]["entity_groups"] = {"observationAbout": group}

    seed = Seed.model_validate({"spec": block, "operations": []})

    assert seed.spec.entity_groups is not None
    assert (
        seed.spec.entity_groups["observationAbout"].model_dump(mode="json", exclude_none=True)
        == group
    )


@pytest.mark.parametrize("case", ["dac1", "dac1_non_dac", "dac1_bilateral_uncovered"])
def test_a_seed_takes_every_key_search_serves_on_a_set(case: str) -> None:
    """DAC countries' total as Search serves it, with its registry id, its members and
    whether it holds a multilateral, seeds with every key it was served."""
    fixture = (
        Path(__file__).parents[1] / "fixtures" / "agents" / "share_whole_dac_donor_wholes.json"
    )
    block = json.loads(fixture.read_text())[case]["whole"]

    seed = Seed.model_validate({"spec": block, "operations": []})

    assert seed.spec.entity_groups is not None
    assert {
        role: group.model_dump(mode="json", exclude_none=True)
        for role, group in seed.spec.entity_groups.items()
    } == block["resolved"]["entity_groups"]


@pytest.mark.parametrize(
    "unread",
    [
        {"whole_of": "official"},
        {"whole_of": [""]},
        {"whole_of": list(range(2))},
        {"whole_of": ["party"]},
        {"side_classes": ["sovereign"]},
        {"total": 7},
        {"members": "country/KEN"},
        {"left_out": [f"residual {n}" for n in range(65)]},
        {"sum_differs": "often"},
        {"holds_multilaterals": [True]},
    ],
    ids=[
        "whole-of-a-string",
        "whole-of-blank-class",
        "whole-of-not-text",
        "whole-of-a-party-kind",
        "side-classes-unknown-class",
        "total-not-text",
        "members-not-a-list",
        "left-out-past-64",
        "sum-differs-not-a-flag",
        "holds-multilaterals-not-a-flag",
    ],
)
def test_a_set_keeps_its_posted_identity_past_a_field_it_does_not_post(
    unread: dict[str, object],
) -> None:
    """A resubmit posts a set's label and node alone (`harness.plan.search.groups.wire_groups`),
    so a field it does not post that does not parse is dropped and the set stands."""
    block = _region_members_block()
    block["resolved"]["entity_groups"] = {
        "observationAbout": {"label": "Africa", "ref": "africa", **unread}
    }

    seed = Seed.model_validate({"spec": block, "operations": []})

    assert seed.spec.entity_groups is not None
    assert seed.spec.entity_groups["observationAbout"].model_dump(exclude_none=True) == {
        "label": "Africa",
        "ref": "africa",
    }


@pytest.mark.parametrize(
    "group",
    [
        {"dcid": "africa", "label": "Africa"},
        {"ref": "africa", "label": "Africa", "member_dcids": ["country/KEN"]},
        {"label": "all donors", "side_kinds": ["official"]},
    ],
    ids=["dcid-before-ref", "unknown-member", "earlier-name-of-side-classes"],
)
def test_a_set_carrying_a_key_search_does_not_serve_refuses_the_seed(group: object) -> None:
    # A block from the Search wire that named a set's node `dcid` would otherwise
    # hand the set over by its name alone and lose its node.
    block = _region_members_block()
    block["resolved"]["entity_groups"] = {"observationAbout": group}

    with pytest.raises(ValidationError, match="unknown keys"):
        Seed.model_validate({"spec": block, "operations": []})


@pytest.mark.parametrize(
    "group",
    [
        {"label": ""},
        {"label": None, "ref": "africa"},
        {"label": "A" * 121, "ref": "africa"},
        {"label": "Africa", "ref": ""},
        {"label": "Africa", "group_id": 7},
        "Africa",
    ],
    ids=[
        "empty-label",
        "null-label",
        "label-too-long",
        "empty-ref",
        "group-id-not-text",
        "not-an-object",
    ],
)
def test_a_set_search_would_not_take_is_dropped_and_the_seed_stands(
    group: object, caplog: pytest.LogCaptureFixture
) -> None:
    # A set with no usable name is left out, as `harness.plan.search.envelope` leaves out a
    # nameless one; the seed's spec_id and identity still hand over, and the drop
    # is logged with the role.
    block = _region_members_block()
    block["resolved"]["entity_groups"] = {"observationAbout": group}

    with caplog.at_level(logging.WARNING, logger="harness.wire.seed"):
        seed = Seed.model_validate({"spec": block, "operations": []})

    assert seed.spec.entity_groups is None
    assert seed.spec.definition.spec_id == block["spec_id"]
    assert [record.args[0] for record in caplog.records if record.name == "harness.wire.seed"] == [
        "observationAbout"
    ]


def test_a_set_on_a_role_the_identity_binds_nothing_on_is_dropped() -> None:
    block = _region_members_block()
    block["resolved"]["entity_groups"]["origin"] = {"label": "G7", "ref": "G7"}

    seed = Seed.model_validate({"spec": block, "operations": []})

    assert seed.spec.entity_groups is not None
    assert list(seed.spec.entity_groups) == ["observationAbout"]


def test_a_component_the_contract_refuses_names_each_fault_without_its_input() -> None:
    component = _written_component(None)
    component["type"] = "no_such_component_type"

    fault = component_fault(component)

    assert isinstance(fault, ValidationError)
    assert [error["loc"] for error in fault.errors(include_input=False)] == [("type",)]
    assert component_fault(_written_component(None)) is None
