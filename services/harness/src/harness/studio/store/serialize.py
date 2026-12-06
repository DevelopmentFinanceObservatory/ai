"""Studio store serialisation: the stored state keys and the conversions between `ConversationState` and its rows."""

from __future__ import annotations

import copy
import dataclasses
import json
import logging
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import ValidationError

from harness.cards.units.offer import whole_unit_options
from harness.cards.units.price_decisions import merged_decisions, merged_links
from harness.db.jsonb import to_json_param
from harness.settings import StudioHistory
from harness.turn.conversation.approval import ApprovalRecord
from harness.turn.conversation.pending import (
    _PendingChoice,
    _PendingInterrupt,
    _PendingOption,
    _PendingQuestion,
)
from harness.turn.conversation.segment import Segment
from harness.turn.conversation.state import ConversationState
from harness.turn.conversation.usage import TurnUsage
from harness.wire.cards import CompositionManifest
from harness.wire.frames import STUDIO_FRAME_ADAPTER, ElicitationInput, PlanProposed
from harness.wire.requests import declared_features
from harness.wire.units import UnitOffer

logger = logging.getLogger(__name__)

# A conversation's durable fields as one flat map, the shape `save` and
# `change_canvas` diff against the last stored snapshot. The scalar keys live in
# `conversations.turn_state`, `composition` and `segment` in their own
# columns, and each per-item key in a row of its own table.
# The members of a stored frame's list items that a release this one can be
# rolled back to refuses, in layers, each by the frame's `event` and the list
# the members sit in. A pause's card and frames and the turn's approved plans
# are stored without them, each layer's members beside the frame under a key
# of the layer's own, `<key>_<layer>` (`_added_apart`), and a load puts back
# the members of each layer it knows (`_added_back`). A release that knows a
# layer puts back every member stored under its key, so a member is never
# added to a layer an earlier release knows: it starts a layer of its own.
_ADDED_MEMBERS: dict[str, dict[str, dict[str, frozenset[str]]]] = {
    "added": {
        "plan.proposed": {"decisions": frozenset({"step_ids"})},
        "plan.approved": {"steps": frozenset({"id"}), "choices": frozenset({"step_ids"})},
    },
    "added_kind": {
        "plan.proposed": {"decisions": frozenset({"kind"})},
        "plan.approved": {"choices": frozenset({"kind"})},
    },
}

_KEY_TURN_INDEX = "turn_index"
_KEY_SEQ = "seq"
_KEY_TRACE_ID = "trace_id"
_KEY_PENDING = "pending"
_KEY_PLAN_VERSION_IDS = "plan_version_ids"
_KEY_LATEST_PLAN_VERSION = "latest_plan_version"
_KEY_AUTO_ADD = "auto_add"
_KEY_CLIENT_FEATURES = "client_features"
_KEY_TIMED_OUT_CALLS = "timed_out_calls"
_KEY_LICENCE = "licence"
_KEY_CARRIED_HISTORY = "carried_history"
_KEY_HISTORY_ASSIGNMENT = "history_assignment"
# The history arms a stored assignment or turn usage may name.
_HISTORY_ARMS: frozenset[str] = frozenset({"digest", "full"})
_KEY_TURN_USER_MESSAGE = "turn_user_message"
_KEY_TURN_USER_WORDS = "turn_user_words"
_KEY_TURN_FINAL_TEXT = "turn_final_text"
_KEY_TURN_COMPONENTS = "turn_components"
_KEY_TURN_RECORDED = "turn_recorded"
_KEY_TURN_PLANS = "turn_plans"
_KEY_TURN_PROJECTION_ASKED = "turn_projection_asked"
_KEY_TURN_READINGS = "turn_readings"
_KEY_TURN_SKILLS = "turn_skills"
_KEY_TURN_PRICE_DECISIONS = "turn_price_decisions"
_KEY_TURN_UNIT_DEFAULTS = "turn_unit_defaults"
_KEY_TURN_APPLIED_CHOICE = "turn_applied_choice"
_KEY_TURN_CARD_CHANGE = "turn_card_change"
_KEY_TURN_IDENTITIES = "turn_identities"
_KEY_TURN_CHOICE_BASELINE = "turn_choice_baseline"
_KEY_TURN_APPROVED = "turn_approved"
_KEY_TURN_USAGE = "turn_usage"
# The keys `_serialize_durable` keeps each layer of the turn's approved plans'
# added members under (`_approved_apart`).
_APPROVED_LAYER_KEYS = frozenset(f"{_KEY_TURN_APPROVED}_{layer}" for layer in _ADDED_MEMBERS)
_KEY_COMPOSITION = "composition"
_KEY_SEGMENT = "segment"
# Per-item keys: `turns` and `approvals` by their position, `components` and
# `write_tokens` by component id.
_TURN_ITEM_PREFIX = "turn:"
_COMPONENT_ITEM_PREFIX = "component:"
_WRITE_TOKEN_ITEM_PREFIX = "write_token:"
_APPROVAL_ITEM_PREFIX = "approval:"

_NO_BASELINE_VALUE = object()


# The field values `_shallow_copy` copies, one level deep.
_CONTAINERS = (dict, list, set)


def _assign_changed(
    live: ConversationState, work: ConversationState, base: ConversationState
) -> None:
    """Assign to `live` each field of `work`, a copy taken from it
    (`_shallow_copy`), that changed since `base`, the snapshot taken with
    the copy. A container counts as changed when it compares unequal, any
    other value when it is not the same object. A field `live` changed
    meanwhile and `work` did not keeps `live`'s value. A `TurnUsage`, which
    `_shallow_copy` copies, counts as changed when it compares unequal too.
    Spec uses add. `live` keeps the specs it noted since the copy was
    taken beside `work`'s, since a spec use is noted on the live state while
    a canvas write works on its copy."""
    for f in dataclasses.fields(ConversationState):
        value = getattr(work, f.name)
        before = getattr(base, f.name)
        if value != before if isinstance(value, (*_CONTAINERS, TurnUsage)) else value is not before:
            if isinstance(value, TurnUsage):
                value = _with_specs_noted_meanwhile(value, live.turn_usage)
            setattr(live, f.name, value)


def _with_specs_noted_meanwhile(usage: TurnUsage, live: TurnUsage) -> TurnUsage:
    """`usage` with the spec uses `live` holds added to its own, once each,
    and `live`'s chain reset (`_keep_chain_reset`), when both are the same
    turn's. Spec uses only grow, so the union is right whichever side noted
    a use first."""
    if not usage.trace_id or usage.trace_id != live.trace_id:
        return usage
    merged = usage.copy()
    for mine, theirs in (
        (merged.fetched_specs, live.fetched_specs),
        (merged.drawn_specs, live.drawn_specs),
    ):
        mine.extend(spec_id for spec_id in theirs if spec_id not in mine)
    _keep_chain_reset(merged, live)
    return merged


def _keep_chain_reset(usage: TurnUsage, noted: TurnUsage) -> None:
    """Give `usage` the chain reset `noted`, the same turn's usage, holds
    when `usage` holds none: the reset the turn's orchestrator recorded on
    the live state as it opened (`harness.studio_state.CarriedHistory.reset`),
    which a copy taken or a row stored before it lacks."""
    if (noted.history_chain or "").startswith("reset:") and not (
        usage.history_chain or ""
    ).startswith("reset:"):
        usage.history_chain = noted.history_chain
        usage.carried_tokens = noted.carried_tokens


def _shallow_copy(state: ConversationState) -> ConversationState:
    """A copy of `state` whose dict, list and set fields are copies one
    level deep, whose `turn_usage` is a copy of its own (`TurnUsage.copy`),
    and whose other fields hold the same objects. A change that replaces the
    values it changes, as every canvas change does, and a spec use noted on
    the copy (`ConversationState.note_spec_use`) leave `state` itself
    untouched."""
    return dataclasses.replace(
        state,
        **{
            f.name: copy.copy(value)
            for f in dataclasses.fields(state)
            if isinstance(value := getattr(state, f.name), _CONTAINERS)
        },
        turn_usage=state.turn_usage.copy(),
    )


def _refold_turn_cards(state: ConversationState, baseline: dict[str, Any]) -> None:
    """Fold `state.turn_components` into the turn's record again, as
    `ConversationState.close_turn` folds them, when this instance recorded
    the turn since its last stored write (`baseline`). A card write whose
    acknowledgement was lost, settled only by the closing write
    (`_resolve_canvas_writes`), adds its turn line after a failure close
    built the record without it."""
    if not state.turn_recorded or baseline.get(_KEY_TURN_RECORDED) or not state.turns:
        return
    record = {key: value for key, value in state.turns[-1].items() if key != "cards"}
    if state.turn_components:
        record["cards"] = list(state.turn_components)
    state.turns[-1] = record


def _changed_since(full: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    """The subset of `full` that `baseline` either lacks or holds a
    different value for. `save` and `change_canvas` both diff a freshly
    serialised state against a baseline this way."""
    return {
        key: value for key, value in full.items() if baseline.get(key, _NO_BASELINE_VALUE) != value
    }


def _json_safe(value: Any) -> Any:
    """`value`, proven JSON-serialisable by round-tripping it through
    `to_json_param`/`json.loads`. Raises on a value the write would refuse."""
    return json.loads(to_json_param(value))


def _serialize_segment(segment: Segment) -> dict[str, Any]:
    return {
        "id": segment.id,
        "owner": segment.owner,
        "expires_at": segment.expires_at,
    }


def _deserialize_segment(value: Any) -> Segment | None:
    if not value:
        return None
    return Segment(
        id=value["id"],
        owner=value["owner"],
        expires_at=value["expires_at"],
    )


def _serialize_pending(pending: dict[str, _PendingInterrupt]) -> dict[str, Any]:
    return {
        interrupt_id: {
            "adk_id": p.adk_id,
            "kind": p.kind,
            "plan_version": p.plan_version,
            "plan_revision": p.plan_revision,
            "questions": [_stored_question(q) for q in p.questions],
            "skippable": p.skippable,
            # Part of the stored entry shape, which an earlier release reads.
            "legacy": False,
            "step_order": list(p.step_order),
            "step_labels": dict(p.step_labels),
            "card_steps": dict(p.card_steps),
            "resuming_segment": p.resuming_segment,
            "answer": p.answer,
            "choices": {
                choice_id: {
                    "active": choice.active,
                    "options": {
                        option_id: {"label": option.label, "status": option.status}
                        for option_id, option in choice.options.items()
                    },
                }
                for choice_id, choice in p.choices.items()
            },
            # `new_plan` is stored beside the card, each decision's `unit`
            # and each unit question's offer beside the card and the frames
            # (`_units_apart`, `_unit_questions_apart`), and each member of
            # `_ADDED_MEMBERS` too (`_added_apart`). An instance rolled back
            # to a model without them
            # cannot load a stored card or frame that holds them, and ignores
            # an unknown key of the entry.
            **_card_apart(
                p.card.model_dump(mode="json", exclude_none=True, exclude={"new_plan"})
                if p.card
                else None
            ),
            "card_new_plan": bool(p.card and p.card.new_plan),
            # Written only when set: an entry with no admitted run has no key.
            **({"admitted_run": p.admitted_run} if p.admitted_run is not None else {}),
            # Written only when set, as the wire sends each frame.
            **(
                _frames_apart(
                    [frame.model_dump(mode="json", exclude_none=True) for frame in p.frames]
                )
                if p.frames
                else {}
            ),
        }
        for interrupt_id, p in pending.items()
    }


type _Added = dict[str, dict[str, Any]]


def _added_apart(frame: dict[str, Any]) -> tuple[dict[str, Any], _Added]:
    """`frame` with no member `_ADDED_MEMBERS` names for its event, and those
    members by layer, then by list and by each item's index there, a layer
    left out when the frame holds none of its members."""
    kept = dict(frame)
    added: _Added = {}
    for layer, events in _ADDED_MEMBERS.items():
        for name, members in events.get(frame.get("event", ""), {}).items():
            items = kept.get(name) or ()
            moved = {
                str(index): taken
                for index, item in enumerate(items)
                if (taken := {k: v for k, v in item.items() if k in members})
            }
            if moved:
                kept[name] = [{k: v for k, v in item.items() if k not in members} for item in items]
                added.setdefault(layer, {})[name] = moved
    return kept, added


def _added_back(frame: dict[str, Any], added: Mapping[str, Any]) -> dict[str, Any]:
    """`frame` with the members `_added_apart` took from it put back, from
    `added` by layer: only a layer this release knows, and only the members
    it names."""
    whole = dict(frame)
    for layer, lists in added.items():
        events = _ADDED_MEMBERS.get(layer, {})
        for name, moved in (lists or {}).items():
            members = events.get(frame.get("event", ""), {}).get(name, frozenset())
            whole[name] = [
                {
                    **item,
                    **{
                        k: v
                        for k, v in ((moved or {}).get(str(index)) or {}).items()
                        if k in members
                    },
                }
                for index, item in enumerate(whole.get(name) or ())
            ]
    return whole


def _layers(stored: Mapping[str, Any], key: str) -> dict[str, Any]:
    """The value each layer of `_ADDED_MEMBERS` keeps under `<key>_<layer>`
    in `stored`, by layer, for each layer `stored` holds."""
    return {
        layer: stored[f"{key}_{layer}"] for layer in _ADDED_MEMBERS if f"{key}_{layer}" in stored
    }


def _card_apart(card: dict[str, Any] | None) -> dict[str, Any]:
    """A pause's `card` under `"card"` with its units under `"card_units"`
    (`_units_apart`) and each layer of its added members under
    `"card_<layer>"` (`_added_apart`), each key written only when it holds
    something."""
    if card is None:
        return {"card": None}
    card, added = _added_apart(card)
    return {
        **_units_apart("card", card),
        **{f"card_{layer}": lists for layer, lists in added.items()},
    }


def _approved_apart(frames: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], _Added]:
    """`frames`, stored `plan.approved` frames, without their added members,
    and those members by layer, then by each frame's plan `revision`
    (`_added_apart`). A rolled-back release that rewrites the frames leaves
    the members where they were, and the revision keeps them off another
    plan's frame."""
    kept: list[dict[str, Any]] = []
    added: _Added = {}
    for frame in frames:
        one, layers = _added_apart(frame)
        kept.append(one)
        for layer, lists in layers.items():
            added.setdefault(layer, {})[str(one.get("revision"))] = lists
    return kept, added


def _approved_back(
    frames: Sequence[dict[str, Any]], added: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """The frames `_approved_apart` split, whole again."""
    return [
        _added_back(
            frame,
            {
                layer: (by_revision or {}).get(str(frame.get("revision")))
                for layer, by_revision in added.items()
            },
        )
        for frame in frames
    ]


def _turn_record_apart(record: dict[str, Any]) -> dict[str, Any]:
    """A turn record as stored: its `approved` plans without their added
    members, which go under `approved_<layer>` (`_approved_apart`)."""
    if not record.get("approved"):
        return record
    approved, added = _approved_apart(record["approved"])
    return {
        **record,
        "approved": approved,
        **{f"approved_{layer}": by_revision for layer, by_revision in added.items()},
    }


def _turn_record_back(record: Any) -> Any:
    """The turn record `_turn_record_apart` stored, whole again."""
    if not isinstance(record, dict):
        return record
    added = _layers(record, "approved")
    if not added:
        return record
    layer_keys = {f"approved_{layer}" for layer in added}
    whole = {key: value for key, value in record.items() if key not in layer_keys}
    whole["approved"] = _approved_back(record.get("approved") or (), added)
    return whole


def _units_apart(key: str, frame: dict[str, Any] | None) -> dict[str, Any]:
    """`frame` under `key` with no decision's `unit`, and each unit taken out,
    by its decision's id, under `<key>_units` when there is one; `_units_back`
    puts them back."""
    if frame is None or not any("unit" in d for d in frame.get("decisions") or ()):
        return {key: frame}
    decisions = frame["decisions"]
    return {
        key: {
            **frame,
            "decisions": [{k: v for k, v in d.items() if k != "unit"} for d in decisions],
        },
        f"{key}_units": {d["id"]: d["unit"] for d in decisions if "unit" in d},
    }


def _frames_apart(frames: list[dict[str, Any]]) -> dict[str, Any]:
    """`frames` under `"frames"`, each with no decision's `unit`, no unit question's
    offer and no added member, each frame's units taken out, by its index, under
    `"frames_units"`, its unit questions' offers under `"frames_unit_questions"`, and
    each layer of its added members under `"frames_<layer>"`, when there is one (`_units_apart`,
    `_unit_questions_apart`, `_added_apart`)."""
    taken = [_added_apart(frame) for frame in frames]
    asked = [_unit_questions_apart(frame) for frame, _ in taken]
    apart = [_units_apart("frame", frame) for frame, _ in asked]
    units = {
        str(index): one["frame_units"] for index, one in enumerate(apart) if "frame_units" in one
    }
    offers = {str(index): one for index, (_, one) in enumerate(asked) if one}
    added: _Added = {}
    for index, (_, layers) in enumerate(taken):
        for layer, lists in layers.items():
            added.setdefault(layer, {})[str(index)] = lists
    return {
        "frames": [one["frame"] for one in apart],
        **({"frames_units": units} if units else {}),
        **({"frames_unit_questions": offers} if offers else {}),
        **{f"frames_{layer}": by_index for layer, by_index in added.items()},
    }


def _units_back(frame: dict[str, Any], units: Mapping[str, Any] | None) -> dict[str, Any]:
    """`frame` with each decision's `unit` from `units`, by the decision's id."""
    if not units:
        return frame
    return {
        **frame,
        "decisions": [
            {**d, "unit": units[d["id"]]} if d.get("id") in units else d
            for d in frame.get("decisions") or ()
        ],
    }


# The key of a stored question that was a unit question (`_stored_question`).
_OWN_INPUT = "own_input"


def _stored_question(question: _PendingQuestion) -> dict[str, Any]:
    """`question` as the conversation row keeps it. A unit question is kept in the
    form a client that renders no unit question is asked it: a `single_select` over
    the offer's whole units, with the offer and `native_input` `unit`, so a loader
    whose models know no unit question reads an ordinary pick, and one that knows
    the fallback answers it as a unit (`harness.studio._native_answer`). `own_input`
    names its own form, which `_loaded_question` restores."""
    stored: dict[str, Any] = {
        "id": question.id,
        "question": question.question,
        "options": dict(question.options),
        "skippable": question.skippable,
        "input": question.input.value,
        **({"unit": question.unit.model_dump(mode="json")} if question.unit is not None else {}),
        **(
            {"native_input": question.native_input.value}
            if question.native_input is not None
            else {}
        ),
    }
    if question.input is ElicitationInput.UNIT and question.unit is not None:
        stored |= {
            "options": whole_unit_options(question.unit),
            "input": ElicitationInput.SINGLE_SELECT.value,
            "native_input": ElicitationInput.UNIT.value,
            _OWN_INPUT: ElicitationInput.UNIT.value,
        }
    return stored


def _loaded_question(stored: Mapping[str, Any]) -> _PendingQuestion:
    """The question `_stored_question` kept, a unit question in its own form again,
    listing its whole units as options, so a page that was sent it as a pick answers
    it (`harness.studio._answer_kinds`)."""
    own = stored.get(_OWN_INPUT) == ElicitationInput.UNIT.value
    return _PendingQuestion(
        id=stored["id"],
        question=stored["question"],
        # A unit question keeps its whole units, which a page sent it as a pick answers.
        options=dict(stored["options"]),
        skippable=stored["skippable"],
        # A question kept before inputs were stored is single-select.
        input=ElicitationInput.UNIT
        if own
        else ElicitationInput(stored.get("input", ElicitationInput.SINGLE_SELECT)),
        unit=UnitOffer.model_validate(stored["unit"]) if stored.get("unit") else None,
        native_input=(
            ElicitationInput(stored["native_input"])
            if stored.get("native_input") and not own
            else None
        ),
    )


def _unit_questions_apart(frame: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """`frame` with each unit question in the form a client that renders no unit
    question is sent it: a `single_select` over the offer's whole units with no free
    text and no offer (`whole_unit_options`). The offers are taken out, by question
    id, and `_unit_questions_back` puts them back. A loader whose models know no unit
    question, and one that serves the fallback, then serve and answer the question as
    the pending entry keeps it (`_stored_question`). The offers sit under a key of
    their own, since a loader that gives every frame with a `frames_units` entry a
    `decisions` list must still load an elicitation frame, which refuses one."""
    offers = {
        question["id"]: question["unit"]
        for question in frame.get("questions") or ()
        if "unit" in question
    }
    if not offers:
        return frame, {}
    questions = [
        {k: v for k, v in question.items() if k != "unit"}
        | {
            "input": ElicitationInput.SINGLE_SELECT.value,
            "options": [
                {"id": option_id, "label": label}
                for option_id, label in whole_unit_options(
                    UnitOffer.model_validate(offers[question["id"]])
                ).items()
            ],
            "allow_free_text": False,
        }
        if question["id"] in offers
        else question
        for question in frame["questions"]
    ]
    return {**frame, "questions": questions}, offers


def _unit_questions_back(frame: dict[str, Any], offers: Mapping[str, Any] | None) -> dict[str, Any]:
    """`frame` with each question `offers` names a unit question again, its offer
    restored and its fallback options dropped (`_unit_questions_apart`)."""
    if not offers:
        return frame
    return {
        **frame,
        "questions": [
            {k: v for k, v in question.items() if k != "options"}
            | {"input": ElicitationInput.UNIT.value, "unit": offers[question["id"]]}
            if question.get("id") in offers
            else question
            for question in frame.get("questions") or ()
        ],
    }


def _loaded_card(entry: Mapping[str, Any]) -> PlanProposed | None:
    """The plan card a pending entry keeps, or `None` for none or for one this
    release cannot read, such as one a later release stored with members this
    one does not know, which is logged."""
    if not entry.get("card"):
        return None
    try:
        return PlanProposed.model_validate(
            {
                **_added_back(
                    _units_back(entry["card"], entry.get("card_units")), _layers(entry, "card")
                ),
                "new_plan": True if entry.get("card_new_plan") else None,
            }
        )
    except ValidationError:
        logger.warning(
            "studio store: a pending plan card cannot be read and is dropped", exc_info=True
        )
        return None


def _loaded_frame(entry: Mapping[str, Any], index: int, stored: Any) -> Any:
    """Frame `index` a pending entry keeps, or `None`, logged, for one this
    release cannot read."""
    try:
        return STUDIO_FRAME_ADAPTER.validate_python(
            _added_back(
                _unit_questions_back(
                    _units_back(stored, (entry.get("frames_units") or {}).get(str(index))),
                    (entry.get("frames_unit_questions") or {}).get(str(index)),
                ),
                {
                    layer: (by_index or {}).get(str(index))
                    for layer, by_index in _layers(entry, "frames").items()
                },
            )
        )
    except ValidationError:
        logger.warning(
            "studio store: pending frame %d cannot be read and is dropped", index, exc_info=True
        )
        return None


def _deserialize_entry(entry: dict[str, Any]) -> _PendingInterrupt:
    pending = _PendingInterrupt(
        adk_id=entry["adk_id"],
        kind=entry["kind"],
        plan_version=entry.get("plan_version"),
        plan_revision=entry.get("plan_revision"),
        step_order=tuple(entry.get("step_order") or ()),
        step_labels=dict(entry.get("step_labels") or {}),
        card_steps=dict(entry.get("card_steps") or {}),
        resuming_segment=entry.get("resuming_segment"),
        answer=entry.get("answer"),
        choices={
            choice_id: _PendingChoice(
                active=choice["active"],
                options={
                    option_id: _PendingOption(label=option["label"], status=option["status"])
                    for option_id, option in choice["options"].items()
                },
            )
            for choice_id, choice in (entry.get("choices") or {}).items()
        },
        card=_loaded_card(entry),
        admitted_run=entry.get("admitted_run"),
        frames=tuple(
            frame
            for index, stored in enumerate(entry.get("frames") or ())
            if (frame := _loaded_frame(entry, index, stored)) is not None
        ),
    )
    if "questions" in entry:
        pending.questions = tuple(_loaded_question(q) for q in entry["questions"])
        pending.skippable = entry["skippable"]
    return pending


def _deserialize_pending(data: dict[str, Any]) -> dict[str, _PendingInterrupt]:
    return {interrupt_id: _deserialize_entry(entry) for interrupt_id, entry in data.items()}


# Durable fields as `_serialize_durable` serialises them, by key.
type Snapshot = dict[str, Any]


def _serialize_durable(state: ConversationState) -> Snapshot:
    """Every durable field of `state` as the flat map the tables store,
    proven JSON-safe. Both a save's candidate delta (before diffing against
    a baseline) and the snapshot later saves diff against."""
    approved, approved_added = _approved_apart(state.turn_approved)
    data: dict[str, Any] = {
        _KEY_TURN_INDEX: state.turn_index,
        _KEY_SEQ: state.seq,
        _KEY_TRACE_ID: state.trace_id,
        _KEY_PENDING: _serialize_pending(state.pending),
        # A JSON object's keys are always strings. `plan_version_ids`' int
        # keys are recovered on load.
        _KEY_PLAN_VERSION_IDS: {
            str(version): value for version, value in state.plan_version_ids.items()
        },
        _KEY_LATEST_PLAN_VERSION: state.latest_plan_version,
        _KEY_SEGMENT: _serialize_segment(state.segment) if state.segment is not None else None,
        _KEY_AUTO_ADD: state.auto_add,
        _KEY_CLIENT_FEATURES: sorted(state.client_features),
        _KEY_TIMED_OUT_CALLS: sorted(state.timed_out_calls),
        _KEY_LICENCE: state.licence,
        _KEY_CARRIED_HISTORY: state.carried_history,
        _KEY_HISTORY_ASSIGNMENT: state.history_assignment,
        _KEY_TURN_USER_MESSAGE: state.turn_user_message,
        _KEY_TURN_USER_WORDS: state.turn_user_words,
        _KEY_TURN_FINAL_TEXT: state.turn_final_text,
        _KEY_TURN_COMPONENTS: state.turn_components,
        _KEY_TURN_RECORDED: state.turn_recorded,
        _KEY_TURN_PLANS: state.turn_plans,
        _KEY_TURN_PROJECTION_ASKED: state.turn_projection_asked,
        _KEY_TURN_READINGS: state.turn_readings,
        _KEY_TURN_SKILLS: state.turn_skills,
        _KEY_TURN_PRICE_DECISIONS: state.turn_price_decisions,
        _KEY_TURN_UNIT_DEFAULTS: state.turn_unit_defaults,
        _KEY_TURN_APPLIED_CHOICE: state.turn_applied_choice,
        _KEY_TURN_CARD_CHANGE: _card_change_stamped(state),
        _KEY_TURN_IDENTITIES: _identities_stamped(state),
        _KEY_TURN_CHOICE_BASELINE: state.turn_choice_baseline,
        # The approved plans' added members are stored beside them
        # (`_approved_apart`), as a pause's are.
        _KEY_TURN_APPROVED: approved,
        **{
            f"{_KEY_TURN_APPROVED}_{layer}": approved_added.get(layer, {})
            for layer in _ADDED_MEMBERS
        },
        _KEY_TURN_USAGE: dataclasses.asdict(state.turn_usage),
    }
    for index, turn in enumerate(state.turns):
        data[f"{_TURN_ITEM_PREFIX}{index}"] = _turn_record_apart(turn)
    for component_id, component_entry in state.components.items():
        data[f"{_COMPONENT_ITEM_PREFIX}{component_id}"] = component_entry
    for component_id, token in state.write_tokens.items():
        data[f"{_WRITE_TOKEN_ITEM_PREFIX}{component_id}"] = token
    for index, approval in enumerate(state.approvals):
        data[f"{_APPROVAL_ITEM_PREFIX}{index}"] = approval.model_dump(mode="json")
    return {key: _json_safe(value) for key, value in data.items()}


def _set_list_item(items: list[Any], index: int, value: Any) -> None:
    """`items[index] = value`, extending `items` first when `index` is past
    its end, the shape every per-item key's index takes, since `turns` and
    `approvals` are append-only."""
    if index < len(items):
        items[index] = value
    else:
        items.extend([None] * (index - len(items)))
        items.append(value)


def _apply_delta(state: ConversationState, delta: dict[str, Any]) -> None:
    """Merge `delta` (a subset of `_serialize_durable`'s keys) onto `state`
    in place. A key this release does not know (one a later release wrote
    into `turn_state`) is logged and ignored."""
    turn_before = state.turn_index
    for key, value in delta.items():
        if key == _KEY_TURN_INDEX:
            state.turn_index = value
        elif key == _KEY_SEQ:
            state.seq = value
        elif key == _KEY_TRACE_ID:
            state.trace_id = value
        elif key == _KEY_PENDING:
            state.pending = _deserialize_pending(value)
        elif key == _KEY_PLAN_VERSION_IDS:
            state.plan_version_ids = {int(version): v for version, v in value.items()}
        elif key == _KEY_LATEST_PLAN_VERSION:
            state.latest_plan_version = value
        elif key == _KEY_COMPOSITION:
            state.composition = (
                CompositionManifest.model_validate(value) if value is not None else None
            )
        elif key == _KEY_SEGMENT:
            state.segment = _deserialize_segment(value)
        elif key == _KEY_AUTO_ADD:
            state.auto_add = value
        elif key == _KEY_CLIENT_FEATURES:
            state.client_features = declared_features(list(value or ()))
        elif key == _KEY_TIMED_OUT_CALLS:
            state.timed_out_calls = set(value)
        elif key == _KEY_LICENCE:
            state.licence = dict(value) if value else None
        elif key == _KEY_CARRIED_HISTORY:
            state.carried_history = dict(value) if value else None
        elif key == _KEY_HISTORY_ASSIGNMENT:
            state.history_assignment = _history_assignment(value)
        elif key == _KEY_TURN_USER_MESSAGE:
            state.turn_user_message = value
        elif key == _KEY_TURN_USER_WORDS:
            state.turn_user_words = value
        elif key == _KEY_TURN_FINAL_TEXT:
            state.turn_final_text = value
        elif key == _KEY_TURN_COMPONENTS:
            state.turn_components = list(value)
        elif key == _KEY_TURN_RECORDED:
            state.turn_recorded = value
        elif key == _KEY_TURN_PLANS:
            state.turn_plans = list(value)
        elif key == _KEY_TURN_PROJECTION_ASKED:
            state.turn_projection_asked = value is True
        elif key == _KEY_TURN_READINGS:
            state.turn_readings = list(value)
        elif key == _KEY_TURN_SKILLS:
            state.turn_skills = dict(value or {})
        elif key == _KEY_TURN_PRICE_DECISIONS:
            state.turn_price_decisions = merged_decisions(value or {})
        elif key == _KEY_TURN_UNIT_DEFAULTS:
            state.turn_unit_defaults = merged_links(value or {})
        elif key == _KEY_TURN_APPLIED_CHOICE:
            state.turn_applied_choice = dict(value) if value else None
        elif key in {_KEY_TURN_CARD_CHANGE, _KEY_TURN_IDENTITIES}:
            pass  # after the loop, against the turn index this delta leaves
        elif key == _KEY_TURN_CHOICE_BASELINE:
            state.turn_choice_baseline = dict(value or {})
        elif key == _KEY_TURN_APPROVED or key in _APPROVED_LAYER_KEYS:
            pass  # after the loop, together
        elif key == _KEY_TURN_USAGE:
            pass  # after the loop, once `trace_id` holds its value from this delta
        elif key.startswith(_TURN_ITEM_PREFIX):
            _set_list_item(
                state.turns, int(key.removeprefix(_TURN_ITEM_PREFIX)), _turn_record_back(value)
            )
        elif key.startswith(_COMPONENT_ITEM_PREFIX):
            state.components[key.removeprefix(_COMPONENT_ITEM_PREFIX)] = value
        elif key.startswith(_WRITE_TOKEN_ITEM_PREFIX):
            state.write_tokens[key.removeprefix(_WRITE_TOKEN_ITEM_PREFIX)] = value
        elif key.startswith(_APPROVAL_ITEM_PREFIX):
            index = int(key.removeprefix(_APPROVAL_ITEM_PREFIX))
            _set_list_item(state.approvals, index, ApprovalRecord.model_validate(value))
        else:
            logger.warning("studio store: ignoring unknown turn state key %r", key)
    if _KEY_TURN_APPROVED in delta or not _APPROVED_LAYER_KEYS.isdisjoint(delta):
        # A delta carries any of these keys alone when only it changed, so the
        # others are read from the plans `state` holds.
        approved, added = _approved_apart(state.turn_approved)
        state.turn_approved = _approved_back(
            list(delta.get(_KEY_TURN_APPROVED, approved) or ()),
            {**added, **_layers(delta, _KEY_TURN_APPROVED)},
        )
    if _KEY_TURN_CARD_CHANGE in delta:
        state.turn_card_change = _card_change_back(
            delta[_KEY_TURN_CARD_CHANGE], turn_index=state.turn_index
        )
    elif state.turn_index != turn_before:
        # A release that does not know the mark moved the turn on and left
        # the stored mark as it was, so the mark held here is an earlier
        # turn's.
        state.turn_card_change = None
    if _KEY_TURN_IDENTITIES in delta:
        state.turn_identities = _identities_back(
            delta[_KEY_TURN_IDENTITIES], turn_index=state.turn_index
        )
    elif state.turn_index != turn_before:
        state.turn_identities = {}
    if _KEY_TURN_USAGE in delta:
        state.turn_usage = _turn_usage(delta[_KEY_TURN_USAGE], trace_id=state.trace_id)
    elif state.turn_usage.trace_id != (state.trace_id or None):
        # A row written before turns kept a usage, or a delta that moved the
        # trace id alone, leaves the turn an empty usage of its own, which
        # `take_identity` and `note_spec_use` can fill and a save keeps.
        state.turn_usage = TurnUsage(trace_id=state.trace_id or None)


def _card_change_stamped(state: ConversationState) -> dict[str, Any] | None:
    """The stored form of the open turn's card change mark: `{"turn_index",
    "mark"}`, the mark stamped with the turn it belongs to, or `None` for
    none."""
    if not state.turn_card_change:
        return None
    return {"turn_index": state.turn_index, "mark": state.turn_card_change}


def _card_change_back(value: Any, *, turn_index: int) -> dict[str, Any] | None:
    """The card change mark a stored `turn_card_change` holds for turn
    `turn_index`. A release that does not know the mark merges only the
    keys it knows into the stored state, so a mark stamped for another turn
    is an earlier turn's left in place, and reads as none, as does an
    unstamped one."""
    if not isinstance(value, dict) or value.get("turn_index") != turn_index:
        return None
    mark = value.get("mark")
    return dict(mark) if isinstance(mark, dict) and mark else None


def _identities_stamped(state: ConversationState) -> dict[str, Any] | None:
    """The stored form of the open turn's `turn_identities`: `{"turn_index",
    "identities"}`, stamped with the turn they belong to as the card change
    mark is (`_card_change_stamped`), or `None` for none."""
    if not state.turn_identities:
        return None
    return {"turn_index": state.turn_index, "identities": state.turn_identities}


def _identities_back(value: Any, *, turn_index: int) -> dict[str, dict[str, Any]]:
    """The identities a stored `turn_identities` holds for turn `turn_index`:
    none for one stamped for another turn, which a release that does not
    know the key left in place, or for an unstamped one."""
    if not isinstance(value, dict) or value.get("turn_index") != turn_index:
        return {}
    held = value.get("identities")
    if not isinstance(held, dict):
        return {}
    return {str(k): dict(v) for k, v in held.items() if isinstance(v, dict)}


def _history_assignment(value: Any) -> dict[str, Any] | None:
    """The stored history arm a stored `history_assignment` holds
    (`ConversationState.history_assignment`), or None when it holds no arm
    and turn number, which the next turn under `split` assigns afresh."""
    if not isinstance(value, dict):
        return None
    arm, turn = value.get("arm"), value.get("turn")
    if arm not in _HISTORY_ARMS or not isinstance(turn, int) or isinstance(turn, bool):
        return None
    return {"arm": arm, "turn": turn}


def _turn_usage(value: Any, *, trace_id: str | None) -> TurnUsage:
    """The `TurnUsage` of the turn `trace_id` a stored `turn_usage` holds. A
    value that is not an object, or names another turn's trace id, reads as
    unset, as a member of the wrong type does. A conversation that has
    begun no turn has the empty trace id, and its usage names none. A key
    `TurnUsage` does not hold, as a row an older revision wrote may, is left
    out."""
    trace_id = trace_id or None
    stored = value if isinstance(value, dict) else {}
    if stored.get("trace_id") != trace_id:
        stored = {}

    def text(key: str) -> str | None:
        item = stored.get(key)
        return item if isinstance(item, str) else None

    def specs(key: str) -> list[str]:
        items = stored.get(key)
        return [item for item in items if isinstance(item, str)] if isinstance(items, list) else []

    def number(key: str) -> int | None:
        item = stored.get(key)
        return item if isinstance(item, int) and not isinstance(item, bool) else None

    def arm(key: str) -> StudioHistory | None:
        item = stored.get(key)
        return item if item in _HISTORY_ARMS else None

    mode = stored.get("history_mode")
    return TurnUsage(
        trace_id=trace_id,
        started_at=text("started_at"),
        caller=text("caller"),
        account=text("account"),
        visitor=text("visitor"),
        surface=text("surface"),
        prompt_source=text("prompt_source"),
        fetched_specs=specs("fetched_specs"),
        drawn_specs=specs("drawn_specs"),
        turn=number("turn"),
        history=arm("history"),
        history_mode=mode if mode in ("split", "forced") else None,
        history_arm=arm("history_arm"),
        history_assigned_turn=number("history_assigned_turn"),
        history_chain=text("history_chain"),
        carried_tokens=number("carried_tokens"),
    )
