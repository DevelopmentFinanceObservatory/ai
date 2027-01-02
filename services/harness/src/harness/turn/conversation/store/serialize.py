"""Studio store serialisation: the stored state keys and the conversions between `ConversationState` and its rows."""

from __future__ import annotations

import copy
import dataclasses
import json
import logging
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Final, Literal

from common.mcp.refusal import render_validation_errors_without_input
from pydantic import ValidationError

from harness.cards.units.offer import whole_unit_options
from harness.cards.units.price_decisions import merged_decisions, merged_links
from harness.db.jsonb import to_json_param
from harness.settings import StudioHistory
from harness.turn.conversation.approval import ApprovalRecord
from harness.turn.conversation.draft import TurnDraft
from harness.turn.conversation.pending import (
    PendingChoice,
    PendingInterrupt,
    PendingOption,
    PendingQuestion,
)
from harness.turn.conversation.state import ConversationState
from harness.turn.conversation.usage import TurnUsage
from harness.turn.segment import Segment
from harness.wire.cards import CompositionManifest
from harness.wire.frames import STUDIO_FRAME_ADAPTER, ElicitationInput, PlanProposed, StudioFrame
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
ADDED_MEMBERS: dict[str, dict[str, dict[str, frozenset[str]]]] = {
    "added": {
        "plan.proposed": {"decisions": frozenset({"step_ids"})},
        "plan.approved": {"steps": frozenset({"id"}), "choices": frozenset({"step_ids"})},
    },
    "added_kind": {
        "plan.proposed": {"decisions": frozenset({"kind"})},
        "plan.approved": {"choices": frozenset({"kind"})},
    },
}

KEY_TURN_INDEX = "turn_index"
KEY_SEQ = "seq"
KEY_TRACE_ID = "trace_id"
KEY_PENDING = "pending"
KEY_PLAN_VERSION_IDS = "plan_version_ids"
KEY_LATEST_PLAN_VERSION = "latest_plan_version"
KEY_AUTO_ADD = "auto_add"
KEY_CLIENT_FEATURES = "client_features"
KEY_TIMED_OUT_CALLS = "timed_out_calls"
KEY_LICENCE = "licence"
KEY_TITLE = "title"
KEY_TITLE_TURN = "title_turn"
KEY_TITLE_QUESTIONS = "title_questions"
KEY_CARRIED_HISTORY = "carried_history"
KEY_HISTORY_ASSIGNMENT = "history_assignment"
# The conversation's aliases of its converted version 1 datasets, and its stamp of
# conversion (`ConversationState.aliases`, `ConversationState.converted`).
KEY_ALIASES = "aliases"
KEY_CONVERTED = "v2_converted"
KEY_WITHDRAWN = "withdrawn"
# The history arms a stored assignment or turn usage may name.
_HISTORY_ARMS: frozenset[str] = frozenset({"digest", "full"})
KEY_TURN_USER_MESSAGE = "turn_user_message"
KEY_TURN_USER_WORDS = "turn_user_words"
KEY_TURN_FINAL_TEXT = "turn_final_text"
KEY_TURN_COMPONENTS = "turn_components"
KEY_TURN_RECORDED = "turn_recorded"
KEY_TURN_PLANS = "turn_plans"
KEY_TURN_PROJECTION_ASKED = "turn_projection_asked"
KEY_TURN_READINGS = "turn_readings"
KEY_TURN_CHARTED = "turn_charted"
KEY_TURN_SKILLS = "turn_skills"
KEY_TURN_PRICE_DECISIONS = "turn_price_decisions"
KEY_TURN_UNIT_DEFAULTS = "turn_unit_defaults"
KEY_TURN_MONEY_SHOWN = "turn_money_shown"
KEY_TURN_APPLIED_CHOICE = "turn_applied_choice"
KEY_TURN_CARD_CHANGE = "turn_card_change"
KEY_TURN_IDENTITIES = "turn_identities"
KEY_TURN_CURRENCIES = "turn_currencies"
KEY_TURN_CHOICE_BASELINE = "turn_choice_baseline"
KEY_TURN_APPROVED = "turn_approved"
KEY_TURN_USAGE = "turn_usage"
# The keys `serialize_durable` keeps each layer of the turn's approved plans'
# added members under (`_approved_apart`).
_APPROVED_LAYER_KEYS = frozenset(f"{KEY_TURN_APPROVED}_{layer}" for layer in ADDED_MEMBERS)
KEY_COMPOSITION = "composition"
KEY_SEGMENT = "segment"
# Per-item keys: `turns` and `approvals` by their position, `components` and
# `write_tokens` by component id.
TURN_ITEM_PREFIX = "turn:"
COMPONENT_ITEM_PREFIX = "component:"
WRITE_TOKEN_ITEM_PREFIX = "write_token:"
APPROVAL_ITEM_PREFIX = "approval:"
# Every per-item prefix, each of which the store keeps in a table of its own
# (`writes.ITEM_TABLES`).
ITEM_PREFIXES: Final = (
    TURN_ITEM_PREFIX,
    COMPONENT_ITEM_PREFIX,
    WRITE_TOKEN_ITEM_PREFIX,
    APPROVAL_ITEM_PREFIX,
)

NO_BASELINE_VALUE = object()


# The field values `shallow_copy` copies, one level deep.
_CONTAINERS = (dict, list, set)


def assign_changed(
    live: ConversationState, work: ConversationState, base: ConversationState
) -> None:
    """Assign to `live` each field of `work`, a copy taken from it
    (`shallow_copy`), that changed since `base`, the snapshot taken with
    the copy, and to `live.turn` each field of the open turn's draft that
    changed the same way. A container counts as changed when it compares
    unequal, any other value when it is not the same object. A field `live`
    changed meanwhile and `work` did not keeps `live`'s value, so the draft
    is assigned field by field. A `TurnUsage`, which `shallow_copy` copies,
    counts as changed when it compares unequal too. Spec uses add. `live`
    keeps the specs it noted since the copy was taken beside `work`'s, since
    a spec use is noted on the live state while a canvas write works on its
    copy."""
    for into, changed, before_change in ((live, work, base), (live.turn, work.turn, base.turn)):
        for f in dataclasses.fields(changed):
            value = getattr(changed, f.name)
            if isinstance(value, TurnDraft):
                continue
            before = getattr(before_change, f.name)
            if (
                value != before
                if isinstance(value, (*_CONTAINERS, TurnUsage))
                else value is not before
            ):
                if isinstance(value, TurnUsage):
                    value = _with_specs_noted_meanwhile(value, live.turn.usage)
                setattr(into, f.name, value)


def _with_specs_noted_meanwhile(usage: TurnUsage, live: TurnUsage) -> TurnUsage:
    """`usage` with the spec uses `live` holds added to its own, once each,
    and `live`'s chain reset (`keep_chain_reset`), when both are the same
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
    keep_chain_reset(merged, live)
    return merged


def keep_chain_reset(usage: TurnUsage, noted: TurnUsage) -> None:
    """Give `usage` the chain reset `noted`, the same turn's usage, holds
    when `usage` holds none: the reset the turn's orchestrator recorded on
    the live state as it opened (`harness.turn.conversation.store.live.CarriedHistory.reset`),
    which a copy taken or a row stored before it lacks."""
    if (noted.history_chain or "").startswith("reset:") and not (
        usage.history_chain or ""
    ).startswith("reset:"):
        usage.history_chain = noted.history_chain
        usage.carried_tokens = noted.carried_tokens


def shallow_copy(state: ConversationState) -> ConversationState:
    """A copy of `state` whose dict, list and set fields are copies one
    level deep, whose open turn is a draft copied the same way
    (`_draft_copy`), and whose other fields hold the same objects. A change
    that replaces the values it changes, as every canvas change does, and a
    spec use noted on the copy (`ConversationState.note_spec_use`) leave
    `state` itself untouched."""
    return dataclasses.replace(state, **_containers_copied(state), turn=_draft_copy(state.turn))


def _draft_copy(draft: TurnDraft) -> TurnDraft:
    """A copy of `draft` whose containers are copies one level deep, whose
    `usage` is a copy of its own (`TurnUsage.copy`), and whose other fields
    hold the same objects."""
    return dataclasses.replace(draft, **_containers_copied(draft), usage=draft.usage.copy())


def _containers_copied(instance: ConversationState | TurnDraft) -> dict[str, Any]:
    """Each dict, list and set field of `instance`, copied one level deep."""
    return {
        f.name: copy.copy(value)
        for f in dataclasses.fields(instance)
        if isinstance(value := getattr(instance, f.name), _CONTAINERS)
    }


def refold_turn_cards(state: ConversationState, baseline: dict[str, Any]) -> None:
    """Fold `state.turn.components` into the turn's record again, as
    `ConversationState.close_turn` folds them, when this instance recorded
    the turn since its last stored write (`baseline`). A card write whose
    acknowledgement was lost, settled only by the closing write
    (`_resolve_canvas_writes`), adds its turn line after a failure close
    built the record without it."""
    if not state.turn.recorded or baseline.get(KEY_TURN_RECORDED) or not state.turns:
        return
    record = {key: value for key, value in state.turns[-1].items() if key != "cards"}
    if state.turn.components:
        record["cards"] = list(state.turn.components)
    state.turns[-1] = record


def changed_since(full: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    """The subset of `full` that `baseline` either lacks or holds a
    different value for. `save` and `change_canvas` both diff a freshly
    serialised state against a baseline this way."""
    return {
        key: value for key, value in full.items() if baseline.get(key, NO_BASELINE_VALUE) != value
    }


def _json_safe(value: Any) -> Any:
    """`value`, proven JSON-serialisable by round-tripping it through
    `to_json_param`/`json.loads`. Raises on a value the write would refuse."""
    return json.loads(to_json_param(value))


def serialize_segment(segment: Segment) -> dict[str, Any]:
    return {
        "id": segment.id,
        "owner": segment.owner,
        "expires_at": segment.expires_at,
    }


def deserialize_segment(value: Any) -> Segment | None:
    if not value:
        return None
    return Segment(
        id=value["id"],
        owner=value["owner"],
        expires_at=value["expires_at"],
    )


def _serialize_pending(pending: dict[str, PendingInterrupt]) -> dict[str, Any]:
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
            # `ADDED_MEMBERS` too (`_added_apart`). An instance rolled back
            # to a model without them, or whose `UnitOffer` has other members,
            # cannot load a stored card or frame that holds them, and ignores
            # an unknown key of the entry. So the offers sit under keys no
            # release with another `UnitOffer` reads (`_offers_renamed`).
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
    """`frame` with no member `ADDED_MEMBERS` names for its event, and those
    members by layer, then by list and by each item's index there, a layer
    left out when the frame holds none of its members."""
    kept = dict(frame)
    added: _Added = {}
    for layer, events in ADDED_MEMBERS.items():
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
        events = ADDED_MEMBERS.get(layer, {})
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
    """The value each layer of `ADDED_MEMBERS` keeps under `<key>_<layer>`
    in `stored`, by layer, for each layer `stored` holds."""
    return {
        layer: stored[f"{key}_{layer}"] for layer in ADDED_MEMBERS if f"{key}_{layer}" in stored
    }


def _card_apart(card: dict[str, Any] | None) -> dict[str, Any]:
    """A pause's `card` under `"card"` with its units under `"card_unit_offers"`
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
    by its decision's id, under `<key>_unit_offers` when there is one; `_units_back`
    puts them back."""
    if frame is None or not any("unit" in d for d in frame.get("decisions") or ()):
        return {key: frame}
    decisions = frame["decisions"]
    return {
        key: {
            **frame,
            "decisions": [{k: v for k, v in d.items() if k != "unit"} for d in decisions],
        },
        f"{key}_unit_offers": {d["id"]: d["unit"] for d in decisions if "unit" in d},
    }


def _frames_apart(frames: list[dict[str, Any]]) -> dict[str, Any]:
    """`frames` under `"frames"`, each with no decision's `unit`, no unit question's
    offer and no added member, each frame's units taken out, by its index, under
    `"frames_unit_offers"`, its unit questions' offers under `"frames_question_offers"`, and
    each layer of its added members under `"frames_<layer>"`, when there is one (`_units_apart`,
    `_unit_questions_apart`, `_added_apart`)."""
    taken = [_added_apart(frame) for frame in frames]
    asked = [_unit_questions_apart(frame) for frame, _ in taken]
    apart = [_units_apart("frame", frame) for frame, _ in asked]
    units = {
        str(index): one["frame_unit_offers"]
        for index, one in enumerate(apart)
        if "frame_unit_offers" in one
    }
    offers = {str(index): one for index, (_, one) in enumerate(asked) if one}
    added: _Added = {}
    for index, (_, layers) in enumerate(taken):
        for layer, lists in layers.items():
            added.setdefault(layer, {})[str(index)] = lists
    return {
        "frames": [one["frame"] for one in apart],
        **({"frames_unit_offers": units} if units else {}),
        **({"frames_question_offers": offers} if offers else {}),
        **{f"frames_{layer}": by_index for layer, by_index in added.items()},
    }


def _offers_renamed(entry: Mapping[str, Any]) -> dict[str, Any]:
    """A pending `entry` with each unit offer under the key this release writes it
    under. A conversation stored before Studio read `/v2` holds the offers under
    `unit`, `card_units`, `frames_units` and `frames_unit_questions`, each currency's
    base years as its first and last (`_in_spans`). This release writes none of the
    four, so the release that reads them, whose `UnitOffer` refuses `base_years`,
    loads a unit question as the pick stored beside its offer, and a plan card
    without its unit switch."""
    renamed = dict(entry)
    if "card_units" in renamed:
        units = renamed.pop("card_units")
        renamed["card_unit_offers"] = {key: _in_spans(offer) for key, offer in units.items()}
    for before, now in (
        ("frames_units", "frames_unit_offers"),
        ("frames_unit_questions", "frames_question_offers"),
    ):
        if before in renamed:
            renamed[now] = {
                index: {key: _in_spans(offer) for key, offer in offers.items()}
                for index, offers in renamed.pop(before).items()
            }
    if "questions" in renamed:
        renamed["questions"] = [
            {k: v for k, v in question.items() if k != "unit"}
            | {"unit_offer": _in_spans(question["unit"])}
            if question.get("unit")
            else question
            for question in renamed["questions"]
        ]
    return renamed


def _in_spans(offer: Mapping[str, Any]) -> dict[str, Any]:
    """`offer` with each currency's `base_year_min` and `base_year_max` as the one span
    of its `base_years`."""
    currencies = []
    for stored in offer["currencies"]:
        currency = dict(stored)
        first = currency.pop("base_year_min", None)
        last = currency.pop("base_year_max", None)
        if first is not None and last is not None:
            currency["base_years"] = [{"from": first, "to": last}]
        currencies.append(currency)
    return {**offer, "currencies": currencies}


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


def _stored_question(question: PendingQuestion) -> dict[str, Any]:
    """`question` as the conversation row keeps it. A unit question is kept in the
    form a client that renders no unit question is asked it: a `single_select` over
    the offer's whole units, with the offer and `native_input` `unit`, so a loader
    whose models know no unit question reads an ordinary pick, and one that knows
    the fallback answers it as a unit (`harness.studio.answers._native_answer`). `own_input`
    names its own form, which `_loaded_question` restores."""
    stored: dict[str, Any] = {
        "id": question.id,
        "question": question.question,
        "options": dict(question.options),
        "skippable": question.skippable,
        "input": question.input.value,
        **(
            {"unit_offer": question.unit.model_dump(mode="json")}
            if question.unit is not None
            else {}
        ),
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


def _loaded_question(stored: Mapping[str, Any]) -> PendingQuestion:
    """The question `_stored_question` kept, a unit question in its own form again,
    listing its whole units as options, so a page that was sent it as a pick answers
    it (`harness.studio.answers._answer_kinds`)."""
    own = stored.get(_OWN_INPUT) == ElicitationInput.UNIT.value
    return PendingQuestion(
        id=stored["id"],
        question=stored["question"],
        # A unit question keeps its whole units, which a page sent it as a pick answers.
        options=dict(stored["options"]),
        skippable=stored["skippable"],
        # A question kept before inputs were stored is single-select.
        input=ElicitationInput.UNIT
        if own
        else ElicitationInput(stored.get("input", ElicitationInput.SINGLE_SELECT)),
        unit=(UnitOffer.model_validate(stored["unit_offer"]) if stored.get("unit_offer") else None),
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
    their own, since each frame of `frames_unit_offers` takes a `decisions` list
    (`_units_back`), which an elicitation frame refuses."""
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
                    _units_back(entry["card"], entry.get("card_unit_offers")),
                    _layers(entry, "card"),
                ),
                "new_plan": True if entry.get("card_new_plan") else None,
            }
        )
    except ValidationError as exc:
        logger.warning(
            "studio store: a pending plan card cannot be read and is dropped: %s",
            render_validation_errors_without_input(exc, PlanProposed),
        )
        return None


def _loaded_frame(entry: Mapping[str, Any], index: int, stored: Any) -> Any:
    """Frame `index` a pending entry keeps, or `None`, logged, for one this
    release cannot read."""
    try:
        return STUDIO_FRAME_ADAPTER.validate_python(
            _added_back(
                _unit_questions_back(
                    _units_back(stored, (entry.get("frames_unit_offers") or {}).get(str(index))),
                    (entry.get("frames_question_offers") or {}).get(str(index)),
                ),
                {
                    layer: (by_index or {}).get(str(index))
                    for layer, by_index in _layers(entry, "frames").items()
                },
            )
        )
    except ValidationError as exc:
        logger.warning(
            "studio store: pending frame %d cannot be read and is dropped: %s",
            index,
            render_validation_errors_without_input(exc, StudioFrame),
        )
        return None


def _deserialize_entry(entry: dict[str, Any]) -> PendingInterrupt:
    entry = _offers_renamed(entry)
    pending = PendingInterrupt(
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
            choice_id: PendingChoice(
                active=choice["active"],
                options={
                    option_id: PendingOption(label=option["label"], status=option["status"])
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


def _deserialize_pending(data: dict[str, Any]) -> dict[str, PendingInterrupt]:
    return {interrupt_id: _deserialize_entry(entry) for interrupt_id, entry in data.items()}


# Durable fields as `serialize_durable` serialises them, by key.
type Snapshot = dict[str, Any]


def serialize_durable(state: ConversationState) -> Snapshot:
    """Every durable field of `state` as the flat map the tables store,
    proven JSON-safe. Both a save's candidate delta (before diffing against
    a baseline) and the snapshot later saves diff against."""
    data: dict[str, Any] = {entry.key: entry.dump(state) for entry in _DURABLE}
    # The approved plans' added members are stored beside them
    # (`_approved_apart`), as a pause's are.
    approved, approved_added = _approved_apart(state.turn.approved)
    data[KEY_TURN_APPROVED] = approved
    for layer in ADDED_MEMBERS:
        data[f"{KEY_TURN_APPROVED}_{layer}"] = approved_added.get(layer, {})
    for index, turn in enumerate(state.turns):
        data[f"{TURN_ITEM_PREFIX}{index}"] = _turn_record_apart(turn)
    for component_id, component_entry in state.components.items():
        data[f"{COMPONENT_ITEM_PREFIX}{component_id}"] = component_entry
    for component_id, token in state.write_tokens.items():
        data[f"{WRITE_TOKEN_ITEM_PREFIX}{component_id}"] = token
    for index, approval in enumerate(state.approvals):
        data[f"{APPROVAL_ITEM_PREFIX}{index}"] = approval.model_dump(mode="json")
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


def apply_delta(state: ConversationState, delta: dict[str, Any]) -> None:
    """Merge `delta` (a subset of `serialize_durable`'s keys) onto `state`
    in place. A key this release does not know (one a later release wrote
    into `turn_state`) is logged and ignored."""
    turn_before = state.turn_index
    for key, value in delta.items():
        if (entry := _DURABLE_BY_KEY.get(key)) is not None:
            if entry.load is not None:
                entry.load(state, value)
        elif key == KEY_COMPOSITION:
            state.composition = (
                CompositionManifest.model_validate(value) if value is not None else None
            )
        elif key == KEY_TURN_APPROVED or key in _APPROVED_LAYER_KEYS:
            pass  # after the loop, together
        elif key.startswith(TURN_ITEM_PREFIX):
            _set_list_item(
                state.turns, int(key.removeprefix(TURN_ITEM_PREFIX)), _turn_record_back(value)
            )
        elif key.startswith(COMPONENT_ITEM_PREFIX):
            state.components[key.removeprefix(COMPONENT_ITEM_PREFIX)] = value
        elif key.startswith(WRITE_TOKEN_ITEM_PREFIX):
            state.write_tokens[key.removeprefix(WRITE_TOKEN_ITEM_PREFIX)] = value
        elif key.startswith(APPROVAL_ITEM_PREFIX):
            index = int(key.removeprefix(APPROVAL_ITEM_PREFIX))
            _set_list_item(state.approvals, index, ApprovalRecord.model_validate(value))
        else:
            logger.warning("studio store: ignoring unknown turn state key %r", key)
    if KEY_TURN_APPROVED in delta or not _APPROVED_LAYER_KEYS.isdisjoint(delta):
        # A delta carries any of these keys alone when only it changed, so the
        # others are read from the plans `state` holds.
        approved, added = _approved_apart(state.turn.approved)
        state.turn.approved = _approved_back(
            list(delta.get(KEY_TURN_APPROVED, approved) or ()),
            {**added, **_layers(delta, KEY_TURN_APPROVED)},
        )
    if KEY_TURN_CARD_CHANGE in delta:
        state.turn.card_change = _card_change_back(
            delta[KEY_TURN_CARD_CHANGE], turn_index=state.turn_index
        )
    elif state.turn_index != turn_before:
        # A release that does not know the mark moved the turn on and left
        # the stored mark as it was, so the mark held here is an earlier
        # turn's.
        state.turn.card_change = None
    if KEY_TURN_IDENTITIES in delta:
        state.turn.identities = _identities_back(
            delta[KEY_TURN_IDENTITIES], turn_index=state.turn_index
        )
    elif state.turn_index != turn_before:
        state.turn.identities = {}
    if KEY_TURN_CURRENCIES in delta:
        state.turn.currencies = _currencies_back(
            delta[KEY_TURN_CURRENCIES], turn_index=state.turn_index
        )
    elif state.turn_index != turn_before:
        state.turn.currencies = {}
    if KEY_TURN_USAGE in delta:
        state.turn.usage = turn_usage(delta[KEY_TURN_USAGE], trace_id=state.trace_id)
    elif state.turn.usage.trace_id != (state.trace_id or None):
        # A row written before turns kept a usage, or a delta that moved the
        # trace id alone, leaves the turn an empty usage of its own, which
        # `take_identity` and `note_spec_use` can fill and a save keeps.
        state.turn.usage = TurnUsage(trace_id=state.trace_id or None)


def _card_change_stamped(state: ConversationState) -> dict[str, Any] | None:
    """The stored form of the open turn's card change mark: `{"turn_index", "mark"}`,
    the mark stamped with the turn it belongs to, or `None` for
    none."""
    if not state.turn.card_change:
        return None
    return {"turn_index": state.turn_index, "mark": state.turn.card_change}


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
    """The stored form of the open turn's `turn_identities`: `{"turn_index", "identities"}`,
    stamped with the turn they belong to as the card change
    mark is (`_card_change_stamped`), or `None` for none."""
    if not state.turn.identities:
        return None
    return {"turn_index": state.turn_index, "identities": state.turn.identities}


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


def _currencies_stamped(state: ConversationState) -> dict[str, Any] | None:
    """The stored form of the open turn's `turn.currencies`: `{"turn_index",
    "currencies"}`, stamped with the turn they belong to as its identities are
    (`_identities_stamped`), or `None` for none."""
    if not state.turn.currencies:
        return None
    return {"turn_index": state.turn_index, "currencies": state.turn.currencies}


def _currencies_back(value: Any, *, turn_index: int) -> dict[str, list[Any]]:
    """The route 7 currencies a stored `turn_currencies` holds for turn `turn_index`,
    none for one stamped for another turn or an unstamped one (`_identities_back`). Each
    list is whole as stored: `harness.plan.search.dataset_definition.held_currency_map`
    decides whether it reads."""
    if not isinstance(value, dict) or value.get("turn_index") != turn_index:
        return {}
    held = value.get("currencies")
    if not isinstance(held, dict):
        return {}
    return {str(k): list(v) for k, v in held.items() if isinstance(v, list)}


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


def turn_usage(value: Any, *, trace_id: str | None) -> TurnUsage:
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
        stop=text("stop"),
        fallback=text("fallback"),
    )


# Where the `conversations` row holds a durable key: in the `turn_state`
# jsonb column, in `seq_next`, or in the three lease columns.
type StoredIn = Literal["turn_state", "seq_next", "lease"]


@dataclasses.dataclass(frozen=True, slots=True)
class _Durable:
    """One durable field of `ConversationState` as `serialize_durable` stores
    it under `key`: `name` is the field (`turn.<field>` for one of the open
    turn's, `TurnDraft`), `dump` reads its stored form from the state, and
    `load` sets the field from a stored value. `load` is `None` for a field
    `apply_delta` settles after its loop. `stored_in` is the place in the
    `conversations` row the store writes `key` to (`StoredIn`)."""

    key: str
    name: str
    dump: Callable[[ConversationState], Any]
    load: Callable[[ConversationState, Any], None] | None
    stored_in: StoredIn = "turn_state"


def _same(value: Any) -> Any:
    return value


def _field(
    key: str,
    name: str,
    *,
    dump: Callable[[Any], Any] = _same,
    load: Callable[[Any], Any] = _same,
    stored_in: StoredIn = "turn_state",
) -> _Durable:
    """The entry of the field `name`, stored under `key` in `stored_in`:
    `dump` turns the field's value into its stored form, and `load` a stored
    value into the field's."""
    return _Durable(
        key,
        name,
        dump=lambda state: dump(getattr(state, name)),
        load=lambda state, value: setattr(state, name, load(value)),
        stored_in=stored_in,
    )


def _draft_field(
    key: str,
    name: str,
    *,
    dump: Callable[[Any], Any] = _same,
    load: Callable[[Any], Any] = _same,
) -> _Durable:
    """The entry of the open turn's field `name` (`TurnDraft`), stored under
    `key`, with `dump` and `load` as `_field` takes them."""
    return _Durable(
        key,
        f"turn.{name}",
        dump=lambda state: dump(getattr(state.turn, name)),
        load=lambda state, value: setattr(state.turn, name, load(value)),
    )


# The durable fields `serialize_durable` stores and `apply_delta` loads, by
# key, in the order the snapshot holds them. The turn's approved plans
# (`_approved_apart`), `composition` (a column of its own, which no snapshot
# holds) and the per-item keys are outside the table.
_DURABLE: tuple[_Durable, ...] = (
    _field(KEY_TURN_INDEX, "turn_index"),
    _field(KEY_SEQ, "seq", stored_in="seq_next"),
    _field(KEY_TRACE_ID, "trace_id"),
    _field(KEY_PENDING, "pending", dump=_serialize_pending, load=_deserialize_pending),
    # A JSON object's keys are always strings. `plan_version_ids`' int keys
    # are recovered on load.
    _field(
        KEY_PLAN_VERSION_IDS,
        "plan_version_ids",
        dump=lambda ids: {str(version): value for version, value in ids.items()},
        load=lambda value: {int(version): v for version, v in value.items()},
    ),
    _field(KEY_LATEST_PLAN_VERSION, "latest_plan_version"),
    _field(
        KEY_SEGMENT,
        "segment",
        dump=lambda segment: serialize_segment(segment) if segment is not None else None,
        load=deserialize_segment,
        stored_in="lease",
    ),
    _field(KEY_AUTO_ADD, "auto_add"),
    _field(
        KEY_CLIENT_FEATURES,
        "client_features",
        dump=sorted,
        load=lambda value: declared_features(list(value or ())),
    ),
    _field(KEY_TIMED_OUT_CALLS, "timed_out_calls", dump=sorted, load=set),
    _field(KEY_LICENCE, "licence", load=lambda value: dict(value) if value else None),
    _field(KEY_TITLE, "title"),
    _field(KEY_TITLE_TURN, "title_turn"),
    _field(KEY_TITLE_QUESTIONS, "title_questions", load=list),
    _field(
        KEY_CARRIED_HISTORY, "carried_history", load=lambda value: dict(value) if value else None
    ),
    _field(KEY_HISTORY_ASSIGNMENT, "history_assignment", load=_history_assignment),
    _field(
        KEY_ALIASES,
        "aliases",
        load=lambda value: {str(k): str(v) for k, v in (value or {}).items()},
    ),
    _field(KEY_CONVERTED, "converted", load=lambda value: value is True),
    _field(KEY_WITHDRAWN, "withdrawn", load=lambda value: dict(value or {})),
    _draft_field(KEY_TURN_USER_MESSAGE, "user_message"),
    _draft_field(KEY_TURN_USER_WORDS, "user_words"),
    _draft_field(KEY_TURN_FINAL_TEXT, "final_text"),
    _draft_field(KEY_TURN_COMPONENTS, "components", load=list),
    _draft_field(KEY_TURN_RECORDED, "recorded"),
    _draft_field(KEY_TURN_PLANS, "plans", load=list),
    _draft_field(KEY_TURN_PROJECTION_ASKED, "projection_asked", load=lambda value: value is True),
    _draft_field(KEY_TURN_READINGS, "readings", load=list),
    _draft_field(KEY_TURN_CHARTED, "charted", load=lambda value: list(value or ())),
    _draft_field(KEY_TURN_SKILLS, "skills", load=lambda value: dict(value or {})),
    _draft_field(
        KEY_TURN_PRICE_DECISIONS,
        "price_decisions",
        load=lambda value: merged_decisions(value or {}),
    ),
    _draft_field(
        KEY_TURN_UNIT_DEFAULTS, "unit_defaults", load=lambda value: merged_links(value or {})
    ),
    _draft_field(KEY_TURN_MONEY_SHOWN, "money_shown", load=lambda value: list(value or ())),
    _draft_field(
        KEY_TURN_APPLIED_CHOICE,
        "applied_choice",
        load=lambda value: dict(value) if value else None,
    ),
    # Loaded after the loop, against the turn index the delta leaves.
    _Durable(KEY_TURN_CARD_CHANGE, "turn.card_change", dump=_card_change_stamped, load=None),
    _Durable(KEY_TURN_IDENTITIES, "turn.identities", dump=_identities_stamped, load=None),
    _Durable(KEY_TURN_CURRENCIES, "turn.currencies", dump=_currencies_stamped, load=None),
    _draft_field(KEY_TURN_CHOICE_BASELINE, "choice_baseline", load=lambda value: dict(value or {})),
    # Loaded after the loop, once `trace_id` holds its value from the delta.
    _Durable(
        KEY_TURN_USAGE,
        "turn.usage",
        dump=lambda state: dataclasses.asdict(state.turn.usage),
        load=None,
    ),
)
_DURABLE_BY_KEY: dict[str, _Durable] = {entry.key: entry for entry in _DURABLE}


def stored_in() -> dict[str, StoredIn]:
    """Every key `serialize_durable` stores outside the per-item prefixes, with
    the place in the `conversations` row that holds it: each `_DURABLE`
    entry's `stored_in`, and `turn_state` for the turn's approved plans and
    their layer keys."""
    return {
        **{entry.key: entry.stored_in for entry in _DURABLE},
        KEY_TURN_APPROVED: "turn_state",
        **dict.fromkeys(sorted(_APPROVED_LAYER_KEYS), "turn_state"),
    }


def _clashing_keys() -> list[str]:
    """The keys `_DURABLE` holds more than once, and those it holds that
    `serialize_durable` or the row also uses apart from it: the approved
    plans' keys, `composition` and a key under a per-item prefix. Either
    makes one stored key carry two fields."""
    keys = [entry.key for entry in _DURABLE]
    apart = {KEY_TURN_APPROVED, KEY_COMPOSITION, *_APPROVED_LAYER_KEYS}
    return sorted(
        {key for key in keys if keys.count(key) > 1}
        | {key for key in keys if key in apart or key.startswith(ITEM_PREFIXES)}
    )


# Checked at import, so a table that stores two fields under one key stops
# every start and every test.
if _clashing := _clashing_keys():
    raise RuntimeError(f"durable keys stored for more than one field: {_clashing}")

# The fields `serialize_durable` stores outside `_DURABLE`: the turn's
# approved plans (`KEY_TURN_APPROVED` and its layer keys), `composition` (a
# column of its own) and the four per-item fields (`TURN_ITEM_PREFIX` and the
# other prefixes), named as `_Durable.name` names a field.
STORED_APART: Final = frozenset(
    {"turn.approved", "composition", "turns", "components", "write_tokens", "approvals"}
)


def stored_fields() -> frozenset[str]:
    """Every field of `ConversationState` the store keeps, named as
    `_Durable.name` names one."""
    return frozenset(entry.name for entry in _DURABLE) | STORED_APART
