"""The open turn's record-in-progress, which `ConversationState.close_turn` folds into the turn's
record. The store keeps every field but those `PROCESS_LOCAL` names.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Final

from harness.turn.conversation.usage import TurnUsage

# The fields storage skips and a reload keeps from the live state. The open turn's `turn_specs` rows
# have `specs`, and its cursor has `planned_specs`.
PROCESS_LOCAL: Final = frozenset({"specs", "planned_specs", "carried", "removal_unreported"})


@dataclass
class TurnDraft:
    # `user_message` is the history record's text, switches on a plan card included. `user_words` is
    # the user's words alone, which the turn's searches send to Search.
    user_message: str = ""
    user_words: str = ""
    final_text: str = ""
    components: list[dict[str, Any]] = field(default_factory=list)
    # Each is the whole value the graph last wrote, as JSON.
    plans: list[dict[str, Any]] = field(default_factory=list)
    # Whether this turn's words asked about projections, whatever the conversation's licence has.
    projection_asked: bool = False
    readings: list[dict[str, Any]] = field(default_factory=list)
    # The charts asked for on fetched frames and the earlier cards read back, for the turn's closing
    # lines.
    charted: list[dict[str, Any]] = field(default_factory=list)
    # By skill id. `close_turn` keeps those its readings name.
    skills: dict[str, str] = field(default_factory=dict)
    specs: dict[str, Any] = field(default_factory=dict)
    # The spec ids the planner's briefs name and its programs read. `close_turn` keeps their blocks.
    planned_specs: tuple[str, ...] = ()
    # This turn's lasting decisions on prices by part spec_id, and the links of each series that
    # served a part by default, as `{"part", "unit", "facets"}`.
    price_decisions: dict[str, dict[str, Any]] = field(default_factory=dict)
    unit_defaults: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    # Each unit of money the turn showed, oldest first.
    money_shown: list[dict[str, Any]] = field(default_factory=list)
    # The identity of each retrieval a card change drew, by the spec_id it is served under. It is
    # written with the card, so a turn cut before Search reads it again keeps it.
    identities: dict[str, dict[str, Any]] = field(default_factory=dict)
    # Route 7's `axis=currency` items by dataset id, kept so the conversation reads route 7 for each
    # dataset once.
    currencies: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    # The chip the turn was asked to apply, `{"choice_id", "option_id"}`, with `from_option_id` and
    # `spec_id` once the graph applied it.
    applied_choice: dict[str, Any] | None = None
    # The card a card change named and what it changes, `{"component_id", "kind", "role"?}`.
    card_change: dict[str, Any] | None = None
    # The label each scope choice had before the user first switched it this turn, by choice id,
    # which `plan.approved` names as `changed_from`.
    choice_baseline: dict[str, str] = field(default_factory=dict)
    # Each `plan.approved` frame of the turn, one per plan revision, so the state read can give them
    # to a page that never read the frame.
    approved: list[dict[str, Any]] = field(default_factory=list)
    # The turn's orchestrator conversation, set once the write that closed the turn committed. Not
    # durable. Each segment starts with none, so a turn carries only what its orchestrator closed on
    # in this process.
    carried: dict[str, Any] | None = None
    recorded: bool = False
    usage: TurnUsage = field(default_factory=TurnUsage)
    # Whether a `remove_cards` changed the canvas since the stream last reported one. Not durable.
    removal_unreported: bool = field(default=False, repr=False, compare=False)
