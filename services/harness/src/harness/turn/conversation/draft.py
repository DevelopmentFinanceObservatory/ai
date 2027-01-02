"""`TurnDraft`: the open turn's record-in-progress, held as `ConversationState.turn`.

`ConversationState.begin_turn` replaces the draft with a fresh one, and
`ConversationState.close_turn` folds it into the turn's record. The store keeps every
field but those `PROCESS_LOCAL` names (`harness.turn.conversation.store.serialize`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Final

from harness.turn.conversation.usage import TurnUsage

# The draft fields `serialize_durable` and `apply_delta` skip and a reload keeps
# from the live state (`harness.turn.conversation.store.store`): the turn's spec
# blocks (`specs`, held by the open turn's `turn_specs` rows,
# `harness.turn.store.TurnStore.specs`), the series it plans with
# (`planned_specs`, held by the turn's cursor), the conversation the open turn's
# orchestrator closed on (`carried`), and the removal flag.
PROCESS_LOCAL: Final = frozenset({"specs", "planned_specs", "carried", "removal_unreported"})


@dataclass
class TurnDraft:
    """The current turn's record-in-progress."""

    # `user_message` is the history record's text: the message, each
    # amendment and answer, and each switch on a plan card
    # (`ConversationState.add_to_turn`). `user_words` holds the user's own
    # words alone, the switches left out, and is what the turn's searches send
    # Search as `user_message`. The turn's record keeps `user_words` under the same name.
    user_message: str = ""
    user_words: str = ""
    final_text: str = ""
    components: list[dict[str, Any]] = field(default_factory=list)
    # The turn's plan records and search readings as JSON, and the spec
    # blocks its searches returned by spec_id, each the whole value the
    # graph last wrote (`harness.turn.slots.keys.ORCHESTRATOR_PLAN_RECORDS_KEY`,
    # `ORCHESTRATOR_SEARCHES_KEY`, `ORCHESTRATOR_SPECS_KEY`), set by
    # `harness.turn.conversation.store.writes.keep_turn_records` as events stream. `specs` is process-local: the
    # open turn's `turn_specs` rows hold the blocks
    # (`harness.turn.store.TurnStore.specs`), so storage keeps only the
    # blocks `ConversationState.close_turn` keeps.
    plans: list[dict[str, Any]] = field(default_factory=list)
    # Whether the turn's own words asked about projections, as the read of
    # them at the turn's opening found (`harness.pipeline.stated_scope`), whatever
    # the conversation's licence carries; read only by the turn's closing
    # line (`harness.cards.records.text.held_back_line`).
    projection_asked: bool = False
    readings: list[dict[str, Any]] = field(default_factory=list)
    # The charts the turn asked for on fetched frames and the cards of earlier calls it
    # read back (`harness.turn.slots.keys.ORCHESTRATOR_CHARTED_KEY`), read only by the
    # turn's closing lines (`harness.studio.translate.closing`).
    charted: list[dict[str, Any]] = field(default_factory=list)
    # The description of each skill the turn's searches named, by skill id
    # (`harness.turn.slots.keys.ORCHESTRATOR_SKILL_DESCRIPTIONS_KEY`).
    # `ConversationState.close_turn` keeps those its readings name under `skills`.
    skills: dict[str, str] = field(default_factory=dict)
    specs: dict[str, Any] = field(default_factory=dict)
    # The spec ids the planner's briefs name and its programs read this turn
    # (`harness.plan.state.plan_slots.PLANNED_SPECS_SLOT`).
    # `ConversationState.close_turn` keeps their blocks.
    planned_specs: tuple[str, ...] = ()
    # This turn's lasting decisions on prices, part spec_id -> decision
    # (`harness.cards.units.price_decisions`,
    # `harness.turn.slots.keys.ORCHESTRATOR_PRICE_DECISIONS_KEY`), and the links of each series a
    # `fetch` or a card change served a part through by default,
    # `{"part", "unit", "facets"}` (`ORCHESTRATOR_UNIT_DEFAULTS_KEY`).
    # `ConversationState.close_turn` keeps them with the turn's record as
    # `price_decisions` and `unit_defaults`, which a later turn reads in its
    # prior ledger (`ConversationState.prior_ledger_state`).
    price_decisions: dict[str, dict[str, Any]] = field(default_factory=dict)
    unit_defaults: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    # Each unit of money the turn showed, oldest first
    # (`harness.turn.slots.keys.ORCHESTRATOR_MONEY_SHOWN_KEY`), kept with the turn's record as
    # `money_shown` for the prior ledger.
    money_shown: list[dict[str, Any]] = field(default_factory=list)
    # The `RecordedIdentity` JSON of each retrieval a card change drew, by the
    # spec_id it is served under, as the written card's lineage states it
    # (`harness.studio.edit.change.change_events`). Written with the card, so a turn
    # cut before Search reads it again keeps it. `ConversationState.close_turn`
    # keeps each one that resolves under `identities`, and the block of each
    # one Search read again (`specs`).
    identities: dict[str, dict[str, Any]] = field(default_factory=dict)
    # The currencies dfo-apis converts each dataset the turn read route 7 for to, route
    # 7's `axis=currency` items as JSON by dataset id
    # (`harness.turn.slots.keys.ORCHESTRATOR_CURRENCIES_KEY`), set by `keep_turn_records`.
    # `ConversationState.close_turn` keeps them with the turn's record as `currencies`,
    # which a later turn reads in its prior ledger, so the conversation holds one copy
    # of each dataset's currencies and reads route 7 for it once.
    currencies: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    # The chip the turn was asked to apply, `{"choice_id", "option_id"}`, set
    # by `harness.studio.routes.turn`; once the graph's `seed` node applied it, as that
    # node wrote it, with `from_option_id` and `spec_id`
    # (`harness.turn.slots.keys.ORCHESTRATOR_APPLIED_KEY`). `ConversationState.close_turn`
    # keeps it with the turn's record as `applied_choice`.
    applied_choice: dict[str, Any] | None = None
    # The card a card change (`apply_unit`, `apply_change`) named and what it
    # changes, `{"component_id", "kind", "role"?}` as `harness.wire.frames.CardChangeMark`
    # states it, set by `harness.studio.routes.turn`; `ConversationState.close_turn`
    # keeps it with the turn's record as `card_change`.
    card_change: dict[str, Any] | None = None
    # The option label each scope choice of the turn's plan held on the card
    # the user first switched it from, by the row's choice id, kept from the
    # first switch of the turn on (`/interrupt`). `plan.approved` names it
    # as `changed_from` for a choice that holds another label.
    choice_baseline: dict[str, str] = field(default_factory=dict)
    # Each `plan.approved` frame the turn sent or a resume restored, one per
    # plan revision, as JSON, in the order they were first recorded
    # (`ConversationState.record_approved`). `ConversationState.close_turn`
    # keeps them with the turn's record as `approved`, and the state read
    # hands them to a page that never read the frame.
    approved: list[dict[str, Any]] = field(default_factory=list)
    # The turn's orchestrator conversation once its run closed on the reply
    # (`harness.graph.nodes.orchestrate.carried_record`), set by the Studio
    # translator from the `answered` edge's output once the write that closed
    # the turn committed, and taken by `ConversationState.close_turn`. Not
    # durable, and no cursor holds it. Each segment starts with none, so a
    # turn carries only what its own orchestrator closed on in this process.
    carried: dict[str, Any] | None = None
    recorded: bool = False
    # Who asked the current turn and the specs it used; set by
    # `ConversationState.begin_turn`.
    usage: TurnUsage = field(default_factory=TurnUsage)
    # Whether a `remove_cards` of this turn changed the canvas since the
    # stream last reported one (`ConversationState.take_unreported_removal`).
    # Not durable.
    removal_unreported: bool = field(default=False, repr=False, compare=False)
