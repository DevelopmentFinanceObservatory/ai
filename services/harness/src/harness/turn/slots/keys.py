"""The turn's state contract.

The keys and statuses the turn's nodes and the orchestrator's tools
(`harness.tools`) read and write, each with its slot
(`harness.plan.state.slot.Slot`). The inputs a turn opens with
(`TurnInput`) and the answers to the agent's question (`resume_answers`) are
in `harness.turn.slots.asks`, the pending action (`pending_action`) and the
tools' budgets (`BUDGETS`) in `harness.turn.slots.budgets`, and the stored
plan (`readable_plan`) in `harness.turn.slots.searches`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Final, Required, TypedDict

from harness.plan.state.slot import Slot, tuple_of, view_of, view_of_dict
from harness.turn.events import ORCHESTRATOR_LEFT_ASKS_KEY
from harness.turn.store import SPECS_KEY, WAITING_HISTORY_KEY

# The kind of the pause the `approve` node puts the plan card to the user
# under, read by `harness.studio.translate.translator` to tell the plan card from a
# question.
APPROVE_PAUSE: Final = "approve"


class FrameEntry(TypedDict, total=False):
    """A frame's entry under `ORCHESTRATOR_FRAMES_KEY`, as
    `harness.turn.slots.frames.register_frames` writes it: the frame ref it is
    described and drawn by, and what the registration and later reads kept
    with it."""

    ref: Required[dict[str, Any]]
    view: dict[str, Any]
    store_ref: dict[str, Any]
    fetch_args: dict[str, Any]
    part: str
    whole: str
    left_out: str
    change_of: str
    plan_step: str
    plan_revision: str
    latest_years: int
    years_asked: bool
    held_values: dict[str, str]
    member_cells: dict[str, dict[str, str]]


# The orchestrator's turn state, written by its tools
# (`harness.tools.build`) and read by the turn's nodes.
ORCHESTRATOR_FRAMES_KEY = "orchestrator:frames"  # frame id -> {"ref", "view", "store_ref"}
# A write takes any entries: `forget_plan_steps` writes entries it filtered.
ORCHESTRATOR_FRAMES_SLOT: Final[Slot[Mapping[str, FrameEntry], Mapping[str, Mapping[str, Any]]]] = (
    Slot(ORCHESTRATOR_FRAMES_KEY, load=view_of)
)
# The members of a frame's entry naming the plan step whose result it was
# registered as: the step's id and the revision of the plan it ran in
# (`harness.plan.model.plan.plan_revision`), read together by `frame_plan_ref`.
FRAME_PLAN_STEP = "plan_step"
FRAME_PLAN_REVISION = "plan_revision"
PLAN_MEMBERS: Final = frozenset({FRAME_PLAN_STEP, FRAME_PLAN_REVISION})
# spec_id -> its search spec block, kept by the turn store as rows of their own.
ORCHESTRATOR_SPECS_KEY = SPECS_KEY
ORCHESTRATOR_SPECS_SLOT: Final[Slot[Mapping[str, Any]]] = Slot(ORCHESTRATOR_SPECS_KEY, load=view_of)
# The action the agent's `plan` or `ask_user` call recorded, which the
# `orchestrate` node takes once the run hands off (`pending_action`).
ORCHESTRATOR_PENDING_KEY = "orchestrator:pending"
ORCHESTRATOR_PENDING_SLOT: Final[Slot[Mapping[str, Any] | None]] = Slot(ORCHESTRATOR_PENDING_KEY)
ORCHESTRATOR_CALLS_KEY = "orchestrator:calls"  # tool name -> calls this turn
ORCHESTRATOR_CALLS_SLOT: Final[Slot[Mapping[str, int]]] = Slot(
    ORCHESTRATOR_CALLS_KEY, load=view_of_dict
)
ORCHESTRATOR_BRIEF_KEY = "orchestrator:brief"  # the question the planner drafts for
ORCHESTRATOR_BRIEF_SLOT: Final[Slot[str | None, str]] = Slot(ORCHESTRATOR_BRIEF_KEY)
# Every search part this turn read, oldest first, as `SearchReading` JSON
# (`harness.cards.records.plan`), failed parts included; `fetch` adds its outcome
# to the readings of its spec_id.
ORCHESTRATOR_SEARCHES_KEY = "orchestrator:searches"
ORCHESTRATOR_SEARCHES_SLOT: Final[Slot[tuple[Any, ...], Sequence[Any]]] = Slot(
    ORCHESTRATOR_SEARCHES_KEY, load=tuple_of
)
# The spec_ids of every menu that was the user's choice (`SearchReading.users_choice`) when
# `ask_user` last put a question to them this turn, which `fetch` then reads.
ORCHESTRATOR_ASKED_MENUS_KEY = "orchestrator:asked_menus"
ORCHESTRATOR_ASKED_MENUS_SLOT: Final[Slot[tuple[str, ...], Sequence[str]]] = Slot(
    ORCHESTRATOR_ASKED_MENUS_KEY, load=tuple_of
)
# Each chart this turn asked `make_charts` for on a fetched frame, and each card of an
# earlier call it read back, once each: `{"component_id", "reads"}`, the card read back,
# else None, and the spec_id its frame was fetched by, none for a plan's frame.
# `harness.turn.conversation.store.writes.keep_turn_records` keeps them as `turn.charted`.
ORCHESTRATOR_CHARTED_KEY = "orchestrator:charted"
ORCHESTRATOR_CHARTED_SLOT: Final[Slot[tuple[Any, ...], Sequence[Any]]] = Slot(
    ORCHESTRATOR_CHARTED_KEY, load=tuple_of
)
# Every plan this turn ran, oldest first, as `PlanRecord` JSON, written by
# `plan_done`; `harness.turn.conversation.store.writes.keep_turn_records` keeps it with the turn's record.
ORCHESTRATOR_PLAN_RECORDS_KEY = "orchestrator:plan_records"
ORCHESTRATOR_PLAN_RECORDS_SLOT: Final[Slot[tuple[Any, ...], Sequence[Any]]] = Slot(
    ORCHESTRATOR_PLAN_RECORDS_KEY, load=tuple_of
)
# spec_id -> the warnings of the search part that returned it, as `search`
# stores its block under `ORCHESTRATOR_SPECS_KEY`.
ORCHESTRATOR_SPEC_WARNINGS_KEY = "orchestrator:spec_warnings"
ORCHESTRATOR_SPEC_WARNINGS_SLOT: Final[Slot[Mapping[str, Any]]] = Slot(
    ORCHESTRATOR_SPEC_WARNINGS_KEY, load=view_of_dict
)
# skill id -> its description, as the search envelope that named it states it,
# for each skill a search this turn named (`store_search`). The planner's brief
# lists each skill its readings name with this description
# (`harness.agents.planner.prompt.brief`).
ORCHESTRATOR_SKILL_DESCRIPTIONS_KEY = "orchestrator:skill_descriptions"
ORCHESTRATOR_SKILL_DESCRIPTIONS_SLOT: Final[Slot[Mapping[str, str]]] = Slot(
    ORCHESTRATOR_SKILL_DESCRIPTIONS_KEY, load=view_of_dict
)
# The spec_ids whose unit the user settled this turn: each part a unit
# question covered and the count picked beside it, whether Search served,
# re-read or refused the chosen unit, and each spec_id it re-read them as.
# Their prices are closed (`unit_settled`, `settle_unit`).
ORCHESTRATOR_UNIT_SETTLED_KEY = "orchestrator:unit_settled"
ORCHESTRATOR_UNIT_SETTLED_SLOT: Final[Slot[tuple[Any, ...], Sequence[Any]]] = Slot(
    ORCHESTRATOR_UNIT_SETTLED_KEY, load=tuple_of
)
# The spec_ids the `ask` node re-read each part in, by the part a unit question
# covered (`unit_reads`, `record_unit_read`), so the prices the user chose
# reach the re-read series (`harness.agents.planner.call.prices_chosen`).
ORCHESTRATOR_UNIT_READ_KEY = "orchestrator:unit_read"
ORCHESTRATOR_UNIT_READ_SLOT: Final[Slot[Mapping[str, Any]]] = Slot(
    ORCHESTRATOR_UNIT_READ_KEY, load=view_of
)
# Each part a unit question covered -> the series the agent fetches for it,
# the unit that series is served in after the answer, the question's lead
# part and the unit it chose, as `ServedUnit` JSON (`units_served`,
# `record_unit_served`): the chosen unit when Search serves or re-reads it,
# the served unit when Search refuses the re-read. Written once, by the `ask`
# node: admission holds the part to that unit in the plan that first states
# it (`harness.agents.planner.call.prices_chosen`), and the plan holds it from then on
# (`harness.agents.planner.submit.held._user_prices`).
ORCHESTRATOR_UNIT_SERVED_KEY = "orchestrator:unit_served"
ORCHESTRATOR_UNIT_SERVED_SLOT: Final[Slot[Mapping[str, Any]]] = Slot(
    ORCHESTRATOR_UNIT_SERVED_KEY, load=view_of
)
# Each part a unit question put on a unit row that the plan does not read
# -> the series Search read it as in the unit a switch of the row picked,
# and that unit, as `ServedUnit` JSON (`units_reread`, `record_units_reread`).
# Written only by a unit row's switch (`harness.graph.nodes.switch`), for those
# parts alone, and read only for them (`harness.agents.planner.submit.held._user_prices`):
# a part a later plan adds is pinned in the row's unit to that series.
ORCHESTRATOR_UNIT_REREAD_KEY = "orchestrator:unit_reread"
ORCHESTRATOR_UNIT_REREAD_SLOT: Final[Slot[Mapping[str, Any]]] = Slot(
    ORCHESTRATOR_UNIT_REREAD_KEY, load=view_of
)
# The decision on each part's prices this turn, part identity
# (`harness.cards.units.price_decisions.part_identity`) -> a decision
# (`harness.cards.units.price_decisions.decided`): the one record of the unit a part is
# served in, read on every path that reads a part's data
# (`harness.turn.price_gate.serve_part`). A part's first read writes `default` or
# `default_refused` once (`decide_price`); a plan that reads a `default_refused` part in
# another unit writes `default` (`keep_price_decision`); a user's pick of prices writes
# `user` for the parts it covered, replacing any other (`user_prices`). The `default` and `user`
# decisions are kept with the turn (`harness.turn.conversation.store.writes.keep_turn_records`)
# and reach later turns as the prior ledger's `price_decisions`.
ORCHESTRATOR_PRICE_DECISIONS_KEY = "orchestrator:price_decisions"
ORCHESTRATOR_PRICE_DECISIONS_SLOT: Final[Slot[Mapping[str, Any]]] = Slot(
    ORCHESTRATOR_PRICE_DECISIONS_KEY, load=view_of
)
# The series a `fetch` or a card change served a part through in constant
# prices by default this turn -> its links, `{"part", "unit", "facets"}`
# (`harness.cards.units.series.Served.link`, `record_unit_default`): a
# later fetch of the part over those facets, this turn or a later one, is
# served through the series with no resolve, and a card change on the
# series reads its part and facets. Add-only, the earlier turns' as the
# prior ledger's `unit_defaults`.
ORCHESTRATOR_UNIT_DEFAULTS_KEY = "orchestrator:unit_defaults"
ORCHESTRATOR_UNIT_DEFAULTS_SLOT: Final[Slot[Mapping[str, Any]]] = Slot(
    ORCHESTRATOR_UNIT_DEFAULTS_KEY, load=view_of
)
# Each unit of money this turn's fetches, plans and card changes showed, as
# `harness.turn.slots.units.ShownMoney` JSON, oldest first (`show_money`). The unit of
# amounts that only a ratio or a share reads stands in while the turn shows no money. The turn keeps them, and a later turn reads the newest turn's
# that has any as the prior ledger's `money_shown`.
ORCHESTRATOR_MONEY_SHOWN_KEY = "orchestrator:money_shown"
ORCHESTRATOR_MONEY_SHOWN_SLOT: Final[Slot[tuple[Any, ...], Sequence[Any]]] = Slot(
    ORCHESTRATOR_MONEY_SHOWN_KEY, load=tuple_of
)
# The keys of the parts whose prices a plan decided `default` this turn and no answer has shown
# money of yet (`harness.turn.slots.units.hold_unshown`), which the turn does not keep.
ORCHESTRATOR_UNSHOWN_PRICES_KEY = "orchestrator:unshown_prices"
ORCHESTRATOR_UNSHOWN_PRICES_SLOT: Final[Slot[tuple[Any, ...], Sequence[Any]]] = Slot(
    ORCHESTRATOR_UNSHOWN_PRICES_KEY, load=tuple_of
)
# The units this turn's fetches chose and may still be reading, as `ShownMoney` JSON, oldest
# first, so fetches made together agree (`harness.turn.slots.units.last_money`).
ORCHESTRATOR_MONEY_CHOSEN_KEY = "orchestrator:money_chosen"
ORCHESTRATOR_MONEY_CHOSEN_SLOT: Final[Slot[tuple[Any, ...], Sequence[Any]]] = Slot(
    ORCHESTRATOR_MONEY_CHOSEN_KEY, load=tuple_of
)
# The definition dfo-apis stores for each `/v2` dataset a read this turn fetched
# it for (`harness.plan.search.dataset_definition.read_dataset_definition`), by
# its spec_id: a part's decisions on prices are keyed by what it measures
# (`harness.turn.slots.units.definitions_on_record`), and the turn keeps each
# with its identities (`harness.turn.conversation.store.writes.keep_turn_records`).
ORCHESTRATOR_DEFINITIONS_KEY = "orchestrator:definitions"
ORCHESTRATOR_DEFINITIONS_SLOT: Final[Slot[Mapping[str, Any]]] = Slot(
    ORCHESTRATOR_DEFINITIONS_KEY, load=view_of
)
# The spec block of each dataset route 5 stored for the edit a fetch this turn read its data
# under (`harness.pipeline.window_copy.read_as_stored`), by its spec_id, held apart from the
# searches' blocks (`ORCHESTRATOR_SPECS_KEY`) since no search found it. A card drawn on it
# offers its changes from the block, so the turn keeps it with those
# (`harness.turn.conversation.store.writes.keep_turn_records`).
ORCHESTRATOR_COPY_BLOCKS_KEY = "orchestrator:copy_blocks"
ORCHESTRATOR_COPY_BLOCKS_SLOT: Final[Slot[Mapping[str, Any]]] = Slot(
    ORCHESTRATOR_COPY_BLOCKS_KEY, load=view_of
)
# The currencies dfo-apis converts each dataset this turn read route 7 for to, by its
# dataset id (`harness.plan.search.dataset_definition.read_currency_offer`), each a
# `CurrencyOption` as JSON: a `/v2` dataset a search, a planner's search or a card's
# unit change settled on, read beside its definition (`ORCHESTRATOR_DEFINITIONS_KEY`).
# The turn keeps them with its record
# (`TurnDraft.currencies`), and a later turn reads them as the prior ledger's
# `currencies` (`harness.turn.slots.units.held_currency_offers`): the conversation's
# one copy of each dataset's currencies, which no spec block holds.
ORCHESTRATOR_CURRENCIES_KEY = "orchestrator:currencies"
ORCHESTRATOR_CURRENCIES_SLOT: Final[Slot[Mapping[str, Any]]] = Slot(
    ORCHESTRATOR_CURRENCIES_KEY, load=view_of
)
# The search readings of the conversation's earlier turns, with the warnings
# of the spec_ids they name, the spec_ids whose block an earlier turn
# stored, the decisions on prices those turns kept (`price_decisions`) and
# the series their fetches defaulted (`unit_defaults`), seeded by
# `harness.studio.answers.turn_opening` from `ConversationState.prior_ledger_state`; unset when no
# earlier turn read any. The blocks
# themselves resolve through `harness.plan.state.plan_slots.earlier_block`.
ORCHESTRATOR_PRIOR_LEDGER_KEY = "orchestrator:prior_ledger"
ORCHESTRATOR_PRIOR_LEDGER_SLOT: Final[Slot[Mapping[str, Any]]] = Slot(
    ORCHESTRATOR_PRIOR_LEDGER_KEY, load=view_of
)
# The conversation's ids from before its records were converted to `/v2` datasets:
# `aliases`, each version 1 id to its `/v2` id, and `history_only`, each id
# dfo-apis refused to import to its refusal's code
# (`harness.turn.conversation.store.convert.conversation_ids`), seeded by
# `harness.studio.answers.turn_opening`; unset when it holds neither. Read only
# where the model names a dataset by id (a pin, a fetch), through
# `harness.turn.conversation.store.convert.canonical_in`.
CONVERSATION_IDS_KEY = "conversation:ids"
CONVERSATION_IDS_SLOT: Final[Slot[Mapping[str, Any]]] = Slot(CONVERSATION_IDS_KEY, load=view_of)
# The orchestrator's conversation while its run waits on a hand-back, as
# `harness.agents.orchestrator.run.StoredHistory` JSON, written and taken by the
# `orchestrate` node. The write that closes the turn drops it.
ORCHESTRATOR_HISTORY_KEY = WAITING_HISTORY_KEY
ORCHESTRATOR_HISTORY_SLOT: Final[Slot[Mapping[str, Any] | None]] = Slot(ORCHESTRATOR_HISTORY_KEY)
# On a `full` turn whose orchestrator could not open on the conversation
# its inputs name (`TurnInput.carried_from`), the reason it opened from the
# whole digest instead: `unloadable`, `model_changed` when another model wrote
# it, or `not_in_process` when the instance running it holds no state for the
# conversation (`harness.graph.nodes.orchestrate._carried_opening`). The node also
# records it on the turn before any model call (`CarriedSource.reset`); this
# key carries it to a pause's line and to a segment resumed on another
# instance, and `harness.turn.conversation.store.writes.keep_turn_records` records it as the
# turn's `history_chain`.
ORCHESTRATOR_CHAIN_RESET_KEY = "orchestrator:chain_reset"
ORCHESTRATOR_CHAIN_RESET_SLOT: Final[Slot[str | None, str]] = Slot(ORCHESTRATOR_CHAIN_RESET_KEY)
# True on a `full` turn whose orchestrator answered with a conversation to
# carry (the `answered` edge's output), so a turn whose closing write failed
# is told apart from one that had nothing to carry
# (`harness.turn.conversation.store.writes.record_closed_turn`).
ORCHESTRATOR_CARRIES_KEY = "orchestrator:carries"
ORCHESTRATOR_CARRIES_SLOT: Final[Slot[bool | None, bool]] = Slot(ORCHESTRATOR_CARRIES_KEY)
# spec_id -> the refusal message of a fetch or a plan step that read it and
# was refused `capability_unavailable` this turn; `fetch` refuses it again
# without a call.
ORCHESTRATOR_UNAVAILABLE_KEY = "orchestrator:unavailable"
ORCHESTRATOR_UNAVAILABLE_SLOT: Final[Slot[Mapping[str, str]]] = Slot(
    ORCHESTRATOR_UNAVAILABLE_KEY, load=view_of_dict
)
# The chip a turn applies, `{"choice_id", "option_id", "spec_id"}`
# (`harness.wire.units.ApplyChoice`), in the opening state of a turn requested
# with `apply_choice`; `seed` applies it
# (`harness.graph.nodes.switch.apply_stored_choice`) and `turn_budgets` reads it,
# the orchestrator's tools included, so it is state rather than an input.
APPLY_CHOICE_STATE_KEY = "apply_choice"
APPLY_CHOICE_SLOT: Final[Slot[Mapping[str, Any] | None]] = Slot(APPLY_CHOICE_STATE_KEY)
# The chip `seed` applied this turn: `{"choice_id", "option_id", "from_option_id", "spec_id"}`,
# the option it moved from and the spec_id
# Search compiled. For a count chip, they are the spec_ids of the count it
# moved from and of the count it moved to. `harness.turn.conversation.store.writes.keep_turn_records` keeps it with the turn's record
# (`TurnDraft.applied_choice`), where the next turn reads whether
# the user kept it.
ORCHESTRATOR_APPLIED_KEY = "orchestrator:applied_choice"
ORCHESTRATOR_APPLIED_SLOT: Final[Slot[Mapping[str, Any]]] = Slot(
    ORCHESTRATOR_APPLIED_KEY, load=view_of_dict
)
# Ask number -> the terminal frames of the latest run of this plan call that
# computed that ask (`_kept_asks`), written by `execute` when a run stops and
# read by `plan_done`; cleared by `plan_start` and `plan_done`.
ORCHESTRATOR_KEPT_ASKS_KEY = "orchestrator:kept_asks"
ORCHESTRATOR_KEPT_ASKS_SLOT: Final[Slot[dict[str, Any] | None]] = Slot(ORCHESTRATOR_KEPT_ASKS_KEY)
# The `failed_step` (`harness.pipeline.execution.outcomes.failed_step`) of the latest run of this
# plan call that stopped and went back to the planner, written by `execute` on
# its `"replan"` edge. `plan_done` reads its remedy when the planner then
# refuses. `plan_start` and `plan_done` clear it.
ORCHESTRATOR_REPLANNED_STOP_KEY = "orchestrator:replanned_stop"
ORCHESTRATOR_REPLANNED_STOP_SLOT: Final[Slot[Mapping[str, Any] | None]] = Slot(
    ORCHESTRATOR_REPLANNED_STOP_KEY
)
# The run the studio's interrupt route admitted with the approval of the
# plan `approve` last approved (`harness.studio.routes.approvals.approval_admission`), or None when it admitted
# none: written by `approve.decide` on every approval and read by `execute`,
# which then finds the run and its stored plan already there.
APPROVED_RUN_KEY = "orchestrator:approved_run"
APPROVED_RUN_SLOT: Final[Slot[str | None]] = Slot(APPROVED_RUN_KEY)
# The user's words for each amendment of this plan call's plan that the
# planner drafted, in order, each cut to `harness.plan.model.text.MAX_QUESTION_CHARS`.
# Written by the `planner` node, cleared by `plan_start`, and handed to the
# agent by `plan_done`, since the amendment reaches the planner alone.
ORCHESTRATOR_AMENDMENTS_KEY = "orchestrator:amendments"
# Loaded as stored: `plan_done` tells an unset key from an empty list.
ORCHESTRATOR_AMENDMENTS_SLOT: Final[Slot[Sequence[str] | None]] = Slot(ORCHESTRATOR_AMENDMENTS_KEY)
# Each part of the question no step of the plan answers, with why: an ask the user agreed to
# go on without (`harness.agents.planner.offer.left_out`), written by the planner's adapter
# (`harness.agents.host.adapter.PlannerAdapter`), and one the `plan` call says it leaves out,
# marked `stated` and written by `plan_start`. Every plan card lists them among its caveats
# (`harness.studio.translate.pauses`), and `plan_done` hands them to the agent with every
# hand-back of a plan. `plan_start` drops an ask its call lists again, and each `stated` one for
# those the call states, and the planner's run one a step of its plan answers
# (`harness.agents.planner.draft.left_asks`).
ORCHESTRATOR_LEFT_ASKS_SLOT: Final[
    Slot[tuple[Mapping[str, Any], ...], Sequence[Mapping[str, Any]]]
] = Slot(ORCHESTRATOR_LEFT_ASKS_KEY, load=tuple_of, dump=list)
# Why the turn's next plan card is a new attempt. It names the step the
# approved plan stopped at and what happened there, with no advice, since the
# new plan is the way past it. `plan_done` writes it when it gives the plan call
# back, and the `planner` node takes it onto the next first draft as its
# `refusal_note`, which Studio shows before the card.
ORCHESTRATOR_RETRY_NOTE_KEY = "orchestrator:retry_note"
ORCHESTRATOR_RETRY_NOTE_SLOT: Final[Slot[str | None]] = Slot(ORCHESTRATOR_RETRY_NOTE_KEY)
# The asks of the plan that stopped when `plan_done` gave the plan call back,
# as the `PendingPlan` fields `asks`, `ask_breakdowns` and `asks_across_years`.
# The call given back may change the brief only, so the `plan` tool holds the
# new plan to these, whatever asks it is sent. The user's answer to a later
# question this turn (`harness.graph.nodes.orchestrate`) clears it, since the user
# may then ask for other outputs.
ORCHESTRATOR_GIVEN_BACK_ASKS_KEY = "orchestrator:given_back_asks"
ORCHESTRATOR_GIVEN_BACK_ASKS_SLOT: Final[Slot[Mapping[str, Any] | None]] = Slot(
    ORCHESTRATOR_GIVEN_BACK_ASKS_KEY
)
# The user's words typed on the plan card that the planner read as a new
# question (a `plan` call with `new_question`), written by the `planner` node as it ends the
# turn on its `new_question` edge. The stream's `done` frame hands them to
# the client to send as the next turn (`harness.studio.translate.translator`).
NEW_QUESTION_KEY = "orchestrator:new_question"
NEW_QUESTION_SLOT: Final[Slot[str | None]] = Slot(NEW_QUESTION_KEY)
# The state a planner entry replanning for a pick on the plan card puts back
# when the replan does not land (`harness.graph.nodes.planning`), written when the
# replan pauses on a planner-side ask and cleared when the entry ends, so it
# is set only while such a replan is paused. Outside the drafting prefixes
# the restore resets (`harness.agents.host.switch_outcome._DRAFTING_PREFIXES`).
PICK_REPLAN_KEY = "switch:pick_replan"
PICK_REPLAN_SLOT: Final[Slot[Mapping[str, Any] | None]] = Slot(PICK_REPLAN_KEY)
# The status a plan hand-back carries when the planner made no plan, and
# when the approved plan ran; `harness.studio.translate.translator` shows the first as
# a failed step and the second as nothing.
ORCHESTRATOR_PLAN_FAILED_STATUS = "Reading why no plan was made"
ORCHESTRATOR_PLAN_RAN_STATUS = "Reading the plan's results"
