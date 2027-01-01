"""The turn's state contract: the keys the turn's nodes and the orchestrator's tools read and write,
each with its slot.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Final, Required, TypedDict

from harness.plan.state.slot import Slot, tuple_of, view_of, view_of_dict
from harness.turn.events import ORCHESTRATOR_LEFT_ASKS_KEY
from harness.turn.store import SPECS_KEY, WAITING_HISTORY_KEY

# The kind of the pause that puts the plan card to the user.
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


ORCHESTRATOR_FRAMES_KEY = "orchestrator:frames"  # frame id -> {"ref", "view", "store_ref"}
# A write takes any entries: `forget_plan_steps` writes entries it filtered.
ORCHESTRATOR_FRAMES_SLOT: Final[Slot[Mapping[str, FrameEntry], Mapping[str, Mapping[str, Any]]]] = (
    Slot(ORCHESTRATOR_FRAMES_KEY, load=view_of)
)
# The plan step whose result a frame is, read together by `frame_plan_ref`.
FRAME_PLAN_STEP = "plan_step"
FRAME_PLAN_REVISION = "plan_revision"
PLAN_MEMBERS: Final = frozenset({FRAME_PLAN_STEP, FRAME_PLAN_REVISION})
# spec_id to its search spec block.
ORCHESTRATOR_SPECS_KEY = SPECS_KEY
ORCHESTRATOR_SPECS_SLOT: Final[Slot[Mapping[str, Any]]] = Slot(ORCHESTRATOR_SPECS_KEY, load=view_of)
# The action the agent's `plan` or `ask_user` call recorded.
ORCHESTRATOR_PENDING_KEY = "orchestrator:pending"
ORCHESTRATOR_PENDING_SLOT: Final[Slot[Mapping[str, Any] | None]] = Slot(ORCHESTRATOR_PENDING_KEY)
ORCHESTRATOR_CALLS_KEY = "orchestrator:calls"  # tool name -> calls this turn
ORCHESTRATOR_CALLS_SLOT: Final[Slot[Mapping[str, int]]] = Slot(
    ORCHESTRATOR_CALLS_KEY, load=view_of_dict
)
ORCHESTRATOR_BRIEF_KEY = "orchestrator:brief"  # the question the planner drafts for
ORCHESTRATOR_BRIEF_SLOT: Final[Slot[str | None, str]] = Slot(ORCHESTRATOR_BRIEF_KEY)
# Every search part this turn read, oldest first, failed parts included.
ORCHESTRATOR_SEARCHES_KEY = "orchestrator:searches"
ORCHESTRATOR_SEARCHES_SLOT: Final[Slot[tuple[Any, ...], Sequence[Any]]] = Slot(
    ORCHESTRATOR_SEARCHES_KEY, load=tuple_of
)
# The spec_ids of every menu that was the user's choice when `ask_user` last asked them.
ORCHESTRATOR_ASKED_MENUS_KEY = "orchestrator:asked_menus"
ORCHESTRATOR_ASKED_MENUS_SLOT: Final[Slot[tuple[str, ...], Sequence[str]]] = Slot(
    ORCHESTRATOR_ASKED_MENUS_KEY, load=tuple_of
)
# Each chart asked for on a fetched frame, and each earlier card read back: `{"component_id",
# "reads"}`.
ORCHESTRATOR_CHARTED_KEY = "orchestrator:charted"
ORCHESTRATOR_CHARTED_SLOT: Final[Slot[tuple[Any, ...], Sequence[Any]]] = Slot(
    ORCHESTRATOR_CHARTED_KEY, load=tuple_of
)
# Every plan this turn ran, oldest first.
ORCHESTRATOR_PLAN_RECORDS_KEY = "orchestrator:plan_records"
ORCHESTRATOR_PLAN_RECORDS_SLOT: Final[Slot[tuple[Any, ...], Sequence[Any]]] = Slot(
    ORCHESTRATOR_PLAN_RECORDS_KEY, load=tuple_of
)
# spec_id to the warnings of the search part that returned it.
ORCHESTRATOR_SPEC_WARNINGS_KEY = "orchestrator:spec_warnings"
ORCHESTRATOR_SPEC_WARNINGS_SLOT: Final[Slot[Mapping[str, Any]]] = Slot(
    ORCHESTRATOR_SPEC_WARNINGS_KEY, load=view_of_dict
)
# Skill id to its description, for each skill a search this turn named.
ORCHESTRATOR_SKILL_DESCRIPTIONS_KEY = "orchestrator:skill_descriptions"
ORCHESTRATOR_SKILL_DESCRIPTIONS_SLOT: Final[Slot[Mapping[str, str]]] = Slot(
    ORCHESTRATOR_SKILL_DESCRIPTIONS_KEY, load=view_of_dict
)
# The spec_ids whose unit the user settled this turn, whether or not Search served the chosen unit.
# Their prices are closed.
ORCHESTRATOR_UNIT_SETTLED_KEY = "orchestrator:unit_settled"
ORCHESTRATOR_UNIT_SETTLED_SLOT: Final[Slot[tuple[Any, ...], Sequence[Any]]] = Slot(
    ORCHESTRATOR_UNIT_SETTLED_KEY, load=tuple_of
)
# The spec_ids each part of a unit question was read again as, so that the prices the user chose
# reach them.
ORCHESTRATOR_UNIT_READ_KEY = "orchestrator:unit_read"
ORCHESTRATOR_UNIT_READ_SLOT: Final[Slot[Mapping[str, Any]]] = Slot(
    ORCHESTRATOR_UNIT_READ_KEY, load=view_of
)
# Each part a unit question covered, to the series the agent fetches for it and its unit. Written
# once, by the `ask` node. That is the served unit when Search refuses the chosen one.
ORCHESTRATOR_UNIT_SERVED_KEY = "orchestrator:unit_served"
ORCHESTRATOR_UNIT_SERVED_SLOT: Final[Slot[Mapping[str, Any]]] = Slot(
    ORCHESTRATOR_UNIT_SERVED_KEY, load=view_of
)
# Each part a unit question put on a unit row that the plan does not read, to its series in the unit
# a switch of the row picked. A part a later plan adds is pinned to that series.
ORCHESTRATOR_UNIT_REREAD_KEY = "orchestrator:unit_reread"
ORCHESTRATOR_UNIT_REREAD_SLOT: Final[Slot[Mapping[str, Any]]] = Slot(
    ORCHESTRATOR_UNIT_REREAD_KEY, load=view_of
)
# Part identity to the decision on its prices: the one record of the unit a part is served in, read
# on every path that reads a part's data. `default` and `user` decisions reach later turns.
ORCHESTRATOR_PRICE_DECISIONS_KEY = "orchestrator:price_decisions"
ORCHESTRATOR_PRICE_DECISIONS_SLOT: Final[Slot[Mapping[str, Any]]] = Slot(
    ORCHESTRATOR_PRICE_DECISIONS_KEY, load=view_of
)
# The series a part was served through by default, to its links. Add-only, so that a later fetch of
# the part is served through it with no resolve.
ORCHESTRATOR_UNIT_DEFAULTS_KEY = "orchestrator:unit_defaults"
ORCHESTRATOR_UNIT_DEFAULTS_SLOT: Final[Slot[Mapping[str, Any]]] = Slot(
    ORCHESTRATOR_UNIT_DEFAULTS_KEY, load=view_of
)
# Each unit of money this turn showed, oldest first. The unit of amounts that only a ratio or a
# share reads stands in while the turn shows no money.
ORCHESTRATOR_MONEY_SHOWN_KEY = "orchestrator:money_shown"
ORCHESTRATOR_MONEY_SHOWN_SLOT: Final[Slot[tuple[Any, ...], Sequence[Any]]] = Slot(
    ORCHESTRATOR_MONEY_SHOWN_KEY, load=tuple_of
)
# The parts a plan decided `default` this turn whose money no answer has shown, which the turn does
# not keep.
ORCHESTRATOR_UNSHOWN_PRICES_KEY = "orchestrator:unshown_prices"
ORCHESTRATOR_UNSHOWN_PRICES_SLOT: Final[Slot[tuple[Any, ...], Sequence[Any]]] = Slot(
    ORCHESTRATOR_UNSHOWN_PRICES_KEY, load=tuple_of
)
# The units this turn's fetches chose and may still be reading, so that fetches made together agree.
ORCHESTRATOR_MONEY_CHOSEN_KEY = "orchestrator:money_chosen"
ORCHESTRATOR_MONEY_CHOSEN_SLOT: Final[Slot[tuple[Any, ...], Sequence[Any]]] = Slot(
    ORCHESTRATOR_MONEY_CHOSEN_KEY, load=tuple_of
)
# The definition of each `/v2` dataset read this turn, by spec_id.
ORCHESTRATOR_DEFINITIONS_KEY = "orchestrator:definitions"
ORCHESTRATOR_DEFINITIONS_SLOT: Final[Slot[Mapping[str, Any]]] = Slot(
    ORCHESTRATOR_DEFINITIONS_KEY, load=view_of
)
# The spec block of each dataset stored for a fetch's edit, separate from the searches' blocks since
# no search found it. A card drawn on it offers its changes from the block.
ORCHESTRATOR_COPY_BLOCKS_KEY = "orchestrator:copy_blocks"
ORCHESTRATOR_COPY_BLOCKS_SLOT: Final[Slot[Mapping[str, Any]]] = Slot(
    ORCHESTRATOR_COPY_BLOCKS_KEY, load=view_of
)
# The currencies each dataset read this turn converts to: the conversation's one copy, which no spec
# block has.
ORCHESTRATOR_CURRENCIES_KEY = "orchestrator:currencies"
ORCHESTRATOR_CURRENCIES_SLOT: Final[Slot[Mapping[str, Any]]] = Slot(
    ORCHESTRATOR_CURRENCIES_KEY, load=view_of
)
# What the conversation's earlier turns read and decided. Unset when no earlier turn read anything.
ORCHESTRATOR_PRIOR_LEDGER_KEY = "orchestrator:prior_ledger"
ORCHESTRATOR_PRIOR_LEDGER_SLOT: Final[Slot[Mapping[str, Any]]] = Slot(
    ORCHESTRATOR_PRIOR_LEDGER_KEY, load=view_of
)
# The conversation's ids from before its records were converted to `/v2` datasets: `aliases` and
# `history_only`. Unset when it has neither.
CONVERSATION_IDS_KEY = "conversation:ids"
CONVERSATION_IDS_SLOT: Final[Slot[Mapping[str, Any]]] = Slot(CONVERSATION_IDS_KEY, load=view_of)
# The orchestrator's conversation while its run waits on a hand-back. The write that closes the turn
# drops it.
ORCHESTRATOR_HISTORY_KEY = WAITING_HISTORY_KEY
ORCHESTRATOR_HISTORY_SLOT: Final[Slot[Mapping[str, Any] | None]] = Slot(ORCHESTRATOR_HISTORY_KEY)
# Why a `full` turn's orchestrator opened from the whole digest and not on the conversation its
# inputs name: `unloadable`, `model_changed` or `not_in_process`. A segment resumed on another
# instance reads it here.
ORCHESTRATOR_CHAIN_RESET_KEY = "orchestrator:chain_reset"
ORCHESTRATOR_CHAIN_RESET_SLOT: Final[Slot[str | None, str]] = Slot(ORCHESTRATOR_CHAIN_RESET_KEY)
# True on a `full` turn whose orchestrator answered with a conversation to carry, so that a turn
# whose closing write failed is told apart from one with nothing to carry.
ORCHESTRATOR_CARRIES_KEY = "orchestrator:carries"
ORCHESTRATOR_CARRIES_SLOT: Final[Slot[bool | None, bool]] = Slot(ORCHESTRATOR_CARRIES_KEY)
# spec_id to the refusal message of a read refused `capability_unavailable` this turn, which `fetch`
# refuses again without a call.
ORCHESTRATOR_UNAVAILABLE_KEY = "orchestrator:unavailable"
ORCHESTRATOR_UNAVAILABLE_SLOT: Final[Slot[Mapping[str, str]]] = Slot(
    ORCHESTRATOR_UNAVAILABLE_KEY, load=view_of_dict
)
# The chip a turn applies. `turn_budgets` reads it too, so it is state and not an input.
APPLY_CHOICE_STATE_KEY = "apply_choice"
APPLY_CHOICE_SLOT: Final[Slot[Mapping[str, Any] | None]] = Slot(APPLY_CHOICE_STATE_KEY)
# The chip applied this turn. For a count chip, the option ids are the spec_ids of the counts.
ORCHESTRATOR_APPLIED_KEY = "orchestrator:applied_choice"
ORCHESTRATOR_APPLIED_SLOT: Final[Slot[Mapping[str, Any]]] = Slot(
    ORCHESTRATOR_APPLIED_KEY, load=view_of_dict
)
# Ask number to the terminal frames of the latest run of this plan call that computed it.
ORCHESTRATOR_KEPT_ASKS_KEY = "orchestrator:kept_asks"
ORCHESTRATOR_KEPT_ASKS_SLOT: Final[Slot[dict[str, Any] | None]] = Slot(ORCHESTRATOR_KEPT_ASKS_KEY)
# The `failed_step` of the latest run that stopped and went back to the planner. `plan_done` reads
# its remedy when the planner then refuses.
ORCHESTRATOR_REPLANNED_STOP_KEY = "orchestrator:replanned_stop"
ORCHESTRATOR_REPLANNED_STOP_SLOT: Final[Slot[Mapping[str, Any] | None]] = Slot(
    ORCHESTRATOR_REPLANNED_STOP_KEY
)
# The run admitted with the last approval, or `None`. Written on every approval.
APPROVED_RUN_KEY = "orchestrator:approved_run"
APPROVED_RUN_SLOT: Final[Slot[str | None]] = Slot(APPROVED_RUN_KEY)
# The user's words for each amendment the planner drafted, given to the agent by `plan_done`, since
# the amendment reaches the planner alone.
ORCHESTRATOR_AMENDMENTS_KEY = "orchestrator:amendments"
# Loaded as stored: `plan_done` tells an unset key from an empty list.
ORCHESTRATOR_AMENDMENTS_SLOT: Final[Slot[Sequence[str] | None]] = Slot(ORCHESTRATOR_AMENDMENTS_KEY)
# Each part of the question no step of the plan answers, with why. `stated` marks one the `plan`
# call says it leaves out.
ORCHESTRATOR_LEFT_ASKS_SLOT: Final[
    Slot[tuple[Mapping[str, Any], ...], Sequence[Mapping[str, Any]]]
] = Slot(ORCHESTRATOR_LEFT_ASKS_KEY, load=tuple_of, dump=list)
# Why the turn's next plan card is a new attempt. It gives no advice, since the new plan is the way
# past the failure.
ORCHESTRATOR_RETRY_NOTE_KEY = "orchestrator:retry_note"
ORCHESTRATOR_RETRY_NOTE_SLOT: Final[Slot[str | None]] = Slot(ORCHESTRATOR_RETRY_NOTE_KEY)
# The asks of the stopped plan whose call was given back. That call may change the brief only, so
# the new plan must keep these. An answer of the user clears them, since they may then ask for other
# outputs.
ORCHESTRATOR_GIVEN_BACK_ASKS_KEY = "orchestrator:given_back_asks"
ORCHESTRATOR_GIVEN_BACK_ASKS_SLOT: Final[Slot[Mapping[str, Any] | None]] = Slot(
    ORCHESTRATOR_GIVEN_BACK_ASKS_KEY
)
# The user's words on the plan card that the planner read as a new question, which the client sends
# as the next turn.
NEW_QUESTION_KEY = "orchestrator:new_question"
NEW_QUESTION_SLOT: Final[Slot[str | None]] = Slot(NEW_QUESTION_KEY)
# The state to put back when a replan for a pick on the plan card does not land. It is outside the
# drafting prefixes the restore resets.
PICK_REPLAN_KEY = "switch:pick_replan"
PICK_REPLAN_SLOT: Final[Slot[Mapping[str, Any] | None]] = Slot(PICK_REPLAN_KEY)
# Shown as a failed step when the planner made no plan, and not at all when the approved plan ran.
ORCHESTRATOR_PLAN_FAILED_STATUS = "Reading why no plan was made"
ORCHESTRATOR_PLAN_RAN_STATUS = "Reading the plan's results"
