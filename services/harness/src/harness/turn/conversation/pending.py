"""Pending-interrupt types: the open question, its options and choices, and the canvas rank a pause holds."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from harness.wire.frames import ElicitationInput, PlanProposed, StudioFrame
from harness.wire.units import UnitOffer

# ---------------------------------------------------------------------------
# Conversation bookkeeping
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _CanvasRank:
    """The conversation's cards as `ConversationState._canvas_rank` ranks them
    for the canvas views. `this_turn` holds the cards on the canvas the open
    turn drew, in the order it drew them; `pinned` the other pinned cards,
    newest drawing turn first; `on_canvas` the other cards on the canvas,
    newest drawing turn first and each turn's in the order it drew them, with
    the cards of no recorded turn last; `off_canvas` the cards off the canvas
    by the turn that drew them, the open turn's first, then newest turn first,
    then the cards of no recorded turn under `None`. `turn_of` maps a card to
    the turn that last drew or revised it, and `composed` holds the cards on
    the canvas."""

    focus: str | None
    this_turn: list[str]
    pinned: list[str]
    on_canvas: list[str]
    off_canvas: list[tuple[int | None, list[str]]]
    turn_of: dict[str, int]
    composed: set[str]
    pinned_ids: set[str]


@dataclass(frozen=True)
class _PendingQuestion:
    """One question of a pending elicitation, as `/interrupt` checks an
    answer against it and writes it into the turn's record."""

    id: str
    question: str
    # Each offered option id to its label.
    options: dict[str, str] = field(default_factory=dict)
    skippable: bool = False
    # How the question is answered, which names the answer kinds it takes.
    input: ElicitationInput = ElicitationInput.SINGLE_SELECT
    # A unit question's offer, which a unit answer must lie inside. A unit
    # question sent as a `single_select` keeps it too: its options are the
    # offer's whole units (`harness.cards.units.offer.whole_units`).
    unit: UnitOffer | None = None
    # The form the question takes for a client that renders every form, when
    # the frame sent another because the client declared it does not render
    # this one (`ConversationState.client_features`): `unit` or
    # `multi_select` for a question sent as a `single_select`. `None` when
    # `input` is the question's own form.
    native_input: ElicitationInput | None = None


@dataclass(frozen=True)
class _PendingOption:
    """One option of a scope choice the plan card shows, as `/interrupt`
    checks a switch against it: its label and whether it can be served
    (`available`, `partial`, `unavailable`)."""

    label: str
    status: str


@dataclass(frozen=True)
class _PendingChoice:
    """A scope choice the plan card shows, as `/interrupt` checks a switch
    against it: its active option and each option by id."""

    active: str
    options: dict[str, _PendingOption] = field(default_factory=dict)


@dataclass
class _PendingInterrupt:
    """One wire interrupt the conversation is paused on, with what
    `/interrupt` checks an answer to it against. `adk_id` is the wire
    interrupt id, under the key stored conversations hold it by."""

    adk_id: str
    kind: str  # "plan" | "elicitation"
    plan_version: int | None = None
    # The plan revision this interrupt is keyed on. The resumed answer is
    # compared against this rather than against `plan_version`, so a stale
    # plan card cannot approve a later plan sharing its version number.
    plan_revision: str | None = None
    # An elicitation's questions, in frame order. Empty for a plan.
    questions: tuple[_PendingQuestion, ...] = ()
    # The elicitation frame's top-level `skippable`. When true, the whole
    # pause may be dismissed with `decision: "skip"`.
    skippable: bool = False
    # A "plan" interrupt's workflow step order at the moment `plan.proposed`
    # was built. Nothing reads it; it stays in the stored shape of an
    # interrupt.
    step_order: tuple[str, ...] = ()
    # The same plan's label for each step, by step id, restored before a
    # resumed segment starts so its Activity lines carry the plan's own step
    # names, whichever instance answers the interrupt. Empty for an
    # interrupt saved before labels were kept.
    step_labels: dict[str, str] = field(default_factory=dict)
    # The plan card's step each workflow step runs for
    # (`harness.cards.plan_card.display.card_steps`), restored beside `step_labels` so a
    # resumed segment's Activity lines name the card's steps. Empty for an
    # interrupt saved before it was kept.
    card_steps: dict[str, str] = field(default_factory=dict)
    # Set by `/interrupt` to the id of the segment resuming this interrupt,
    # instead of deleting the entry outright: a crash between the answer
    # being appended and the resumed segment's own closing write leaves a
    # durable, retryable record. Cleared by `ConversationState.drop_resuming`
    # once that segment ends, win or lose; a crashed segment leaves it set,
    # and the same answer resumes again on a fresh segment.
    resuming_segment: str | None = None
    # The decision, payload and answers `/interrupt` was called with,
    # recorded alongside `resuming_segment` so a retried resume can be
    # verified against what actually resumed.
    answer: dict[str, Any] | None = None
    # A plan's scope choices the card shows, by choice id: what a switch on
    # this card may name. Empty for an elicitation, a plan with none, and a
    # plan paused before choices were kept.
    choices: dict[str, _PendingChoice] = field(default_factory=dict)
    # A plan's `plan.proposed` frame as the stream sent it: the card a
    # refused stale answer gets back (`PlanRevisionStaleError.current_plan`).
    # None for an elicitation and a plan paused before cards were kept.
    card: PlanProposed | None = None
    # The run the save that recorded this plan interrupt's approval admitted
    # and left for `execute` to compute, `admitted` or `running`
    # (`harness.studio.routes._approval_admission`); None when it admitted none or
    # the key named a finished run. A retry resuming the same answer names
    # it to `approve` as the first did.
    admitted_run: str | None = None
    # Every frame the pause was sent as, in order, its card or questions
    # last: a plan's refusal note and `plan.versioned` come first. A replay
    # of the pause to a client that never read it sends these again under
    # fresh `seq`s (`harness.studio.translate.translator._Translator._interrupt_frames`),
    # so it mints, supersedes and versions nothing. Empty for an entry
    # stored before the frames were kept, which a replay translates afresh.
    frames: tuple[StudioFrame, ...] = ()
