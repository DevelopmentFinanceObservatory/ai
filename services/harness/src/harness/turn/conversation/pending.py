"""What a conversation paused on a question or plan stores, and the rank of its cards."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from harness.wire.frames import ElicitationInput, PlanProposed, StudioFrame
from harness.wire.units import UnitOffer


@dataclass(frozen=True)
class CanvasRank:
    """The conversation's cards ranked for the canvas views, newest drawing turn first, each turn's
    in drawing order and those of no recorded turn last. `this_turn` and `pinned` cards are left
    out of `on_canvas`. `turn_of` maps a card to the turn that last drew or revised it.
    """

    focus: str | None
    this_turn: list[str]
    pinned: list[str]
    on_canvas: list[str]
    off_canvas: list[tuple[int | None, list[str]]]
    turn_of: dict[str, int]
    composed: set[str]
    pinned_ids: set[str]


@dataclass(frozen=True)
class PendingQuestion:
    id: str
    question: str
    # Option id to label.
    options: dict[str, str] = field(default_factory=dict)
    skippable: bool = False
    input: ElicitationInput = ElicitationInput.SINGLE_SELECT
    # A unit question's offer, which a unit answer must lie inside. One sent as a `single_select`
    # has it too.
    unit: UnitOffer | None = None
    # The form the question takes for a client that renders every form, set when the frame used
    # another because the client does not render this one.
    native_input: ElicitationInput | None = None


@dataclass(frozen=True)
class PendingOption:
    label: str
    status: str


@dataclass(frozen=True)
class PendingChoice:
    active: str
    options: dict[str, PendingOption] = field(default_factory=dict)


@dataclass
class PendingInterrupt:
    """One interrupt the conversation is paused on, with what `/interrupt` checks an answer against.
    `adk_id` is the wire interrupt id, under the key stored conversations use.
    """

    adk_id: str
    kind: str  # "plan" | "elicitation"
    plan_version: int | None = None
    # An answer is compared against this and not `plan_version`, so a stale plan card cannot approve
    # a later plan sharing its version number.
    plan_revision: str | None = None
    # In frame order. Empty for a plan.
    questions: tuple[PendingQuestion, ...] = ()
    # Whether the whole pause may be dismissed with `decision: "skip"`.
    skippable: bool = False
    # Nothing reads it. It is part of the stored shape of an interrupt.
    step_order: tuple[str, ...] = ()
    # Restored before a resumed segment starts, so its Activity lines have the plan's step names on
    # any instance.
    step_labels: dict[str, str] = field(default_factory=dict)
    # The plan card's step each workflow step runs for, restored beside `step_labels`.
    card_steps: dict[str, str] = field(default_factory=dict)
    # The segment resuming this interrupt. A crashed segment leaves it set, so the same answer can
    # resume again on a fresh segment.
    resuming_segment: str | None = None
    # What `/interrupt` was called with, so a retried resume can be checked against what resumed.
    answer: dict[str, Any] | None = None
    # What a switch on this card may name, by choice id.
    choices: dict[str, PendingChoice] = field(default_factory=dict)
    # The card a refused stale answer gets back. `None` for an elicitation.
    card: PlanProposed | None = None
    # The run this plan's approval admitted and left for `execute` to compute, so a retry of the
    # same answer names it again. `None` when it admitted none or the run was finished.
    admitted_run: str | None = None
    # Every frame of the pause in order. A replay sends these under fresh `seq`s, so it mints,
    # supersedes and versions nothing. Empty when none were stored, and a replay then translates the
    # pause afresh.
    frames: tuple[StudioFrame, ...] = ()
