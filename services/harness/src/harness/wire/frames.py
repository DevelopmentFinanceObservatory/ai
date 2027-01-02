"""The studio v1 wire contract: every frame and request that crosses HTTP.

These models are the enforced half of `docs/studio-contract-v1.md` -- the
prose doc explains the protocol; this module is what the server actually
validates and emits, and the two ship together. Deltas the repo doc
indexes that change a shape are marked on the field they touch.

Five request kinds arrive over POST, discriminated on `kind`
(`STUDIO_REQUEST_ADAPTER`): `turn.request`, `interrupt.response`,
`composition.mutate`, `turn.cancel`, `turn.resume`. `GET /api/studio/state`
answers `ConversationRead`. Fourteen frame types leave over SSE,
discriminated on `event` (`STUDIO_FRAME_ADAPTER`): message.delta,
message.complete, plan.proposed, plan.versioned, plan.approved,
activity.step, component.created, component.revised, composition.updated,
elicitation.request, suggestions, session.title, error, done.

Every model forbids unknown members, mirroring the schemas'
`additionalProperties: false`, so a frame the contract doesn't describe
fails loudly at the boundary. The deliberate openings are objects another
contract owns, referenced by name so the two cannot drift:
`ComponentCreated.payload` / `ComponentRevised.payload` is the platform's
Presentation contract, `FactSummary.unit` is that contract's unit slot, forwarded
whole when it is an object.
`TurnRequest.seed_spec` holds its items unparsed. Each is read as a `Seed` or a
`VersionOneSeed` on its own (`harness.graph.seeds.seeds_slot`),
so one bad seed fails its own step rather than the request.

The frontend client mints `conversation_id` and sends
`Authorization: Bearer <token>` alongside it. The bearer
token itself travels in the header, never in these bodies -- see
`harness.studio.auth`.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from enum import StrEnum
from typing import Annotated, Any, Literal, TypedDict

from pydantic import (
    Field,
    SerializerFunctionWrapHandler,
    TypeAdapter,
    ValidationError,
    model_serializer,
    model_validator,
)

from harness.wire.base import Provenance, ToolError, WireModel
from harness.wire.cards import ComponentType, CompositionManifest, FactSummary
from harness.wire.units import CardChanges, UnitChange, UnitOffer

# ---------------------------------------------------------------------------
# Frames -- discriminated on `event`
# ---------------------------------------------------------------------------


class MessageDelta(WireModel):
    """Append to the streaming assistant message."""

    event: Literal["message.delta"]
    seq: int = Field(ge=0)
    text: str


class MessageComplete(WireModel):
    """Final text for the turn's message."""

    event: Literal["message.complete"]
    seq: int = Field(ge=0)
    text: str


class PlanStep(WireModel):
    """A human label -- the executable tool calls stay server-side."""

    id: str
    label: str
    description: str | None = None
    # The tool arguments backing this step, for a client that wants
    # to show more than the label. Optional; a step without it renders the
    # label alone.
    args: dict[str, Any] | None = None
    # True on the one step whose result answers the user's
    # question; at most one step of a plan carries it.
    gives_answer: bool | None = None


class DecisionResolvedBy(StrEnum):
    DEFAULT = "default"
    USER = "user"


class PlanDecisionOption(WireModel):
    """One option of a switchable choice on the plan card: `reason` says, in a
    reader's words, why a partial or unavailable option is limited, and
    `years` are the years a partial option covers. A planner decision's
    options are all available, with neither."""

    option_id: str
    label: str
    status: Literal["available", "partial", "unavailable"]
    reason: str | None = None
    years: list[tuple[int, int]] | None = None


# What a plan decision settles, where the harness knows it: the unit (a unit
# question's row, or a decision fixing the unit or its price basis), the years
# (`window`, the word `apply_change` and `card_change` use), the places, a
# scope choice's axis, or how pinned sources' flows are counted.
type DecisionKind = Literal[
    "unit", "window", "places", "sector", "region", "measure_basis", "provider", "count"
]


class PlanDecision(WireModel):
    """One choice made on the user's behalf, with its alternatives and a
    one-line reason -- what makes the plan reviewable.

    A decision the user can switch carries its row's id (`choice_id`), its
    active option (`active_option_id`) and every option (`options`), all
    three together. A decision stating how Search counted a source has
    `choice_id` `"<requirement id>:<axis>"` (`harness.cards.plan_card.display.
    choice_id`), the same on every plan of the conversation that shows the
    choice, switches included. A planner decision that settles requirement
    fields (`harness.cards.plan_card.display.switchable_decision`) has `choice_id`
    `"decision/<slot>"` and option ids derived from each option's label
    (`harness.cards.plan_card.display.decision_option_id`), the same on every plan
    that offers that label. The decision stating how pinned sources' flows
    are counted has `choice_id` `"<requirement id>:count"`
    (`harness.cards.plan_card.display.count_choice_id`), one row for every source
    counted the same way, and its options' ids derived the same way.
    The decision stating the whole unit a unit question's answer holds its
    parts to has `choice_id` `"decision/user_unit_<lead part>"` and `unit`,
    the units its parts convert into with `start` the unit they are in now;
    its `options` are whole units (`harness.cards.units.offer.row_units`), each
    id naming its unit (`harness.unit_offer.unit_option_id`), so a client
    that renders no unit picker switches between them. A decision without
    `choice_id` cannot be switched, and only one with `choice_id` carries
    `unit`.

    `step_ids` are the ids of the plan's steps (`PlanStep.id`) the decision
    applies to: those carrying out a requirement that cites it and every
    step reading their results (`harness.cards.plan_card.steps.decision_steps`). A
    decision no requirement cites applies to the whole plan and names every
    step. A replan reuses step ids, so a step is named by the plan's
    `plan_version_id` and its id together.

    `kind` says what the decision settles (`DecisionKind`), so a client can
    tell it from a row a card shows for the same axis; absent where the
    harness does not know.
    """

    id: str
    question: str
    chosen: str
    reason: str
    resolved_by: DecisionResolvedBy
    alternatives: list[str] | None = None
    choice_id: str | None = None
    active_option_id: str | None = None
    options: list[PlanDecisionOption] | None = None
    unit: UnitOffer | None = None
    step_ids: list[str] | None = None
    kind: DecisionKind | None = None

    @model_validator(mode="after")
    def _scope_members_come_together(self) -> PlanDecision:
        """Refuse a scope choice missing one of its three members, a `unit`
        on a decision without them, or an active option not among the options."""
        members = (self.choice_id, self.active_option_id, self.options)
        if all(member is None for member in members):
            if self.unit is not None:
                raise ValueError("unit is set only with choice_id")
            return self
        if any(member is None for member in members):
            raise ValueError("choice_id, active_option_id and options are set together")
        assert self.options is not None
        if self.active_option_id not in {option.option_id for option in self.options}:
            raise ValueError(f"active option {self.active_option_id!r} is not among the options")
        return self


class PlanAction(StrEnum):
    APPROVE = "approve"
    AMEND = "amend"
    REJECT = "reject"
    # Listed only when some decision has a `choice_id` with an option other
    # than its active one that is available or partial: a scope choice or a
    # planner decision.
    SWITCH = "switch"


class PlanMoved(WireModel):
    """A scope choice a switch moved besides the one the user switched:
    the option it held (`from_label`), the one it holds now (`to_label`)
    and why, as a sentence."""

    choice_id: str
    from_label: str
    to_label: str
    reason: str


class PlanRequirement(WireModel):
    """One piece of evidence the plan needs, in words -- `sentence` is
    composed by `harness.cards.plan_card.display`, never assembled client-side, so the
    plan card and the model's own narration say the same thing."""

    id: str
    kind: str  # "dataset" | "aggregate" | "growth" | ...
    sentence: str
    decision_ids: list[str] = []


class PlanOperation(WireModel):
    """One computed step of the plan, in words."""

    id: str
    kind: str
    sentence: str
    requirement_id: str | None = None


class PlanAsk(WireModel):
    """One output the user asked for and how the plan accounts for it:
    `answered_by` names the `PlanStep` ids whose results answer it, and
    `declined` says in words why the plan does not compute it, the user's
    amendment having removed it included. An ask answered in part carries
    both, with `not_computed` naming the part declined in the user's
    words."""

    ask: str
    answered_by: list[str] = []
    declined: str | None = None
    not_computed: str | None = None


class PlanSwitchFailed(WireModel):
    """A switch that did not apply: `choice_id` and `option_id` name the
    option the user picked, `code` is the refusal's code, `reason` says,
    in a reader's words, why it failed, and `retryable` whether the same
    switch can succeed if asked again. A switch the user stopped carries
    `code` `switch_cancelled` and `retryable` true (delta 23)."""

    choice_id: str
    option_id: str
    code: str
    reason: str
    retryable: bool = False


class PlanProposed(WireModel):
    """The plan awaiting approval. The run is genuinely paused: nothing is
    computed until an interrupt.response arrives (the plan's data may
    already be loading), and this frame is terminal for its SSE response
    (delta 1 -- resume arrives as a new stream from POST
    /api/studio/interrupt)."""

    event: Literal["plan.proposed"]
    seq: int = Field(ge=0)
    interrupt_id: str
    plan_version_id: str
    version: int = Field(ge=1)
    title: str
    steps: list[PlanStep]
    actions: list[PlanAction]
    decisions: list[PlanDecision] | None = None
    # Additive only: `steps` and `version` keep their
    # existing shape. `revision` is the plan's approval key, a string
    # distinct from the integer `version`; `requirements` and `operations`
    # are the evidence requirements and computed steps behind the plan.
    revision: str | None = None
    requirements: list[PlanRequirement] | None = None
    operations: list[PlanOperation] | None = None
    # The outputs the user asked for, in the order the
    # brief lists them; absent when the plan was given none.
    asks: list[PlanAsk] | None = None
    # On the plan a switch offers: each other scope choice the switch moved.
    moved: list[PlanMoved] | None = None
    # One plain sentence saying what is counted, for whom,
    # when and from which source; `switch_failed` is set on the plan
    # re-offered after a switch that did not apply.
    summary: str | None = None
    switch_failed: PlanSwitchFailed | None = None
    # The parts of the question the plan leaves out, with why, then the plan's
    # decisions that qualify the answer, one reader sentence each, which
    # `plan.approved` carries once it is approved.
    caveats: list[str] = []
    # True on a plan card that starts a new plan after an earlier plan in the
    # same turn (a second `plan` call). Left out of a dump while unset or false,
    # and left out of a stored pending card (`harness.turn.conversation.state`).
    new_plan: bool | None = Field(default=None, exclude_if=lambda new_plan: not new_plan)


class PlanRevisionStaleError(ToolError):
    """The 409 `plan_revision_stale` body of POST /api/studio/interrupt: a
    ToolError plus `current_plan`, the `plan.proposed` frame the stream sent
    for the plan now awaiting an answer, exactly as sent (its `seq`
    included). The client replaces the card the user answered with it.
    Absent only for a pause stored before cards were kept."""

    current_plan: PlanProposed | None = None


class PlanVersioned(WireModel):
    """A new plan version replaces the card `supersedes` names. Re-render the
    plan card from the fresh plan.proposed that follows.

    An amendment raises `version`. A plan drafted again because the one
    awaiting approval could not be read carries `version` 1, which can be
    lower than the version it supersedes.
    """

    event: Literal["plan.versioned"]
    seq: int = Field(ge=0)
    plan_version_id: str
    version: int = Field(ge=1)
    supersedes: str
    changed: list[str] | None = None


class PlanApprovedStep(WireModel):
    """One step of the approved plan: its id (`PlanStep.id`, the
    `plan_step_id` its `activity.step` lines carry), its label, and whether
    its result answers the user's question. A replan reuses step ids, so a
    step is named by the plan's `plan_version_id` and its `id` together."""

    # A `plan.approved` stored before steps carried ids has none.
    id: str | None = None
    label: str
    gives_answer: bool | None = None


class PlanApprovedChoice(WireModel):
    """One choice of the approved plan: its id (`choice_id`, the id the plan
    card's `PlanDecision.choice_id` carries, `"decision/<slot>"` for a
    planner decision), its short name (`question`), the option label it holds
    (`chosen`) and, when a switch of the turn changed it, the label it held
    on the card the user first switched from (`changed_from`), and the ids
    of the plan steps it applies to (`step_ids`, as `PlanDecision.step_ids`
    states them), and what it settles (`kind`, as `PlanDecision.kind`)."""

    # A `plan.approved` stored before this field existed has no `choice_id`.
    choice_id: str
    question: str
    chosen: str
    changed_from: str | None = None
    # A `plan.approved` stored before choices named their steps has none.
    step_ids: list[str] | None = None
    # As `PlanDecision.kind`; absent from a `plan.approved` stored before it.
    kind: DecisionKind | None = None


class PlanApproved(WireModel):
    """The plan the user approved. Emitted once, on the approve answer to
    POST /api/studio/interrupt, before the first frame of the resumed run
    (delta 22). The client attaches it to the message that stream
    produces. `caveats` are the parts of the question the plan leaves out and the plan's
    decisions that qualify the answer, such as a share whose two sides count different
    providers, each one sentence for a reader, as the approved card stated them (delta 23)."""

    event: Literal["plan.approved"]
    seq: int = Field(ge=0)
    plan_version_id: str
    version: int = Field(ge=1)
    revision: str | None = None
    title: str
    summary: str | None = None
    steps: list[PlanApprovedStep]
    choices: list[PlanApprovedChoice]
    caveats: list[str] = []


class StepStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETE = "complete"
    FAILED = "failed"
    SKIPPED = "skipped"


class StepProduced(WireModel):
    component_id: str
    revision: int = Field(ge=1)


class StepProgress(WireModel):
    completed: int = Field(ge=0)
    total: int = Field(ge=1)


class ComingCard(WireModel):
    """A card a running step may draw, for the page to hold a place for:
    `placeholder_id`, `"<step_id>.<entry>"` with the entry's index in the
    call's `charts`, which the card's `created_from.placeholder_id` names
    when it lands; the card's `type`, which is the type that lands; and its
    `title` as the call asked it, which the card's own can extend (with the
    period `make_charts` adds, for one)."""

    placeholder_id: str = Field(min_length=1)
    type: Literal["line_chart", "bar_chart", "stat_card", "table"]
    title: str


class ExpectedCard(WireModel):
    """One card a turn is likely to draw (`ActivityStep.expected_cards`): its
    `type`, in `ComingCard`'s names. A `table` is expected only when the user
    asks for one by name."""

    type: Literal["line_chart", "bar_chart", "stat_card", "table"]


class ActivityStep(WireModel):
    """One execution step -- the only progress channel (Activity tab and the
    "2/3 complete" line). A step-scoped failure surfaces here as
    `status: "failed"`, with a `detail` of one sentence for the user: the
    one `harness.cards.plan_card.sentences` has for the failure's code. The refusal's own
    text is written for the agent and stays in the trace. The run continues
    where the graph allows (delta 4); a stream-fatal problem is an `error`
    frame instead, whose `detail` is such a sentence too. When a later try
    of the same step succeeds in the turn, a `complete` frame on the failed
    step's `step_id` settles it."""

    event: Literal["activity.step"]
    seq: int = Field(ge=0)
    step_id: str
    label: str
    status: StepStatus
    detail: str | None = None
    tool: str | None = None
    duration_ms: int | None = None
    produced: StepProduced | None = None
    progress: StepProgress | None = None
    # On a `make_charts` line's running frame only: the cards the call may
    # draw, one per chart it asks for up to the most one call draws
    # (`harness.cards.charts.binding.MAX_CHARTS_PER_CALL`), in its order
    # (`ComingCard`). A placeholder ends when a card names it, when this line
    # closes, or when the stream ends.
    coming: list[ComingCard] | None = Field(default=None, min_length=1)
    # The cards the turn is likely to draw, in order. It comes at most
    # once each time `orchestrate` runs on the user's message, on a second
    # running frame of the turn's first status line. It is a guess, so the turn
    # may draw other cards, or nothing. It outlives its line and ends with the
    # turn's first announced card, landed card or pause, or with the stream.
    expected_cards: list[ExpectedCard] | None = Field(default=None, min_length=1, max_length=3)
    # The plan this line runs a step of and that step (`PlanStep.id`), both
    # or neither; absent on a line outside a plan. A replan reuses step ids,
    # so a step is named by the two together.
    plan_version_id: str | None = None
    plan_step_id: str | None = None


class CreatedFrom(WireModel):
    """The step and message that produced this card, for Activity-trace
    linking and "Ask follow up".

    `plan_version_id` and `plan_step_id` name the plan and the plan step
    (`PlanStep.id`) whose result the card draws, both or neither: a card
    drawn from a frame no plan step produced names no plan. A replan reuses
    step ids, so a step is named by the two together. A card that takes
    another's slot (`ComponentCreated.replaces`) keeps the plan of the card
    it replaced.

    `placeholder_id` names the `ComingCard` of the running `make_charts`
    line this card fills, absent on a card no such line announced."""

    step_id: str
    message_seq: int | None = Field(default=None, ge=0)
    plan_version_id: str | None = None
    plan_step_id: str | None = None
    placeholder_id: str | None = Field(default=None, min_length=1)


class PlanLink(TypedDict):
    """The plan and plan step a card's frame came from, as `CreatedFrom`
    names them; stored with the card's entry and in the turn's map of plan
    frames (`harness.turn.conversation.state`)."""

    plan_version_id: str
    plan_step_id: str


class ComponentCreated(WireModel):
    """A component was created. `payload` is the platform's resolved
    Presentation revision, deliberately opaque here -- pass it to the
    renderer untouched. `warnings` are the component's own warnings as the
    platform states them (`code`, `severity`, `detail`, `params`), in its
    order, absent when it states none. `description` is what the platform says
    the card shows and how its figures were made, passed on untouched and
    opaque here too, absent when it gives none."""

    event: Literal["component.created"]
    seq: int = Field(ge=0)
    component_id: str
    revision: int = Field(ge=1)
    type: ComponentType
    catalog_version: str
    min_catalog_version: str
    payload: dict[str, Any]
    fact_summary: FactSummary
    warnings: list[dict[str, Any]] | None = None
    description: dict[str, Any] | None = None
    provenance: Provenance
    created_from: CreatedFrom | None = None
    # Set only when the card reads from one convertible spec.
    unit_change: UnitChange | None = None
    # Set only when the card draws one retrieval's own frame and can change
    # its years or places.
    card_changes: CardChanges | None = None
    # The card this one took the canvas slot of (a unit change, or an Edit Card
    # rebuild): the new card holds that card's block, pin, card meta and layout
    # hint membership, and the old card leaves the canvas.
    replaces: str | None = None


# The key of an assembled `write_component` card (`harness.studio.clients.executor`) under
# which the platform's period members ride (`period_mode`, `period_start`,
# `period_end`, `latest_periods`, `period_grain`). `component_created` and `component_revised` move them into
# the frame's `fact_summary`; no stored entry, digest or model view reads the
# key, so they reach the website on the live frame alone.
STREAM_PERIOD_KEY = "stream_period"


def _frame_fact_summary(component: dict[str, Any]) -> Any:
    """`component`'s `fact_summary` with the members under `STREAM_PERIOD_KEY`
    added, or as it is when it holds none or is no mapping."""
    summary = component.get("fact_summary")
    period = component.get(STREAM_PERIOD_KEY)
    if isinstance(summary, dict) and isinstance(period, dict):
        return {**summary, **period}
    return summary


def component_created(
    component: dict[str, Any],
    *,
    step_id: str,
    plan: PlanLink | None = None,
    placeholder_id: str | None = None,
) -> ComponentCreated:
    """The `component.created` frame for `component` (a `write_component`
    result's own `component` member), with `seq` 0 until the caller stamps it.
    `step_id` is the step that produced it, `plan` the plan step its frame
    came from and `placeholder_id` the `ComingCard` it fills, unless the
    component names its own `created_from`. The members under
    `STREAM_PERIOD_KEY` move into the frame's `fact_summary`.

    Raises:
        ValidationError: `component` does not satisfy the contract above.
    """
    return ComponentCreated.model_validate(
        {
            **{key: value for key, value in component.items() if key != STREAM_PERIOD_KEY},
            "fact_summary": _frame_fact_summary(component),
            "event": "component.created",
            "seq": 0,
            "created_from": component.get("created_from")
            or {
                "step_id": step_id,
                **(plan or {}),
                **({"placeholder_id": placeholder_id} if placeholder_id else {}),
            },
        }
    )


def component_fault(component: dict[str, Any]) -> ValidationError | None:
    """The `ValidationError` that keeps `component` from satisfying the
    `component.created` wire contract above, the full model, or `None` when it
    satisfies it. `stored_card_fault` calls this for a create, and
    `harness.studio.clients.executor` refuses a write whose card it names;
    `harness.studio.translate.translator` builds the same frame again at
    drain time (`_record_frames`).

    `event`, `seq` and `created_from` are not the writer's to give, and the
    real `created_from` (the step that produced the component) is only known
    at drain time, so a stand-in step fills it here (`component_created`).
    """
    try:
        component_created(component, step_id="_")
    except ValidationError as fault:
        return fault
    return None


def log_unreadable_card(
    log: logging.Logger,
    component: dict[str, Any],
    fault: ValidationError,
    *,
    where: str,
    frame: str | None = None,
) -> None:
    """Log, at ERROR, a stored card that fails the component contract. The
    platform stored it, so nothing refused the write, and the harness cannot read
    what was stored. `log` is the caller's logger. The log names the card,
    `where` it was met and each faulty member, and leaves `input` out so
    payload values stay out."""
    log.error(
        "%s: stored card %s revision %s%s fails the component contract: %s",
        where,
        component.get("component_id"),
        component.get("revision"),
        f" (frame {frame})" if frame else "",
        [(error["loc"], error["type"]) for error in fault.errors(include_input=False)],
    )


class ComponentRevised(WireModel):
    """Same component_id, incremented revision. `payload` may be omitted when
    only presentation fields changed -- apply `changed` against the revision
    you hold.

    `card_changes` is set on a revise in place through Edit Card: the years
    and places the revised card offers, in `component.created`'s shape, or
    `null` when it offers neither, including a revised card that cannot be
    read as one that offers changes. It is absent on other revises. The
    frame carries no `unit_change`, since a revise keeps the card's spec, its
    sum and the Search block its unit offer reads.

    `warnings` has `component.created`'s shape and is the revised card's own.
    It is an empty list where the revision has none and the card held some
    before (`revised_warnings`), and absent where neither has any.

    `description` has `component.created`'s shape and is the new revision's
    own. Its absence says the revision has none, so the reader drops the one
    it holds."""

    event: Literal["component.revised"]
    seq: int = Field(ge=0)
    component_id: str
    revision: int = Field(ge=2)
    changed: list[str] = Field(min_length=1)
    fact_summary: FactSummary
    payload: dict[str, Any] | None = None
    warnings: list[dict[str, Any]] | None = None
    description: dict[str, Any] | None = None
    card_changes: CardChanges | None = None

    @model_serializer(mode="wrap")
    def _keeps_no_offers(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        # The stream drops `None` members, and a set `card_changes` of `None`
        # says the revised card offers nothing, which absence does not.
        dumped = handler(self)
        if "card_changes" in self.model_fields_set and self.card_changes is None:
            dumped["card_changes"] = None
        return dumped


def component_revised(
    component: dict[str, Any], component_id: str, patch: dict[str, Any]
) -> ComponentRevised:
    """The `component.revised` frame for a revise of `component_id` (a
    `write_component` result's own `component` member) by `patch`, with `seq`
    0 until the caller stamps it. The card needs only the members this frame
    carries. The members under `STREAM_PERIOD_KEY` move into the frame's
    `fact_summary`.

    Raises:
        ValidationError: the stored card cannot fill them.
    """
    return ComponentRevised.model_validate(
        {
            "event": "component.revised",
            "seq": 0,
            "component_id": component_id,
            "revision": component.get("revision"),
            "changed": sorted(patch),
            "fact_summary": _frame_fact_summary(component),
            "payload": component.get("payload"),
            "warnings": component.get("warnings"),
            "description": component.get("description"),
        }
    )


def revised_warnings(
    component: Mapping[str, Any], earlier: list[dict[str, Any]] | None
) -> list[dict[str, Any]] | None:
    """The `warnings` of a revised `component` whose card held `earlier`: its own,
    else an empty list where `earlier` holds any, so the reader drops them, else
    `None`."""
    return component.get("warnings") or ([] if earlier else None)


def stored_card_fault(
    component: dict[str, Any], *, revised_by: dict[str, Any] | None = None
) -> ValidationError | None:
    """The `ValidationError` that keeps the frame a `write_component` call
    emits from being built from `component`, or `None` when it can be. A
    create (`revised_by` is `None`) emits `component.created`
    (`component_fault`). A revise emits `component.revised`
    (`component_revised`), whose `changed` names the members of the patch
    `revised_by`. A revise the platform answered as a no-op returns the
    revision the card already held, which is `1` for a card never revised, so
    the revision is not judged here, since a no-op carries no frame.
    """
    if revised_by is None:
        return component_fault(component)
    revision = component.get("revision")
    judged = {**component, "revision": max(revision, 2)} if isinstance(revision, int) else component
    try:
        component_revised(judged, str(component.get("component_id")), revised_by)
    except ValidationError as fault:
        return fault
    return None


class CompositionUpdated(WireModel):
    event: Literal["composition.updated"]
    seq: int = Field(ge=0)
    manifest: CompositionManifest


class ElicitationInput(StrEnum):
    SINGLE_SELECT = "single_select"
    MULTI_SELECT = "multi_select"
    TEXT = "text"
    UNIT = "unit"


class ElicitationOption(WireModel):
    id: str
    label: str
    description: str | None = None
    # Set on at most one option of a question: the candidate the planner's
    # ask favours, when it favours one. The question's `rationale` is the
    # planner's reason.
    recommended: bool = False


class ElicitationQuestion(WireModel):
    """One question of an elicitation. `id` is the key its answer comes back
    under; option ids are scoped to their question."""

    id: str
    question: str
    input: ElicitationInput
    options: list[ElicitationOption] | None = None
    # An open-ended answer alongside the options.
    allow_free_text: bool = False
    # A per-question "you choose". The answer is `{"kind": "skipped"}` and
    # the pause still resumes as answered.
    skippable: bool = False
    # Why the `recommended` option (if any) is recommended, as the planner
    # wrote it for the person settling the choice. `None` when no option is
    # recommended.
    rationale: str | None = None
    # The unit question's offer: set when `input` is `unit`, and only then.
    # Such a question has no `options` and takes no free text.
    unit: UnitOffer | None = None

    @model_validator(mode="after")
    def _unit_goes_with_unit_input(self) -> ElicitationQuestion:
        if (self.input is ElicitationInput.UNIT) != (self.unit is not None):
            raise ValueError("unit is set when input is unit, and only then")
        if self.unit is not None and (self.options is not None or self.allow_free_text):
            raise ValueError("a unit question has no options and no free text")
        return self


class ElicitationRequest(WireModel):
    """One to three clarifying questions in one pause. Pauses the run
    exactly as plan.proposed does (terminal frame, delta 1); answer with
    `decision: "answer"` and `answers` keyed by question id."""

    event: Literal["elicitation.request"]
    seq: int = Field(ge=0)
    interrupt_id: str
    questions: list[ElicitationQuestion] = Field(min_length=1, max_length=3)
    # The whole pause may be dismissed with `decision: "skip"`.
    skippable: bool = False

    @model_validator(mode="after")
    def _question_ids_are_unique(self) -> ElicitationRequest:
        ids = [question.id for question in self.questions]
        if len(set(ids)) != len(ids):
            raise ValueError(f"question ids repeat: {ids}")
        return self


class SuggestionItem(WireModel):
    """A chip that sends `prompt` as the user's next message."""

    label: str
    prompt: str


class ApplyChoiceSuggestion(WireModel):
    """A chip that moves one choice of the answer's readings to another
    option: a click sends a `TurnRequest` with `apply_choice {choice_id, option_id, turn, spec_id}`
    and no message. A scope chip moves a scope
    choice (`choice_id` `"<spec_id>:<axis>"`). A count chip
    (`harness.cards.records.chips.count_choice_id`, `choice_id`
    `"<spec_id>:count"`) switches the part to another count Search offered,
    whose spec_id is `option_id`. `label` is the option's label, such as
    "health, CRS 120 alone" on the sector axis, "including imputed
    multilateral" on the provider axis or "net disbursements" for another
    count, after the part's name (`harness.cards.records.text.part_name`) and a
    colon when the answer's chips span several parts. The client builds the
    chip's action text from it. `turn` is the conversation turn whose answer
    offers the chip, counted from 1, and `spec_id` the reading the chip
    switches."""

    kind: Literal["apply_choice"]
    label: str
    choice_id: str
    option_id: str
    turn: int
    spec_id: str


class Suggestions(WireModel):
    """Follow-up chips. First, one `SuggestionItem` asking for the projected
    years a card the turn drew left out, where one left any out
    (`harness.cards.records.text.projection_chip`). Then, for readings the answer
    used with scope choices or other counts, one `ApplyChoiceSuggestion` per
    other option or count Search can serve
    (`harness.cards.records.chips.scope_chips`). Empty when there are neither."""

    event: Literal["suggestions"]
    seq: int = Field(ge=0)
    items: list[SuggestionItem | ApplyChoiceSuggestion]


# The longest title a session carries.
SESSION_TITLE_MAX_CHARS = 80


class SessionTitle(WireModel):
    """A new title for the session, sent at most once in a turn, on its `/turn`
    stream or on the `/interrupt` or `/resume` stream that carries it on, at any
    time before the ending frame. `title` is one line. The harness holds only
    the titles it wrote, so a client that let the user name the session keeps
    that name. Only a client that declared `session_title`
    (`harness.wire.requests.ClientFeature`) is sent one."""

    event: Literal["session.title"]
    seq: int = Field(ge=0)
    title: str = Field(min_length=1, max_length=SESSION_TITLE_MAX_CHARS)


class ErrorFrame(WireModel):
    """Stream-fatal (delta 4): `done` does not follow this frame. A
    recoverable, step-scoped failure is an activity.step with
    `status: "failed"` instead."""

    event: Literal["error"]
    seq: int = Field(ge=0)
    error: ToolError


class Done(WireModel):
    """Turn complete. `composition` is the conversation's current manifest,
    absent when the conversation has no canvas yet. Emitted exactly once per
    turn, on the segment that finishes it -- an interrupted segment ends
    with its pausing frame instead.

    `new_question` is set when the user's `amend` text on a plan card asked
    a different question: the turn ends with the plan set aside unapproved,
    and the client sends the text as the conversation's next
    `turn.request`."""

    event: Literal["done"]
    seq: int = Field(ge=0)
    trace_id: str
    composition: CompositionManifest | None = None
    new_question: str | None = None


StudioFrame = Annotated[
    MessageDelta
    | MessageComplete
    | PlanProposed
    | PlanVersioned
    | PlanApproved
    | ActivityStep
    | ComponentCreated
    | ComponentRevised
    | CompositionUpdated
    | ElicitationRequest
    | Suggestions
    | SessionTitle
    | ErrorFrame
    | Done,
    Field(discriminator="event"),
]

STUDIO_FRAME_ADAPTER: TypeAdapter[StudioFrame] = TypeAdapter(StudioFrame)


# ---------------------------------------------------------------------------
# The conversation-state read -- GET /api/studio/state
# ---------------------------------------------------------------------------


class TurnStatusName(StrEnum):
    """Where a turn stands. `running` and `paused` are open. The rest are
    closed."""

    RUNNING = "running"
    PAUSED = "paused"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"
    ABANDONED = "abandoned"


class TurnState(WireModel):
    """The conversation's latest turn. `user_message` is what the user asked
    it, as `ClosedTurn.user_message` words it. `lease_live` says a segment
    holds the turn now, on some instance; `retry_after_seconds` is then the
    most the lease has left, and is absent otherwise. A `running` turn with
    no live lease is carried on by `POST /api/studio/resume`. `approved`
    holds the `plan.approved` frame of each plan the open turn approved,
    one per plan revision, each with the `seq` it was first sent with. It
    is absent when the open turn approved none, and on a closed turn, whose
    `ClosedTurn.approved` holds them."""

    index: int = Field(ge=1)
    status: TurnStatusName
    trace_id: str
    user_message: str
    approved: list[PlanApproved] | None = None
    card_change: CardChangeMark | None = None
    lease_live: bool
    retry_after_seconds: int | None = Field(default=None, ge=0)


class StoredCard(WireModel):
    """A card a closed turn made or changed, as the conversation stores it:
    its type, title, revision and the `fact_summary` its
    `component.created` or `component.revised` frame carried. The stored
    card holds no `payload` or `provenance`. The component id reads the
    resolved revision from the presentation platform.

    `unit_change`, `card_changes` and `replaces` have `ComponentCreated`'s
    names and shapes. `unit_change` and `card_changes` are the card's offers
    now, as `apply_unit` and `apply_change` read them from what the
    conversation keeps with the card, set while the card is on the canvas.
    `warnings` has the name and shape of the member on those two frames, as
    the latest of them carried it. The card's `description` is not stored: the
    read of the resolved revision carries it.

    `replaces` names the card whose canvas slot this one took, on the closed
    turn that swapped it in. A card an earlier release stored carries no
    `replaces`.

    `plan_version_id` and `plan_step_id` are the plan and plan step its
    `component.created` named in `created_from` (`CreatedFrom`), both or
    neither, so a page that missed the stream links the card to the turn's
    approved plan."""

    component_id: str
    type: str
    title: str
    revision: int = Field(ge=1)
    fact_summary: FactSummary | None = None
    warnings: list[dict[str, Any]] | None = None
    unit_change: UnitChange | None = None
    card_changes: CardChanges | None = None
    replaces: str | None = None
    plan_version_id: str | None = None
    plan_step_id: str | None = None


class CardChangeMark(WireModel):
    """On a state read's turn, a turn that changed a card in place
    (`apply_unit` or `apply_change`): the card the request named
    (`component_id`, the one the change replaced), what changed (`kind`), and
    for a change of places the role (`role`)."""

    component_id: str
    kind: Literal["unit", "window", "places"]
    role: str | None = None


class ClosedTurn(WireModel):
    """One closed turn: the user's message as the turn recorded it (an
    amendment or an answer adds a `(then: ...)` line), the reply the turn
    closed on (empty when it closed with none), the ids of the cards it
    made or changed with each one's stored card (`cards`, in the same order,
    leaving out an id the conversation holds no card for), the
    `plan.approved` frame of each plan the turn approved, one per plan
    revision (`approved`, absent when it approved none), and the code it closed on when it did not end
    cleanly. `new_question` is set on a turn the user ended by typing a
    different question on its plan card (`Done.new_question`): the client
    sends it as the next turn when it holds no later one."""

    turn_index: int = Field(ge=1)
    user_message: str
    reply: str
    component_ids: list[str]
    cards: list[StoredCard] = Field(default_factory=list)
    approved: list[PlanApproved] | None = None
    error: str | None = None
    new_question: str | None = None
    card_change: CardChangeMark | None = None


class PendingPause(WireModel):
    """The open pause of a paused turn: the `interrupt_id` an
    `interrupt.response` answers, its kind, and the frames the pause was sent
    as, in order, its `plan.proposed` or `elicitation.request` last. Each
    frame keeps the `seq` it went out with. A pause stored before its
    frames were kept reads as a `running` turn with no pause, which
    `POST /api/studio/resume` sends again."""

    interrupt_id: str
    kind: Literal["plan", "elicitation"]
    frames: list[StudioFrame]


class ConversationRead(WireModel):
    """GET /api/studio/state -- the conversation as stored. `turn` is absent
    before the first turn. `closed_since` lists the closed turns after the
    request's `since`, oldest first, at most `MAX_CLOSED_SINCE`, and
    `closed_total` is how many closed turns the conversation holds, the
    index of its last: a client reads again with `since` set to the last
    turn it got until it holds `closed_total`. `pause` is the open pause
    when the turn is paused, and absent otherwise. `manifest` is the
    canvas, absent when the conversation has none. `title` is the last title
    the harness wrote for the session (`SessionTitle`), absent until it wrote
    one and for a client that did not declare `session_title`."""

    conversation_id: str
    title: str | None = None
    turn: TurnState | None = None
    closed_since: list[ClosedTurn]
    closed_total: int = Field(ge=0)
    pause: PendingPause | None = None
    manifest: CompositionManifest | None = None


# The most closed turns one state read returns. A client that needs more
# reads again from the last one it got, up to `ConversationRead.closed_total`.
# Each closed turn carries its cards, so the cap bounds the body.
MAX_CLOSED_SINCE = 3

# The response header on every Studio stream (`/turn`, `/interrupt`,
# `/resume`) naming the index of the turn the stream carries, the
# `turn.index` a state read reports for it.
TURN_INDEX_HEADER = "x-dfo-turn-index"
