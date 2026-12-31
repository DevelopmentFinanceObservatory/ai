"""Studio wire requests: turn, interrupt, composition, cancel and resume bodies and their size limits."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    BeforeValidator,
    Field,
    TypeAdapter,
    ValidationInfo,
    model_validator,
)
from pydantic.json_schema import WithJsonSchema
from pydantic_core import PydanticCustomError

from harness.wire.base import SpecRef, WireModel
from harness.wire.cards import CardMeta, ComponentRef, ComponentRefIntent, LayoutHint
from harness.wire.seed import MAX_SEED_SPEC_BYTES
from harness.wire.units import (
    ApplyChange,
    ApplyChoice,
    ApplyUnit,
    UnitChoice,
    UnitPrices,
    base_year_goes_with_constant,
)


class Surface(StrEnum):
    """Where the turn is asked from. On the download surface the orchestrator
    fetches once and plans nothing (`harness.graph.state.DOWNLOAD_BUDGETS`)."""

    STUDIO = "studio"
    DOWNLOAD = "download"
    EMBED = "embed"


class PromptSource(StrEnum):
    """Where a turn's question text came from when the user did not type it
    (`TurnRequest.prompt_source`): `example`, a Studio landing example;
    `availability`, the button asking what data is available;
    `search_example`, a Search example handed over to the Studio."""

    EXAMPLE = "example"
    AVAILABILITY = "availability"
    SEARCH_EXAMPLE = "search_example"


def _known_prompt_source(value: object) -> PromptSource | None:
    """`value` as a `PromptSource`, or None for anything else, so a value the
    harness does not know leaves the turn untagged and the request standing."""
    known = {source.value for source in PromptSource}
    return PromptSource(value) if isinstance(value, str) and value in known else None


# A Search API resolution has at most six parts, and a Studio handoff seeds
# one per definite part.
MAX_SEEDS = 6

# The largest `/api/studio/turn` body the route reads (`harness.studio.routes.router`'s
# `_BoundedTurnRoute`): six version one seeds at `MAX_SEED_SPEC_BYTES` each, and room for
# the rest of the request. A seed that names a dataset id needs far less, so the bound
# can shrink when `harness.wire.seed.VersionOneSeed` is removed.
MAX_TURN_REQUEST_BYTES = MAX_SEEDS * MAX_SEED_SPEC_BYTES + 65_536

# The most characters of the user's own words an interrupt carries: an amendment
# (`InterruptResponse.payload`) or a free-text answer (`TextAnswer.text`). The planner's
# brief reads the first 2,000 characters of each (`harness.plan.model.text.MAX_QUESTION_CHARS`,
# cut by `harness.agents.planner.prompt.brief.render_brief`), so this leaves room for any amendment
# a person types.
MAX_INTERRUPT_TEXT_CHARS = 16_000

# The validation context key under which an interrupt `/interrupt` stored is rebuilt
# (`harness.studio.routes.resume._answer_again`). `MAX_INTERRUPT_TEXT_CHARS` holds for a request's
# own words, and a stored answer is carried whole, whatever its length.
STORED_INTERRUPT = "stored_interrupt"

# The most free-text answers one interrupt carries: one per question of an
# elicitation (`ElicitationRequest.questions`).
_MAX_TEXT_ANSWERS = 3

# The largest `/api/studio/interrupt` body the route reads (`harness.studio.routes.router`'s
# `_BoundedInterruptRoute`): room for a free-text answer to each question at the cap,
# each character escaped as a JSON surrogate pair at worst (12 bytes), and for the
# rest of the request.
MAX_INTERRUPT_REQUEST_BYTES = _MAX_TEXT_ANSWERS * MAX_INTERRUPT_TEXT_CHARS * 12 + 65_536


def _within_word_cap(value: str | None, info: ValidationInfo) -> str | None:
    """`value`, refused `string_too_long` past `MAX_INTERRUPT_TEXT_CHARS` unless it is
    rebuilt from what `/interrupt` stored (`STORED_INTERRUPT`)."""
    stored = isinstance(info.context, dict) and info.context.get(STORED_INTERRUPT) is True
    if value is not None and len(value) > MAX_INTERRUPT_TEXT_CHARS and not stored:
        raise PydanticCustomError(
            "string_too_long",
            "String should have at most {max_length} characters",
            {"max_length": MAX_INTERRUPT_TEXT_CHARS},
        )
    return value


# The user's own words in an interrupt: an amendment or a free-text answer. The schema
# states the cap, which `_within_word_cap` applies.
UserWords = Annotated[
    str,
    AfterValidator(_within_word_cap),
    WithJsonSchema({"type": "string", "maxLength": MAX_INTERRUPT_TEXT_CHARS}),
]

# The most `client_features` values a request may declare. A client names the
# question forms it renders, a handful; one this release does not know is ignored
# (`declared_features`), so the cap leaves room for later forms.
MAX_CLIENT_FEATURES = 16


class ClientFeature(StrEnum):
    """What a client declares it renders (`TurnRequest.client_features`,
    `InterruptResponse.client_features`): `unit_question`, a question whose
    `input` is `unit`; `multi_select`, one whose `input` is `multi_select`;
    `session_title`, the session's title (`harness.wire.frames.SessionTitle`)."""

    UNIT_QUESTION = "unit_question"
    MULTI_SELECT = "multi_select"
    SESSION_TITLE = "session_title"


def declared_features(values: list[str]) -> frozenset[ClientFeature]:
    """The features among `values` this release knows; an unknown value is ignored."""
    known = {feature.value for feature in ClientFeature}
    return frozenset(ClientFeature(value) for value in values if value in known)


class Authored(WireModel):
    """What the user typed, on a turn whose `message` opens with a recap of the
    conversation it continues: this turn's `message`, and the questions they typed
    in that conversation (`earlier`), oldest first."""

    message: str
    earlier: list[str]


class TurnRequest(WireModel):
    """POST /api/studio/turn -- start or continue a turn.

    `surface` is optional with default "studio" (delta 6: doc 1 requires it,
    doc 2's fixtures omit it; resolved in favour of the lenient parse).

    `seed_spec` carries the Search results a "... in Studio" action hands
    over, one per definite part: each `/v2` part's `dataset` and `steps`
    (`harness.wire.seed.Seed`), or an older page's version 1 spec block and
    operations (`harness.wire.seed.VersionOneSeed`). Each item is read before the
    turn's session is created (`harness.graph.seeds.seeds_slot`), so one the
    harness cannot use fails its own step in the turn and leaves the request
    standing. A seeded request cannot also edit a card: the edit route runs
    no graph, so its seeds would go unread.

    `seed_spec` also takes one `{spec_id, content_version}` reference, the
    shape the member was reserved with. A reference seeds nothing: the turn
    runs from the question, and the `seed` node reports the unused
    reference as a failed step.

    `apply_choice` carries a chip's choice, option, answer turn and reading,
    with no message text: the turn applies the option to the reading the
    answer used, with no
    search (`harness.graph.switch.apply_stored_choice`). It cannot come with
    a message, seeds or a card reference. `apply_unit` is the same for a
    card's unit change (`ApplyUnit`), and `apply_change` for a change of its
    years or places (`ApplyChange`). A request carries exactly one of
    `message`, `apply_choice`, `apply_unit` and `apply_change`.

    `authored` comes with a `message` that opens with a recap, on the first turn of
    a session that continues an earlier conversation. The session's title is
    written from it, reading the newest ten questions of `earlier`
    (`harness.studio.session_title`), and the rest of the turn reads `message`. It
    cannot come with a chip, and a new session holds no card for a `component_ref`.

    `client_features` names the question forms the client renders, and whether it
    shows the session's title (`ClientFeature`); a value the harness does not know
    is ignored. The conversation keeps the set the latest request carrying the
    field declared, and every question the turn asks, before and after a resume,
    takes the forms it holds. A request without the field leaves the set
    as it was, empty on a new conversation. A unit question becomes a `single_select` over whole units when
    `unit_question` is missing, a `multi_select` one a `single_select` when
    `multi_select` is missing (`harness.studio_translate._asked_question`).

    `prompt_source` names where the question text came from when the user
    did not type it (`PromptSource`). A value the harness does not know is
    dropped, as an absent one. The turn's `studio.turn` line and Langfuse
    trace carry it (`harness.studio_state.TurnUsage.prompt_source`).

    `after_turn` is a precondition: the index of the turn this request
    follows, as a state read reports it (0 before the first turn). The
    request is refused 409 `edit_conflict` with `constraint_id`
    `turn_moved` when the conversation's latest turn is another, checked
    under the row lock every turn's claim takes, so of two pages sending the
    same follow-up after turn N at most one begins a turn.

    `hold_removals` asks the stream to hold the `composition.updated` of a
    card removal until the first of three points in the segment: right
    after the next `make_charts` running line that announces a card in
    `coming`, ahead of the next card that lands from any step, or the
    segment's end. Absent or false, the update goes out as the removal's
    answer is translated, ahead of the removal's closing line. It applies
    to the stream this request opens, and `InterruptResponse` and
    `ResumeRequest` carry it the same way.
    """

    kind: Literal["turn.request"]
    schema_version: Literal[1]
    conversation_id: str
    message: str = ""
    authored: Authored | None = None
    surface: Surface = Surface.STUDIO
    component_ref: ComponentRef | None = None
    seed_spec: (
        Annotated[list[dict[str, Any]], Field(min_length=1, max_length=MAX_SEEDS)] | SpecRef | None
    ) = None
    # False: components are still created (and stream as component.created)
    # but are NOT appended to the composition; the client adds them later
    # with a composition.mutate "add" op (the Auto-add toggle).
    auto_add: bool = True
    apply_choice: ApplyChoice | None = None
    apply_unit: ApplyUnit | None = None
    apply_change: ApplyChange | None = None
    after_turn: int | None = Field(default=None, ge=0)
    client_features: list[str] | None = Field(default=None, max_length=MAX_CLIENT_FEATURES)
    prompt_source: Annotated[
        PromptSource | None,
        BeforeValidator(_known_prompt_source),
        WithJsonSchema({"enum": [*(source.value for source in PromptSource), None]}),
    ] = None
    hold_removals: bool = Field(default=False, strict=True)

    @model_validator(mode="after")
    def _a_chip_comes_alone(self) -> TurnRequest:
        """Refuse a request with none of `message`, `apply_choice`,
        `apply_unit` and `apply_change`, two of the three chips together, and
        a chip beside message text, `authored`, seeds or a card reference."""
        chips = [
            name
            for name, value in (
                ("apply_choice", self.apply_choice),
                ("apply_unit", self.apply_unit),
                ("apply_change", self.apply_change),
            )
            if value is not None
        ]
        if not chips:
            if "message" not in self.model_fields_set:
                raise ValueError(
                    "turn.request requires message, apply_choice, apply_unit or apply_change"
                )
            return self
        if len(chips) > 1:
            raise ValueError(f"{' and '.join(chips)} do not come together")
        stated = [
            name
            for name, value in (
                ("message", self.message),
                ("authored", self.authored),
                ("seed_spec", self.seed_spec),
                ("component_ref", self.component_ref),
            )
            if value
        ]
        if stated:
            raise ValueError(f"{chips[0]} does not take {', '.join(stated)}")
        return self

    @model_validator(mode="after")
    def _seeds_start_a_turn_not_an_edit(self) -> TurnRequest:
        if (
            isinstance(self.seed_spec, list)
            and self.component_ref is not None
            and self.component_ref.intent is ComponentRefIntent.EDIT
        ):
            raise ValueError("seed_spec starts a turn from Search and cannot edit a card")
        return self


class InterruptDecision(StrEnum):
    APPROVE = "approve"
    AMEND = "amend"
    REJECT = "reject"
    ANSWER = "answer"
    # Elicitation only, and only when the frame set `skippable`. The user
    # dismisses the whole pause and no question is answered. The orchestrator's
    # ask closes the turn. The planner's ask counts it as the user declining
    # to choose, and the planner plans on without a pick of theirs.
    SKIP = "skip"
    # Plan only. The user moves one scope choice to another of its options;
    # the plan is revised in code and offered again. It approves nothing.
    SWITCH = "switch"


class OptionAnswer(WireModel):
    """The user picked one of the question's offered options."""

    kind: Literal["option"]
    option_id: str


class TextAnswer(WireModel):
    """The user answered in their own words (`allow_free_text`)."""

    kind: Literal["text"]
    text: Annotated[
        str,
        Field(min_length=1),
        AfterValidator(_within_word_cap),
        WithJsonSchema({"type": "string", "minLength": 1, "maxLength": MAX_INTERRUPT_TEXT_CHARS}),
    ]


class SkippedAnswer(WireModel):
    """The user left this one question to the agent (`skippable` on the
    question). The pause still resumes as answered."""

    kind: Literal["skipped"]


class OptionsAnswer(WireModel):
    """The user ticked one or more of a multi-select question's options."""

    kind: Literal["options"]
    option_ids: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def _option_ids_are_unique(self) -> OptionsAnswer:
        if len(set(self.option_ids)) != len(self.option_ids):
            raise ValueError(f"option ids repeat: {self.option_ids}")
        return self


class UnitAnswer(WireModel):
    """The user's unit for a unit question: `UnitChoice` with a `kind`."""

    kind: Literal["unit"]
    currency: str = Field(min_length=1)
    prices: UnitPrices
    base_year: int | None = None

    @model_validator(mode="after")
    def _base_year_iff_constant(self) -> UnitAnswer:
        base_year_goes_with_constant(self.prices, self.base_year)
        return self


ElicitationAnswer = Annotated[
    OptionAnswer | OptionsAnswer | UnitAnswer | TextAnswer | SkippedAnswer,
    Field(discriminator="kind"),
]


class InterruptResponse(WireModel):
    """POST /api/studio/interrupt -- resumes a paused turn.

    `interrupt_id` is echoed verbatim from the frame that paused the run; it
    is opaque (delta 7 -- the fixtures' literal `"approve"` is a sample
    value). An elicitation's `answer` carries `answers`, one entry per
    question id of the frame, exactly. `payload` carries the amendment text
    for a plan's `amend`. Both are absent for approve, reject, skip and
    switch. A plan's `switch` carries `choice_id` (a `PlanDecision.choice_id`),
    `option_id` (one of that decision's options) and `plan_revision` (the
    `PlanProposed.revision` the user saw), all three. A switch of a row
    offering a unit (`PlanDecision.unit`) may also carry `unit`, the unit
    picked, with `option_id` naming it as `harness.unit_offer.unit_option_id`
    does. The harness checks that the row's offer holds it. An `approve` may carry
    `plan_revision` alone, and is refused when it is not the paused plan's;
    without one it approves the paused plan, as older clients do. Every
    other decision carries none of them. `client_features` is
    `TurnRequest.client_features`: when present, it replaces the set the
    conversation keeps for the questions the resumed turn asks next. The response to this
    POST is a NEW SSE stream continuing the same turn (delta 1).
    """

    kind: Literal["interrupt.response"]
    schema_version: Literal[1]
    conversation_id: str
    interrupt_id: str
    decision: InterruptDecision
    # The amendment text of a plan's `amend`. An elicitation opened before
    # the frame carried `questions` also takes its one answer here: an
    # offered option id, or free text.
    payload: UserWords | None = None
    # An elicitation's `answer`: each question id of the frame to its answer.
    answers: dict[str, ElicitationAnswer] | None = None
    # A plan's `switch`: the scope choice or planner decision, the option it
    # moves to, and the revision of the plan the user switched on. An `approve` may carry the
    # revision alone.
    choice_id: str | None = Field(default=None, min_length=1)
    option_id: str | None = Field(default=None, min_length=1)
    plan_revision: str | None = Field(default=None, min_length=1)
    # A `switch` of a row offering a unit: the unit the user picked.
    unit: UnitChoice | None = None
    client_features: list[str] | None = Field(default=None, max_length=MAX_CLIENT_FEATURES)
    # Whether the stream holds a removal's canvas update (`TurnRequest`).
    hold_removals: bool = Field(default=False, strict=True)

    @model_validator(mode="after")
    def _switch_members_come_with_switch(self) -> InterruptResponse:
        """Refuse a `switch` missing one of its three members, and any other
        decision carrying one or a `unit`, save an `approve`'s `plan_revision`."""
        members = {
            "choice_id": self.choice_id,
            "option_id": self.option_id,
            "plan_revision": self.plan_revision,
        }
        if self.decision is InterruptDecision.SWITCH:
            missing = [name for name, value in members.items() if value is None]
            if missing:
                raise ValueError(f"decision 'switch' requires {', '.join(missing)}")
            return self
        members["unit"] = self.unit
        if self.decision is InterruptDecision.APPROVE:
            del members["plan_revision"]
        stated = [name for name, value in members.items() if value is not None]
        if stated:
            raise ValueError(f"decision {self.decision.value!r} does not take {', '.join(stated)}")
        return self


class MutationOp(StrEnum):
    ADD = "add"
    REORDER = "reorder"
    REMOVE = "remove"
    PIN = "pin"
    UNPIN = "unpin"
    SET_LAYOUT_HINTS = "set_layout_hints"
    SET_CARD_META = "set_card_meta"


class AddOp(WireModel):
    """Append a block for a component this conversation already streamed
    (delta 11); the server rebuilds revision/type/title from what it sent."""

    op: Literal[MutationOp.ADD]
    component_id: str


class ReorderOp(WireModel):
    op: Literal[MutationOp.REORDER]
    order: list[str] = Field(min_length=1)


class RemoveOp(WireModel):
    op: Literal[MutationOp.REMOVE]
    component_id: str


class PinOp(WireModel):
    op: Literal[MutationOp.PIN]
    component_id: str


class UnpinOp(WireModel):
    op: Literal[MutationOp.UNPIN]
    component_id: str


class SetLayoutHintsOp(WireModel):
    """Replaces the manifest's layout hints; null clears them."""

    op: Literal[MutationOp.SET_LAYOUT_HINTS]
    layout_hints: list[LayoutHint] | None = None


class SetCardMetaOp(WireModel):
    """Delta 13: presentation-only card fields the platform intent cannot
    hold; harness-owned, client-rendered."""

    op: Literal[MutationOp.SET_CARD_META]
    component_id: str
    meta: CardMeta


# Discriminated on `op`, so each operation carries exactly its own fields --
# an `add` without `component_id`, or a `pin` smuggling `order`, is refused
# at the boundary.
MutationOperation = Annotated[
    AddOp | ReorderOp | RemoveOp | PinOp | UnpinOp | SetLayoutHintsOp | SetCardMetaOp,
    Field(discriminator="op"),
]


# The largest `/api/studio/composition` body the route reads (`harness.studio.routes.router`'s
# `_BoundedCompositionRoute`): 1 MiB. The largest request a client sends removes or
# pins blocks of one canvas, an operation per block. A `remove` or `pin` names one
# component id in about 60 bytes of JSON, so the cap holds about 17,000 of them.
MAX_COMPOSITION_REQUEST_BYTES = 1_048_576


class CompositionMutation(WireModel):
    """POST /api/studio/composition -- Pin to Canvas, Reorder, Remove.
    Returns the new manifest. Removing a block does not delete the component.

    `conversation_id` is a delta-5 addition to the composition's own
    `composition_id`: every studio request names its conversation
    so the server can locate its session without a composition index.
    A stale `expected_revision` is refused with `edit_conflict` and nothing
    applies.
    """

    kind: Literal["composition.mutate"]
    schema_version: Literal[1]
    conversation_id: str
    # Optional: omitted targets the conversation's current
    # composition -- and, for `add` ops, bootstraps an empty one when the
    # conversation has no canvas yet (auto_add=false's first component).
    composition_id: str | None = None
    operations: list[MutationOperation] = Field(min_length=1)
    expected_revision: int | None = Field(default=None, ge=1)


# The largest `/api/studio/cancel` and `/api/studio/resume` bodies the routes read
# (`harness.studio.routes.router`'s `_BoundedCancelRoute` and `_BoundedResumeRoute`): 4 KiB. Each
# request is its kind, its schema version, a conversation id and a turn index,
# optional on a cancel, about 100 bytes.
MAX_CANCEL_REQUEST_BYTES = 4_096
MAX_RESUME_REQUEST_BYTES = 4_096

# The largest turn index a `turn.cancel` may name: Postgres's `int`, which the
# store compares it with (`harness.turn.conversation.store.store.StudioStore.request_cancel`).
MAX_TURN_INDEX = 2**31 - 1


class CancelRequest(WireModel):
    """POST /api/studio/cancel -- abort the conversation's in-flight
    segment (the Stop button). Idempotent: cancelling an idle conversation
    answers 204 and leaves it as it was, as does a Stop naming the latest
    turn once it has closed. The aborted stream, if still open, ends with a
    stream-fatal `error` frame ("cancelled").

    `turn_index`, when given, is the turn the Stop is for: the index the
    stream's `x-dfo-turn-index` header named. When the conversation's latest
    turn is another, the route answers 200 with a `CancelSkipped` and the
    conversation stays as it was. Without it, the Stop is for whatever turn
    the conversation runs."""

    kind: Literal["turn.cancel"]
    schema_version: Literal[1]
    conversation_id: str
    turn_index: int | None = Field(default=None, ge=1, le=MAX_TURN_INDEX)


class CancelSkipped(WireModel):
    """POST /api/studio/cancel's 200 answer to a Stop whose `turn_index` is
    not the conversation's latest turn, which leaves the conversation as it
    was. `code` is `turn_moved`, and `turn_index` is the conversation's
    latest turn, 0 before its first."""

    code: Literal["turn_moved"]
    turn_index: int = Field(ge=0)


class ResumeRequest(WireModel):
    """POST /api/studio/resume -- carry on the conversation's open turn
    `turn_index` when it is running and no segment holds it: one whose
    client left while it ran. The response is a NEW SSE stream continuing
    the turn from where it stopped."""

    kind: Literal["turn.resume"]
    schema_version: Literal[1]
    conversation_id: str
    turn_index: int = Field(ge=1)
    # Whether the stream holds a removal's canvas update (`TurnRequest`).
    hold_removals: bool = Field(default=False, strict=True)


# The most conversations one `/api/studio/erase` names, and the largest body it reads:
# 100 ids of 256 characters, the website's own cap, with room for JSON escapes.
MAX_ERASED_CONVERSATIONS = 100
MAX_ERASE_REQUEST_BYTES = 262_144


class EraseRequest(WireModel):
    """POST /api/studio/erase -- erase for good every stored copy of the conversations
    named. The website's server sends it for conversations whose account or whose saved
    copy was deleted. Its proxy forwards no browser call here. `dry_run` answers what a
    request would erase and erases nothing."""

    kind: Literal["conversations.erase"]
    schema_version: Literal[1]
    conversation_ids: list[str] = Field(min_length=1, max_length=MAX_ERASED_CONVERSATIONS)
    dry_run: bool = Field(default=False, strict=True)


class EraseResult(WireModel):
    """POST /api/studio/erase's answer. Each conversation named is in one list: `erased`,
    `absent` when nothing is stored under its id, or `busy` when a turn is running, which
    leaves it whole for a later request. With `dry_run`, `erased` lists what a request
    would erase."""

    dry_run: bool
    erased: list[str]
    absent: list[str]
    busy: list[str]


StudioRequest = Annotated[
    TurnRequest | InterruptResponse | CompositionMutation | CancelRequest | ResumeRequest,
    Field(discriminator="kind"),
]

STUDIO_REQUEST_ADAPTER: TypeAdapter[StudioRequest] = TypeAdapter(StudioRequest)
