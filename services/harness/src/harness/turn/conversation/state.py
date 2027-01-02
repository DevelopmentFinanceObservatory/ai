"""Per-conversation studio state and the composition manifest rules.

`ConversationState` is one conversation's wire bookkeeping: frame `seq`,
pending interrupt ids, plan version lineage, the composition manifest, the
turn records, and the digests the models see. `StudioStore`
(`harness.turn.conversation.store.store`) keys those states on (principal,
conversation_id) and stores their durable fields. The manifest helpers here
are the one place a composition changes: `apply_operations` for the user's
mutations, `next_manifest` for every new revision.

`Segment` is a durable lease on a conversation's active stream, which keeps
at most one instance streaming a conversation: `StudioStore.claim_segment`
takes it, `renew` pushes its TTL forward, `close_segment` writes the rest of
the conversation's state to storage at end of segment in one transaction, and
`request_cancel` signals it from any instance. See `Segment`, `SegmentBusy`,
`SegmentLost` and `DatabaseUnavailable`.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

from common.apis.identity_view import is_version_2
from common.mcp.refusal import RetryMode, render_validation_errors_without_input
from common.telemetry.tracing import end_turn_segment, start_turn_segment
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from harness.cards.charts.cuts import CardRecord, CutTitle
from harness.cards.records.chips import named_spec_ids
from harness.cards.records.plan import PlanRecord, RecordedIdentity
from harness.cards.records.search import newest_per_spec_id
from harness.cards.records.text import SearchReading, render_readings
from harness.cards.units.card import CARD_UNIT_KEY
from harness.cards.units.price_decisions import (
    PRICES_BEFORE_DECISIONS,
    decided,
    decision_keys,
    lasting,
    merged_decisions,
    merged_links,
    part_key,
    placed,
    read_decision,
)
from harness.pipeline.execution.ledger import RunStatus
from harness.pipeline.surface.context import ADDED_LINE
from harness.pipeline.surface.tool_surface import SpecUse
from harness.plan.model.decisions import PlanStatus
from harness.plan.search.dataset_definition import HeldCurrencies, held_currency_map
from harness.settings import DIGEST_HISTORY, HistorySettings
from harness.turn.budget import current_turn_budget
from harness.turn.conversation.approval import ApprovalRecord
from harness.turn.conversation.digest import (
    BLOCK_ID_BYTES,
    BLOCK_TYPE_BYTES,
    CONVERSATION_DIGEST_MAX_BYTES,
    DIGEST_NAME_BYTE_CAP,
    DIGEST_SHOW_CAP,
    DIGEST_TIME_BYTE_CAP,
    DRAWN_CARD,
    FACT_SUMMARY_BYTE_CAP,
    HISTORY_CARD_CAP,
    HISTORY_CARD_TITLE_BYTE_CAP,
    HISTORY_NEWEST_TEXT_CAP,
    INHERIT,
    PLAN_LINK_KEY,
    SERIES_IDS,
    TITLE_BYTE_CAP,
    block_title,
    card_reads,
    card_record,
    card_runs,
    copied_sources,
    cut_text,
    digest_block,
    digest_entry,
    history_turn,
    keep_card_record,
    recalled_entry,
    turn_component_entry,
    turn_identities,
    validated,
)
from harness.turn.conversation.draft import TurnDraft
from harness.turn.conversation.pending import CanvasRank, PendingInterrupt
from harness.turn.conversation.usage import NEW_QUESTION, TurnUsage, history_arm
from harness.turn.conversation.withdrawals import (
    ANSWER_WITHHELD,
    CARD_WITHHELD,
    CHANGE_WITHHELD,
    CitedVersion,
)
from harness.turn.segment import Segment, wire_id
from harness.turn.slots.frames import PlanStepRef
from harness.wire.base import ErrorCode, ToolError
from harness.wire.cards import (
    ComponentType,
    CompositionActor,
    CompositionBlock,
    CompositionCounts,
    CompositionManifest,
    LayoutHint,
    LayoutHintType,
)
from harness.wire.frames import PlanApproved, PlanLink
from harness.wire.requests import (
    AddOp,
    ClientFeature,
    PinOp,
    RemoveOp,
    ReorderOp,
    SetCardMetaOp,
    SetLayoutHintsOp,
)
from harness.wire.units import UnitChoice

if TYPE_CHECKING:
    from harness.cards.frames.provenance import CardLineage

logger = logging.getLogger(__name__)

# The canvas views' bounds: up to `_DIGEST_BLOCK_CAP` cards in full, each
# with a capped id, type, title and fact summary, and a focus id that names a
# stored component. Caps are serialised JSON bytes (`json.dumps`, so a
# non-ASCII character counts as its escape). A cut field ends in `_CUT_MARKER`.
# A fact summary over its cap keeps its leading series in display order and
# says so (`_bounded_fact_summary`); one that does not fit even without series
# is replaced by a `{"cut": ...}` stub. Factored (`_factored_fact_summary`), a one-series fact
# summary runs about 600 bytes and each further series adds about 150, so the cap holds a
# chart of about twenty series. Titles run about 40 bytes.
_DIGEST_BLOCK_CAP = 16
_BLOCK_FRAME_BYTES = 128
_SUBSET_LABEL_BYTES = 96
_BLOCK_SHOWS_BYTES = (
    16
    + DIGEST_SHOW_CAP * (DIGEST_NAME_BYTE_CAP + 2)
    + _SUBSET_LABEL_BYTES
    + 12
    + DIGEST_TIME_BYTE_CAP
)
# `recall(part="canvas")`'s listing (`ConversationState.canvas_listing_state`)
# names cards in the order `ConversationState._canvas_rank` ranks them by the
# turn that drew each card: this turn's cards on the canvas, the pinned cards,
# the earlier cards still on the canvas, newest turn first, and then the cards
# off the canvas, this turn's first and then newest turn first. The
# manifest's block order plays no part, and no card states a place on the
# canvas: Studio keeps where each card sits on the client, so the manifest's
# order is not the order the user sees. `_DIGEST_BLOCK_CAP` cards on the
# canvas come in full, and past them each of the three on-canvas groups names up to
# `_LISTING_COMPACT_CAP` cards compactly (`_compact_entry`: id, type and title
# inside `_COMPACT_FRAME_BYTES` of keys). The cards off the canvas are named
# compactly a whole turn at a time while the turns fit `_LISTING_COMPACT_CAP`.
# A full or compact entry carries up to `_VIEW_FLAG_BYTES` of pinned,
# on_canvas and turn flags. A turn draws at most
# `BUDGETS["make_charts"] * MAX_CHARTS_PER_CALL` cards (40), fewer than
# `_LISTING_COMPACT_CAP`, so every card of this turn is named. The cards left
# are counted by turn: the newest `_EARLIER_TURN_CAP` turns, each within
# `_EARLIER_ENTRY_BYTES`, and one more entry for the rest. The keys and counts
# around the lists take up to `_LISTING_WRAPPER_BYTES`.
_LISTING_COMPACT_CAP = 48
_COMPACT_FRAME_BYTES = 48
_VIEW_FLAG_BYTES = 56
_EARLIER_TURN_CAP = 16
_EARLIER_ENTRY_BYTES = 80
_LISTING_WRAPPER_BYTES = 256
_FULL_ENTRY_BYTES = (
    _BLOCK_FRAME_BYTES
    + _VIEW_FLAG_BYTES
    + BLOCK_ID_BYTES
    + TITLE_BYTE_CAP
    + FACT_SUMMARY_BYTE_CAP
    + _BLOCK_SHOWS_BYTES
)
_COMPACT_ENTRY_BYTES = (
    _COMPACT_FRAME_BYTES + _VIEW_FLAG_BYTES + BLOCK_ID_BYTES + BLOCK_TYPE_BYTES + TITLE_BYTE_CAP
)
CANVAS_LISTING_MAX_BYTES = (
    _LISTING_WRAPPER_BYTES
    + _DIGEST_BLOCK_CAP * _FULL_ENTRY_BYTES
    + 4 * _LISTING_COMPACT_CAP * _COMPACT_ENTRY_BYTES
    + (_EARLIER_TURN_CAP + 1) * _EARLIER_ENTRY_BYTES
)
# The canvas summary every turn opens with (`ConversationState.canvas_summary_state`):
# three counts and, for a card-scoped follow-up, the focus card's id and the
# card in full, the counts and keys within `_SUMMARY_WRAPPER_BYTES`.
_SUMMARY_WRAPPER_BYTES = 192
CANVAS_SUMMARY_MAX_BYTES = _SUMMARY_WRAPPER_BYTES + BLOCK_ID_BYTES + _FULL_ENTRY_BYTES
# The conversation digest's bounds: newest turns, each with its ask whole,
# an older turn's answer cut to whole sentences, its plans each as one line
# cut by characters, its cards by count and title bytes, and its error by
# bytes. Over the byte cap on the serialised digest, older answers shrink
# through `_HISTORY_ANSWER_CAPS`, then the oldest turn drops, and finally the
# newest turn shrinks. Past any bound, the orchestrator `recall`s.
_HISTORY_TURN_CAP = 10
_HISTORY_TEXT_CAP = 280
_HISTORY_ANSWER_CAPS = (_HISTORY_TEXT_CAP, _HISTORY_TEXT_CAP // 2, 0)
# On the `full` history arm, the most tokens a carried conversation may hold,
# counted as the largest input plus output tokens any call in it reported
# (`harness.graph.nodes.orchestrate.carried_record`). Past it the next turn opens a
# fresh chain from the digest (`carried_opening`).
CARRIED_HISTORY_TOKEN_CAP = 60_000

# The most characters of the user's words a turn record keeps in `user_words` and
# the guess at a turn's cards (`harness.graph.nodes.expected_card`) and the
# session's title (`harness.studio.session_title`) read, so a pasted document is
# not copied into the turns after it (`cut_words`).
USER_WORDS_MAX_CHARS = 1000

# The most questions a conversation keeps for its title to be written from
# (`ConversationState.title_questions`). A question can point back further than
# the few before it, as "go back to the first one" does.
TITLE_QUESTIONS_KEPT = 10


def cut_words(words: str) -> str:
    """`words` stripped, and past `USER_WORDS_MAX_CHARS` only their two ends. The
    question can sit at either: ahead of a pasted document, or after the recap
    Studio opens a continued conversation's first message with."""
    words = words.strip()
    if len(words) <= USER_WORDS_MAX_CHARS:
        return words
    end = (USER_WORDS_MAX_CHARS - 3) // 2
    return f"{words[:end]} … {words[-end:]}"


# The chain reset a turn logs when the previous turn, on the `full` arm,
# closed `done` and the write that would have stored its record and carry
# failed (`harness.turn.conversation.store.writes.record_closed_turn`).
CHAIN_RESET_CLOSE_FAILED = "close_failed"
type RecallPart = Literal["plan", "readings", "canvas"]
# What `recall_part` renders of a turn's plan records, or of its readings, in
# characters, which a turn's plans share. `_RECALL_ID_CAP` is the most component
# ids a refusal lists.
_RECALL_TEXT_BUDGET = 4_000
_RECALL_ID_CAP = 20

_COUNT_KEYS: dict[ComponentType, str] = {
    ComponentType.STAT_CARD: "stats",
    ComponentType.LINE_CHART: "charts",
    ComponentType.BAR_CHART: "charts",
    ComponentType.SCATTER_CHART: "charts",
    ComponentType.TABLE: "tables",
    ComponentType.NOTE_USER: "notes",
    ComponentType.NOTE_NARRATION: "notes",
}


def apply_operations(
    components: Mapping[str, dict[str, Any]],
    manifest: CompositionManifest | None,
    operations: list[Any],
) -> JSONResponse | tuple[list[CompositionBlock], Any]:
    """Apply mutations to LOCAL copies; the first invalid operation refuses
    the whole request with nothing applied (mutations are transactional).
    `components` is the conversation's digest entries by component id, the
    cards an add may put back."""
    blocks = [block.model_copy(deep=True) for block in manifest.blocks] if manifest else []
    layout_hints = manifest.layout_hints if manifest else None
    for operation in operations:
        if isinstance(operation, SetLayoutHintsOp):
            layout_hints = operation.layout_hints
            continue
        if isinstance(operation, AddOp):
            # Append a block for a component this conversation already
            # streamed; the server rebuilds it from its digest.
            entry = components.get(operation.component_id)
            if entry is None:
                return tool_error_response(
                    ToolError(
                        error=ErrorCode.NOT_FOUND,
                        retry=RetryMode.DO_NOT_RETRY,
                        detail=(
                            f"no component {operation.component_id!r} was streamed "
                            "on this conversation"
                        ),
                        pointer="/operations/component_id",
                    ),
                    status_code=404,
                )
            if any(b.component_id == operation.component_id for b in blocks):
                continue  # idempotent: already on the canvas
            blocks = [
                *blocks,
                CompositionBlock(
                    component_id=operation.component_id,
                    revision=int(entry.get("revision") or 1),
                    type=entry.get("type") or "stat_card",
                    title=entry.get("title") or "component",
                    pinned=False,
                ),
            ]
            continue
        if isinstance(operation, ReorderOp):
            by_id = {block.component_id: block for block in blocks}
            reordered = [by_id.pop(cid) for cid in operation.order if cid in by_id]
            blocks = reordered + list(by_id.values())
            continue
        target = next((b for b in blocks if b.component_id == operation.component_id), None)
        if target is None:
            return tool_error_response(
                ToolError(
                    error=ErrorCode.NOT_FOUND,
                    retry=RetryMode.REFRESH_THEN_RETRY,
                    detail=f"no block {operation.component_id!r} in the composition",
                    pointer="/operations/component_id",
                ),
                status_code=404,
            )
        if isinstance(operation, RemoveOp):
            blocks = [b for b in blocks if b.component_id != operation.component_id]
        elif isinstance(operation, SetCardMetaOp):
            # Presentation-only card fields the platform intent cannot hold;
            # harness-owned, client-rendered.
            target.meta = operation.meta
        else:
            target.pinned = isinstance(operation, PinOp)
    return blocks, layout_hints


def tool_error_response(error: ToolError, *, status_code: int) -> JSONResponse:
    return JSONResponse(
        status_code=status_code, content=error.model_dump(mode="json", exclude_none=True)
    )


@dataclass
class ConversationState:
    """Wire bookkeeping for one (principal, conversation_id) pair."""

    conversation_id: str
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    turn_index: int = 0
    # The next frame number. A segment's claim sets it to the start of the
    # block it reserved (`StudioStore.claim_segment`), and the stream's
    # writes store it.
    seq: int = 0
    trace_id: str = ""
    pending: dict[str, PendingInterrupt] = field(default_factory=dict)
    plan_version_ids: dict[int, str] = field(default_factory=dict)
    latest_plan_version: int | None = None
    composition: CompositionManifest | None = None
    # The durable lease on this conversation's active stream. None when no
    # segment is live. Set by `claim_segment`, refreshed by `renew`,
    # cleared by `close_segment`.
    segment: Segment | None = None
    # Set while a stream runs on this instance. Setting it makes the
    # stream's heartbeat renew the lease at once, so a Stop posted here
    # (`POST /api/studio/cancel`) or a lease another instance took reaches
    # the stream without waiting for the next beat (`renew_lease_now`).
    renew_now: asyncio.Event | None = None
    # The current turn's auto-add preference; reset per turn.
    auto_add: bool = True
    # What the latest turn or interrupt request declared the client renders
    # (`harness.wire.requests`, `client_features`). Stored, so a resume on another
    # instance asks in the same forms and titles the session for the same clients.
    client_features: frozenset[ClientFeature] = field(default_factory=frozenset)
    # Digest entries for every component this conversation streamed,
    # keyed by component_id: {type, title, revision, fact_summary}.
    # Feeds the models' canvas context and the composition "add" op.
    components: dict[str, dict[str, Any]] = field(default_factory=dict)
    # The write token each component this conversation created was issued,
    # keyed by component_id (`common.telemetry.mcp_middleware.WRITE_TOKEN_KEY`). A
    # bearer secret: kept apart from `components`, which feeds the digests,
    # recall and telemetry, and out of repr so a logged state never shows
    # one. A component with no entry here was not created by this
    # conversation, so the Edit Card route recreates it instead of revising.
    write_tokens: dict[str, str] = field(default_factory=dict, repr=False)
    # One record per user answer to a plan interrupt (approve, amend or
    # reject), appended by `/interrupt` regardless of what the graph does
    # with it next (`ApprovalRecord`'s docstring).
    approvals: list[ApprovalRecord] = field(default_factory=list)
    # One record per completed turn: {user, assistant, cards, error, plans,
    # readings, skills, specs, identities}, where `plans` are the `PlanRecord`s
    # of the plans the turn ran, `readings` the `SearchReading`s it read, as
    # JSON, `skills` the description of each skill those readings name, by
    # skill id, `specs` the spec block `search` returned for each source those
    # plans used or the planner's programs read, and `identities` the
    # `RecordedIdentity` of every source the turn's searches returned or its
    # plans used, as JSON, by spec_id (`recorded_identity`). A record `close_turn` builds also names the
    # turn's `trace_id` and its `TurnUsage` as `usage`. Every key but `user`
    # and `assistant` is optional, and a record without `plans`, `readings`,
    # `specs` or `identities` holds none. Feeds the conversation digest (newest
    # window), the recall function (everything older) and the planner's ledger
    # (`prior_ledger_state`). None of them reads `identities`.
    turns: list[dict[str, Any]] = field(default_factory=list)
    # MCP calls that have timed out at least once in this conversation, keyed
    # by tool and the call's own arguments
    # (`harness.studio.clients.resolver._McpTimeoutError.timeout_key`), not by
    # tool alone: two different calls to one tool timing out say the service
    # is slow, and the same call timing out twice says the wait bought nothing
    # for that query. Not reset per turn, since a repeat turns apart means the
    # same. `harness.studio.translate.fatal.stream_fatal` reads and updates
    # this.
    timed_out_calls: set[str] = field(default_factory=set)
    # The user's licence to read partly reported and projected years, as
    # JSON (`harness.pipeline.stated_scope.LicenceRecord`), `None` until a
    # turn's words set one. It is not reset per turn.
    # `harness.studio.answers.turn_opening` puts it into each turn's graph state
    # (`harness.pipeline.stated_scope.LICENCE_STATE_KEY`), the turn's read of
    # the user's words updates it there, and
    # `harness.turn.conversation.store.writes.keep_turn_records` copies it back here. No
    # model reads it.
    licence: dict[str, Any] | None = None
    # The session's title as the harness last wrote it
    # (`harness.studio.session_title`), `None` until it has written one. A
    # name the reader types is the client's and is not known here. The Studio
    # translator sets it. No agent reads it.
    title: str | None = None
    # The index of the last turn that finished its work on `title`, whether it wrote
    # one or kept it, so a turn carried on after its client left does not repeat it.
    title_turn: int | None = None
    # The questions the title is written from, as `{"turn", "words"}`, oldest first:
    # the newest `TITLE_QUESTIONS_KEPT` found fit to name the session. `turn` is 0
    # for one asked before the session began, in the conversation it continues.
    title_questions: list[dict[str, Any]] = field(default_factory=list)
    # On the `full` history arm, the orchestrator's conversation as the
    # latest closed turn's reply left it: `{"turn", "history", "tokens", "model"}`,
    # where `turn` is the turn's number and the rest is the turn's
    # `harness.graph.nodes.orchestrate.carried_record`. `close_turn` sets it from
    # `turn.carried`, or to None when the turn closed with no conversation to
    # carry or on an error, which breaks the chain (`carried_opening`). It is
    # the one stored copy: the next turn's inputs name it by reference
    # (`harness.turn.slots.asks.CarriedRef`). A turn whose carry was lost for a
    # known reason leaves `{"turn", "reset"}` instead, the reason the next
    # turn's chain reset logs (`mark_carry_lost`).
    carried_history: dict[str, Any] | None = None
    # The history arm stored with the conversation, `{"arm", "turn"}`: the arm
    # `STUDIO_HISTORY=split` assigned it (`history_arm`) and the number of the
    # turn that assigned it, the first to begin under `split`. None until
    # then. A forced `STUDIO_HISTORY` leaves it as it is (`fix_history`).
    history_assignment: dict[str, Any] | None = None
    # Each version 1 dataset the conversation's records held, by its id, to the
    # `/v2` dataset its conversion replaced it with
    # (`harness.turn.conversation.store.convert.converted`). Read only where an id enters
    # from outside the harness's state (`harness.turn.conversation.store.convert.canonical_id`).
    aliases: dict[str, str] = field(default_factory=dict)
    # Each withdrawn dataset version an earlier turn used, `{"from", "until", "cards"}` by
    # `CitedVersion.key`: the first turn that used it, None where only a card names it, the
    # turn that learnt of the withdrawal, and the cards drawn from it. `_turns_read` and the
    # canvas views leave out what may state its figures.
    withdrawn: dict[str, dict[str, Any]] = field(default_factory=dict)
    # Whether the conversation's records hold `/v2` datasets only: set by its
    # conversion, and on a conversation this release creates, which holds none
    # other. `StudioStore.load` converts a conversation stored without it.
    converted: bool = True
    # The open turn's record-in-progress, replaced by `begin_turn`.
    turn: TurnDraft = field(default_factory=TurnDraft)

    def note_withdrawn(self, key: str, uses: Sequence[CitedVersion]) -> None:
        """Note that the open turn learnt the version `key` was withdrawn, which earlier
        turns used as `uses` state."""
        cards = {use.component_id for use in uses if use.component_id is not None}
        turns = {use.turn for use in uses if use.turn is not None}
        turns |= {
            number
            for number, record in enumerate(self.turns, start=1)
            if any(card.get("component_id") in cards for card in record.get("cards") or ())
        }
        self.withdrawn[key] = {
            "from": min(turns, default=None),
            "until": self.turn_index,
            "cards": sorted(cards),
        }

    def _turns_read(self) -> list[dict[str, Any]]:
        """`turns` as a model may read them: one that may state a withdrawn version's
        figures keeps its question alone."""
        spans = [
            range(held["from"], held["until"])
            for held in self.withdrawn.values()
            if held["from"] is not None
        ]
        read = []
        for number, turn in enumerate(self.turns, start=1):
            seen = dict(turn)
            if hidden := any(number in span for span in spans):
                seen = {key: turn[key] for key in ("user", "error", "ended_by") if key in turn}
                seen["assistant"] = ANSWER_WITHHELD
            elif cards := turn.get("cards"):
                seen["cards"] = [
                    {**card, "title": CARD_WITHHELD}
                    if self._card_withheld(card.get("component_id") or "")
                    else card
                    for card in cards
                ]
            # The harness writes a card change's `user` line, and names the card by its title.
            change = turn.get("card_change")
            if change and (hidden or self._card_withheld(change["component_id"])):
                seen["user"] = CHANGE_WITHHELD
            read.append(seen)
        return read

    def _card_withheld(self, component_id: str) -> bool:
        """Whether card `component_id` was drawn from a withdrawn version."""
        return any(component_id in held["cards"] for held in self.withdrawn.values())

    def take_unreported_removal(self) -> bool:
        """Whether `remove_cards` changed the canvas since the last call: the
        stream then owes one `composition.updated`, which carries the
        manifest stored when it is sent."""
        unreported, self.turn.removal_unreported = self.turn.removal_unreported, False
        return unreported

    def mark_removal_unreported(self) -> None:
        """Mark a removal as owed to the stream: one `remove_cards` made, or
        one a drain took whose batch, carrying its `composition.updated`, was
        lost to a write that raised. The next `take_unreported_removal`
        returns true."""
        self.turn.removal_unreported = True

    def _canvas_rank(self, focus: str | None = None) -> CanvasRank:
        """Rank the conversation's cards for the canvas views by the turn that
        drew each one: a card drawn, recreated or revised in turn n belongs to
        turn n (`turns[n - 1]["cards"]`), and one the open turn touched to the
        open turn (`turn.components`). The manifest's block order plays no
        part. `focus`, when it names a stored card, is held apart from every
        group for the summary to show whole."""
        drawn_in: dict[str, int] = {}
        records = [record.get("cards") or [] for record in self.turns]
        if not self.turn.recorded:
            records.append(self.turn.components)
        for number, cards in enumerate(records, start=1):
            for card in cards:
                card_id = card.get("component_id") if isinstance(card, dict) else None
                if isinstance(card_id, str):
                    # Re-inserted, so the dict runs in the order cards were last touched.
                    drawn_in.pop(card_id, None)
                    drawn_in[card_id] = number
        open_turn = len(self.turns) + 1 if not self.turn.recorded else None
        composed: set[str] = set()
        pinned_ids: set[str] = set()
        if self.composition is not None:
            composed = {block.component_id for block in self.composition.blocks}
            pinned_ids = {block.component_id for block in self.composition.blocks if block.pinned}
        focused = focus if focus is not None and focus in self.components else None
        # Newest turn first, each turn's cards in the order it drew them, then
        # the cards of no recorded turn, newest stored first.
        by_turn: dict[int, list[str]] = {}
        for cid, turn in drawn_in.items():
            if cid in self.components and cid != focused:
                by_turn.setdefault(turn, []).append(cid)
        ranked = [cid for turn in sorted(by_turn, reverse=True) for cid in by_turn[turn]]
        ranked += [
            cid for cid in reversed(self.components) if cid not in drawn_in and cid != focused
        ]
        drawn_now = by_turn.get(open_turn, []) if open_turn is not None else []
        this_turn = [cid for cid in drawn_now if cid in composed]
        drawn_ids = set(drawn_now)
        earlier = [cid for cid in ranked if cid not in drawn_ids]
        off: dict[int | None, list[str]] = {}
        for cid in [*drawn_now, *earlier]:
            if cid not in composed:
                off.setdefault(drawn_in.get(cid), []).append(cid)
        return CanvasRank(
            focus=focused,
            this_turn=this_turn,
            pinned=[cid for cid in earlier if cid in pinned_ids],
            on_canvas=[cid for cid in earlier if cid in composed and cid not in pinned_ids],
            off_canvas=list(off.items()),
            turn_of=drawn_in,
            composed=composed,
            pinned_ids=pinned_ids,
        )

    def _view_flags(self, rank: CanvasRank, component_id: str) -> dict[str, Any]:
        """What a canvas view says of a card beside its own fields: pinned, not
        on the canvas, and the turn that drew it, each only when it applies."""
        flags: dict[str, Any] = {}
        if component_id in rank.pinned_ids:
            flags["pinned"] = True
        if component_id not in rank.composed:
            flags["on_canvas"] = False
        if component_id in rank.turn_of:
            flags["turn"] = rank.turn_of[component_id]
        return flags

    def _view_block(self, rank: CanvasRank, component_id: str) -> dict[str, Any]:
        """One card of a canvas view in full, with its flags (`_view_flags`). A withheld
        card (`_card_withheld`) states its type alone."""
        if self._card_withheld(component_id):
            return self._compact_entry(rank, component_id)
        return digest_block(component_id, self.components[component_id]) | self._view_flags(
            rank, component_id
        )

    def _compact_entry(self, rank: CanvasRank, component_id: str) -> dict[str, Any]:
        """One card of a canvas view by id, type and title, with its flags."""
        entry = self.components[component_id]
        return {
            "component_id": cut_text(component_id, BLOCK_ID_BYTES),
            "type": cut_text(str(entry.get("type")), BLOCK_TYPE_BYTES),
            "title": CARD_WITHHELD
            if self._card_withheld(component_id)
            else cut_text(str(entry.get("title")), TITLE_BYTE_CAP),
        } | self._view_flags(rank, component_id)

    def canvas_summary_state(self, *, focus: str | None = None) -> dict[str, Any] | None:
        """The canvas line every turn opens with: how many cards are on the
        canvas, how many of those the user pinned (when any), and how many are
        hidden. The cards themselves are a `recall(part="canvas")` away. A
        card-scoped follow-up's focus card comes whole, with its id (#348).
        None when the conversation has no cards yet. Bounded by
        `CANVAS_SUMMARY_MAX_BYTES`."""
        if self.composition is None and not self.components:
            return None
        rank = self._canvas_rank(focus)
        summary: dict[str, Any] = {"cards_on_canvas": len(rank.composed)}
        if rank.pinned_ids:
            summary["cards_pinned"] = len(rank.pinned_ids)
        summary["cards_hidden"] = sum(1 for cid in self.components if cid not in rank.composed)
        # `focus` is the client's `component_ref.component_id`, an unbounded
        # string that need not name anything, so only a stored component's id
        # is named, and cut like the block that carries it.
        if rank.focus is not None:
            summary["focus_component_id"] = cut_text(rank.focus, BLOCK_ID_BYTES)
            summary["blocks"] = [self._view_block(rank, rank.focus)]
        return summary

    def canvas_listing_state(self) -> dict[str, Any]:
        """`recall(part="canvas")`'s listing, in `_canvas_rank`'s order, so a
        card can be recalled or removed by id, each with its flags
        (`_view_flags`). This turn's cards on the canvas, the pinned ones and
        then the earlier cards on the canvas take the `_DIGEST_BLOCK_CAP` full
        places (`blocks`). Past them each of those groups is named compactly
        up to `_LISTING_COMPACT_CAP` (`titles`). The cards off the canvas are
        named compactly a whole turn at a time while the turns fit
        `_LISTING_COMPACT_CAP` (`off_canvas`). Every card no list holds is
        counted by the turn that drew it (`counted`: turn, on_canvas,
        off_canvas), the newest `_EARLIER_TURN_CAP` turns apart and the rest,
        older turns' cards and those of no recorded turn, in one count
        (`counted_rest`). Bounded by `CANVAS_LISTING_MAX_BYTES`."""
        rank = self._canvas_rank()
        places = _DIGEST_BLOCK_CAP
        full: list[str] = []
        titled: list[str] = []
        on_canvas = (rank.this_turn, rank.pinned, rank.on_canvas)
        for group in on_canvas:
            in_full = group[:places]
            places -= len(in_full)
            full += in_full
            titled += group[len(in_full) :][:_LISTING_COMPACT_CAP]
        listing: dict[str, Any] = {"blocks": [self._view_block(rank, cid) for cid in full]}
        if titled:
            listing["titles"] = [self._compact_entry(rank, cid) for cid in titled]
        turns_off = list(rank.off_canvas)
        listed_off: list[str] = []
        while turns_off and len(listed_off) + len(turns_off[0][1]) <= _LISTING_COMPACT_CAP:
            listed_off += turns_off.pop(0)[1]
        if listed_off:
            listing["off_canvas"] = [self._compact_entry(rank, cid) for cid in listed_off]
        named = {*full, *titled}
        counted: dict[int | None, dict[str, int]] = {}
        for cid in (cid for group in on_canvas for cid in group):
            if cid not in named:
                count = counted.setdefault(rank.turn_of.get(cid), {})
                count["on_canvas"] = count.get("on_canvas", 0) + 1
        for turn, ids in turns_off:
            count = counted.setdefault(turn, {})
            count["off_canvas"] = count.get("off_canvas", 0) + len(ids)
        turns = sorted((turn for turn in counted if turn is not None), reverse=True)
        if newest := turns[:_EARLIER_TURN_CAP]:
            listing["counted"] = [{"turn": turn} | counted[turn] for turn in newest]
        rest: dict[str, int] = {}
        for turn in [*turns[_EARLIER_TURN_CAP:], *([None] if None in counted else [])]:
            for where, number in counted[turn].items():
                rest[where] = rest.get(where, 0) + number
        if rest:
            listing["counted_rest"] = rest
        return listing

    def awaited_runs(self) -> set[str]:
        """The run ids of the stored plan records that state `EXECUTING`,
        whose status the run ledger may since have settled
        (`PlanRecord.with_run_status`)."""
        return {
            plan["run_id"]
            for turn in self.turns
            for plan in turn.get("plans") or ()
            if isinstance(plan, dict)
            and plan.get("status") == PlanStatus.EXECUTING
            and isinstance(plan.get("run_id"), str)
        }

    def conversation_digest_state(self) -> dict[str, Any] | None:
        """The newest turns as compact {user, assistant, plans, cards}
        records (`_turns_read`), the models' cross-turn memory.

        Each ask is whole and so is the newest turn's answer. An older
        turn's answer keeps the leading sentences that fit
        `_HISTORY_TEXT_CAP` characters. Each plan a turn ran is one line
        (`PlanRecord.digest_line`) cut to `_HISTORY_PLAN_CAP` characters.
        Over `CONVERSATION_DIGEST_MAX_BYTES` serialised, the digest sheds in
        a fixed order until it fits: older answers to the next of
        `_HISTORY_ANSWER_CAPS`, then the oldest turn, one at a time, then the
        newest turn's own caps, halved each try (`history_turn`). The
        orchestrator can `recall` past all of these bounds."""
        if not self.turns:
            return None
        newest = self._turns_read()[-_HISTORY_TURN_CAP:]

        def digest(window: list[dict[str, Any]]) -> dict[str, Any]:
            return {"turns": window, "total_turns": len(self.turns)}

        def fits(window: list[dict[str, Any]]) -> bool:
            return len(json.dumps(digest(window))) <= CONVERSATION_DIGEST_MAX_BYTES

        window: list[dict[str, Any]] = []
        for answer_cap in _HISTORY_ANSWER_CAPS:
            window = [history_turn(turn, answer_cap=answer_cap) for turn in newest[:-1]]
            window.append(history_turn(newest[-1]))
            if fits(window):
                return digest(window)
        while len(window) > 1 and not fits(window):
            window.pop(0)
        shrink = 0
        while not fits(window) and shrink < HISTORY_NEWEST_TEXT_CAP.bit_length():
            shrink += 1
            window[-1] = history_turn(newest[-1], shrink=shrink)
        return digest(window)

    def earlier_title_questions(self) -> list[dict[str, Any]]:
        """The `title_questions` of the turns before the open one. The first turn has
        none, since it judges the questions of turn 0 itself."""
        if self.turn_index == 1:
            return []
        return [entry for entry in self.title_questions if entry["turn"] < self.turn_index]

    def keep_title_questions(self, fit: Iterable[tuple[int, str]], *, alone: bool) -> None:
        """Add `fit`, the questions the open turn judged fit, each with its turn's
        index, to the `title_questions` of the turns before, in place of any the
        open turn kept earlier. With `alone`, keep only `fit`."""
        judged = [{"turn": turn, "words": words} for turn, words in fit]
        kept = [*([] if alone else self.earlier_title_questions()), *judged]
        self.title_questions = kept[-TITLE_QUESTIONS_KEPT:]

    def earlier_user_words(self, count: int) -> list[str]:
        """`TurnDraft.user_words`, cut by `cut_words`, of the newest
        `count` recorded turns that hold any, oldest first. A card change, a chip, a turn whose record is the
        minimal one (`close_turn`) and one stored without the field hold none."""
        return [words for turn in self.turns if (words := turn.get("user_words"))][-count:]

    def carried_opening(
        self, *, model_name: str, loads: Callable[[object], bool]
    ) -> tuple[str, dict[str, Any]] | None:
        """For the open turn of the `full` arm, called on a conversation
        whose earlier turns are all recorded, what its orchestrator, which
        runs `model_name`, opens from: the previous turn's conversation as
        `StoredHistory` JSON text and the conversation digest's tail, its
        `total_turns` without the `turns` list. None opens a fresh chain from
        the whole digest. A first turn opens it as `fresh`. Every other
        reset is logged with its reason. The previous turn may have closed
        with no conversation to carry. After a card change (`apply_change`,
        `apply_unit`), whose record names it as `card_change`, the reason is
        `previous_turn_card_change`, whatever the change's outcome. After any
        other such turn, as after an error, a Stop, a pause left unanswered,
        an Edit Card, a reply the harness wrote or a `digest` turn, it is
        `previous_turn_carried_none`. The reason is `close_failed` when the
        turn closed `done` and its closing write failed (`mark_carry_lost`),
        `data_withdrawn` when the open turn learnt that data an earlier one used was
        withdrawn (`withdrawn`), `model_changed` when another model wrote it, since its thought
        signatures are that model's, `no_usage` when no call in it reported
        usage, `token_cap` when its largest call reported more than
        `CARRIED_HISTORY_TOKEN_CAP` tokens, and `unloadable` when `loads`
        (`harness.agents.orchestrator.run.loads_as_history`) says it no longer
        loads as a `StoredHistory`, as after a deploy that changed the message
        schema. The outcome is kept on the turn's usage as
        `history_chain`, and the carried tokens as `carried_tokens`. The
        `orchestrate` node checks the conversation again as it opens, on the
        model it runs, which differs from `model_name` when another instance
        resumes the turn, and records its own reset over this outcome
        (`harness.graph.nodes.orchestrate._carried_opening`)."""
        if not self.turns:
            self.turn.usage.history_chain = "fresh"
            return None
        carried = self.carried_history
        reason: str | None = None
        if carried is None or carried.get("turn") != len(self.turns):
            reason = (
                "previous_turn_card_change"
                if self.turns[-1].get("card_change")
                else "previous_turn_carried_none"
            )
        elif isinstance(lost := carried.get("reset"), str):
            reason = lost
        elif any(held["until"] == self.turn_index for held in self.withdrawn.values()):
            reason = "data_withdrawn"
        elif carried.get("model") != model_name:
            reason = "model_changed"
        elif not isinstance(tokens := carried.get("tokens"), int) or tokens <= 0:
            reason = "no_usage"
        elif tokens > CARRIED_HISTORY_TOKEN_CAP:
            reason = "token_cap"
        elif not loads(carried.get("history")):
            reason = "unloadable"
        if reason is not None:
            logger.info(
                "studio history: chain reset conversation_id=%s turn=%d reason=%s tokens=%s",
                self.conversation_id,
                len(self.turns) + 1,
                reason,
                carried.get("tokens") if carried is not None else None,
            )
            self.turn.usage.history_chain = f"reset:{reason}"
            return None
        assert carried is not None
        self.turn.usage.history_chain = "extended"
        self.turn.usage.carried_tokens = int(carried["tokens"])
        logger.info(
            "studio history: chain extended conversation_id=%s turn=%d tokens=%s",
            self.conversation_id,
            len(self.turns) + 1,
            carried.get("tokens"),
        )
        return str(carried["history"]), {"total_turns": len(self.turns)}

    def canvas_series_ids(self) -> list[str]:
        """The id of every series the cards on the canvas draw, in canvas
        order: each card's stored `SERIES_IDS`, or for an entry stored
        without them, the ids its fact summary lists, which the platform
        caps at twelve a card."""
        ids: list[str] = []
        for block in self.composition.blocks if self.composition is not None else []:
            entry = self.components.get(block.component_id) or {}
            held = entry.get(SERIES_IDS)
            if not isinstance(held, list):
                summary = entry.get("fact_summary")
                listed = summary.get("series") if isinstance(summary, dict) else None
                held = [
                    series["id"]
                    for series in listed or []
                    if isinstance(series, dict) and series.get("id")
                ]
            ids += [str(series_id) for series_id in held]
        return ids

    def canvas_cards(self) -> list[dict[str, Any]]:
        """The cards on the canvas that `make_charts` drew, in canvas order,
        each its id with the intent it was written from and the revision it
        was drawn as. A card the canvas holds at another revision, revised
        since it was drawn, is not listed, nor one withheld (`_card_withheld`)."""
        cards: list[dict[str, Any]] = []
        for block in self.composition.blocks if self.composition is not None else []:
            drawn = (self.components.get(block.component_id) or {}).get(DRAWN_CARD)
            if (
                isinstance(drawn, dict)
                and drawn.get("revision") == block.revision
                and not self._card_withheld(block.component_id)
            ):
                cards.append({"component_id": block.component_id, **drawn})
        return cards

    def cut_titles(self) -> list[CutTitle]:
        """The title of each card of the conversation that states a cut, on the canvas or
        off it, as its record keeps it (`CARD_RECORD_KEY`)."""
        titles = (card_record(entry).title for entry in self.components.values())
        return [title for title in titles if title is not None]

    def recall_part(
        self,
        *,
        part: RecallPart,
        turn: int | None = None,
        component_id: str | None = None,
        runs: Mapping[str, RunStatus] | None = None,
    ) -> dict[str, Any]:
        """One earlier part of this conversation: the plan records
        (`plan`) or search readings (`readings`) of turn number `turn`
        (1-based; the newest turn that has any when `turn` is None), each
        rendered to at most `_RECALL_TEXT_BUDGET` characters, a plan record's
        status read from its run in `runs`, the run ledger's statuses by run
        id (`PlanRecord.with_run_status`), or the stored
        entry of the canvas component `component_id` (`recalled_entry`), or, with no
        `component_id`, the canvas listing (`canvas_listing_state`). Raises
        `RecallRefusedError` naming the legal values when the target does not
        exist."""
        if part == "canvas" and component_id is None:
            return {"part": part, **self.canvas_listing_state()}
        if part == "canvas":
            entry = self.components.get(component_id or "")
            if entry is None:
                ids = list(self.components)[-_RECALL_ID_CAP:]
                raise RecallRefusedError(
                    f"no canvas component {component_id!r}", {"component_ids": ids}
                )
            composed = self.composition is not None and any(
                block.component_id == component_id for block in self.composition.blocks
            )
            return {
                "part": part,
                "component_id": component_id,
                "on_canvas": composed,
                **(
                    {"type": entry.get("type"), "title": CARD_WITHHELD}
                    if self._card_withheld(component_id or "")
                    else recalled_entry(entry)
                ),
            }
        key = "plans" if part == "plan" else "readings"
        turns = self._turns_read()
        holding = [number for number, t in enumerate(turns, start=1) if t.get(key)]
        if turn is None and holding:
            turn = holding[-1]
        if turn not in holding:
            raise RecallRefusedError(
                f"{'no turn' if turn is None else f'turn {turn}'} of this conversation "
                f"holds a {part}",
                {"turns": holding},
            )
        record = turns[turn - 1]
        if part == "plan":
            plans = [
                plan.with_run_status(runs or {})
                for plan in validated(
                    PlanRecord, record["plans"], reader="recall", what="plan record"
                )
            ]
            budget = _RECALL_TEXT_BUDGET // max(len(plans), 1)
            text = [plan.render(budget=budget) for plan in plans]
        else:
            readings = validated(
                SearchReading, record["readings"], reader="recall", what="search reading"
            )
            text = [render_readings(readings, budget=_RECALL_TEXT_BUDGET).text]
        return {"part": part, "turn": turn, "user": record["user"], "text": text}

    def add_to_turn(self, line: str, *, user_words: bool) -> None:
        """Add `line` to the turn's record as `(then: line)`, and to
        `turn.user_words` too when the user wrote it (an amendment, an
        answer). A switch's line names an option's label, which Search would
        read as scope the user stated, so it goes in the record only."""
        added = f"{ADDED_LINE}{line})"
        self.turn.user_message += added
        if user_words:
            self.turn.user_words += added

    def turn_cards_shown(self) -> list[dict[str, Any]]:
        """The cards the open turn made that the user still sees, once each, in
        landing order: each `turn.components` entry whose block is on the canvas,
        or every entry where the conversation holds its cards off the canvas
        (`auto_add`)."""
        on_canvas = set(_block_ids(self.composition)) if self.auto_add else None
        shown: dict[str, dict[str, Any]] = {}
        for card in self.turn.components:
            component_id = card.get("component_id")
            if component_id and (on_canvas is None or component_id in on_canvas):
                shown.setdefault(str(component_id), card)
        return list(shown.values())

    def turn_cards_described(self) -> list[dict[str, Any]]:
        """The cards the open turn's lines speak for: those it made (`turn_cards_shown`), and
        each card of an earlier turn on the canvas whose figures the turn read back for its
        reply (`TurnDraft.charted`)."""
        shown = self.turn_cards_shown()
        made = {card.get("component_id") for card in self.turn.components}
        on_canvas = set(_block_ids(self.composition)) if self.auto_add else None
        return shown + [
            card
            for card in self.turn.charted
            if (component_id := card.get("component_id")) is not None
            and component_id not in made
            and (on_canvas is None or component_id in on_canvas)
        ]

    def cards_answer(self) -> str:
        """The answer the record keeps for an open turn its cards answered, the
        agent closing with no text (`harness.studio.translate.translator`): the
        cards the user still sees (`turn_cards_shown`), by title, or by type
        where a card has none, within the conversation digest's bounds on a
        turn's cards (`HISTORY_CARD_CAP`, `HISTORY_CARD_TITLE_BYTE_CAP`), for a
        later turn's model to read."""
        cards = self.turn_cards_shown()
        names = [
            cut_text(
                str(card.get("title") or f"a {card.get('type') or 'card'}"),
                HISTORY_CARD_TITLE_BYTE_CAP,
            )
            for card in cards[:HISTORY_CARD_CAP]
        ]
        more = len(cards) - len(names)
        listed = "; ".join(names) + (f"; and {more} more" if more else "")
        return f"Answered with the cards drawn: {listed}."

    def close_turn(
        self,
        *,
        final_text: str,
        error: str | None = None,
        match_notes: str | None = None,
        basis_line: str | None = None,
        held_line: str | None = None,
        new_question: str | None = None,
        reply_shown: bool = True,
        user_display: str | None = None,
        shown_answer: str | None = None,
    ) -> None:
        """Append the turn's record, once, since the resume protocol can end a
        turn from more than one code path. A turn recorded with an `error`
        drops its pending interrupts: no pause is left to answer, so
        `/interrupt` answers 404. The record names the turn's `trace_id` and
        its `usage` as they stand at the close, so the store, which writes the
        turn's `TURN_LOG_EVENT` line and `turn` outcome once the write that
        commits the record lands (`harness.turn.conversation.store.store.StudioStore`), names
        this turn even after `begin_turn` has moved on. A record that cannot
        be built is replaced by a minimal one (`turn`, `user`, `assistant`,
        the close's own `error` code when it has one, `trace_id` and `usage`).

        `match_notes` (`harness.cards.records.text.loose_match_notes`),
        `basis_line` (`harness.cards.records.chips.basis_line`) and `held_line`
        (`harness.cards.records.text.held_back_line`) are the text the code
        appends to the reply after the model's `final_text`, in that order.
        The record keeps each under its own key, beside the answer, so the
        conversation digest (`harness.turn.conversation.digest.history_turn`) shows a later turn's
        model the answer alone, and that model has no text of the code's own to copy.

        `new_question` is the user's words for a turn that ended with its
        plan card set aside, since the user typed a different question on
        it. The record keeps them as `new_question`, with `ended_by` set to
        `NEW_QUESTION`, and the conversation digest tells a later turn's
        model the plan was set aside (`history_turn`).

        A turn whose stream sent no `message.complete` (`reply_shown` false)
        keeps `final_text` for later turns' models and is marked
        `reply_shown: false`, so a state read gives its reply as empty.
        `shown_answer` is the text `message.complete` began with where it differs
        from the answer a later turn's model reads, as for a turn its cards answered
        (`ConversationState.cards_answer`): a state read gives it in place of
        `final_text`.
        `user_display` is the line a state read shows as the user's message
        where the record's `user` line is written for a model, such as a
        unit change naming its spec_id (`harness.studio.edit.events`).

        The record's `usage` names the stop and fallback of the request that
        closes the turn (`harness.turn.budget.current_turn_budget`, read by
        `TurnUsage.note_budget`), whichever path closes it. Both are None
        when the request's model calls ran clean, whatever an earlier request
        of the turn noted at its pause. A request with no budget leaves them
        as they were."""
        if self.turn.recorded:
            return
        self.turn.usage.note_budget(current_turn_budget.get())
        record: dict[str, Any]
        try:
            record = self._turn_record(
                final_text=final_text,
                error=error,
                match_notes=match_notes,
                basis_line=basis_line,
                held_line=held_line,
            )
        except Exception as exc:
            # A record that cannot be built must not leave the turn open, since
            # every later turn would try to close it again and fail the same
            # way. The minimal record names no sources and keeps the close's
            # own code, so a turn that ended cleanly is not marked abandoned.
            logger.warning(
                "studio turn: the record of turn %d of conversation %s could not be built "
                "(%s); a minimal record with error=%s is kept",
                len(self.turns) + 1,
                self.conversation_id,
                type(exc).__name__,
                error,
                exc_info=True,
            )
            record = {
                # The turn's number as the digest counts turns.
                "turn": len(self.turns) + 1,
                "user": self.turn.user_message,
                "assistant": final_text,
            }
            if error:
                record["error"] = error
        # Kept on every record, the minimal one included, empty or not
        # (`earlier_decisions` reads it).
        record["price_decisions"] = lasting(self.turn.price_decisions)
        if self.turn.unit_defaults:
            record["unit_defaults"] = dict(self.turn.unit_defaults)
        if self.turn.money_shown and not error:
            record["money_shown"] = list(self.turn.money_shown)
        if self.turn.currencies:
            record["currencies"] = dict(self.turn.currencies)
        if new_question:
            record["ended_by"] = NEW_QUESTION
            record["new_question"] = new_question
        if not reply_shown:
            record["reply_shown"] = False
        if user_display:
            record["user_display"] = user_display
        if shown_answer is not None:
            record["shown_answer"] = shown_answer
        record["trace_id"] = self.trace_id
        record["usage"] = dataclasses.asdict(self.turn.usage)
        self.turns.append(record)
        self.carried_history = (
            {"turn": len(self.turns), **self.turn.carried}
            if self.turn.carried is not None and not error
            else None
        )
        self.turn.carried = None
        # Only once a record is appended, the minimal one included.
        self.turn.recorded = True
        if error:
            self.pending.clear()

    def mark_carry_lost(self, reason: str) -> None:
        """Keep `reason` as why the latest recorded turn carries no
        conversation, in `carried_history`'s place, for the next turn's
        chain reset (`carried_opening`) to log."""
        self.carried_history = {"turn": len(self.turns), "reset": reason}

    def _turn_record(
        self,
        *,
        final_text: str,
        error: str | None,
        match_notes: str | None,
        basis_line: str | None,
        held_line: str | None,
    ) -> dict[str, Any]:
        """The turn's full record, which `close_turn` appends. May raise, on a
        stored plan record that no longer validates, say."""
        record: dict[str, Any] = {
            "user": self.turn.user_message,
            "assistant": final_text,
        }
        # `user` can hold text a card change or a chip wrote itself, so the
        # user's own words go in `user_words`. Only `earlier_user_words` reads
        # that field. No model-facing digest does.
        if words := self.turn.user_words.strip():
            record["user_words"] = cut_words(words)
        if match_notes:
            record["match_notes"] = match_notes
        if basis_line:
            record["basis_line"] = basis_line
        if held_line:
            record["held_line"] = held_line
        if self.turn.components:
            record["cards"] = list(self.turn.components)
        if self.turn.approved:
            record["approved"] = list(self.turn.approved)
        if error:
            record["error"] = error
        if self.turn.plans:
            record["plans"] = list(self.turn.plans)
        if self.turn.applied_choice:
            record["applied_choice"] = dict(self.turn.applied_choice)
        if self.turn.card_change:
            record["card_change"] = dict(self.turn.card_change)
        # A source only the translator or the canvas found is read here too,
        # so a later turn's planner is shown it beside the ones a search
        # returned (`prior_ledger_state`).
        observed_at = datetime.now(UTC)
        plans = validated(PlanRecord, self.turn.plans, reader="close turn", what="plan record")
        sourced = [
            reading for plan in plans for reading in plan.source_readings(observed_at=observed_at)
        ]
        readings = [*self.turn.readings, *(reading.model_dump(mode="json") for reading in sourced)]
        if readings:
            record["readings"] = readings
            named = {skill for reading in readings for skill in reading.get("skills") or ()}
            if skills := {s: d for s, d in self.turn.skills.items() if s in named}:
                record["skills"] = skills
        # Keep the blocks of the sources the turn's plans used, of the series the
        # planner was asked for or its programs read, whether or not one compiled
        # (`TurnDraft.planned_specs`), without which a later turn's reading of one
        # has no parties, sides or unit to plan with, of the source
        # each windowed copy among them copies, and of the pin each input
        # alignment moved states (`PlanSource.aligned_from`): a later turn can
        # pin or fetch that source through `earlier_block`, and of the spec each
        # card the turn drew or redrew reads when its unit can change
        # (`harness.cards.units.card`), which a later turn's unit change reads. A block
        # can run to about 120 KB and the record is kept for the whole
        # conversation, so no other is kept but the block of each retrieval a
        # card change drew (`turn.identities`), and of the part each card's
        # default series stood for.
        identities = turn_identities(plans, held=self._held_identities())
        copied = copied_sources(
            [source for plan in plans for source in plan.sources],
            {**self._earlier_identities(), **identities},
        )
        used = (
            {
                spec_id
                for plan in plans
                for source in plan.sources
                for spec_id in (source.spec_id, *source.aligned_from)
            }
            | set(self.turn.planned_specs)
            | copied
            | self._unit_card_specs()
            | set(self.turn.identities)
        )
        # A later turn serves a part a read linked to a series here through
        # that series, a card drawn on the series offers its changes from the
        # series' block, and a change of its years or places reads the part
        # (`harness.studio.edit.change`), so the block of each linked
        # series and part is kept (`earlier_block`).
        used |= set(self.turn.unit_defaults)
        used |= {link["part"] for links in self.turn.unit_defaults.values() for link in links}
        specs = {spec_id: block for spec_id, block in self.turn.specs.items() if spec_id in used}
        if specs:
            record["specs"] = specs
        if identities:
            record["identities"] = {
                spec_id: recorded.model_dump(mode="json")
                for spec_id, recorded in identities.items()
            }
        return record

    def _unit_card_specs(self) -> set[str]:
        """The spec_id of each card the open turn drew or redrew that keeps a
        `UnitCard` (`CARD_UNIT_KEY`), a cut card that offers no change
        included."""
        specs: set[str] = set()
        for card in self.turn.components:
            entry = self.components.get(card.get("component_id") or "") or {}
            stored = entry.get(CARD_UNIT_KEY)
            if isinstance(stored, dict) and isinstance(stored.get("spec_id"), str):
                specs.add(stored["spec_id"])
        return specs

    def _held_identities(self) -> dict[str, RecordedIdentity]:
        """The open turn's `turn.identities` that validate, by spec_id."""
        held: dict[str, RecordedIdentity] = {}
        for spec_id, stored in self.turn.identities.items():
            try:
                held[spec_id] = RecordedIdentity.model_validate(stored)
            except ValidationError as exc:
                fields = render_validation_errors_without_input(exc, RecordedIdentity)
                logger.warning("skipping the stored identity of %s: %s", spec_id, fields)
        return held

    def take_identity(
        self,
        *,
        account: str | None,
        visitor: str | None,
        caller: str | None,
        surface: str | None = None,
    ) -> None:
        """Fill in who asks the turn where it recorded no one: `caller` for a
        turn with no caller, `surface` for a turn with no surface, and
        `account` and `visitor` for a turn that names neither, which the
        turn's later segments and its outcome observation then name as their
        user (`TurnUsage.user_id`)."""
        usage = self.turn.usage
        if usage.caller is None:
            usage.caller = caller
        if usage.surface is None:
            usage.surface = surface
        if usage.account is not None or usage.visitor is not None:
            return
        usage.account, usage.visitor = account, visitor

    def note_spec_use(self, use: SpecUse, spec_id: str) -> None:
        """Add `spec_id` to the turn's `fetched_specs` or `drawn_specs`, once."""
        specs = self.turn.usage.fetched_specs if use == "fetched" else self.turn.usage.drawn_specs
        if spec_id not in specs:
            specs.append(spec_id)

    def recorded_identity(self, spec_id: str) -> RecordedIdentity | None:
        """The identity `spec_id` hashes from, as this turn or an earlier one
        recorded it. None when none did.

        This turn's are those of the spec blocks its searches have returned
        so far and of the sources its plans have used. An earlier turn's
        are the ones `close_turn` stored. Every identity hashes to its
        spec_id (`turn.identities`), so which turn recorded it does not
        change it.
        """
        plans = validated(PlanRecord, self.turn.plans, reader="identity", what="plan record")
        recorded = turn_identities(plans, held=self._held_identities()).get(spec_id)
        if recorded is not None:
            return recorded
        for turn in reversed(self.turns):
            stored = (turn.get("identities") or {}).get(spec_id)
            if stored is not None:
                return RecordedIdentity.model_validate(stored)
        return None

    def _earlier_identities(self) -> dict[str, RecordedIdentity]:
        """The identities earlier turns stored (`close_turn`), by spec_id."""
        return {
            spec_id: RecordedIdentity.model_validate(stored)
            for turn in self.turns
            for spec_id, stored in (turn.get("identities") or {}).items()
        }

    def prior_ledger_state(self) -> dict[str, Any] | None:
        """The search readings of every earlier turn, for this turn's planner
        to render beside its own and pin from. None when no turn read any.

        `readings` holds them oldest first, each spec_id held by its newest
        reading only (`newest_per_spec_id`), as `SearchReading` JSON.
        `warnings` holds, for each spec_id a reading names as its own or as
        a candidate, the warnings of the part that named it and the candidate's own, as
        `harness.turn.slots.keys.ORCHESTRATOR_SPEC_WARNINGS_KEY` holds a turn's own; the newest
        reading that names a spec_id decides. `spec_ids` lists the spec_ids
        `earlier_block` resolves. No block is included. A pin or a fetch
        reads one through `earlier_block`. `price_decisions` holds those
        turns' lasting decisions on prices and `unit_defaults` the links of
        each series a fetch or a card change served by default
        (`earlier_decisions`), and `currencies` route 7's currencies
        of each dataset those turns read them for (`earlier_currencies`), each left out
        when empty. `money_shown` holds the units of money the newest turn that showed
        any used (`TurnDraft.money_shown`), left out when none did.
        `prices_before_decisions` is `True` in a conversation holding a turn
        recorded before then (`prices_before_decisions`), left out otherwise.
        `skills`, present when any is stored, holds the description of each
        skill a kept reading names, by skill id, the newest turn's deciding.
        """
        readings, blocks, warnings = self._earlier_ledger()
        decisions, defaults = self.earlier_decisions()
        before = self.prices_before_decisions()
        currencies = self.earlier_currencies()
        shown = next(
            (held for turn in reversed(self.turns) if (held := turn.get("money_shown"))), None
        )
        if not (readings or decisions or defaults or before or currencies or shown):
            return None
        kept = newest_per_spec_id(readings)
        named = {skill for reading in kept for skill in reading.skills}
        described: dict[str, str] = {}
        for turn in self.turns:
            described.update(turn.get("skills") or {})
        ledger: dict[str, Any] = {
            "readings": [r.model_dump(mode="json") for r in kept],
            "warnings": warnings,
            "spec_ids": list(blocks),
            **({"price_decisions": decisions} if decisions else {}),
            **({"unit_defaults": defaults} if defaults else {}),
            **({"currencies": currencies} if currencies else {}),
            **({"money_shown": shown} if shown else {}),
            **({PRICES_BEFORE_DECISIONS: True} if before else {}),
        }
        if skills := {s: d for s, d in described.items() if s in named}:
            ledger["skills"] = skills
        return ledger

    def earlier_decisions(
        self,
    ) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]]:
        """The earlier turns' lasting decisions on prices, oldest first, a
        `user` decision replacing any other
        (`harness.cards.units.price_decisions.merged_decisions`), and the
        links of each series a `fetch` or a card change served by default in
        them (`unit_defaults`). A turn record with no `price_decisions` holds
        none, and marks the conversation (`prices_before_decisions`). A pick stored with no
        place among the user's words comes after those of its turn (`placed`)."""
        decisions: dict[str, dict[str, Any]] = {}
        defaults: dict[str, list[dict[str, Any]]] = {}
        spoken = 0
        for turn in self.turns:
            spoken += bool(turn.get("user_words"))
            held = turn.get("price_decisions")
            if isinstance(held, Mapping):
                decisions = merged_decisions(decisions, placed(held, after=(spoken, 0)))
            defaults = merged_links(defaults, turn.get("unit_defaults") or {})
        return decisions, defaults

    def earlier_currencies(self) -> dict[str, list[dict[str, Any]]]:
        """Route 7's currencies of each dataset the earlier turns read them for, by
        dataset id (`TurnDraft.currencies`), the newest turn's deciding."""
        currencies: dict[str, list[dict[str, Any]]] = {}
        for turn in self.turns:
            held = turn.get("currencies")
            if isinstance(held, Mapping):
                currencies.update({str(k): list(v) for k, v in held.items() if isinstance(v, list)})
        return currencies

    def held_currencies(self) -> HeldCurrencies:
        """Route 7's currencies of each dataset the conversation read them for, the
        earlier turns' and the open turn's (`earlier_currencies`, `turn.currencies`), as
        `harness.turn.slots.units.held_currency_offers` reads them in a turn."""
        return held_currency_map({**self.earlier_currencies(), **self.turn.currencies})

    def prices_before_decisions(self) -> bool:
        """Whether the conversation holds a turn record with no
        `price_decisions`: what such a turn served its parts in is not
        recorded, so no part of the conversation is served in a default unit
        (`harness.turn.price_gate.serve_part`). Turn records last for the
        conversation's life, so the mark lasts as long."""
        return any(not isinstance(turn.get("price_decisions"), Mapping) for turn in self.turns)

    def _held_block(self, spec_id: str) -> dict[str, Any] | None:
        """The block of `spec_id` the open turn or the newest earlier turn's
        record holds, `None` when none does."""
        block = self.turn.specs.get(spec_id)
        if isinstance(block, dict):
            return block
        for turn in reversed(self.turns):
            block = (turn.get("specs") or {}).get(spec_id)
            if isinstance(block, dict):
                return block
        return None

    def held_definition(self, spec_id: str) -> dict[str, Any] | None:
        """The identity version 2 definition on record for the dataset `spec_id`, which
        a part's decisions on prices are keyed by
        (`harness.cards.units.price_decisions.part_key`), as
        `harness.turn.slots.units.definitions_on_record` looks one up in a turn: the
        version 2 identity a search or plan of the conversation recorded for it
        (`recorded_identity`), the definition a stored version 1 dataset was converted
        to among them (`harness.turn.conversation.store.convert`). A version 1 id the
        conversion moved reads the definition of the `/v2` dataset it became
        (`aliases`), as a converted card's stored version names its dataset by its
        version 1 id. `None` when none did."""
        recorded = self.recorded_identity(self.aliases.get(spec_id, spec_id))
        if recorded is None or not is_version_2(recorded.identity):
            return None
        return dict(recorded.identity)

    def unit_defaults(self) -> dict[str, list[dict[str, Any]]]:
        """The links of each series a `fetch` or a card change served by
        default, over the conversation: the earlier turns' and the open turn's
        (`harness.turn.slots.units.unit_defaults`)."""
        return merged_links(self.earlier_decisions()[1], self.turn.unit_defaults)

    def price_decision(self, spec_id: str) -> dict[str, Any] | None:
        """The decision on the prices of the part `spec_id` stands for
        (`decision_keys`), read by each identity with `spec_id` beside it,
        as `harness.turn.slots.units.spec_price_decision` reads a turn's, by
        the one read rule (`harness.cards.units.price_decisions.read_decision`)."""
        earlier = self.earlier_decisions()[0]
        for key in decision_keys(
            [spec_id], self._held_block, self.unit_defaults(), definition_of=self.held_definition
        ):
            held = read_decision(
                self.turn.price_decisions,
                earlier,
                keys=[key, spec_id],
                key_of=lambda raw: part_key(
                    raw, block=self._held_block(raw), definition_of=self.held_definition
                ),
            )
            if held is not None:
                return held[0]
        return None

    def user_prices(self, spec_ids: Iterable[str], unit: UnitChoice) -> None:
        """Write that the user picked `unit` for the parts `spec_ids` stand
        for this turn (`turn.price_decisions`,
        `harness.cards.units.price_decisions.decision_keys`), as
        `harness.turn.slots.units.user_prices` writes a turn's own."""
        keys = decision_keys(
            spec_ids, self._held_block, self.unit_defaults(), definition_of=self.held_definition
        )
        self.turn.price_decisions = merged_decisions(
            self.turn.price_decisions, {key: decided(unit, source="user") for key in keys}
        )

    def earlier_block(self, spec_id: str) -> dict[str, Any] | None:
        """The spec block an earlier turn stored for `spec_id`
        (`earlier_blocks`)."""
        return self.earlier_blocks()(spec_id)

    def earlier_blocks(self) -> Callable[[str], dict[str, Any] | None]:
        """A lookup of the spec block an earlier turn stored for a spec_id,
        over an index of the earlier turns built once, here.

        The block is decided by the newest reading that names the spec_id;
        None when that reading's turn stored none. A spec_id no reading
        names, a series a read served a part through, reads the block of the
        newest turn that linked it (`unit_defaults`), so a card drawn on it
        offers its changes.

        A reading whose requested window is `latest` contributes no block,
        since the latest year may have moved and a pin of it is confirmed by
        a fresh search. A reading with no stored block, such as a source
        only the translator found or a spec_id no plan or program of its turn read,
        contributes none either.
        """
        readings, blocks, _ = self._earlier_ledger()
        read = {reading.spec_id for reading in readings} | blocks.keys()
        linked: dict[str, dict[str, Any]] = {}
        for turn in self.turns:
            specs = turn.get("specs") or {}
            for spec_id in turn.get("unit_defaults") or {}:
                if spec_id not in read and isinstance(block := specs.get(spec_id), dict):
                    linked[spec_id] = block

        def lookup(spec_id: str) -> dict[str, Any] | None:
            return blocks.get(spec_id) if spec_id in read else linked.get(spec_id)

        return lookup

    def _earlier_ledger(
        self,
    ) -> tuple[list[SearchReading], dict[str, Any], dict[str, list[dict[str, Any]]]]:
        """Every earlier turn's readings oldest first, and the block and
        warnings the newest reading naming each spec_id decides
        (`prior_ledger_state`, `earlier_block`)."""
        readings: list[SearchReading] = []
        blocks: dict[str, Any] = {}
        warnings: dict[str, list[dict[str, Any]]] = {}
        for turn in self.turns:
            stored = turn.get("specs") or {}
            for reading in validated(
                SearchReading, turn.get("readings") or (), reader="ledger", what="search reading"
            ):
                readings.append(reading)
                for spec_id in named_spec_ids(reading):
                    block = stored.get(spec_id)
                    if block is None or reading.requested_window_kind == "latest":
                        blocks.pop(spec_id, None)
                    else:
                        blocks[spec_id] = block
                    warnings[spec_id] = [
                        w.model_dump(mode="json") for w in reading.warnings_of(spec_id)
                    ]
        return readings, blocks, warnings

    @property
    def awaiting_answer(self) -> bool:
        """Whether the turn is paused on an interrupt that `/interrupt` can
        still answer. Excludes an entry already resuming under a segment: a
        turn whose client left mid-resume runs, and a retry of the same
        answer carries it on."""
        return any(p.resuming_segment is None for p in self.pending.values())

    def drop_resuming(self, segment_id: str) -> None:
        """Remove every pending entry marked as resuming under
        `segment_id`. Called at that segment's end, win or lose (done,
        stream-fatal error, cancel, reject). A crash, and a client that
        left while the segment ran, leave a resuming entry behind, for a
        retry of the same answer to carry the turn on."""
        self.pending = {
            interrupt_id: p
            for interrupt_id, p in self.pending.items()
            if p.resuming_segment != segment_id
        }

    def record_approved(self, frame: PlanApproved) -> None:
        """Keep `frame` among the turn's approved plans (`turn.approved`),
        unless the turn already holds one of its plan revision."""
        if any(kept.get("revision") == frame.revision for kept in self.turn.approved):
            return
        self.turn.approved.append(frame.model_dump(mode="json", exclude_none=True))

    def start_plan_lineage(self) -> None:
        """Forget the plan version ids given out and the choice labels the
        turn's switches kept. The next plan card is the first of a new line, as
        at a turn's start and at a second `plan` call in one turn."""
        self.plan_version_ids.clear()
        self.latest_plan_version = None
        self.turn.choice_baseline = {}

    def begin_turn(
        self,
        usage: TurnUsage | None = None,
        *,
        trace_id: str | None = None,
        history: HistorySettings = DIGEST_HISTORY,
    ) -> None:
        """Reset per-turn wire state. Abandons any pending interrupt: a fresh
        turn.request on a paused conversation ends the pause. `usage` names
        who asks the new turn, and `trace_id` is its id, minted here when not
        given. The turn's history arm is fixed here from `history`, the
        process's `STUDIO_HISTORY` setting (`harness.studio.runner.StudioRunner`),
        `digest` when not given (`fix_history`), and every later segment of the
        turn keeps it. A previous turn this closes as `abandoned`
        keeps its own trace id and usage, and its record rides the new turn's
        claim save, whose commit writes its line
        (`harness.turn.conversation.store.store.StudioStore.save`). It opens no span. The
        owner of the segment the claim starts opens that segment's
        (`harness.studio.stream.stream`).

        A turn with a cursor whose stream's closing write failed is recorded
        before this, by the load that finds its cursor closed
        (`harness.turn.conversation.store.store.StudioStore.load`). An Edit Card turn has no
        cursor, so one whose stream sent its ending frame and whose closing
        write then failed is recorded `abandoned` here, where its stream
        said otherwise."""
        self.turn_index += 1
        self.seq = 0
        self.pending.clear()
        self.start_plan_lineage()
        if self.turn_index > 1 and not self.turn.recorded:
            # The previous turn never reached a terminal frame (an abandoned
            # pause, or a death no code path recorded). Its record keeps
            # what was asked, with the error marked as abandoned. It closes
            # before the new trace id is minted, so it names its own.
            self.close_turn(final_text=self.turn.final_text, error="abandoned")
        self.trace_id = trace_id if trace_id is not None else wire_id("tr")
        self.turn = TurnDraft(usage=usage if usage is not None else TurnUsage())
        self.turn.usage.trace_id = self.trace_id
        self.turn.usage.started_at = datetime.now(UTC).isoformat()
        self.turn.usage.turn = self.turn_index
        self.fix_history(history)

    def fix_history(self, history: HistorySettings) -> None:
        """Fix the open turn's history arm on its usage. Under
        `STUDIO_HISTORY=split` the turn takes the arm stored with the
        conversation, which this stores first when none is (`history_arm`),
        so a later change of the share moves no conversation already
        assigned. Under `digest` or `full` the turn takes that arm and the
        stored one is left as it is."""
        usage = self.turn.usage
        if history.studio_history == "split" and self.history_assignment is None:
            self.history_assignment = {
                "arm": history_arm(
                    self.conversation_id, full_share=history.studio_history_full_share
                ),
                "turn": self.turn_index,
            }
        stored = self.history_assignment
        usage.history_arm = stored["arm"] if stored is not None else None
        usage.history_assigned_turn = stored["turn"] if stored is not None else None
        if history.studio_history == "split":
            usage.history, usage.history_mode = usage.history_arm, "split"
        else:
            usage.history, usage.history_mode = history.studio_history, "forced"
        usage.history_chain = None
        usage.carried_tokens = None

    def next_seq(self) -> int:
        value = self.seq
        self.seq += 1
        return value


class RecallRefusedError(Exception):
    """`ConversationState.recall_part`'s target does not exist. `legal` maps
    what it can be set to, by argument, to the values it accepts."""

    def __init__(self, message: str, legal: dict[str, list[Any]]) -> None:
        super().__init__(message)
        self.legal = legal


def renew_lease_now(conversation: ConversationState) -> None:
    """Have the stream running on `conversation` renew its lease at once
    (`ConversationState.renew_now`), so the renewal reports a Stop or a lost
    lease now. A no-op when no stream runs here."""
    if conversation.renew_now is not None:
        conversation.renew_now.set()


# How a request that let go of its claim before its stream started let go
# (`record_unstreamed_span`).
type UnstreamedStatus = Literal["not_started", "failed", "cancelled"]


def record_unstreamed_span(
    conversation_id: str,
    *,
    trace_id: str,
    status: UnstreamedStatus,
    usage: TurnUsage | None = None,
) -> None:
    """Record a zero-length `turn.segment` span on `trace_id` with `status`,
    for a request that let go of its claim before its stream started:
    refused before or after its claim save committed (`not_started`, level
    `WARNING`), or failed (`failed`, level `ERROR`) or cancelled
    (`cancelled`, level `WARNING`) after it. It carries the user and tags of
    `usage` and, as every segment span, no input or output. A stream's own
    span is its owner's (`harness.studio.stream.stream`)."""
    end_turn_segment(
        start_turn_segment(
            trace_id,
            session_id=conversation_id,
            user_id=usage.user_id if usage is not None else None,
            tags=usage.tags if usage is not None else (),
            trace_metadata=usage.trace_metadata if usage is not None else None,
        ),
        status=status,
        level="ERROR" if status == "failed" else "WARNING",
    )


def recorded_reply(record: Mapping[str, Any]) -> str:
    """The reply a turn record holds, as its `message.complete` sent it: the answer
    the user was shown and the text the code appended to it, in that order
    (`ConversationState.close_turn`)."""
    shown = record["shown_answer"] if "shown_answer" in record else record.get("assistant")
    parts = [shown, record.get("match_notes"), record.get("basis_line"), record.get("held_line")]
    return "\n\n".join(part for part in parts if part)


def next_manifest(
    previous: CompositionManifest | None,
    blocks: list[CompositionBlock],
    *,
    actor: CompositionActor,
    layout_hints: Any = INHERIT,
) -> CompositionManifest:
    """The next composition revision: `previous`'s own id and revision+1
    when there is a previous manifest; otherwise revision 1 under a freshly
    minted id. `layout_hints` defaults to inheriting the previous
    manifest's; pass a value (including None) to overwrite, since the user
    route must distinguish "preserve" from "clear".
    """
    if layout_hints is INHERIT:
        layout_hints = previous.layout_hints if previous else None
    composition_id = previous.composition_id if previous else wire_id("cps")
    return CompositionManifest(
        composition_id=composition_id,
        revision=(previous.revision + 1) if previous else 1,
        actor=actor,
        blocks=blocks,
        counts=_recount(blocks),
        layout_hints=layout_hints,
    )


def _block_ids(composition: CompositionManifest | None) -> list[str]:
    return [block.component_id for block in composition.blocks] if composition else []


def block_index(composition: CompositionManifest | None, component_id: str) -> int | None:
    """The position of `component_id`'s block in `composition`, or `None`
    when there is no composition or no block there names it. The
    membership check `replace_block` makes."""
    if composition is None:
        return None
    return next(
        (i for i, block in enumerate(composition.blocks) if block.component_id == component_id),
        None,
    )


def land_component(
    conversation: ConversationState,
    component: dict[str, Any],
    *,
    intent: dict[str, Any] | None = None,
    unit_card: dict[str, Any] | None = None,
    lineage: CardLineage | None = None,
    plan: PlanLink | None = None,
    part: str | None = None,
    plan_step: PlanStepRef | None = None,
    record: CardRecord | None = None,
) -> Literal["created", "held"]:
    """Land `component` on `conversation`'s canvas. `harness.studio.translate`
    calls this at drain time for a write `make_charts` stamped through
    `RecordingExecutor.land_component`, inside the store's canvas write
    (`StudioStore.change_canvas`), where `conversation` is a copy of the live
    state whose `composition` is the canvas as stored.

    Always records the component's digest entry
    (`conversation.components`), so a card is findable by `recall` and the
    canvas views whether or not it lands a block, and for a card
    `make_charts` wrote from `intent`, that intent with the revision it
    was drawn as (`canvas_cards`), and for a card whose unit can change, its
    `unit_card` (`harness.cards.units.card.UnitCard.as_json`), and for a card drawn
    on a plan step's frame, its `plan` (`PLAN_LINK_KEY`), and for a card cut to some of
    its members or drawn in an order its user asked for, its `record` (`CARD_RECORD_KEY`). `auto_add=False` means
    there is no block to append: the component still streams to the
    client, but nothing here composes for it, and the return is `"held"`.
    Otherwise a new block is appended and the return is `"created"`.

    Either way a `turn.components` entry records it, carrying `window` when
    the digest entry resolved one (the `time` of `_digest_shows`) and the
    partial and projected runs of the card and of the manifests of its frame's
    `lineage` (`card_runs`), which the reply's closing line and projection
    chip read (`harness.cards.records.text.held_back_line`), and the datasets the card
    draws (`card_reads`), by `part`, the spec_id its frame was fetched by, or its
    `lineage`, and the plan step its frame came from (`plan_step`), which the basis line
    reads (`harness.cards.records.chips.basis_line`).
    `close_turn` folds it into `conversation.turns`, in landing order, where
    the conversation digest reads it without the runs.

    A canvas that already holds the component's block gets no second one
    and the return is `"created"`. `StudioStore.change_canvas` runs it once
    per committed write.
    """
    entry = digest_entry(component)
    if intent is not None:
        entry[DRAWN_CARD] = {"intent": intent, "revision": int(component["revision"])}
    if unit_card is not None:
        entry[CARD_UNIT_KEY] = unit_card
    if plan is not None:
        entry[PLAN_LINK_KEY] = dict(plan)
    if record is not None:
        keep_card_record(entry, record)
    conversation.components[component["component_id"]] = entry
    conversation.turn.components.append(
        turn_component_entry(
            component_id=component["component_id"],
            type=component["type"],
            title=block_title(component),
            action="created",
            window=entry.get("time"),
            runs=card_runs(component, lineage),
            reads=card_reads(part, lineage),
            plan_step=plan_step,
        )
    )
    if not conversation.auto_add:
        return "held"
    previous = conversation.composition
    if block_index(previous, component["component_id"]) is not None:
        return "created"
    blocks = [block.model_copy(deep=True) for block in previous.blocks] if previous else []
    blocks.append(
        CompositionBlock(
            component_id=component["component_id"],
            revision=component["revision"],
            type=component["type"],
            title=block_title(component),
            pinned=False,
        )
    )
    conversation.composition = next_manifest(previous, blocks, actor=CompositionActor.MODEL)
    return "created"


class CardRemoval(NamedTuple):
    """What `remove_cards` did: the ids it took off, in canvas order; the
    named ids the conversation never held; the pinned ids it left on the
    canvas, in canvas order; and the title of each card taken off or kept, a
    withheld card's left out (`ConversationState.withdrawn`)."""

    removed: list[str]
    missing: list[str]
    kept_pinned: list[str]
    titles: dict[str, str]


def remove_cards(
    conversation: ConversationState, component_ids: list[str], *, all_cards: bool
) -> CardRemoval:
    """Take unpinned blocks off `conversation`'s canvas: the named ones, or
    every unpinned block when `all_cards`. A pinned block stays, since only
    the user unpins a card, and is named back in `kept_pinned` when the call
    named it or set `all_cards`. A card already off the canvas is neither
    removed nor missing. A removal marks the stream as owing a report
    (`ConversationState.take_unreported_removal`). `make_remove_cards` runs
    it inside the store's canvas write, on the canvas as stored."""
    previous = conversation.composition
    blocks_now = previous.blocks if previous is not None else []
    named = set(component_ids)
    targeted = [b for b in blocks_now if all_cards or b.component_id in named]
    removed = [b.component_id for b in targeted if not b.pinned]
    kept_pinned = [b.component_id for b in targeted if b.pinned]
    titles = {
        b.component_id: cut_text(b.title, TITLE_BYTE_CAP)
        for b in targeted
        if not conversation._card_withheld(b.component_id)
    }
    present = _block_ids(previous)
    missing = [
        cid
        for cid in dict.fromkeys(component_ids)
        if cid not in present and cid not in conversation.components
    ]
    if removed and previous is not None:
        blocks = [
            block.model_copy(deep=True)
            for block in previous.blocks
            if block.component_id not in removed
        ]
        conversation.composition = next_manifest(previous, blocks, actor=CompositionActor.MODEL)
        conversation.mark_removal_unreported()
    return CardRemoval(removed, missing, kept_pinned, titles)


def replace_block(
    conversation: ConversationState,
    *,
    old_component_id: str,
    component: dict[str, Any],
    rewrite: Callable[[str, str], str | None] | None = None,
    unit: bool = False,
) -> bool:
    """Swap the named card's block for `component`, in place. The new block
    keeps the old one's `pinned` flag and card meta (`CardMeta`, the user's
    note and labels), and a layout hint naming the old card names the new one
    in its place, so nothing on the canvas stays on the old id.

    `rewrite` rewrites the kept meta's subtitle, description and axis labels,
    each by name, for a card changed in place: a unit change names the new
    unit where they named the old (`harness.cards.units.moves.retitled`), and a
    change of years or places drops the words that may name the old ones
    (`harness.studio.edit.titles.changed_meta`). `unit` marks a unit change: a
    `comparison` hint, which aligns its members' units, drops the card, and a
    hint left with fewer than two members goes with it. A `row` hint keeps
    the card.

    True iff the canvas shows `component` in the slot: a block was
    replaced, or the canvas already held `component`'s block. A card that
    was never composed (auto_add=false, or removed since) has no block to
    swap. The Edit Card route's recreate and a card's unit change
    (`harness.studio.edit`) name the existing component_id whose slot the
    new component takes over, inside the store's canvas write.
    """
    previous = conversation.composition
    index = block_index(previous, old_component_id)
    if previous is None or index is None:
        # A canvas that already shows the new block reads the swap done.
        return block_index(previous, component["component_id"]) is not None
    new_id = component["component_id"]
    blocks = [block.model_copy(deep=True) for block in previous.blocks]
    meta = blocks[index].meta
    if meta is not None and rewrite is not None:
        meta = meta.model_copy(
            update={
                name: rewrite(name, text)
                for name in ("subtitle", "description", "x_label", "y_label")
                if isinstance(text := getattr(meta, name), str)
            }
        )
    blocks[index] = CompositionBlock(
        component_id=new_id,
        revision=int(component["revision"]),
        type=component["type"],
        title=block_title(component),
        pinned=blocks[index].pinned,
        meta=meta,
    )
    hints = previous.layout_hints
    if hints is not None:
        hints = [
            hint.model_copy(update={"members": members})
            for hint in hints
            if len(members := _swapped_members(hint, old_component_id, new_id, unit=unit)) >= 2
        ]
    conversation.composition = next_manifest(
        previous, blocks, actor=CompositionActor.MODEL, layout_hints=hints
    )
    return True


def _swapped_members(hint: LayoutHint, old_id: str, new_id: str, *, unit: bool) -> list[str]:
    """`hint`'s members with `old_id` named `new_id`, or left out of a
    `comparison` hint when `unit` marks a unit change."""
    if unit and hint.type is LayoutHintType.COMPARISON:
        return [member for member in hint.members if member != old_id]
    return [new_id if member == old_id else member for member in hint.members]


def _recount(blocks: list[CompositionBlock]) -> CompositionCounts:
    tallies = {"stats": 0, "charts": 0, "tables": 0, "notes": 0}
    for block in blocks:
        key = _COUNT_KEYS.get(block.type)
        if key is not None:
            tallies[key] += 1
    return CompositionCounts(all=len(blocks), **tallies)
