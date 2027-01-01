"""Per-conversation studio state and the composition manifest rules.

A composition changes only through the manifest helpers here, `apply_operations` for the user's
mutations and `next_manifest` for every new revision. `Segment` is the durable lease that keeps at
most one instance streaming a conversation.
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

# The canvas views' bounds, in serialised JSON bytes, so a non-ASCII character counts as its escape.
# A factored fact summary runs about 600 bytes and 150 more a series, so its cap fits a chart of
# about twenty.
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
# The bounds of `recall(part="canvas")`'s listing. Studio keeps where each card sits on the client,
# so the manifest's order is not the order the user sees and no card states a place.
#
# A turn draws at most `BUDGETS["make_charts"] * MAX_CHARTS_PER_CALL` cards, which must stay under
# `_LISTING_COMPACT_CAP` so that every card of this turn is named.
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
_SUMMARY_WRAPPER_BYTES = 192
CANVAS_SUMMARY_MAX_BYTES = _SUMMARY_WRAPPER_BYTES + BLOCK_ID_BYTES + _FULL_ENTRY_BYTES
# The conversation digest's bounds. Past any of them, the orchestrator can `recall`.
_HISTORY_TURN_CAP = 10
_HISTORY_TEXT_CAP = 280
_HISTORY_ANSWER_CAPS = (_HISTORY_TEXT_CAP, _HISTORY_TEXT_CAP // 2, 0)
# The most tokens a carried conversation may have on the `full` history arm, as the largest input
# plus output any call in it reported. Past it the next turn opens a fresh chain from the digest.
CARRIED_HISTORY_TOKEN_CAP = 60_000

# The most characters of the user's words a turn record keeps and the card guess and session title
# read, so a pasted document is not copied into the turns after it.
USER_WORDS_MAX_CHARS = 1000

# The most questions kept for the title. A question can point back further than the few before it,
# as "go back to the first one" does.
TITLE_QUESTIONS_KEPT = 10


def cut_words(words: str) -> str:
    """Past `USER_WORDS_MAX_CHARS` only the two ends, since the question can sit at either: ahead of
    a pasted document, or after the recap that opens a continued conversation's first message.
    """
    words = words.strip()
    if len(words) <= USER_WORDS_MAX_CHARS:
        return words
    end = (USER_WORDS_MAX_CHARS - 3) // 2
    return f"{words[:end]} … {words[-end:]}"


# The previous turn closed `done` on the `full` arm, and the write that would have stored its record
# and carry failed.
CHAIN_RESET_CLOSE_FAILED = "close_failed"
type RecallPart = Literal["plan", "readings", "canvas"]
# In characters, which a turn's plans share. `_RECALL_ID_CAP` is the most component ids a refusal
# lists.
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
    """Apply mutations to local copies. They are transactional: the first invalid operation refuses
    the whole request with nothing applied.
    """
    blocks = [block.model_copy(deep=True) for block in manifest.blocks] if manifest else []
    layout_hints = manifest.layout_hints if manifest else None
    for operation in operations:
        if isinstance(operation, SetLayoutHintsOp):
            layout_hints = operation.layout_hints
            continue
        if isinstance(operation, AddOp):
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
            # Presentation-only fields the platform intent cannot store.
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
    conversation_id: str
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    turn_index: int = 0
    # The next frame number. A claim sets it to the start of the block it reserved, and the stream's
    # writes store it.
    seq: int = 0
    trace_id: str = ""
    pending: dict[str, PendingInterrupt] = field(default_factory=dict)
    plan_version_ids: dict[int, str] = field(default_factory=dict)
    latest_plan_version: int | None = None
    composition: CompositionManifest | None = None
    # The durable lease on the active stream, `None` when no segment is live.
    segment: Segment | None = None
    # Setting it makes the running stream's heartbeat renew the lease at once, so a Stop or a lost
    # lease reaches the stream without waiting for the next beat.
    renew_now: asyncio.Event | None = None
    # Reset per turn.
    auto_add: bool = True
    # What the latest request declared the client renders. Stored, so a resume on another instance
    # asks in the same forms.
    client_features: frozenset[ClientFeature] = field(default_factory=frozenset)
    # Digest entries for every component this conversation streamed, by component id.
    components: dict[str, dict[str, Any]] = field(default_factory=dict)
    # The write token of each component this conversation created. A bearer secret, so it is kept
    # apart from `components`, which feeds the digests, recall and telemetry, and out of repr. A
    # component with no token here was not created by this conversation, so an edit recreates it
    # instead of revising.
    write_tokens: dict[str, str] = field(default_factory=dict, repr=False)
    # One per user answer to a plan interrupt, whatever the graph does with it next.
    approvals: list[ApprovalRecord] = field(default_factory=list)
    # One record per completed turn. Every key but `user` and `assistant` is optional. `specs` has
    # the blocks a later turn can pin or fetch, and `identities` the `RecordedIdentity` of each
    # source, both by spec_id.
    turns: list[dict[str, Any]] = field(default_factory=list)
    # MCP calls that have timed out in this conversation, by tool and arguments and not by tool
    # alone: two different calls timing out say the service is slow, and the same call twice says
    # the wait bought nothing. Not reset per turn, since a repeat turns apart means the same.
    timed_out_calls: set[str] = field(default_factory=set)
    # The user's licence to read partly reported and projected years, as JSON, `None` until a turn's
    # words set one. It is not reset per turn, and no model reads it.
    licence: dict[str, Any] | None = None
    # The session's title as the harness last wrote it. A name the reader types is the client's and
    # is not known here.
    title: str | None = None
    # The last turn that finished its work on `title`, whether it wrote one or kept it, so a turn
    # carried on after its client left does not repeat it.
    title_turn: int | None = None
    # As `{"turn", "words"}`, oldest first. `turn` is 0 for one asked before the session began, in
    # the conversation it continues.
    title_questions: list[dict[str, Any]] = field(default_factory=list)
    # On the `full` history arm, `{"turn", "history", "tokens", "model"}` as the latest closed
    # turn's reply left it. `None` when that turn had no conversation to carry or closed on an
    # error, which breaks the chain. A turn whose carry was lost for a known reason leaves `{"turn",
    # "reset"}`. It is the one stored copy, which the next turn's inputs name by reference.
    carried_history: dict[str, Any] | None = None
    # The arm `STUDIO_HISTORY=split` assigned and the turn that assigned it, `{"arm", "turn"}`. A
    # forced `STUDIO_HISTORY` leaves it as it is.
    history_assignment: dict[str, Any] | None = None
    # Each version 1 dataset id to the `/v2` dataset its conversion replaced it with. Read only
    # where an id enters from outside the harness's state.
    aliases: dict[str, str] = field(default_factory=dict)
    # Each withdrawn dataset version an earlier turn used, `{"from", "until", "cards"}` by
    # `CitedVersion.key`: the first turn that used it (`None` where only a card names it), the turn
    # that learnt of the withdrawal, and the cards drawn from it. The history and canvas views leave
    # out what may state its figures.
    withdrawn: dict[str, dict[str, Any]] = field(default_factory=dict)
    # Whether the records have `/v2` datasets only. `StudioStore.load` converts a conversation
    # stored without it.
    converted: bool = True
    turn: TurnDraft = field(default_factory=TurnDraft)

    def note_withdrawn(self, key: str, uses: Sequence[CitedVersion]) -> None:
        """Note that the open turn learnt the version `key` was withdrawn."""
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
        """`turns` as a model may read them: one that may state a withdrawn version's figures keeps
        its question alone.
        """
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
            # The harness writes a card change's `user` line, which names the card by its title.
            change = turn.get("card_change")
            if change and (hidden or self._card_withheld(change["component_id"])):
                seen["user"] = CHANGE_WITHHELD
            read.append(seen)
        return read

    def _card_withheld(self, component_id: str) -> bool:
        return any(component_id in held["cards"] for held in self.withdrawn.values())

    def take_unreported_removal(self) -> bool:
        """Whether `remove_cards` changed the canvas since the last call. The stream then owes one
        `composition.updated`.
        """
        unreported, self.turn.removal_unreported = self.turn.removal_unreported, False
        return unreported

    def mark_removal_unreported(self) -> None:
        """Mark a removal as owed to the stream: a new one, or one whose `composition.updated` was
        lost to a write that raised.
        """
        self.turn.removal_unreported = True

    def _canvas_rank(self, focus: str | None = None) -> CanvasRank:
        """Rank the cards by the turn that last drew or revised each. `focus`, when it names a
        stored card, is kept apart from every group.
        """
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
        flags: dict[str, Any] = {}
        if component_id in rank.pinned_ids:
            flags["pinned"] = True
        if component_id not in rank.composed:
            flags["on_canvas"] = False
        if component_id in rank.turn_of:
            flags["turn"] = rank.turn_of[component_id]
        return flags

    def _view_block(self, rank: CanvasRank, component_id: str) -> dict[str, Any]:
        """One card in full. A withheld card states its type alone."""
        if self._card_withheld(component_id):
            return self._compact_entry(rank, component_id)
        return digest_block(component_id, self.components[component_id]) | self._view_flags(
            rank, component_id
        )

    def _compact_entry(self, rank: CanvasRank, component_id: str) -> dict[str, Any]:
        entry = self.components[component_id]
        return {
            "component_id": cut_text(component_id, BLOCK_ID_BYTES),
            "type": cut_text(str(entry.get("type")), BLOCK_TYPE_BYTES),
            "title": CARD_WITHHELD
            if self._card_withheld(component_id)
            else cut_text(str(entry.get("title")), TITLE_BYTE_CAP),
        } | self._view_flags(rank, component_id)

    def canvas_summary_state(self, *, focus: str | None = None) -> dict[str, Any] | None:
        """The canvas counts every turn opens with, and a card-scoped follow-up's focus card whole.
        `None` when the conversation has no cards.
        """
        if self.composition is None and not self.components:
            return None
        rank = self._canvas_rank(focus)
        summary: dict[str, Any] = {"cards_on_canvas": len(rank.composed)}
        if rank.pinned_ids:
            summary["cards_pinned"] = len(rank.pinned_ids)
        summary["cards_hidden"] = sum(1 for cid in self.components if cid not in rank.composed)
        # `focus` is an unbounded string from the client that may name nothing, so only a stored
        # component's id is named, and cut.
        if rank.focus is not None:
            summary["focus_component_id"] = cut_text(rank.focus, BLOCK_ID_BYTES)
            summary["blocks"] = [self._view_block(rank, rank.focus)]
        return summary

    def canvas_listing_state(self) -> dict[str, Any]:
        """`recall(part="canvas")`'s listing, each card with its id so it can be recalled or
        removed.

        The first `_DIGEST_BLOCK_CAP` cards on the canvas are in full (`blocks`) and the next of
        each group compact (`titles`). Cards off the canvas are listed a whole turn at a time
        (`off_canvas`). The rest are counted by the turn that drew them (`counted`, `counted_rest`).
        """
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
        """The run ids of the plan records stored as `EXECUTING`, whose status the run ledger may
        since have settled.
        """
        return {
            plan["run_id"]
            for turn in self.turns
            for plan in turn.get("plans") or ()
            if isinstance(plan, dict)
            and plan.get("status") == PlanStatus.EXECUTING
            and isinstance(plan.get("run_id"), str)
        }

    def conversation_digest_state(self) -> dict[str, Any] | None:
        """The newest turns as compact records, the models' cross-turn memory.

        Over `CONVERSATION_DIGEST_MAX_BYTES` it sheds in a fixed order until it fits: older answers
        shrink, then the oldest turns drop one at a time, then the newest turn's caps are halved.
        """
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
        """The first turn has none, since it judges the questions of turn 0 itself."""
        if self.turn_index == 1:
            return []
        return [entry for entry in self.title_questions if entry["turn"] < self.turn_index]

    def keep_title_questions(self, fit: Iterable[tuple[int, str]], *, alone: bool) -> None:
        """Add `fit`, each question with its turn's index, in place of any the open turn kept
        earlier. With `alone`, keep only `fit`.
        """
        judged = [{"turn": turn, "words": words} for turn, words in fit]
        kept = [*([] if alone else self.earlier_title_questions()), *judged]
        self.title_questions = kept[-TITLE_QUESTIONS_KEPT:]

    def earlier_user_words(self, count: int) -> list[str]:
        """The user's words of the newest `count` turns that have any, oldest first. A card change,
        a chip and a minimal record have none.
        """
        return [words for turn in self.turns if (words := turn.get("user_words"))][-count:]

    def carried_opening(
        self, *, model_name: str, loads: Callable[[object], bool]
    ) -> tuple[str, dict[str, Any]] | None:
        """What the open turn of the `full` arm opens from: the previous turn's conversation as
        `StoredHistory` JSON and the digest's tail, or `None` for a fresh chain from the whole
        digest.

        Each reset is logged with its reason and kept on the turn's usage. `model_changed` resets
        because a conversation's thought signatures are its model's, and `unloadable` covers a
        deploy that changed the message schema. The `orchestrate` node checks again on the model it
        runs, which differs from `model_name` when another instance resumes the turn.
        """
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
        """The id of every series the cards on the canvas draw. An entry stored without `SERIES_IDS`
        gives those its fact summary lists, which the platform caps at twelve a card.
        """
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
        """The cards on the canvas that `make_charts` drew. One revised since it was drawn is left
        out, and so is a withheld one.
        """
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
        """The title of each card that states a cut, on the canvas or off it."""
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
        """One earlier part of this conversation, for `recall`. `turn` is 1-based, and `None` means
        the newest turn that has any. A plan record's status is read from its run in `runs`.
        Raises `RecallRefusedError` when the target does not exist.
        """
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
        """Add `line` to the turn's record, and to `turn.user_words` only when the user wrote it. A
        switch's line names an option's label, which Search would read as scope the user stated.
        """
        added = f"{ADDED_LINE}{line})"
        self.turn.user_message += added
        if user_words:
            self.turn.user_words += added

    def turn_cards_shown(self) -> list[dict[str, Any]]:
        """The cards the open turn made that the user still sees, once each, or every one where the
        conversation keeps its cards off the canvas (`auto_add`).
        """
        on_canvas = set(_block_ids(self.composition)) if self.auto_add else None
        shown: dict[str, dict[str, Any]] = {}
        for card in self.turn.components:
            component_id = card.get("component_id")
            if component_id and (on_canvas is None or component_id in on_canvas):
                shown.setdefault(str(component_id), card)
        return list(shown.values())

    def turn_cards_described(self) -> list[dict[str, Any]]:
        """The cards the open turn's lines speak for: those it made and the earlier cards on the
        canvas whose figures it read back.
        """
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
        """The answer the record keeps for a turn its cards answered, naming the cards the user
        still sees for a later turn's model to read.
        """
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
        """Append the turn's record, once, since the resume protocol can end a turn from more than
        one code path. An `error` drops the pending interrupts, so `/interrupt` answers 404.

        `match_notes`, `basis_line` and `held_line`, the code's additions to the reply, are kept
        beside the answer, so a later turn's model has none of that text to copy. `new_question` is
        the user's words where they set the plan card aside for another question.

        `reply_shown` is false when no `message.complete` went out, and a state read then gives an
        empty reply. `shown_answer` and `user_display` are what a state read shows in place of text
        written for a model.
        """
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
            # A record that cannot be built must not leave the turn open, since every later turn
            # would fail to close it the same way. The minimal record keeps the close's code, so a
            # turn that ended cleanly is not marked abandoned.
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
                "turn": len(self.turns) + 1,
                "user": self.turn.user_message,
                "assistant": final_text,
            }
            if error:
                record["error"] = error
        # Kept on every record, empty or not, since `prices_before_decisions` reads its absence.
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
        """Keep why the latest turn has no conversation to carry, for the next turn's chain reset to
        log.
        """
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
        """May raise, as on a stored plan record that no longer validates."""
        record: dict[str, Any] = {
            "user": self.turn.user_message,
            "assistant": final_text,
        }
        # `user` can have text a card change or a chip wrote, so the user's words are kept apart. No
        # model-facing digest reads them.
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
        # A source only the translator or the canvas found is read here too, so a later turn's
        # planner is shown it beside those a search returned.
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
        # Keep only the blocks a later turn can pin, fetch, plan with or change a card from, since a
        # block can run to about 120 KB and the record lasts as long as the conversation. Planned
        # specs count whether or not a plan compiled, because a later reading of one has no parties,
        # sides or unit without its block.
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
        # A later turn serves a linked part through its series, and a card on the series offers
        # changes from the series' block and rereads the part, so both blocks are kept.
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
        """The spec_id of each card the open turn drew or redrew that keeps a `UnitCard`, a cut card
        that offers no change included.
        """
        specs: set[str] = set()
        for card in self.turn.components:
            entry = self.components.get(card.get("component_id") or "") or {}
            stored = entry.get(CARD_UNIT_KEY)
            if isinstance(stored, dict) and isinstance(stored.get("spec_id"), str):
                specs.add(stored["spec_id"])
        return specs

    def _held_identities(self) -> dict[str, RecordedIdentity]:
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
        """Fill in who asks the turn where it recorded no one. `account` and `visitor` are set only
        when the turn names neither.
        """
        usage = self.turn.usage
        if usage.caller is None:
            usage.caller = caller
        if usage.surface is None:
            usage.surface = surface
        if usage.account is not None or usage.visitor is not None:
            return
        usage.account, usage.visitor = account, visitor

    def note_spec_use(self, use: SpecUse, spec_id: str) -> None:
        specs = self.turn.usage.fetched_specs if use == "fetched" else self.turn.usage.drawn_specs
        if spec_id not in specs:
            specs.append(spec_id)

    def recorded_identity(self, spec_id: str) -> RecordedIdentity | None:
        """The identity `spec_id` hashes from, as any turn recorded it. Every identity hashes to its
        spec_id, so which turn recorded it does not matter.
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
        return {
            spec_id: RecordedIdentity.model_validate(stored)
            for turn in self.turns
            for spec_id, stored in (turn.get("identities") or {}).items()
        }

    def prior_ledger_state(self) -> dict[str, Any] | None:
        """What this turn's planner reads of the earlier turns: their readings, oldest first, each
        spec_id by its newest reading only, with the warnings, skills, price decisions, unit
        defaults and currencies. `None` when there is nothing.

        No spec block is included. `spec_ids` lists those `earlier_block` resolves.
        `prices_before_decisions` is `True` only in a conversation with a turn recorded without
        price decisions.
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
        """The earlier turns' lasting price decisions, oldest first, a `user` decision replacing any
        other, and the links of each series served by default. A pick stored with no place among
        the user's words comes after those of its turn.
        """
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
        """By dataset id, the newest turn's deciding."""
        currencies: dict[str, list[dict[str, Any]]] = {}
        for turn in self.turns:
            held = turn.get("currencies")
            if isinstance(held, Mapping):
                currencies.update({str(k): list(v) for k, v in held.items() if isinstance(v, list)})
        return currencies

    def held_currencies(self) -> HeldCurrencies:
        """The earlier turns' and the open turn's."""
        return held_currency_map({**self.earlier_currencies(), **self.turn.currencies})

    def prices_before_decisions(self) -> bool:
        """Whether a turn record has no `price_decisions`. What such a turn served its parts in is
        unknown, so no part of the conversation is served in a default unit.
        """
        return any(not isinstance(turn.get("price_decisions"), Mapping) for turn in self.turns)

    def _held_block(self, spec_id: str) -> dict[str, Any] | None:
        block = self.turn.specs.get(spec_id)
        if isinstance(block, dict):
            return block
        for turn in reversed(self.turns):
            block = (turn.get("specs") or {}).get(spec_id)
            if isinstance(block, dict):
                return block
        return None

    def held_definition(self, spec_id: str) -> dict[str, Any] | None:
        """The identity version 2 definition on record for `spec_id`, which a part's price decisions
        are keyed by. A version 1 id the conversion moved reads its `/v2` dataset's, since a
        converted card's stored version names its dataset by the version 1 id.
        """
        recorded = self.recorded_identity(self.aliases.get(spec_id, spec_id))
        if recorded is None or not is_version_2(recorded.identity):
            return None
        return dict(recorded.identity)

    def unit_defaults(self) -> dict[str, list[dict[str, Any]]]:
        """The links of each series served by default, the earlier turns' and the open turn's."""
        return merged_links(self.earlier_decisions()[1], self.turn.unit_defaults)

    def price_decision(self, spec_id: str) -> dict[str, Any] | None:
        """The decision on the prices of the part `spec_id` stands for, by the read rule a turn's
        state uses.
        """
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
        """Write that the user picked `unit` for the parts `spec_ids` stand for."""
        keys = decision_keys(
            spec_ids, self._held_block, self.unit_defaults(), definition_of=self.held_definition
        )
        self.turn.price_decisions = merged_decisions(
            self.turn.price_decisions, {key: decided(unit, source="user") for key in keys}
        )

    def earlier_block(self, spec_id: str) -> dict[str, Any] | None:
        return self.earlier_blocks()(spec_id)

    def earlier_blocks(self) -> Callable[[str], dict[str, Any] | None]:
        """A lookup of the spec block an earlier turn stored, over an index built once.

        The newest reading that names the spec_id decides, and none is found when its turn stored
        none. A spec_id no reading names, a series that served a part, reads the block of the newest
        turn that linked it. A reading whose requested window is `latest` has no block, since the
        latest year may have moved and a pin is confirmed by a fresh search.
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
        """Every earlier turn's readings oldest first, and the block and warnings the newest reading
        naming each spec_id decides.
        """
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
        """Whether `/interrupt` can still answer an interrupt. One already resuming is left out:
        that turn runs, and a retry of the same answer carries it on.
        """
        return any(p.resuming_segment is None for p in self.pending.values())

    def drop_resuming(self, segment_id: str) -> None:
        """Remove the pending entries resuming under `segment_id`. Called however that segment ends.
        A crash, or a client that left, leaves the entry for a retry of the same answer.
        """
        self.pending = {
            interrupt_id: p
            for interrupt_id, p in self.pending.items()
            if p.resuming_segment != segment_id
        }

    def record_approved(self, frame: PlanApproved) -> None:
        """Once per plan revision."""
        if any(kept.get("revision") == frame.revision for kept in self.turn.approved):
            return
        self.turn.approved.append(frame.model_dump(mode="json", exclude_none=True))

    def start_plan_lineage(self) -> None:
        """Forget the plan version ids and the switches' choice labels, so the next plan card starts
        a new line.
        """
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
        """Reset per-turn wire state and abandon any pending interrupt.

        The history arm is fixed here, and every later segment of the turn keeps it. An Edit Card
        turn has no cursor, so one whose closing write failed after its ending frame is recorded
        `abandoned` here, where its stream said otherwise.
        """
        self.turn_index += 1
        self.seq = 0
        self.pending.clear()
        self.start_plan_lineage()
        if self.turn_index > 1 and not self.turn.recorded:
            # The previous turn never reached a terminal frame. It closes before the new trace id is
            # minted, so its record names its id.
            self.close_turn(final_text=self.turn.final_text, error="abandoned")
        self.trace_id = trace_id if trace_id is not None else wire_id("tr")
        self.turn = TurnDraft(usage=usage if usage is not None else TurnUsage())
        self.turn.usage.trace_id = self.trace_id
        self.turn.usage.started_at = datetime.now(UTC).isoformat()
        self.turn.usage.turn = self.turn_index
        self.fix_history(history)

    def fix_history(self, history: HistorySettings) -> None:
        """Fix the open turn's history arm. Under `split` the turn takes the arm stored with the
        conversation, stored now when there is none, so a later change of the share moves no
        conversation already assigned.
        """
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
    """`recall_part`'s target does not exist. `legal` maps each argument to the values it accepts."""

    def __init__(self, message: str, legal: dict[str, list[Any]]) -> None:
        super().__init__(message)
        self.legal = legal


def renew_lease_now(conversation: ConversationState) -> None:
    """Have the stream running here renew its lease at once, so it learns of a Stop or a lost lease
    now. A no-op when none runs here.
    """
    if conversation.renew_now is not None:
        conversation.renew_now.set()


# How a request let go of its claim before its stream started.
type UnstreamedStatus = Literal["not_started", "failed", "cancelled"]


def record_unstreamed_span(
    conversation_id: str,
    *,
    trace_id: str,
    status: UnstreamedStatus,
    usage: TurnUsage | None = None,
) -> None:
    """Record a zero-length `turn.segment` span for a request that let go of its claim before its
    stream started: refused (`not_started`), failed or cancelled.
    """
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
    """The reply as its `message.complete` sent it: the answer the user was shown and the text the
    code appended.
    """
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
    """The next composition revision, under a new id when there is no previous one. `layout_hints`
    inherits by default, and `None` clears them, since the user route must tell "preserve" from
    "clear".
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
    record: CardRecord | None = None,
) -> Literal["created", "held"]:
    """Land `component` on `conversation`'s canvas, inside `StudioStore.change_canvas`, once per
    committed write.

    Its digest entry and its `turn.components` entry are always recorded, so `recall` finds a card
    that lands no block. With `auto_add` false there is no block and the return is `"held"`. A
    canvas that already has the component's block gets no second one.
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
    """What `remove_cards` did. `missing` are ids the conversation never had, and `titles` leaves
    out a withheld card's.
    """

    removed: list[str]
    missing: list[str]
    kept_pinned: list[str]
    titles: dict[str, str]


def remove_cards(
    conversation: ConversationState, component_ids: list[str], *, all_cards: bool
) -> CardRemoval:
    """Take the named unpinned blocks off the canvas, or every one when `all_cards`, inside the
    store's canvas write. A pinned block stays, since only the user unpins a card. A card already
    off the canvas is neither removed nor missing.
    """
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
    """Swap the named card's block for `component` in place, inside the store's canvas write. It
    keeps the `pinned` flag, the card meta and the layout hints, so nothing on the canvas stays
    on the old id.

    `rewrite` rewrites the kept meta's texts, by name, which may name the old unit, years or places.
    `unit` marks a unit change, which drops the card from a `comparison` hint, since that aligns its
    members' units. A hint left with fewer than two members goes.

    True only when the canvas shows `component` in the slot. A card never composed or removed since
    has no block to swap.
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
