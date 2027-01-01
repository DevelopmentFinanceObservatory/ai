"""How a generative edit is decided."""

from __future__ import annotations

import asyncio
import functools
import logging
from collections.abc import Callable, Coroutine, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from common.materialisation.records.record_verdict import lookups_for_call
from common.mcp.refusal import RetryMode, internal_error_message
from common.reading.lists import joined
from common.reading.periods import span_words
from common.service.flight import wait_within
from common.service.lifecycle import LIFECYCLE
from mcp import MCPError

from harness.cards.charts import limits as model_facing_limits
from harness.cards.charts.binding import TopMembers, frame_span, period_inside
from harness.cards.charts.cuts import (
    NO_RECORD,
    CardRecord,
    CutTitle,
    RankedMembers,
    Ranking,
    cut_title,
    fitted_title,
    naming_left_out,
)
from harness.cards.charts.facts import (
    UNORDERED,
    ChangeDropped,
    ChartFacts,
    ChartIntent,
    ChartRefusal,
    ChartRequest,
    Order,
    Placement,
    period_unread,
    series_unit,
    stated_change,
)
from harness.cards.charts.intent import window_of
from harness.cards.charts.read_protocol import decide_with_reads
from harness.cards.charts.revise import (
    CLEARED,
    Edit,
    Named,
    frame_moves_periods,
    members_order,
    new_headline_change,
    revise_patch,
    revised_change,
    revised_request,
    same_select,
    stored_compare,
    stored_order,
)
from harness.cards.charts.rows import (
    FrameUnread,
    KindsUnread,
    PlacementFacts,
    PlacementQuery,
    drawn_at_one,
    frame_ranking,
    frame_reads_once,
    kinds_known,
    member_kinds,
    placement_facts,
    reads_kinds,
)
from harness.cards.frames.provenance import CardLineage, retrieval_frame_ref
from harness.cards.plan_card.sentences import advises_asking_again, failure_cause
from harness.cards.units.card import CARD_UNIT_KEY, ConversationBlocks, UnitCard, encoded, unit_card
from harness.cards.units.changes import card_changes, kept_card, kept_window
from harness.cards.units.moves import ChangeMove, UnitMove
from harness.db.best_effort import bounded_read
from harness.pipeline.contracts import HarnessCode, harness_refusal
from harness.pipeline.surface.context import current_conversation_key
from harness.pipeline.surface.tool_surface import ToolSurfaceUnavailableError, transient
from harness.studio.edit.reads import CHART_TYPES, NO_DATA
from harness.studio.translate.details import cut_sentence
from harness.studio.translate.recording import RecordingExecutor
from harness.tools.budgets import served_pairs
from harness.turn.conversation.digest import digest_entry, drawn_series_ids, turn_component_entry
from harness.turn.conversation.state import ConversationState, next_manifest
from harness.turn.price_gate import turn_time_left
from harness.turn.slots.frames import frame_store_ref
from harness.wire.cards import CompositionActor
from harness.wire.frames import revised_warnings
from harness.wire.units import CardChanges, PlacesChange, WindowChange

logger = logging.getLogger(__name__)

_ORDERED_TYPES = frozenset({"line_chart", "bar_chart", "table"})


def merge_patch(stored: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    """`patch` applied as apis `merge_intent` applies a revise patch, at the top level only: `null`
    deletes, and any other value replaces whole, objects included.
    """
    merged = dict(stored)
    for key, value in patch.items():
        if value is None:
            merged.pop(key, None)
        else:
            merged[key] = value
    return merged


# The intent fields `decide` works out on an edit. The edit's other fields go around it.
DECIDED_KEYS = ("select", "window", "order", "change")

# The longest one read before an edit's write may take. A read is cut shorter so that the edit's
# writes, the revise and the rebuild that may follow it, still fit inside the turn's wall bound.
_EDIT_READ_S = 20.0
_EDIT_WRITES = 2

# Lineage and kinds reads the edit stopped waiting for, held until they end.
_ABANDONED_READS: set[asyncio.Task[Any]] = set()


def _change_sentence(refused: ChartRefusal) -> bool:
    """Whether the user reads the rule's sentence rather than its code's: only where a change of
    years can meet it, since a card change cannot make any other edit.
    """
    fix = refused.refusal.get("fix") or {}
    return refused.rule == "points_over_limit" or (
        refused.rule == "over_limit" and fix.get("limit") == "MAX_TABLE_ROWS"
    )


# In the words the edit's reply ends on.
_CHANGE_DROPPED: dict[ChangeDropped, str] = {
    "no_earlier_period": "the data holds no period before the one it shows",
    "one_period": "the data covers one period",
    "unread": "the data could not be read just now to check it",
    "not_held": "the data holds no value at one of the periods it compares",
    "not_positive": "the data holds no positive value at the period it would compare against",
}

# The card's data covers one span, which the card shows whole.
_WINDOW_DROPPED = (
    "The card shows the whole span its data covers, so the years asked for were left out."
)


def _read_bound(write_deadline_s: float) -> float:
    """Zero when the writes leave no time."""
    left = _time_before_writes(write_deadline_s)
    return _EDIT_READ_S if left is None else min(_EDIT_READ_S, left)


def _time_before_writes(write_deadline_s: float) -> float | None:
    """The turn's time left less the deadlines of the edit's writes. It alone bounds a kinds read,
    since a cold re-mint can take longer than `_EDIT_READ_S`.
    """
    left = turn_time_left()
    return None if left is None else max(0.0, left - _EDIT_WRITES * write_deadline_s)


def _drafted_order(order: Any, *, type_: Any) -> Order | None:
    """`None` on a type that takes no order or for a shape the platform refuses, which is logged."""
    if type_ not in _ORDERED_TYPES:
        return None
    valid = (
        isinstance(order, dict)
        and set(order) <= {"by", "direction", "period"}
        and order.get("by") == "value"
        and order.get("direction") in {"ascending", "descending"}
        and ("period" not in order or (isinstance(order["period"], str) and order["period"]))
    )
    if not valid:
        logger.warning("card edit dropped an invalid order: %r", order)
        return None
    return Order(order["direction"], order.get("period"))


def _patched[T](patch: Mapping[str, Any], key: str, value: T | None) -> Named[T]:
    """Not named when absent, cleared when null, else `value`."""
    if key not in patch:
        return None
    if patch[key] is None:
        return CLEARED
    return value


def retyped(recreate: Mapping[str, Any], stored: Mapping[str, Any]) -> Mapping[str, Any]:
    """`recreate`, with a change added when it builds a stat card from another type: the one the
    draft names, none for `change` null, or else the default. Every write must state it in the
    unit of the frame that write reads.
    """
    if recreate.get("type") != "stat_card" or stored.get("type") == "stat_card":
        return recreate
    asked = recreate.get("change")
    named = CLEARED if "change" in recreate and asked is None else asked
    return {**recreate, "change": new_headline_change(named)}


def stated_draft(draft: Mapping[str, Any], select: Any, view: Mapping[str, Any]) -> dict[str, Any]:
    change = draft.get("change")
    if not isinstance(change, Mapping):
        return dict(draft)
    unit = series_unit(view, select if isinstance(select, Mapping) else {})
    return {**draft, "change": stated_change(change, unit)}


def drafted_edit(
    stored: Mapping[str, Any],
    *,
    patch: Mapping[str, Any] | None,
    recreate: Mapping[str, Any] | None,
    record: CardRecord = NO_RECORD,
) -> Edit:
    """The `Edit` a draft names of the `stored` intent.

    A patch's null clears a field, and a recreate clears each field it leaves out. An order it
    restates is the user's choice only where `record` says so. An order the type cannot take, or
    `Order` cannot state, is left unnamed.
    """
    type_ = stored.get("type")
    if patch is not None:
        order = patch.get("order")
        drafted = _drafted_order(order, type_=type_) if order is not None else None
        named: Named[Order] = (
            UNORDERED if "order" in patch and order is None and type_ in _ORDERED_TYPES else drafted
        )
        select = patch.get("select")
        if (
            "order" not in patch
            and isinstance(select, Mapping)
            and type_ in CHART_TYPES
            and not same_select(stored.get("select") or {}, select)
        ):
            named = members_order(stored, type_=type_, chosen=record.chosen_order)
        return Edit(
            select=_patched(patch, "select", select),
            window=_patched(patch, "window", patch.get("window")),
            order=named,
        )
    assert recreate is not None
    type_ = recreate.get("type")
    select = recreate.get("select")
    window = recreate.get("window")
    drafted_order = (
        _drafted_order(recreate["order"], type_=type_) if recreate.get("order") else None
    )
    restated = recreate.get("order") and recreate["order"] == stored.get("order")
    held = stored_order(stored, chosen=record.chosen_order)
    if (
        drafted_order is not None
        and held is not None
        and drafted_order.direction == held.direction
        and drafted_order.period in (None, held.period)
    ):
        drafted_order = replace(drafted_order, chosen=held.chosen)
    unnamed = not recreate.get("order") and type_ in _ORDERED_TYPES
    if unnamed and ("order" in recreate or stored.get("order") or held == UNORDERED):
        # No order where the card has one, or beside a choice of none, is that choice.
        recreated: Named[Order] = UNORDERED
    elif drafted_order is None and restated and type_ in _ORDERED_TYPES:
        # `Order` cannot state the stored order, such as one by label, so it stays as stored.
        recreated = None
    else:
        recreated = drafted_order or CLEARED
    return Edit(
        type=None if type_ == stored.get("type") else type_,
        select=dict(select) if isinstance(select, Mapping) and select else CLEARED,
        window=dict(window) if isinstance(window, Mapping) and window else CLEARED,
        order=recreated,
    )


def _redrawn_edit(
    stored: Mapping[str, Any],
    draft: Mapping[str, Any],
    move: UnitMove | ChangeMove,
    *,
    drawn_at: int | None = None,
    record: CardRecord = NO_RECORD,
) -> Edit:
    """The `Edit` a card's change names, naming every field since it is read as a create on a new
    frame.

    A change of years clears the stored window, unless the fetch was widened to a key number's
    change (`drawn_at`). An order `Order` cannot state is left unnamed, so it stays as stored.
    """
    select = draft.get("select")
    window = window_of(stored.get("window"))
    order: Named[Order] = stored_order(stored, chosen=record.chosen_order)
    if (
        isinstance(move, ChangeMove)
        and isinstance(move.change, PlacesChange)
        and isinstance(select, Mapping)
        and not same_select(stored.get("select") or {}, select)
        and (named := members_order(stored, type_=stored["type"], chosen=record.chosen_order))
        is not None
    ):
        order = named
    if isinstance(move, ChangeMove) and isinstance(move.change, WindowChange):
        window = kept_window(stored, drawn_at) if drawn_at is not None else None
    return Edit(
        select=dict(select) if isinstance(select, Mapping) and select else CLEARED,
        window=window if window is not None else CLEARED,
        order=order,
        new_frame=True,
    )


def named_patch(patch: Mapping[str, Any], edit: Edit) -> dict[str, Any]:
    if "order" in patch and patch["order"] is not None and edit.order is None:
        return {key: value for key, value in patch.items() if key != "order"}
    return dict(patch)


def _decided_intent(
    card: ChartIntent,
    *,
    type_: str,
    frame_ref: Mapping[str, Any],
    carried: Mapping[str, Any],
) -> dict[str, Any]:
    """`carried` are the fields `decide` does not work out, such as a title."""
    intent = {
        key: value
        for key, value in carried.items()
        if value is not None and key not in (*DECIDED_KEYS, "type", "frame_ref")
    }
    intent |= {"type": type_, "frame_ref": dict(frame_ref), "select": card.select}
    for key in ("window", "order", "change"):
        if (value := getattr(card, key)) is not None:
            intent[key] = value
    return intent


def _frame_key(ref: Mapping[str, Any]) -> tuple[Any, Any]:
    return (ref.get("spec_id"), ref.get("content_version"))


def _edit_frame_ref(
    stored_ref: Mapping[str, Any], lineage: CardLineage | None, *, other_members: bool
) -> dict[str, Any]:
    """The frame an edit decides over. A card on a rolling frame is stored on a replay with only its
    series, so an edit naming `other_members` reads the rolling frame its lineage names.
    """
    rolling = (
        lineage is not None
        and lineage.requested is not None
        and _frame_key(stored_ref) == lineage.frame
    )
    if other_members and rolling:
        assert lineage is not None and lineage.requested is not None
        spec_id, content_version = lineage.requested
        return {"spec_id": spec_id, "content_version": content_version}
    return dict(stored_ref)


def _row_pair(frame_ref: Mapping[str, Any], lineage: CardLineage | None) -> dict[str, Any]:
    """The pair the store has the rows under. A retrieval minted with chosen columns is stored under
    the pair its result states, which the card's lineage keeps.
    """
    key = _frame_key(frame_ref)
    for member in lineage.lineage if lineage is not None else ():
        if key in ((member.spec_id, member.content_version), _frame_key(member.served_ref)):
            entry = {"ref": dict(frame_ref), "store_ref": retrieval_frame_ref(member.manifest)}
            return frame_store_ref(entry)
    return dict(frame_ref)


async def _stored_lineage(
    recorder: RecordingExecutor, component_id: str, *, write_deadline_s: float
) -> CardLineage | None:
    """`None` when none is stored, or the read fails, runs out or has no time."""
    key = current_conversation_key.get()
    bound = _read_bound(write_deadline_s)
    if key is None or bound <= 0:
        return None
    return await bounded_read(
        recorder.store.card_lineage(*key, component_id=component_id),
        budget_s=bound,
        held=_ABANDONED_READS,
        logger=logger,
        what=lambda: f"card edit: reading the lineage of {component_id}",
    )


@dataclass(frozen=True, kw_only=True)
class _EditReader:
    """An edit's reads of its card's frame.

    A failed rows read leaves them unread, and a failed kinds read raises `KindsUnread`. A kinds
    read is shielded, so one already sent goes on and a repeat of the edit finds it.
    """

    component_id: str
    frame_ref: Mapping[str, Any]
    pair: Mapping[str, Any]
    view: Mapping[str, Any]
    recorder: RecordingExecutor
    write_deadline_s: float
    unread: list[str] = field(default_factory=list)

    async def rows(self, query: PlacementQuery) -> PlacementFacts | None:
        bound = _read_bound(self.write_deadline_s)
        facts: PlacementFacts | FrameUnread | None = None
        why = "no time left before the writes"
        if bound > 0:
            try:
                async with asyncio.timeout(bound):
                    facts = await placement_facts(self.pair, query)
            except TimeoutError:
                why = f"past {bound:g}s"
        if isinstance(facts, PlacementFacts):
            return facts
        if isinstance(facts, FrameUnread):
            why = facts.reason
        self.unread.append(why)
        logger.warning(
            "card edit: the rows of %s's frame %s, stored under %s, were unread (%s)",
            self.component_id,
            dict(self.frame_ref),
            dict(self.pair),
            why,
        )
        return None

    async def kinds(self) -> Mapping[str, Mapping[str, str]] | None:
        read = functools.partial(served_pairs, self.recorder)
        return await self._shielded(member_kinds(self.pair, read), "the members' kinds")

    async def rolls(self) -> bool:
        return bool(self.view.get("rolling"))

    async def ranking(self) -> RankedMembers | FrameUnread | None:
        unread = FrameUnread(reason="failed", passes=True)
        bound = _read_bound(self.write_deadline_s)
        if bound <= 0:
            return unread
        try:
            async with asyncio.timeout(bound):
                return await frame_ranking(self.pair)
        except TimeoutError:
            return unread

    async def reads_kinds(self) -> bool:
        return await self._shielded(reads_kinds(self.pair, self.view), "whether kinds read")

    async def _shielded[T](self, read: Coroutine[Any, Any, T], what: str) -> T:
        left = _time_before_writes(self.write_deadline_s)
        if left is None:
            left = self.write_deadline_s
        if left <= 0:
            read.close()
            raise KindsUnread(f"{what} of {dict(self.pair)}: no time left before the writes")
        task = asyncio.ensure_future(read)
        try:
            return await wait_within(task, left)
        except TimeoutError:
            if not task.done() or task.cancelled():
                _run_on(task)
                raise KindsUnread(f"{what} of {dict(self.pair)}: past {left:g}s") from None
        except asyncio.CancelledError:
            _run_on(task)
            raise
        # The read has ended, perhaps as the edit's time ran out, so its result or error stands.
        if (raised := task.exception()) is None:
            return task.result()
        if isinstance(raised, TimeoutError):
            raise KindsUnread(f"{what} of {dict(self.pair)}: {raised!r}") from raised
        raise raised

    @property
    def refusals(self) -> tuple[type[Exception], ...]:
        return ()


def _run_on(task: asyncio.Task[Any]) -> None:
    """Hold a kinds read the edit stopped waiting for, and log how a failed one ended. The process
    lifecycle keeps it, so the shutdown ends it before its clients close.
    """
    _ABANDONED_READS.add(task)
    LIFECYCLE.keep(task)
    task.add_done_callback(_kinds_read_ended)


def _kinds_read_ended(task: asyncio.Task[Any]) -> None:
    _ABANDONED_READS.discard(task)
    if not task.cancelled() and (raised := task.exception()) is not None:
        logger.info("card edit: a kinds read ended after its edit with %r", raised)


def _kinds_unread() -> dict[str, Any]:
    """Refused as `transient_unavailable`, to repeat after a wait."""
    return harness_refusal(
        code=HarnessCode.TRANSIENT_UNAVAILABLE,
        message="The edit could not read this frame's members just now to rank them. "
        "Edit the card again, or name the members to draw.",
        retry_mode=RetryMode.RETRY_AFTER_DELAY,
    )


@dataclass(frozen=True, kw_only=True)
class EditDecided:
    """An edit `decide` drew. `patch` is for a revise in place and `written` for a rebuild, and both
    write the same card. `cut` is `None` to keep the card's cut mark, `False` when it draws other
    members uncut.
    """

    patch: dict[str, Any]
    written: dict[str, Any]
    cut: bool | None
    record: CardRecord
    sentence: str


def edited_record(record: CardRecord, edit: Edit) -> CardRecord:
    if edit.order is None:
        return record
    chosen = isinstance(edit.order, Order) and edit.order.chosen
    order = (edit.order.direction or "unordered") if chosen else None
    return replace(record, chosen_order=order)


def _unrecorded_title(
    stored: Mapping[str, Any], cut: TopMembers, *, view: Mapping[str, Any]
) -> CutTitle | None:
    """What the title of a card whose record has no cut ends in, if it states one. The new `cut`
    knows the count at its period alone, so `None` for a card held at another.
    """
    members = (stored.get("select") or {}).get(stored_compare(stored, view))
    at = (stored.get("order") or {}).get("period") or (stored.get("window") or {}).get("start")
    if not isinstance(members, list) or at != cut.period:
        return None
    drawn = replace(cut.cut, drawn=len(members), ranking=Ranking.LARGEST, by_own_value=True)
    return CutTitle(subject="", cut=drawn)


def _recut_title(
    title: str,
    card: ChartIntent,
    cut: TopMembers,
    *,
    stored: Mapping[str, Any],
    held: CutTitle | None,
    period: str | None,
    view: Mapping[str, Any],
) -> CutTitle:
    """`title` stating the `cut` and periods of `card` in place of those it ends in. One that ends
    in neither gains the cut alone, so a reader is told of every cut.
    """
    recut = cut_title(title, cut.cut, held=held or _unrecorded_title(stored, cut, view=view))
    clause = _redated(recut.clause, period, card.period)
    if clause is not None:
        return replace(recut, clause=clause)
    subject = _redated(recut.subject, period, None)
    # A card drawn at one period states it in its cut alone, so one drawn over several gains them.
    at_one = recut.subject != title and drawn_at_one(stored["type"], stored.get("select") or {})
    if (subject is None and not at_one) or card.period is None:
        return recut if subject is None else replace(recut, subject=subject)
    return replace(recut, subject=subject or recut.subject, clause=f"{recut.clause}, {card.period}")


def _redated(text: str, period: str | None, now: str | None) -> str | None:
    """`None` for a text that does not end on `period`, whose words are the user's."""
    if not period or not text.endswith(f", {period}"):
        return None
    return text.removesuffix(f", {period}") + ("" if now is None else f", {now}")


def titled_draft(draft: Mapping[str, Any], record: CardRecord) -> dict[str, Any]:
    title = draft.get("title")
    if not isinstance(title, str) or not title:
        return dict(draft)
    cut = record.title.cut if record.title is not None else None
    if cut is not None and cut.words.strip() not in title:
        title = fitted_title(title, cut.words)
    return {**draft, "title": naming_left_out(title, record.left_out, cut=cut)}


def _written_edit(
    card: ChartIntent,
    *,
    stored: Mapping[str, Any],
    drafted: Mapping[str, Any],
    recreate: bool,
    edit: Edit,
    request: ChartRequest,
    frame_ref: Mapping[str, Any],
    view: Mapping[str, Any],
    record: CardRecord,
    periods_moved: bool = False,
    dated: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any], CardRecord]:
    """The revise patch, the written intent and the record of the card `decide` gave.

    The patch keeps an order `Order` cannot state, and a change `decide` could not check over unread
    rows only while the frame's periods have not moved. The written intent merges the patch in, so a
    revise, a rebuild and a recreate write the same card. The title never states a cut, period or
    member the card no longer draws.
    """
    carried = dict(drafted) if recreate else {**stored, **drafted}
    after = edited_record(record, edit)
    select = dict(stored.get("select") or {})
    before = ChartRequest(
        type=stored["type"], select=select, window=window_of(stored.get("window"))
    )
    period = dated or (period_unread(before, view) if record.period is None else record.period)
    if card.cut is not None:
        after = replace(after, title=None)
        if title := carried.get("title"):
            recut = _recut_title(
                title, card, card.cut, stored=stored, held=record.title, period=period, view=view
            ).naming(record.left_out)
            after, carried["title"] = replace(after, title=recut), recut.text
    else:
        other_members = not same_select(select, card.select)
        if record.title is not None and other_members:
            after = replace(after, title=None)
            if parts := record.title.parts(carried.get("title") or ""):
                carried["title"] = "".join(parts)
        moved = other_members or card.window != before.window
        redrawn = moved or edit.new_frame or request.type != before.type
        # Rows that went unread give no period, and the one of other members or years is false.
        dates = redrawn if card.period is not None else moved and not dated
        redated = _redated(carried.get("title") or "", period, card.period) if dates else None
        if redated is not None:
            carried["title"] = redated
    stated = (carried.get("title") or "") if after.title is None else after.title.clause
    ends = (each for each in (card.period, period) if each and stated.endswith(f", {each}"))
    after = replace(after, period=next(ends, None if record.period is None else ""))
    carried = titled_draft(carried, after)
    intent = _decided_intent(card, type_=request.type, frame_ref=frame_ref, carried=carried)
    patch = revise_patch(
        intent,
        stored,
        order_named=edit.order is not None,
        asked_change=card.asked_change,
        change_dropped=card.change_dropped,
        periods_moved=periods_moved,
        span=frame_span(view),
    )
    if recreate:
        others = (set(intent) | set(stored)) - {"select", "frame_ref", *DECIDED_KEYS, "title"}
        patch |= {key: intent.get(key) for key in others if intent.get(key) != stored.get(key)}
    else:
        patch |= {
            key: value for key, value in drafted.items() if key not in (*DECIDED_KEYS, "title")
        }
    written = {**merge_patch(dict(stored), patch), "frame_ref": dict(frame_ref)}
    return patch, written, after


def _members(count: Any) -> str:
    return "one member" if count == 1 else f"{count} members"


_SPAN_TYPES = {"bar_chart": "a bar chart", "table": "a table", "stat_card": "a stat card"}


# It returns once a rule, hence PLR0911.
def _refusal_sentence(refused: ChartRefusal, *, type_: str) -> str | None:  # noqa: PLR0911
    """What the user reads for an edit `decide` refused, since the turn's sentences are written for
    a model that corrects its call.

    `None` for a rule that reads its code's sentence. An edit refused `rows_unread` is written as
    drafted, and Studio sends no `compare` or `show`, so those rules have none.
    """
    fix = refused.refusal.get("fix") or {}
    kind = type_.replace("_", " ")
    cap, count = fix.get("cap"), fix.get("count")
    fewer = f"so name {'one' if cap == 1 else f'{cap} or fewer'}"
    match refused.rule:
        case "listed_over_cap":
            return (
                f"This {kind} shows at most {_members(cap)}, and the edit names "
                f"{fix.get('listed')}, {fewer}."
            )
        case "moving_over_cap":
            return (
                f"This {kind} follows the latest data, which may change which "
                f"members rank first, {fewer}."
            )
        case "uncut_over_cap":
            return (
                f"This {kind} shows at most {_members(cap)}, and its data gives no ranking "
                f"to choose them by, {fewer}."
            )
        case "compare_unbindable":
            return f"This {kind} shows at most {_members(cap)}, {fewer}."
        case "over_limit" if fix.get("limit") == "MAX_TABLE_ROWS":
            return (
                f"This table would hold {count} rows, more than the {cap} it shows, so "
                "name fewer members or a shorter period."
            )
        case "over_limit":
            return (
                f"This {kind} would show {count} series, more than the {cap} it shows, so "
                "name fewer members."
            )
        case "points_over_limit":
            return (
                f"This window spans more than the {cap} periods a chart shows, so choose "
                "a shorter period."
            )
        case "matches_no_row":
            return (
                "The card's data holds nothing for that selection, so choose places or "
                "measures the data holds."
            )
        case "select_shape" if fix.get("dimensions"):
            return (
                "The edit names something the card's data does not hold, so choose among "
                "the places and measures it holds."
            )
        case "select_shape" | "headline_unshown" if type_ == "stat_card":
            return "A stat card shows one value, so name one place and one measure."
        case "select_shape":
            return (
                f"This {kind} cannot draw the edit's selection as named, so name the "
                "places or measures to show."
            )
        case "no_covering_select":
            return (
                f"This {kind} cannot show every series of its data at once, so name the "
                "places or measures to show."
            )
        case "one_span" if fix.get("argument") == "window":
            return (
                f"The card's data covers one span, {fix.get('span')}, so choose years "
                "that hold all of it."
            )
        case "one_span":
            named = [_SPAN_TYPES[one] for one in fix.get("types") or []]
            shown = joined(named, conjunction="or")
            return f"This {kind}'s data covers one span, so change the card type to {shown}."
    return None


def _edit_refused(refusal: Mapping[str, Any], *, sentence: str | None = None) -> dict[str, Any]:
    """The result of an edit refused before any write. `sentence` is read in place of the code's."""
    return {"refusal": dict(refusal), **({"sentence": sentence} if sentence else {})}


async def decided_edit(
    recorder: RecordingExecutor,
    *,
    component_id: str,
    stored: Mapping[str, Any],
    edit: Edit,
    drafted: Mapping[str, Any],
    recreate: bool,
    viewed: Mapping[str, Any] | None,
    write_deadline_s: float,
    record: CardRecord = NO_RECORD,
) -> EditDecided | dict[str, Any] | None:
    """The card `edit` draws, the refusal that stops it before any write, or `None` for an edit to
    write as drafted, with no rule of `decide` applied:

    - A select that needs rows that went unread.
    - Other members of a card on a rolling frame whose lineage cannot be read, since the replay
      frame has only the card's series.
    """
    stored_ref = stored.get("frame_ref")
    view = view_of(viewed)
    if not isinstance(stored_ref, Mapping) or view is None:
        logger.warning(
            "card edit: %s on frame %s has no view to decide over (%s)",
            component_id,
            stored_ref,
            "no frame" if not isinstance(stored_ref, Mapping) else (viewed or {}).get("outcome"),
        )
        refused = (viewed or {}).get("refusal") if viewed else None
        return _edit_refused(refused) if isinstance(refused, Mapping) else {}
    lineage = await _stored_lineage(recorder, component_id, write_deadline_s=write_deadline_s)
    members = edit.select if isinstance(edit.select, Mapping) else {}
    other_members = edit.select is not None and not same_select(stored.get("select") or {}, members)
    if lineage is None and other_members and view.get("rolling"):
        logger.warning(
            "card edit: %s on the rolling frame %s names other members and its lineage was "
            "not read; the edit is written as drafted",
            component_id,
            dict(stored_ref),
        )
        return None
    frame_ref = _edit_frame_ref(stored_ref, lineage, other_members=other_members)
    if frame_ref != dict(stored_ref):
        viewed = await described(recorder, frame_ref)
        view = view_of(viewed)
        if view is None:
            logger.warning(
                "card edit: %s's rolling frame %s has no view to decide over",
                component_id,
                frame_ref,
            )
            refused = viewed.get("refusal")
            return _edit_refused(refused) if isinstance(refused, Mapping) else {}
    request = revised_request(stored, edit, view, chosen=record.chosen_order)
    assert request is not None, "an edit that draws gives a request"
    stored_change = stored.get("change")
    kept = drafted.get("change") if recreate else drafted.get("change", stored_change)
    restated = (
        isinstance(kept, Mapping)
        and isinstance(stored_change, Mapping)
        and kept.get("basis") == stored_change.get("basis")
    )
    if restated:
        kept = revised_change(kept, stored=stored, window=request.window)
    request = replace(request, change=dict(kept) if isinstance(kept, Mapping) else None)
    return await _decided_on(
        recorder,
        component_id=component_id,
        stored=stored,
        edit=edit,
        request=request,
        drafted=drafted,
        recreate=recreate,
        frame_ref=frame_ref,
        pair=_row_pair(frame_ref, lineage),
        view=view,
        write_deadline_s=write_deadline_s,
        record=record,
    )


async def _decided_on(
    recorder: RecordingExecutor,
    *,
    component_id: str,
    stored: Mapping[str, Any],
    edit: Edit,
    request: ChartRequest,
    drafted: Mapping[str, Any],
    recreate: bool,
    frame_ref: Mapping[str, Any],
    pair: Mapping[str, Any],
    view: dict[str, Any],
    write_deadline_s: float,
    record: CardRecord,
    periods_moved: bool = False,
    worded: Callable[[ChartRefusal], bool] | None = None,
    dated: str | None = None,
) -> EditDecided | dict[str, Any] | None:
    """The card `request` draws, the refusal that stops it, or `None` when its select needs rows
    that went unread. `periods_moved` says the frame may lack the periods the stored card states.
    """
    reader = _EditReader(
        component_id=component_id,
        frame_ref=frame_ref,
        pair=pair,
        view=view,
        recorder=recorder,
        write_deadline_s=write_deadline_s,
    )
    facts = ChartFacts(
        rolls=bool(view.get("rolling")),
        reads_kinds=kinds_known(pair, view),
        follows_plan=True,
        titles_periods=True,
    )
    try:
        with frame_reads_once(), lookups_for_call():
            card, _ = await decide_with_reads(
                request,
                view,
                facts,
                Placement(),
                reader=reader,
                frame_ref=frame_ref,
                limits=model_facing_limits.limits(),
            )
    except KindsUnread as unread:
        logger.warning(
            "card edit: the kinds of %s's frame %s were not read: %s",
            component_id,
            dict(pair),
            unread,
        )
        return _edit_refused(_kinds_unread())
    if isinstance(card, ChartRefusal) and card.rule == "rows_unread":
        # Written as drafted, as an unread row read always writes.
        logger.warning(
            "card edit: %s needs the unread rows of %s to decide its select; the edit is "
            "written as drafted",
            component_id,
            dict(frame_ref),
        )
        return None
    if isinstance(card, ChartRefusal):
        logger.info(
            "card edit: %s on frame %s refused (%s)", component_id, dict(frame_ref), card.rule
        )
        code = card.refusal.get("code")
        if worded is None or worded(card):
            sentence = _refusal_sentence(card, type_=request.type)
        elif advises_asking_again(code):
            sentence = failure_cause(code, card.refusal.get("fix"))
        else:
            sentence = None
        return _edit_refused(card.refusal, sentence=sentence)
    assert card is not None, "decide gives every request a card or a refusal"
    patch, written, after = _written_edit(
        card,
        stored=stored,
        drafted=drafted,
        recreate=recreate,
        edit=edit,
        request=request,
        frame_ref=frame_ref,
        record=record,
        periods_moved=periods_moved,
        dated=dated,
        view=view,
    )
    sentences = []
    if card.cut is not None:
        sentences.append(cut_sentence(card.cut.stated()))
    dropped = card.change_dropped
    dropped_now = dropped is not None and request.change is not None and "change" not in written
    if dropped_now:
        assert dropped is not None
        sentences.append(f"The card shows its value with no change: {_CHANGE_DROPPED[dropped]}.")
    if card.window_dropped is not None and isinstance(edit.window, Mapping):
        # Only the stored card had the window, so none is said: the edit asked for no years.
        sentences.append(_WINDOW_DROPPED)
    if reader.unread:
        logger.warning(
            "card edit: %s over the unread rows of %s writes %s%s",
            component_id,
            dict(frame_ref),
            patch,
            f"; its change was dropped ({dropped})" if dropped_now else "",
        )
    if card.cut is not None:
        mark: bool | None = True
    # A card on a sum reaches this only uncut, since a cut card on a sum is offered no change.
    elif not same_select(stored.get("select") or {}, written.get("select") or {}):
        mark = False
    else:
        mark = None
    return EditDecided(
        patch=patch, written=written, cut=mark, record=after, sentence=" ".join(sentences)
    )


async def redrawn(
    recorder: RecordingExecutor,
    *,
    stored: Mapping[str, Any],
    draft: Mapping[str, Any],
    move: UnitMove | ChangeMove,
    frame_ref: Mapping[str, Any],
    pair: Mapping[str, Any],
    write_deadline_s: float,
    drawn_at: int | None = None,
    record: CardRecord = NO_RECORD,
) -> EditDecided | dict[str, Any] | str:
    """The card `move` redraws on `frame_ref`, the refusal that ends the change before any write, or
    the sentence it ends on.

    The stored change's basis drops where the window moves or the new frame may lack a period it
    states. On unread rows such a card is written without its change. A fetch widened to a key
    number's change must reach `drawn_at`, or the change ends on `NO_DATA`.
    """
    viewed = await described(recorder, frame_ref)
    view = view_of(viewed)
    if view is None:
        logger.warning(
            "card change: %s's new frame %s has no view to decide over (%s)",
            move.component_id,
            dict(frame_ref),
            viewed.get("outcome"),
        )
        refused = viewed.get("refusal")
        return _edit_refused(refused) if isinstance(refused, Mapping) else {}
    # By year, since a quarterly frame's coverage ends on `2020-Q2`.
    coverage = [str(label) for label in view.get("coverage") or []]
    last = coverage[1][:4] if len(coverage) == 2 else ""
    if drawn_at is not None and last.isdigit() and int(last) < drawn_at:
        return NO_DATA
    edit = _redrawn_edit(stored, draft, move, drawn_at=drawn_at, record=record)
    request = revised_request(stored, edit, view, chosen=record.chosen_order)
    assert request is not None, "a redraw on a new frame gives a request"
    fixed = _fixed_ends(stored)
    basis_held: bool | None = None
    if drawn_at is not None and drawn_at == move.card.drawn_year and fixed:
        # The card draws its stored year again, so its fixed basis stands where the coverage has
        # each of its periods.
        basis_held = len(coverage) == 2 and all(
            period_inside(label, (coverage[0], coverage[1])) for label in fixed
        )
    moved = frame_moves_periods(
        _without_basis(stored) if basis_held is not None else stored,
        view,
        window=request.window,
        new_frame=edit.new_frame,
    )
    # A decided basis stands or falls on its coverage, and the window alone does not drop it.
    change_moved = moved if basis_held is None else not basis_held
    stored_change = stored.get("change")
    if basis_held is None:
        kept = revised_change(
            stored_change, stored=stored, window=request.window, periods_moved=moved
        )
    else:
        kept = dict(stored_change) if basis_held and isinstance(stored_change, Mapping) else None
    request = replace(request, change=kept)
    # A frame covering one period is the more specific reason, as `decide` gives it.
    reason: ChangeDropped = (
        "one_period" if len(coverage) == 2 and coverage[0] == coverage[1] else "not_held"
    )
    unheld = (
        f"The card shows its value with no change: {_CHANGE_DROPPED[reason]}."
        if basis_held is False
        else ""
    )
    decided = await _decided_on(
        recorder,
        component_id=move.component_id,
        stored=stored,
        edit=edit,
        request=request,
        drafted={key: draft[key] for key in ("title", "select") if key in draft},
        recreate=False,
        frame_ref=frame_ref,
        pair=pair,
        view=view,
        write_deadline_s=write_deadline_s,
        record=record,
        periods_moved=change_moved,
        worded=_change_sentence,
        dated=(
            span_words(move.change.start_year, move.change.end_year)
            if isinstance(move, ChangeMove) and isinstance(move.change, WindowChange)
            else None
        ),
    )
    if isinstance(decided, EditDecided) and unheld:
        return replace(decided, sentence=" ".join(filter(None, (decided.sentence, unheld))))
    if decided is not None:
        return decided
    written = {
        key: value
        for key, value in draft.items()
        if key != "window" and not (change_moved and key == "change")
    }
    if request.window is not None:
        written["window"] = dict(request.window)
    if request.order is not None and request.order.direction is not None:
        order = {"by": "value", "direction": request.order.direction}
        written["order"] = order | (
            {"period": request.order.period} if request.order.period is not None else {}
        )
    elif stored_order(stored) is not None:
        written.pop("order", None)
    elif moved and isinstance(held := written.get("order"), Mapping) and "period" in held:
        written["order"] = {key: value for key, value in held.items() if key != "period"}
    dropped = change_moved and isinstance(draft.get("change"), Mapping)
    sentence = unheld or (
        f"The card shows its value with no change: {_CHANGE_DROPPED['unread']}." if dropped else ""
    )
    return EditDecided(
        patch={},
        written=written,
        cut=None,
        record=edited_record(record, edit),
        sentence=sentence,
    )


def _fixed_ends(stored: Mapping[str, Any]) -> list[str]:
    """An end counted from the latest moves with the data and is left out."""
    change = stored.get("change")
    basis = change.get("basis") if isinstance(change, Mapping) else None
    if not isinstance(basis, list):
        return []
    return [str(end) for end in basis if isinstance(end, str | int) and not isinstance(end, bool)]


def _without_basis(stored: Mapping[str, Any]) -> dict[str, Any]:
    """For `frame_moves_periods`, where the basis is already judged."""
    change = stored.get("change")
    if not isinstance(change, Mapping):
        return dict(stored)
    return {**stored, "change": {key: value for key, value in change.items() if key != "basis"}}


async def described(recorder: RecordingExecutor, frame_ref: Mapping[str, Any]) -> dict[str, Any]:
    """`describe_frame`'s reply. A failed call is answered as a refusal, to repeat when it reads as
    transient. Any other exception is a fault of the harness and raises.
    """
    try:
        return await recorder(tool="describe_frame", args={"frame_ref": dict(frame_ref)})
    except Exception as exc:
        if transient(exc):
            logger.warning("card edit: describing %s failed: %r", dict(frame_ref), exc)
            refusal = harness_refusal(
                code=HarnessCode.TRANSIENT_UNAVAILABLE,
                message="The card's frame could not be described just now.",
                retry_mode=RetryMode.RETRY_AFTER_DELAY,
            )
            return {"outcome": "refusal", "refusal": refusal}
        if not isinstance(exc, (MCPError, ToolSurfaceUnavailableError)):
            raise
        logger.warning("card edit: describing %s failed for good", dict(frame_ref), exc_info=True)
        refusal = harness_refusal(
            code="internal_error", message=internal_error_message(subject="describe_frame")
        )
        return {"outcome": "refusal", "refusal": refusal}


def view_of(viewed: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """`None` for a refusal or an empty view."""
    if viewed is None or viewed.get("outcome") != "ok":
        return None
    view = viewed.get("view")
    return dict(view) if isinstance(view, Mapping) and view else None


@dataclass(frozen=True)
class _RevisedOffers:
    """The offers of a card revised in place. `card` is `None` when it offers no change."""

    card: dict[str, Any] | None
    changes: CardChanges | None


def revised_card(
    conversation: ConversationState,
    component_id: str,
    component: dict[str, Any],
    lineage: CardLineage | None,
    intent: Mapping[str, Any],
    *,
    places: bool,
    cut: bool | None = None,
) -> _RevisedOffers:
    """The offers of `component_id` after a revise in place, read from the revised card. One that
    cannot be read offers none, since the old offers describe a card the canvas no longer shows.
    """
    held = UnitCard.from_json((conversation.components.get(component_id) or {}).get(CARD_UNIT_KEY))
    blocks = ConversationBlocks(
        conversation.turn.specs, conversation.turns, definitions=conversation.held_definition
    )
    drawn = unit_card(component, lineage, blocks, total=held.total if held is not None else None)
    if drawn is None:
        return _RevisedOffers(card=None, changes=None)
    card = held if held is not None else drawn
    block = blocks.get(card.spec_id)
    # Whether a card stored with no encoding was cut is unknown, so it offers no years or places.
    if card.roles is not None or held is None:
        card = encoded(card, block, intent=intent, cut=cut, component=component)
    fact_summary = component.get("fact_summary")
    currencies = conversation.held_currencies()
    if not kept_card(card, block, fact_summary=fact_summary, currencies=currencies):
        return _RevisedOffers(card=None, changes=None)
    changes = card_changes(card, block, fact_summary=fact_summary, places=places)
    return _RevisedOffers(card=card.as_json(), changes=changes)


def record_revision(
    conversation: ConversationState,
    *,
    component_id: str,
    component: dict[str, Any],
    revision: int,
    title: str | None,
    runs: Mapping[str, Any] | None = None,
) -> None:
    """The digest entry must be a new dict, since the store runs this on a one-level copy of the
    live state.
    """
    entry = dict(conversation.components.get(component_id) or digest_entry(component))
    entry["revision"] = revision
    entry["fact_summary"] = component.get("fact_summary") or entry.get("fact_summary")
    if (warnings := revised_warnings(component, entry.get("warnings"))) is None:
        entry.pop("warnings", None)
    else:
        entry["warnings"] = warnings
    entry.update(drawn_series_ids(component))
    if title:
        entry["title"] = title
    conversation.components[component_id] = entry
    conversation.turn.components.append(
        turn_component_entry(
            component_id=component_id,
            type=entry.get("type"),
            title=entry.get("title"),
            action="revised",
            window=entry.get("time"),
            runs=runs,
        )
    )


def refresh_block(
    conversation: ConversationState,
    *,
    component_id: str,
    revision: int,
    title: str | None,
) -> bool:
    """True only if a block changed, so a card not composed or already up to date mints no empty
    manifest revision.
    """
    previous = conversation.composition
    if previous is None:
        return False
    blocks = [block.model_copy(deep=True) for block in previous.blocks]
    changed = False
    for block in blocks:
        if block.component_id == component_id and (
            block.revision != revision or (title and block.title != title)
        ):
            block.revision = revision
            if title:
                block.title = title
            changed = True
    if not changed:
        return False
    conversation.composition = next_manifest(previous, blocks, actor=CompositionActor.MODEL)
    return True
