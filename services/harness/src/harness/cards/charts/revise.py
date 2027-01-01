"""The edits a chart card takes, and the revised request and patch they give."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any, Literal

from harness.cards.charts.binding import dimension_count, period_inside
from harness.cards.charts.cuts import ChosenOrder
from harness.cards.charts.facts import UNORDERED, ChangeDropped, ChartRequest, ChartType, Order
from harness.cards.charts.intent import window_held_whole, window_of
from harness.pipeline.contracts import HarnessCode
from harness.wire.base import ErrorCode


class Cleared(Enum):
    """The state of an edit's field the caller cleared (`CLEARED`), beside a value it
    sets and None for a field it does not name."""

    CLEARED = "cleared"


CLEARED = Cleared.CLEARED

# A value the caller sets, `CLEARED` when it clears the field, or None when it does not name it.
type Named[T] = T | Literal[Cleared.CLEARED] | None

# Columns derived from a role, and columns that name no series: neither is a chart's compare.
DERIVED_SUFFIXES = ("_type", "_party_class", "_party_kind", "_party_whole", "_party_total")
NON_SERIES = frozenset({"provenance", "measurementMethod"})


@dataclass(frozen=True, kw_only=True)
class Edit:
    """What a revise names of a stored chart, in terms each surface maps its edit to. A value
    replaces the stored one whole.

    A `type` or `new_frame` makes the revise a create. `compare` and `show` exclude `select`:
    `revised_request` raises `ValueError` on both, and on a `show` that is still a ranked frame. In
    place, a `compare` with no `show` leaves that dimension unbound, so it is cut or listed afresh.
    A `show` alone lists members of the stored compare.
    """

    type: ChartType | None = None
    select: Named[dict[str, Any]] = None
    compare: str | None = None
    show: tuple[str, ...] | Mapping[str, Any] | None = None
    window: Named[dict[str, Any]] = None
    order: Named[Order] = None
    new_frame: bool = False

    @property
    def draws(self) -> bool:
        """An edit that changes nothing drawn, such as a new title alone, reads no frame."""
        named = (self.type, self.select, self.compare, self.show, self.window, self.order)
        return self.new_frame or any(value is not None for value in named)


def same_select(stored: Mapping[str, Any], new: Mapping[str, Any]) -> bool:
    """The platform stores a list sorted without repeats (dfo-apis `canonical_select`)."""

    def canonical(select: Mapping[str, Any]) -> dict[str, Any]:
        return {
            key: sorted(set(map(str, value))) if isinstance(value, list) else value
            for key, value in select.items()
        }

    return canonical(stored) == canonical(new)


def stored_compare(stored: Mapping[str, Any], view: Mapping[str, Any]) -> str | None:
    """The compare dimension of a stored chart: the `select` key with a list, or for a stat card,
    which is bound to one value of its compare, the key whose dimension has several values in the
    `view`.
    """
    select = stored.get("select") or {}
    for key, value in select.items():
        if isinstance(value, list):
            return key
    if stored.get("type") != "stat_card":
        return None
    plural = {
        str(dim.get("name"))
        for dim in view.get("dimensions") or []
        if isinstance(dim, Mapping)
        and dimension_count(dim) > 1
        and not str(dim.get("name")).endswith(DERIVED_SUFFIXES)
        and dim.get("name") not in NON_SERIES
    }
    return next((key for key, value in select.items() if key in plural and value), None)


def stored_order(stored: Mapping[str, Any], *, chosen: ChosenOrder | None = None) -> Order | None:
    """None also for an order `Order` cannot state, which a surface keeps as stored."""
    order = stored.get("order")
    if chosen == "unordered" and (not order or order.get("by", "value") == "value"):
        return UNORDERED
    if not isinstance(order, Mapping) or order.get("by", "value") != "value":
        return None
    direction = order.get("direction")
    if direction not in ("ascending", "descending"):
        return None
    period = order.get("period")
    return Order(
        direction,
        None if period is None else str(period),
        chosen=direction == chosen,
    )


# The change a new headline states unless its request names one. `decide` states a difference
# instead on a series in a ratio unit.
HEADLINE_CHANGE: Mapping[str, Any] = {"derivation": "percent_change"}


def new_headline_change(asked: Named[Mapping[str, Any]]) -> dict[str, Any] | None:
    """A revise of a headline asks `revised_change` instead, which keeps what is stored."""
    if asked is CLEARED:
        return None
    return dict(asked) if isinstance(asked, Mapping) else dict(HEADLINE_CHANGE)


# Where `POST /v2/components` points when it cannot draw an intent, without naming a part of it.
_INTENT_POINTER = "/select/intent"


def change_refused(
    *, code: str | None, pointer: str | None, window: Mapping[str, Any] | None
) -> bool:
    """`binding_invalid` at the whole intent is the answer to every intent that cannot be drawn.
    Where something other than the change was at fault, the second write is refused the same way. A
    relative period is the change's basis only where no end of the card's `window` is relative.
    """
    if pointer == _INTENT_POINTER:
        return code == ErrorCode.BINDING_INVALID
    relative = any(isinstance(end, Mapping) for end in (window or {}).values())
    return code == HarnessCode.RELATIVE_PERIOD_ON_CLOSED_WINDOW and not relative


def frame_moves_periods(
    stored: Mapping[str, Any],
    view: Mapping[str, Any],
    *,
    window: Mapping[str, Any] | None,
    new_frame: bool,
) -> bool:
    """On a new frame the stored basis stands only where the stored window does, and a basis of
    fixed periods moves when no window is named. An end counted from the latest moves with the
    frame, so it never counts. A view that states no coverage has none of the periods.
    """
    change = stored.get("change")
    basis = change.get("basis") if isinstance(change, Mapping) else None
    if new_frame:
        asked = window_of(window)
        if asked != window_of(stored.get("window")):
            return True
        fixed = isinstance(basis, list) and any(isinstance(end, str | int) for end in basis)
        if asked is None and fixed:
            return True
    window = window_of(stored.get("window")) or {}
    order = stored.get("order")
    stated = [
        *(basis if isinstance(basis, list) else []),
        window.get("start"),
        window.get("end"),
        order.get("period") if isinstance(order, Mapping) else None,
    ]
    labels = [str(period) for period in stated if isinstance(period, str | int)]
    if not labels:
        return False
    coverage = [str(label) for label in view.get("coverage") or []]
    if len(coverage) != 2:
        return True
    first, last = coverage
    return not all(period_inside(label, (first, last)) for label in labels)


def revised_change(
    change: Mapping[str, Any] | None,
    *,
    stored: Mapping[str, Any],
    window: Any,
    periods_moved: bool = False,
) -> dict[str, Any] | None:
    """The change a revise asks `decide` for, keeping the derivation and basis of `change`. Another
    `window` or `periods_moved` drops the basis, so that `decide` works it out again. A cleared
    window states no new ends, so the basis stays.
    """
    if not isinstance(change, Mapping):
        return None
    if not periods_moved and (
        window is None or window_of(window) == window_of(stored.get("window"))
    ):
        return dict(change)
    return {key: value for key, value in change.items() if key != "basis"}


# The order DFO gives a bar chart no order is stated for.
BAR_ORDER = Order("descending", chosen=False)


def members_order(
    stored: Mapping[str, Any], *, type_: ChartType, chosen: ChosenOrder | None = None
) -> Named[Order]:
    """The order an edit naming other members and no order gives a `type_` chart. A stored order
    with no period orders any members alike, so it stays (None). One with a period ranked the old
    members there: a user's keeps its direction only, and any other gives way to what a create
    takes.
    """
    order = stored.get("order")
    if isinstance(order, Mapping) and order.get("period") is None:
        return None
    if (held := stored_order(stored, chosen=chosen)) is not None and held.chosen:
        return replace(held, period=None)
    return BAR_ORDER if type_ == "bar_chart" else CLEARED


# A select is patched apart, when it draws other series.
_REVISED = ("title", "window", "order", "change")


def revise_patch(
    intent: Mapping[str, Any],
    stored: Mapping[str, Any],
    *,
    order_named: bool,
    asked_change: Mapping[str, Any] | None,
    change_dropped: ChangeDropped | None,
    periods_moved: bool = False,
    span: str | None = None,
) -> dict[str, Any]:
    """The patch that moves the `stored` intent to `intent`, null for a field `intent` lacks, which
    the platform reads as clearing it.

    An order an `Order` cannot state stays unless the revise names one. A change dropped only as
    `unread` stays while its window and basis do, since a read that failed for now must not delete
    it. With `periods_moved` no such change is kept, as the frame may lack its periods.

    On a frame of one `span`, a stored window or order period equal to it is no revision alone.
    """
    changes = _revise_changes(
        intent,
        stored,
        order_named=order_named,
        asked_change=asked_change,
        change_dropped=change_dropped,
        periods_moved=periods_moved,
    )
    if span is not None and not _revise_changes(
        intent,
        _as_decided_on_span(stored, span),
        order_named=order_named,
        asked_change=asked_change,
        change_dropped=change_dropped,
        periods_moved=periods_moved,
    ):
        return {}
    return changes


def _as_decided_on_span(stored: Mapping[str, Any], span: str) -> dict[str, Any]:
    """The `stored` intent as `decide` writes it on a frame of the one `span`."""
    held = dict(stored)
    if window_held_whole(stored.get("window"), span):
        held["window"] = None
    order = stored.get("order")
    if isinstance(order, Mapping) and str(order.get("period")) == span:
        held["order"] = {key: value for key, value in order.items() if key != "period"}
    return held


def _revise_changes(
    intent: Mapping[str, Any],
    stored: Mapping[str, Any],
    *,
    order_named: bool,
    asked_change: Mapping[str, Any] | None,
    change_dropped: ChangeDropped | None,
    periods_moved: bool,
) -> dict[str, Any]:
    patch = {key: intent.get(key) for key in _REVISED if intent.get(key) != stored.get(key)}
    if window_of(intent.get("window")) == window_of(stored.get("window")):
        patch.pop("window", None)
    kept_select = same_select(stored.get("select") or {}, intent.get("select") or {})
    if not kept_select:
        patch["select"] = intent.get("select") or {}
    if not order_named and "order" not in intent and stored_order(stored) is None:
        patch.pop("order", None)
        held = stored.get("order")
        if periods_moved and isinstance(held, Mapping) and "period" in held:
            patch["order"] = {key: value for key, value in held.items() if key != "period"}
    stored_change = stored.get("change")
    stored_basis = stored_change.get("basis") if isinstance(stored_change, Mapping) else None
    asked_basis = None if asked_change is None else asked_change.get("basis")
    if (
        change_dropped == "unread"
        and not periods_moved
        and "window" not in patch
        and asked_change is not None
        and asked_basis in (None, stored_basis)
    ):
        patch.pop("change", None)
        # An absent derivation reads as a difference, so only one that differs in meaning is a
        # change.
        derivation = asked_change.get("derivation")
        if (
            isinstance(stored_change, Mapping)
            and derivation is not None
            and (stored_change.get("derivation") or "difference") != derivation
        ):
            patch["change"] = {**stored_change, "derivation": derivation}
    return patch


def revised_request(
    stored: Mapping[str, Any],
    edit: Edit,
    view: Mapping[str, Any],
    *,
    chosen: ChosenOrder | None = None,
) -> ChartRequest | None:
    """The request a revise of the `stored` intent asks `decide` for, None when the edit names
    nothing the chart draws or only the stored type. Each surface sets the headline's `change`
    itself.

    A window edit alone keeps the stored select, so a cut card keeps the members ranked in the old
    window. The order's period drops when the select, window, frame or compared members change. A
    type change or a new frame is a create from the stored compare and the edit.

    Raises `ValueError` for a select beside a compare or a show, a show that is still a ranked
    frame, and a show on a chart with no compare.
    """
    members_named = edit.compare is not None or edit.show is not None
    if edit.select is not None and members_named:
        raise ValueError("an edit names a select or members, not both")
    if isinstance(edit.show, Mapping):
        raise ValueError("an edit's show frame is resolved to its members first")
    stored_type = stored.get("type")
    retyped = edit.type is not None and edit.type != stored_type
    if not (retyped or replace(edit, type=None).draws):
        return None
    creates = retyped or edit.new_frame
    type_: ChartType = stored["type"] if edit.type is None else edit.type
    stored_select = dict(stored.get("select") or {})
    stored_window = window_of(stored.get("window"))
    stored_order_ = stored_order(stored, chosen=chosen)

    select: dict[str, Any] = {}
    compare: str | None = None
    show: tuple[str, ...] | None = None
    if edit.select is not None:
        select = {} if edit.select is CLEARED else dict(edit.select)
    elif members_named or creates:
        compare = edit.compare if edit.compare is not None else stored_compare(stored, view)
        show = None if edit.show is None else tuple(edit.show)
        if show is not None and compare is None:
            raise ValueError("an edit's show names members of a compare the chart has none of")
        shown = None
        if show is not None and compare is not None and not creates:
            shown = shown_select(stored, compare=compare, show=show, view=view, type_=type_)
        if shown is not None:
            select, compare, show = shown, None, None
    else:
        select = stored_select

    if edit.window is CLEARED:
        window = None
    elif edit.window is not None:
        window = window_of(edit.window)
    else:
        window = None if creates else stored_window

    if edit.order is CLEARED:
        order = None
    elif edit.order is not None:
        order = edit.order
    else:
        order = None if creates else stored_order_

    if order is not None and order.period is not None:
        fresh = isinstance(edit.order, Order) and (
            stored_order_ is None or edit.order.period != stored_order_.period
        )
        ranked = (
            not edit.new_frame
            and window == stored_window
            and (drawn := _revised_select(type_, select, compare, show)) is not None
            and same_select(stored_select, drawn)
        )
        if not (fresh or ranked):
            order = replace(order, period=None)

    return ChartRequest(
        type=type_, select=select, compare=compare, show=show, window=window, order=order
    )


def _revised_select(
    type_: str, select: dict[str, Any], compare: str | None, show: tuple[str, ...] | None
) -> dict[str, Any] | None:
    """The select known before `decide`, None for a compare left unbound, whose members it chooses."""
    if compare is None:
        return select
    if show is None:
        return None
    return {compare: show[0] if type_ == "stat_card" and len(show) == 1 else list(show)}


def shown_select(
    stored: Mapping[str, Any],
    *,
    compare: str,
    show: tuple[str, ...],
    view: Mapping[str, Any],
    type_: str,
) -> dict[str, Any] | None:
    """None for a stat card not shown exactly one member, which `bound_select` refuses."""
    if type_ == "stat_card" and len(show) != 1:
        return None
    dropped = {compare, stored_compare(stored, view)}
    kept = {key: value for key, value in (stored.get("select") or {}).items() if key not in dropped}
    return {**kept, compare: show[0] if type_ == "stat_card" else list(show)}
