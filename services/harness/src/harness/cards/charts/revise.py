"""The edits a chart card takes: the stored request a revision starts from, the headline change, and the revised request and patch."""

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

# ----------------------------------------------------------------------------
# Revises


class Cleared(Enum):
    """The state of an edit's field the caller cleared (`CLEARED`), beside a value it
    sets and None for a field it does not name."""

    CLEARED = "cleared"


CLEARED = Cleared.CLEARED

# A field of an `Edit`: a value the caller sets, `CLEARED` when it clears the field,
# or None when it does not name it.
type Named[T] = T | Literal[Cleared.CLEARED] | None

# Columns a frame derives from a role, and columns that name no series: neither is a
# chart's compare.
DERIVED_SUFFIXES = ("_type", "_party_class", "_party_kind", "_party_whole", "_party_total")
NON_SERIES = frozenset({"provenance", "measurementMethod"})


@dataclass(frozen=True, kw_only=True)
class Edit:
    """What a revise names of a stored chart, in terms each surface maps its own to.

    `select`, `window` and `order` each say one of three things: None, not named, so
    the stored one stays; `CLEARED`, cleared (every series, no window, no order stated, so
    a ranked frame orders the chart); or a value, which replaces the stored one whole. An
    `order` of `UNORDERED` asks for the members in no order. `type` is a type other than the
    stored one, None for the stored one. `new_frame` says the chart is drawn on
    another frame than the stored one. Either makes the revise a create
    (`revised_request`).

    `compare` and `show` name members as `/mcp` does; an edit naming them and a
    `select` raises `ValueError` in `revised_request`. In place, a `compare` with no
    `show` leaves that dimension unbound, so `decide` cuts it or lists every member
    afresh, and a `show` lists members of the `compare`, else of the stored compare
    (`stored_compare`), beside every other key of the stored select
    (`shown_select`). On a create, `compare` is the dimension the surface bound as the series, the
    stored one unless the caller named another. `show` may be a ranked frame (a mapping) a
    surface resolves to its members before `revised_request`, which raises
    `ValueError` on one still unresolved."""

    type: ChartType | None = None
    select: Named[dict[str, Any]] = None
    compare: str | None = None
    show: tuple[str, ...] | Mapping[str, Any] | None = None
    window: Named[dict[str, Any]] = None
    order: Named[Order] = None
    new_frame: bool = False

    @property
    def draws(self) -> bool:
        """Whether the edit names anything the chart draws: a type, a select, members,
        a window, an order or a new frame. One naming none, such as a new title
        alone, reads no frame."""
        named = (self.type, self.select, self.compare, self.show, self.window, self.order)
        return self.new_frame or any(value is not None for value in named)


def same_select(stored: Mapping[str, Any], new: Mapping[str, Any]) -> bool:
    """Whether `new`, a `select`, selects what `stored` does. The platform stores a
    dimension's list of values sorted with its repeats dropped (dfo-apis
    `canonical_select`), so lists compare in that form."""

    def canonical(select: Mapping[str, Any]) -> dict[str, Any]:
        return {
            key: sorted(set(map(str, value))) if isinstance(value, list) else value
            for key, value in select.items()
        }

    return canonical(stored) == canonical(new)


def stored_compare(stored: Mapping[str, Any], view: Mapping[str, Any]) -> str | None:
    """The compare dimension of a stored chart: the `select` key whose value is a list,
    or, for a stat card, which `decide` binds to one value of its compare
    (`bound_select`), the key binding a dimension the frame's `view` holds several
    values of, the StatVar included, neither derived from a role nor naming no series
    (`DERIVED_SUFFIXES`, `NON_SERIES`). A one-series chart binds no such dimension and
    has none."""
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
    """The order a stored intent names, None for none and for one an `Order` cannot
    state: one by anything but value, or with no direction. A surface keeps such an
    order as stored when its edit names none. `chosen` is the order the card's user chose
    (`harness.cards.charts.cuts.CardRecord.chosen_order`): a stored order in another
    direction, or with none chosen, is one DFO gave the chart, and a user who chose no
    order keeps that choice (`UNORDERED`)."""
    order = stored.get("order")
    if chosen == "unordered" and (not order or order.get("by", "value") == "value"):
        return UNORDERED
    if not isinstance(order, Mapping) or order.get("by", "value") != "value":
        return None
    direction = order.get("direction")
    if direction not in ("ascending", "descending"):
        return None
    period = order.get("period")
    return Order(direction, None if period is None else str(period), chosen=direction == chosen)


# The change a headline built new states unless its request names one: the percent
# change between the window's ends, or with no window from the period before the one it
# draws (`ChartRequest.change`). `decide` states a difference instead on a series in a
# ratio unit (`stated_change`).
HEADLINE_CHANGE: Mapping[str, Any] = {"derivation": "percent_change"}


def new_headline_change(asked: Named[Mapping[str, Any]]) -> dict[str, Any] | None:
    """The change a headline built new asks `decide` for, by a create or by a revise
    that changes a chart's type to a headline: `asked`, the change its request names;
    none when it clears the change (`CLEARED`), asking for the value alone; else, when
    it names none, `HEADLINE_CHANGE`. A revise of a headline, to another frame
    included, asks `revised_change` instead, which keeps what is stored. Studio's Edit
    Card, both its decided and its drafted writes, and `/mcp`'s `chart`, its creates
    and revises, all ask it."""
    if asked is CLEARED:
        return None
    return dict(asked) if isinstance(asked, Mapping) else dict(HEADLINE_CHANGE)


def pointer_root(pointer: str | None) -> str | None:
    """The first segment of the RFC 6901 JSON Pointer `pointer`, unescaped; `None` for no
    pointer, for `""`, which names the whole document, and for `"/"`, which names the
    member `""` no payload's top level holds."""
    if not pointer or not pointer.startswith("/") or pointer == "/":
        return None
    return pointer[1:].split("/", 1)[0].replace("~1", "/").replace("~0", "~")


def change_refused(
    *, code: str | None, pointer_root: str | None, window: Mapping[str, Any] | None
) -> bool:
    """Whether the platform's refusal of a headline written with a change, its `code`
    and the root of its pointer into the intent (`pointer_root`), is a verdict on that
    change, so the headline is written once more without it. It is when the pointer's
    root is `change`, as for `stat_change_basis_observed` at `/change/basis`, and for
    `relative_period_on_closed_window` when the card's `window` holds no end counted
    from the latest, which leaves the change's basis the only one. With such a window
    the second write is refused the same way. Any other refusal stands: a change the
    schema refuses (`schema_invalid`), which is DFO's own fault, and a window the
    platform could not read just now."""
    if pointer_root == "change":
        return code != ErrorCode.SCHEMA_INVALID
    relative = any(isinstance(end, Mapping) for end in (window or {}).values())
    return code == HarnessCode.RELATIVE_PERIOD_ON_CLOSED_WINDOW and not relative


def frame_moves_periods(
    stored: Mapping[str, Any],
    view: Mapping[str, Any],
    *,
    window: Mapping[str, Any] | None,
    new_frame: bool,
) -> bool:
    """Whether a chart stored as `stored`, drawn again on the frame `view` describes
    under `window`, the window the request writes, states a period that frame may not
    hold. On a new frame (`new_frame`) a `window` other than the stored one
    (`window_of`) moves every period: the stored basis was worked out over the stored
    window, so it stands only where that window stands. A request naming no window
    moves a basis of fixed periods too, since the new frame draws its own latest
    period; a basis counted from the latest stays. Otherwise a period moves when
    it lies outside the view's coverage (`harness.cards.charts.binding.period_inside`): a
    period its change's basis compares, an end of its window, or the period its order
    ranks at. An end counted from the latest moves with the frame and is held. A view
    that states no coverage holds none of them, so a chart stating any is moved and
    never keeps a basis the new frame may lack. Studio's card changes and `/mcp`'s
    `chart` both ask it before `revised_change`."""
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
    """The change a revise of the `stored` chart asks `decide` for, keeping `change`
    (the stored one, or one the caller restated with the stored basis): its derivation
    and basis as stated, the basis dropped when the revise states another `window`
    (`window_of`), so `decide` works it out again over the new window's ends. A cleared
    window (None) states no new ends, so the basis stays, unless `periods_moved` says
    the chart is drawn on a frame whose coverage may not hold the periods it states
    (`frame_moves_periods`): then the basis drops whatever the window. None for no
    change, since a revise adds no change the request did not ask for. Studio's Edit
    Card and card changes and `/mcp`'s `chart` all ask it (`harness.studio.edit`,
    `harness.public_mcp.tools.chart`).

    A change kept over rows that were not read, as a headline moved to another member
    with its window kept, is not checked against the new member (`revise_patch` keeps
    it where `decide` dropped it as `unread`): whether the new member holds a positive
    value at the basis's first end is a fact of the rows that went unread, and a read
    that failed for now must not delete a change the edit did not touch. The check the
    change passed was against the member it was written for."""
    if not isinstance(change, Mapping):
        return None
    if not periods_moved and (
        window is None or window_of(window) == window_of(stored.get("window"))
    ):
        return dict(change)
    return {key: value for key, value in change.items() if key != "basis"}


# The order DFO gives a bar chart no order is stated for: largest first, where its
# frame's plan holds no one ranking to follow (`ChartRequest.stated_direction`).
BAR_ORDER = Order("descending", chosen=False)


def members_order(
    stored: Mapping[str, Any], *, type_: ChartType, chosen: ChosenOrder | None = None
) -> Named[Order]:
    """The order an edit naming other members of the `stored` chart, and naming no
    order, gives a `type_` chart. An order that ranks at no period orders any members
    alike (by value at the platform's own period, or by label), so it stays (None, not
    named). One that ranks at a period ranked the old members there, and none stored
    is none chosen. An order the user chose (`chosen`, as `stored_order` takes it) keeps
    its direction and drops that period; any other takes the order DFO gives a create of
    the members: largest first on a bar chart, none on any other. Studio's Edit Card and
    `/mcp`'s `chart` both name it (`harness.studio.edit`,
    `harness.public_mcp.tools.chart`)."""
    order = stored.get("order")
    if isinstance(order, Mapping) and order.get("period") is None:
        return None
    if (held := stored_order(stored, chosen=chosen)) is not None and held.chosen:
        return replace(held, period=None)
    return BAR_ORDER if type_ == "bar_chart" else CLEARED


# The fields of a stored intent a revise patches by value; a select is patched when it
# draws other series (`same_select`).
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
    """The patch a revise writes to move the `stored` intent to `intent`, the one
    `decide` gave: each of `_REVISED` that differs, null for one `intent` lacks, which
    the platform reads as clearing it, a window compared as the periods it bounds
    (`window_of`), and the select when it draws other series (`same_select`).

    Two stored fields stay when the revise could not state or read them. An order an
    `Order` cannot state (`stored_order` None) stays unless the revise names an order
    (`order_named`). A change `decide` dropped only because the rows went unread
    (`change_dropped` "unread") stays when `intent` keeps the stored window and the
    change asked for (`asked_change`) names no basis or the stored one, whatever
    members it draws: an edit of the members does not touch the change, the platform
    checked that change when it was written, and a read that failed for now must not
    delete it. It keeps the derivation `asked_change` states, which on a series in a
    ratio unit is a `difference` (`ChartIntent.asked_change`, `stated_change`). A
    revise on a frame whose coverage may not hold the periods the stored chart
    states (`periods_moved`, `frame_moves_periods`) keeps no such change, since the
    change it would keep compares periods the frame may lack, and keeps an order
    `Order` cannot state without the period it ranks at.

    On a frame of the one `span` (`frame_span`), a stored window holding the whole span
    and a stored order period equal to it are what `decide` leaves out
    (`_held_window`, `_card_order`), so they make no revision alone: with nothing else
    to patch the patch is empty, and beside another change they are patched null."""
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
    """The `stored` intent as `decide` writes it on a frame of the one `span`: a window
    holding the whole span is none, and an order's period equal to the span is none,
    since the platform ranks there anyway."""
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
    """The fields `revise_patch` patches between `stored` and `intent`."""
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
        # An absent derivation reads as a difference, so only a derivation that
        # differs in meaning patches the stored change.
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
    """The request a revise of the `stored` intent (as the platform returns it) by
    `edit` asks `decide` for, on the frame `view` describes; None when the edit names
    nothing the chart draws (`Edit.draws`) or only the stored type, so a title revise
    reads no frame.

    In place, the request's type, select, window and order are the stored ones with
    the edit's applied: a field not named stays, a cleared one is gone (`{}` for the
    select, every series), and a set one replaces the stored one whole. A window edit
    alone keeps the stored select, so a cut card keeps the members ranked in the old
    window; a `compare` with no `show` leaves its dimension to be cut or listed
    afresh. A stored window naming neither end reads as none (`window_of`). The
    request's `lists_every` is False, so a stored list of every member is a listed
    select to `decide`, and `ChartIntent.members` after a revise says `listed`.

    A type other than the stored one, or a new frame, is a create from the stored
    compare and the edit: the edit's select, else its compare (or the stored one) and
    its show, and its window and order; nothing else of the stored intent.

    The order's period is the stored one only when the request's select, window and
    frame are the stored ones and no `compare` is named without a `show`; otherwise it
    drops, and the platform ranks at its own period. A new type keeps it, since the
    series ranked and the period labels they hold are the same. A period the edit
    names afresh stands; one equal to the stored period counts as stored. `chosen` is the
    order the card's user chose (`stored_order`).

    `change` is None: each surface sets a headline's change from its own recipe.

    Raises:
        ValueError: The edit names a select beside a compare or a show, a show of a
            frame not yet resolved to its members, or a show on a chart with no
            compare to list it of.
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
    """The select a revised request draws as far as it is known before `decide`: its
    select, or the members its `show` lists; None for a compare left unbound, whose
    members `decide` chooses."""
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
    """The select an in-place `show` of `compare` draws on the `stored` chart: every
    key of the stored select but `compare` and the stored compare
    (`stored_compare`), with `compare` bound to the members `show` names, one value
    on a stat card. None for a stat card shown more or fewer than one member, which
    `bound_select` refuses as a create would."""
    if type_ == "stat_card" and len(show) != 1:
        return None
    dropped = {compare, stored_compare(stored, view)}
    kept = {key: value for key, value in (stored.get("select") or {}).items() if key not in dropped}
    return {**kept, compare: show[0] if type_ == "stat_card" else list(show)}
