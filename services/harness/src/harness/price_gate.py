"""The one gate every read of a part's data goes through: `serve_part`.

A part's prices are decided once per conversation, by part identity
(`harness.price_decisions.part_identity`), in the decision record
(`harness.graph.state.ORCHESTRATOR_PRICE_DECISIONS_KEY`). `serve_part` reads
that decision before anything else and says how `get_data` reads the part:
as asked, or through the series that serves it in the decided unit
(`harness.unit_series.resolve_series`). With no decision and the prices the
harness's to choose, the read decides (`default` or `default_refused`).
`fetch` (`harness.orchestrator_tools`) and a card's change of years or places
(`harness.studio_edit`) call it; nothing else calls `get_data` for a part.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from compiler.surface import ToolSurface
from planner.plan import SessionState, with_blocks
from pydantic import ValidationError

from harness.graph.state import (
    ORCHESTRATOR_SPECS_KEY,
    decide_price,
    price_decision,
    prices_before_decisions,
    record_unit_default,
    stored_mapping,
    unit_defaults,
)
from harness.price_decisions import decided, part_identity
from harness.tool_contracts import HarnessCode, measure_choice, settled_window
from harness.turn_budget import current_turn_budget
from harness.turn_records import NoPriceDefault, PriceDefault, price_default
from harness.unit_offer import (
    alternatives,
    definition_unit,
    ref_unit,
    served_unit,
    unit_offer,
    unit_phrase,
    unit_words,
)
from harness.unit_series import (
    RESOLVE_AGAIN,
    SERIES_REFUSALS,
    Refused,
    Served,
    default_entry,
    ref_facets,
    refused_entry,
    resolve_series,
    searched_entry,
    series_args,
    series_scope,
)
from harness.wire import RetryMode, UnitChoice

logger = logging.getLogger(__name__)

# The series each part is served through this turn: part spec_id -> the JSON
# of the unit, sibling and facets it was resolved with (`_link_key`) ->
# `{"spec_id", "link"}`, or `None` for one `get_data` refused as not held or
# stale (`_held_series`).
PRICE_SERIES_KEY = "orchestrator:price_series"

# `get_data` for a part: its arguments and the seconds it may take (`None`
# for no bound); raises as the caller's executor does.
GetData = Callable[[dict[str, Any], float | None], Awaitable[dict[str, Any]]]
# The result of a read this turn that retrieved what `get_data` with these
# arguments would, the block the same-data key reads beside them (`None` for
# a series, named by its spec_id alone); `None` for none.
AnsweredEarlier = Callable[[dict[str, Any], Mapping[str, Any] | None], Any]
# The block of a spec_id the conversation holds, `None` when it holds none.
BlockOf = Callable[[str], Mapping[str, Any] | None]

# Why a part whose first read named its unit in the scope is served in it.
_NAMED_UNIT = "The fetch named its unit, so every fetch of it this turn is served as searched."


@dataclass(frozen=True)
class Gated:
    """How the gate read a part: `args`, the `get_data` arguments sent;
    `key_block`, the block the same-data key reads beside them, `None` for a
    series; `entry`, the result's `unit_served` member or nothing;
    `served`, the series that served the part, `None` for the part as
    asked; and one of `data`, `get_data`'s answer, `replayed`, the result
    of the read this turn that retrieved the same data
    (`AnsweredEarlier`), `refusal`, the part's own refusal with no call
    made, or `error`, what the call raised."""

    args: dict[str, Any]
    key_block: Mapping[str, Any] | None
    entry: dict[str, Any] = field(default_factory=dict)
    served: Served | None = None
    data: dict[str, Any] | None = None
    replayed: Any = None
    refusal: dict[str, Any] | None = None
    error: BaseException | None = None


@dataclass(frozen=True)
class _SeriesFailed:
    """A series that served no data: why; `get_data`'s refusal code, `None`
    for a resolve Search refused or a call that raised; whether the same
    call may succeed again shortly (`retryable`); whether `get_data` was
    called (`fetched`); and for a `get_data` refusal, the refusal itself
    (`refused`), the arguments sent and the series refused."""

    reason: str
    code: str | None = None
    retryable: bool = False
    fetched: bool = True
    refused: dict[str, Any] | None = None
    sent: dict[str, Any] | None = None
    served: Served | None = None


@dataclass(frozen=True)
class _SeriesServed:
    """`get_data`'s answer from a series, or the earlier read it replays."""

    args: dict[str, Any]
    served: Served
    data: dict[str, Any] | None = None
    replayed: Any = None


def turn_time_left() -> float | None:
    """The seconds left before the request's wall-clock bound
    (`harness.turn_budget.TurnBudget.wall_left`), `None` with no budget."""
    budget = current_turn_budget.get()
    return budget.wall_left() if budget is not None else None


def _without_unit(scope: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """`scope` less its unit facet."""
    if scope is None:
        return None
    facets = {axis: facet for axis, facet in (scope.get("facets") or {}).items() if axis != "unit"}
    kept = {member: value for member, value in scope.items() if member != "facets"}
    return {**kept, **({"facets": facets} if facets else {})}


def _names_unit(scope: Mapping[str, Any] | None) -> bool:
    """Whether `scope`'s facets name the unit."""
    return "unit" in ((scope or {}).get("facets") or {})


def _scope_unit(scope: Mapping[str, Any] | None) -> UnitChoice | None:
    """The unit `scope`'s unit facet names, `None` when it names none the
    harness reads (`harness.unit_offer.ref_unit`)."""
    facet = ((scope or {}).get("facets") or {}).get("unit")
    return ref_unit(facet.get("ref") if isinstance(facet, Mapping) else facet)


def price_wanted(
    *,
    block: Mapping[str, Any] | None,
    scope: Mapping[str, Any] | None,
    surface: ToolSurface | None,
) -> PriceDefault | NoPriceDefault | None:
    """The default a read of the part whose block is `block`, over `scope`,
    its `get_data` scope less any unit it names, would take on its own
    (`harness.turn_records.price_default`, the window settled with the
    scope's in place, `settled_window`); `None` with no `surface` to read
    Search on, or no block."""
    if surface is None or not block:
        return None
    definition = dict(block.get("definition") or {})
    if scope is not None and scope.get("window") is not None:
        identity = {**(definition.get("identity") or {}), "requested_window": scope["window"]}
        definition["identity"] = identity
    return price_default(
        [block],
        window=settled_window({**block, "definition": definition}),
        other_prices=measure_choice(dict(block)).get("other_prices") or (),
    )


def _open(wanted: PriceDefault | NoPriceDefault | None) -> bool:
    """Whether the prices of a read wanting `wanted` are the harness's to
    choose: it would default, or covers one period of data that would."""
    return isinstance(wanted, PriceDefault) or (
        isinstance(wanted, NoPriceDefault) and wanted.reason == "single_period"
    )


def _unit(decision: Mapping[str, Any]) -> UnitChoice | None:
    """The unit `decision` names, `None` when it names none the harness reads."""
    try:
        return UnitChoice.model_validate(decision["unit"]) if decision.get("unit") else None
    except ValidationError:
        return None


def single_period_reason(block: Mapping[str, Any]) -> str:
    """Why a part whose first read this turn covered one period is served
    as searched over several."""
    served = served_unit(block)
    words = unit_words(served, unit_offer([block])) if served is not None else "its own unit"
    return (
        f"An earlier fetch of this data this turn covered one period in "
        f"{words[:1].lower()}{words[1:]}, so every fetch of it this turn is served in them."
    )


def unit_refusal(
    spec_id: str,
    block: Mapping[str, Any] | None,
    unit: UnitChoice | None,
    reason: str,
    *,
    retryable: bool,
) -> dict[str, Any]:
    """The refusal of a read of `spec_id`, decided in `unit` (`None` for a
    unit the harness cannot read), that could not be served in it, for
    `reason`: the part is served in that unit or not at all."""
    words = (
        unit_phrase(unit, unit_offer([block]) if block else None)
        if unit is not None
        else "the unit decided for it"
    )
    retry = RetryMode.RETRY_AFTER_DELAY if retryable else RetryMode.DO_NOT_RETRY
    return {
        "spec_id": spec_id,
        "refusal": f"This data is served in {words} in this conversation, and it could not be "
        f"fetched in them over this scope: {reason.rstrip('.')}. Fetch it over the scope "
        "an earlier fetch used, or answer without it.",
        "code": HarnessCode.UNIT_NOT_SERVED.value,
        "retry_mode": retry.value,
    }


def _wanted_link(
    part: str, scope: Mapping[str, Any] | None, unit: UnitChoice, sibling: str | None
) -> dict[str, Any]:
    """The link of a series serving `part` in `unit`, on the `sibling`
    route when one is named, over `scope`'s facets (`harness.unit_series.
    Served.link`)."""
    return {
        "part": part,
        "unit": unit.model_dump(mode="json", exclude_none=True),
        "sibling": sibling,
        "facets": ref_facets((scope or {}).get("facets")),
    }


def _link_key(link: Mapping[str, Any]) -> str:
    """The JSON of what a series is resolved with, from its `link`: the
    unit, the sibling and the scope's facets. A part's series this turn are
    held under it (`PRICE_SERIES_KEY`), so a decision on another unit never
    finds the series held for the first."""
    return json.dumps({key: link.get(key) for key in ("unit", "sibling", "facets")}, sort_keys=True)


def _sibling_for(
    block: Mapping[str, Any], decision: Mapping[str, Any], unit: UnitChoice
) -> str | None:
    """The constant reading `block` offers that serves the part in `unit`,
    read on the `sibling` route: the decision's own when `block` offers it,
    none on its `unit_request` route, else the first of `block`'s
    `resolved.alternative_measures` whose unit id names exactly `unit`."""
    offered = alternatives(block)
    if decision.get("sibling") in offered:
        return str(decision["sibling"])
    if decision.get("route") == "unit_request":
        return None
    return next(
        (spec_id for spec_id, definition in offered.items() if definition_unit(definition) == unit),
        None,
    )


def _held_series(
    state: SessionState,
    part: str,
    scope: Mapping[str, Any] | None,
    unit: UnitChoice,
    sibling: str | None,
) -> Served | None:
    """The series that serves `part` in `unit`, on the `sibling` route,
    over `scope`'s facets: the one this turn resolved (`PRICE_SERIES_KEY`),
    else the newest one a read linked to the part with that unit, route and
    facets, this turn or an earlier one (`unit_defaults`); `None` for none,
    or one `get_data` refused as stale this turn (`_drop_series`)."""
    wanted = _wanted_link(part, scope, unit, sibling)
    turn = stored_mapping(state, PRICE_SERIES_KEY).get(part) or {}
    key = _link_key(wanted)
    if key in turn:
        held = turn[key]
        if held is None:
            return None
        return Served(held["spec_id"], None, series_scope(scope), held["link"])
    for series, links in reversed(list(unit_defaults(state).items())):
        if wanted in links:
            return Served(series, None, series_scope(scope), wanted)
    return None


def _keep_series(state: SessionState, served: Served, block_of: BlockOf) -> None:
    """Keep `served` for the turn (`PRICE_SERIES_KEY`), under its part and
    what it was resolved with (`_link_key`), its block with the turn's
    (`ORCHESTRATOR_SPECS_KEY`), read through `block_of` for a series reused
    by its link, since a card drawn on it reads its changes from it, and its
    link with the conversation's (`record_unit_default`)."""
    part = served.link["part"]
    series = stored_mapping(state, PRICE_SERIES_KEY)
    kept = {"spec_id": served.spec_id, "link": dict(served.link)}
    state[PRICE_SERIES_KEY] = {
        **series,
        part: {**(series.get(part) or {}), _link_key(served.link): kept},
    }
    block = served.block if served.block is not None else block_of(served.spec_id)
    if block is not None:
        state[ORCHESTRATOR_SPECS_KEY] = with_blocks(
            stored_mapping(state, ORCHESTRATOR_SPECS_KEY), {served.spec_id: block}
        )
    record_unit_default(state, series=served.spec_id, link=served.link)


def _drop_series(state: SessionState, served: Served) -> None:
    """Forget `served`, which `get_data` refused as not held or stale
    (`RESOLVE_AGAIN`): the next read of its part in its unit over its
    facets resolves it, an earlier turn's link to it passed over."""
    part = served.link["part"]
    series = stored_mapping(state, PRICE_SERIES_KEY)
    state[PRICE_SERIES_KEY] = {
        **series,
        part: {**(series.get(part) or {}), _link_key(served.link): None},
    }


async def _series_outcome(
    get_data: GetData, args: dict[str, Any]
) -> dict[str, Any] | _SeriesFailed:
    """`get_data`'s answer to `args`, a read of a series, one with no
    observations included, or `_SeriesFailed` for a refusal or a call that
    raised."""
    try:
        data = await get_data(args, None)
    except Exception as exc:
        logger.info("series get_data(%s) raised: %r", args.get("spec_id"), exc)
        return _SeriesFailed(f"get_data did not answer ({type(exc).__name__}).", retryable=True)
    if data.get("outcome") == "ok":
        return data
    refusal = data.get("refusal") or {}
    code = refusal.get("code")
    return _SeriesFailed(
        refusal.get("message") or "get_data gave no reason",
        str(code) if code is not None else None,
        retryable=refusal.get("retry_mode") == RetryMode.RETRY_AFTER_DELAY.value,
        refused=data,
    )


def _scope_refusal(failed: _SeriesFailed) -> bool:
    """Whether `failed` is a `get_data` refusal of what the read asked, which
    the part would meet as well, rather than of the series: any refusal but
    one that resolving the series again could not mend (`RESOLVE_AGAIN`,
    after its one retry) or that names the series itself
    (`harness.unit_series.SERIES_REFUSALS`). A resolve Search refused and a
    call that raised are the series'."""
    return (
        failed.refused is not None
        and failed.served is not None
        and failed.code not in RESOLVE_AGAIN
        and failed.code not in SERIES_REFUSALS
    )


async def _serve_series(
    state: SessionState,
    *,
    part: str,
    block: Mapping[str, Any],
    unit: UnitChoice,
    sibling: str | None,
    args: dict[str, Any],
    surface: ToolSurface | None,
    get_data: GetData,
    answered_earlier: AnsweredEarlier | None,
    block_of: BlockOf,
) -> _SeriesServed | _SeriesFailed:
    """Serve `part`, whose block is `block`, in `unit` as `args`, the part's
    `get_data` arguments, read it: through the series held for the scope's
    facets (`_held_series`), else the one `resolve_series` answers, linked
    to the part once it serves or replays a read this turn. A refusal naming
    a stale or unheld series (`RESOLVE_AGAIN`) resolves it again, once."""
    scope = args.get("scope")
    failed: _SeriesFailed | None = None
    for _ in range(2):
        served = _held_series(state, part, scope, unit, sibling)
        if served is None:
            if surface is None:
                return _SeriesFailed("Search cannot be read here.", fetched=False)
            resolved = await resolve_series(
                surface, part=part, part_block=block, unit=unit, scope=scope, sibling=sibling
            )
            if isinstance(resolved, Refused):
                return _SeriesFailed(resolved.reason, retryable=resolved.retryable, fetched=False)
            served = resolved
        sent = series_args(served, args)
        found = answered_earlier(sent, None) if answered_earlier is not None else None
        if found is not None:
            _keep_series(state, served, block_of)
            return _SeriesServed(sent, served, replayed=found)
        outcome = await _series_outcome(get_data, sent)
        if not isinstance(outcome, _SeriesFailed):
            _keep_series(state, served, block_of)
            return _SeriesServed(sent, served, data=outcome)
        logger.info("series %s failed: %s", served.spec_id, outcome.reason)
        failed = replace(
            outcome, reason=outcome.reason.replace(served.spec_id, part), sent=sent, served=served
        )
        if outcome.code not in RESOLVE_AGAIN:
            break
        _drop_series(state, served)
    assert failed is not None
    return failed


async def _as_asked(
    args: dict[str, Any],
    block: Mapping[str, Any] | None,
    entry: dict[str, Any],
    *,
    get_data: GetData,
    answered_earlier: AnsweredEarlier | None,
    deadline: float | None = None,
) -> Gated:
    """The part read as `args` ask, its result carrying `entry`."""
    found = answered_earlier(args, block) if answered_earlier is not None else None
    if found is not None:
        return Gated(args, block, entry, replayed=found)
    try:
        data = await get_data(args, deadline)
    except Exception as exc:
        return Gated(args, block, entry, error=exc)
    return Gated(args, block, entry, data=data)


async def serve_part(  # noqa: PLR0911 -- one read per decision source
    state: SessionState,
    *,
    part: str,
    block: Mapping[str, Any] | None,
    args: dict[str, Any],
    surface: ToolSurface | None,
    get_data: GetData,
    block_of: BlockOf,
    decides: bool = True,
    deciding: dict[tuple[str, str], asyncio.Future[None]] | None = None,
    turn: str = "",
    answered_earlier: AnsweredEarlier | None = None,
) -> Gated:
    """Read `part`, whose block is `block`, as `args`, its `get_data`
    arguments, ask it, in the unit its decision names.

    The decision is read by the part's identity, then its spec_id, a part
    with no block keyed by its spec_id alone (`harness.graph.state.
    price_decision`):

    - `user` or `default`: the unit decided, on every read of the part. A
      block, or a scope naming the unit, in it is read as asked; another
      scope unit refuses `unit_not_served`; else the part is read through
      the series in that unit, or refused `unit_not_served` when none
      serves it (a resolve refused, a call that raised, a stale series
      after its retry, or a refusal naming the series, `harness.unit_series.
      SERIES_REFUSALS`), when no block is held to resolve one, or when the
      unit decided cannot be read. Any other refusal of the series is the
      part's own, its code, fix and mode kept. A `default` result names the
      unit served.
    - `default_refused`: read as asked, the result saying why where it
      would have defaulted.
    - none: with `decides`, the prices the harness's to choose and a
      conversation whose parts take a default (`harness.graph.state.
      prices_before_decisions`), this read decides, the first of the turn's reads of the part waiting on none
      (`deciding`, keyed by `turn` and identity): a scope naming the unit
      decides `default_refused` in it; a default whose series serves decides
      `default`, an answer with no observations included, one whose series
      fails `default_refused`, the part then
      read as asked within what is left of the turn; one period decides
      `default_refused`. Any other read is as asked.

    A series answer with no observations is the part's answer, with no
    second `get_data`. Every series that serves is linked to the part, its block kept.
    """
    scope = args.get("scope")
    identity = part_identity(block, part)
    wanted = price_wanted(block=block, scope=_without_unit(scope), surface=surface)
    open_ = _open(wanted)

    async def first() -> Gated:
        assert block, "a read with no block is never open"
        if _names_unit(scope):
            unit = _scope_unit(scope) or served_unit(block)
            decide_price(
                state, identity, decided(unit, source="default_refused", reason=_NAMED_UNIT), part
            )
            return await _as_asked(
                args, block, {}, get_data=get_data, answered_earlier=answered_earlier
            )
        if not isinstance(wanted, PriceDefault):
            reason = single_period_reason(block)
            decide_price(
                state,
                identity,
                decided(served_unit(block), source="default_refused", reason=reason),
                part,
            )
            return await _as_asked(
                args, block, {}, get_data=get_data, answered_earlier=answered_earlier
            )
        sibling = wanted.spec_id if wanted.route == "sibling" else None
        attempt = await _serve_series(
            state,
            part=part,
            block=block,
            unit=wanted.unit,
            sibling=sibling,
            args=args,
            surface=surface,
            get_data=get_data,
            answered_earlier=answered_earlier,
            block_of=block_of,
        )
        if isinstance(attempt, _SeriesFailed):
            entry = refused_entry(block, wanted.unit, attempt.reason)
            decide_price(
                state,
                identity,
                decided(served_unit(block), source="default_refused", reason=entry["reason"]),
                part,
            )
            # Read as searched once, within what is left of the turn.
            deadline = turn_time_left() if attempt.fetched else None
            return await _as_asked(
                args,
                block,
                {"unit_served": entry},
                get_data=get_data,
                answered_earlier=answered_earlier,
                deadline=deadline,
            )
        decide_price(state, identity, decided(wanted.unit, source="default", sibling=sibling), part)
        entry = {"unit_served": default_entry(block, wanted.unit)}
        return Gated(
            attempt.args, None, entry, attempt.served, attempt.data, replayed=attempt.replayed
        )

    decision = price_decision(state, identity, part)
    if decision is None and decides and open_ and not prices_before_decisions(state):
        key = (turn, identity)
        pending = (deciding or {}).get(key)
        while decision is None and pending is not None:
            await asyncio.shield(pending)
            decision = price_decision(state, identity, part)
            pending = (deciding or {}).get(key)
        if decision is None:
            future: asyncio.Future[None] = asyncio.get_running_loop().create_future()
            if deciding is not None:
                deciding[key] = future
            try:
                return await first()
            finally:
                if deciding is not None:
                    del deciding[key]
                future.set_result(None)
    if decision is None:
        return await _as_asked(
            args, block, {}, get_data=get_data, answered_earlier=answered_earlier
        )
    unit = _unit(decision)
    source = decision.get("source")
    if source == "default_refused":
        entry = (
            {"unit_served": searched_entry(block, str(decision["reason"]))}
            if block
            and isinstance(wanted, PriceDefault)
            and decision.get("reason")
            and not _names_unit(scope)
            else {}
        )
        return await _as_asked(
            args, block, entry, get_data=get_data, answered_earlier=answered_earlier
        )
    if unit is None:
        return Gated(
            args,
            block,
            refusal=unit_refusal(
                part, block, None, "the unit decided for it cannot be read", retryable=False
            ),
        )
    if _names_unit(scope):
        if _scope_unit(scope) == unit:
            return await _as_asked(
                args, block, {}, get_data=get_data, answered_earlier=answered_earlier
            )
        return Gated(
            args,
            block,
            refusal=unit_refusal(
                part,
                block,
                unit,
                "a scope that names another unit cannot fetch it in them",
                retryable=False,
            ),
        )
    if block and served_unit(block) == unit:
        return await _as_asked(
            args, block, {}, get_data=get_data, answered_earlier=answered_earlier
        )
    if not block:
        return Gated(
            args,
            block,
            refusal=unit_refusal(
                part, block, unit, "no block of it is held to read it in them", retryable=False
            ),
        )
    attempt = await _serve_series(
        state,
        part=part,
        block=block,
        unit=unit,
        sibling=_sibling_for(block, decision, unit),
        args=args,
        surface=surface,
        get_data=get_data,
        answered_earlier=answered_earlier,
        block_of=block_of,
    )
    entry = {"unit_served": default_entry(block, unit)} if source == "default" else {}
    if isinstance(attempt, _SeriesFailed):
        if _scope_refusal(attempt):
            # The series refused the scope, as the part would: the part's
            # own refusal, the series named as the part where the model reads it.
            return Gated(attempt.sent or args, None, entry, attempt.served, attempt.refused)
        return Gated(
            args,
            block,
            refusal=unit_refusal(part, block, unit, attempt.reason, retryable=attempt.retryable),
        )
    return Gated(attempt.args, None, entry, attempt.served, attempt.data, replayed=attempt.replayed)
