"""The rules for a card on a frame whose period follows the latest data.

A rolling frame is a derived frame whose recipe states a period against the
latest one (the runner's recipe gives it an `anchor`). The latest period is the
newest one at least half of a population of series hold, and the population is
hashed into the frame's rolling op-specs, so a frame stands for one population.
Two rules follow. A card must stand on the frame of the series it draws, and a
card whose period moves must not name in its title a period it will move past,
one worked out from the latest data.

`RollingCards.admit` applies both rules to one `write_component` call.
`harness.studio.clients.executor.McpExecutor` runs it on every write, the one
call every card passes through: the orchestrator's `make_charts` and the Edit
Card route.

A create (an intent with a `frame_ref` and no `component_id`):

1. On a rolling frame, `title_refusal` refuses a title naming one of the
   frame's resolved periods (`frame_periods`): the recipe's latest period and
   each window bound or filter year a rolling reference set. A year the plan
   fixed, and any other number, may be named.
2. On a rolling frame, `card_selection` keeps the dimensions of the card's
   select that say which series count: one the frame's population already
   binds, and one that lists fewer values than the frame's view holds for it.
   A dimension pinned to the only value the frame holds narrows nothing.
3. A selection that keeps nothing leaves the write as it is: the card draws the
   frame its recipe describes, whose latest period was taken over the roots the
   recipe names (its stored `anchor_roots` included), and a refresh takes it
   over them again. Otherwise `dfo_analysis_engine.spec.rolling.anchor_populations`
   builds the card's populations from the recipe's tree, that selection, and
   the column names of each root frame the tree reads
   (`common.apis.recipe.read_roots`). A root is read from the store under the
   pair the recipe names it by, the pair dfo-apis' analysis runner gave it.
   data-mcp registers a frame under a pair of its own, which agrees with the
   runner's for the default rendering alone, so a root the store holds nothing
   for under the runner's pair (one with columns, or one past the store's
   retention) is read again at its dataset's latest stored version
   (`data_mcp.get_data.version_path.read_recorded_root`) under the pair that read
   names; a summed or cut root refuses there. A replay that follows takes that read
   in place of its own. A card whose populations cannot be built is refused
   `rolling_replay_refused`.
4. Populations equal to the frame's own leave the write as it is. Otherwise the
   recipe is replayed with them, which resolves the latest period again over
   the tree's own rolling roots, runs the rolling steps on it, and gives the
   new frame dfo-apis' analysis runner stored with its recipe. The write is
   sent with that frame in place of the one it named, once the title has passed
   the new frame's resolved periods too.
5. An intent that itself states a relative period has its periods resolved by
   the platform as it stores the card. `written_title_refusal` reads them from
   the stored card and refuses a title naming one, after the write: the
   platform then holds a revision that no canvas shows.

A revise (a patch with a `component_id`) is judged as the stored intent with
the patch merged in, under the rules a create meets. The stored card is read
only for a patch that could break a rule: one that changes `select`, `window`
or `change` (the members that can move the periods a card resolves), or whose
title holds four digits in a row. Its title is held to the frame's resolved
periods. A merged card that states a relative period is marked like a create
that does (step 5): its title is judged after the write, against the periods
the new revision resolved. A patch that changes none of those three members
leaves those periods as the stored revision resolved them, so its title is
also judged before the write, against the window and the `change.basis` the
stored card resolved, and no revision is stored for a title that would be
refused. A revise cannot move a card to another frame, so a select that counts
other series is refused `rolling_select_needs_new_frame`, and the caller
writes the merged intent as a new card.

The first card on a rolling frame that names a selection reads those roots'
column names: one store read for each, and a mint request to apis for each the
store holds nothing for under the runner's pair. Names read through a mint of
another version of a root's dataset are not kept, so the next card mints again.
Cards written side by side on the frame share that read. One replay costs a
mint request to apis for each root that read did not mint, one `resolve_anchor`
call, one call of each rolling verb and of every verb above it (a population is
part of an op-spec's identity, so each mints a new frame) on dfo-apis'
analysis runner, and one read of the final frame's recipe.

A replay's frame is kept, for the `MAX_REPLAYS_KEPT` most recently used, under
the frame it was replayed from, the populations, and the dataset version the
replay read each root at (`harness.cards.rolling.recipe_replay.Replayed.roots`),
so a later card of the same series on that frame is written on it with no call.
A card looks a replay up under the versions the frame's last replay read, or
those of the roots it minted itself for their columns. Kept column names and
kept replays serve cards for `KEPT_FOR_S`, so a dataset that moves is seen by
the first card written that long after the read that last saw it, and a replay
over the new version is kept under that version, not under the one it replaced.

A replay that gave no frame is kept, so the cards drawn beside it on the same
series are withheld without another attempt: for the wait the replay itself
named when it ended `Pending` (a second or two, after which the runner answers
the next attempt's finished steps from the frames it stored), and for
`WITHHELD_FOR_S` when it was refused, ran past its hard stop, or had no
replayer. A card's column read and its replay share one deadline of
`CARD_REPLAY_DEADLINE_S`, however many roots the recipe has, and each is
cancelled `_HARD_STOP_GRACE_S` after it, when the card also stops waiting. A
card that joins a read or a replay another card started waits no longer than
its own hard stop. A card that stops waiting on a replay at its hard stop holds
the replay's series as a replay that ran past its hard stop does. A replay
keeps its own frame or refusal, so one that ends after its cards stopped
waiting still serves the next card. A column read that was refused or ran past
its hard stop is held the same way, for `WITHHELD_FOR_S`, so the cards on that
frame mint no root again until the hold lapses. A root whose dataset moved
between its mint and its read is minted once more, as a replay is replayed once
more, and a read whose root moved on both mints is held for the wait a replay
that ends so names. Any other read that ended pending is tried again by the
next card.

Whether a frame rolls is read from its recipe alone (`RollingCards.frame`). The
recipe is the one dfo-apis' analysis runner stored with the frame. A recipe at
`common.apis.recipe.RECIPE_SCHEMA_VERSION` keeps its form under its pair, so what is
read from it is kept. Any other may be rewritten under the same pair by dfo-apis'
recipe migration, so it is read again on each write and nothing read from it is
kept: a card withheld as `recipe_not_migrated` replays the migrated recipe once
its wait has passed.

A card, created or revised, that states a relative period on a frame that
does not roll is refused `relative_period_on_closed_window` when the dataset's definition ends at a
stated year: such a frame is rebuilt over the same years for good, so the card
could never move. A definition with no end year, or of another kind, is drawn.

Studio and `/mcp` read that window the same way, from stored objects any instance
can read (`RollingCards.window`). A frame rests on the retrievals
`RollingCards.retrievals` names: a dataset frame on its own mint record, and a
derived frame on its recipe's roots. The window of a frame resting on one retrieval
is the `requested_window` of the definition that retrieval names, else of the
definition under the frame's own `spec_id` when it has no record. The definition is
the identity the definition store holds. On a miss, a record's definition is read from
dfo-apis' definition route for the dataset version the record names
(`common.apis.client.LiveApisClient.read_version_definition`), and the definition of a
frame with no record is the `/v2` definition dfo-apis stores for its dataset (route 6,
`common.apis.client.LiveApisClient.read_dataset_definition`). Neither read rebuilds
anything there. A record whose definition neither holds, or whose version dfo-apis could
not be read for, states the window in its own `scope.window`. A frame resting on
several retrievals has no window, so a card stating a relative period on it is
written as asked. A card is judged on the frame its write draws, read from the
`frame_ref`'s `spec_id` and `content_version` alone, as presentation-mcp reads them. A
`spec_` id passed with no version is judged by its own definition, read the same way;
with none held no version names a manifest to ask dfo-apis for, so the card is written
as asked, logged at WARNING. A `frame_ref` whose ids fail their patterns names no stored frame, so
its card is written as asked and the platform refuses the ref itself. When no stored object states the window, the card refuses
(`WindowUnread`): `frame_unavailable` when nothing was found,
`frame_integrity_failed` when an object failed its check, dfo-apis' code when it no
longer holds the version (`snapshot_not_found`, `spec_not_found`,
`snapshot_revoked`, `artifact_expired`), `recipe_not_found` or dfo-apis' own code
for a derived frame whose recipe it does not serve, and `service_unavailable`, to
repeat, for a store or dfo-apis that could not be read or a read past
`WINDOW_WAIT_S`. Each surface words these refusals its own way.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal, Protocol

import rfc8785
from analysis_mcp.runner.derived import DerivedUnread
from common.apis.errors import LiveApisError, LiveApisNotConfigured, LiveApisTransportError
from common.apis.identity_view import identity_window as stated_window
from common.apis.recipe import read_roots, recipe_migration
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.mint_record import MintRecord, read_mint_record
from common.materialisation.records.record_lookup import record_lookup_client
from common.materialisation.records.record_verdict import Verdict, frame_verdict
from common.materialisation.store import FrameExpired, FrameIntegrityError, FrameTooLarge
from common.materialisation.stores.holder import get_store
from common.mcp.refusal import RetryMode
from common.service.call_limit import CallDeadline
from common.service.caller import STUDIO_SURFACE
from common.service.flight import FlightClosedError, SingleFlight
from common.service.lifecycle import LIFECYCLE
from common.service.row_budget import RowBudgetExhausted, row_budget
from data_mcp.definitions.holder import get_store as definition_store
from data_mcp.definitions.identity import IdentityMismatch
from data_mcp.definitions.protocol import SCHEMA_VERSION, DefinitionStoreUnavailable
from data_mcp.get_data.version_path import RootRead, VersionPending, read_recorded_root
from data_mcp.upstream.deadline import EXTERNAL_CALL_BUDGET, use_call_budget
from dfo_analysis_engine.spec.rolling import (
    anchor_populations,
    canonical_populations,
    flat_populations,
)
from dfo_frame_grammar.grammar import parse_time_period
from fastmcp.tools import ToolResult
from pydantic import ValidationError

from harness.cards.frames.derived import derived_recipe
from harness.cards.rolling.recipe_replay import (
    MintRoot,
    Pending,
    Refused,
    Replayed,
    minted_root_refusal,
    recipe_refusal,
    refusing_walk,
    replay_stop,
    retried_on_upstream_change,
)
from harness.pipeline.contracts import HarnessCode, harness_refusal
from harness.pipeline.surface.context import shared_work_context
from harness.pipeline.surface.tool_surface import ToolSurfaceUnavailableError
from harness.plan.state.plan_slots import requested_window

__all__ = [
    "CALLER_WAIT_RETRY_S",
    "CARD_REPLAY_DEADLINE_S",
    "KEPT_FOR_S",
    "MAX_FRAMES_KEPT",
    "MAX_REPLAYS_KEPT",
    "REPLAYS_BUSY_RETRY_S",
    "WINDOW_KEPT_S",
    "WINDOW_READ_LIMIT_S",
    "WINDOW_RETRY_S",
    "WINDOW_WAIT_S",
    "WITHHELD_FOR_S",
    "AdmittedWrite",
    "CardReplay",
    "CardWithheld",
    "ClosedWindow",
    "DrawnPeriods",
    "Retrievals",
    "RollingCards",
    "RollingFrame",
    "WindowUnread",
    "axis_window",
    "card_selection",
    "drawn_period_window",
    "frame_periods",
    "holds_relative_period",
    "identity_window",
    "merged_card",
    "named_year",
    "resolved_basis",
    "title_refusal",
    "written_title_refusal",
]

logger = logging.getLogger(__name__)

# The `message` of each refusal a card whose period moves can meet before it is
# written, for the person or model that asked for the card.
_TITLE_MESSAGE = (
    "The title names {period}, which this card worked out from the latest data and will "
    "move past when newer data arrives. Give it a title that leaves that period out."
)
_PENDING_MESSAGE = (
    "The latest period of the series this card shows could not be worked out in time. "
    "Asking again shortly may work."
)
_NOT_MIGRATED_MESSAGE = (
    "The latest period of the series this card shows could not be worked out yet. "
    "An operator step on the data service clears it."
)
_REFUSED_MESSAGE = (
    "The latest period of the series this card shows could not be worked out, so the "
    "card was not drawn."
)
_NOT_CONFIGURED_MESSAGE = (
    "This deployment cannot work out the latest period of a card's own series, so the "
    "card was not drawn."
)
_CLOSED_WINDOW_MESSAGE = (
    "This data is defined to end at {end_year}, so a period counted back from the latest "
    "data would never move on it. Fetch it again with scope window "
    '{{"kind": "range", "start_year": Y}} and no end_year, then draw the card on that frame.'
)
_NEW_FRAME_MESSAGE = (
    "The series now selected have another latest period than the card's data was "
    "computed for, so the card cannot be changed in place."
)

# Seconds a card is told to wait when `max_replays` replays are running.
REPLAYS_BUSY_RETRY_S: Final = 5.0
# Seconds a frame's window, as `kept_window` read it, serves the calls that follow. A
# frame's window is fixed when it is fetched, so this only bounds what is held.
WINDOW_KEPT_S: Final = 60.0
# Seconds a window read may run, whoever waits on it. Its caller stops waiting sooner.
WINDOW_READ_LIMIT_S: Final = 30.0
# Seconds a card waits on its frame's window read (`RollingCards.window`); a read that
# takes longer refuses `service_unavailable` to repeat, and goes on for the retry.
WINDOW_WAIT_S: Final = 2.0
# Seconds a card is told to wait when its frame's window could not be read.
WINDOW_RETRY_S: Final = 5.0
# Seconds a card is told to wait when its caller stopped waiting on the work it joined,
# which runs on to its own deadline and serves the next call.
CALLER_WAIT_RETRY_S: Final = 5.0
# The fewest seconds a caller must have left (its `deadline`) for its card to start or join
# a column read or a replay: a mint is sent at once, and a caller below this leaves
# before the first answer could arrive.
MIN_CALLER_WAIT_S: Final = 2.0
# Seconds one replay has before it starts no new step. A root mint starts only
# with 25 s of it left (`data_mcp.upstream.deadline.EXTERNAL_CALL_BUDGET`).
CARD_REPLAY_DEADLINE_S: Final = 45.0
# How long after its deadline a replay is cancelled. The deadline stops new
# steps; this bounds the one already in flight.
_HARD_STOP_GRACE_S: Final = 8.0
# Seconds a replay that was refused, ran past its hard stop, or had no replayer
# withholds the cards of its series without another attempt. That is longer than
# one replay, so cards drawn beside it share it. A replay that ended `Pending` is
# kept for its own `retry_after_s` instead.
WITHHELD_FOR_S: Final = 90.0
# Seconds a frame's kept root column names, and a kept replay, serve cards. A
# replay mints its roots at their dataset's version then, so a dataset that moves
# is seen by the first card written this long after the read that last saw it,
# with no version call per card. Cards written in one turn fall well inside it.
KEPT_FOR_S: Final = 300.0
# Frame answers kept, least recently used out first. A rolling frame's entry
# holds its whole recipe, which presentation-mcp caps at 1,000,000 encoded bytes
# and which is a few thousand for a plan of a handful of steps.
MAX_FRAMES_KEPT: Final = 128
# Replayed frames kept, least recently used out first. An entry is two frame
# pairs and one population list, under a kilobyte.
MAX_REPLAYS_KEPT: Final = 1024

_DERIVED_PREFIX = "ops_"
_ROLLING = "rolling"
# The refusal of a window read that may pass if repeated.
_UNAVAILABLE = "service_unavailable"
# Why a card or a window read met the process's shutdown (`common.service.lifecycle`).
_CLOSED = "the rolling cards are closed"
# The codes of a window no stored object states.
_FRAME_UNAVAILABLE = "frame_unavailable"
_INTEGRITY_FAILED = "frame_integrity_failed"
_RECIPE_NOT_FOUND = "recipe_not_found"

_YEAR = re.compile(r"\d{4}")
# The members of a revise patch that can move the periods a card resolves.
_PERIOD_MEMBERS: Final = frozenset({"select", "window", "change"})


def _relative(period: object) -> bool:
    return isinstance(period, Mapping)


def merged_card(stored: Mapping[str, Any], patch: Mapping[str, Any]) -> dict[str, Any]:
    """The card a revise leaves: `stored` with `patch` merged in. Top-level members
    replace whole and `null` deletes, as the platform merges a revise."""
    return {key: value for key, value in {**stored, **patch}.items() if value is not None}


def identity_window(identity: Any) -> Mapping[str, Any] | None:
    """The window a definition's identity document states, in the version 1 form
    (`common.apis.identity_view`), `None` when it states none (`RollingCards.window`)."""
    return stated_window(identity) if isinstance(identity, Mapping) else None


@dataclass(frozen=True, kw_only=True)
class _Stated:
    """The window a dataset's definition states, `None` for none."""

    window: Mapping[str, Any] | None


def holds_relative_period(intent: Mapping[str, Any]) -> bool:
    """Whether `intent` states a period against the latest one: a side of its
    `window`, or an entry of its `change.basis`, that is an object."""
    periods: list[Any] = []
    window = intent.get("window")
    if isinstance(window, Mapping):
        periods += [window.get("start"), window.get("end")]
    change = intent.get("change")
    if isinstance(change, Mapping) and isinstance(change.get("basis"), list):
        periods += change["basis"]
    return any(_relative(period) for period in periods)


def frame_periods(recipe: Mapping[str, Any]) -> frozenset[str]:
    """The periods of a rolling recipe that were worked out from the latest data:
    its anchor's period, and each window bound and filter value a rolling
    reference governs. A bound the plan stated as a fixed year is not one. A
    recipe with a null anchor, which `RollingCards.frame` refuses, gives the
    latter alone."""
    anchor = recipe["anchor"]
    periods = {str(anchor["period"])} if anchor is not None else set()

    def walk(node: Mapping[str, Any]) -> None:
        if "root" in node:
            return
        parameters = node["op_spec"]["parameters"]
        overlay = parameters.get(_ROLLING)
        if isinstance(overlay, Mapping):
            periods.update(
                str(parameters[name]) for name, reference in overlay.items() if _relative(reference)
            )
        periods.update(
            str(predicate["value"])
            for predicate in parameters.get("predicates", ())
            if _relative(predicate.get(_ROLLING))
        )
        for child in node["inputs"].values():
            walk(child)

    walk(recipe["tree"])
    return frozenset(periods)


def title_refusal(title: object, periods: Iterable[object]) -> dict[str, Any] | None:
    """The `title_quotes_rolling_period` refusal of a title that names one of
    `periods`, `None` for any other title.

    A period is named when the digits of one of its years stand in the title
    with no digit on either side, so "FY2024" and "2024Q4" name 2024 and
    "12024" does not. The refusal's `message` and `fix.period` name the first
    such year. A year outside `periods` may be named: "Agenda 2030", or the
    fixed first year of a window whose end moves.
    """
    year = named_year(title, periods)
    if year is None:
        return None
    refusal = harness_refusal(
        code=HarnessCode.TITLE_QUOTES_ROLLING_PERIOD, message=_TITLE_MESSAGE.format(period=year)
    )
    return {**refusal, "fix": {"period": year}}


def named_year(title: object, periods: Iterable[object]) -> str | None:
    """The first year of `periods`, in order, whose digits stand in `title`
    with no digit on either side, or None when it names none of them."""
    text = str(title or "")
    years = sorted({year for period in periods for year in _YEAR.findall(str(period))})
    return next((year for year in years if re.search(rf"(?<!\d){year}(?!\d)", text)), None)


def written_title_refusal(
    intent: Mapping[str, Any],
    *,
    title: object,
    window: Mapping[str, Any] | None,
    basis: Sequence[object] | None,
) -> dict[str, Any] | None:
    """`title_refusal` against the periods the platform resolved for the relative
    periods `intent` states.

    Args:
        intent: The stored intent.
        title: The card's title.
        window: The stored card's resolved window, `{start, end}` as labels.
        basis: The stored card's resolved `change.basis`, as labels.
    """
    resolved: list[object] = []
    stated = intent.get("window")
    if isinstance(stated, Mapping) and window is not None:
        resolved += [window.get(side) for side in ("start", "end") if _relative(stated.get(side))]
    change = intent.get("change")
    stated_basis = change.get("basis") if isinstance(change, Mapping) else None
    if isinstance(stated_basis, list) and basis is not None:
        resolved += [
            label for entry, label in zip(stated_basis, basis, strict=False) if _relative(entry)
        ]
    return title_refusal(title, [label for label in resolved if label is not None])


def resolved_basis(envelope: object) -> Sequence[object] | None:
    """The `change.basis` a stored revision's resolved payload `envelope` drew,
    as labels; `None` for an envelope whose component states no change."""
    component = envelope.get("component") if isinstance(envelope, Mapping) else None
    change = component.get("change") if isinstance(component, Mapping) else None
    basis = change.get("basis") if isinstance(change, Mapping) else None
    return basis if isinstance(basis, list) else None


@dataclass(frozen=True, kw_only=True)
class RollingFrame:
    """A derived frame whose recipe rolls: its pair, its recipe, and the
    populations its latest period was taken over, in canonical form."""

    ref: FrameRef
    recipe: Mapping[str, Any]
    populations: list[dict[str, Any]]


def _rolling_populations(tree: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The populations the rolling op-specs of `tree` carry. The runner gives
    an anchor only to a tree whose rolling op-specs all carry one list."""
    if "root" in tree:
        return []
    overlay = tree["op_spec"]["parameters"].get(_ROLLING)
    if isinstance(overlay, Mapping):
        return canonical_populations(overlay["population"])
    for child in tree["inputs"].values():
        if found := _rolling_populations(child):
            return found
    return []


def card_selection(
    select: Mapping[str, Any], *, view: Mapping[str, Any], bound: frozenset[str]
) -> dict[str, list[str]]:
    """The dimensions of `select` that say which series a card's latest period
    is taken over, each with the values it keeps.

    Args:
        select: The card's select, each dimension to one value or a list.
        view: The frame's view, as `describe_frame` gives it.
        bound: The columns the frame's own populations bind.

    Returns:
        A dimension in `bound`, and a dimension that lists fewer values than
        the view counts for it (`total_count`, or one for a dimension the view
        marks not plural). A dimension the view gives no count for is kept.
    """
    counts: dict[str, int | None] = {}
    for dimension in view.get("dimensions") or []:
        if not isinstance(dimension, Mapping) or not dimension.get("name"):
            continue
        count = dimension.get("total_count")
        if not isinstance(count, int):
            count = 1 if dimension.get("plural") is False else None
        counts[str(dimension["name"])] = count
    selection: dict[str, list[str]] = {}
    for name, value in select.items():
        values = sorted({str(one) for one in (value if isinstance(value, list) else [value])})
        count = counts.get(name)
        if name in bound or count is None or len(values) < count:
            selection[name] = values
    return selection


class CardReplay(Protocol):
    """Replays a rolling recipe over other populations for `surface`, as
    `harness.cards.rolling.recipe_replay.replay_recipe` does with `populations` and `minted`
    given. `harness.studio.refresh.LiveRefresh.replay` is one."""

    async def __call__(
        self,
        recipe: Mapping[str, Any],
        *,
        deadline: CallDeadline,
        surface: str,
        populations: Sequence[Mapping[str, Any]],
        minted: Sequence[RootRead | None],
    ) -> Replayed | Pending | Refused: ...


class CardWithheld(Exception):  # noqa: N818 -- a control-flow signal carrying a refusal
    """A write is refused before it is sent. `refusal` is a harness refusal
    whose `message` says why in words for the person who asked. `held_for_s`
    is how long a replay that ended this way is not attempted again."""

    def __init__(self, refusal: dict[str, Any], *, held_for_s: float = WITHHELD_FOR_S) -> None:
        self.refusal = refusal
        self.held_for_s = held_for_s
        super().__init__(refusal["message"])


class _StillMoving(CardWithheld):
    """A root's dataset moved on every mint of it the retry allowed
    (`harness.cards.rolling.recipe_replay.retried_on_upstream_change`). Its frame is held for
    `held_for_s`, as a replay that ends the same way holds its series."""


class ClosedWindow(CardWithheld):
    """`relative_period_on_closed_window`: a card states a relative period on data
    whose definition ends at `end_year`."""

    def __init__(self, end_year: object) -> None:
        super().__init__(
            harness_refusal(
                code=HarnessCode.RELATIVE_PERIOD_ON_CLOSED_WINDOW,
                message=_CLOSED_WINDOW_MESSAGE.format(end_year=end_year),
            )
        )
        self.end_year = end_year


class WindowUnread(CardWithheld):
    """No stored object states the window of a card's frame, or it could not be read, so
    a card stating a relative period cannot be judged (`RollingCards.window`). `code` is
    `service_unavailable` for a read that may pass if repeated after `WINDOW_RETRY_S`;
    otherwise `frame_unavailable`, `frame_integrity_failed`, `recipe_not_found`, or the
    code dfo-apis gave for a derived frame it does not serve, and `frame_expired` or
    `snapshot_revoked` for a dataset frame whose file aged out or whose version was taken
    down. `frame` is the frame pair whose read failed, when the reader had it. The
    `message` is the log's; each surface words the refusal its own way."""

    def __init__(self, code: str, detail: str, *, frame: Mapping[str, Any] | None = None) -> None:
        retryable = code == _UNAVAILABLE
        mode = RetryMode.RETRY_AFTER_DELAY if retryable else RetryMode.CORRECT_AND_RETRY
        super().__init__(
            harness_refusal(code=code, message=detail, retry_mode=mode),
            held_for_s=WINDOW_RETRY_S if retryable else 0.0,
        )
        self.code = code
        self.frame = dict(frame) if frame is not None else None
        logger.warning("a card stating a relative period was not checked (%s): %s", code, detail)


@dataclass(frozen=True, kw_only=True)
class Retrievals:
    """The retrievals a frame rests on (`RollingCards.retrievals`): the mint `records`
    read, and how many more it rests on whose record failed its integrity check
    (`unreadable`)."""

    records: tuple[MintRecord, ...]
    unreadable: int = 0

    @property
    def count(self) -> int:
        """How many retrievals the frame rests on, readable or not."""
        return len(self.records) + self.unreadable


@dataclass(frozen=True, kw_only=True)
class _Fixed:
    """A derived frame that does not roll, with the recipe it was found from, kept with
    the frame so `fixed_recipe` answers for every frame kept."""

    recipe: Mapping[str, Any]


@dataclass(frozen=True, kw_only=True)
class _Withheld:
    """A kept `CardWithheld`, as data, so no raised exception and the frames its
    traceback holds outlive the raise."""

    refusal: dict[str, Any]
    held_for_s: float
    # The recipe the refusal was found in, which a window read of the frame uses.
    recipe: Mapping[str, Any] | None = None

    def raised(self) -> CardWithheld:
        """A new `CardWithheld` carrying this refusal."""
        return CardWithheld(self.refusal, held_for_s=self.held_for_s)


def _walk_withheld(exc: Exception, fault: bool) -> CardWithheld:
    """`rolling_replay_refused` for an engine walk of a stored recipe that raised
    `exc` (`harness.cards.rolling.recipe_replay.refusing_walk`)."""
    return _withheld(HarnessCode.ROLLING_REPLAY_REFUSED, _REFUSED_MESSAGE, exc, engine_fault=fault)


def _closed_withheld() -> CardWithheld:
    """The answer to a card that needs a read, a replay or a kept frame once the
    process lifecycle's gate has shut, or whose column read or replay the shutdown
    ended: pending, as for a caller that stopped waiting, so nothing is held against
    the series."""
    return _withheld(
        HarnessCode.ROLLING_REPLAY_PENDING,
        _PENDING_MESSAGE,
        _CLOSED,
        held_for_s=CALLER_WAIT_RETRY_S,
    )


def recipe_pending(cause: object) -> CardWithheld:
    """The refusal of a card whose frame's recipe could not be read in time to tell
    whether it rolls: `rolling_replay_pending`, to repeat after
    `CALLER_WAIT_RETRY_S`, as a retryable recipe read refuses (`RollingCards.frame`)."""
    logger.warning("whether %s rolls was not known in time", cause)
    refusal = harness_refusal(code=HarnessCode.ROLLING_REPLAY_PENDING, message=_PENDING_MESSAGE)
    return CardWithheld(refusal, held_for_s=CALLER_WAIT_RETRY_S)


def _withheld(
    code: HarnessCode,
    message: str,
    cause: object,
    *,
    held_for_s: float = WITHHELD_FOR_S,
    engine_fault: bool = False,
) -> CardWithheld:
    """The refusal `code` with `message`, the cause logged beside it. `engine_fault`
    marks an exception out of the engine's walk other than its typed refusals, which
    a stored tree the engine cannot read or an engine fault can both raise, and logs
    it at error."""
    if engine_fault:
        logger.error(
            "a card on a rolling frame was withheld as %s: the engine's walk raised "
            "%r, an engine fault or unreadable stored tree",
            code,
            cause,
            exc_info=cause if isinstance(cause, BaseException) else None,
        )
    else:
        logger.warning("a card on a rolling frame was withheld as %s: %s", code, cause)
    return CardWithheld(harness_refusal(code=code, message=message), held_for_s=held_for_s)


@dataclass(frozen=True, kw_only=True)
class AdmittedWrite:
    """A `write_component` call's arguments as they are to be sent.
    `replayed_from` is the frame the intent named when the write was moved to a
    frame replayed from it, whose provenance the new frame shares.
    `stored_card` is the card as the platform will store it (a revise's stored
    intent with the patch merged in), given when it states a relative period:
    its title is still to pass `written_title_refusal` against the periods the
    platform resolves as it stores it."""

    args: dict[str, Any]
    replayed_from: dict[str, Any] | None = None
    stored_card: dict[str, Any] | None = None


@dataclass(frozen=True, kw_only=True)
class DrawnPeriods:
    """What the platform drew of a stored card that its title is held to: the card's
    own title, its resolved `window` and the labels of its resolved `change.basis`."""

    component_id: object
    title: object
    window: Mapping[str, Any] | None
    basis: Sequence[object] | None


def axis_window(component: Mapping[str, Any]) -> Mapping[str, Any]:
    """The periods a drawn chart `component` draws, read from its axis. The platform
    states no window for a bar chart of entities at one period, and that chart draws
    its `period` alone. A point is a one-period window, and an interval such as
    `2018/2022` draws from its start to its end. A table has no axis and no window."""
    axis = component.get("x_axis") or component.get("category_axis") or {}
    if window := axis.get("window"):
        return window
    period = axis.get("period")
    if not period:
        return {}
    parsed = parse_time_period(str(period))
    return {"start": parsed.start, "end": parsed.end}


def drawn_period_window(
    component: Mapping[str, Any] | None, platform: Mapping[str, Any] | None
) -> dict[str, str] | None:
    """The window a stored card draws as the fact summary states it: the `platform`'s
    own, else the one `component`'s axis gives (`axis_window`), with its ends as strings.
    `None` when neither has both ends. Studio's summary and `/mcp`'s title check read the
    window through this, so a bar at the latest period has the period it draws on both."""
    window = platform or (axis_window(component) if component else {})
    if window.get("start") and window.get("end"):
        return {"start": str(window["start"]), "end": str(window["end"])}
    return None


# Reads a frame's view, and a component's head revision as `describe_component`
# gives it (`stored_intent`, `fact_summary`) with the revision's resolved
# payload beside them under `resolved_payload`; `None` when unreadable.
ReadView = Callable[[Mapping[str, Any]], Awaitable[Mapping[str, Any] | None]]
ReadStored = Callable[[str], Awaitable[Mapping[str, Any] | None]]

_FrameKey = tuple[str, str]
_ReplayKey = tuple[str, str, bytes]
# The dataset version each root of a recipe was read at, by its index in the
# recipe's `roots`, `None` for a root not read (`harness.cards.rolling.recipe_replay.Replayed.roots`).
_RootVersions = tuple[FrameRef | None, ...]


def _replay_key(
    frame: RollingFrame, populations: list[dict[str, Any]], *, roots: _RootVersions | None
) -> _ReplayKey:
    """What a replay of `frame`'s recipe over `populations` is kept under: the
    frame's pair, the populations, and `roots`, the dataset version of each root
    the replay read. Replays over other data are other replays. `roots` is `None`
    for the key a replay runs under before any replay of the frame has said which
    versions its roots are at; such a key keeps no frame, only the replay in flight
    and a refusal's hold."""
    versions = None if roots is None else [None if r is None else r.model_dump() for r in roots]
    return (
        frame.ref.spec_id,
        frame.ref.content_version,
        rfc8785.dumps({"populations": populations, "roots": versions}),
    )


async def _recipe_of(frame: FrameRef) -> dict[str, Any]:
    """The recipe dfo-apis' analysis runner stored with the derived frame `frame`
    (`harness.cards.frames.derived.derived_recipe`).

    Raises:
        DerivedUnread: dfo-apis does not serve the frame, or stored it without a
            recipe (`recipe_not_found`).
    """
    recipe = await derived_recipe(frame)
    if recipe is None:
        raise DerivedUnread(
            code="recipe_not_found",
            retryable=False,
            detail="dfo-apis stored the frame without a recipe",
        )
    return recipe


def _settled(recipe: Mapping[str, Any]) -> bool:
    """Whether `recipe` is in the form dfo-apis' recipe migration makes canonical
    (`common.apis.recipe.recipe_migration`), which no later migration run rewrites. A
    recipe in any other form, `frozen` included, may be rewritten under its pair."""
    return recipe_migration(recipe) == "migrated"


def _log_no_recipe(frame: FrameRef, exc: Exception) -> None:
    logger.warning(
        "no recipe for %s at %s, so its cards are written as fixed: %s",
        frame.spec_id,
        frame.content_version,
        exc,
    )


def _refuse_title(title: object, frame: RollingFrame) -> None:
    """Raise `CardWithheld` for a title naming one of `frame`'s resolved periods."""
    if (refusal := title_refusal(title, frame_periods(frame.recipe))) is not None:
        raise CardWithheld(refusal)


def _resolved_later(card: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """`card`, when it states a relative period the platform resolves as it stores it."""
    return dict(card) if card is not None and holds_relative_period(card) else None


# The codes dfo-apis refuses a version read with when it holds the version no longer, or
# never did: each its own window refusal.
_VERSION_UNHELD = frozenset(
    {"snapshot_not_found", "spec_not_found", "snapshot_revoked", "artifact_expired"}
)
# A refused token, which a held token that expired in flight earns and the next call mends.
_UNAUTHENTICATED = 401
_SERVER_ERROR = 500


# The codes dfo-apis' dataset route refuses an id with that it holds no dataset under.
_DATASET_UNHELD = frozenset({"dataset_unknown", "not_found", "dataset_not_carried_over"})


def _unread_code(exc: LiveApisError, what: str) -> str:
    """The code a card refuses with when dfo-apis failed the read of `what` and no other
    stored object states the window, classed as the record lookup classes a failed
    dfo-apis read (`common.materialisation.records.record_lookup`): `service_unavailable`
    for a read a repeat may mend, a transport failure, an answer marked retryable, a 5xx
    or a refused token; and `frame_unavailable` for any other refusal, logged as an
    error."""
    server_error = exc.status is not None and exc.status >= _SERVER_ERROR
    if (
        isinstance(exc, LiveApisTransportError)
        or exc.retryable
        or server_error
        or exc.status == _UNAUTHENTICATED
    ):
        logger.warning("dfo-apis did not serve %s: %r", what, exc)
        return _UNAVAILABLE
    logger.error("dfo-apis refused %s: %r", what, exc)
    return _FRAME_UNAVAILABLE


async def _apis_definition(dataset: FrameRef) -> Mapping[str, Any] | str | None:
    """The identity of the definition the dataset version `dataset` was minted under, as
    dfo-apis' manifest of the version states it, read through the process's dfo-apis
    client (`common.materialisation.records.record_lookup.record_lookup_client`). `None` when the process holds
    no client. A failed read answers the code a card refuses with when no other stored
    object states the window: dfo-apis' own code for a version it does not hold
    (`_VERSION_UNHELD`), else `_unread_code`'s."""
    client = record_lookup_client()
    if client is None:
        return None
    try:
        definition = await client.read_version_definition(
            spec_id=dataset.spec_id, content_version=dataset.content_version
        )
    except LiveApisError as exc:
        if exc.code in _VERSION_UNHELD:
            logger.warning("dfo-apis holds no version %s: %s", dataset, exc.code)
            return exc.code
        return _unread_code(exc, f"the version {dataset}")
    return definition["identity"]


async def _stored_dataset_window(dataset_id: str) -> _Stated | str | None:
    """The window of the `/v2` definition dfo-apis stores for the dataset `dataset_id`,
    read from its dataset route (route 6, `GET /v2/datasets/{id}`,
    `common.apis.client.LiveApisClient.read_dataset_definition`) through the process's
    dfo-apis client, as an identity's `requested_window`
    (`harness.plan.state.plan_slots.requested_window`). `None` when the process holds no
    client or dfo-apis holds no dataset under the id; `_unread_code`'s code for any
    other failed read."""
    client = record_lookup_client()
    if client is None:
        return None
    try:
        definition = await client.read_dataset_definition(dataset_id=dataset_id)
    except LiveApisError as exc:
        if exc.code in _DATASET_UNHELD:
            logger.warning("dfo-apis holds no dataset %s: %s", dataset_id, exc.code)
            return None
        return _unread_code(exc, f"the dataset {dataset_id}")
    return _Stated(window=requested_window(definition.get("window")))


# A dataset's `spec_` id passed with no version, whose newest version the platform draws.
_BARE_SPEC_ID = re.compile(r"^spec_[0-9a-f]{32}$")


def _drawn_frame(ref: Mapping[str, Any]) -> FrameRef | str | None:
    """The frame a write of a card on `ref` draws, read from its `spec_id` and
    `content_version` alone, as presentation-mcp reads them, any other key being the
    platform's to judge. A pair whose ids match their patterns names that frame, and a
    `spec_` id passed alone names the dataset whose newest version the platform draws.
    `None` when a key present fails its id pattern or an `ops_` id comes with no version,
    a ref no stored object is kept under, which the platform refuses itself."""
    spec_id, content_version = ref.get("spec_id"), ref.get("content_version")
    if content_version is None:
        return spec_id if isinstance(spec_id, str) and _BARE_SPEC_ID.fullmatch(spec_id) else None
    try:
        return FrameRef.model_validate({"spec_id": spec_id, "content_version": content_version})
    except ValidationError:
        return None


class RollingCards:
    """The rolling-card rules for every write of one process. See the module docstring.

    It remembers four things, each bounded. What a frame pair is, rolling or
    not, for `MAX_FRAMES_KEPT` pairs whose recipe is migrated. The column names
    of each such frame's roots, and the dataset versions the last replay of the
    frame read its roots at, for `KEPT_FOR_S` and `MAX_FRAMES_KEPT` frames. The
    frame a recipe replayed to for given populations and root versions
    (`_replay_key`), for `KEPT_FOR_S` and `MAX_REPLAYS_KEPT` replays: a card
    whose populations and frame's root versions match is written on that frame
    with no call, and any other replays. And each replay that gave no frame, for
    the wait its `CardWithheld` carries.

    Its window reads, column reads and replays run as shared work
    (`common.service.flight.SingleFlight`), so cards written side by side share
    each. The work names no conversation, since other conversations may join it,
    and serves the surface the rules were built for (`shared_work_context`). It is
    shielded, so a caller that goes away leaves it to the others waiting on it, and
    a mint it sent keeps its answer; the work ends itself at its own hard stop. Its
    exception is marked read when it ends, since every caller may have gone by then.
    The process lifecycle keeps the work and its shutdown ends it
    (`common.service.lifecycle.LIFECYCLE`).

    Once the lifecycle's gate has shut, a card that needs no shared work goes through:
    a write whose intent is no mapping, a card on a dataset frame stating no relative
    period, a revise whose patch can break no rule, and `frame` of a dataset frame. Each
    entry reads the gate just before it first needs shared work, and answers closed
    when it is shut: `frame` before it looks up a derived frame's kept recipe,
    `kept_window` before it looks up a kept window, `admit` before a revise reads the
    stored card and before a rolling card reads its frame's view.

    A write that passed a check before the gate shut and was waiting at an await
    (a recipe read, the stored card, the frame's view, a replay or a column read) goes
    on only through steps that look up nothing kept here, and its replay or column read
    may still finish and keep its answer. Such a write is sent when its card is drawn on
    the frame it names, or is a revise of a card on a dataset frame stating no relative
    period. A later `frame` of a derived frame (the replay's target, or the frame of the
    revised card) answers closed, so that write is withheld pending after its replay
    has finished, and a later `kept_window` answers `WindowUnread`. No write starts or
    joins work once the gate has shut, since every `SingleFlight` reads the gate as
    well.
    """

    def __init__(
        self,
        *,
        replay: CardReplay | None,
        mint_root: MintRoot = read_recorded_root,
        deadline_s: float = CARD_REPLAY_DEADLINE_S,
        clock: Callable[[], float] = time.monotonic,
        surface: str = STUDIO_SURFACE,
        max_replays: int | None = None,
    ) -> None:
        """Build it over its dependencies.

        Args:
            replay: Replays a recipe over other populations. `None` withholds
                every card that needs a replay.
            mint_root: Mints a recipe's root again, for the frame its columns are
                read from when the store holds none under the recipe's pair.
            deadline_s: Seconds a card's column read and replay have together.
            clock: Times those deadlines, and how long a replay that gave no
                frame is remembered.
            surface: The delivery surface a replay, and the work it joins, is run
                for: Studio's, or `/mcp`'s (`common.service.caller.MCP_SURFACE`).
            max_replays: The most replays running at once, `None` for no bound. A
                card that would start another is withheld as pending for
                `REPLAYS_BUSY_RETRY_S`.
        """
        self._surface = surface
        self._max_replays = max_replays
        self._replay = replay
        self._mint_root = mint_root
        self._deadline_s = deadline_s
        self._clock = clock
        # What a pair was found to be: its rolling frame, `None` for one that does
        # not roll, or the refusal of a rolling recipe that carries no anchor
        # (`_Withheld`), for a pair whose recipe is migrated (`_settled`), whose
        # form no later read changes.
        self._frames: OrderedDict[_FrameKey, RollingFrame | _Withheld | _Fixed | None] = (
            OrderedDict()
        )
        # The recipe of each derived frame found not to roll, so the window read of the
        # frame reads it no second time (`fixed_recipe`).
        self._fixed: OrderedDict[_FrameKey, Mapping[str, Any]] = OrderedDict()
        # The window each dataset frame was fetched with, as `kept_window` read it, with
        # when it stops serving calls, and the reads in flight.
        self._windows: OrderedDict[_FrameKey, tuple[float, Mapping[str, Any] | None]] = (
            OrderedDict()
        )
        self._window_flights: SingleFlight[_FrameKey, Mapping[str, Any] | None] = SingleFlight(
            on_failure=None
        )
        # Each frame's root column names, with when they stop serving cards.
        self._root_columns: dict[_FrameKey, tuple[float, list[frozenset[str]]]] = {}
        # The dataset versions the last replay of each frame read its roots at.
        self._root_versions: OrderedDict[_FrameKey, _RootVersions] = OrderedDict()
        # Each frame whose column read was refused, with its refusal and when it
        # may be tried again.
        self._unread: dict[_FrameKey, tuple[float, dict[str, Any]]] = {}
        # Column reads in flight, so cards written side by side share one.
        self._reading: SingleFlight[
            _FrameKey, tuple[list[frozenset[str]], list[RootRead | None]]
        ] = SingleFlight(on_failure=None)
        # Each replay's frame, with when it stops serving cards.
        self._replayed: OrderedDict[_ReplayKey, tuple[float, FrameRef]] = OrderedDict()
        # Each replay that gave no frame, with its refusal and when it may be tried again.
        self._withheld: dict[_ReplayKey, tuple[float, dict[str, Any]]] = {}
        # Replays in flight, so cards written side by side share one.
        self._running: SingleFlight[_ReplayKey, FrameRef] = SingleFlight(on_failure=None)

    async def frame(self, ref: Mapping[str, Any]) -> RollingFrame | None:
        """The rolling frame held under `ref`, or `None` for a frame that cannot roll.

        A dataset frame, a derived frame of fixed periods, and a derived frame
        with no recipe to be had (`_recipe_of`) all answer `None`: none of them is
        replayed when data moves, so a card on one shows the periods it was
        written with.

        Raises:
            CardWithheld: `rolling_replay_pending` when dfo-apis failed a read of the
                frame's recipe that may succeed if tried again (`DerivedUnread` with
                `retryable`), so whether the frame rolls is not known, and
                `rolling_replay_refused` for a recipe whose tree rolls and that
                carries no anchor, which dfo-apis' runner never stores, or whose
                tree the engine cannot read. `rolling_replay_pending` too for a
                derived frame once the process lifecycle's gate has shut, checked
                before its kept recipe is looked up (`_closed_withheld`); a dataset
                frame still answers `None`.
        """
        if not str(ref.get("spec_id", "")).startswith(_DERIVED_PREFIX):
            return None
        frame = _drawn_frame(ref)
        if not isinstance(frame, FrameRef):
            # No store holds a frame under a pair of another form.
            return None
        if not LIFECYCLE.admitting:
            raise _closed_withheld()
        key = (frame.spec_id, frame.content_version)
        if key in self._frames:
            self._frames.move_to_end(key)
            held = self._frames[key]
            if isinstance(held, _Withheld):
                raise held.raised()
            return None if isinstance(held, _Fixed) else held
        try:
            recipe = await _recipe_of(frame)
        except DerivedUnread as exc:
            if exc.retryable:
                # The same read may succeed shortly, so whether the frame rolls is
                # unknown, and a card written now would be fixed or refused wrongly.
                raise _withheld(
                    HarnessCode.ROLLING_REPLAY_PENDING,
                    _PENDING_MESSAGE,
                    exc,
                    held_for_s=CALLER_WAIT_RETRY_S,
                ) from exc
            # Not kept, because dfo-apis may hold the missing part on a later read.
            _log_no_recipe(frame, exc)
            # An empty recipe records that dfo-apis holds none (`recipe_not_found`), so the
            # window read finds no root to read the window from and treats it as unknown;
            # any other code is kept as the reason the read failed.
            self._keep_fixed(key, {} if exc.code == _RECIPE_NOT_FOUND else {"unread": exc.code})
            return None
        found: RollingFrame | _Withheld | None = None
        try:
            with refusing_walk(_walk_withheld):
                # A tree with no rolling op-spec carries no population.
                populations = _rolling_populations(recipe["tree"])
        except CardWithheld as withheld:
            # Kept like any refusal of the frame, for a migrated recipe (`_settled`).
            found = _Withheld(
                refusal=withheld.refusal, held_for_s=withheld.held_for_s, recipe=recipe
            )
        else:
            if populations and recipe["anchor"] is None:
                refused = _withheld(
                    HarnessCode.ROLLING_REPLAY_REFUSED,
                    _REFUSED_MESSAGE,
                    f"the rolling recipe of {frame.spec_id} at {frame.content_version} "
                    "has no anchor",
                )
                found = _Withheld(
                    refusal=refused.refusal, held_for_s=refused.held_for_s, recipe=recipe
                )
            elif populations:
                found = RollingFrame(ref=frame, recipe=recipe, populations=populations)
        if _settled(recipe):
            self._frames[key] = _Fixed(recipe=recipe) if found is None else found
            while len(self._frames) > MAX_FRAMES_KEPT:
                dropped, _ = self._frames.popitem(last=False)
                self._root_columns.pop(dropped, None)
        elif not isinstance(found, RollingFrame):
            # Read again on every call, so kept only for the call that is reading it. A
            # refusal of the recipe keeps it too: a card that gets past it, a revise of the
            # title alone, is judged on the window the recipe's root states.
            self._keep_fixed(key, recipe)
        if isinstance(found, _Withheld):
            raise found.raised()
        return found

    async def kept_window(
        self,
        frame: Mapping[str, Any],
        read: Callable[[], Awaitable[Mapping[str, Any] | None]],
    ) -> Mapping[str, Any] | None:
        """The window `read` gives for the frame `frame`, joined with a read of the same
        pair in flight and kept for `WINDOW_KEPT_S`, so concurrent calls make one read and
        a retry after a slow read gets its answer. The read is shielded, so it ends when
        every caller has stopped waiting. A read that raises, or runs past
        `WINDOW_READ_LIMIT_S`, is not kept. A window that is `None` is kept like any other.

        Raises:
            WindowUnread: `service_unavailable` once the process lifecycle's gate has
                shut, checked before the kept window is looked up, or when its shutdown
                ended the read.
            Exception: Whatever `read` raised, `TimeoutError` for a read past the limit.
        """
        if not LIFECYCLE.admitting:
            raise WindowUnread(_UNAVAILABLE, _CLOSED)
        key = (str(frame.get("spec_id")), str(frame.get("content_version")))
        if (held := self._windows.get(key)) is not None:
            if self._clock() < held[0]:
                self._windows.move_to_end(key)
                return held[1]
            del self._windows[key]

        async def keep() -> Mapping[str, Any] | None:
            async with asyncio.timeout(WINDOW_READ_LIMIT_S):
                window = await read()
            self._windows[key] = (self._clock() + WINDOW_KEPT_S, window)
            while len(self._windows) > MAX_FRAMES_KEPT:
                self._windows.popitem(last=False)
            return window

        try:
            return await self._window_flights.join(
                key, keep, context=lambda: shared_work_context(surface=self._surface)
            )
        except FlightClosedError as exc:
            raise WindowUnread(_UNAVAILABLE, _CLOSED) from exc

    def _keep_fixed(self, key: _FrameKey, recipe: Mapping[str, Any]) -> None:
        """Keep `recipe` for `fixed_recipe` of a frame not kept in `_frames`."""
        self._fixed[key] = recipe
        self._fixed.move_to_end(key)
        while len(self._fixed) > MAX_FRAMES_KEPT:
            self._fixed.popitem(last=False)

    def fixed_recipe(self, ref: Mapping[str, Any]) -> Mapping[str, Any] | None:
        """The recipe of the derived frame `ref` that `frame` found does not roll, or whose
        rolling recipe it refused, as it read it. A frame kept (`MAX_FRAMES_KEPT`) keeps
        its recipe with it; any other has the one the last call read. `None` when `frame`
        has read none. An empty recipe stands for a frame dfo-apis holds none of
        (`recipe_not_found`), and `{"unread": code}` for one it did not serve for another
        reason that retrying does not mend."""
        key = (str(ref.get("spec_id")), str(ref.get("content_version")))
        held = self._frames.get(key)
        if isinstance(held, _Fixed | _Withheld):
            return held.recipe
        return self._fixed.get(key)

    async def retrievals(self, ref: Mapping[str, Any]) -> Retrievals:
        """The retrievals the frame `ref` rests on. A dataset frame rests on its own mint
        record, the store's, else the one dfo-apis names
        (`common.materialisation.records.record_verdict.frame_verdict`), and on none when neither names it. A
        derived frame rests on its recipe's roots, read from the recipe `frame` keeps, so a
        card reads the recipe once.

        Raises:
            WindowUnread: The record or recipe could not be read just now
                (`service_unavailable`); the file a dataset frame was read from aged out
                (`frame_expired`) or its version was taken down (`snapshot_revoked`); or
                dfo-apis holds no recipe of a derived frame (`recipe_not_found`) or does
                not serve it (its own code).
        """
        spec_id = str(ref.get("spec_id", ""))
        if not spec_id.startswith(_DERIVED_PREFIX):
            read = await frame_verdict(spec_id, str(ref.get("content_version")), logger=logger)
            if read.record is not None:
                return Retrievals(records=(read.record,))
            match read.verdict:
                case Verdict.RETRY:
                    raise WindowUnread(_UNAVAILABLE, f"the record of {spec_id} was not read")
                case Verdict.GONE:
                    raise WindowUnread(
                        "frame_expired", f"the file of {spec_id} aged out", frame=ref
                    )
                case Verdict.REVOKED:
                    raise WindowUnread("snapshot_revoked", f"{spec_id} was taken down", frame=ref)
                case Verdict.UNDECODABLE:
                    logger.error("the mint record of %s fails its integrity check", spec_id)
                    return Retrievals(records=(), unreadable=1)
            return Retrievals(records=())
        # `admit` has read the recipe already (`frame`), so only a frame it kept nothing of
        # is read here: a rolling one, or one no card has asked about.
        recipe = self.fixed_recipe(ref)
        if recipe is None:
            with contextlib.suppress(CardWithheld):
                if (rolling := await self.frame(ref)) is not None:
                    return self._roots(spec_id, rolling.recipe)
            recipe = self.fixed_recipe(ref)
        if recipe is None:
            raise WindowUnread(_UNAVAILABLE, f"no recipe of {spec_id} was read")
        if not recipe:
            raise WindowUnread(_RECIPE_NOT_FOUND, f"dfo-apis holds no recipe of {spec_id}")
        if unread := recipe.get("unread"):
            # `upstream_error` is a fault of the deployment, which a repeat may mend.
            code = _UNAVAILABLE if unread == "upstream_error" else str(unread)
            raise WindowUnread(code, f"dfo-apis did not serve {spec_id}: {unread}")
        return self._roots(spec_id, recipe)

    @staticmethod
    def _roots(spec_id: str, recipe: Mapping[str, Any]) -> Retrievals:
        """The retrievals a derived frame's `recipe` names as its roots."""
        records: list[MintRecord] = []
        unreadable = 0
        for root in recipe.get("roots") or []:
            try:
                records.append(read_mint_record(root))
            except ValueError as exc:
                logger.error("a root of %s is no mint record: %r", spec_id, exc)
                unreadable += 1
        return Retrievals(records=tuple(records), unreadable=unreadable)

    async def window(self, ref: Mapping[str, Any]) -> Mapping[str, Any] | None:
        """The window the frame `ref` was fetched with, read the same way on every
        surface (see the module docstring). Reads of one frame in flight are joined and
        the answer kept for `WINDOW_KEPT_S` (`kept_window`). The caller waits
        `WINDOW_WAIT_S`, and the read goes on, so a retry gets its answer. `None` for a
        frame resting on several retrievals, whose card is written as asked, and for a
        definition that states no window.

        Raises:
            WindowUnread: No stored object states the window, or it could not be read in
                time.
        """
        drawn = _drawn_frame(ref)
        if drawn is None:
            return None
        frame = {"spec_id": drawn} if isinstance(drawn, str) else drawn.model_dump()
        try:
            async with asyncio.timeout(WINDOW_WAIT_S):
                return await self.kept_window(frame, lambda: self._read_window(drawn))
        except TimeoutError as exc:
            raise WindowUnread(
                _UNAVAILABLE, f"the window of {dict(ref)} was not read within {WINDOW_WAIT_S:g}s"
            ) from exc

    async def _read_window(self, drawn: FrameRef | str) -> Mapping[str, Any] | None:
        """`window`'s read of the frame `drawn` (`_drawn_frame`), before it is joined and
        kept."""
        if isinstance(drawn, str):
            return await self._bare_window(drawn)
        ref = drawn.model_dump()
        spec_id = drawn.spec_id
        found = await self.retrievals(ref)
        derived = spec_id.startswith(_DERIVED_PREFIX)
        if found.count > 1 or (derived and found.count == 0):
            return None
        record = found.records[0] if found.records else None
        failed = found.unreadable > 0
        # The code a failed dfo-apis read refuses with, when nothing else states the window.
        unread: str | None = None
        if record is not None or not derived:
            stated = (
                await self._dataset_window(spec_id)
                if record is None
                else await self._recorded_window(record)
            )
            if isinstance(stated, _Stated):
                return stated.window
            if stated is False:
                failed = True
            elif isinstance(stated, str):
                unread = stated
        if record is not None and isinstance(scoped := record.scope.get("window"), Mapping):
            return scoped
        code = unread or (_INTEGRITY_FAILED if failed else _FRAME_UNAVAILABLE)
        raise WindowUnread(code, f"no stored object states the window of {spec_id}")

    async def _bare_window(self, spec_id: str) -> Mapping[str, Any] | None:
        """The window of the dataset `spec_id` passed with no version, from its own
        definition (`_dataset_window`). With none held there is no version to ask
        dfo-apis for, so the window is unknown and the card is written as asked.

        Raises:
            WindowUnread: The definition fails its check (`frame_integrity_failed`), or a
                store or dfo-apis read failed (`_dataset_window`'s code).
        """
        stated = await self._dataset_window(spec_id)
        if stated is False:
            raise WindowUnread(_INTEGRITY_FAILED, f"the definition {spec_id} fails its check")
        if isinstance(stated, str):
            raise WindowUnread(stated, f"the definition {spec_id} was not read")
        if stated is None:
            logger.warning(
                "a card stating a relative period on %s with no version is written as asked: "
                "no definition is held",
                spec_id,
            )
            return None
        return stated.window

    @classmethod
    async def _dataset_window(cls, spec_id: str) -> _Stated | str | Literal[False] | None:
        """The window the definition of the dataset `spec_id` states: the identity the
        definition store holds under it, else the `/v2` definition dfo-apis stores for
        it (`_stored_dataset_window`). `False` when the stored identity fails its check;
        a refusal code when dfo-apis' read failed; `None` when neither holds one.

        Raises:
            WindowUnread: The definition store could not be read.
        """
        identity = await cls._definition(spec_id)
        if identity is False:
            return False
        if identity is not None:
            return _Stated(window=identity_window(identity))
        return await _stored_dataset_window(spec_id)

    @classmethod
    async def _recorded_window(cls, record: MintRecord) -> _Stated | str | Literal[False] | None:
        """The window the definition of the dataset version `record` names states: the
        identity the definition store holds under its dataset, else the one dfo-apis'
        manifest of the version states (`_apis_definition`). `False` when the stored
        identity fails its check; a refusal code when dfo-apis' read failed; `None` when
        neither holds one.

        Raises:
            WindowUnread: The definition store could not be read.
        """
        identity = await cls._definition(record.dataset.spec_id)
        if identity is False:
            return False
        if identity is None:
            read = await _apis_definition(record.dataset)
            if read is None or isinstance(read, str):
                return read
            identity = read
        return _Stated(window=identity_window(identity))

    @staticmethod
    async def _definition(spec_id: str) -> Mapping[str, Any] | Literal[False] | None:
        """The identity of the definition `spec_id` in the definition store. `False` when it
        fails its identity check or is no JSON object, logged at ERROR since the same read
        gives the same fault; `None` when the store does not hold it.

        Raises:
            WindowUnread: The store could not be read.
        """
        try:
            stored = await definition_store().get(spec_id, schema_version=SCHEMA_VERSION)
        except DefinitionStoreUnavailable as exc:
            raise WindowUnread(
                _UNAVAILABLE, f"the definition {spec_id} could not be read: {exc!r}"
            ) from exc
        except IdentityMismatch as exc:
            logger.error("the definition %s fails its identity check: %r", spec_id, exc)
            return False
        if stored is None:
            logger.warning("the definition %s is not held", spec_id)
            return None
        try:
            identity = json.loads(stored.canonical_bytes)
        except ValueError as exc:
            logger.error("the definition %s is not JSON: %r", spec_id, exc)
            return False
        if not isinstance(identity, Mapping):
            logger.error("the definition %s is JSON but no object", spec_id)
            return False
        return identity

    async def _refuse_closed_window(self, card: Mapping[str, Any]) -> None:
        """Raise `ClosedWindow` for a `card` stating a relative period on data whose
        definition window ends at a stated year. A card stating none, a definition with
        no end year, and one of another kind (`all`, `latest`) pass.

        Raises:
            ClosedWindow: The window ends at a stated year.
            WindowUnread: The window is unknown (`window`).
        """
        ref = card.get("frame_ref")
        if not holds_relative_period(card) or not isinstance(ref, Mapping):
            return
        window = await self.window(ref)
        if window is None or window.get("kind") != "range" or window.get("end_year") is None:
            return
        raise ClosedWindow(window["end_year"])

    async def admit(
        self,
        args: Mapping[str, Any],
        *,
        read_view: ReadView,
        read_stored: ReadStored,
        deadline: CallDeadline | None = None,
    ) -> AdmittedWrite:
        """The arguments to send for the `write_component` call `args`.

        Args:
            args: The call's arguments: `intent`, and `component_id` on a revise.
            read_view: Reads a frame's view (`describe_frame`).
            read_stored: Reads a component's stored intent (`describe_component`).
            deadline: The instant the caller's whole call must end by, less whatever it
                keeps for the write that follows, `None` for no bound but the card's own.
                The card waits on a replay no later than this, so every await the caller
                made before the call counts against it.

        Raises:
            CardWithheld: A rule refuses the write. Nothing is to be sent. Once the
                process lifecycle's gate has shut, a write that needs shared work is
                withheld pending (`_closed_withheld`, or `WindowUnread` from
                `kept_window`) before its first read or kept-cache lookup, as the class
                docstring states; one that needs none goes through.
        """
        intent = args.get("intent")
        if not isinstance(intent, Mapping):
            return AdmittedWrite(args=dict(args))
        component_id = args.get("component_id")
        if component_id is not None:
            card = await self._check_revise(
                str(component_id),
                intent,
                read_view=read_view,
                read_stored=read_stored,
                deadline=deadline,
            )
            return AdmittedWrite(args=dict(args), stored_card=_resolved_later(card))
        ref = intent.get("frame_ref")
        frame = await self.frame(ref) if isinstance(ref, Mapping) else None
        if frame is None:
            await self._refuse_closed_window(intent)
            return AdmittedWrite(args=dict(args), stored_card=_resolved_later(intent))
        _refuse_title(intent.get("title"), frame)
        if not LIFECYCLE.admitting:
            raise _closed_withheld()
        target = await self._frame_for(
            frame,
            select=intent.get("select") or {},
            view=await read_view(frame.ref.model_dump()),
            deadline=deadline,
        )
        if target == frame.ref:
            return AdmittedWrite(args=dict(args), stored_card=_resolved_later(intent))
        # The card is drawn on the replayed frame, whose periods may be others.
        replayed = await self.frame(target.model_dump())
        if replayed is not None:
            _refuse_title(intent.get("title"), replayed)
        return AdmittedWrite(
            args={**args, "intent": {**intent, "frame_ref": target.model_dump()}},
            replayed_from=frame.ref.model_dump(),
            stored_card=_resolved_later(intent),
        )

    async def written[T](
        self,
        args: Mapping[str, Any],
        *,
        read_view: ReadView,
        read_stored: ReadStored,
        send: Callable[[AdmittedWrite], Awaitable[T]],
        drawn: Callable[[T], DrawnPeriods | None],
        deadline: CallDeadline | None = None,
        log: logging.Logger = logger,
    ) -> T:
        """Write the card of `args` under the rules, and return what `send` answered:
        the one sequence every card passes, for Studio
        (`harness.studio.clients.executor.McpExecutor`) and for `/mcp`'s `chart` alike.

        The write is admitted (`admit`), `send` carries out what was admitted, and a
        card that states a relative period has its title held to the periods the
        platform resolved as it stored it (`written_title_refusal`), read from what
        `drawn` makes of the answer: `None` for an answer that stored no card, which
        is returned as it is. A card refused after the write stays stored there as a
        revision no canvas shows.

        Args:
            args: The call's arguments, as `admit` reads them.
            read_view: As `admit`.
            read_stored: As `admit`.
            send: Sends the admitted write and answers.
            drawn: The periods the card `send` stored was drawn on.
            deadline: As `admit`.
            log: The logger a refusal after the write is logged on, the caller's own.

        Raises:
            CardWithheld: A rule refuses the write, before it is sent or after.
        """
        admitted = await self.admit(
            args,
            read_view=read_view,
            read_stored=read_stored,
            deadline=deadline,
        )
        answer = await send(admitted)
        card = admitted.stored_card
        periods = drawn(answer) if card is not None else None
        if card is None or periods is None:
            return answer
        refusal = written_title_refusal(
            card,
            title=card.get("title") or periods.title,
            window=periods.window,
            basis=periods.basis,
        )
        if refusal is None:
            return answer
        log.warning(
            "write_component withheld for component_id=%r: its title names %s, a period "
            "resolved from the latest data",
            periods.component_id,
            refusal["fix"]["period"],
        )
        raise CardWithheld(refusal)

    async def _check_revise(
        self,
        component_id: str,
        patch: Mapping[str, Any],
        *,
        read_view: ReadView,
        read_stored: ReadStored,
        deadline: CallDeadline | None,
    ) -> Mapping[str, Any] | None:
        """Refuse the revise `patch` of `component_id` when the card it leaves
        breaks a rule, and return that card: the stored intent with `patch`
        merged in, or `patch` alone when the stored card cannot be read. A
        patch that can break no rule is not read against the stored intent,
        and gives `None`. A revise of the title alone on a rolling frame refused for its
        null anchor (`frame`) meets the checks of a frame that does not roll: the
        closed window and the title against the stored card's window."""
        moves_periods = not _PERIOD_MEMBERS.isdisjoint(patch)
        names_digits = _YEAR.search(str(patch.get("title") or "")) is not None
        if not (moves_periods or names_digits):
            return None
        if not LIFECYCLE.admitting:
            raise _closed_withheld()
        body = await read_stored(component_id)
        stored = body.get("stored_intent") if body is not None else None
        if body is None or not isinstance(stored, Mapping):
            # The platform answers a revise of a component it cannot read.
            return patch
        # Top-level members replace whole and `null` deletes, as the platform merges a revise.
        merged = merged_card(stored, patch)
        ref = merged.get("frame_ref")
        try:
            frame = await self.frame(ref) if isinstance(ref, Mapping) else None
        except CardWithheld as withheld:
            # A revise of the title alone draws the stored card on the periods it
            # holds, so a frame refused for its null anchor is judged as one that
            # does not roll. Any other revise, or refusal, stands.
            if not (
                set(patch) <= {"title"}
                and withheld.refusal.get("code") == HarnessCode.ROLLING_REPLAY_REFUSED
            ):
                raise
            frame = None
        if frame is None:
            await self._refuse_closed_window(merged)
        else:
            _refuse_title(merged.get("title"), frame)
        if not moves_periods:
            facts = body.get("fact_summary")
            window = facts.get("window") if isinstance(facts, Mapping) else None
            refusal = written_title_refusal(
                merged,
                title=merged.get("title"),
                window=window if isinstance(window, Mapping) else None,
                basis=resolved_basis(body.get("resolved_payload")),
            )
            if refusal is not None:
                raise CardWithheld(refusal)
        if frame is None or merged.get("select") == stored.get("select"):
            return merged
        target = await self._frame_for(
            frame,
            select=merged.get("select") or {},
            view=await read_view(frame.ref.model_dump()),
            deadline=deadline,
        )
        if target != frame.ref:
            raise CardWithheld(
                harness_refusal(
                    code=HarnessCode.ROLLING_SELECT_NEEDS_NEW_FRAME, message=_NEW_FRAME_MESSAGE
                )
            )
        return merged

    async def _frame_for(
        self,
        frame: RollingFrame,
        *,
        select: Mapping[str, Any],
        view: Mapping[str, Any] | None,
        deadline: CallDeadline | None,
    ) -> FrameRef:
        """The pair a card with `select` is written on: `frame`'s own, or that of
        its recipe replayed over the series the card draws.

        The roots' column read and the replay share one deadline of `deadline_s`,
        and the card stops waiting on them `_HARD_STOP_GRACE_S` after it. That work
        serves every card of the series, so its deadline does not depend on the caller.
        With `deadline`, the card stops waiting when it passes, at the
        latest and answers pending without a hold; the work goes on, and a later call
        joins it or its kept answer. A `deadline` under `MIN_CALLER_WAIT_S` away answers
        pending where a read or replay would start or be joined, so a card whose
        answer is kept is written.

        Raises:
            CardWithheld: The card's populations cannot be built, a root frame
                cannot be read for its columns, the replay gave no frame, the card
                waited past its hard stop, its caller stopped waiting, or the
                process's shutdown ended the work or shut the gate first.
        """
        selection = self._selection(frame, select=select, view=view or {})
        if not selection:
            # The card draws the series the frame's recipe describes.
            return frame.ref
        within_s = None if deadline is None else deadline.remaining()
        # The work the card joins runs on its own deadline, whoever started it.
        work = CallDeadline.after(self._deadline_s, clock=self._clock)
        work_s = work.remaining() + _HARD_STOP_GRACE_S
        caller_bound = within_s is not None and within_s < work_s
        # The key the replay runs under, its populations and the card's root mints,
        # once the card reaches the replay.
        reached: list[tuple[_ReplayKey, list[dict[str, Any]], list[RootRead | None]]] = []
        try:
            async with asyncio.timeout(within_s if caller_bound else work_s):
                return await self._frame_within(
                    frame, selection=selection, deadline=work, reached=reached, caller=deadline
                )
        except TimeoutError as exc:
            if reached and (
                replayed := self._kept_replay(frame, reached[0][1], minted=reached[0][2])
            ):
                # The replay kept its frame as the card stopped waiting on it.
                return replayed
            if caller_bound:
                # Only the caller stopped waiting. The work goes on and keeps its
                # answer for the next call, so nothing is held against it.
                raise _withheld(
                    HarnessCode.ROLLING_REPLAY_PENDING,
                    _PENDING_MESSAGE,
                    "the caller stopped waiting",
                    held_for_s=CALLER_WAIT_RETRY_S,
                ) from exc
            withheld = _withheld(
                HarnessCode.ROLLING_REPLAY_PENDING,
                _PENDING_MESSAGE,
                "the card waited past its hard stop",
            )
            # The replay or the column read ends at the same instant, so the hold
            # does not wait on which of the two timers fires first. A replay that
            # was refused at that instant keeps its own hold.
            if reached:
                self._check_hold(self._withheld, reached[0][0])
                self._hold(self._withheld, reached[0][0], withheld)
            else:
                self._hold(self._unread, (frame.ref.spec_id, frame.ref.content_version), withheld)
            raise withheld from exc

    async def _frame_within(
        self,
        frame: RollingFrame,
        *,
        selection: Mapping[str, list[str]],
        deadline: CallDeadline,
        reached: list[tuple[_ReplayKey, list[dict[str, Any]], list[RootRead | None]]],
        caller: CallDeadline | None,
    ) -> FrameRef:
        """`_frame_for` once the card's selection counts, inside `deadline`. The
        replay's key, populations and root mints are put in `reached` before the
        replay is awaited. `caller` is the caller's own deadline, which a read or replay
        the card would start or join must leave `MIN_CALLER_WAIT_S` of."""
        pair = (frame.ref.spec_id, frame.ref.content_version)
        if not self._columns_kept(pair):
            # A refusal held for the frame's column read answers before any check of the
            # caller's time or of the replays running, as it answers a card that waits. A
            # card that finds the names kept needs no read, so the hold does not bind it.
            self._check_hold(self._unread, pair)
            self._check_caller_time(caller)
        self._check_replay_room(frame)
        root_columns, minted = await self._columns(frame, deadline=deadline)
        populations = self._populations(frame, selection=selection, root_columns=root_columns)
        if populations == frame.populations:
            return frame.ref
        if (kept := self._kept_replay(frame, populations, minted=minted)) is not None:
            return kept
        key = _replay_key(frame, populations, roots=self._known_roots(frame, minted=minted))
        self._check_hold(self._withheld, key)
        if (
            self._max_replays is not None
            and key not in self._running
            and len(self._running) >= self._max_replays
        ):
            raise _withheld(
                HarnessCode.ROLLING_REPLAY_PENDING,
                _PENDING_MESSAGE,
                f"{len(self._running)} replays are running",
                held_for_s=REPLAYS_BUSY_RETRY_S,
            )
        self._check_caller_time(caller)
        reached.append((key, populations, minted))
        # Shared with every card written side by side that needs the same replay.
        try:
            return await self._running.join(
                key,
                lambda: self._replay_kept(
                    frame, populations, key=key, minted=minted, deadline=deadline
                ),
                context=lambda: shared_work_context(surface=self._surface),
            )
        except FlightClosedError as exc:
            raise _closed_withheld() from exc

    def _check_replay_room(self, frame: RollingFrame) -> None:
        """Refuse a card pending before its column read when `max_replays` replays are
        running, none of them of `frame`, and the read would be new work: its names are
        not kept (or their keeping has lapsed) and no read of them is in flight. Until
        the names are read it is not known whether the card needs a replay, so a card
        that finds them kept, which `_frame_within` then holds to the bound only where
        its replay would start, or that joins work already running, passes.

        Raises:
            CardWithheld: As `_frame_within` refuses a replay past the bound.
        """
        pair = (frame.ref.spec_id, frame.ref.content_version)
        if (
            self._max_replays is None
            or len(self._running) < self._max_replays
            or any(key[:2] == pair for key in self._running)
            or pair in self._reading
            or self._columns_kept(pair)
        ):
            return
        raise _withheld(
            HarnessCode.ROLLING_REPLAY_PENDING,
            _PENDING_MESSAGE,
            f"{len(self._running)} replays are running",
            held_for_s=REPLAYS_BUSY_RETRY_S,
        )

    @staticmethod
    def _check_caller_time(caller: CallDeadline | None) -> None:
        """Refuse a card pending, holding nothing, when `caller` has under
        `MIN_CALLER_WAIT_S` left: a read or replay it would start or join cannot answer
        before the caller leaves, and the card whose answer is kept never reaches here.

        Raises:
            CardWithheld: `rolling_replay_pending`.
        """
        if caller is not None and (left := caller.remaining()) < MIN_CALLER_WAIT_S:
            raise _withheld(
                HarnessCode.ROLLING_REPLAY_PENDING,
                _PENDING_MESSAGE,
                f"the caller had {left:.1f}s left",
                held_for_s=CALLER_WAIT_RETRY_S,
            )

    def _columns_kept(self, pair: _FrameKey) -> bool:
        """Whether the column names of the frame `pair` are kept and still serve cards."""
        held = self._root_columns.get(pair)
        return held is not None and self._clock() < held[0]

    def _known_roots(
        self, frame: RollingFrame, *, minted: Sequence[RootRead | None]
    ) -> _RootVersions | None:
        """The dataset versions a replay of `frame` would read its roots at, as far as
        this process knows: those the last replay of the frame read
        (`_root_versions`), with each root the card minted for its columns at the
        version that mint gave, which the replay takes in place of its own. `None`
        while no replay of the frame has read them and the card minted no root."""
        held = self._root_versions.get((frame.ref.spec_id, frame.ref.content_version))
        given = {index: root.dataset for index, root in enumerate(minted) if root is not None}
        if not given:
            return held
        count = len(frame.recipe["roots"])
        if held is None or len(held) != count:
            if set(given) != set(read_roots(frame.recipe["tree"])):
                return None
            held = (None,) * count
        return tuple(given.get(index, version) for index, version in enumerate(held))

    def _kept_replay(
        self,
        frame: RollingFrame,
        populations: list[dict[str, Any]],
        *,
        minted: Sequence[RootRead | None],
    ) -> FrameRef | None:
        """The frame a replay of `frame` over `populations` gave, kept under the root
        versions a replay would read now (`_known_roots`) and for no longer than
        `KEPT_FOR_S`; `None` when none is kept."""
        roots = self._known_roots(frame, minted=minted)
        if roots is None:
            return None
        key = _replay_key(frame, populations, roots=roots)
        if (kept := self._replayed.get(key)) is None:
            return None
        until, replayed = kept
        if self._clock() >= until:
            del self._replayed[key]
            return None
        self._replayed.move_to_end(key)
        return replayed

    def _check_hold[K](self, holds: dict[K, tuple[float, dict[str, Any]]], key: K) -> None:
        """Raise the refusal `holds` keeps under `key` while its hold lasts.

        Raises:
            CardWithheld: `holds` holds `key` and its hold has not lapsed.
        """
        if (held := holds.get(key)) is not None:
            if self._clock() < held[0]:
                raise CardWithheld(held[1])
            del holds[key]

    def _hold[K](
        self, holds: dict[K, tuple[float, dict[str, Any]]], key: K, withheld: CardWithheld
    ) -> None:
        """Keep `withheld` in `holds` under `key` for its `held_for_s`."""
        now = self._clock()
        # Refusals whose wait has passed go, so the map holds only live ones.
        for lapsed in [kept for kept, held in holds.items() if held[0] <= now]:
            del holds[lapsed]
        holds[key] = (now + withheld.held_for_s, withheld.refusal)

    @staticmethod
    def _selection(
        frame: RollingFrame, *, select: Mapping[str, Any], view: Mapping[str, Any]
    ) -> dict[str, list[str]]:
        """The dimensions of the card's `select` that say which series count."""
        # The columns some population narrows, those on each side of a pairing included.
        bound = frozenset(
            column
            for population in flat_populations(frame.populations)
            for column in population["bindings"]
        )
        return card_selection(select, view=view, bound=bound)

    @staticmethod
    def _populations(
        frame: RollingFrame,
        *,
        selection: Mapping[str, list[str]],
        root_columns: list[frozenset[str]],
    ) -> list[dict[str, Any]]:
        with refusing_walk(_walk_withheld):
            return anchor_populations(
                frame.recipe["tree"],
                frame.recipe["roots"],
                root_columns=root_columns,
                selection=selection,
            )

    async def _columns(
        self, frame: RollingFrame, *, deadline: CallDeadline
    ) -> tuple[list[frozenset[str]], list[RootRead | None]]:
        """The column names of each root frame of `frame`'s recipe, indexed by root
        as `anchor_populations` reads them, and the roots that read minted
        (`_read_columns`). The names are read once for each rolling frame whose
        recipe is migrated (`_settled`) and on every call for any other. Once the
        names are kept no root is minted, and none is returned. Cards written side
        by side on the frame share one read."""
        key = (frame.ref.spec_id, frame.ref.content_version)
        if (held := self._root_columns.get(key)) is not None:
            until, columns = held
            if self._clock() < until:
                return columns, []
            del self._root_columns[key]
        self._check_hold(self._unread, key)
        # Shared with every card written side by side on the frame.
        try:
            return await self._reading.join(
                key,
                lambda: self._read_columns(frame, deadline=deadline),
                context=lambda: shared_work_context(surface=self._surface),
            )
        except FlightClosedError as exc:
            raise _closed_withheld() from exc

    async def _read_columns(
        self, frame: RollingFrame, *, deadline: CallDeadline
    ) -> tuple[list[frozenset[str]], list[RootRead | None]]:
        """Read the column names of the roots `frame`'s recipe tree reads
        (`common.apis.recipe.read_roots`), with the mint of each root that was minted
        to read them. Both lists hold one entry for each root of the recipe, in
        its `roots` order: no columns and no mint for a root the tree does not
        read, such as one only its `anchor_roots` name, which `anchor_populations`
        never reads, so an expired one refuses no card.

        The names are kept for the frame when its recipe is migrated (`_settled`)
        and no root was minted under another version of its dataset than its
        record names. A read that was refused, or ran past its hard stop, holds
        the frame for `WITHHELD_FOR_S`, so no card on it sends the same mints
        again until the hold lapses. A read whose root moved on every mint the
        retry allowed (`_StillMoving`) holds it for the wait that names. Any
        other read that ended pending is tried again by the next card.

        Raises:
            CardWithheld: A root cannot be read (`_read_root`), the read ran past
                its hard stop, or any root ended pending.
        """
        key = (frame.ref.spec_id, frame.ref.content_version)
        try:
            async with asyncio.timeout(deadline.remaining() + _HARD_STOP_GRACE_S):
                columns, minted, current = await self._read_roots(frame, deadline=deadline)
        except CardWithheld as withheld:
            if withheld.refusal["code"] == HarnessCode.ROLLING_REPLAY_REFUSED or isinstance(
                withheld, _StillMoving
            ):
                self._hold(self._unread, key, withheld)
            raise
        except TimeoutError as exc:
            withheld = _withheld(
                HarnessCode.ROLLING_REPLAY_PENDING,
                _PENDING_MESSAGE,
                "a root read ran past its hard stop",
            )
            self._hold(self._unread, key, withheld)
            raise withheld from exc
        if current and _settled(frame.recipe):
            self._root_columns[key] = (self._clock() + KEPT_FOR_S, columns)
        return columns, minted

    async def _read_roots(
        self, frame: RollingFrame, *, deadline: CallDeadline
    ) -> tuple[list[frozenset[str]], list[RootRead | None], bool]:
        """`_read_columns`' two lists, and whether every root minted for them
        names the version of its dataset its record names.

        Roots are read one after another. A root that ends pending leaves the read
        going, so one read requests every root it lacks, and the read is
        pending once all are sent. A recipe the replay refuses before any mint
        (`harness.cards.rolling.recipe_replay.recipe_refusal`) mints no root: the first root the
        store lacks withholds the card as its replay would.
        """
        roots = frame.recipe["roots"]
        refused = recipe_refusal(frame.recipe)
        columns: list[frozenset[str]] = [frozenset()] * len(roots)
        minted: list[RootRead | None] = [None] * len(roots)
        current = True
        pending: list[str] = []
        read = sorted(read_roots(frame.recipe["tree"]))
        for index in read:
            try:
                columns[index], minted[index], same = await self._read_root(
                    frame, roots[index], deadline, refused=refused
                )
            except CardWithheld as withheld:
                if (
                    refused is not None
                    or withheld.refusal["code"] != HarnessCode.ROLLING_REPLAY_PENDING
                    or isinstance(withheld, _StillMoving)
                ):
                    raise
                pending.append(str(roots[index].get("dataset", {}).get("spec_id")))
                continue
            current = current and same
        if pending:
            raise _withheld(
                HarnessCode.ROLLING_REPLAY_PENDING,
                _PENDING_MESSAGE,
                f"{len(pending)} of {len(read)} root frames pending: {', '.join(pending)}",
            )
        return columns, minted, current

    async def _read_root(
        self,
        frame: RollingFrame,
        root: Mapping[str, Any],
        deadline: CallDeadline,
        *,
        refused: Refused | None,
    ) -> tuple[frozenset[str], RootRead | None, bool]:
        """The column names of the recipe root `root`, its mint when it was minted
        to read them, and whether that mint names the version of its dataset the
        root's record names.

        The root is read from the store under the pair the recipe names it by.
        The recipe names it under the pair dfo-apis' analysis runner gave it, and
        data-mcp registers a frame under a pair of its own, which agrees with the
        runner's for the default rendering alone. A root the store holds no live
        frame for under that pair, such as a summed root, one with columns, or
        one past the store's retention, is read as a mint record, read again at
        its dataset's latest stored version
        (`data_mcp.get_data.version_path.read_recorded_root`), and read under the pair
        that read names. Only such a root has to be a mint record, and
        it is minted only when the replay would mint it: `refused`, the
        replay's own refusal of `frame`'s recipe before any mint, withholds the
        card as the replay's would (`_replay_withheld`).

        Raises:
            CardWithheld: The root's pair or, for a root to mint, its record
                cannot be read, no replayer is configured to use the mint, the
                recipe is `refused`, the root frame cannot be read, or its mint
                was queued or refused.
        """
        try:
            ref = FrameRef.model_validate(root["frame"])
        except ValidationError as exc:
            raise _withheld(HarnessCode.ROLLING_REPLAY_REFUSED, _REFUSED_MESSAGE, exc) from exc
        held = await _held_columns(ref)
        if held is not None:
            return held, None, True
        if self._replay is None:
            # The card is withheld at its replay whatever the columns say.
            raise _withheld(
                HarnessCode.ROLLING_REPLAY_NOT_CONFIGURED,
                _NOT_CONFIGURED_MESSAGE,
                "no replayer was given",
            )
        if refused is not None:
            raise _replay_withheld(frame, refused)
        try:
            record = read_mint_record(root)
        except ValidationError as exc:
            raise _withheld(HarnessCode.ROLLING_REPLAY_REFUSED, _REFUSED_MESSAGE, exc) from exc
        root_mint = await self._mint(record, deadline)
        held = await _held_columns(root_mint.frame)
        if held is None:
            # The mint confirmed the frame a moment ago, so the store has
            # evicted it since, and the next card mints it again.
            raise _withheld(
                HarnessCode.ROLLING_REPLAY_PENDING,
                _PENDING_MESSAGE,
                f"the store evicted the root frame {record.dataset.spec_id}",
            )
        return held, root_mint, root_mint.dataset == record.dataset

    async def _mint(self, record: MintRecord, deadline: CallDeadline) -> RootRead:
        """The root `record` describes, minted again inside `deadline`. A mint
        refused for a dataset that moved since is sent again as a replay's is
        (`harness.cards.rolling.recipe_replay.retried_on_upstream_change`).

        Raises:
            CardWithheld: The mint was queued or refused, or names another
                dataset (`harness.cards.rolling.recipe_replay.minted_root_refusal`).
            _StillMoving: The dataset moved on every mint the retry allowed.
        """
        with use_call_budget(EXTERNAL_CALL_BUDGET):
            minted = await retried_on_upstream_change(
                lambda _: self._mint_root(record, deadline=deadline)
            )
        if isinstance(minted, Pending):
            # The dataset moved on every mint the retry allowed, as a replay's
            # does before the same wait.
            raise _StillMoving(
                _withheld(
                    HarnessCode.ROLLING_REPLAY_PENDING,
                    _PENDING_MESSAGE,
                    f"{record.dataset.spec_id} moved on each mint",
                ).refusal,
                held_for_s=minted.retry_after_s,
            )
        # Not kept: the next card sends the same mint, which apis answers from
        # the operation it holds.
        if isinstance(minted, VersionPending):
            raise _withheld(HarnessCode.ROLLING_REPLAY_PENDING, _PENDING_MESSAGE, minted)
        if isinstance(minted, ToolResult):
            outcome = replay_stop(minted.structured_content, stage="mint")
            if isinstance(outcome, Pending):
                raise _withheld(HarnessCode.ROLLING_REPLAY_PENDING, _PENDING_MESSAGE, outcome)
            raise _withheld(HarnessCode.ROLLING_REPLAY_REFUSED, _REFUSED_MESSAGE, outcome)
        if (refused := minted_root_refusal(record, minted)) is not None:
            raise _withheld(HarnessCode.ROLLING_REPLAY_REFUSED, _REFUSED_MESSAGE, refused)
        return minted

    async def _replay_kept(
        self,
        frame: RollingFrame,
        populations: list[dict[str, Any]],
        *,
        key: _ReplayKey,
        minted: list[RootRead | None],
        deadline: CallDeadline,
    ) -> FrameRef:
        """`_replay_once`, with its frame kept under the root versions the replay
        read, for `KEPT_FOR_S`, and those versions kept as the frame's
        (`_root_versions`), or its refusal held under `key`, the key it ran under.
        The replay keeps its own outcome, so a frame it gives after every card
        stopped waiting on it serves the next card of its series.

        Raises:
            CardWithheld: As `_replay_once`.
        """
        try:
            replayed = await self._replay_once(frame, populations, minted=minted, deadline=deadline)
        except CardWithheld as withheld:
            self._hold(self._withheld, key, withheld)
            raise
        pair = (frame.ref.spec_id, frame.ref.content_version)
        self._root_versions[pair] = replayed.roots
        self._root_versions.move_to_end(pair)
        while len(self._root_versions) > MAX_FRAMES_KEPT:
            self._root_versions.popitem(last=False)
        kept = _replay_key(frame, populations, roots=replayed.roots)
        self._replayed[kept] = (self._clock() + KEPT_FOR_S, replayed.frame)
        self._replayed.move_to_end(kept)
        while len(self._replayed) > MAX_REPLAYS_KEPT:
            self._replayed.popitem(last=False)
        return replayed.frame

    async def _replay_once(
        self,
        frame: RollingFrame,
        populations: list[dict[str, Any]],
        *,
        minted: list[RootRead | None],
        deadline: CallDeadline,
    ) -> Replayed:
        """`frame`'s recipe replayed over `populations` inside `deadline`, a root in
        `minted` standing for the replay's own mint of it.

        Raises:
            CardWithheld: No replayer is configured, or the replay ended
                `Pending`, `Refused`, past its hard stop, or on a failed call.
        """
        if self._replay is None:
            raise _withheld(
                HarnessCode.ROLLING_REPLAY_NOT_CONFIGURED,
                _NOT_CONFIGURED_MESSAGE,
                "no replayer was given",
            )
        try:
            async with asyncio.timeout(deadline.remaining() + _HARD_STOP_GRACE_S):
                outcome = await self._replay(
                    frame.recipe,
                    deadline=deadline,
                    surface=self._surface,
                    populations=populations,
                    minted=minted,
                )
        except TimeoutError as exc:
            raise _withheld(
                HarnessCode.ROLLING_REPLAY_PENDING,
                _PENDING_MESSAGE,
                "the replay ran past its hard stop",
            ) from exc
        except LiveApisNotConfigured as exc:
            raise _withheld(
                HarnessCode.ROLLING_REPLAY_NOT_CONFIGURED, _NOT_CONFIGURED_MESSAGE, exc
            ) from exc
        except (LiveApisError, ToolSurfaceUnavailableError) as exc:
            raise _withheld(HarnessCode.ROLLING_REPLAY_REFUSED, _REFUSED_MESSAGE, exc) from exc
        if isinstance(outcome, Pending):
            raise _withheld(
                HarnessCode.ROLLING_REPLAY_PENDING,
                _PENDING_MESSAGE,
                outcome,
                held_for_s=outcome.retry_after_s,
            )
        if isinstance(outcome, Refused):
            raise _replay_withheld(frame, outcome)
        return outcome


def _replay_withheld(frame: RollingFrame, outcome: Refused) -> CardWithheld:
    """What a replay of `frame`'s recipe refused as `outcome` withholds a card as:
    a wait for `recipe_not_migrated`, which an operator step on dfo-apis
    clears, and `rolling_replay_refused` for any other refusal."""
    if outcome.code == "recipe_not_migrated":
        return _withheld(
            HarnessCode.ROLLING_REPLAY_PENDING,
            _NOT_MIGRATED_MESSAGE,
            f"recipe_not_migrated for {frame.ref.spec_id} at {frame.ref.content_version}",
        )
    return _withheld(HarnessCode.ROLLING_REPLAY_REFUSED, _REFUSED_MESSAGE, outcome)


async def _held_columns(root: FrameRef) -> frozenset[str] | None:
    """The column names of the frame the store holds under `root`, or `None` when
    it holds none, or held one that has expired: a mint registers it again.

    Raises:
        CardWithheld: The frame states no row count, fails its integrity check, is
            too large, or its rows do not fit the row budget now.
    """
    try:
        held = await get_store().open(root)
        if held is None:
            return None
        if held.num_rows is None:
            raise _withheld(
                HarnessCode.ROLLING_REPLAY_REFUSED,
                _REFUSED_MESSAGE,
                f"the store holds no countable root frame {root.spec_id}",
            )
        with row_budget().claim(held.num_rows):
            read, _ = await held.read(max_rows=held.num_rows)
    except FrameExpired:
        return None
    except RowBudgetExhausted as exc:
        raise _withheld(HarnessCode.ROLLING_REPLAY_PENDING, _PENDING_MESSAGE, exc) from exc
    except (FrameIntegrityError, FrameTooLarge) as exc:
        raise _withheld(HarnessCode.ROLLING_REPLAY_REFUSED, _REFUSED_MESSAGE, exc) from exc
    return frozenset(read.table.column_names)
