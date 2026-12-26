"""The rules for a card on a frame whose period follows the latest data.

A rolling frame is a calculated frame one of whose steps names a year against the latest
one, or that reads another such frame. The latest year is the newest one at least half of
the series the calculation reads hold, so it moves as data arrives. A card on such a frame
must not name in its title a year it will move past, one worked out from the latest data.

With the v2 graph enabled, dfo-apis certifies the exact frame and returns both its rolling
periods and the window of its single source. The read uses recorded versions of inputs.
A locally stored rendering resolves first to the version its trace names, and the card
keeps the original frame reference. Admission reads this proof afresh for each write.

With the v2 graph disabled, a `spec_` calculation's stored definition and version facts
state the relative periods of its steps and inputs. An `ops_` frame's recipe names its
anchor and the populations used to calculate it. A card drawing other series has another
latest period, so it is told to compute the frame anew.

`RollingCards.admit` applies the rules to one `write_component` call.
`harness.studio.clients.executor.McpExecutor` runs it on every write, the one
call every card passes through: the orchestrator's `make_charts` and the Edit
Card route.

A create (an intent with a `frame_ref` and no `component_id`):

1. On a rolling frame, `title_refusal` refuses a title naming one of the frame's resolved
   periods (`RollingFrame.periods`): the latest one, and each year counted back from it. A
   year the plan fixed, and any other number, may be named.
2. On a rolling `ops_` frame, a select that keeps other series than the frame's populations
   (`card_selection`) is refused `rolling_replay_refused`.
3. An intent that itself states a relative period has its periods resolved by
   the platform as it stores the card. `written_title_refusal` reads them from
   the stored card and refuses a title naming one, after the write: the
   platform then holds a revision that no canvas shows.

A revise (a patch with a `component_id`) is judged as the stored intent with
the patch merged in, under the rules a create meets. The stored card is read
only for a patch that could break a rule: one that changes `select`, `window`
or `change` (the members that can move the periods a card resolves), or whose
title holds four digits in a row. Its title is held to the frame's resolved
periods. A merged card that states a relative period is marked like a create
that does (step 3): its title is judged after the write, against the periods
the new revision resolved. A patch that changes none of those three members
leaves those periods as the stored revision resolved them, so its title is
also judged before the write, against the window and the `change.basis` the
stored card resolved, and no revision is stored for a title that would be
refused. A select that keeps other series than a rolling `ops_` frame's is refused
`rolling_select_needs_new_frame`.

A card, created or revised, that states a relative period on a frame that
does not roll is refused `relative_period_on_closed_window` when the dataset's definition ends at a
stated year: such a frame is rebuilt over the same years for good, so the card
could never move. A definition with no end year, or of another kind, is drawn.

Studio and `/mcp` use the same window rule (`RollingCards.window`). When the v2 graph is
disabled, a frame rests on the retrievals
`RollingCards.retrievals` names: a dataset frame on its own mint record, and an
`ops_` frame on its recipe's roots. A derived `/v2` dataset's definition states no window
but its inputs, so one input's window is the frame's, and several give it none. The window
of a frame resting on one retrieval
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
import json
import logging
import re
import time
from collections import OrderedDict, defaultdict
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from http import HTTPStatus
from typing import Any, Final, Literal

from analysis_mcp.runner.derived import DerivedUnread
from common.apis.client import LiveApisClient
from common.apis.errors import ApisCallError, LiveApisError, LiveApisTransportError
from common.apis.frame_reference import OPS_ID, FrameTiming, read_frame_timing
from common.apis.identity_view import identity_window as stated_window
from common.apis.recipe import recipe_migration
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.mint_record import MintRecord, read_mint_record
from common.materialisation.records.record_lookup import frame_lookup_client, record_lookup_client
from common.materialisation.records.record_verdict import Verdict, frame_verdict
from common.materialisation.stores.holder import StoreUnread, get_store, stored_version
from common.materialisation.trace import MaterialisationTrace
from common.mcp.refusal import RETRY_MODE_BY_ACTION, RetryMode
from common.service.call_limit import current_call_deadline
from common.service.caller import STUDIO_SURFACE
from common.service.flight import FlightClosedError, SingleFlight
from common.service.lifecycle import LIFECYCLE
from data_mcp.definitions.holder import get_store as definition_store
from data_mcp.definitions.identity import IdentityMismatch
from data_mcp.definitions.protocol import SCHEMA_VERSION, DefinitionStoreUnavailable
from data_mcp.upstream.holder import get_client as data_client
from dfo_analysis_engine.spec.rolling import canonical_populations, flat_populations
from dfo_frame_grammar.grammar import parse_time_period
from pydantic import ValidationError

from harness.cards.frames.readers import derived_recipe
from harness.pipeline.contracts import HarnessCode, harness_refusal
from harness.pipeline.surface.context import shared_work_context

__all__ = [
    "CALLER_WAIT_RETRY_S",
    "MAX_FRAMES_KEPT",
    "WINDOW_KEPT_S",
    "WINDOW_READ_LIMIT_S",
    "WINDOW_RETRY_S",
    "WINDOW_WAIT_S",
    "AdmittedWrite",
    "CardWithheld",
    "ClosedWindow",
    "DrawnPeriods",
    "Retrievals",
    "RollingCards",
    "RollingFrame",
    "SavedFrameWithheld",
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
    "The latest period of the data this card shows could not be worked out in time. "
    "Asking again shortly may work."
)
_REFUSED_MESSAGE = (
    "The latest period of the data this card shows could not be worked out, so the "
    "card was not drawn. Compute it again, then draw the card on the new result."
)
_OTHER_SERIES_MESSAGE = (
    "This data was computed the earlier way, with its latest period worked out over other "
    "series than the ones selected. Compute it again for the series wanted, then draw the "
    "card on the new result."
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
# Seconds a card is told to wait when whether its frame rolls was not known in time.
CALLER_WAIT_RETRY_S: Final = 5.0
# Frame answers kept, least recently used out first. A rolling frame's entry
# holds its whole recipe, which presentation-mcp caps at 1,000,000 encoded bytes
# and which is a few thousand for a plan of a handful of steps.
MAX_FRAMES_KEPT: Final = 128
_DERIVED_PREFIX = "ops_"
_ROLLING = "rolling"
# The refusal of a window read that may pass if repeated.
_UNAVAILABLE = "service_unavailable"
# Why a window read met the process's shutdown (`common.service.lifecycle`).
_CLOSED = "the rolling cards are closed"
# The codes of a window no stored object states.
_FRAME_UNAVAILABLE = "frame_unavailable"
_INTEGRITY_FAILED = "frame_integrity_failed"
_RECIPE_NOT_FOUND = "recipe_not_found"

_YEAR = re.compile(r"\d{4}")
# The members of a derived step that hold the name of a step or an input.
_STEP_NAMES: Final = frozenset({"as", "input", "of"})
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


def relative_offsets(steps: Iterable[Mapping[str, Any]]) -> frozenset[int]:
    """The years the `steps` of a derived definition count against the latest one, each as its
    distance from it, with 0 for the latest itself: `"latest"`, `{"latest": -3}`, and the
    first of `{"last": 3}`. Empty for steps that name none."""
    offsets: set[int] = set()

    def walk(value: object, name: str = "") -> None:
        if isinstance(value, Mapping):
            if isinstance(back := value.get("latest"), int):
                offsets.update((0, back))
            if isinstance(last := value.get("last"), int):
                offsets.update((0, 1 - last))
            for key, member in value.items():
                walk(member, key)
        elif isinstance(value, list):
            for member in value:
                walk(member, name)
        elif value == "latest" and name not in _STEP_NAMES:
            offsets.add(0)

    walk(list(steps))
    return frozenset(offsets)


@dataclass(frozen=True, kw_only=True)
class RollingFrame:
    """A calculated frame that rolls: its pair, the `periods` its relative years resolved to,
    and for an `ops_` frame the `populations` its latest period was taken over, in canonical
    form."""

    ref: FrameRef
    periods: frozenset[str]
    populations: Sequence[Mapping[str, Any]] = ()
    # An `ops_` frame's recipe, whose roots are the retrievals it rests on.
    recipe: Mapping[str, Any] | None = None

    def bound(self) -> dict[str, set[str]]:
        """The members the populations keep, by column."""
        kept: dict[str, set[str]] = defaultdict(set)
        for population in flat_populations(list(self.populations)):
            for column, members in population["bindings"].items():
                kept[column].update(map(str, members))
        return dict(kept)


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


class CardWithheld(Exception):  # noqa: N818 -- a control-flow signal carrying a refusal
    """A write is refused before it is sent. `refusal` is a harness refusal
    whose `message` says why in words for the person who asked. `held_for_s`
    is how long to wait before the write is sent again, 0 for no wait."""

    def __init__(self, refusal: dict[str, Any], *, held_for_s: float = 0.0) -> None:
        self.refusal = refusal
        self.held_for_s = held_for_s
        super().__init__(refusal["message"])


class SavedFrameWithheld(CardWithheld):
    """The exact reference route refused the saved frame."""

    def __init__(self, error: ApisCallError, *, code: str) -> None:
        problem = error.problem
        mode = None if problem is None else RETRY_MODE_BY_ACTION[problem.action]
        super().__init__(
            harness_refusal(
                code=code,
                message=_SAVED_FRAME_MESSAGES[code],
                retry_mode=mode,
                fix={"argument": "frame_ref"},
            )
        )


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

    def __init__(
        self,
        code: str,
        detail: str,
        *,
        frame: Mapping[str, Any] | None = None,
        refusal: dict[str, Any] | None = None,
    ) -> None:
        retryable = code == _UNAVAILABLE
        mode = RetryMode.RETRY_AFTER_DELAY if retryable else RetryMode.CORRECT_AND_RETRY
        super().__init__(
            refusal or harness_refusal(code=code, message=detail, retry_mode=mode),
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


class _MissingAnchor(CardWithheld):
    """The stored recipe rolls but has no anchor for a fresh drawing."""


@dataclass(frozen=True, kw_only=True)
class _Withheld:
    """A kept `CardWithheld`, as data, so no raised exception and the frames its
    traceback holds outlive the raise."""

    refusal: dict[str, Any]
    # The recipe the refusal was found in, which a window read of the frame uses.
    recipe: Mapping[str, Any] | None = None

    missing_anchor: bool = False

    def raised(self) -> CardWithheld:
        """A new `CardWithheld` carrying this refusal."""
        return _MissingAnchor(self.refusal) if self.missing_anchor else CardWithheld(self.refusal)


def _walk_withheld(exc: Exception) -> CardWithheld:
    """`rolling_replay_refused` for a stored recipe whose tree could not be read."""
    logger.error("a card was withheld: the tree of a stored recipe raised %r", exc, exc_info=exc)
    return _refused_frame()


def _refused_frame() -> CardWithheld:
    return CardWithheld(
        harness_refusal(code=HarnessCode.ROLLING_REPLAY_REFUSED, message=_REFUSED_MESSAGE)
    )


def recipe_pending(cause: object) -> CardWithheld:
    """The refusal of a card whose frame's recipe or definition could not be read in time to
    tell whether it rolls: `rolling_replay_pending`, to repeat after
    `CALLER_WAIT_RETRY_S`, as a retryable read refuses (`RollingCards.frame`)."""
    logger.warning("whether %s rolls was not known in time", cause)
    refusal = harness_refusal(code=HarnessCode.ROLLING_REPLAY_PENDING, message=_PENDING_MESSAGE)
    return CardWithheld(refusal, held_for_s=CALLER_WAIT_RETRY_S)


@dataclass(frozen=True, kw_only=True)
class AdmittedWrite:
    """A `write_component` call's arguments as they are to be sent.
    `stored_card` is the card as the platform will store it (a revise's stored
    intent with the patch merged in), given when it states a relative period:
    its title is still to pass `written_title_refusal` against the periods the
    platform resolves as it stores it."""

    args: dict[str, Any]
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


async def _recipe_of(frame: FrameRef) -> dict[str, Any]:
    """The recipe dfo-apis' analysis runner stored with the derived frame `frame`
    (`harness.cards.frames.legacy.derived.derived_recipe`).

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
    if (refusal := title_refusal(title, frame.periods)) is not None:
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


# A generic 404 cannot distinguish an absent dataset from an unavailable route.
_DATASET_UNHELD = frozenset(
    {
        (HTTPStatus.NOT_FOUND, "dataset_unknown"),
        (HTTPStatus.GONE, "dataset_not_carried_over"),
    }
)


_MISSING_FRAME = _DATASET_UNHELD | {(HTTPStatus.NOT_FOUND, "version_unknown")}

_SAVED_FRAME_REFUSALS = {
    "version_unknown": HTTPStatus.NOT_FOUND,
    "identity_quarantined": HTTPStatus.CONFLICT,
    "version_expired": HTTPStatus.GONE,
    "version_withdrawn": HTTPStatus.GONE,
}
_SAVED_FRAME_MESSAGES = {
    "version_unknown": "The saved frame could not be verified. Pass a frame from another data read.",
    "identity_quarantined": "The saved frame's dataset cannot be used. Choose another source.",
    "version_expired": "The saved frame has expired. Fetch the data again to obtain a new frame.",
    "version_withdrawn": "The data behind the saved frame was withdrawn. Choose another source.",
}


def _unread_code(exc: ApisCallError, what: str) -> str:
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


async def _stored_dataset_window(
    dataset_id: str, *, require_mapping: bool = False
) -> _Stated | str | None:
    """The window of the `/v2` definition dfo-apis stores for the dataset `dataset_id`,
    read from its dataset route (route 6, `GET /v2/datasets/{id}`,
    `common.apis.client.LiveApisClient.read_dataset_definition`) through the process's
    dfo-apis client, as an identity's `requested_window`
    (`harness.plan.state.plan_slots.requested_window`). A derived dataset has the window of its
    one input, and none over several. `None` when the process holds no
    client or dfo-apis holds no dataset under the id; `_unread_code`'s code for any
    other failed read. A bare calculation alias must name a canonical `spec_` dataset.
    """
    client = record_lookup_client()
    if client is None:
        return _UNAVAILABLE if require_mapping else None
    try:
        if require_mapping:
            mapped = await client.read_dataset(dataset_id=dataset_id)
            definition = mapped.get("definition")
            if not _BARE_SPEC_ID.fullmatch(mapped["id"]) or not isinstance(definition, Mapping):
                return _INTEGRITY_FAILED
        else:
            definition = await client.read_dataset_definition(dataset_id=dataset_id)
    except LiveApisError as exc:
        if not require_mapping and (exc.status, exc.code) in _DATASET_UNHELD:
            logger.warning("dfo-apis holds no dataset %s: %s", dataset_id, exc.code)
            return None
        return _unread_code(exc, f"the dataset {dataset_id}")
    if not definition.get("steps"):
        return _Stated(window=stated_window(definition))
    return await _derived_dataset_window(definition.get("inputs"))


async def _derived_dataset_window(sources: object) -> _Stated | str | None:
    """Follow a sole input, certifying a fixed version when the v2 graph is enabled."""
    if not isinstance(sources, Mapping) or not sources:
        return _INTEGRITY_FAILED
    inputs = {_window_source(source) for source in sources.values()}
    if None in inputs:
        return _INTEGRITY_FAILED
    if len(inputs) > 1:
        return _Stated(window=None)
    (source,) = inputs
    assert source is not None
    dataset, version = source
    if version is not None and data_client().v2_graph_enabled:
        exact = FrameRef(spec_id=dataset, content_version=version)
        return _Stated(window=(await _timing(exact, wait_s=WINDOW_WAIT_S)).window)
    return await _stored_dataset_window(dataset)


def _window_source(source: object) -> tuple[str, str | None] | None:
    """The bare dataset or exact pair stored in a derived definition's input."""
    if isinstance(source, str) and (_BARE_SPEC_ID.fullmatch(source) or OPS_ID.fullmatch(source)):
        return source, None
    if isinstance(source, Mapping) and source.keys() == {"dataset", "version"}:
        frame = _drawn_frame({"spec_id": source["dataset"], "content_version": source["version"]})
        if isinstance(frame, FrameRef):
            return frame.spec_id, frame.content_version
    return None


async def _held_as_derived(frame: FrameRef) -> bool | None:
    """Whether the store holds `frame` with a trace that names a derivation, as a derived
    dataset's does and no other's. `None` for a frame it does not hold or cannot read."""
    try:
        trace = await get_store().get_trace(frame)
    except Exception:
        # Broad on purpose: the store's failures belong to its backend.
        logger.warning("frame %s unreadable", frame.spec_id, exc_info=True)
        return None
    return trace.derivation is not None if isinstance(trace, MaterialisationTrace) else None


async def _moving_periods(
    client: LiveApisClient, dataset_id: str, version_id: str
) -> frozenset[str] | None:
    """The periods the relative years of the derived dataset version resolved to, its rolling
    inputs' own included. `None` for a base dataset, and for a calculation that names no
    relative year and reads no such one.

    Raises:
        LiveApisError: dfo-apis did not serve the dataset or the version.
    """
    definition = await client.read_rolling_definition(dataset_id=dataset_id)
    if definition is None or not (steps := definition.get("steps")):
        return None
    facts = await client.read_dataset_version(dataset_id=dataset_id, content_version=version_id)
    built = facts.get("inputs") or {}
    try:
        read = await asyncio.gather(
            *(
                _moving_periods(client, str(source), str(built[name]))
                for name, source in definition["inputs"].items()
                if name in built
            )
        )
    except LiveApisError as exc:
        # A missing input says nothing about whether the calculation itself rolls.
        if (exc.status, exc.code) in _MISSING_FRAME:
            raise _refused_frame() from exc
        raise
    moving = [periods for periods in read if periods is not None]
    offsets = relative_offsets(steps)
    if not offsets and not moving:
        return None
    latest = str((facts.get("resolved_periods") or {}).get("period") or "")
    own = {str(int(latest) + offset) for offset in offsets} if latest.isdecimal() else set()
    return frozenset(own).union(*moving)


async def _timing(frame: FrameRef, *, wait_s: float) -> FrameTiming:
    """Certify the retained pair and its timing without keeping the result across calls."""
    if not LIFECYCLE.admitting:
        raise recipe_pending(frame.spec_id)
    deadline = current_call_deadline()
    if deadline is not None:
        wait_s = min(wait_s, deadline.remaining())
    if wait_s <= 0:
        raise recipe_pending(frame.spec_id)
    try:
        async with asyncio.timeout(wait_s):
            stored = None
            if not OPS_ID.fullmatch(frame.spec_id):
                stored = await stored_version(frame.spec_id, frame.content_version, logger=logger)
            if isinstance(stored, StoreUnread):
                raise recipe_pending(frame.spec_id)
            timing = await read_frame_timing(data_client(), stored or frame)
    except TimeoutError as exc:
        raise recipe_pending(frame.spec_id) from exc
    except ValidationError as exc:
        logger.warning("invalid stored version for %s", frame.spec_id)
        raise _refused_frame() from exc
    except ApisCallError as exc:
        if exc.code in _SAVED_FRAME_REFUSALS and exc.status == _SAVED_FRAME_REFUSALS[exc.code]:
            raise SavedFrameWithheld(exc, code=exc.code) from exc
        if _unread_code(exc, f"the saved frame {frame.spec_id}") == _UNAVAILABLE:
            raise recipe_pending(frame.spec_id) from exc
        raise _refused_frame() from exc
    if stored is not None and timing.canonical != stored:
        raise _refused_frame()
    return timing


# A dataset's `spec_` id passed with no version, whose newest version the platform draws.
_BARE_SPEC_ID = re.compile(r"^spec_[0-9a-f]{32}$")


def _drawn_frame(
    ref: Mapping[str, Any], *, allow_bare_alias: bool = False
) -> FrameRef | str | None:
    """The frame a write of a card on `ref` draws, read from its `spec_id` and
    `content_version` alone, as presentation-mcp reads them, any other key being the
    platform's to judge. A pair whose ids match their patterns names that frame, and a
    `spec_` id passed alone names the dataset whose newest version the platform draws.
    With `allow_bare_alias`, an `ops_` id passed alone must be mapped before its
    window can be used. `None` for a ref whose supplied keys fail their patterns."""
    spec_id, content_version = ref.get("spec_id"), ref.get("content_version")
    if content_version is None:
        if not isinstance(spec_id, str):
            return None
        if _BARE_SPEC_ID.fullmatch(spec_id) or (allow_bare_alias and OPS_ID.fullmatch(spec_id)):
            return spec_id
        return None
    try:
        return FrameRef.model_validate({"spec_id": spec_id, "content_version": content_version})
    except ValidationError:
        return None


def _rolling_frame(frame: FrameRef, timing: FrameTiming) -> RollingFrame | None:
    return RollingFrame(ref=frame, periods=timing.periods) if timing.periods else None


class RollingCards:
    """The rolling-card rules for every write of one process. See the module docstring.

    With the v2 graph disabled, it remembers classification for `MAX_FRAMES_KEPT`
    pairs and windows for `WINDOW_KEPT_S`. Certified timing is local to one request.

    The definition and recipe window reads run as shared work (`common.service.flight.SingleFlight`), so cards
    written side by side share each. The work names no conversation, since other
    conversations may join it, and serves the surface the rules were built for
    (`shared_work_context`). It is shielded, so a caller that goes away leaves it to the
    others waiting on it. The process lifecycle keeps the work and its shutdown ends it
    (`common.service.lifecycle.LIFECYCLE`); a window read once its gate has shut answers
    `WindowUnread`.
    """

    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.monotonic,
        surface: str = STUDIO_SURFACE,
    ) -> None:
        """Build it for the delivery `surface` its reads name: Studio's, or `/mcp`'s
        (`common.service.caller.MCP_SURFACE`). `clock` times how long a window is kept."""
        self._surface = surface
        self._clock = clock
        # What a pair was found to be: its rolling frame, `None` or `_Fixed` for one that
        # does not roll, or the refusal of a rolling recipe that carries no anchor
        # (`_Withheld`), for a `/v2` version and for a pair whose recipe is migrated
        # (`_settled`), whose form no later read changes.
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

    async def frame(self, ref: Mapping[str, Any]) -> RollingFrame | None:
        """The rolling frame held under `ref`, or `None` for a frame that cannot roll.

        A base dataset's frame, a calculated frame of fixed periods, and an `ops_` frame
        with no recipe to be had (`_recipe_of`) all answer `None`: a card on one shows the
        periods it was written with.

        Raises:
            CardWithheld: `rolling_replay_pending` when dfo-apis failed a read of the
                frame's recipe or definition that may succeed if tried again, so whether the
                frame rolls is not known, and `rolling_replay_refused` for a recipe whose
                tree rolls and that carries no anchor, which dfo-apis' runner never stores,
                or whose tree the engine cannot read.
        """
        frame = _drawn_frame(ref)
        if not isinstance(frame, FrameRef):
            # No store holds a frame under a pair of another form, and a dataset named with
            # no version is one the platform picks as it draws.
            return None
        if data_client().v2_graph_enabled:
            timing = await _timing(frame, wait_s=WINDOW_READ_LIMIT_S)
            return _rolling_frame(frame, timing)
        key = (frame.spec_id, frame.content_version)
        if key in self._frames:
            self._frames.move_to_end(key)
            held = self._frames[key]
            if isinstance(held, _Withheld):
                raise held.raised()
            return None if isinstance(held, _Fixed) else held
        if frame.spec_id.startswith(_DERIVED_PREFIX):
            return await self._recipe_frame(frame)
        return await self._version_frame(frame)

    async def _version_frame(self, frame: FrameRef) -> RollingFrame | None:
        """Rollout-off classification of a `spec_` pair from its trace or public facts."""
        derived = await _held_as_derived(frame)
        client = record_lookup_client() if derived is not None else frame_lookup_client()
        if client is None:
            return None
        key = (frame.spec_id, frame.content_version)
        if derived is False:
            self._keep(key, None)
            return None
        try:
            periods = await _moving_periods(client, frame.spec_id, frame.content_version)
        except LiveApisError as exc:
            if (exc.status, exc.code) in _MISSING_FRAME:
                return None
            if _unread_code(exc, f"the calculation of {frame.spec_id}") == _UNAVAILABLE:
                raise recipe_pending(frame.spec_id) from exc
            raise _refused_frame() from exc
        found = None if periods is None else RollingFrame(ref=frame, periods=periods)
        self._keep(key, found)
        return found

    def _keep(self, key: _FrameKey, found: RollingFrame | _Withheld | _Fixed | None) -> None:
        self._frames[key] = found
        while len(self._frames) > MAX_FRAMES_KEPT:
            self._frames.popitem(last=False)

    async def _recipe_frame(self, frame: FrameRef) -> RollingFrame | None:
        """`frame` of an `ops_` pair, from the recipe dfo-apis' analysis runner stored with
        it. One dfo-apis' recipe migration may still rewrite is read again on each write."""
        key = (frame.spec_id, frame.content_version)
        try:
            recipe = await _recipe_of(frame)
        except DerivedUnread as exc:
            if exc.retryable:
                # The same read may succeed shortly, so whether the frame rolls is
                # unknown, and a card written now would be fixed or refused wrongly.
                raise recipe_pending(frame.spec_id) from exc
            # A missing or expired stored frame has no live recipe to replay. Its
            # explicit years remain usable, but relative years require a window.
            if exc.code not in {
                _RECIPE_NOT_FOUND,
                "snapshot_not_found",
                "spec_not_found",
                "artifact_expired",
            }:
                # Keep the upstream reason for window readers. Only recognised codes
                # can be passed through directly to a writer.
                code = _UNAVAILABLE if exc.code == "upstream_error" else exc.code
                raise WindowUnread(
                    code,
                    f"dfo-apis did not serve {frame.spec_id}: {exc.code}",
                    frame=frame.model_dump(),
                    refusal=(
                        None
                        if code in _VERSION_UNHELD or code in {_UNAVAILABLE, "recipe_frozen"}
                        else _refused_frame().refusal
                    ),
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
            # A tree with no rolling op-spec carries no population.
            populations = _rolling_populations(recipe["tree"])
            if populations and recipe["anchor"] is not None:
                found = RollingFrame(
                    ref=frame,
                    periods=frame_periods(recipe),
                    populations=populations,
                    recipe=recipe,
                )
            elif populations:
                logger.warning("the rolling recipe of %s has no anchor", frame.spec_id)
                found = _Withheld(
                    refusal=_refused_frame().refusal, recipe=recipe, missing_anchor=True
                )
        except Exception as exc:
            # Broad on purpose: the tree is stored JSON that any member of can be unreadable.
            found = _Withheld(refusal=_walk_withheld(exc).refusal, recipe=recipe)
        if _settled(recipe):
            self._keep(key, _Fixed(recipe=recipe) if found is None else found)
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
            try:
                if (rolling := await self.frame(ref)) is not None and rolling.recipe is not None:
                    return self._roots(spec_id, rolling.recipe)
            except WindowUnread:
                raise
            except CardWithheld:
                # A withheld drawing may still have readable roots.
                pass
            recipe = self.fixed_recipe(ref)
        if recipe is None:
            raise WindowUnread(_UNAVAILABLE, f"no recipe of {spec_id} was read")
        if not recipe:
            raise WindowUnread(_RECIPE_NOT_FOUND, f"dfo-apis holds no recipe of {spec_id}")
        if unread := recipe.get("unread"):
            raise WindowUnread(str(unread), f"dfo-apis did not serve {spec_id}: {unread}")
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
        surface. An exact v2 pair is certified and a bare v2 alias resolved on every call.
        Other window reads in flight
        are joined and kept for `WINDOW_KEPT_S` (`kept_window`). The caller waits
        `WINDOW_WAIT_S`, and the read goes on, so a retry gets its answer. `None` for a
        frame resting on several retrievals, whose card is written as asked, and for a
        definition that states no window.

        Raises:
            WindowUnread: No stored object states the window, or it could not be read in
                time.
        """
        native = data_client().v2_graph_enabled
        drawn = _drawn_frame(ref, allow_bare_alias=native)
        if drawn is None:
            return None
        if isinstance(drawn, FrameRef) and native:
            try:
                return (await _timing(drawn, wait_s=WINDOW_WAIT_S)).window
            except SavedFrameWithheld:
                raise
            except CardWithheld as exc:
                transient = exc.refusal.get("code") == HarnessCode.ROLLING_REPLAY_PENDING
                code = _UNAVAILABLE if transient else _FRAME_UNAVAILABLE
                raise WindowUnread(
                    code, f"the window of {drawn.spec_id} could not be read"
                ) from exc
        frame = {"spec_id": drawn} if isinstance(drawn, str) else drawn.model_dump()
        try:
            async with asyncio.timeout(WINDOW_WAIT_S):
                if isinstance(drawn, str) and OPS_ID.fullmatch(drawn):
                    if not LIFECYCLE.admitting:
                        raise WindowUnread(_UNAVAILABLE, _CLOSED)
                    return await self._bare_window(drawn)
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
        definition (`_dataset_window`). With none held a bare Spec is written as asked.
        A bare calculation alias needs a verified mapping and a readable window decision.

        Raises:
            WindowUnread: The definition fails its check (`frame_integrity_failed`), or a
                store or dfo-apis read failed (`_dataset_window`'s code).
        """
        alias = OPS_ID.fullmatch(spec_id) is not None
        stated = (
            await _stored_dataset_window(spec_id, require_mapping=True)
            if alias
            else await self._dataset_window(spec_id)
        )
        if stated is None and alias:
            raise WindowUnread(_FRAME_UNAVAILABLE, f"the window of {spec_id} could not be read")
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

    async def _admission_frame(
        self, card: Mapping[str, Any]
    ) -> tuple[RollingFrame | None, FrameTiming | None]:
        """Read an exact pair once and keep its window for this admission only."""
        ref = card.get("frame_ref")
        if not isinstance(ref, Mapping):
            return None, None
        drawn = _drawn_frame(ref)
        if isinstance(drawn, FrameRef) and data_client().v2_graph_enabled:
            wait_s = WINDOW_WAIT_S if holds_relative_period(card) else WINDOW_READ_LIMIT_S
            timing = await _timing(drawn, wait_s=wait_s)
            return _rolling_frame(drawn, timing), timing
        return await self.frame(ref), None

    async def _refuse_closed_window(
        self, card: Mapping[str, Any], *, timing: FrameTiming | None
    ) -> None:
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
        window = timing.window if timing is not None else await self.window(ref)
        if window is None or window.get("kind") != "range" or window.get("end_year") is None:
            return
        raise ClosedWindow(window["end_year"])

    async def admit(
        self,
        args: Mapping[str, Any],
        *,
        read_view: ReadView,
        read_stored: ReadStored,
    ) -> AdmittedWrite:
        """The arguments to send for the `write_component` call `args`.

        Args:
            args: The call's arguments: `intent`, and `component_id` on a revise.
            read_view: Reads a frame's view (`describe_frame`).
            read_stored: Reads a component's stored intent (`describe_component`).

        Raises:
            CardWithheld: A rule refuses the write. Nothing is to be sent.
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
            )
            return AdmittedWrite(args=dict(args), stored_card=_resolved_later(card))
        frame, timing = await self._admission_frame(intent)
        if frame is None:
            await self._refuse_closed_window(intent, timing=timing)
            return AdmittedWrite(args=dict(args), stored_card=_resolved_later(intent))
        _refuse_title(intent.get("title"), frame)
        if await self._draws_other_series(frame, intent.get("select"), read_view=read_view):
            raise CardWithheld(
                harness_refusal(
                    code=HarnessCode.ROLLING_REPLAY_REFUSED, message=_OTHER_SERIES_MESSAGE
                )
            )
        return AdmittedWrite(args=dict(args), stored_card=_resolved_later(intent))

    async def written[T](
        self,
        args: Mapping[str, Any],
        *,
        read_view: ReadView,
        read_stored: ReadStored,
        send: Callable[[AdmittedWrite], Awaitable[T]],
        drawn: Callable[[T], DrawnPeriods | None],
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
            log: The logger a refusal after the write is logged on, the caller's own.

        Raises:
            CardWithheld: A rule refuses the write, before it is sent or after.
        """
        admitted = await self.admit(
            args,
            read_view=read_view,
            read_stored=read_stored,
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
        body = await read_stored(component_id)
        stored = body.get("stored_intent") if body is not None else None
        if body is None or not isinstance(stored, Mapping):
            # The platform answers a revise of a component it cannot read.
            return patch
        # Top-level members replace whole and `null` deletes, as the platform merges a revise.
        merged = merged_card(stored, patch)
        try:
            frame, timing = await self._admission_frame(merged)
        except _MissingAnchor:
            # A title-only edit keeps the stored drawing and its periods.
            if set(patch) != {"title"}:
                raise
            frame, timing = None, None
        if frame is None:
            await self._refuse_closed_window(merged, timing=timing)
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
        if await self._draws_other_series(frame, merged.get("select"), read_view=read_view):
            raise CardWithheld(
                harness_refusal(
                    code=HarnessCode.ROLLING_SELECT_NEEDS_NEW_FRAME, message=_NEW_FRAME_MESSAGE
                )
            )
        return merged

    @staticmethod
    async def _draws_other_series(
        frame: RollingFrame, select: Mapping[str, Any] | None, *, read_view: ReadView
    ) -> bool:
        """Whether a card with `select` draws other series than those the latest period of an
        `ops_` frame was taken over: `select` keeps other members of a column its populations
        bind, or fewer members than the frame holds of another. A `/v2` frame has no
        populations, since dfo-apis takes the latest year over every series."""
        if not frame.populations or not select:
            return False
        view = await read_view(frame.ref.model_dump()) or {}
        bound = frame.bound()
        kept = card_selection(select, view=view, bound=frozenset(bound))
        return any(set(members) != bound.get(column) for column, members in kept.items())
