"""The rules for a card on a frame whose period follows the latest data.

Its title must not name a year worked out from the latest data, since the card will move past it. A
year the plan fixed may be named. A period the platform resolves as it stores the card is judged
after the write. A relative period on a frame that does not roll is refused when the definition ends
at a stated year, since the card could never move.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from http import HTTPStatus
from typing import Any, Final

from common.apis.errors import ApisCallError, LiveApisError, LiveApisTransportError
from common.apis.frame_reference import OPS_ID, FrameTiming, read_frame_timing
from common.apis.identity_view import identity_window
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.record_lookup import record_lookup_client
from common.materialisation.stores.holder import StoreUnread, stored_version
from common.mcp.refusal import RETRY_MODE_BY_ACTION, RetryMode
from common.service.call_limit import current_call_deadline
from common.service.caller import STUDIO_SURFACE
from common.service.flight import FlightClosedError, SingleFlight
from common.service.lifecycle import LIFECYCLE
from data_mcp.upstream.holder import get_client as data_client
from dfo_frame_grammar.grammar import parse_time_period
from pydantic import ValidationError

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
    "RollingCards",
    "RollingFrame",
    "SavedFrameWithheld",
    "WindowUnread",
    "axis_window",
    "drawn_period_window",
    "holds_relative_period",
    "merged_card",
    "named_year",
    "resolved_basis",
    "title_refusal",
    "written_title_refusal",
]

logger = logging.getLogger(__name__)

# For the person or model that asked for the card.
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
_CLOSED_WINDOW_MESSAGE = (
    "This data is defined to end at {end_year}, so a period counted back from the latest "
    "data would never move on it. Fetch it again with scope window "
    '{{"kind": "range", "start_year": Y}} and no end_year, then draw the card on that frame.'
)
# A frame's window is fixed when it is fetched, so this only bounds what is kept.
WINDOW_KEPT_S: Final = 60.0
# Its caller stops waiting sooner.
WINDOW_READ_LIMIT_S: Final = 30.0
# A read that takes longer refuses `service_unavailable` to repeat, and goes on for the retry.
WINDOW_WAIT_S: Final = 2.0
WINDOW_RETRY_S: Final = 5.0
CALLER_WAIT_RETRY_S: Final = 5.0
# Least recently used out first. A rolling frame's entry has its whole recipe, up to 1,000,000
# bytes.
MAX_FRAMES_KEPT: Final = 128
_UNAVAILABLE = "service_unavailable"
_CLOSED = "the rolling cards are closed"
_FRAME_UNAVAILABLE = "frame_unavailable"
_INTEGRITY_FAILED = "frame_integrity_failed"

_YEAR = re.compile(r"\d{4}")
# The members of a revise patch that can move the periods a card resolves.
_PERIOD_MEMBERS: Final = frozenset({"select", "window", "change"})


def _relative(period: object) -> bool:
    return isinstance(period, Mapping)


def merged_card(stored: Mapping[str, Any], patch: Mapping[str, Any]) -> dict[str, Any]:
    """Top-level members replace whole and `null` deletes, as the platform merges a revise."""
    return {key: value for key, value in {**stored, **patch}.items() if value is not None}


@dataclass(frozen=True, kw_only=True)
class _Stated:
    """The window a dataset's definition states, `None` for none."""

    window: Mapping[str, Any] | None


def holds_relative_period(intent: Mapping[str, Any]) -> bool:
    """Reads both the sides of the `window` and the entries of `change.basis`."""
    periods: list[Any] = []
    window = intent.get("window")
    if isinstance(window, Mapping):
        periods += [window.get("start"), window.get("end")]
    change = intent.get("change")
    if isinstance(change, Mapping) and isinstance(change.get("basis"), list):
        periods += change["basis"]
    return any(_relative(period) for period in periods)


def title_refusal(title: object, periods: Iterable[object]) -> dict[str, Any] | None:
    """The refusal of a title that names a year of `periods`. Any other may be named: "Agenda 2030"."""
    year = named_year(title, periods)
    if year is None:
        return None
    refusal = harness_refusal(
        code=HarnessCode.TITLE_QUOTES_ROLLING_PERIOD, message=_TITLE_MESSAGE.format(period=year)
    )
    return {**refusal, "fix": {"period": year}}


def named_year(title: object, periods: Iterable[object]) -> str | None:
    """A year's digits have to stand alone: in "FY2024" and not in "12024"."""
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
    """`title_refusal` against the labels the platform resolved for the relative periods."""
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
    """The `change.basis` a stored revision drew, as labels."""
    component = envelope.get("component") if isinstance(envelope, Mapping) else None
    change = component.get("change") if isinstance(component, Mapping) else None
    basis = change.get("basis") if isinstance(change, Mapping) else None
    return basis if isinstance(basis, list) else None


@dataclass(frozen=True, kw_only=True)
class RollingFrame:
    ref: FrameRef
    periods: frozenset[str]


class CardWithheld(Exception):  # noqa: N818 -- a control-flow signal carrying a refusal
    """Refused before it is sent. `held_for_s` is how long to wait before sending it again."""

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
    """A card states a relative period on data whose definition ends at `end_year`."""

    def __init__(self, end_year: object) -> None:
        super().__init__(
            harness_refusal(
                code=HarnessCode.RELATIVE_PERIOD_ON_CLOSED_WINDOW,
                message=_CLOSED_WINDOW_MESSAGE.format(end_year=end_year),
            )
        )
        self.end_year = end_year


class WindowUnread(CardWithheld):
    """The window of a card's frame could not be read. `service_unavailable` may pass if repeated.
    The `message` is the log's, and each surface words the refusal.
    """

    def __init__(self, code: str, detail: str) -> None:
        retryable = code == _UNAVAILABLE
        mode = RetryMode.RETRY_AFTER_DELAY if retryable else RetryMode.CORRECT_AND_RETRY
        super().__init__(
            harness_refusal(code=code, message=detail, retry_mode=mode),
            held_for_s=WINDOW_RETRY_S if retryable else 0.0,
        )
        self.code = code
        logger.warning("a card stating a relative period was not checked (%s): %s", code, detail)


def _refused_frame() -> CardWithheld:
    return CardWithheld(
        harness_refusal(code=HarnessCode.ROLLING_REPLAY_REFUSED, message=_REFUSED_MESSAGE)
    )


def recipe_pending(cause: object) -> CardWithheld:
    """The refusal of a card whose frame could not be read in time to tell whether it rolls. The
    caller repeats the call.
    """
    logger.warning("whether %s rolls was not known in time", cause)
    refusal = harness_refusal(code=HarnessCode.ROLLING_REPLAY_PENDING, message=_PENDING_MESSAGE)
    return CardWithheld(refusal, held_for_s=CALLER_WAIT_RETRY_S)


@dataclass(frozen=True, kw_only=True)
class AdmittedWrite:
    """`stored_card` is given when the title still has to pass `written_title_refusal`."""

    args: dict[str, Any]
    stored_card: dict[str, Any] | None = None


@dataclass(frozen=True, kw_only=True)
class DrawnPeriods:
    """What the platform drew of a stored card that its title is held to."""

    component_id: object
    title: object
    window: Mapping[str, Any] | None
    basis: Sequence[object] | None


def axis_window(component: Mapping[str, Any]) -> Mapping[str, Any]:
    """The platform states no window for a bar chart of entities."""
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
    """The window a stored card draws: the `platform`'s, else its axis's. Studio's summary and
    `/mcp`'s title check both read it here, so they agree on a bar's period.
    """
    window = platform or (axis_window(component) if component else {})
    if window.get("start") and window.get("end"):
        return {"start": str(window["start"]), "end": str(window["end"])}
    return None


# A frame's view, or a component's head revision with its `resolved_payload`; `None` when
# unreadable.
ReadStored = Callable[[str], Awaitable[Mapping[str, Any] | None]]

_FrameKey = tuple[str, str]


def _refuse_title(title: object, frame: RollingFrame) -> None:
    if (refusal := title_refusal(title, frame.periods)) is not None:
        raise CardWithheld(refusal)


def _resolved_later(card: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """`card`, when it states a relative period the platform resolves as it stores it."""
    return dict(card) if card is not None and holds_relative_period(card) else None


# A token that expired in flight earns this, and the next call mends it.
_UNAUTHENTICATED = 401
_SERVER_ERROR = 500


# A generic 404 cannot distinguish an absent dataset from an unavailable route.
_DATASET_UNHELD = frozenset(
    {
        (HTTPStatus.NOT_FOUND, "dataset_unknown"),
        (HTTPStatus.GONE, "dataset_not_carried_over"),
    }
)


_SAVED_FRAME_REFUSALS = {
    "version_unknown": HTTPStatus.NOT_FOUND,
    "identity_quarantined": HTTPStatus.CONFLICT,
    "version_expired": HTTPStatus.GONE,
    "version_replaced": HTTPStatus.GONE,
    "version_withdrawn": HTTPStatus.GONE,
}
_SAVED_FRAME_MESSAGES = {
    "version_unknown": "The saved frame could not be verified. Pass a frame from another data read.",
    "identity_quarantined": "The saved frame's dataset cannot be used. Choose another source.",
    "version_expired": "The saved frame has expired. Fetch the data again to obtain a new frame.",
    "version_replaced": "The saved frame was replaced. Fetch the corrected data and pass its frame.",
    "version_withdrawn": "The data behind the saved frame was withdrawn. Choose another source.",
}


def _unread_code(exc: ApisCallError, what: str) -> str:
    """`service_unavailable` for a read a repeat may mend, as `record_lookup` classes it."""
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


_ReadExact = Callable[[FrameRef], Awaitable[Mapping[str, Any] | None]]


async def _stored_dataset_window(
    dataset_id: str, *, require_mapping: bool = False, read_exact: _ReadExact | None = None
) -> _Stated | str | None:
    """The window of the definition dfo-apis stores, or the code of a failed read. A derived dataset
    has the window of its one input, and none over several.
    """
    client = record_lookup_client()
    if client is None:
        return _UNAVAILABLE if require_mapping else None
    try:
        definition = await client.read_dataset_definition(dataset_id=dataset_id)
    except LiveApisError as exc:
        if not require_mapping and (exc.status, exc.code) in _DATASET_UNHELD:
            logger.warning("dfo-apis holds no dataset %s: %s", dataset_id, exc.code)
            return None
        return _unread_code(exc, f"the dataset {dataset_id}")
    if not definition.get("steps"):
        return _Stated(window=identity_window(definition))
    return await _derived_dataset_window(definition.get("inputs"), read_exact=read_exact)


async def _derived_dataset_window(
    sources: object, *, read_exact: _ReadExact | None
) -> _Stated | str | None:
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
    if version is not None and read_exact is not None:
        return _Stated(window=await read_exact(FrameRef(spec_id=dataset, content_version=version)))
    return await _stored_dataset_window(dataset, read_exact=read_exact)


def _window_source(source: object) -> tuple[str, str | None] | None:
    if isinstance(source, str) and (_BARE_SPEC_ID.fullmatch(source) or OPS_ID.fullmatch(source)):
        return source, None
    if isinstance(source, Mapping) and source.keys() == {"dataset", "version"}:
        frame = _drawn_frame({"spec_id": source["dataset"], "content_version": source["version"]})
        if isinstance(frame, FrameRef):
            return frame.spec_id, frame.content_version
    return None


async def _timing(frame: FrameRef, *, wait_s: float) -> FrameTiming:
    """Certify the pair and its timing, without keeping the result across calls."""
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


# An id with no version, whose newest version the platform draws.
_BARE_SPEC_ID = re.compile(r"^spec_[0-9a-f]{32}$")


def _drawn_frame(
    ref: Mapping[str, Any], *, allow_bare_alias: bool = False
) -> FrameRef | str | None:
    """The frame a card on `ref` draws, `None` where a key fails its pattern. Only the keys
    presentation-mcp reads are read. A bare `ops_` id must be mapped before its window can be
    used.
    """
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


async def _exact_window(frame: FrameRef) -> Mapping[str, Any] | None:
    return (await _timing(frame, wait_s=WINDOW_WAIT_S)).window


async def _bare_window(
    spec_id: str, *, read_exact: _ReadExact | None = None
) -> Mapping[str, Any] | None:
    """The window of a dataset named with no version. With none stored, a bare `spec_` id is written
    as asked, and a calculation alias raises `WindowUnread`.
    """
    alias = OPS_ID.fullmatch(spec_id) is not None
    stated = await _stored_dataset_window(spec_id, require_mapping=alias, read_exact=read_exact)
    if stated is None and alias:
        raise WindowUnread(_FRAME_UNAVAILABLE, f"the window of {spec_id} could not be read")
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


class RollingCards:
    """The rolling-card rules for every write of one process.

    Window reads are shared and shielded, so a caller that goes away leaves one to those still
    waiting. The shared work names no conversation, since others may join it.
    """

    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.monotonic,
        surface: str = STUDIO_SURFACE,
    ) -> None:
        """`surface` is the delivery surface the reads name."""
        self._surface = surface
        self._clock = clock
        # With when each stops serving calls, and the reads in flight.
        self._windows: OrderedDict[_FrameKey, tuple[float, Mapping[str, Any] | None]] = (
            OrderedDict()
        )
        self._window_flights: SingleFlight[_FrameKey, Mapping[str, Any] | None] = SingleFlight(
            on_failure=None
        )

    async def frame(self, ref: Mapping[str, Any]) -> RollingFrame | None:
        """The rolling frame under `ref`, or `None` for one that cannot roll. Raises `CardWithheld`:
        `rolling_replay_pending` when a repeat may succeed, and `rolling_replay_refused` for a
        recipe that rolls with no anchor or cannot be read.
        """
        frame = _drawn_frame(ref)
        if not isinstance(frame, FrameRef):
            # No store has a frame under another form, and the platform picks the version of a bare
            # dataset.
            return None
        timing = await _timing(frame, wait_s=WINDOW_READ_LIMIT_S)
        return _rolling_frame(frame, timing)

    async def kept_window(
        self,
        frame: Mapping[str, Any],
        read: Callable[[], Awaitable[Mapping[str, Any] | None]],
    ) -> Mapping[str, Any] | None:
        """The window `read` gives, joined with a read in flight and kept for `WINDOW_KEPT_S`,
        `None` included. A failed or timed-out read is not kept and raises. Raises `WindowUnread`
        once the process is shutting down.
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

    async def window(self, ref: Mapping[str, Any]) -> Mapping[str, Any] | None:
        """The window `ref` was fetched with. `None` for a frame resting on several retrievals,
        whose card is written as asked. Raises `WindowUnread` when it cannot be read within
        `WINDOW_WAIT_S`.
        """
        drawn = _drawn_frame(ref, allow_bare_alias=True)
        if drawn is None:
            return None
        if isinstance(drawn, FrameRef):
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
        try:
            async with asyncio.timeout(WINDOW_WAIT_S):
                if OPS_ID.fullmatch(drawn):
                    if not LIFECYCLE.admitting:
                        raise WindowUnread(_UNAVAILABLE, _CLOSED)
                    return await _bare_window(drawn, read_exact=_exact_window)
                return await self.kept_window(
                    {"spec_id": drawn}, lambda: _bare_window(drawn, read_exact=_exact_window)
                )
        except TimeoutError as exc:
            raise WindowUnread(
                _UNAVAILABLE, f"the window of {dict(ref)} was not read within {WINDOW_WAIT_S:g}s"
            ) from exc

    async def _admission_frame(
        self, card: Mapping[str, Any]
    ) -> tuple[RollingFrame | None, FrameTiming | None]:
        """Read an exact pair once and keep its window for this admission only."""
        ref = card.get("frame_ref")
        if not isinstance(ref, Mapping):
            return None, None
        drawn = _drawn_frame(ref)
        if isinstance(drawn, FrameRef):
            wait_s = WINDOW_WAIT_S if holds_relative_period(card) else WINDOW_READ_LIMIT_S
            timing = await _timing(drawn, wait_s=wait_s)
            return _rolling_frame(drawn, timing), timing
        return await self.frame(ref), None

    async def _refuse_closed_window(
        self, card: Mapping[str, Any], *, timing: FrameTiming | None
    ) -> None:
        """Raises `ClosedWindow` for a relative period on data that ends at a stated year, and
        `WindowUnread` when the window is unknown.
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
        read_stored: ReadStored,
    ) -> AdmittedWrite:
        """The arguments to send. Raises `CardWithheld` when a rule refuses the write."""
        intent = args.get("intent")
        if not isinstance(intent, Mapping):
            return AdmittedWrite(args=dict(args))
        component_id = args.get("component_id")
        if component_id is not None:
            card = await self._check_revise(
                str(component_id),
                intent,
                read_stored=read_stored,
            )
            return AdmittedWrite(args=dict(args), stored_card=_resolved_later(card))
        frame, timing = await self._admission_frame(intent)
        if frame is None:
            await self._refuse_closed_window(intent, timing=timing)
            return AdmittedWrite(args=dict(args), stored_card=_resolved_later(intent))
        _refuse_title(intent.get("title"), frame)
        return AdmittedWrite(args=dict(args), stored_card=_resolved_later(intent))

    async def written[T](
        self,
        args: Mapping[str, Any],
        *,
        read_stored: ReadStored,
        send: Callable[[AdmittedWrite], Awaitable[T]],
        drawn: Callable[[T], DrawnPeriods | None],
        log: logging.Logger = logger,
    ) -> T:
        """Write the card of `args` under the rules, and return what `send` answered. `drawn` gives
        the periods the stored card was drawn on. Raises `CardWithheld` before the write or after
        it, and then the card stays stored as a revision no canvas shows.
        """
        admitted = await self.admit(
            args,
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
        read_stored: ReadStored,
    ) -> Mapping[str, Any] | None:
        """`None` for a patch that can break no rule. Raises `CardWithheld`."""
        moves_periods = not _PERIOD_MEMBERS.isdisjoint(patch)
        names_digits = _YEAR.search(str(patch.get("title") or "")) is not None
        if not (moves_periods or names_digits):
            return None
        body = await read_stored(component_id)
        stored = body.get("stored_intent") if body is not None else None
        if body is None or not isinstance(stored, Mapping):
            # The platform answers a revise of a component it cannot read.
            return patch
        merged = merged_card(stored, patch)
        frame, timing = await self._admission_frame(merged)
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
        return merged
