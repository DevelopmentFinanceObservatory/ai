"""The provider scope and the years the user's words state, read by Search.

The turn's words are read once, and every later read of the turn takes the held reading.
`propose_plan` admits a plan only on a reading it has. A read that fails ends the entry, and is read
again by the next read of the turn, once, only where the failure can pass. Every other outcome is
answered from the record without calling Search.

The years set the user's licence to read partly reported and projected years, one record for the
conversation. A turn with no words of the user's, such as a chip's, has no reading, so admission
compares nothing.
"""

from __future__ import annotations

import asyncio
import copy
import logging
from collections.abc import Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Final, NamedTuple, Protocol

from common.apis.auth import apis_auth_provider
from common.apis.client import LiveApisClient
from common.apis.errors import LiveApisError
from common.apis.models import StatedScopeReading

from harness.pipeline.results import Outcome, ProblemCode, problem
from harness.pipeline.surface.context import current_user_message
from harness.plan.model.text import MAX_NAMED_YEARS
from harness.plan.search.scope_choices import PROVIDER_AXIS
from harness.plan.state.slot import SessionState, Slot, tuple_of_list
from harness.plan.terms.licence import Licence
from harness.plan.terms.records import StrictModel

logger = logging.getLogger(__name__)

STATED_SCOPE_STATE_KEY = "planner:stated_scope"
STATED_SCOPE_SLOT: Final[Slot[Mapping[str, Any] | None]] = Slot(STATED_SCOPE_STATE_KEY)

# The words Search's reader did not read, the refusal a read of them answers this turn, and whether
# the next read calls Search again (`retry`).
UNREAD_STATE_KEY = "planner:stated_scope_unread"
UNREAD_SLOT: Final[Slot[object, Mapping[str, Any] | None]] = Slot(UNREAD_STATE_KEY)

UNCOMPILED_STATE_KEY = "planner:stated_scope_uncompiled"
UNCOMPILED_SLOT: Final[Slot[tuple[Any, ...], Sequence[Any]]] = Slot(
    UNCOMPILED_STATE_KEY, load=tuple_of_list
)

# Each compile moving a declared provider option and a calculation's axis together that Search
# refused for good, as `[spec_id, option_ids, code, reason, unanswered]`, so a later proposal does
# not post it again.
COMBINED_REFUSED_STATE_KEY = "planner:stated_scope_combined_refusals"
COMBINED_REFUSED_SLOT: Final[Slot[tuple[Any, ...], Sequence[Any]]] = Slot(
    COMBINED_REFUSED_STATE_KEY, load=tuple_of_list
)

# This must not exceed the route's `max_query_chars` per text (2,000 by default). Studio bounds a
# message by the request's bytes only, so the words are cut here.
_MAX_TEXT_CHARS = 2000


class StatedOption(StrictModel):
    """A provider option a text states, with the words it was read from.

    `sums_providers` says the words sum the bilateral and multilateral lines naming no
    imputed share ("bilateral plus multilateral"), which a dataset reads as its own
    summing option (`StatedScopeReading.sums_providers`)."""

    option_id: str
    words: str
    sums_providers: bool = False


class TextReading(StrictModel):
    """What one text states of whose spending it counts (`StatedScopeReading`).

    `provider` is the provider option it states, at most one. `total` says it asks
    for a total, and `mentions` are the provider options it names, both options of
    a text naming two, which states neither, included. `named_years` are the
    calendar years it names, ascending, and `projection` says it asks about the
    future or about projections.
    """

    provider: tuple[StatedOption, ...] = ()
    total: bool = False
    mentions: tuple[str, ...] = ()
    named_years: tuple[int, ...] = ()
    projection: bool = False

    @classmethod
    def of(cls, reading: StatedScopeReading) -> TextReading:
        return cls(
            provider=tuple(
                StatedOption(
                    option_id=entry.option_id,
                    words=entry.words,
                    sums_providers=reading.sums_providers,
                )
                for entry in reading.entries
                if entry.axis == PROVIDER_AXIS
            ),
            total=reading.total,
            mentions=reading.mentions,
            named_years=reading.named_years,
            projection=reading.projection,
        )

    @property
    def stated(self) -> StatedOption | None:
        return self.provider[0] if len(self.provider) == 1 else None


class StatedScopeRecord(StrictModel):
    """The turn's words as read (`words`) and Search's reading of every text read
    this turn, by text."""

    words: str
    readings: dict[str, TextReading]


class StatedScopeNotServedError(Exception):
    """No reading of the words is to be had, so the entry goes on without one. Only an evaluation's
    reader raises it; a missing route is a `LiveApisError`.
    """


class StatedScopeReader(Protocol):
    """Search's reader of scope words, one reading per text, in order.

    Raises `LiveApisError` when Search does not answer, and `StatedScopeNotServedError` where a
    replay has no reading.
    """

    async def __call__(self, texts: Sequence[str]) -> Sequence[TextReading]: ...


class ApisStatedScopeReader:
    def __init__(self, client: LiveApisClient) -> None:
        self._client = client

    async def __call__(self, texts: Sequence[str]) -> Sequence[TextReading]:
        readings = await self._client.read_stated_scopes(texts=texts)
        return [TextReading.of(reading) for reading in readings]

    async def aclose(self) -> None:
        await self._client.aclose()


# The route reads words with no model or graph call, so a slow answer is a fault, and the read runs
# inside a `propose_plan` call.
_READ_TIMEOUT_S = 10.0
_READ_ATTEMPTS = 2


def apis_stated_scope_reader(
    *,
    base_url: str,
    first_party_principal: str | None = None,
) -> ApisStatedScopeReader:
    """Each call needs the publish grant, so one with neither the principal nor a token raises
    `LiveApisNotConfigured`.
    """
    return ApisStatedScopeReader(
        LiveApisClient(
            base_url=base_url,
            datasets_principal=first_party_principal,
            auth=apis_auth_provider(base_url=base_url),
            read_timeout_s=_READ_TIMEOUT_S,
            max_attempts=_READ_ATTEMPTS,
        )
    )


def stated_scope_record(state: SessionState) -> StatedScopeRecord | None:
    raw = STATED_SCOPE_SLOT.read(state)
    return StatedScopeRecord.model_validate(raw) if raw else None


# Kept for the conversation, unlike the slots above, which are the turn's.
LICENCE_STATE_KEY = "planner:licence"
LICENCE_SLOT: Final[Slot[Mapping[str, Any] | None]] = Slot(LICENCE_STATE_KEY)


class LicenceRecord(StrictModel):
    """The licence the conversation holds: the calendar years the user's words name,
    ascending, and whether they ask about the future."""

    named_years: tuple[int, ...] = ()
    projection: bool = False

    @property
    def licence(self) -> Licence:
        return Licence(named=self.named_years, projection=self.projection)


def licence_record(state: SessionState) -> LicenceRecord:
    raw = LICENCE_SLOT.read(state)
    return LicenceRecord.model_validate(raw) if raw else LicenceRecord()


def turn_licence(state: SessionState) -> Licence:
    """The licence of the current turn: the one its words set, or the conversation's record where
    they set none.

    A typed turn whose words have no reading, because no reader is configured or the read failed,
    licenses nothing, and the record stays for later turns.
    """
    words = _turn_words(current_user_message.get())
    if words is None:
        return licence_record(state).licence
    record = stated_scope_record(state)
    reading = record.readings.get(words) if record is not None else None
    if reading is None:
        return Licence()
    read = _licence_read(reading)
    return read.licence if read is not None else licence_record(state).licence


def years_named(state: SessionState) -> frozenset[int] | None:
    """The calendar years the user's words name. `None` where they are unknown: the turn's words
    have no reading, or the turn has no words and the conversation no licence.
    """
    words = _turn_words(current_user_message.get())
    if words is None:
        known = bool(LICENCE_SLOT.read(state))
    else:
        record = stated_scope_record(state)
        known = record is not None and words in record.readings
    return frozenset(turn_licence(state).named) if known else None


def _licence_read(reading: TextReading) -> LicenceRecord | None:
    """The licence `reading` sets, with the newest `MAX_NAMED_YEARS` years. One naming no year and
    asking nothing about the future sets none, so "and for Uganda?" keeps the conversation's,
    while "just show 2015 to 2020" withdraws an earlier projection ask.
    """
    if not (reading.named_years or reading.projection):
        return None
    named = tuple(sorted(set(reading.named_years))[-MAX_NAMED_YEARS:])
    return LicenceRecord(named_years=named, projection=reading.projection)


def _turn_words(words: str | None) -> str | None:
    """The last `_MAX_TEXT_CHARS` characters of the turn's words, since Search reads a message from
    its end.
    """
    if words is None or not words.strip():
        return None
    return words[-_MAX_TEXT_CHARS:]


async def read_stated_scope(
    state: SessionState, reader: StatedScopeReader
) -> dict[str, object] | None:
    """Read the turn's words, record the reading and update the conversation's licence from it.

    Returns a refusal where Search did not answer, and `None` otherwise. A failed read is recorded,
    so a later call this turn answers the same without calling Search, except that the first failure
    that can pass is read again, once. Anything else the reader raises, such as a reading outside
    its contract, propagates.
    """
    await settle_stated_scope_read(state)
    return await _read(state, reader)


async def _read(state: SessionState, reader: StatedScopeReader) -> dict[str, object] | None:
    words = _turn_words(current_user_message.get())
    if words is None:
        STATED_SCOPE_SLOT.write(state, None)
        return None
    held = stated_scope_record(state)
    if held is not None and words in held.readings:
        return None
    unread = UNREAD_SLOT.read(state)
    held_unread = unread if isinstance(unread, dict) and unread.get("words") == words else None
    if held_unread is not None and not held_unread.get("retry"):
        return held_unread.get("refusal")
    try:
        (reading,) = await reader([words])
    except LiveApisError as exc:
        logger.warning(
            "stated scope not read: status=%s code=%s retryable=%s",
            exc.status,
            exc.code,
            exc.retryable,
        )
        refusal = (
            _stated_scope_unavailable(status=exc.status, code=exc.code)
            if exc.retryable
            else _stated_scope_unreadable(status=exc.status, code=exc.code)
        )
        UNREAD_SLOT.write(
            state,
            {
                "words": words,
                "refusal": refusal,
                "retry": exc.retryable and held_unread is None,
            },
        )
        return refusal
    except StatedScopeNotServedError:
        # A replay with no reading has none on a retry either, so every later read of the turn
        # answers the same.
        STATED_SCOPE_SLOT.write(state, None)
        UNREAD_SLOT.write(state, {"words": words, "refusal": None, "retry": False})
        return None
    readings = {**(held.readings if held is not None else {}), words: reading}
    STATED_SCOPE_SLOT.write(
        state, StatedScopeRecord(words=words, readings=readings).model_dump(mode="json")
    )
    if (read := _licence_read(reading)) is not None:
        LICENCE_SLOT.write(state, read.model_dump(mode="json"))
    return None


_READ_KEYS = (STATED_SCOPE_STATE_KEY, UNREAD_STATE_KEY, LICENCE_STATE_KEY)


@dataclass(frozen=True)
class _PendingRead:
    words: str
    task: asyncio.Task[dict[str, Any]]


# The read the turn started as it opened, seen by every task the turn's task starts.
_pending_read: ContextVar[_PendingRead | None] = ContextVar(
    "planner_stated_scope_pending_read", default=None
)


def start_stated_scope_read(state: SessionState, reader: StatedScopeReader) -> None:
    """Start the read of the turn's words as a task, so a turn that never needs it never waits on
    Search.

    The read runs on a copy of `state`'s read slots. One that raises is logged and records nothing,
    so the words license nothing. The task is cancelled when the task that started it ends, so a
    turn that pauses or is cut leaves none running.
    """
    words = _turn_words(current_user_message.get())
    if words is None:
        STATED_SCOPE_SLOT.write(state, None)
        return
    absent = object()
    scratch = {
        key: copy.deepcopy(value)
        for key in _READ_KEYS
        if (value := state.get(key, absent)) is not absent
    }

    async def run() -> dict[str, Any]:
        try:
            await _read(scratch, reader)
        except Exception:
            logger.exception("stated scope not read as the turn opened")
            return {}
        return scratch

    previous = _pending_read.get()
    if previous is not None:
        previous.task.cancel()
    task = asyncio.create_task(run(), name="stated scope read")
    owner = asyncio.current_task()
    if owner is not None:
        owner.add_done_callback(lambda _: task.cancel())
    _pending_read.set(_PendingRead(words=words, task=task))


async def settle_stated_scope_read(state: SessionState) -> None:
    """Await the read the turn started and write what it recorded into `state`, unless `state` has
    an outcome for the turn's words. A caller cancelled while it waits leaves the read running
    for the next.
    """
    pending = _owed_read(state)
    if pending is None:
        return
    await asyncio.shield(pending.task)
    _take(state, pending)


def take_finished_stated_scope_read(state: SessionState) -> None:
    pending = _owed_read(state)
    if pending is not None and pending.task.done():
        _take(state, pending)


def _owed_read(state: SessionState) -> _PendingRead | None:
    pending = _pending_read.get()
    words = _turn_words(current_user_message.get())
    if pending is None or pending.words != words or pending.task.cancelled():
        return None
    return None if _holds_outcome(state, pending.words) else pending


def _take(state: SessionState, pending: _PendingRead) -> None:
    if _holds_outcome(state, pending.words):
        return
    for key, value in pending.task.result().items():
        state[key] = copy.deepcopy(value)


def _holds_outcome(state: SessionState, words: str) -> bool:
    record = stated_scope_record(state)
    if record is not None and words in record.readings:
        return True
    unread = UNREAD_SLOT.read(state)
    return isinstance(unread, dict) and unread.get("words") == words


def _stated_scope_unreadable(*, status: int | None, code: str | None) -> dict[str, object]:
    return problem(
        ProblemCode.STATED_SCOPE_UNREADABLE,
        "Whose spending the user's words ask for cannot be read from Search, and proposing "
        "again fails the same way, so nothing was recorded.",
        outcome=Outcome.REFUSED,
        detail={"read": "stated_scope", "status": status, "code": code},
    )


def _stated_scope_unavailable(*, status: int | None, code: str | None) -> dict[str, object]:
    return problem(
        ProblemCode.STATED_SCOPE_UNAVAILABLE,
        "Whose spending the user's words ask for could not be read from Search, which did "
        "not answer, so nothing was recorded.",
        outcome=Outcome.REFUSED,
        detail={"read": "stated_scope", "status": status, "code": code},
    )


def stated_compile_unreachable(*, spec_id: str, option_ids: Sequence[str]) -> dict[str, object]:
    """The problem for a compile that cannot reach Search for good. It is a fault of the system and
    no answer about the pin, so nothing is recorded against the option and the user is asked
    nothing.
    """
    return problem(
        ProblemCode.STATED_COMPILE_UNREACHABLE,
        f"Search cannot be reached to compile {spec_id} on the option declared for it, and "
        "proposing again fails the same way, so nothing was recorded.",
        outcome=Outcome.REFUSED,
        detail={"compile": "stated_scope", "spec_id": spec_id, "option_ids": list(option_ids)},
    )


def stated_uncompiled(state: SessionState) -> dict[tuple[str, str], str]:
    return {
        (str(spec_id), str(option_id)): str(cause)
        for spec_id, option_id, cause in UNCOMPILED_SLOT.read(state)
    }


class CombinedRefusal(NamedTuple):
    """Search's refusal for good of a compile moving a declared provider option and a calculation's
    axis together. `unanswered` counts the times Search has since not answered the compile of the
    declared option alone.
    """

    code: str
    reason: str
    unanswered: int = 0


def combined_refused(state: SessionState) -> dict[tuple[str, tuple[str, ...]], CombinedRefusal]:
    return {
        (str(spec_id), tuple(str(o) for o in option_ids)): CombinedRefusal(
            str(code), str(reason), int(unanswered)
        )
        for spec_id, option_ids, code, reason, unanswered in COMBINED_REFUSED_SLOT.read(state)
    }


def record_combined_refused(
    state: SessionState, *, spec_id: str, option_ids: Sequence[str], refusal: CombinedRefusal
) -> None:
    held = {**combined_refused(state), (spec_id, tuple(option_ids)): refusal}
    COMBINED_REFUSED_SLOT.write(
        state,
        [
            [pin, list(options), *held_refusal]
            for (pin, options), held_refusal in sorted(held.items())
        ],
    )


def record_stated_uncompiled(
    state: SessionState, *, spec_id: str, option_id: str, cause: str
) -> None:
    held = {**stated_uncompiled(state), (spec_id, option_id): cause}
    UNCOMPILED_SLOT.write(
        state, [[pin, option, reason] for (pin, option), reason in sorted(held.items())]
    )
