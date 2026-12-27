"""The provider scope the user's words state, read by Search, for `propose_plan`'s admission.

Search's stated-scope reader (`common.apis.client.LiveApisClient.read_stated_scopes`)
reads a text's scope words with no model and no graph: the provider option it states, at
most one, whether it asks for a total, and every provider option it names.
`read_stated_scope` reads the turn's words (`harness.pipeline.surface.context.current_user_message`)
once a turn and holds the reading in session state (`STATED_SCOPE_STATE_KEY`). Studio starts the
read as the turn opens (`harness.graph.nodes.seed.seed_node`, `start_stated_scope_read`) and goes on
without waiting; the first read of the turn awaits it and takes its outcome
(`settle_stated_scope_read`), so every later read of the turn takes the held reading. The planner
declares the provider option each dataset requirement counts
(`harness.plan.model.requirements.DatasetRequirement.scope_options`), and admission compares the
declarations with what is held (`stated_scope_record`,
`harness.agents.planner.submit.alignment.bases.provider_records`), so a figure counted otherwise
than the user's words name reads so on the plan card.

The same reading names the calendar years the words name and whether they ask about
the future. They set the user's licence to read partly reported and projected years
(`harness.plan.terms.licence`), one record for the conversation (`LICENCE_STATE_KEY`, updated once
per read of the turn's words) that the planner's plans, admission and the orchestrator's
`fetch` all read (`turn_licence`). Studio keeps the record on the conversation between
turns (`harness.turn.conversation.state.ConversationState.licence`).

A read that fails holds no reading, so `propose_plan` admits a plan only on a reading it
holds. The read retries on its own (`_READ_ATTEMPTS`), and one that still fails is
recorded for the turn's words (`UNREAD_STATE_KEY`). A failure that can pass, such as a
5xx or a timeout, is read again by the next read of the turn, once, so a planner entry
opening after Search recovers is served. Every other outcome, and the second such
failure, is answered from the record without calling Search again. A failed read ends
the entry: on `STATED_SCOPE_UNAVAILABLE`, which asks the user to try again shortly,
where the failure can pass, and on
`STATED_SCOPE_UNREADABLE`, a fault in the system, where it cannot. An apis that serves
no stated-scope route (`StatedScopeNotServedError`), one deployed before the route or
rolled back past it, holds no reading of the turn's words, so admission compares
nothing, as for a turn with no words of the user's, such as a chip's or one outside
Studio. Only Search's capabilities document can say the route is not served, so a 404
from a wrong address ends the entry.

Two more slots hold for the turn: the pins Search refused to compile on a declared
option (`UNCOMPILED_STATE_KEY`), and the compiles moving a declared option beside a
calculation's axis that Search refused (`COMBINED_REFUSED_STATE_KEY`), which a later
proposal does not post again.
"""

from __future__ import annotations

import asyncio
import copy
import logging
import time
from collections.abc import Callable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Final, NamedTuple, Protocol

from common.apis.auth import apis_auth_provider
from common.apis.client import LiveApisClient
from common.apis.errors import LiveApisError
from common.apis.models import StatedScopeReading
from common.service.settings import readers

from harness.pipeline.results import Outcome, ProblemCode, problem
from harness.pipeline.surface.context import current_user_message
from harness.plan.model.text import MAX_NAMED_YEARS
from harness.plan.search.scope_choices import PROVIDER_AXIS
from harness.plan.state.slot import SessionState, Slot, tuple_of_list
from harness.plan.terms.licence import Licence
from harness.plan.terms.records import StrictModel

logger = logging.getLogger(__name__)

# The session-state slot holding the turn's words and Search's reading of each
# text read this turn (`StatedScopeRecord`).
STATED_SCOPE_STATE_KEY = "planner:stated_scope"
STATED_SCOPE_SLOT: Final[Slot[Mapping[str, Any] | None]] = Slot(STATED_SCOPE_STATE_KEY)

# The session-state slot holding the turn's words Search's reader did not read, with
# the refusal a read of them answers this turn (`None` for a route not served) and
# whether the next read calls Search again (`retry`, set after the first failure that
# can pass), as `{"words", "refusal", "retry"}`.
UNREAD_STATE_KEY = "planner:stated_scope_unread"
UNREAD_SLOT: Final[Slot[object, Mapping[str, Any] | None]] = Slot(UNREAD_STATE_KEY)

# The session-state slot holding each pin Search refused to compile on the provider
# option a requirement declares, with that option and Search's answer, as
# `[spec_id, option_id, cause]` (`stated_uncompiled`).
UNCOMPILED_STATE_KEY = "planner:stated_scope_uncompiled"
UNCOMPILED_SLOT: Final[Slot[tuple[Any, ...], Sequence[Any]]] = Slot(
    UNCOMPILED_STATE_KEY, load=tuple_of_list
)

# The session-state slot holding each compile moving a declared provider option and a
# calculation's axis together that Search refused for good this turn, as
# `[spec_id, option_ids, code, reason, unanswered]` (`combined_refused`).
COMBINED_REFUSED_STATE_KEY = "planner:stated_scope_combined_refusals"
COMBINED_REFUSED_SLOT: Final[Slot[tuple[Any, ...], Sequence[Any]]] = Slot(
    COMBINED_REFUSED_STATE_KEY, load=tuple_of_list
)

# The most characters of the turn's words one read sends. The route takes at most its
# `max_query_chars` per text (2,000 by default), so this must not exceed it. Studio
# bounds a message by the request's bytes only, so the words are cut here.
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
        """The provider and year parts of Search's `reading`."""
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
        """The one provider option the text states, `None` where it states none."""
        return self.provider[0] if len(self.provider) == 1 else None


class StatedScopeRecord(StrictModel):
    """The turn's words as read (`words`) and Search's reading of every text read
    this turn, by text."""

    words: str
    readings: dict[str, TextReading]


class StatedScopeNotServedError(Exception):
    """The apis read serves no stated-scope route, as one deployed before the route, or
    rolled back past it, does: it answered the route 404, and its Search capabilities
    document lists no live `stated_scope` door."""


class StatedScopeReader(Protocol):
    """Search's reader of the scope words of `texts`, one reading per text, in order.

    Raises `StatedScopeNotServedError` when the apis read serves no stated-scope route,
    and `LiveApisError` when Search does not answer otherwise."""

    async def __call__(self, texts: Sequence[str]) -> Sequence[TextReading]: ...


# The status an apis answers a path it does not route with. The route itself answers
# none: it reads any text it is given, and refuses a request outside its bounds 400.
_NOT_SERVED_STATUS = 404

# The door Search's capabilities document lists when the apis serves the route.
_STATED_SCOPE_DOOR = "stated_scope"

# How long the reader keeps the capabilities document's answer on whether the route
# is served. Short, so a process sees an apis release or rollback within a minute.
_DOORS_TTL_S = 60.0


class ApisStatedScopeReader:
    """`StatedScopeReader` over dfo-apis' route, through `LiveApisClient`.

    An internal 404 reaches the planner as a refusal. On a rollback route a 404
    reads as the route not served only when Search's capabilities
    document is read and lists no live `stated_scope` door, as an apis deployed before
    the route does. That answer is kept for `_DOORS_TTL_S` by `clock`. A 404 the document
    does not explain, such as a wrong or retired `DFO_APIS_URL` answers, and a document
    that cannot be read, raise the route's own `LiveApisError`. The reader logs a warning
    when it first finds the route not served, and again only after a read has succeeded
    since, so a process reading an apis without the route logs it once."""

    def __init__(
        self,
        client: LiveApisClient,
        *,
        first_party: bool = False,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._client = client
        self._first_party = first_party
        self._clock = clock
        self._served: bool | None = None
        self._served_expires = float("-inf")
        self._not_served_logged = False

    async def __call__(self, texts: Sequence[str]) -> Sequence[TextReading]:
        """Search's readings of `texts`, in order."""
        native = readers().native
        try:
            if native:
                readings = await self._client.read_stated_scopes(texts=texts)
            else:
                from common.apis.legacy.search import read_legacy_stated_scopes  # noqa: PLC0415 -- load the rollback reader on its own path

                readings = await read_legacy_stated_scopes(
                    self._client, texts=texts, first_party=self._first_party
                )
        except LiveApisError as exc:
            if native or exc.status != _NOT_SERVED_STATUS or await self._route_served():
                raise
            if not self._not_served_logged:
                self._not_served_logged = True
                logger.warning(
                    "stated scope not served: apis answered the route %s and lists no %s "
                    "door; plans are admitted with no stated scope until it serves one",
                    exc.status,
                    _STATED_SCOPE_DOOR,
                )
            raise StatedScopeNotServedError from exc
        self._not_served_logged = False
        return [TextReading.of(reading) for reading in readings]

    async def _route_served(self) -> bool:
        """Whether Search's capabilities document lists a live `stated_scope` door. A
        failure to read the document that can pass is raised, so the read ends on a
        retryable refusal; any other reads as served, so the route's 404 stands."""
        if self._clock() < self._served_expires and self._served is not None:
            return self._served
        from common.apis.legacy.search import read_legacy_search_doors  # noqa: PLC0415 -- capability discovery belongs to rollback

        try:
            doors = await read_legacy_search_doors(self._client)
        except LiveApisError as exc:
            logger.error(
                "stated scope route answered 404 and the search capabilities document "
                "could not be read: status=%s code=%s",
                exc.status,
                exc.code,
            )
            if exc.retryable:
                raise
            return True
        self._served = _STATED_SCOPE_DOOR in doors
        self._served_expires = self._clock() + _DOORS_TTL_S
        return self._served

    async def aclose(self) -> None:
        """Release the client's connection pool."""
        await self._client.aclose()


# How long one read of the route may take, per attempt, and how many attempts it
# makes. The route reads words with no model or graph call, so a slow answer is a
# fault, and the read runs inside a `propose_plan` call.
_READ_TIMEOUT_S = 10.0
_READ_ATTEMPTS = 2


def apis_stated_scope_reader(
    *,
    base_url: str,
    first_party_principal: str | None = None,
    first_party: bool = False,
) -> ApisStatedScopeReader:
    """The reader of dfo-apis at `base_url` (`DFO_APIS_URL`), with the Cloud Run ID
    token `common.apis.auth.apis_auth_provider` mints.

    Native and first-party rollback calls need the publish grant. A missing
    principal raises `LiveApisNotConfigured`."""
    return ApisStatedScopeReader(
        LiveApisClient(
            base_url=base_url,
            datasets_principal=first_party_principal,
            auth=apis_auth_provider(base_url=base_url),
            read_timeout_s=_READ_TIMEOUT_S,
            max_attempts=_READ_ATTEMPTS,
        ),
        first_party=first_party,
    )


def stated_scope_record(state: SessionState) -> StatedScopeRecord | None:
    """The turn's words and the readings held (`STATED_SCOPE_STATE_KEY`); `None` where
    no reading of the turn's words is held."""
    raw = STATED_SCOPE_SLOT.read(state)
    return StatedScopeRecord.model_validate(raw) if raw else None


# The session-state slot holding the user's licence to read partly reported and
# projected years (`LicenceRecord`), kept for the conversation.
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
    """The licence `LICENCE_STATE_KEY` holds; an empty one where none is held."""
    raw = LICENCE_SLOT.read(state)
    return LicenceRecord.model_validate(raw) if raw else LicenceRecord()


def turn_licence(state: SessionState) -> Licence:
    """The licence the current turn holds: the one the read of the turn's words
    sets (`_licence_read`), or the conversation's record (`LICENCE_STATE_KEY`)
    where they set none. It writes nothing. `read_stated_scope` updates the
    record once per read, so every reader of the turn gets the same licence.

    A turn with no words of the user's, as a chip's or a plan-card switch's, reads
    the record. A typed turn whose words hold no reading, because no reader is
    configured, the apis serves no stated-scope route, or the read failed, licenses
    nothing, and the record stays for later turns.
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
    """The calendar years the user's words name, as the licence the turn holds has them
    (`turn_licence`); `None` where they are unknown, since the turn's words hold no reading,
    or the turn has no words and the conversation holds no licence."""
    words = _turn_words(current_user_message.get())
    if words is None:
        known = bool(LICENCE_SLOT.read(state))
    else:
        record = stated_scope_record(state)
        known = record is not None and words in record.readings
    return frozenset(turn_licence(state).named) if known else None


def _licence_read(reading: TextReading) -> LicenceRecord | None:
    """The licence `reading`, the turn's words as Search read them, sets, or
    `None` where it sets none. A reading that names years or asks about the
    future sets one; past `MAX_NAMED_YEARS` years, the newest are kept. One
    naming neither carries the conversation's, as "and for Uganda?" does, so a
    turn whose words read "just show 2015 to 2020" withdraws an earlier
    projection ask."""
    if not (reading.named_years or reading.projection):
        return None
    named = tuple(sorted(set(reading.named_years))[-MAX_NAMED_YEARS:])
    return LicenceRecord(named_years=named, projection=reading.projection)


def _turn_words(words: str | None) -> str | None:
    """The turn's words as the reader takes them: the last `_MAX_TEXT_CHARS`
    characters, where a long message and its amendments run past them, as Search
    reads a message from its end; `None` for no words."""
    if words is None or not words.strip():
        return None
    return words[-_MAX_TEXT_CHARS:]


async def read_stated_scope(
    state: SessionState, reader: StatedScopeReader
) -> dict[str, object] | None:
    """Read the turn's words with `reader`, hold the reading
    (`STATED_SCOPE_STATE_KEY`) and update the conversation's licence from it
    (`LICENCE_STATE_KEY`, `_licence_read`).

    A turn with no words of the user's holds nothing, so admission compares nothing. An
    apis that serves no stated-scope route (`StatedScopeNotServedError`) holds no
    reading of them either. Returns `None` once the reading is held, or where none is.
    A read Search did not answer, after the reader's own retries, holds nothing new and
    returns the `STATED_SCOPE_UNAVAILABLE` refusal where the failure can pass
    (`LiveApisError.retryable`) and the `STATED_SCOPE_UNREADABLE` refusal where it
    cannot. Both end the entry. Anything else the reader raises, such as a reading
    outside its contract, propagates. A read that found no route or failed is recorded for
    the words (`UNREAD_STATE_KEY`), so a later call this turn answers the same and
    calls Search no more, except that the first failure that can pass is read again
    by the next call, once.

    A read the turn started as it opened (`start_stated_scope_read`) is awaited and its
    outcome taken first (`settle_stated_scope_read`), so this call reads Search only where
    that read left a first failure that can pass.
    """
    await settle_stated_scope_read(state)
    return await _read(state, reader)


async def _read(state: SessionState, reader: StatedScopeReader) -> dict[str, object] | None:
    """`read_stated_scope` with no pending read taken first."""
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
        # A route not served holds no reading and no retry changes it, so the
        # words license nothing and every later read of the turn answers the
        # same without calling Search.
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


# The session-state slots a read of the turn's words writes (`_read`).
_READ_KEYS = (STATED_SCOPE_STATE_KEY, UNREAD_STATE_KEY, LICENCE_STATE_KEY)


@dataclass(frozen=True)
class _PendingRead:
    """A read of `words` running as `task`, which returns the slots it wrote
    (`_READ_KEYS`)."""

    words: str
    task: asyncio.Task[dict[str, Any]]


# The read the turn started as it opened (`start_stated_scope_read`), for the
# turn's task and every task it starts.
_pending_read: ContextVar[_PendingRead | None] = ContextVar(
    "planner_stated_scope_pending_read", default=None
)


def start_stated_scope_read(state: SessionState, reader: StatedScopeReader) -> None:
    """Start the read of the turn's words with `reader` as a task, and return at once.

    The read runs on a copy of `state`'s read slots (`_READ_KEYS`). The first use of
    the turn's licence or reading awaits it and takes its outcome
    (`settle_stated_scope_read`, which `read_stated_scope` calls), so a turn that never
    needs either never waits on Search. A read that raises past `read_stated_scope`'s
    own handling is logged and records nothing, so the words license nothing. The task
    is cancelled when the task that started it ends, so a turn that ends, pauses or is
    cut leaves none running. A turn with no words of the user's records that at once,
    as `read_stated_scope` does, and starts nothing.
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
    """Await the read the turn started (`start_stated_scope_read`) and write what it
    recorded into `state`, where `state` holds no outcome for the turn's words yet.
    Nothing where no read of these words is pending, or it was cancelled. A caller
    cancelled while it waits leaves the read running for the next."""
    pending = _owed_read(state)
    if pending is None:
        return
    await asyncio.shield(pending.task)
    _take(state, pending)


def take_finished_stated_scope_read(state: SessionState) -> None:
    """Write what the read the turn started recorded into `state`, as
    `settle_stated_scope_read` does, where that read has finished; nothing,
    and no wait, where it runs still."""
    pending = _owed_read(state)
    if pending is not None and pending.task.done():
        _take(state, pending)


def _owed_read(state: SessionState) -> _PendingRead | None:
    """The pending read of the turn's words whose outcome `state` lacks; `None`
    where none is pending, it was cancelled, or `state` holds an outcome."""
    pending = _pending_read.get()
    words = _turn_words(current_user_message.get())
    if pending is None or pending.words != words or pending.task.cancelled():
        return None
    return None if _holds_outcome(state, pending.words) else pending


def _take(state: SessionState, pending: _PendingRead) -> None:
    """Write the slots `pending`, a finished read, wrote into `state`, unless
    `state` came to hold an outcome while it was awaited."""
    if _holds_outcome(state, pending.words):
        return
    for key, value in pending.task.result().items():
        state[key] = copy.deepcopy(value)


def _holds_outcome(state: SessionState, words: str) -> bool:
    """Whether `state` holds a reading of `words` or a failed read of them."""
    record = stated_scope_record(state)
    if record is not None and words in record.readings:
        return True
    unread = UNREAD_SLOT.read(state)
    return isinstance(unread, dict) and unread.get("words") == words


def _stated_scope_unreadable(*, status: int | None, code: str | None) -> dict[str, object]:
    """The `STATED_SCOPE_UNREADABLE` problem for a read Search refused in a way no retry
    changes, which refuses every proposal of the turn the same way. `detail` names the
    read and Search's answer for the logs."""
    return problem(
        ProblemCode.STATED_SCOPE_UNREADABLE,
        "Whose spending the user's words ask for cannot be read from Search, and proposing "
        "again fails the same way, so nothing was recorded.",
        outcome=Outcome.REFUSED,
        detail={"read": "stated_scope", "status": status, "code": code},
    )


def _stated_scope_unavailable(*, status: int | None, code: str | None) -> dict[str, object]:
    """The `STATED_SCOPE_UNAVAILABLE` problem for a read that failed in a way that can
    pass, after the reader's own retries. Its sentence asks the user to try again
    shortly. `detail` names the read and Search's answer for the logs."""
    return problem(
        ProblemCode.STATED_SCOPE_UNAVAILABLE,
        "Whose spending the user's words ask for could not be read from Search, which did "
        "not answer, so nothing was recorded.",
        outcome=Outcome.REFUSED,
        detail={"read": "stated_scope", "status": status, "code": code},
    )


def stated_compile_unreachable(*, spec_id: str, option_ids: Sequence[str]) -> dict[str, object]:
    """The `STATED_COMPILE_UNREACHABLE` problem for a compile of `spec_id` on
    `option_ids`, which carry a provider option its requirement declares, that cannot
    reach Search for good (`harness.agents.planner.reads.source_reads.compile_on_basis`). It is a
    fault of the system, no answer about the pin, so nothing is recorded against the option
    and the user is asked nothing. `detail` names the compile for the logs."""
    return problem(
        ProblemCode.STATED_COMPILE_UNREACHABLE,
        f"Search cannot be reached to compile {spec_id} on the option declared for it, and "
        "proposing again fails the same way, so nothing was recorded.",
        outcome=Outcome.REFUSED,
        detail={"compile": "stated_scope", "spec_id": spec_id, "option_ids": list(option_ids)},
    )


def stated_uncompiled(state: SessionState) -> dict[tuple[str, str], str]:
    """Search's answer refusing each pin it would not compile on a declared provider
    option, by pin and option (`UNCOMPILED_STATE_KEY`)."""
    return {
        (str(spec_id), str(option_id)): str(cause)
        for spec_id, option_id, cause in UNCOMPILED_SLOT.read(state)
    }


class CombinedRefusal(NamedTuple):
    """Search's refusal for good of a compile moving a declared provider option and a
    calculation's axis together: its code, the refusal's reason, and how many times
    Search did not answer the compile of the declared option alone since."""

    code: str
    reason: str
    unanswered: int = 0


def combined_refused(state: SessionState) -> dict[tuple[str, tuple[str, ...]], CombinedRefusal]:
    """Each compile of a pin on a declared provider option and a calculation's axis
    together that Search refused for good this turn, by pin and option ids
    (`COMBINED_REFUSED_STATE_KEY`)."""
    return {
        (str(spec_id), tuple(str(o) for o in option_ids)): CombinedRefusal(
            str(code), str(reason), int(unanswered)
        )
        for spec_id, option_ids, code, reason, unanswered in COMBINED_REFUSED_SLOT.read(state)
    }


def record_combined_refused(
    state: SessionState, *, spec_id: str, option_ids: Sequence[str], refusal: CombinedRefusal
) -> None:
    """Record that Search refused for good to compile `spec_id` on `option_ids`, so a
    later proposal compiles the declared option alone
    (`harness.agents.planner.reads.source_reads.compile_on_basis`)."""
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
    """Record that Search refused to compile `spec_id` on `option_id`, answering
    `cause`, so admission refuses the pin as one that cannot count the option
    (`harness.agents.planner.submit.alignment.bases.declared_claims`)."""
    held = {**stated_uncompiled(state), (spec_id, option_id): cause}
    UNCOMPILED_SLOT.write(
        state, [[pin, option, reason] for (pin, option), reason in sorted(held.items())]
    )
