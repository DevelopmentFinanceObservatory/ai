"""`POST /api/studio/refresh`: a card drawn on a derived frame, on current data.

The website calls this server to server for one card of a live share. The
request names a stored component revision, `{"component_id", "revision"}`, and
carries `Authorization: Bearer <LIVE_REFRESH_PRINCIPAL>`
(`harness.studio.auth.live_refresh_admits`). No conversation, model, or session is
involved, and nothing about a refresh is kept between requests beyond the frames
in the materialisation store and the map of runs in flight.

One refresh (`LiveRefresh._refresh`):

1. Reads the component revision from apis and takes its stored intent's
   frame. A dataset (`spec_`) frame is refused. The website refreshes those
   against apis itself.
2. Reads the frame's recipe from apis.
3. Asks apis' frame refresh about each root's dataset pair, at most
   `MAX_CONCURRENT_ROOT_CHECKS` at once. A root still building answers `pending`.
   Otherwise a root whose mint record says its replay mints party kinds is named
   under the stamp the versions route lists on the root's current version
   (`_listed_stamp`), which is the stamp of the replay's kind file and of the mint
   record the replay keeps. The route is read once per dataset in a refresh
   (`LiveRefresh._listed_stamps`). The card is `current` when every root's dataset
   pair stands and each root's identity (`dfo_analysis_engine.spec.recipe.root_identity`: the pair,
   and the stamp a kind root is named under) is the one its mint record holds. A
   replay mints each root with its recorded options, so a root recorded without
   kinds mints none.
4. Computes the replay key of the recipe on the roots' current identities and the
   execution identity apis' capabilities document names for its analysis runner
   (`dfo_analysis_engine.spec.recipe.replay_key`,
   `harness.cards.rolling.recipe_replay.runner_execution_identity`) and asks apis for the frame
   stored under it. An apis that names no identity gets no lookup, and the card is replayed. A hit
   is rendered without replaying, so a card replays once for each change of a root's pair or stamp:
   the runner stores the replay under the key the next refresh looks up.
5. Otherwise replays the recipe (`harness.cards.rolling.recipe_replay.replay_recipe`), which
   mints the roots and runs the verbs on dfo-apis' analysis runner, which stores
   the frame with its recipe.
   The replay serves the website, where the share is viewed, so its dfo-apis
   calls name the `website` surface with no caller: each run is shared work
   (`common.service.caller.shared_work_context`), joined by every request for the card.
6. Has apis render the stored revision on the frame, and answers the render
   as apis gave it.

Time. A refresh starts a deadline of `Settings.live_refresh_deadline_s`. The
replayer starts no mint or verb after it. A step in flight is not cut
by the deadline, so the whole run is cancelled `HARD_STOP_GRACE_S` later and
answers `pending`. The runner holds the steps that finished and answers them
again from what it stored.

Load. Refreshes draw on a token bucket and an in-flight cap of their own, apart
from the combined MCP server's. A request over either answers `pending`. Requests for one `(component_id, revision)`
share one run in this process, and the cap counts runs: a run holds its slot
until it ends, even after every request waiting on it has gone, and a request
that joins a run takes none.

Traces. A run belongs to no one request, so it records on none of their traces. It
opens a span of its own, `RUN_SPAN`, the root of a trace that holds the run's calls,
and names the trace of the request that started it. Each request that gets the run's
answer, the one that started it or one that joined it, names the run's trace on its
own (`RUN_TRACE_SPAN`).

`REFRESH_CODES` lists every refusal this route answers, with its HTTP status and
whether repeating the request can succeed.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from collections.abc import Awaitable, Callable, Coroutine, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

from common.apis import models
from common.apis.auth import apis_auth_provider
from common.apis.client import LiveApisClient, component_render
from common.apis.components import COMPONENT_ID, COMPONENT_ID_RE, COMPONENT_PATH
from common.apis.errors import LiveApisError, LiveApisNotConfigured, LiveApisTransportError
from common.apis.models import DatasetVersion, FramePair, RefreshResult
from common.apis.recipe import recipe_migration
from common.materialisation.frame_name import requests_kinds
from common.materialisation.records.mint_record import MintRecord, read_mint_record
from common.materialisation.stores.holder import get_store
from common.service.call_limit import CallDeadline
from common.service.caller import (
    VISITOR_TOKEN_HEADER,
    WEBSITE_SURFACE,
    current_visitor_token,
    shared_work_context,
    visitor_credential,
)
from common.service.flight import FlightClosedError, SingleFlight
from common.service.lifecycle import LIFECYCLE
from common.telemetry.tracing import (
    EventLevel,
    current_trace_id,
    record_span,
    use_request_span,
    work_span,
)
from data_mcp.get_data.version_path import RootRead
from dfo_analysis_engine.spec.recipe import replay_key, root_identity
from fastapi import APIRouter, Header, Request
from fastapi.responses import JSONResponse
from fastmcp.server.middleware.rate_limiting import TokenBucketRateLimiter
from presentation_mcp.settings import settings as presentation_settings
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from harness.agents.host.surface import build_studio_surface
from harness.cards.rolling.cards import RollingCards
from harness.cards.rolling.recipe_replay import (
    RESUME_RETRY_AFTER_S,
    CallTool,
    Pending,
    Refused,
    Replayed,
    ToolAnswer,
    replay_recipe,
    retried_on_upstream_change,
    runner_execution_identity,
)
from harness.pipeline.surface.tool_surface import ToolSurface, ToolSurfaceUnavailableError
from harness.settings import LIVE_REFRESH_HARD_STOP_GRACE_S, Settings
from harness.studio.auth import live_refresh_admits

__all__ = [
    "HARD_STOP_GRACE_S",
    "MAX_CONCURRENT_ROOT_CHECKS",
    "REFRESH_CODES",
    "RUN_SPAN",
    "RUN_TRACE_SPAN",
    "LiveRefresh",
    "RefreshCode",
    "build_live_refresh",
    "create_live_refresh_router",
]

logger = logging.getLogger(__name__)

# Frame refresh calls to apis in flight at once for one card's roots. Each can
# take one of the two materialise slots an apis instance has.
MAX_CONCURRENT_ROOT_CHECKS: Final = 2

# How long after its deadline a run is cancelled. The deadline stops new steps.
# This bounds the one already in flight. `harness.settings` holds the value,
# because the largest deadline it accepts is worked out from it.
HARD_STOP_GRACE_S: Final = LIVE_REFRESH_HARD_STOP_GRACE_S

# The span each run opens, the root of the trace its calls record on.
RUN_SPAN: Final = "studio.refresh.run"

# The span each request that waited on a run records on its own trace, naming the
# run's trace (`dfo.run_trace_id`).
RUN_TRACE_SPAN: Final = "studio.refresh.run_trace"

# The wait a `pending` names when the in-flight cap is full. Most refreshes end in
# a second or two. One that replays runs for up to the deadline.
IN_FLIGHT_RETRY_AFTER_S: Final = 2.0

_DATASET_PREFIX, _DERIVED_PREFIX = "spec_", "ops_"


@dataclass(frozen=True, kw_only=True)
class RefreshCode:
    """One refusal code of the route: the HTTP status it is answered under, and
    whether the same request can succeed later with nothing else changed."""

    code: str
    status: int
    retry_can_succeed: bool
    when: str


UNAUTHORIZED: Final = "unauthorized"
REQUEST_INVALID: Final = "request_invalid"
COMPONENT_NOT_FOUND: Final = "component_not_found"
FRAME_UNSUPPORTED: Final = "frame_unsupported"
DATASET_FRAME: Final = "dataset_frame"
RECIPE_MISSING: Final = "recipe_missing"
RECIPE_INVALID: Final = "recipe_invalid"
RECIPE_NOT_MIGRATED: Final = "recipe_not_migrated"
RECIPE_FROZEN: Final = "recipe_frozen"
DFO_APIS_REFUSED: Final = "dfo_apis_refused"
UPSTREAM_UNAVAILABLE: Final = "upstream_unavailable"
NOT_CONFIGURED: Final = "refresh_not_configured"

# Every refusal the route writes under a code of its own. Any other code in a 422
# answer is passed through unchanged from the service that refused, and is
# permanent: an apis service refusal that is not retryable (frame refresh, replay
# lookup, render), or a `harness.cards.rolling.recipe_replay.Refused` (the replayer's own codes,
# and the mint's and verb's).
# `upstream_unavailable` and `recipe_not_migrated`, which dfo-apis' recipe migration
# clears, are the refusals a retry can clear. A wait is a 200 `pending`, not a refusal.
REFRESH_CODES: Final[tuple[RefreshCode, ...]] = (
    RefreshCode(
        code=UNAUTHORIZED,
        status=401,
        retry_can_succeed=False,
        when="the bearer is missing or is not LIVE_REFRESH_PRINCIPAL, or that setting is unset",
    ),
    RefreshCode(
        code=REQUEST_INVALID,
        status=422,
        retry_can_succeed=False,
        when="the body is not {component_id, revision} with a cmp_ id and a revision of 1 or more",
    ),
    RefreshCode(
        code=COMPONENT_NOT_FOUND,
        status=422,
        retry_can_succeed=False,
        when="dfo-apis holds no such component, or no such revision of it",
    ),
    RefreshCode(
        code=FRAME_UNSUPPORTED,
        status=422,
        retry_can_succeed=False,
        when="the stored intent names no frame, or one that is neither spec_ nor ops_",
    ),
    RefreshCode(
        code=DATASET_FRAME,
        status=422,
        retry_can_succeed=False,
        when="the card is drawn on a dataset (spec_) frame, which dfo-apis refreshes itself",
    ),
    RefreshCode(
        code=RECIPE_MISSING,
        status=422,
        retry_can_succeed=False,
        when="dfo-apis holds no recipe for the card's frame",
    ),
    RefreshCode(
        code=RECIPE_INVALID,
        status=422,
        retry_can_succeed=False,
        when=(
            "the stored recipe's schema version is neither 1 nor 2, or it has no normal "
            "form hash, or a root that is no mint record"
        ),
    ),
    RefreshCode(
        code=RECIPE_NOT_MIGRATED,
        status=503,
        retry_can_succeed=True,
        when=(
            "the stored recipe is below the schema version dfo-apis' normalise-recipes "
            "migration writes; the migration clears it"
        ),
    ),
    RefreshCode(
        code=RECIPE_FROZEN,
        status=422,
        retry_can_succeed=False,
        when=(
            "the stored recipe is a version 1 row whose owner accepted, with dfo-apis' "
            "normalise-recipes --accept, that the migration cannot settle it; the card "
            "keeps its frame"
        ),
    ),
    RefreshCode(
        code=DFO_APIS_REFUSED,
        status=422,
        retry_can_succeed=False,
        when="dfo-apis refused for good with a body that names no code",
    ),
    RefreshCode(
        code=UPSTREAM_UNAVAILABLE,
        status=503,
        retry_can_succeed=True,
        when=(
            "dfo-apis did not answer, answered 5xx, or marked its refusal retryable; "
            "or an analysis tool call did not complete and a retry can complete it"
        ),
    ),
    RefreshCode(
        code=NOT_CONFIGURED,
        status=503,
        retry_can_succeed=False,
        when=(
            "this deployment cannot serve a refresh: DATASETS_FIRST_PARTY_PRINCIPAL is "
            "unset, so recipes cannot be read; an op the replay calls is listed by no "
            "single server; or reading the servers' tools, or an analysis tool call, "
            "failed in a way a retry meets again, such as a certificate error"
        ),
    ),
)
_STATUS_OF: Final = {row.code: row.status for row in REFRESH_CODES}
_PASSED_THROUGH_STATUS: Final = 422


class _RefreshRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    component_id: str = Field(pattern=rf"^(?:cmp_[A-Za-z0-9_-]{{1,64}}|{COMPONENT_ID_RE})$")
    revision: int = Field(ge=1)


@dataclass(frozen=True, kw_only=True)
class _Ran:
    """What a run ended with: its `answer`, and the id of the trace it recorded on."""

    answer: _Answer
    trace_id: str


@dataclass(frozen=True, kw_only=True)
class _Answer:
    """What one refresh answers: the HTTP status, the JSON body, and the word the
    log line and the span carry for it (a status or a refusal code)."""

    status: int
    body: dict[str, Any]
    outcome: str

    def response(self) -> JSONResponse:
        return JSONResponse(
            self.body, status_code=self.status, headers={"Cache-Control": "no-store"}
        )


def _refusal(code: str, detail: str) -> _Answer:
    return _Answer(
        status=_STATUS_OF.get(code, _PASSED_THROUGH_STATUS),
        body={"code": code, "detail": detail},
        outcome=code,
    )


def _pending(retry_after_s: float, *, reason: str) -> _Answer:
    return _Answer(
        status=200,
        body={"status": "pending", "retry_after_s": retry_after_s},
        outcome=f"pending:{reason}",
    )


_CURRENT: Final = _Answer(status=200, body={"status": "current"}, outcome="current")


def _apis_refusal(exc: LiveApisError) -> _Answer:
    """What a failed apis call makes of the refresh: `upstream_unavailable` for
    no answer, a 5xx, or a refusal apis marks retryable, else its own code, an answer
    that cannot be read (`LiveApisUnreadableAnswerError`) `response_invalid` among them."""
    if (
        isinstance(exc, LiveApisTransportError)
        or exc.retryable
        or (exc.status is not None and exc.status >= 500)
    ):
        return _refusal(UPSTREAM_UNAVAILABLE, f"dfo-apis did not serve the call: {exc}")
    return _refusal(exc.code or DFO_APIS_REFUSED, exc.detail or str(exc))


def _level(answer: _Answer) -> EventLevel:
    if answer.status >= 500:
        return "ERROR"
    return "WARNING" if answer.status >= 400 else "DEFAULT"


def _answer_of(outcome: Pending | Refused) -> _Answer:
    """What a replay's wait or refusal makes of the refresh."""
    if isinstance(outcome, Pending):
        return _pending(outcome.retry_after_s, reason=outcome.reason)
    return _refusal(outcome.code, outcome.detail)


class _Stop(Exception):  # noqa: N818 -- a control-flow signal carrying an answer
    """The refresh ended early. `answer` is what the route answers."""

    def __init__(self, answer: _Answer) -> None:
        self.answer = answer
        super().__init__(answer.outcome)


class _Refusal(_Stop):
    """The refresh ended in the refusal `code`."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(_refusal(code, detail))


def _normal_form_and_roots(recipe: Mapping[str, Any]) -> tuple[str, list[MintRecord]]:
    """The stored recipe's normal form hash and its roots' mint records.

    Raises:
        _Refusal: `recipe_not_migrated`, checked first, for a recipe dfo-apis' recipe
            migration has not made canonical (`common.apis.recipe.recipe_migration`). Its
            roots may hold a request that does not say the party kinds it reads, such
            as a flow root recorded with no columns, so neither `current` nor a stored
            replay can vouch for the card until the migration has run.
            `recipe_frozen` for such a recipe whose body holds `frozen`, the mark
            dfo-apis' `normalise-recipes --accept` writes on a row the migration
            cannot settle, so no retry clears it and the card keeps its frame.
            `recipe_invalid` for a recipe of any other version, one that states no
            normal form hash or roots, or one with a root that is no mint record.
    """
    match recipe_migration(recipe):
        case "unmigrated":
            raise _Refusal(
                RECIPE_NOT_MIGRATED,
                "the stored recipe is a row dfo-apis' normalise-recipes migration has "
                "not made canonical",
            )
        case "frozen":
            raise _Refusal(
                RECIPE_FROZEN,
                "the stored recipe is a row dfo-apis' normalise-recipes migration "
                f"cannot settle, accepted as frozen: {recipe['frozen']!r}",
            )
        case "invalid":
            raise _Refusal(
                RECIPE_INVALID,
                f"the stored recipe's schema version {recipe.get('schema_version')!r} is "
                "not one this build reads",
            )
    normal_form_hash, roots = recipe.get("normal_form_hash"), recipe.get("roots")
    if not isinstance(normal_form_hash, str) or not isinstance(roots, list):
        raise _Refusal(RECIPE_INVALID, "the stored recipe has no normal form hash or roots")
    try:
        return normal_form_hash, [read_mint_record(root) for root in roots]
    except ValidationError as exc:
        raise _Refusal(
            RECIPE_INVALID,
            f"a root of the stored recipe is no mint record: {exc.error_count()} error(s)",
        ) from exc


def _log_another_key(
    component_id: str,
    *,
    looked_up: str,
    identities: Sequence[Mapping[str, Any]],
    replayed: Replayed,
) -> None:
    """Log a replay stored under another key than the refresh looked up. The
    replay then named a root under another stamp than the versions route listed
    (`_listed_stamp`), as when two apis instances on different code
    indexes answer the versions route and the mint during a deploy, and the next
    refresh replays again until the two agree."""
    published = replayed.recipe.get("replay_key")
    if published is None or published == looked_up:
        return
    logger.warning(
        "studio refresh: component=%s looked_up=%s published=%s roots=%s replayed_roots=%s",
        component_id,
        looked_up,
        published,
        list(identities),
        [
            root_identity(root["dataset"], enrichment_stamp=root.get("enrichment_stamp"))
            for root in replayed.recipe.get("roots", ())
        ],
    )


@dataclass(kw_only=True)
class _RootCheck:
    """One root's frame refresh answer, whether its replay mints party kinds (`kinds`),
    and the stamp a replay names it under (`stamp`, `_listed_stamp`)."""

    result: RefreshResult
    kinds: bool
    stamp: str | None = None

    def identity(self) -> dict[str, str]:
        """The root's identity on the dataset pair the refresh answered
        (`dfo_analysis_engine.spec.recipe.root_identity`). Not for a `Pending` answer."""
        assert not isinstance(self.result, models.Pending)
        return root_identity(self.result.frame.as_json(), enrichment_stamp=self.stamp)


def _kinds_from_record(record: MintRecord) -> bool:
    """Whether a replay reads `record`'s root with party kinds. A replay reads it with
    the places' types its recorded columns name
    (`data_mcp.get_data.version_path.read_recorded_root`), so those columns decide, and a recorded stamp says yes: only a mint that asked for kinds
    keeps one."""
    return record.enrichment_stamp is not None or requests_kinds(
        record.options.get("columns") or ()
    )


def _listed_stamp(
    record: MintRecord, result: RefreshResult, versions: Sequence[DatasetVersion]
) -> str | None:
    """The stamp a replay names `record`'s kind root under: the `enrichment_stamp`
    `versions`, the versions route's answer, lists on the root's current version
    (`result`'s pair), which is the stamp of the kind file a mint of that version
    serves. apis lists one exactly when the version's frame holds a party role, and
    none on a frame with no party role, whose kind file carries none. A version the
    route does not list gives `None`; the runner then stores the replay under the
    stamp the next refresh finds listed.

    A root recorded with a stamp whose version lists none is logged, since the
    recorded stamp shows its frame held a party role when it was minted.

    Not for a `Pending` answer.
    """
    assert not isinstance(result, models.Pending)
    version = next((v for v in versions if v.content_version == result.frame.content_version), None)
    stamp = None if version is None else version.enrichment_stamp
    if stamp is None and record.enrichment_stamp is not None:
        logger.warning(
            "studio refresh: dataset=%s version=%s lists no enrichment_stamp for a root "
            "recorded with one",
            record.dataset.spec_id,
            result.frame.content_version,
        )
    return stamp


async def _gathered[T](calls: Iterable[Coroutine[Any, Any, T]]) -> list[T]:
    """The results of `calls`, run concurrently, in order.

    Raises:
        Exception: The first failure among the calls, after which the rest are cancelled.
    """
    try:
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(call) for call in calls]
    except ExceptionGroup as failures:
        raise failures.exceptions[0] from None
    return [task.result() for task in tasks]


# A run's card, its revision, and for a `/v2` component read under its owner's token the
# token's digest, so a request joins only a run that reads what it may read.
type _RunKey = tuple[str, int, str | None]


def _log_failed_run(key: _RunKey, exc: BaseException) -> None:
    """Log a run that failed, once, as it ends: `_run` turns every expected failure
    into an answer, so this is a fault. Every request still waiting on the run also
    raises it to its route, which logs its own request."""
    logger.error("refresh run of %s %s failed", *key[:2], exc_info=exc)


class LiveRefresh:
    """The refresh of one card, and the limits every refresh in this process shares."""

    def __init__(
        self,
        *,
        apis: LiveApisClient,
        call_tool: CallTool,
        deadline_s: float,
        requests_per_s: float,
        burst: int,
        max_in_flight: int,
        native_components: bool = False,
        grace_s: float = HARD_STOP_GRACE_S,
        replay: Callable[..., Awaitable[Replayed | Pending | Refused]] = replay_recipe,
        closers: Sequence[Callable[[], Awaitable[None]]] = (),
    ) -> None:
        """Build the refresh over its dependencies.

        Args:
            apis: The apis client, holding both principals.
            call_tool: Calls an analysis-mcp tool by name, for the replayer.
            deadline_s: Seconds a refresh has before the replayer starts no new step.
            requests_per_s: Refill rate of the route's token bucket.
            burst: Capacity of that bucket.
            max_in_flight: Refresh runs the route executes at once.
            grace_s: Seconds after the deadline at which a run is cancelled.
            replay: `harness.cards.rolling.recipe_replay.replay_recipe`, replaced in tests.
            closers: Called by `aclose`, to release what the dependencies hold.
        """
        self._apis = apis
        self._call_tool = call_tool
        self._deadline_s = deadline_s
        self._grace_s = grace_s
        self._bucket = TokenBucketRateLimiter(capacity=burst, refill_rate=requests_per_s)
        self._max_in_flight = max_in_flight
        self._native_components = native_components
        self._replay_recipe = replay
        self._closers = closers
        # The run of each card being refreshed now, so concurrent requests for one
        # card replay it once. Its size is the count the in-flight cap checks: a run
        # stays in it until it ends.
        self._runs: SingleFlight[_RunKey, _Ran] = SingleFlight(on_failure=_log_failed_run)

    def rolling_cards(self, *, surface: str, max_replays: int | None = None) -> RollingCards:
        """Rolling-card rules for `surface` that replay through this refresh
        (`harness.cards.rolling.cards.RollingCards`), with at most `max_replays` replays
        running at once (`None` for no bound). The process lifecycle's shutdown ends
        their work before `aclose` closes the clients the replays call through."""
        return RollingCards(replay=self.replay, surface=surface, max_replays=max_replays)

    def call_tool(self, *, name: str, arguments: Mapping[str, object]) -> Awaitable[ToolAnswer]:
        """Call the analysis op `name` as the replayer does, refusal included."""
        return self._call_tool(name=name, arguments=arguments)

    async def aclose(self) -> None:
        """Release the dependencies' connections. The process lifecycle's shutdown has
        ended every run, and the rolling cards' work, that calls through them."""
        for close in self._closers:
            await close()

    async def answer(self, *, component_id: str, revision: int) -> _Answer:
        """The answer to one admitted request, drawing on the route's rate bucket
        and joining a run already under way for the card. A new run takes a
        slot of the in-flight cap, which it holds until it ends, whether or not
        anybody still waits on it. A run the process's shutdown cancels under a
        waiting request answers it pending (`pending:run_cancelled`). A request once
        the process lifecycle's gate has shut starts no run and answers pending
        (`pending:closed`), before it takes a rate token.

        A `/v2` component is read under the request's visitor token when it carries one
        with time left (`common.service.caller.visitor_credential`), so its owner's
        request draws a card nobody else may read, and that run is shared with requests
        carrying the same token alone. A request with no such token reads the card as
        anyone may."""
        if not LIFECYCLE.admitting:
            return _pending(RESUME_RETRY_AFTER_S, reason="closed")
        if not await self._bucket.consume():
            return _pending(max(1.0, 1 / self._bucket.refill_rate), reason="rate")
        native = self._native_components and COMPONENT_ID.fullmatch(component_id) is not None
        owner_token = visitor_credential(COMPONENT_PATH) if native else None
        key = (
            component_id,
            revision,
            None if owner_token is None else hashlib.sha256(owner_token.encode()).hexdigest(),
        )
        # The map's read, the cap's check and the run's start have no await
        # between them, so concurrent requests on the event loop need no lock.
        if key not in self._runs and len(self._runs) >= self._max_in_flight:
            return _pending(IN_FLIGHT_RETRY_AFTER_S, reason="in_flight")
        # Every request for the card joins the run, so it names no caller and
        # serves the website, where the share is viewed: its root mints, reads and
        # replay name `x-dfo-surface: website` to dfo-apis. Shielded, so a caller
        # that goes away leaves the run to the others waiting on it. The run ends
        # itself at its hard stop.
        try:
            ran = await self._runs.join(
                key,
                lambda: self._run(
                    component_id=component_id,
                    revision=revision,
                    started_by=current_trace_id(),
                    owner_token=owner_token,
                ),
                context=lambda: shared_work_context(surface=WEBSITE_SURFACE),
            )
        except FlightClosedError as exc:
            # The gate shut, and the refresh's clients close next: no run starts, and
            # one the shutdown cancelled under this request ends. dfo-apis holds the steps
            # a run finished, so a retry, on another instance, resumes at once.
            reason = "run_cancelled" if exc.cancelled_work else "closed"
            return _pending(RESUME_RETRY_AFTER_S, reason=reason)
        record_span(RUN_TRACE_SPAN, {"dfo.run_trace_id": ran.trace_id})
        return ran.answer

    async def _run(
        self, *, component_id: str, revision: int, started_by: str, owner_token: str | None
    ) -> _Ran:
        """One refresh under its deadline and hard stop, with every expected
        failure turned into an answer, in a span of its own (`RUN_SPAN`) that names
        the trace of the request that started it, `started_by`."""
        attributes = {
            "dfo.component_id": component_id,
            "dfo.revision": revision,
            "dfo.started_by_trace_id": started_by,
        }
        with work_span(RUN_SPAN, attributes):
            answer = await self._answered(
                component_id=component_id, revision=revision, owner_token=owner_token
            )
            return _Ran(answer=answer, trace_id=current_trace_id())

    async def _answered(
        self, *, component_id: str, revision: int, owner_token: str | None
    ) -> _Answer:
        """`_run`'s refresh, under its deadline and hard stop."""
        deadline = CallDeadline.after(self._deadline_s)
        try:
            async with asyncio.timeout(self._deadline_s + self._grace_s) as hard_stop:
                return await self._refresh(
                    component_id=component_id,
                    revision=revision,
                    deadline=deadline,
                    owner_token=owner_token,
                )
        except TimeoutError:
            if not hard_stop.expired():
                raise
            return _pending(RESUME_RETRY_AFTER_S, reason="hard_stop")
        except _Stop as stop:
            return stop.answer
        except LiveApisNotConfigured as exc:
            return _refusal(NOT_CONFIGURED, str(exc))
        except LiveApisError as exc:
            return _apis_refusal(exc)
        except ToolSurfaceUnavailableError as exc:
            # A failure a retry meets again, such as an op no server lists, is a
            # fault of this deployment.
            return (
                _refusal(UPSTREAM_UNAVAILABLE, f"an analysis tool call did not complete: {exc}")
                if exc.retryable
                else _refusal(NOT_CONFIGURED, f"an analysis tool cannot be called here: {exc}")
            )

    async def _refresh(
        self,
        *,
        component_id: str,
        revision: int,
        deadline: CallDeadline,
        owner_token: str | None,
    ) -> _Answer:
        if self._native_components and COMPONENT_ID.fullmatch(component_id):
            return await self._native_refresh(
                component_id=component_id, revision=revision, owner_token=owner_token
            )
        frame = await self._derived_frame(component_id=component_id, revision=revision)
        recipe = await self._apis.read_recipe(
            spec_id=frame.spec_id, content_version=frame.content_version
        )
        if recipe is None:
            raise _Refusal(
                RECIPE_MISSING,
                f"dfo-apis holds no recipe for {frame.spec_id} at {frame.content_version}",
            )
        normal_form_hash, records = _normal_form_and_roots(recipe)

        checks = await self._check_roots(records)
        waits = [
            check.result.retry_after_s
            for check in checks
            if isinstance(check.result, models.Pending)
        ]
        if waits:
            return _pending(max(waits), reason="root_rebuilding")
        # A failed versions read refuses the refresh even when every pair stands: the
        # listed stamp is all that says whether the party kinds the card was drawn with
        # still stand, so `current` would vouch for kinds nothing checked. A retryable
        # failure ends as `upstream_unavailable`, which a retry can clear
        # (`REFRESH_CODES`); a non-retryable 4xx passes on apis' own code
        # (`_apis_refusal`).
        listed: dict[str, tuple[DatasetVersion, ...]] = {}
        kind_roots = [
            (record, check) for record, check in zip(records, checks, strict=True) if check.kinds
        ]
        stamps = await self._listed_stamps(kind_roots, listed)
        for (_, check), stamp in zip(kind_roots, stamps, strict=True):
            check.stamp = stamp
        recorded = [
            root_identity(record.dataset.model_dump(), enrichment_stamp=record.enrichment_stamp)
            for record in records
        ]
        if all(isinstance(check.result, models.Current) for check in checks) and (
            [check.identity() for check in checks] == recorded
        ):
            return _CURRENT
        identities = [check.identity() for check in checks]
        # With no execution identity from apis the key cannot be known, so the card replays.
        execution_identity = await runner_execution_identity(self._apis)
        key = (
            None
            if execution_identity is None
            else replay_key(
                normal_form_hash=normal_form_hash,
                root_datasets=identities,
                execution_identities=[execution_identity.canonical_string()],
            )
        )
        target = None if key is None else await self._apis.find_replay(replay_key=key)
        if target is None:
            replayed = await self.replay(recipe, deadline=deadline, surface=WEBSITE_SURFACE)
            if isinstance(replayed, Pending | Refused):
                return _answer_of(replayed)
            if key is not None:
                _log_another_key(
                    component_id, looked_up=key, identities=identities, replayed=replayed
                )
            target = FramePair(replayed.frame.spec_id, replayed.frame.content_version)

        render = await self._apis.render(component_id=component_id, revision=revision, frame=target)
        return _Answer(status=200, body={"status": "redrawn", "render": render}, outcome="redrawn")

    async def _native_refresh(
        self, *, component_id: str, revision: int, owner_token: str | None
    ) -> _Answer:
        """The API pass draws native components, so refresh only reads its result."""
        try:
            component = await self._apis.read_component(
                component_id=component_id, revision=revision, owner_token=owner_token
            )
        except LiveApisError as exc:
            if exc.status == 404:
                return _refusal(
                    COMPONENT_NOT_FOUND, f"No readable revision {revision} of {component_id}."
                )
            raise
        if component.frame_ref is None or "drawn_on" not in component.body:
            return _CURRENT
        known = component.body.get("revisions")
        original = (
            next(
                (
                    item.get("version")
                    for item in known
                    if isinstance(item, Mapping) and item.get("revision") == revision
                ),
                None,
            )
            if isinstance(known, list)
            else None
        )
        if original is None or original == component.frame_ref.content_version:
            return _CURRENT
        rendered = component_render(component)
        return _Answer(
            status=200, body={"status": "redrawn", "render": rendered}, outcome="redrawn"
        )

    async def _derived_frame(self, *, component_id: str, revision: int) -> FramePair:
        """The derived frame the stored revision is drawn on.

        Raises:
            _Refusal: `component_not_found`, `frame_unsupported`, or `dataset_frame`.
        """
        try:
            component = await self._apis.read_component(
                component_id=component_id, revision=revision
            )
        except LiveApisError as exc:
            if exc.status == 404:
                raise _Refusal(
                    COMPONENT_NOT_FOUND, f"dfo-apis holds no revision {revision} of {component_id}"
                ) from exc
            raise
        frame = component.frame_ref
        if frame is None or not frame.spec_id.startswith((_DATASET_PREFIX, _DERIVED_PREFIX)):
            raise _Refusal(FRAME_UNSUPPORTED, "the stored intent names no dataset or derived frame")
        if frame.spec_id.startswith(_DATASET_PREFIX):
            raise _Refusal(
                DATASET_FRAME,
                f"{frame.spec_id} is a dataset frame; dfo-apis' frame refresh serves it",
            )
        return frame

    async def _check_roots(self, records: Sequence[MintRecord]) -> list[_RootCheck]:
        """apis' frame refresh answer for each root's dataset pair, in order, at
        most `MAX_CONCURRENT_ROOT_CHECKS` at once, with whether its replay mints party
        kinds (`_kinds_from_record`).

        Raises:
            LiveApisError: The first failure among the calls, after which the rest are cancelled.
        """
        slots = asyncio.Semaphore(MAX_CONCURRENT_ROOT_CHECKS)

        async def check(record: MintRecord) -> _RootCheck:
            async with slots:
                result = await self._apis.refresh_frame(
                    spec_id=record.dataset.spec_id,
                    content_version=record.dataset.content_version,
                )
            return _RootCheck(result=result, kinds=_kinds_from_record(record))

        return await _gathered(check(record) for record in records)

    async def _listed_stamps(
        self,
        roots: Sequence[tuple[MintRecord, _RootCheck]],
        listed: dict[str, tuple[DatasetVersion, ...]],
    ) -> list[str | None]:
        """The stamp the versions route lists on the current version of each of
        `roots` (`_listed_stamp`), in order. `listed` holds the route's answer for each
        dataset this refresh has read it for, and gains one for each dataset of
        `roots` it lacks, so a refresh reads the route once per `spec_id`.

        Raises:
            LiveApisError: The first failed read, after which the rest are cancelled.
        """
        unread = list(
            dict.fromkeys(
                record.dataset.spec_id
                for record, _ in roots
                if record.dataset.spec_id not in listed
            )
        )
        answers = await _gathered(self._apis.list_versions(spec_id=spec_id) for spec_id in unread)
        listed.update(zip(unread, answers, strict=True))
        return [
            _listed_stamp(record, check.result, listed[record.dataset.spec_id])
            for record, check in roots
        ]

    async def replay(
        self,
        recipe: Mapping[str, Any],
        *,
        deadline: CallDeadline,
        surface: str,
        populations: Sequence[Mapping[str, Any]] | None = None,
        minted: Sequence[RootRead | None] = (),
    ) -> Replayed | Pending | Refused:
        """Replay `recipe` with this refresh's clients, for `surface`
        (`harness.cards.rolling.recipe_replay.replay_recipe`).

        A dataset that moved between a root's mint and its fetch refuses
        `upstream_version_changed`. The replay runs once more, minting every root,
        and a second such refusal is a wait
        (`harness.cards.rolling.recipe_replay.retried_on_upstream_change`). `populations`
        replaces the populations a rolling recipe recorded, and `minted` holds the
        roots the caller minted for this replay
        (`harness.cards.rolling.recipe_replay.replay_recipe`). A caller outside the route draws on
        neither its token bucket nor its in-flight cap.

        Raises:
            LiveApisNotConfigured: The datasets principal is unset.
            LiveApisError: An apis service call the replayer does not turn into an outcome.
            ToolSurfaceUnavailableError: An analysis tool call did not complete.
        """

        async def attempt(n: int) -> Replayed | Pending | Refused:
            return await self._replay_recipe(
                recipe,
                deadline=deadline,
                call_tool=self._call_tool,
                store=get_store(),
                apis=self._apis,
                surface=surface,
                populations=populations,
                minted=minted if n == 0 else (),
            )

        return await retried_on_upstream_change(attempt)


def build_live_refresh(*, settings: Settings) -> LiveRefresh:
    """The process's `LiveRefresh`, built from settings. Opens no connection.

    apis' origin is `settings.dfo_apis_url`, for the refresh's reads and the
    ID-token audience alike. The datasets principal is presentation-mcp's
    (`DATASETS_FIRST_PARTY_PRINCIPAL`), which apis' recipe and replay routes ask
    for. The verbs run on a tool surface of the refresh's own, built as Studio's is
    (`harness.agents.host.surface.build_studio_surface`), through the vouched executor on the
    child servers in process.
    """
    auth = apis_auth_provider(base_url=settings.dfo_apis_url)
    apis = LiveApisClient(
        base_url=settings.dfo_apis_url,
        datasets_principal=presentation_settings().datasets_first_party_principal,
        live_refresh_principal=settings.live_refresh_principal,
        native_components=settings.v2_components_enabled,
        auth=auth,
    )
    surface = build_studio_surface(settings=settings)
    return LiveRefresh(
        apis=apis,
        call_tool=_analysis_tools(surface),
        deadline_s=settings.live_refresh_deadline_s,
        requests_per_s=settings.live_refresh_requests_per_s,
        burst=settings.live_refresh_burst,
        max_in_flight=settings.live_refresh_max_in_flight,
        native_components=settings.v2_components_enabled,
        closers=(apis.aclose, surface.aclose),
    )


def _analysis_tools(surface: ToolSurface) -> CallTool:
    async def call_tool(*, name: str, arguments: Mapping[str, object]) -> ToolAnswer:
        return await surface.call_tool(op=name, arguments=arguments)

    return call_tool


def create_live_refresh_router(*, settings: Settings) -> APIRouter:
    """The router of `POST /api/studio/refresh`.

    The route reads the `LiveRefresh` from `app.state.live_refresh` on each
    request. It takes only the live-refresh principal. `harness.studio.auth.principal_for`,
    which the other `/api/studio` routes call, is not consulted, so
    `STUDIO_API_TOKEN` does not open it.
    """
    router = APIRouter(prefix="/api/studio")

    @router.post("/refresh")
    async def refresh(request: Request, authorization: str | None = Header(default=None)) -> Any:
        if not live_refresh_admits(authorization, settings=settings):
            answer = _refusal(UNAUTHORIZED, "this route takes the live-refresh principal")
            response = answer.response()
            response.headers["WWW-Authenticate"] = "Bearer"
            return response
        try:
            body = _RefreshRequest.model_validate_json(await request.body())
        except ValidationError as exc:
            return _refusal(
                REQUEST_INVALID,
                f"the body is not {{component_id, revision}}: {exc.error_count()} error(s)",
            ).response()

        # The live-refresh principal vouches for the visitor the website names. A header
        # sent twice names none.
        visitor = request.headers.getlist(VISITOR_TOKEN_HEADER)
        current_visitor_token.set(visitor[0] if len(visitor) == 1 else None)
        service: LiveRefresh = request.app.state.live_refresh
        started = time.monotonic()
        with use_request_span("studio.refresh") as span:
            if COMPONENT_ID.fullmatch(body.component_id) and not settings.v2_components_enabled:
                return _refusal(
                    REQUEST_INVALID, "This refresh requests a disabled component kind."
                ).response()
            answer = await service.answer(component_id=body.component_id, revision=body.revision)
            span.record_outcome(level=_level(answer), status_message=answer.outcome)
        logger.info(
            "studio refresh: component=%s revision=%d status=%d outcome=%s elapsed_ms=%d",
            body.component_id,
            body.revision,
            answer.status,
            answer.outcome,
            (time.monotonic() - started) * 1000,
        )
        return answer.response()

    return router
