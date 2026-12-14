"""Replays a stored recipe on current data on dfo-apis' analysis runner.

A recipe (`common.apis.recipe`) is the tree of op-specs that computed a derived frame,
down to the mint records of its root datasets. `replay_recipe` computes that tree
again on the data apis holds now:

1. Every root is minted again with its recorded `options` and `scope`
   (`data_mcp.get_data.mint.mint_recorded_root`), which registers the current frame
   of that rendering in the materialisation store. A recipe dfo-apis' recipe
   migration has not made canonical, one below `schema_version` 2
   (`common.apis.recipe.recipe_migration`), refuses `recipe_not_migrated` before any
   mint, or `recipe_frozen`, which no retry clears, when its body holds the
   `frozen` mark dfo-apis' `normalise-recipes --accept` writes on a row the
   migration cannot settle. The mint sends the recorded options as they are, so
   the replayed recipe keeps the stored normal form, which names each root's
   options. apis accepts the options its mint request model declares and refuses
   any other at stage `mint` under its own code, such as `column_unknown` for a
   column it does not name. A root recorded with `without_party_totals` comes back as the current
   frame without the group totals of its open party roles. Every root is minted,
   moved or not, because a frame older than the store's retention has left it; with
   replacement populations, only the roots the tree reads, since the period is then
   taken over those alone (step 3). A caller that minted a root a moment before
   for this replay passes that mint (`minted`), which stands for this step's, so
   no root is minted twice. A mint apis queues does not wait: the replay
   answers `Pending`, and the next call sends the same mint, which apis answers from
   the operation it already holds.
2. A recipe with a root dfo-apis' recipe migration marked `rendering_shared` true
   refuses `root_rendering_ambiguous` before any mint, and never replays. Such a
   root was copied from a store mint record whose pair a summed and an unsummed read
   shared while one StatVar contributed, so the record cannot say which of the two
   its frame was (`common.materialisation.records.mint_record`). A replay could only
   restate the recorded options, and the runner would store its roots without the
   mark, so the card keeps its last frame. Every other root states its rendering in
   `options` and replays.
3. A tree with a rolling op-spec has its latest period resolved once, over the
   new frames of the roots a path through a rolling op-spec reads
   (`dfo_analysis_engine.spec.rolling.rolling_roots`), or of the `anchor_roots` the runner stored on
   a node, which name the roots the period was first taken over in their place,
   by analysis-mcp's `resolve_anchor`. Each rolling literal is rewritten to that
   period at its offset, and each rolling call carries the returned `anchor_key`.
   A tree of fixed periods makes no such call.
4. The tree is walked from its roots up. Each node's verb is called with its
   recorded arguments and its inputs' new pairs. dfo-apis' analysis runner
   computes each step and stores the frame with its recipe, and answers a step
   it stored before from what it holds, so a replay cut short is resumed by the
   next one. Inputs of one node run at once, at most `MAX_CONCURRENT_STEPS`
   calls at a time. Roots are minted one at a time.
5. The final frame's recipe is the one the runner stored with it, read from apis
   (`LiveApisClient.read_recipe`). A recipe whose normal form differs from the
   stored one, without replacement populations, refuses
   `recipe_normal_form_changed`: no render draws this card on it.

The module calls no model and holds no state between calls. It imports none of
the conversation and session modules of `harness`, so it runs in a request with
no conversation. Its dependencies arrive as arguments: the verbs through a
callable over the tool surface, the store, and the apis client.

Two things reach the process-wide holders instead of the arguments, because
data-mcp reads them there: the mint posts through `data_mcp.upstream.holder`, and
writes `common.materialisation.stores.holder.get_store()`. `store` must be that store.

Every expected outcome is a return value: `Replayed`, `Pending`, or `Refused`
with a machine-readable code. A verb's own refusal on current data is returned
under the verb's code.
"""

from __future__ import annotations

import asyncio
import copy
import logging
from collections.abc import Awaitable, Callable, Generator, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Final, Literal, Protocol

import rfc8785
from analysis_mcp.opspec.models import tool_arguments
from analysis_mcp.opspec.types import Verb
from common.apis.client import LiveApisClient
from common.apis.errors import LiveApisError
from common.apis.recipe import (
    RECIPE_SCHEMA_VERSION,
    RECIPE_UNMIGRATED_SCHEMA_VERSION,
    read_roots,
    recipe_migration,
)
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.mint_record import MintRecord, read_mint_record
from common.materialisation.store import (
    FrameExpired,
    FrameIntegrityError,
    FrameTooLarge,
    MaterialisationStore,
)
from common.mcp.refusal import RefusalEnvelope, RetryMode
from common.service.call_limit import CallDeadline
from common.service.caller import current_shared_surface, in_shared_work, shared_work_context
from data_mcp.get_data.mint import RootMint, mint_recorded_root
from data_mcp.refusals.codes import ToolErrorCode
from data_mcp.upstream.deadline import EXTERNAL_CALL_BUDGET, CallBudget, use_call_budget
from data_mcp.upstream.operations import QueuedOperation
from dfo_analysis_engine.identity.execution_identity import ExecutionIdentity
from dfo_analysis_engine.refusal import AnalysisRefused
from dfo_analysis_engine.spec.rolling import (
    PairingKeysUnstatedError,
    PopulationEmptyError,
    PopulationLevelColumnMissingError,
    canonical_populations,
    rolling_roots,
)
from dfo_frame_grammar import FrameError, RollingError, shift_period
from fastmcp.tools import ToolResult
from pydantic import ValidationError

__all__ = [
    "MAX_CONCURRENT_STEPS",
    "CallTool",
    "MintRoot",
    "Pending",
    "Refused",
    "Replayed",
    "ToolAnswer",
    "minted_root_refusal",
    "recipe_refusal",
    "replay_recipe",
    "replay_stop",
    "retried_on_upstream_change",
    "runner_execution_identity",
]

logger = logging.getLogger(__name__)

# Verb calls on independent inputs in flight at once.
MAX_CONCURRENT_STEPS = 2

# The wait a `Pending` names when the replay stopped at its deadline. dfo-apis'
# analysis runner holds the steps that finished, so the next call can start at once.
RESUME_RETRY_AFTER_S = 1.0

# The wait a `Pending` names for a refusal that says to retry and names no wait.
BUSY_RETRY_AFTER_S = 2.0

# Calls sent while each answers `upstream_version_changed`, the first included,
# before the dataset is taken to be moving and the caller waits.
UPSTREAM_CHANGE_ATTEMPTS = 2

RESOLVE_ANCHOR_TOOL = "resolve_anchor"

_ROLLING = "rolling"
_ANCHOR_ROOTS = "anchor_roots"
_RETRY_AFTER_DELAY = "retry_after_delay"

Stage = Literal["recipe", "mint", "anchor", "verb"]


class ToolAnswer(Protocol):
    """What a tool call answered. `harness.pipeline.surface.tool_surface.ToolCallResult` is one. A
    refusal has `is_error` set and its envelope (`code`, `retry_mode`, `message`,
    `retry_after_s`) in `structured_content`."""

    @property
    def is_error(self) -> bool: ...

    @property
    def structured_content(self) -> Mapping[str, Any] | None: ...


class CallTool(Protocol):
    """Calls the analysis op `name` with `arguments` and returns its answer,
    refusal included. Over the harness tool surface this is
    `surface.call_tool(op=name, arguments=arguments)`, which reaches the server
    that lists `name`."""

    def __call__(self, *, name: str, arguments: Mapping[str, object]) -> Awaitable[ToolAnswer]: ...


class MintRoot(Protocol):
    """Mints a recorded root again. `data_mcp.get_data.mint.mint_recorded_root` is one."""

    def __call__(
        self, record: MintRecord, *, deadline: CallDeadline
    ) -> Awaitable[RootMint | QueuedOperation | ToolResult]: ...


@dataclass(frozen=True, kw_only=True)
class Replayed:
    """The recipe was computed on current data and apis holds the result.

    `frame` is the new derived pair and `recipe` its recipe, both as dfo-apis'
    analysis runner stored them. `normal_form_changed` is true only for a replay
    given replacement populations, whose recipe then has another `normal_form_hash`
    than the stored one. `roots` is the dataset version each root the replay read
    was minted at, by its index in the recipe's `roots`, `None` for a root it did
    not read.
    """

    frame: FrameRef
    recipe: dict[str, Any]
    normal_form_changed: bool = False
    roots: tuple[FrameRef | None, ...] = ()


@dataclass(frozen=True, kw_only=True)
class Pending:
    """The replay has not finished and the same call may be made again after
    `retry_after_s`. `reason` is `mint_queued` for a root apis is still
    building, `deadline` for a replay that ran out of time between steps, and
    `busy` for a service that refused with a wait."""

    retry_after_s: float
    reason: Literal["mint_queued", "deadline", "busy"]


@dataclass(frozen=True, kw_only=True)
class Refused:
    """The recipe cannot be replayed on current data. `code` is machine-readable:
    one of this module's own, or the code of the mint or verb refusal that
    stopped it. `stage` says where it stopped."""

    code: str
    detail: str
    stage: Stage


@dataclass(frozen=True, kw_only=True)
class _Frame:
    """A frame of the replayed tree: its new pair, and for a root the dataset version
    it was minted at."""

    ref: FrameRef
    dataset: FrameRef | None = None


def _pair(ref: FrameRef) -> dict[str, str]:
    return {"spec_id": ref.spec_id, "content_version": ref.content_version}


def _is_rolling_ref(value: object) -> bool:
    return isinstance(value, Mapping) and "anchor" in value


def _has_integer_offset(value: object) -> bool:
    """Whether `value` is no rolling reference, or one whose `offset` is an integer."""
    if not isinstance(value, Mapping) or "anchor" not in value:
        return True
    offset = value.get("offset")
    return isinstance(offset, int) and not isinstance(offset, bool)


def _parameters_are_readable(parameters: Mapping[str, Any]) -> bool:
    """Whether an op-spec's `parameters` hold what `_rewritten` reads: `predicates`,
    when present, a list of objects, and every rolling reference an integer `offset`.
    Checked on every node of a rolling tree before the engine's walk, since a tree
    that names its `anchor_roots` is never walked and the walk reads no offset."""
    predicates = parameters.get("predicates", [])
    if not isinstance(predicates, list) or not all(isinstance(one, Mapping) for one in predicates):
        return False
    overlay = parameters.get(_ROLLING)
    references = list(overlay.values()) if isinstance(overlay, Mapping) else []
    references.extend(one.get(_ROLLING) for one in predicates)
    return all(_has_integer_offset(reference) for reference in references)


# What the engine raises to refuse a tree it walks.
_ENGINE_REFUSALS = (
    AnalysisRefused,
    PairingKeysUnstatedError,
    PopulationEmptyError,
    PopulationLevelColumnMissingError,
)


@contextmanager
def refusing_walk(refuse: Callable[[Exception, bool], Exception]) -> Generator[None]:
    """Run an engine walk over a stored tree or op-spec, raising what `refuse`
    makes of any exception out of it. `refuse(exc, fault)` is called with `fault`
    false for one of the engine's typed refusals and true for any other
    `Exception`, which an engine fault and a stored tree the engine cannot read
    both raise, so the harness refuses the tree and keeps running."""
    try:
        yield
    except _ENGINE_REFUSALS as exc:
        raise refuse(exc, False) from exc
    except Exception as exc:
        raise refuse(exc, True) from exc


def _anchor_refusal(exc: Exception, fault: bool) -> _Stopped:
    """The anchor-stage refusal of a walk of the recipe's tree that raised `exc`:
    an `AnalysisRefused` under the engine's own code, anything else as
    `op_spec_invalid`, a fault logged at error."""
    if fault:
        logger.error(
            "a replay was refused as op_spec_invalid: the engine's walk raised %r, "
            "an engine fault or unreadable stored tree",
            exc,
            exc_info=exc,
        )
    if isinstance(exc, AnalysisRefused):
        return _Stopped(Refused(code=exc.code.value, detail=str(exc), stage="anchor"))
    return _Stopped(
        Refused(
            code="op_spec_invalid",
            detail=f"the recipe's tree is not one the engine can walk: {exc!r}",
            stage="anchor",
        )
    )


def _derived_nodes(tree: Mapping[str, Any]) -> Iterator[Mapping[str, Any]]:
    if "root" in tree:
        return
    yield tree
    for node in tree["inputs"].values():
        yield from _derived_nodes(node)


class _Stopped(Exception):  # noqa: N818 -- a control-flow signal carrying an outcome, not an error
    """The replay ended without a frame. `outcome` is what `replay_recipe` returns."""

    def __init__(self, outcome: Pending | Refused) -> None:
        self.outcome = outcome
        super().__init__(type(outcome).__name__)


def replay_stop(structured: Mapping[str, Any] | None, *, stage: Stage) -> Pending | Refused:
    """What a data-mcp or analysis-mcp refusal envelope makes of a replay: a wait
    when it says to retry after a delay, else a refusal under its own code. The
    payload's own fields are read by `_stop_fields`."""
    waits, wait, code, message = _stop_fields(structured)
    if waits:
        return Pending(
            retry_after_s=float(wait) if wait is not None else BUSY_RETRY_AFTER_S, reason="busy"
        )
    return Refused(code=code, detail=str(message or "the refusal carried no message"), stage=stage)


# Whether a refusal says to retry after a delay, its wait, its code and its message,
# as `replay_stop` reads them.
type _StopFields = tuple[bool, float | None, str, object]


def _stop_fields(structured: Mapping[str, Any] | None) -> _StopFields:
    """Whether `structured` says to retry after a delay, its wait, code and message:
    field for field for a `RefusalEnvelope`, and as `_tolerant_stop_fields` reads any
    other payload."""
    envelope = RefusalEnvelope.read(structured)
    if envelope is None:
        return _tolerant_stop_fields(structured)
    return (
        envelope.retry_mode is RetryMode.RETRY_AFTER_DELAY,
        envelope.retry_after_s,
        str(envelope.code),
        envelope.message,
    )


def _tolerant_stop_fields(structured: Mapping[str, Any] | None) -> _StopFields:
    """`_stop_fields` of a payload of any shape: a missing code is `refusal_unreadable`,
    and a wait that is not a number none, so the replay waits `BUSY_RETRY_AFTER_S`."""
    body = structured or {}
    wait = body.get("retry_after_s")
    return (
        body.get("retry_mode") == _RETRY_AFTER_DELAY,
        wait if isinstance(wait, int | float) else None,
        str(body.get("code") or "refusal_unreadable"),
        body.get("message"),
    )


def _apis_stop(exc: LiveApisError, *, stage: Stage) -> _Stopped:
    if exc.retryable:
        return _Stopped(Pending(retry_after_s=BUSY_RETRY_AFTER_S, reason="busy"))
    return _Stopped(Refused(code=exc.code or "dfo_apis_refused", detail=str(exc), stage=stage))


def _worst(stops: Sequence[Pending | Refused]) -> _Stopped:
    """The one of `stops` that ends the replay: a refusal before a wait, and of two
    waits the longer."""
    refused = next((stop for stop in stops if isinstance(stop, Refused)), None)
    waits = [stop for stop in stops if isinstance(stop, Pending)]
    return _Stopped(refused or max(waits, key=lambda wait: wait.retry_after_s))


async def _all_or_stop[T](steps: Sequence[Awaitable[T]]) -> list[T]:
    """Run `steps` together to the end of each, and return their results.

    Every step finishes before one that stopped ends the replay, so dfo-apis'
    analysis runner holds what the others computed for the next call.

    Raises:
        _Stopped: A step stopped (`_worst` of those that did).
        Exception: A step failed with anything else, which is raised first.
    """
    results = await asyncio.gather(*steps, return_exceptions=True)
    stops: list[Pending | Refused] = []
    done: list[T] = []
    for result in results:
        if isinstance(result, _Stopped):
            stops.append(result.outcome)
        elif isinstance(result, BaseException):
            raise result
        else:
            done.append(result)
    if stops:
        raise _worst(stops)
    return done


def _rewritten(
    parameters: Mapping[str, Any], *, period: str, populations: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """`parameters` of a rolling op-spec on a new latest `period`: each literal a
    rolling reference governs becomes `period` at the reference's offset, and the
    overlay carries `populations`.

    Raises:
        _Stopped: `rolling_period_invalid` when an offset moves `period` to no period.
    """
    rewritten = copy.deepcopy(dict(parameters))
    overlay = rewritten[_ROLLING]
    overlay["population"] = [dict(population) for population in populations]
    try:
        for name, reference in overlay.items():
            if _is_rolling_ref(reference):
                rewritten[name] = shift_period(period, int(reference["offset"]))
        for predicate in rewritten.get("predicates", ()):
            reference = predicate.get(_ROLLING)
            if _is_rolling_ref(reference):
                predicate["value"] = shift_period(period, int(reference["offset"]))
    except (RollingError, FrameError) as exc:
        raise _Stopped(
            Refused(code="rolling_period_invalid", detail=str(exc), stage="anchor")
        ) from exc
    return rewritten


class _Replay:
    """One replay: the arguments of `replay_recipe`, and the frames found so far.
    Every method that cannot go on raises `_Stopped`."""

    def __init__(
        self,
        *,
        tree: Mapping[str, Any],
        roots: Sequence[MintRecord],
        deadline: CallDeadline,
        call_tool: CallTool,
        store: MaterialisationStore,
        apis: LiveApisClient,
        surface: str,
    ) -> None:
        self.tree = tree
        self.roots = roots
        self.deadline = deadline
        self.call_tool = call_tool
        self.store = store
        self.apis = apis
        self.surface = surface
        # The new frame of each minted root, by its index in `roots`.
        self.root_frames: dict[int, _Frame] = {}
        # Set for a rolling tree once its latest period is resolved.
        self.period: str | None = None
        self.anchor_key: str | None = None
        self.populations: Sequence[Mapping[str, Any]] = ()
        self._steps = asyncio.Semaphore(MAX_CONCURRENT_STEPS)
        # Each node's replay, by the node's RFC 8785 form, so a frame two slots
        # reach is computed once.
        self._nodes: dict[str, asyncio.Task[_Frame]] = {}

    def check_deadline(self) -> None:
        if self.deadline.remaining() <= 0:
            raise _Stopped(Pending(retry_after_s=RESUME_RETRY_AFTER_S, reason="deadline"))

    # Roots

    async def mint_roots(
        self,
        mint_root: MintRoot,
        *,
        mint_budget: CallBudget,
        read_only: bool,
        minted: Sequence[RootMint | None],
    ) -> None:
        """Mint the roots and keep each new frame in `root_frames`, by root index.
        A root the caller already minted for this replay (`minted`) is checked as
        a mint's answer is, with no mint sent.

        With `read_only`, as for replacement populations, whose period is taken
        over the roots the tree reads (`resolve_rolling`), only those are minted,
        so a root only a stored `anchor_roots` names cannot stop the replay.
        Otherwise every root is minted, the anchor's among them.

        The roots are minted one after another: data-mcp admits one mint at a time
        under a budget that does not wait out apis' synchronous mint
        (`data_mcp.get_data.ledger`), and would refuse a second sent beside the first.
        A root that stops the replay does not stop the mints after it, so every
        queued root is submitted by the first call.
        """
        read = read_roots(self.tree) if read_only else range(len(self.roots))
        given = minted or [None] * len(self.roots)
        frames: dict[int, _Frame] = {}
        stops: list[Pending | Refused] = []
        with use_call_budget(mint_budget):
            for index, (record, root_mint) in enumerate(zip(self.roots, given, strict=True)):
                if index not in read:
                    continue
                try:
                    frames[index] = await self._mint(record, mint_root, given=root_mint)
                except _Stopped as stopped:
                    stops.append(stopped.outcome)
        if stops:
            raise _worst(stops)
        self.root_frames = frames

    async def _mint(
        self, record: MintRecord, mint_root: MintRoot, *, given: RootMint | None
    ) -> _Frame:
        self.check_deadline()
        minted = given if given is not None else await mint_root(record, deadline=self.deadline)
        if isinstance(minted, QueuedOperation):
            raise _Stopped(Pending(retry_after_s=minted.retry_after_s, reason="mint_queued"))
        if isinstance(minted, ToolResult):
            raise _Stopped(replay_stop(minted.structured_content, stage="mint"))
        if (refused := minted_root_refusal(record, minted)) is not None:
            raise _Stopped(refused)
        if not await self._holds(minted.frame):
            # The mint confirmed the frame a moment ago, so the store has evicted
            # it since, and the next call mints it again.
            raise _Stopped(Pending(retry_after_s=RESUME_RETRY_AFTER_S, reason="busy"))
        return _Frame(ref=minted.frame, dataset=minted.dataset)

    async def _holds(self, ref: FrameRef) -> bool:
        """Whether the store holds a frame under `ref`."""
        try:
            held = await self.store.open(ref)
        except FrameExpired:
            return False
        except (FrameIntegrityError, FrameTooLarge) as exc:
            raise _Stopped(
                Refused(code="stored_frame_unusable", detail=str(exc), stage="mint")
            ) from exc
        return held is not None

    # The latest period

    def _populations(
        self, replacement: Sequence[Mapping[str, Any]] | None
    ) -> list[dict[str, Any]] | None:
        """The populations the latest period is taken over: `replacement` when
        given, else the one list every rolling op-spec of the tree carries. `None`
        for a tree with no rolling op-spec."""
        recorded: list[Any] = []
        for node in _derived_nodes(self.tree):
            overlay = node["op_spec"]["parameters"].get(_ROLLING)
            if isinstance(overlay, Mapping) and overlay.get("population") not in recorded:
                recorded.append(overlay.get("population"))
        if not recorded and replacement is None:
            return None
        if not recorded:
            raise _Stopped(
                Refused(
                    code="populations_not_applicable",
                    detail="replacement populations were given for a recipe with no rolling period",
                    stage="anchor",
                )
            )
        if replacement is not None:
            return canonical_populations(replacement)
        if len(recorded) > 1:
            raise _Stopped(
                Refused(
                    code="rolling_populations_differ",
                    detail="the recipe's rolling op-specs do not carry one population list",
                    stage="anchor",
                )
            )
        with refusing_walk(_anchor_refusal):
            return canonical_populations(recorded[0])

    async def resolve_rolling(self, replacement: Sequence[Mapping[str, Any]] | None) -> None:
        """Resolve the latest period of a rolling tree over the new roots. A tree
        with no rolling op-spec calls nothing."""
        populations = self._populations(replacement)
        if populations is None:
            return
        self.check_deadline()
        # The period is taken over only these roots, since a dataset joined beside
        # a rolling step does not move it (`dfo_analysis_engine.spec.rolling.rolling_roots`), unless
        # the tree names its anchor roots, as dfo-apis' runner reads them.
        # Replacement populations are built from the tree's own rolling roots
        # (`dfo_analysis_engine.spec.rolling.anchor_populations`), so the period is taken over those.
        anchors = (
            [root for node in _derived_nodes(self.tree) for root in node.get(_ANCHOR_ROOTS, ())]
            if replacement is None
            else []
        )
        if not all(
            _parameters_are_readable(node["op_spec"]["parameters"])
            for node in _derived_nodes(self.tree)
        ):
            raise _Stopped(
                Refused(
                    code="op_spec_invalid",
                    detail="the recipe's tree holds a predicate that is no object or a rolling reference without an integer offset",
                    stage="anchor",
                )
            )
        with refusing_walk(_anchor_refusal):
            walked = anchors or rolling_roots(self.tree)
        reached = [self.root_frames[node["root"]] for node in walked]
        roots = {(frame.ref.spec_id, frame.ref.content_version): frame for frame in reached}
        answer = await self.call_tool(
            name=RESOLVE_ANCHOR_TOOL,
            arguments={
                "populations": populations,
                "roots": [_pair(frame.ref) for frame in roots.values()],
            },
        )
        resolved = answer.structured_content or {}
        if answer.is_error:
            raise _Stopped(replay_stop(resolved, stage="anchor"))
        self.populations = populations
        self.period = resolved["period"]
        self.anchor_key = resolved["anchor_key"]

    # The tree

    async def frame_of(self, node: Mapping[str, Any]) -> _Frame:
        """The new frame of `node`, replayed once however many slots reach it.

        A node is known by its RFC 8785 form, since a tree the runner stored names
        no frame on its nodes: two slots reaching the same op-spec over the same
        inputs reach one frame.
        """
        if "root" in node:
            return self.root_frames[node["root"]]
        key = rfc8785.dumps(node).decode()
        if key not in self._nodes:
            # Every slot of this replay reaching the node joins this task, and no
            # one else does. Inside the work the replay's callers join
            # (`RollingCards`, `LiveRefresh`) the task copies that work's context:
            # no caller or turn, the replay's surface, and the work's own spans.
            # A replay run outside shared work starts its nodes in shared work of
            # its surface, so their calls still name no caller.
            self._nodes[key] = asyncio.create_task(
                self._derived(node),
                context=None if in_shared_work() else shared_work_context(surface=self.surface),
            )
        return await self._nodes[key]

    async def _derived(self, node: Mapping[str, Any]) -> _Frame:
        slots = list(node["inputs"])
        frames = dict(
            zip(
                slots,
                await _all_or_stop([self.frame_of(node["inputs"][slot]) for slot in slots]),
                strict=True,
            )
        )
        op_spec = node["op_spec"]
        parameters: Mapping[str, Any] = op_spec["parameters"]
        rolling = isinstance(parameters.get(_ROLLING), Mapping)
        if rolling:
            assert self.period is not None  # resolved before the walk for a rolling tree
            parameters = _rewritten(parameters, period=self.period, populations=self.populations)
        arguments: dict[str, Any] = {
            **parameters,
            **{slot: _pair(frame.ref) for slot, frame in frames.items()},
        }

        async with self._steps:
            self.check_deadline()
            if rolling:
                arguments["anchor_key"] = self.anchor_key
            # The stored parameters are the op-spec's; a compare's `on` is turned back
            # to the tool's direction, the one turn its tool applies, undone.
            answer = await self.call_tool(
                name=op_spec["verb"],
                arguments=tool_arguments(op_spec["verb"], arguments),
            )
        result = answer.structured_content or {}
        if answer.is_error:
            raise _Stopped(replay_stop(result, stage="verb"))
        return _Frame(
            ref=FrameRef(spec_id=result["spec_id"], content_version=result["content_version"])
        )


def _parsed(recipe: Mapping[str, Any]) -> tuple[Mapping[str, Any], list[MintRecord]]:
    """The recipe's tree and its roots' mint records.

    Raises:
        _Stopped: `recipe_not_migrated` for a recipe dfo-apis' recipe migration has
            not made canonical (`common.apis.recipe.recipe_migration`), whose roots may
            hold a request apis' mint refuses or a rendering their records cannot
            name; `recipe_frozen` for such a recipe whose body holds `frozen`, which
            the migration will not settle; `recipe_invalid` for a recipe of any other version, or one this
            build cannot read, one whose tree or `anchor_roots` names a root index
            outside `roots` or whose tree names an op outside `Verb` among them; and `root_rendering_ambiguous` for one with
            a root the migration marked `rendering_shared` true.
    """
    match recipe_migration(recipe):
        case "unmigrated":
            raise _Stopped(
                Refused(
                    code="recipe_not_migrated",
                    detail=(
                        "the recipe is a stored row dfo-apis' normalise-recipes "
                        "migration has not made canonical"
                    ),
                    stage="recipe",
                )
            )
        case "frozen":
            raise _Stopped(
                Refused(
                    code="recipe_frozen",
                    detail=(
                        "the recipe is a stored row dfo-apis' normalise-recipes "
                        f"migration cannot settle, accepted as frozen: {recipe['frozen']!r}"
                    ),
                    stage="recipe",
                )
            )
        case "invalid":
            raise _Stopped(
                Refused(
                    code="recipe_invalid",
                    detail=f"the recipe's schema version {recipe.get('schema_version')!r} "
                    f"is neither {RECIPE_SCHEMA_VERSION} nor "
                    f"{RECIPE_UNMIGRATED_SCHEMA_VERSION}",
                    stage="recipe",
                )
            )
    tree, roots = recipe.get("tree"), recipe.get("roots")
    if not isinstance(tree, Mapping) or not isinstance(roots, list) or "op_spec" not in tree:
        raise _Stopped(
            Refused(
                code="recipe_invalid",
                detail="the recipe is no recipe of a derived frame",
                stage="recipe",
            )
        )
    if not _indices_held(tree, count=len(roots)):
        raise _Stopped(
            Refused(
                code="recipe_invalid",
                detail="the recipe's tree names a root index its roots do not hold",
                stage="recipe",
            )
        )
    try:
        records = [read_mint_record(root) for root in roots]
    except ValidationError as exc:
        raise _Stopped(
            Refused(
                code="recipe_invalid",
                detail=f"a root of the recipe is no mint record: {exc.error_count()} error(s)",
                stage="recipe",
            )
        ) from exc
    if not all(_names_a_verb(node) for node in _derived_nodes(tree)):
        raise _Stopped(
            Refused(
                code="recipe_invalid",
                detail="the recipe's tree names an op that is no analysis verb",
                stage="recipe",
            )
        )
    if any(record.rendering_shared is True for record in records):
        raise _Stopped(
            Refused(
                code="root_rendering_ambiguous",
                detail=(
                    "a root of the recipe was copied from a store mint record whose pair "
                    "a summed and an unsummed read shared, so the record does not say "
                    "which the frame was"
                ),
                stage="recipe",
            )
        )
    return tree, records


# The verbs a recipe's tree may name, each an analysis-mcp tool replay calls by name.
_VERBS: Final = frozenset(verb.value for verb in Verb)


def _names_a_verb(node: Mapping[str, Any]) -> bool:
    """Whether the derived node `node`'s op-spec names an analysis verb, the one tool
    family replay calls."""
    op_spec = node.get("op_spec")
    verb = op_spec.get("verb") if isinstance(op_spec, Mapping) else None
    return isinstance(verb, str) and verb in _VERBS


def _indices_held(node: Any, *, count: int) -> bool:
    """Whether every `root` index the recipe tree `node` names, on its root nodes and in
    each `anchor_roots`, is a whole number below `count`."""

    def held(index: Any) -> bool:
        return type(index) is int and 0 <= index < count

    if not isinstance(node, Mapping):
        return False
    if "root" in node:
        return held(node["root"])
    anchors = node.get(_ANCHOR_ROOTS, [])
    inputs = node.get("inputs")
    return (
        isinstance(anchors, list)
        and all(isinstance(entry, Mapping) and held(entry.get("root")) for entry in anchors)
        and isinstance(inputs, Mapping)
        and all(_indices_held(child, count=count) for child in inputs.values())
    )


async def _final_recipe(frame: _Frame, *, replay: _Replay) -> dict[str, Any]:
    """The recipe dfo-apis' analysis runner stored with the replay's final frame.

    Raises:
        _Stopped: `recipe_unbuildable` for a frame dfo-apis holds no recipe for,
            and a dfo-apis failure as `_apis_stop` reads it.
    """
    try:
        stored = await replay.apis.read_recipe(
            spec_id=frame.ref.spec_id, content_version=frame.ref.content_version
        )
    except LiveApisError as exc:
        raise _apis_stop(exc, stage="recipe") from exc
    if stored is None:
        raise _Stopped(
            Refused(
                code="recipe_unbuildable",
                detail=(
                    f"dfo-apis holds no recipe for {frame.ref.spec_id}/{frame.ref.content_version}"
                ),
                stage="recipe",
            )
        )
    return dict(stored)


async def _replayed(
    recipe: Mapping[str, Any],
    *,
    replay: _Replay,
    populations: Sequence[Mapping[str, Any]] | None,
    mint_root: MintRoot,
    mint_budget: CallBudget,
    minted: Sequence[RootMint | None],
) -> Replayed:
    """`replay_recipe` for a parsed recipe, raising `_Stopped` where it returns
    `Pending` or `Refused`."""
    await replay.mint_roots(
        mint_root, mint_budget=mint_budget, read_only=populations is not None, minted=minted
    )
    await replay.resolve_rolling(populations)
    frame = await replay.frame_of(replay.tree)

    replayed = await _final_recipe(frame, replay=replay)
    changed = replayed["normal_form_hash"] != recipe.get("normal_form_hash")
    if changed and populations is None:
        # apis renders a card on a frame only when the two recipes share a
        # normal form, so this frame could be drawn by no card of the recipe.
        raise _Stopped(
            Refused(
                code="recipe_normal_form_changed",
                detail=(
                    f"the replayed recipe has the normal form {replayed['normal_form_hash']}, "
                    f"and the stored recipe {recipe.get('normal_form_hash')}"
                ),
                stage="recipe",
            )
        )
    roots = tuple(
        held.dataset if (held := replay.root_frames.get(index)) is not None else None
        for index in range(len(replay.roots))
    )
    return Replayed(frame=frame.ref, recipe=replayed, normal_form_changed=changed, roots=roots)


async def replay_recipe(
    recipe: Mapping[str, Any],
    *,
    deadline: CallDeadline,
    call_tool: CallTool,
    store: MaterialisationStore,
    apis: LiveApisClient,
    surface: str,
    populations: Sequence[Mapping[str, Any]] | None = None,
    mint_root: MintRoot = mint_recorded_root,
    mint_budget: CallBudget = EXTERNAL_CALL_BUDGET,
    minted: Sequence[RootMint | None] = (),
) -> Replayed | Pending | Refused:
    """Compute `recipe` again on current data on dfo-apis' analysis runner. See the
    module docstring for the steps.

    Args:
        recipe: A recipe as apis returns it from
            `GET /api/datasets/frames/{spec_id}/{content_version}/recipe`.
        deadline: When the replay must stop. It is read before each mint, each
            verb call and the anchor call: a step in flight runs to its own end, and
            a replay past the deadline returns `Pending`, its finished steps held by
            the runner.
        call_tool: Calls an analysis-mcp tool by name: the eight verbs and
            `resolve_anchor`.
        store: The process's materialisation store, `common.materialisation.stores.holder.get_store()`.
        apis: The apis client. `read_recipe` is called under the datasets
            principal.
        surface: The surface the replay serves, one of
            `common.service.caller.SHARED_SURFACES`, which its derived nodes' dfo-apis
            calls name with no caller (`common.service.caller.shared_work_context`):
            `studio` for a Studio card, `website` for a share the website
            refreshes.
        populations: Replaces the populations every rolling op-spec carries, for a
            card whose selection counts other series. The replayed recipe then has
            another `normal_form_hash`. Refused for a recipe with no rolling period.
        mint_root: Mints one recorded root again.
        mint_budget: Sizes each mint's steps inside `deadline`
            (`data_mcp.upstream.deadline.CallBudget`); its own `deadline_s` is not read.
        minted: One entry for each root, in `roots` order: the root as `mint_root`
            minted it a moment before, for this replay, so it is not minted
            twice, or `None` for a root to mint. Empty mints every root.

    Returns:
        `Replayed`, `Pending`, or `Refused`. Own refusal codes: `recipe_invalid`,
        `recipe_not_migrated`, `recipe_frozen`, `root_rendering_ambiguous`, `root_dataset_changed`,
        `stored_frame_unusable`, `populations_not_applicable`, `rolling_populations_differ`,
        `rolling_period_invalid`, `op_spec_invalid`, `recipe_unbuildable`, and
        `recipe_normal_form_changed`. A refusal of the engine's walk of the tree
        (`dfo_analysis_engine.spec.rolling.rolling_roots`) passes through under the
        engine's own code. Any other code is the mint's, the verb's or apis' own.

    Raises:
        LiveApisNotConfigured: `apis` has no datasets principal.
        ValueError: `minted` is neither empty nor one entry for each root, or the
            replay runs inside shared work of another surface than `surface`.
        Exception: Whatever `call_tool` raises when a call does not complete.
    """
    # Its calls would be logged under a surface it does not serve, so it raises
    # before it mints a root or calls a verb.
    if in_shared_work() and current_shared_surface() != surface:
        raise ValueError(
            f"a replay for the surface {surface!r} inside shared work of "
            f"{current_shared_surface()!r}"
        )
    try:
        tree, roots = _parsed(recipe)
        if minted and len(minted) != len(roots):
            raise ValueError(f"{len(minted)} root mints were given for {len(roots)} roots")
        replay = _Replay(
            tree=tree,
            roots=roots,
            deadline=deadline,
            call_tool=call_tool,
            store=store,
            apis=apis,
            surface=surface,
        )
        return await _replayed(
            recipe,
            replay=replay,
            populations=populations,
            mint_root=mint_root,
            mint_budget=mint_budget,
            minted=minted,
        )
    except _Stopped as stopped:
        return stopped.outcome


def _upstream_changed(answer: object) -> bool:
    """Whether `answer`, a replay's outcome or a mint's, refuses
    `upstream_version_changed`."""
    if isinstance(answer, Refused):
        return answer.code == ToolErrorCode.UPSTREAM_VERSION_CHANGED
    if isinstance(answer, ToolResult):
        body = answer.structured_content or {}
        return body.get("code") == ToolErrorCode.UPSTREAM_VERSION_CHANGED
    return False


async def retried_on_upstream_change[T](attempt: Callable[[int], Awaitable[T]]) -> T | Pending:
    """The answer of `attempt(n)`, sent for `n` from 0 until an answer does not
    refuse `upstream_version_changed`, a dataset that moved between a mint and
    its read. After `UPSTREAM_CHANGE_ATTEMPTS` such refusals the dataset is still
    moving, and the answer is a wait of `BUSY_RETRY_AFTER_S`. A replay and a
    root mint sent on their own (`harness.cards.rolling.cards`) share this policy."""
    for n in range(UPSTREAM_CHANGE_ATTEMPTS):
        answer = await attempt(n)
        if not _upstream_changed(answer):
            return answer
    return Pending(retry_after_s=BUSY_RETRY_AFTER_S, reason="busy")


def minted_root_refusal(record: MintRecord, minted: RootMint) -> Refused | None:
    """`root_dataset_changed` when the mint `minted` of the root `record` names
    another dataset than the record, else `None`."""
    if minted.dataset.spec_id == record.dataset.spec_id:
        return None
    return Refused(
        code="root_dataset_changed",
        detail=(
            f"minting {record.dataset.spec_id} with its recorded scope now "
            f"names the dataset {minted.dataset.spec_id}"
        ),
        stage="mint",
    )


def recipe_refusal(recipe: Mapping[str, Any]) -> Refused | None:
    """The refusal `replay_recipe` gives `recipe` before any mint, or `None`:
    `recipe_not_migrated`, `recipe_frozen`, `recipe_invalid`, or
    `root_rendering_ambiguous` (`_parsed`). A caller that mints a recipe's
    root on its own checks this first, as the replay does."""
    try:
        _parsed(recipe)
    except _Stopped as stopped:
        assert isinstance(stopped.outcome, Refused)  # `_parsed` stops only with a refusal
        return stopped.outcome
    return None


async def runner_execution_identity(apis: LiveApisClient) -> ExecutionIdentity | None:
    """The execution identity dfo-apis' analysis runner computes with, as apis'
    capabilities document names it (`LiveApisClient.analysis_execution_identity`).

    `None` when apis names none, cannot be read, or names one that is not an
    `ExecutionIdentity`, which is logged. A caller then predicts no pair or replay
    key the runner would mint.
    """
    named = await apis.analysis_execution_identity()
    if named is None:
        return None
    try:
        return ExecutionIdentity(**named)
    except ValidationError:
        logger.warning("dfo-apis names an execution identity of fields %s", sorted(named))
        return None
