"""The client of dfo-apis' analysis runner, where every verb and `resolve_anchor`
computes.

`run_tree` posts a request tree (`runner_tree`), with a rolling call's anchor
roots, to `POST /api/datasets/analysis`, and `find_anchor` posts roots and
populations to `POST /api/datasets/analysis/anchor`. Each returns the runner's
answer, or the `ToolRefusal` its reply maps to:

- 200 from the analysis route is the stored frame's ref and the `summary` of
  the call (`summary.VerbSummary`), with each dataset version the runner read
  summed over its StatVars (`stat_vars_summed`) and each warning the runner
  raised for the whole answer (`warnings`, `result.AnalysisWarning`), whichever
  step of the tree it holds for. A warning code this service does not name is
  kept as stated. From the anchor route it is `AnchorAnswer`.
- 202 is a root dataset still building, `ToolRefusal.analysis_pending` with the
  runner's `retry_after_s`.
- A problem document keeps the runner's `code`, `detail`, `fix` and
  `retry_mode`, a code this service defines no factory for included, except that
  `place_levels_mixed` is written again from its `fix`
  (`ToolRefusal.place_levels_mixed`), and `compare_no_key_matched` and
  `sum_of_no_key_matched` from theirs (`ToolRefusal.paired_no_key_matched`), so
  each message names this service's calls and their `on` direction. Under
  `rolling: "tree"`, a derived input with no stored recipe (`recipe_not_found`)
  is `rolling_reanchor_unavailable`, since it cannot be computed again under the
  tree's latest year. A root the
  runner cannot read (`snapshot_not_found`, `recipe_not_found`,
  `artifact_expired`) is, in this order: the caller's own frame refs read as
  that root, not held or aged out (`ToolRefusal.frames_lost`, which names
  every side read from it); a root of a rolling call's anchor record,
  `rolling_anchor_unresolved` with `anchor_root_lost`, since the record must
  be resolved again; or a root behind a derived (`ops_`) input, which the
  runner computes again from its stored recipe, so that input is
  `derived_input_unrecoverable`. The refusal names only the derived inputs
  whose manifest lists the root, and every one when a manifest cannot be read.
  A root node that pins its file (`runner_tree.root_node`) refuses with a `fix`
  naming `call: "fetch"`, which names the request's pinned nodes
  (`_pinned_refusal`, `_named_pins`): the node of the file and version it names,
  the nodes of the version it names, or, naming its dataset alone, every pinned
  node of that dataset when they share one version. The caller's frames read from
  those nodes, with every frame of their version when the version is lost, are
  `ToolRefusal.frame_file_gone` for `artifact_expired`, since
  `get_data` names the frame by the file linked now, `frame_not_held` for
  `snapshot_not_found` and `frame_revoked` for `snapshot_revoked`, each saying
  to call `get_data`; an anchor root alone is `anchor_root_lost`. A pinned fix
  that names no pinned node, or a dataset whose pinned nodes span versions, maps
  as an unpinned root's refusal does, below.
  `over_ceiling` is `frame_too_large`, and a busy runner's retryable
  `service_unavailable` keeps its code with a delay. A code this service
  defines for its own failures (`_LOCAL_CODES`) is `upstream_error` naming it.
  `RUNNER_CODES` is every code the code registry (`dfo_spec_kit.registry`) maps
  to the analysis route. A code outside it passes through too, and is logged.
  A code passed through that the runner answered with a 5xx is the runner's own
  failure, and its `fix.kind` says so (`common.mcp.refusal.SERVICE_FAILURE`).
- An answer outside that contract, an unreachable dfo-apis, a timeout and a
  failed credential are `upstream_error`, the last three retryable.

A rolling call's answer is checked against its anchor record (`Anchor`): every
root the answer's ref names must be one the record was resolved over, else the
call refuses `rolling_anchor_unresolved` with `root_not_in_record`. The runner
takes the latest period over the anchor roots and checks the literals against
it, so a call over data the record never saw would otherwise compute a window
that ends at another dataset's latest period. The ref's roots are the roots
the runner read, those behind a derived input and the anchor roots included,
so the check covers a derived input as it covers a fetched frame. A root the
runner read as a rendering of its own version, such as the sum of a dataset of
several StatVars, names that rendering, and the answer's `derived_roots` names
the dataset version the sum read: the root is covered when that version is one
the record was resolved over, and a sum of another version refuses as other
data does. dfo-apis names no base for a party-totals cut, which can drop
periods, so a cut root is covered only by its own pair.

`replay_derived` asks the runner to compute a derived frame again from its stored
recipe with `latest: true`, which reads its roots at their datasets' current
versions, and returns the pair it computed (`common.apis.derived_replay`, which
presentation-mcp shares). A call whose derived input lost a
root sends the replayed pair in its place (`tool_pipeline.run_on_runner`). Every
other call sends `latest: false`, reading each root at the version it names.

A call with relative years states no anchor record: the runner fills them from
the latest year of the call's whole tree and answers each with its literal
(`resolved_periods`). A public call over a derived input sends `rolling: "tree"`,
so the input's own rolling years follow that one latest year too, and the
summary names each input that took another year alone (`run_tree`).

`read_graph_nodes` reads one batch of graph nodes from `POST /api/graph/nodes`,
which names a digest's breakdown and entity cells (`common.reading.breakdown_labels`).

`read_derived_manifest` and `read_derived_file` read a frame the runner stored,
by its `ops_` pair, from `GET /api/datasets/derived/{spec_id}/{content_version}`
and its `/file`, for a caller that needs its recipe or its rows. Each raises
`DerivedUnread` naming the problem document's code. A read waits
`derived_read_timeout_s`, far less than a compute call's
`analysis_runner_timeout_s`, so a stalled dfo-apis fails a read in seconds.

Every call carries the Cloud Run ID token (`common.apis.auth`) and the headers
that name its caller (`common.service.caller.vouched_caller_headers`), which hold when
this process has the caller principal. For an `ip:` or `user:` caller the website named,
they are `x-dfo-caller-principal`, `x-dfo-caller`, `x-dfo-surface: mcp`, and
`x-dfo-user-agent`, the whole User-Agent clipped to 256 characters, and
`x-dfo-mcp-client`, the name in the client's `clientInfo` when the call carries
one. For a harness `conversation:` caller they are the principal, the caller, and the
Studio turn's id as `x-dfo-turn` when the harness names one. For shared work
they are the principal and `x-dfo-surface` as the surface the work serves.
dfo-apis resolves them as it does the website's own calls
(`dfo_platform.caller.resolve_caller`).
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Any

import httpx2
from common.apis.auth import ApisAuthError, AuthProvider, apis_auth_provider
from common.apis.derived_replay import (
    ANALYSIS_PATH,
    DEFAULT_RETRY_AFTER_S,
    ReplayBusy,
    ReplayFailed,
    ReplayPending,
    busy,
    pending,
)
from common.apis.derived_replay import problem_json as _json
from common.apis.derived_replay import replay_derived as _replay
from common.apis.derived_replay import retry_after_s as _retry_after_s
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.anchor_record import LeftOutSeries
from common.mcp.refusal import SERVICE_FAILURE, RetryMode
from common.reading.breakdown_labels import NODES_PATH, NODES_READ_TIMEOUT_S
from common.service.caller import vouched_caller_headers
from common.service.holder import Holder
from dfo_frame_grammar import shift_period
from dfo_spec_kit.registry import REGISTRY
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from analysis_mcp.errors.refusal import ToolErrorCode, ToolRefusal
from analysis_mcp.settings import Settings
from analysis_mcp.summary.models import RecomputedInput, ResolvedPeriod, Rolling, VerbSummary
from analysis_mcp.summary.result import AnalysisWarning, StatVarsSummed

logger = logging.getLogger(__name__)

ANCHOR_PATH = "/api/datasets/analysis/anchor"
DERIVED_PATH = "/api/datasets/derived/{spec_id}/{content_version}"
DERIVED_FILE_PATH = f"{DERIVED_PATH}/file"
# The derived file query that answers the frame's rows as one Parquet file.
DERIVED_FILE_QUERY: Mapping[str, str] = {"format": "parquet", "bundle": "false"}

# Codes this service defines for its own failures. A runner reply that carries one
# is `upstream_error` naming it.
_LOCAL_CODES = frozenset(
    {
        ToolErrorCode.FRAME_NOT_HELD,
        ToolErrorCode.FRAME_EXPIRED,
        ToolErrorCode.FRAME_INTEGRITY_FAILED,
        ToolErrorCode.DERIVED_INPUT_UNRECOVERABLE,
        ToolErrorCode.ROLLING_REANCHOR_UNAVAILABLE,
        ToolErrorCode.SERVICE_UNAVAILABLE,
        ToolErrorCode.UPSTREAM_ERROR,
        ToolErrorCode.INTERNAL_ERROR,
    }
)
# The mode of each runner code whose meaning `retryable` does not carry, as data-mcp
# gives the same code. dfo-apis renders it through its problem envelope, with
# `retryable` and no `retry_mode`: `upstream_version_changed` (503, retryable), the
# source refreshed while the run read it. Waiting reads the same moved data; the same
# request sent again at once reads the refreshed version. `member_not_resolvable` keeps
# the mode `retryable` gives it: dfo-apis marks it retryable when a second member walk
# can settle members the first left unsettled (`retry_after_delay`), and not otherwise
# (`do_not_retry`).
_FIXED_MODES: Mapping[str, RetryMode] = {
    "upstream_version_changed": RetryMode.REFRESH_THEN_RETRY,
}
# The endpoint the code registry maps the analysis route's refusals to.
ANALYSIS_ENDPOINT = "datasets.analysis"
# The registry channel of a refusal body; the analysis route's warnings, such as
# `reporters_summed`, map to the same endpoint on `manifest_warning`.
_REFUSAL_CHANNEL = "problem_details"
# Every code the analysis route may refuse with (`dfo_spec_kit.registry`).
RUNNER_CODES = frozenset(
    entry.code
    for entry in REGISTRY
    if any(
        mapping.endpoint == ANALYSIS_ENDPOINT and mapping.channel == _REFUSAL_CHANNEL
        for mapping in entry.mappings
    )
)
_TOOL_CODES = frozenset(ToolErrorCode)
_UNHELD_ROOT_CODES = frozenset({"snapshot_not_found", "recipe_not_found"})
_EXPIRED_ROOT_CODE = "artifact_expired"
_ROOT_CODES = _UNHELD_ROOT_CODES | {_EXPIRED_ROOT_CODE}
_RECIPE_MISSING_CODE = "recipe_not_found"
# What dfo-apis answers when it cannot serve a Spec root. These refusals carry no `fix`.
_SPEC_ROOT_CODES = _ROOT_CODES | {"spec_not_found"}
_OVER_CEILING_CODE = "over_ceiling"
# The `fix.call` of a refused root that pins a file (dfo-apis `analysis.pin_fix`). Only a
# replaced file's fix names the `content_version` and `artifact_digest` it pinned; every
# other names the dataset alone.
_PIN_FIX_CALL = "fetch"
_REVOKED_CODE = "snapshot_revoked"
# The codes a root that pins a file refuses with a fetch.
_PINNED_ROOT_CODES = frozenset({"snapshot_not_found", _EXPIRED_ROOT_CODE, _REVOKED_CODE})
# The refusals of a paired `compare` or `sum_of`, written again in the tools' terms.
_PAIRED_NO_KEY_CODES = frozenset(
    {ToolErrorCode.COMPARE_NO_KEY_MATCHED, ToolErrorCode.SUM_OF_NO_KEY_MATCHED}
)
_RESPONSE_INVALID = "response_invalid"

# An answer's `stat_vars_summed`, one entry per dataset version read summed.
_STAT_VARS_SUMMED: TypeAdapter[tuple[StatVarsSummed, ...]] = TypeAdapter(tuple[StatVarsSummed, ...])
# An answer's `warnings`, each raised for the whole answer.
_WARNINGS: TypeAdapter[tuple[AnalysisWarning, ...]] = TypeAdapter(tuple[AnalysisWarning, ...])
# An answer's `resolved_periods`, one entry per relative period of the recipe.
_RESOLVED_PERIODS: TypeAdapter[tuple[ResolvedPeriod, ...]] = TypeAdapter(
    Annotated[tuple[ResolvedPeriod, ...], Field(min_length=1)]
)

type Pair = tuple[str, str]
# The caller's frame refs each root pair of a request stands for: two sides
# fetched from one dataset version with different options share one root.
type RefsByRoot = Mapping[Pair, tuple[FrameRef, ...]]
# A root node that pins its file: its `spec_id`, `content_version` and `artifact_digest`.
type Pin = tuple[str, str, str]
# The caller's frame refs each pinned root node of a request stands for, by its pin.
type RefsByPin = Mapping[Pin, tuple[FrameRef, ...]]


def node_pin(node: Mapping[str, Any]) -> Pin | None:
    """The pin of the root node `node` (`runner_tree.root_node`), `None` for one that
    pins no file."""
    digest = node.get("artifact_digest")
    if not isinstance(digest, str):
        return None
    return (node["spec_id"], node["content_version"], digest)


@dataclass(frozen=True, kw_only=True)
class Anchor:
    """The anchor record a rolling call is checked against: its `key`, the root
    node of each of its roots (`nodes`), sent as the request's `anchor_roots`, and
    the pair each node names (`pairs`)."""

    key: str
    nodes: tuple[dict[str, Any], ...]
    pairs: frozenset[Pair]

    @property
    def pins(self) -> tuple[Pin, ...]:
        """The pin of each node that pins its file (`node_pin`)."""
        return tuple(pin for node in self.nodes if (pin := node_pin(node)) is not None)


class AnchorAnswer(BaseModel):
    """The anchor route's answer, with the latest `period`, its `rule`, and each series
    that holds no value at it, its `root` the index of its population."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    period: str
    rule: str
    left_out: tuple[LeftOutSeries, ...] = ()


class RunnerClient:
    """One HTTP client for dfo-apis' analysis routes."""

    def __init__(
        self,
        *,
        base_url: str,
        timeout_s: float,
        read_timeout_s: float,
        caller_principal: str | None,
        auth: AuthProvider,
        transport: httpx2.AsyncBaseTransport | None = None,
    ) -> None:
        self._client = httpx2.AsyncClient(base_url=base_url, timeout=timeout_s, transport=transport)
        self._read_timeout_s = read_timeout_s
        self._caller_principal = caller_principal
        self._auth = auth

    async def post(
        self, path: str, body: Mapping[str, Any], *, timeout_s: float | None = None
    ) -> httpx2.Response | ToolRefusal:
        """POST `body` to `path`, or the retryable refusal for a call that got no answer.
        A `timeout_s` bounds this call in place of the compute call's timeout."""
        if timeout_s is not None:
            return await self._send("POST", path, json=body, timeout=timeout_s)
        return await self._send("POST", path, json=body)

    async def get(
        self, path: str, *, params: Mapping[str, str] | None = None
    ) -> httpx2.Response | ToolRefusal:
        """GET `path` within the read timeout, or the retryable refusal for a call
        that got no answer."""
        return await self._send("GET", path, params=params, timeout=self._read_timeout_s)

    async def _send(self, method: str, path: str, **request: Any) -> httpx2.Response | ToolRefusal:
        try:
            headers = {**vouched_caller_headers(self._caller_principal), **(await self._auth())}
            return await self._client.request(method, path, headers=headers, **request)
        except ApisAuthError as exc:
            detail = f"no dfo-apis credential: {exc}"
        except httpx2.TimeoutException:
            detail = "dfo-apis did not answer in time"
        except httpx2.TransportError as exc:
            detail = f"dfo-apis is unreachable: {type(exc).__name__}"
        logger.warning("dfo-apis call to %s failed: %s", path, detail)
        return ToolRefusal.upstream_error(
            upstream_code=None,
            detail=detail,
            retry_after_s=DEFAULT_RETRY_AFTER_S,
            service_failure=True,
        )

    async def aclose(self) -> None:
        await self._client.aclose()


def _default_client() -> RunnerClient:
    settings = Settings()
    principal = settings.dfo_caller_principal
    return RunnerClient(
        base_url=settings.dfo_apis_url,
        timeout_s=settings.analysis_runner_timeout_s,
        read_timeout_s=settings.derived_read_timeout_s,
        caller_principal=None if principal is None else principal.get_secret_value(),
        auth=apis_auth_provider(base_url=settings.dfo_apis_url),
    )


def _build() -> RunnerClient:
    # `_default_client` is looked up on each build, so a test can replace it.
    return _default_client()


runner_holder: Holder[RunnerClient] = Holder(default_factory=_build)


def _unusable(detail: str) -> ToolRefusal:
    return ToolRefusal.upstream_error(
        upstream_code=_RESPONSE_INVALID, detail=detail, retry_after_s=None, service_failure=True
    )


def _pairs(roots: object) -> frozenset[Pair] | None:
    """The pair of each root in `roots`, a JSON list of `{spec_id, content_version}`
    objects, or `None` when it is not one."""
    if not isinstance(roots, list):
        return None
    pairs: set[Pair] = set()
    for root in roots:
        if not isinstance(root, Mapping):
            return None
        spec_id, content_version = root.get("spec_id"), root.get("content_version")
        if not isinstance(spec_id, str) or not isinstance(content_version, str):
            return None
        pairs.add((spec_id, content_version))
    return frozenset(pairs)


async def _manifest_roots(ref: FrameRef) -> frozenset[Pair] | None:
    """The root pairs the manifest of the derived frame `ref` lists, or `None` when
    it cannot be read."""
    try:
        manifest = await read_derived_manifest(ref)
    except DerivedUnread:
        return None
    return _pairs(manifest.get("roots"))


async def _derived_inputs_over(root: Pair, refs_by_root: RefsByRoot) -> list[dict[str, str]]:
    """The derived (`ops_`) inputs the request sent that were computed from `root`:
    each whose manifest lists it, or that cannot be told apart. A lone derived input
    is the one, and reads nothing."""
    derived = [
        ref for refs in refs_by_root.values() for ref in refs if ref.spec_id.startswith("ops_")
    ]
    if len(derived) > 1:
        async with asyncio.TaskGroup() as group:
            reads = [group.create_task(_manifest_roots(ref)) for ref in derived]
        over = [
            ref
            for ref, read in zip(derived, reads, strict=True)
            if (roots := read.result()) is None or root in roots
        ]
        derived = over or derived
    return [ref.model_dump() for ref in derived]


def _named_pins(fix: Mapping[str, Any], pins: Sequence[Pin]) -> list[Pin]:
    """The pins of `pins` the fix of a pinned root's refusal names. A fix naming a file
    (`analysis.PinnedFileReplaced`) names the pin of that file at its version, and one
    naming a version names that version's pins. A fix naming its dataset alone names
    the dataset's pins when they share one version, and none when they span several,
    since the fix cannot say which version it refused."""
    spec_id = fix.get("spec_id")
    if "artifact_digest" in fix:
        named = (spec_id, fix.get("content_version"), fix["artifact_digest"])
        return [pin for pin in pins if pin == named]
    if "content_version" in fix:
        return [pin for pin in pins if pin[:2] == (spec_id, fix["content_version"])]
    of_dataset = [pin for pin in pins if pin[0] == spec_id]
    return of_dataset if len({pin[1] for pin in of_dataset}) == 1 else []


def _pinned_refusal(
    code: str,
    fix: Mapping[str, Any],
    *,
    refs_by_pin: RefsByPin,
    refs_by_root: RefsByRoot,
    anchor: Anchor | None,
) -> ToolRefusal | None:
    """The refusal of a root that pins its file, for the pinned nodes of the request the
    runner's `fix` names (`_named_pins`), among the caller's frames and the anchor roots:
    the frames read from them, and for a version not stored or taken down every other
    frame read from that version too, else the anchor record, `None` when the fix names no
    pinned node, which `refusal_for` then maps as an unpinned root's. A frame whose file
    was replaced or aged out is `frame_file_gone`, since `get_data` names it by the file
    linked now, one whose version is not stored `frame_not_held`, and one whose version
    was taken down `frame_revoked`, each saying to call `get_data`."""
    anchor_pins = anchor.pins if anchor is not None else ()
    named = _named_pins(fix, (*refs_by_pin, *anchor_pins))
    refs: list[FrameRef] = []
    for pin in named:
        refs.extend(ref for ref in refs_by_pin.get(pin, ()) if ref not in refs)
    if code != _EXPIRED_ROOT_CODE:
        # The whole version is lost, so every frame read from it is, pinned or not.
        for spec_id, content_version, _ in named:
            held = refs_by_root.get((spec_id, content_version), ())
            refs.extend(ref for ref in held if ref not in refs)
    if refs:
        frame_refs = [ref.model_dump() for ref in refs]
        if code == _REVOKED_CODE:
            return ToolRefusal.frames_revoked(frame_refs=frame_refs)
        return ToolRefusal.frames_lost(
            frame_refs=frame_refs, expired=code == _EXPIRED_ROOT_CODE, pinned=True
        )
    if anchor is not None and (anchored := [pin for pin in named if pin in anchor_pins]):
        spec_id, content_version, _ = anchored[0]
        return _anchor_root_lost(anchor, (spec_id, content_version), code)
    return None


def _anchor_root_lost(anchor: Anchor, root: Pair, code: str) -> ToolRefusal:
    spec_id, content_version = root
    return ToolRefusal.rolling_anchor_unresolved(
        detail="anchor_root_lost",
        reason=(
            f"the record under {anchor.key} was resolved over the data {spec_id}, "
            f"{content_version}, which the analysis service no longer holds ({code})"
        ),
        context={
            "anchor_key": anchor.key,
            "root": {"spec_id": spec_id, "content_version": content_version},
        },
    )


async def refusal_for(
    response: httpx2.Response,
    *,
    refs_by_root: RefsByRoot,
    refs_by_pin: RefsByPin | None = None,
    spec_roots: Collection[str] = (),
    anchor: Anchor | None = None,
    tree_rolling: bool = False,
) -> ToolRefusal:
    """The refusal a runner's non-2xx `response` maps to. See the module docstring.

    `refs_by_root` maps each root pair the request named as a frame to the
    caller's frame refs, `refs_by_pin` each pinned root node among them by its pin
    (`node_pin`), `spec_roots` are the Specs it sent alone, `anchor` is a
    rolling call's anchor record, and `tree_rolling` says the request sent
    `rolling: "tree"`.
    """
    problem = _json(response)
    if problem is None or not isinstance(problem.get("code"), str):
        return ToolRefusal.upstream_error(
            upstream_code=None,
            detail=f"dfo-apis answered {response.status_code} with no problem document",
            retry_after_s=_retry_after_s(response) if response.status_code >= 500 else None,
            service_failure=True,
        )
    code: str = problem["code"]
    detail = str(problem.get("detail") or problem.get("title") or code)
    given = problem.get("fix")
    fix: dict[str, Any] = dict(given) if isinstance(given, Mapping) else {}
    retryable = problem.get("retryable") is True
    root: Pair = (str(fix.get("spec_id")), str(fix.get("content_version")))
    if (
        fix.get("call") == _PIN_FIX_CALL
        and code in _PINNED_ROOT_CODES
        and (
            pinned := _pinned_refusal(
                code,
                fix,
                refs_by_pin=refs_by_pin or {},
                refs_by_root=refs_by_root,
                anchor=anchor,
            )
        )
        is not None
    ):
        refusal = pinned
    elif code == ToolErrorCode.PLACE_LEVELS_MIXED and isinstance(fix.get("column"), str):
        refusal = _place_levels_mixed(fix)
    elif code in _PAIRED_NO_KEY_CODES and response.status_code < 500:
        refusal = ToolRefusal.paired_no_key_matched(code=ToolErrorCode(code), fix=fix)
    elif (
        tree_rolling
        and code == _RECIPE_MISSING_CODE
        and root[0].startswith("ops_")
        and (refs := refs_by_root.get(root))
    ):
        refusal = ToolRefusal.rolling_reanchor_unavailable(
            frame_refs=[ref.model_dump() for ref in refs]
        )
    elif code in _ROOT_CODES and (refs := refs_by_root.get(root)):
        refusal = ToolRefusal.frames_lost(
            frame_refs=[ref.model_dump() for ref in refs], expired=code == _EXPIRED_ROOT_CODE
        )
    elif (
        code in _SPEC_ROOT_CODES and spec_roots and (root[0] in spec_roots or "spec_id" not in fix)
    ):
        refusal = ToolRefusal.bare_frames_lost(
            spec_ids=sorted(spec_roots), expired=code == _EXPIRED_ROOT_CODE
        )
    elif code in _ROOT_CODES and anchor is not None and root in anchor.pairs:
        refusal = _anchor_root_lost(anchor, root, code)
    elif code in _ROOT_CODES and (derived := await _derived_inputs_over(root, refs_by_root)):
        refusal = ToolRefusal.derived_input_root_lost(
            frame_refs=derived, root=fix, upstream_code=code
        )
    elif code == _OVER_CEILING_CODE:
        refusal = ToolRefusal(code=ToolErrorCode.FRAME_TOO_LARGE, message=detail, fix=fix)
    elif (refused := busy(response)) is not None:
        refusal = _busy(refused)
    elif code in _LOCAL_CODES:
        refusal = ToolRefusal.upstream_error(
            upstream_code=code,
            detail=detail,
            retry_after_s=_retry_after_s(response) if retryable else None,
            # A problem the runner answered with a 5xx is its own failure.
            service_failure=response.status_code >= 500,
            fix=fix,
        )
    else:
        refusal = _passed_through(problem, code=code, detail=detail, fix=fix, response=response)
    return refusal


def _stated_mode(stated: object, *, code: str) -> RetryMode | None:
    """The `RetryMode` a runner refusal states, or `None` when it states none or
    one this service does not hold, which is logged."""
    if stated is None:
        return None
    if isinstance(stated, str):
        try:
            return RetryMode(stated)
        except ValueError:
            pass
    logger.warning(
        "dfo-apis refused %s with retry_mode %r, which this service does not hold", code, stated
    )
    return None


def _passed_through(
    problem: Mapping[str, Any],
    *,
    code: str,
    detail: str,
    fix: dict[str, Any],
    response: httpx2.Response,
) -> ToolRefusal:
    """The runner's refusal as it wrote it: its `code`, `detail`, `fix` and the
    `retry_mode` its problem document states. A code missing from `RUNNER_CODES` is
    logged, since the registry the client pins does not know it. A document with no
    `retry_mode`, or one stating a mode `RetryMode` does not hold, which is logged,
    takes the mode `_FIXED_MODES` gives its code, else `retry_after_delay` when it is
    `retryable`, else the mode this service gives a code it defines. Only a
    `retry_after_delay` refusal carries `retry_after_s`. A refusal the runner
    answered with a 5xx is its own failure, and its `fix.kind` is
    `SERVICE_FAILURE`, which a harness reads on any code."""
    if code not in RUNNER_CODES:
        logger.warning("dfo-apis refused with %s, a code the code registry does not hold", code)
    retryable = problem.get("retryable") is True
    mode = _stated_mode(problem.get("retry_mode"), code=code) or _FIXED_MODES.get(code)
    if mode is None and retryable:
        mode = RetryMode.RETRY_AFTER_DELAY
    delayed = mode is RetryMode.RETRY_AFTER_DELAY
    return ToolRefusal(
        code=ToolErrorCode(code) if code in _TOOL_CODES else code,
        message=detail,
        fix={**fix, "kind": SERVICE_FAILURE} if response.status_code >= 500 else fix,
        retry_after_s=_retry_after_s(response) if delayed else None,
        runner_retry_mode=mode,
    )


def _place_levels_mixed(fix: Mapping[str, Any]) -> ToolRefusal:
    """The runner's `place_levels_mixed`, written from its `fix` as this service
    writes it, so its message names the call this service's tools take."""
    whole_class = fix.get("whole_class")
    whole_total = fix.get("whole_total")
    return ToolRefusal.place_levels_mixed(
        column=fix["column"],
        types=[str(cell) for cell in fix.get("types") or ()],
        whole_total=whole_total if isinstance(whole_total, str) else None,
        whole_class=whole_class if isinstance(whole_class, str) else None,
        member_count=int(fix.get("member_count") or 0),
        members=[str(member) for member in fix.get("example_members") or ()],
    )


def _busy(refused: ReplayBusy) -> ToolRefusal:
    wait = refused.retry_after_s
    return ToolRefusal(
        code=ToolErrorCode.SERVICE_UNAVAILABLE,
        message=f"The analysis service is busy: {refused.detail}. Retry after {wait:.1f}s.",
        fix={"service": "dfo-apis"},
        retry_after_s=wait,
    )


def _pending(response: httpx2.Response) -> ToolRefusal:
    return _pending_refusal(pending(response))


def _pending_refusal(waiting: ReplayPending) -> ToolRefusal:
    return ToolRefusal.analysis_pending(
        retry_after_s=waiting.retry_after_s, operations=list(waiting.operations)
    )


def _ref_roots(body: Mapping[str, Any]) -> frozenset[Pair] | None:
    """The root pairs every member of a ready answer's ref names, or `None` when the
    answer holds no such ref."""
    ref = body.get("ref")
    members = ref.get("members") if isinstance(ref, Mapping) else None
    if not isinstance(members, list) or not members:
        return None
    pairs: set[Pair] = set()
    for member in members:
        roots = _pairs(member.get("roots")) if isinstance(member, Mapping) else None
        if roots is None:
            return None
        pairs |= roots
    return frozenset(pairs)


def _derived_bases(body: Mapping[str, Any]) -> dict[Pair, str] | None:
    """The dataset version each root of the ready answer `body` read as a rendering of
    its own derives from, by the pair the root names (`derived_roots`), or `None` when
    the answer states them outside the contract. An answer with none states an empty
    list or, from a dfo-apis that predates it, no field."""
    derived = body.get("derived_roots", [])
    if not isinstance(derived, list):
        return None
    bases: dict[Pair, str] = {}
    for root in derived:
        if not isinstance(root, Mapping):
            return None
        fields = (root.get(key) for key in ("spec_id", "content_version", "base_content_version"))
        spec_id, content_version, base = fields
        if not all(isinstance(field, str) for field in (spec_id, content_version, base)):
            return None
        bases[spec_id, content_version] = base
    return bases


def _uncovered(body: Mapping[str, Any], anchor: Anchor) -> ToolRefusal | None:
    """The refusal for a ready answer `body` that read a root `anchor`'s record was
    not resolved over. A root read as a rendering of its own version, a groupby sum
    or a party-totals cut, is covered when the version it derives from is one the
    record was resolved over. See the module docstring."""
    roots = _ref_roots(body)
    if roots is None:
        return _unusable("the analysis answer names no roots")
    bases = _derived_bases(body)
    if bases is None:
        return _unusable("the analysis answer's derived_roots do not fit this service")
    uncovered = sorted(
        (spec_id, content_version)
        for spec_id, content_version in roots - anchor.pairs
        if (spec_id, bases.get((spec_id, content_version))) not in anchor.pairs
    )
    if not uncovered:
        return None
    spec_id, content_version = uncovered[0]
    return ToolRefusal.rolling_anchor_unresolved(
        detail="root_not_in_record",
        reason=(
            f"the call read the data {spec_id}, {content_version}, which the record was "
            "not resolved over"
        ),
        context={
            "anchor_key": anchor.key,
            "root": {"spec_id": spec_id, "content_version": content_version},
        },
    )


def _unread_summary(exc: ValidationError | KeyError) -> str:
    """What of a summary did not fit: the place of its first field error, or the
    verb no facts model reads."""
    if isinstance(exc, KeyError):
        return f"no facts model reads the verb {exc.args[0]!r}"
    error = exc.errors()[0]
    place = ".".join(str(part) for part in error["loc"]) or "summary"
    code = (error.get("ctx") or {}).get("code")
    return f"{place}: {error['msg']}" if code is None else f"{place}: {error['msg']} ({code})"


async def run_tree(
    node: Mapping[str, Any],
    *,
    anchor: Anchor | None = None,
    refs_by_root: RefsByRoot,
    refs_by_pin: RefsByPin | None = None,
    spec_roots: Collection[str] = (),
    follows_tree: bool = False,
) -> VerbSummary | ToolRefusal:
    """The summary of the tree `node` computed by the runner, or its refusal.
    `anchor`, for a rolling call, sends its record's roots, which the runner takes
    the latest period over, and checks the answer read no other root.

    The runner computes each derived (`ops_`) input again from its stored recipe.
    With `follows_tree`, a tree with a derived input sends `rolling: "tree"`, so the
    input's rolling years follow the one latest year of the whole tree. Any other
    request omits the field: a dfo-apis that does not know it still answers, and
    the harness's rolling steps keep the populations they state. Under
    `rolling: "tree"`, an input whose recipe is missing refuses
    `rolling_reanchor_unavailable`. The summary's `rolling` names the latest year
    the answer's `resolved_periods` were filled from and, under `rolling: "tree"`
    alone, each derived input the runner computed again under another year than
    its own (`_rolling`)."""
    derived = _derived_reads(refs_by_root)
    tree_rolling = follows_tree and bool(derived)
    request: dict[str, Any] = {"tree": node, "latest": False}
    if tree_rolling:
        request["rolling"] = "tree"
    if anchor is not None:
        request["anchor_roots"] = list(anchor.nodes)
    response = await runner_holder.get().post(ANALYSIS_PATH, request)
    if isinstance(response, ToolRefusal):
        return response
    if response.status_code == httpx2.codes.ACCEPTED:
        return _pending(response)
    if not response.is_success:
        return await refusal_for(
            response,
            refs_by_root=refs_by_root,
            refs_by_pin=refs_by_pin,
            spec_roots=spec_roots,
            anchor=anchor,
            tree_rolling=tree_rolling,
        )
    body = _json(response)
    summary = _ready_summary(body, anchor=anchor)
    if isinstance(summary, ToolRefusal):
        return summary
    assert body is not None
    rolling = await _rolling(body.get("resolved_periods"), derived=derived if tree_rolling else ())
    if isinstance(rolling, ToolRefusal):
        return rolling
    return summary if rolling is None else summary.model_copy(update={"rolling": rolling})


def _derived_reads(refs_by_root: RefsByRoot) -> tuple[FrameRef, ...]:
    """The derived (`ops_`) frames the request reads, each by the pair it names, which
    for a rebuilt frame is the replay's."""
    return tuple(
        FrameRef(spec_id=spec_id, content_version=content_version)
        for spec_id, content_version in refs_by_root
        if spec_id.startswith("ops_")
    )


async def _own_latest(ref: FrameRef) -> RecomputedInput | FrameRef | None:
    """`ref` with its top verb and the latest year its own recipe was filled from;
    `None` for a recipe with no rolling year, and `ref` itself for a manifest that
    cannot be read, which is logged, since whether the input was computed again is
    unknown."""
    try:
        manifest = await read_derived_manifest(ref)
    except DerivedUnread as exc:
        logger.warning(
            "derived input %s/%s unchecked for a recomputed year: %s",
            ref.spec_id,
            ref.content_version,
            exc,
        )
        return ref
    anchor = manifest.get("anchor")
    period = anchor.get("period") if isinstance(anchor, Mapping) else None
    if not isinstance(period, str):
        return None
    recipe = manifest.get("recipe")
    tree = recipe.get("tree") if isinstance(recipe, Mapping) else None
    op_spec = tree.get("op_spec") if isinstance(tree, Mapping) else None
    verb = op_spec.get("verb") if isinstance(op_spec, Mapping) else None
    return RecomputedInput(
        **ref.model_dump(), verb=verb if isinstance(verb, str) else None, latest=period
    )


async def _rolling(
    resolved: object, *, derived: Sequence[FrameRef]
) -> Rolling | ToolRefusal | None:
    """The latest year the answer's `resolved` periods were filled from, `None`
    when it names none, with each of the `derived` inputs whose own recipe took
    another latest year. `derived` is empty unless the request sent
    `rolling: "tree"`, since without it each input keeps its stored periods. A
    derived input with no rolling year of its own and one that took the same year
    are not named. One whose manifest cannot be read is named as unconfirmed."""
    if not resolved:
        return None
    try:
        periods = _RESOLVED_PERIODS.validate_python(resolved)
        latest = shift_period(periods[0].period, -periods[0].offset)
    except ValueError:
        return _unusable("the analysis answer's resolved_periods do not fit this service")
    recomputed: list[RecomputedInput] = []
    unconfirmed: list[FrameRef] = []
    if derived:
        async with asyncio.TaskGroup() as group:
            reads = [group.create_task(_own_latest(ref)) for ref in derived]
        owns = [read.result() for read in reads]
        recomputed = [
            own for own in owns if isinstance(own, RecomputedInput) and own.latest != latest
        ]
        unconfirmed = [own for own in owns if isinstance(own, FrameRef)]
    return Rolling(
        latest=latest,
        periods=periods,
        recomputed=tuple(recomputed),
        unconfirmed=tuple(unconfirmed),
    )


def _ready_summary(
    body: Mapping[str, Any] | None, *, anchor: Anchor | None
) -> VerbSummary | ToolRefusal:
    """The summary of the ready answer `body`, or the refusal for an answer outside the contract
    or, for a rolling call, one that read a root outside `anchor`."""
    if (
        body is None
        or body.get("status") != "ready"
        or not isinstance(body.get("summary"), Mapping)
    ):
        return _unusable("the analysis answer holds no summary")
    if anchor is not None and (refusal := _uncovered(body, anchor)) is not None:
        return refusal
    try:
        summary = VerbSummary.parse(body["summary"])
    except (ValidationError, KeyError) as exc:
        logger.warning("analysis runner summary unreadable: %s", _unread_summary(exc))
        return _unusable(f"the analysis summary does not fit this service: {_unread_summary(exc)}")
    try:
        summed = _STAT_VARS_SUMMED.validate_python(body.get("stat_vars_summed") or ())
    except ValidationError as exc:
        logger.warning("analysis runner stat_vars_summed unreadable: %s", exc)
        return _unusable("the analysis answer's stat_vars_summed do not fit this service")
    try:
        warnings = _WARNINGS.validate_python(body.get("warnings") or ())
    except ValidationError as exc:
        logger.warning("analysis runner warnings unreadable: %s", exc)
        return _unusable("the analysis answer's warnings do not fit this service")
    return summary.model_copy(update={"stat_vars_summed": summed, "answer_warnings": warnings})


async def replay_derived(ref: FrameRef) -> FrameRef | ToolRefusal:
    """The pair of the derived frame `ref` computed again from its stored recipe on
    its datasets' current versions (`common.apis.derived_replay`), or the refusal for a
    runner that computes no frame: 202 is `analysis_pending` and a busy runner
    `service_unavailable`, each with its delay. Any other refusal is logged with
    `ref`."""
    replayed = await _replay(ref, runner_holder.get().post, logger=logger)
    match replayed:
        case ReplayPending():
            return _pending_refusal(replayed)
        case ReplayBusy():
            return _busy(replayed)
        case ReplayFailed() if replayed.response.status_code == httpx2.codes.OK:
            # A 200 that names no single frame.
            return _unusable(replayed.detail)
        case ReplayFailed():
            return await refusal_for(replayed.response, refs_by_root={})
    return replayed


async def find_anchor(
    roots: Sequence[Mapping[str, Any]],
    populations: Sequence[Mapping[str, Any]],
    *,
    refs_by_root: RefsByRoot,
    refs_by_pin: RefsByPin | None = None,
) -> AnchorAnswer | ToolRefusal:
    """The latest period of `roots` over `populations`, or the refusal."""
    response = await runner_holder.get().post(
        ANCHOR_PATH, {"roots": list(roots), "populations": list(populations), "latest": False}
    )
    if isinstance(response, ToolRefusal):
        return response
    if response.status_code == httpx2.codes.ACCEPTED:
        return _pending(response)
    if not response.is_success:
        return await refusal_for(response, refs_by_root=refs_by_root, refs_by_pin=refs_by_pin)
    body = _json(response)
    try:
        return AnchorAnswer.model_validate(body)
    except ValidationError as exc:
        logger.warning("analysis runner anchor answer unreadable: %s", exc)
        return _unusable("the anchor answer does not fit this service")


class DerivedUnread(Exception):  # noqa: N818 -- a read's outcome, as `ToolRefusal` is
    """A derived frame dfo-apis did not serve. `code` is its problem document's code,
    `upstream_error` for an answer outside the contract or no answer at all, and
    `retryable` says whether the same read can succeed later."""

    def __init__(self, *, code: str, retryable: bool, detail: str) -> None:
        self.code = code
        self.retryable = retryable
        self.detail = detail
        super().__init__(f"derived frame unread ({code}): {detail}")


def _derived_unread(answer: httpx2.Response | ToolRefusal) -> DerivedUnread:
    if isinstance(answer, ToolRefusal):
        return DerivedUnread(
            code=ToolErrorCode.UPSTREAM_ERROR.value, retryable=True, detail=answer.message
        )
    problem = _json(answer) or {}
    code = problem.get("code")
    return DerivedUnread(
        code=code if isinstance(code, str) else ToolErrorCode.UPSTREAM_ERROR.value,
        retryable=problem.get("retryable") is True
        if isinstance(code, str)
        else answer.status_code >= 500,
        detail=str(problem.get("detail") or f"dfo-apis answered {answer.status_code}"),
    )


async def read_graph_nodes(dcids: list[str]) -> Sequence[Mapping[str, Any]]:
    """The entries `POST /api/graph/nodes` answers for one batch of `dcids`
    (`common.reading.breakdown_labels.ReadNodes`) within `NODES_READ_TIMEOUT_S`, or none when
    the read failed, which is logged. A digest then names the cells by their values."""
    answer = await runner_holder.get().post(
        NODES_PATH, {"dcids": dcids}, timeout_s=NODES_READ_TIMEOUT_S
    )
    if isinstance(answer, ToolRefusal) or not answer.is_success:
        status = "no answer" if isinstance(answer, ToolRefusal) else answer.status_code
        logger.warning("dfo-apis graph nodes read of %d dcids failed: %s", len(dcids), status)
        return []
    body = _json(answer)
    nodes = None if body is None else body.get("nodes")
    if not isinstance(nodes, list):
        logger.warning("dfo-apis graph nodes answer holds no nodes list")
        return []
    return [node for node in nodes if isinstance(node, Mapping)]


def _derived_path(path: str, ref: FrameRef) -> str:
    return path.format(spec_id=ref.spec_id, content_version=ref.content_version)


async def read_derived_manifest(ref: FrameRef) -> Mapping[str, Any]:
    """The manifest dfo-apis serves for the derived frame `ref`
    (`GET /api/datasets/derived/{spec_id}/{content_version}`): its `recipe`, with
    `replay_key` and `tree`, its `anchor`, its `roots` and the rest.

    Raises:
        DerivedUnread: dfo-apis holds no such frame (`snapshot_not_found`), its
            stored frame has expired (`artifact_expired`), or the read failed.
    """
    answer = await runner_holder.get().get(_derived_path(DERIVED_PATH, ref))
    if isinstance(answer, ToolRefusal) or not answer.is_success:
        raise _derived_unread(answer)
    body = _json(answer)
    if body is None:
        raise DerivedUnread(
            code=ToolErrorCode.UPSTREAM_ERROR.value,
            retryable=False,
            detail="the derived manifest is no JSON object",
        )
    return body


async def read_derived_file(ref: FrameRef) -> bytes:
    """The rows of the derived frame `ref` as one Parquet file
    (`GET /api/datasets/derived/{spec_id}/{content_version}/file`).

    Raises:
        DerivedUnread: As `read_derived_manifest`.
    """
    answer = await runner_holder.get().get(
        _derived_path(DERIVED_FILE_PATH, ref), params=DERIVED_FILE_QUERY
    )
    if isinstance(answer, ToolRefusal) or not answer.is_success:
        raise _derived_unread(answer)
    return answer.content
