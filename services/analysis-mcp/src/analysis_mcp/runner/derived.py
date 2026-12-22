"""The reads of dfo-apis' derived frames and graph nodes, and the shared runner client they go through."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any

import httpx2
from common.apis.auth import (
    ApisAuthError,
    AuthProvider,
    apis_auth_provider,
    service_token_headers,
)
from common.apis.client import live_refresh_headers
from common.apis.derived_replay import DEFAULT_RETRY_AFTER_S
from common.apis.derived_replay import problem_json as _json
from common.apis.errors import LiveApisNotConfigured
from common.apis.parsers import transient_status
from common.apis.v2_problem import read_v2_problem
from common.materialisation.frame_ref import FrameRef
from common.reading.breakdown_labels import NODES_PATH, NODES_READ_TIMEOUT_S
from common.service.caller import vouched_caller_headers
from common.service.holder import Holder

from analysis_mcp.errors.codes import ToolErrorCode
from analysis_mcp.errors.refusal import ToolRefusal
from analysis_mcp.settings import Settings

logger = logging.getLogger(__name__)
DERIVED_PATH = "/api/datasets/derived/{spec_id}/{content_version}"
DERIVED_FILE_PATH = f"{DERIVED_PATH}/file"
# The derived file query that answers the frame's rows as one Parquet file.
DERIVED_FILE_QUERY: Mapping[str, str] = {"format": "parquet", "bundle": "false"}
# The typed node batch, a first-party read under the live-refresh principal.
TYPED_NODES_PATH = "/internal/graph/nodes"


class RunnerClient:
    """One HTTP client for dfo-apis' analysis routes. An `/internal/` call carries
    `live_refresh_principal` (`common.apis.client.live_refresh_headers`) with the
    workload's token as the service-token proof beside it, and is refused before it is sent
    when that is unset, which no retry mends."""

    def __init__(
        self,
        *,
        base_url: str,
        timeout_s: float,
        read_timeout_s: float,
        caller_principal: str | None,
        auth: AuthProvider,
        live_refresh_principal: str | None = None,
        v2_graph_enabled: bool = False,
        transport: httpx2.AsyncBaseTransport | None = None,
    ) -> None:
        self._client = httpx2.AsyncClient(base_url=base_url, timeout=timeout_s, transport=transport)
        self._read_timeout_s = read_timeout_s
        self._caller_principal = caller_principal
        self._live_refresh_principal = live_refresh_principal
        self._auth = auth
        self.v2_graph_enabled = v2_graph_enabled

    async def post(
        self, path: str, body: Mapping[str, Any], *, timeout_s: float | None = None
    ) -> httpx2.Response | ToolRefusal:
        """POST `body` to `path`, or the retryable refusal for a call that got no answer.
        A `timeout_s` bounds this call in place of the compute call's timeout."""
        if timeout_s is not None:
            return await self._send("POST", path, json=body, timeout=timeout_s)
        return await self._send("POST", path, json=body)

    async def get(
        self, path: str, *, params: Mapping[str, Any] | None = None, timeout_s: float | None = None
    ) -> httpx2.Response | ToolRefusal:
        """GET `path` within the read timeout, or the retryable refusal for a call
        that got no answer."""
        return await self._send(
            "GET", path, params=params, timeout=timeout_s or self._read_timeout_s
        )

    async def _send(self, method: str, path: str, **request: Any) -> httpx2.Response | ToolRefusal:
        internal = path.startswith("/internal/")
        try:
            principal = live_refresh_headers(self._live_refresh_principal) if internal else {}
        except LiveApisNotConfigured as exc:
            logger.error("dfo-apis call to %s was not sent: %s", path, exc)
            return ToolRefusal.upstream_error(
                upstream_code=None,
                detail="this deployment is not set up to look up names at dfo-apis",
                retry_after_s=None,
                service_failure=True,
            )
        try:
            auth = await self._auth()
            headers = {
                **vouched_caller_headers(self._caller_principal, path=path),
                **principal,
                **auth,
                **(service_token_headers(auth) if internal else {}),
            }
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
    # Read when the client is built, so the client and the settings it holds share one
    # lifecycle: after `runner_holder.set(None)`, the next build sees the environment in
    # force then, whatever `analysis_mcp.settings.settings` has cached.
    settings = Settings()
    principal = settings.dfo_caller_principal
    live = settings.live_refresh_principal
    return RunnerClient(
        base_url=settings.dfo_apis_url,
        timeout_s=settings.analysis_runner_timeout_s,
        read_timeout_s=settings.derived_read_timeout_s,
        caller_principal=None if principal is None else principal.get_secret_value(),
        auth=apis_auth_provider(base_url=settings.dfo_apis_url),
        live_refresh_principal=None if live is None else live.get_secret_value(),
        v2_graph_enabled=settings.v2_graph_enabled,
    )


def _build() -> RunnerClient:
    # `_default_client` is looked up on each build, so a test can replace it.
    return _default_client()


runner_holder: Holder[RunnerClient] = Holder(default_factory=_build)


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
            code=ToolErrorCode.UPSTREAM_ERROR.value,
            retryable=answer.retry_after_s is not None,
            detail=answer.message,
        )
    if (v2 := read_v2_problem(answer.content, status=answer.status_code)) is not None:
        return DerivedUnread(
            code=v2.code,
            retryable=v2.retryable,
            detail=v2.detail or f"dfo-apis answered {answer.status_code}",
        )
    problem = _json(answer) or {}
    code = problem.get("code")
    return DerivedUnread(
        code=code if isinstance(code, str) else ToolErrorCode.UPSTREAM_ERROR.value,
        retryable=problem.get("retryable") is True
        if isinstance(code, str)
        else transient_status(answer.status_code),
        detail=str(problem.get("detail") or f"dfo-apis answered {answer.status_code}"),
    )


async def read_graph_nodes(dcids: list[str]) -> Sequence[Mapping[str, Any]]:
    """The entries the node batch answers for one batch of `dcids`
    (`common.reading.breakdown_labels.ReadNodes`) within `NODES_READ_TIMEOUT_S`: each
    held item's `detail` from `GET /internal/graph/nodes?id=` with the v2 graph on, the
    `nodes` of `POST /api/graph/nodes` with it off. An empty list means the graph holds
    none of them.

    Raises:
        DerivedUnread: the read failed: no answer in time, a non-2xx status, or a body
            with no `nodes` list. `label_cells` counts the batch as unread (pass
            `expected=(DerivedUnread,)`), so a caller can tell a failed read from an
            empty one.
    """
    runner = runner_holder.get()
    if runner.v2_graph_enabled:
        answer = await runner.get(
            TYPED_NODES_PATH, params={"id": dcids}, timeout_s=NODES_READ_TIMEOUT_S
        )
    else:
        answer = await runner.post(NODES_PATH, {"dcids": dcids}, timeout_s=NODES_READ_TIMEOUT_S)
    if isinstance(answer, ToolRefusal) or not answer.is_success:
        raise _derived_unread(answer)
    body = _json(answer)
    nodes = None if body is None else body.get("items" if runner.v2_graph_enabled else "nodes")
    if not isinstance(nodes, list):
        raise DerivedUnread(
            code=ToolErrorCode.UPSTREAM_ERROR.value,
            retryable=True,
            detail="dfo-apis graph nodes answer holds no nodes list",
        )
    entries = [node for node in nodes if isinstance(node, Mapping)]
    if not runner.v2_graph_enabled:
        return entries
    return [
        detail
        for item in entries
        if isinstance(detail := item.get("detail"), Mapping) and detail.get("ref") == item.get("id")
    ]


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
