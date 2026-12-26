from __future__ import annotations

from typing import Any, override

from common.apis.v2_problem import Action, V2Problem

# The one code this module mints itself, for a 2xx answer outside the contract.
RESPONSE_INVALID = "response_invalid"

# The code of `ApisRouteGroupAbsent`.
ROUTE_GROUP_ABSENT = "route_group_absent"

# The `/v2` routes ai calls whose contract states no `not_found` problem, by method and
# path, with the dfo-apis setting that mounts each one's route group. A 404 from one of
# them that is not a problem its contract lists is dfo-apis' routing answer for a path it
# does not serve (`absent_route_group`).
ROUTE_GROUP_SETTINGS: dict[tuple[str, str], str] = {
    ("POST", "/v2/search/resolve"): "DFO_V2_MOUNT_SEARCH",
    ("POST", "/v2/datasets"): "DFO_V2_MOUNT_DATASETS",
}

# The 404 codes the contract lists on the routes `ROUTE_GROUP_SETTINGS` names: an id the
# route holds no dataset under, and a version that does not exist. Any other 404 from them
# is a routing answer.
_ROUTE_404_CODES = frozenset({"dataset_unknown", "version_unknown"})


def absent_route_group(
    method: str, path: str, *, status: int | None, code: str | None
) -> str | None:
    """The dfo-apis setting that mounts the route group of `method path` when an answer of
    `status` with problem `code` says dfo-apis does not serve it, else `None`.

    Only the routes `ROUTE_GROUP_SETTINGS` names are judged: their contract lists no
    `not_found`, so a 404 from one whose code is not one it lists is
    the routing answer of a deployment that does not mount the group, `/v2`'s own
    `not_found` or the bare 404 of a dfo-apis that mounts no `/v2` route at all.
    """
    setting = ROUTE_GROUP_SETTINGS.get((method.upper(), path))
    if setting is None or status != 404 or code in _ROUTE_404_CODES:
        return None
    return setting


def route_group_absent_detail(method: str, path: str, setting: str) -> str:
    """The configuration error a route's absence states: the route, the dfo-apis setting
    that mounts it, and the deployment this code needs. It ends without a full stop, as
    a refusal's detail does."""
    return (
        f"dfo-apis at DFO_APIS_URL serves no {method.upper()} {path}: its route group is "
        f"not mounted ({setting} is off). This service reads dfo-apis' /v2 routes only, "
        "so it needs a dfo-apis with DFO_V2_MOUNT_DATASETS, DFO_V2_MOUNT_SEARCH and "
        "DFO_V2_IDENTITY on; point DFO_APIS_URL at one"
    )


class LiveApisNotConfigured(RuntimeError):  # noqa: N818 -- a configuration state, not a failed call
    """A principal this call needs is unset or blank. No request was made."""


WITHDRAWAL_CHECK_FAILED = "withdrawal_check_failed"
"""The warning of an answer whose figures dfo-apis left out because it could not check whether
they were withdrawn, and the code of the `LiveApisError` for one a caller cannot use."""


class ApisCallError(Exception):
    """A dfo-apis call failed, as every client of this workspace raises it: `status` and
    `code` of the answer, `None` where none arrived or it states none, whether the same call
    can pass later, and the wait the answer names."""

    status: int | None
    code: str | None
    detail: str | None
    retryable: bool
    retry_after_s: float | None

    @property
    def problem(self) -> V2Problem | None:
        """The `/v2` problem dfo-apis answered, `None` for any other failure."""
        raise NotImplementedError


class LiveApisError(ApisCallError):
    """An apis service call failed.

    `status` is the HTTP status and `code` the problem body's machine-readable
    code, `None` when the body is not a problem document. `constraint_id` names the
    cause of a 409. `detail` is apis' own text. A `/v2` problem's `cause` narrows its
    code, its `pointer` names the body member and its `parameter` the query parameter or
    header it refuses, and a 422 `/v2` problem's `alternatives` are the ready requests it
    offers in place of the one refused, as it lists them. `action` is what a `/v2` problem
    says to do next, `None` for any other failure. `retry_after_s` is the wait a `/v2`
    problem or an answer with no problem document names.
    """

    def __init__(
        self,
        *,
        status: int | None,
        code: str | None,
        retryable: bool,
        constraint_id: str | None = None,
        detail: str | None = None,
        cause: str | None = None,
        pointer: str | None = None,
        parameter: str | None = None,
        alternatives: tuple[dict[str, Any], ...] = (),
        action: Action | None = None,
        retry_after_s: float | None = None,
        problem: V2Problem | None = None,
    ) -> None:
        self.status = status
        self.code = code
        self.retryable = retryable
        self._problem = problem
        self.constraint_id = constraint_id
        self.detail = detail
        self.cause = cause
        self.pointer = pointer
        self.parameter = parameter
        self.alternatives = alternatives
        self.action = action
        self.retry_after_s = retry_after_s
        super().__init__(f"dfo-apis call failed: status={status} code={code}")

    @property
    @override
    def problem(self) -> V2Problem | None:
        return self._problem


class LiveApisTransportError(LiveApisError):
    """No response arrived, from a connection failure or a timeout."""

    def __init__(self, *, detail: str) -> None:
        super().__init__(status=None, code=None, retryable=True, detail=detail)


class LiveApisUnreadableAnswerError(LiveApisError):
    """An answer arrived that cannot be read: a body that does not decode, or redirects
    that loop. Its code is `response_invalid` and no retry mends it. httpx raises these
    with no status, so `status` is `None`: tell one from a transport failure by its type
    (`LiveApisTransportError`), not by its status."""

    def __init__(self, *, detail: str) -> None:
        super().__init__(status=None, code=RESPONSE_INVALID, retryable=False, detail=detail)


class ApisRouteGroupAbsent(LiveApisError):  # noqa: N818 -- a configuration state, not a failed call
    """dfo-apis answered a `/v2` route 404 because it does not mount the route's group
    (`absent_route_group`): the deployment `DFO_APIS_URL` names is the wrong one for this
    code. Its code is `route_group_absent` and no retry mends it."""

    def __init__(self, *, method: str, path: str, setting: str) -> None:
        self.setting = setting
        super().__init__(
            status=404,
            code=ROUTE_GROUP_ABSENT,
            retryable=False,
            detail=route_group_absent_detail(method, path, setting),
        )
