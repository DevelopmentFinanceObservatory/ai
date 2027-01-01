from __future__ import annotations

from typing import Any, override

from common.apis.v2_problem import Action, V2Problem

RESPONSE_INVALID = "response_invalid"

ROUTE_GROUP_ABSENT = "route_group_absent"

# The `/v2` routes ai calls whose contract states no `not_found` problem, with the dfo-apis setting
# that mounts each one's route group.
ROUTE_GROUP_SETTINGS: dict[tuple[str, str], str] = {
    ("POST", "/v2/search/resolve"): "DFO_V2_MOUNT_SEARCH",
    ("POST", "/v2/datasets"): "DFO_V2_MOUNT_DATASETS",
}

# The 404 codes the contract lists on those routes. Any other 404 is a routing answer.
_ROUTE_404_CODES = frozenset({"dataset_unknown", "version_unknown"})


def absent_route_group(
    method: str, path: str, *, status: int | None, code: str | None
) -> str | None:
    """The setting that mounts the route's group when the answer says dfo-apis does not serve it.

    A 404 whose code the contract does not list is the routing answer: `/v2`'s `not_found`, or the
    bare 404 of a dfo-apis that mounts no `/v2` route at all.
    """
    setting = ROUTE_GROUP_SETTINGS.get((method.upper(), path))
    if setting is None or status != 404 or code in _ROUTE_404_CODES:
        return None
    return setting


def route_group_absent_detail(method: str, path: str, setting: str) -> str:
    """It ends without a full stop, as a refusal's detail does."""
    return (
        f"dfo-apis at DFO_APIS_URL serves no {method.upper()} {path}: its route group is "
        f"not mounted ({setting} is off). This service reads dfo-apis' /v2 routes only, "
        "so it needs a dfo-apis with DFO_V2_MOUNT_DATASETS, DFO_V2_MOUNT_SEARCH and "
        "DFO_V2_IDENTITY on; point DFO_APIS_URL at one"
    )


class LiveApisNotConfigured(RuntimeError):  # noqa: N818 -- a configuration state, not a failed call
    """This call has neither the principal it needs nor an ID token. No request was made."""


# A caller cannot use figures whose withdrawal status could not be checked.
WITHDRAWAL_CHECK_FAILED = "withdrawal_check_failed"


class ApisCallError(Exception):
    """`status` is `None` where no answer arrived, and `code` also where the answer states none."""

    status: int | None
    code: str | None
    detail: str | None
    retryable: bool
    retry_after_s: float | None

    @property
    def problem(self) -> V2Problem | None:
        raise NotImplementedError


class LiveApisError(ApisCallError):
    """`code` is `None` when the body is no problem document, and `action` for a failure that is no
    `/v2` problem. `alternatives` are the ready requests a 422 offers in place of the one
    refused.
    """

    def __init__(
        self,
        *,
        status: int | None,
        code: str | None,
        retryable: bool,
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
    """A body that does not decode, or redirects that loop. No retry mends it. httpx raises these
    with no status, so tell one from a transport failure by its type.
    """

    def __init__(self, *, detail: str) -> None:
        super().__init__(status=None, code=RESPONSE_INVALID, retryable=False, detail=detail)


class ApisRouteGroupAbsent(LiveApisError):  # noqa: N818 -- a configuration state, not a failed call
    """`DFO_APIS_URL` names the wrong deployment for this code. No retry mends it."""

    def __init__(self, *, method: str, path: str, setting: str) -> None:
        self.setting = setting
        super().__init__(
            status=404,
            code=ROUTE_GROUP_ABSENT,
            retryable=False,
            detail=route_group_absent_detail(method, path, setting),
        )
