"""The caller of the current MCP request, and the headers that name it to dfo-apis.

A caller is an opaque string with a kind prefix: `conversation:`, `ip:` or `user:`. `ip:` is an HMAC
digest of the client's address and never the address. The MCP session is no caller, since FastMCP's
`Context.session_id` is new on every call.

A Studio conversation also names its turn, for dfo-apis' logs, and its end caller, whose allowance
the `/v2` routes count. Work that several requests join names no caller and no turn, only the
surface that started it. No request header names a surface, so an outside client cannot claim one.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
import time
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import Context, ContextVar
from urllib.parse import unquote, urlsplit

from common.service.supplied_call import HARNESS_MCP_CLIENT, in_process_call

CALLER_HEADER = "x-dfo-caller"

# The secret that vouches for the caller named beside it.
CALLER_PRINCIPAL_HEADER = "x-dfo-caller-principal"

TURN_HEADER = "x-dfo-turn"

# The `WEBSITE_CALLER` a Studio turn serves, whose allowance dfo-apis' `/v2` routes count.
END_CALLER_HEADER = "x-dfo-end-caller"
VISITOR_TOKEN_HEADER = "x-dfo-visitor-token"
_VISITOR_JWT = re.compile(r"[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+){2}")
_VISITOR_TOKEN_MIN_TTL = 30


# Must match the trace id `harness.turn.conversation.state` mints per turn.
TURN = re.compile(r"tr_[0-9a-f]{16}")

ADDRESS_CALLER = re.compile(r"ip:[0-9a-f]{32}")

# dfo-apis accepts no other external form beside `CALLER_PRINCIPAL_HEADER`.
WEBSITE_CALLER = re.compile(r"(?:ip|user):[0-9a-f]{32}")

CONVERSATION_CALLER = re.compile(r"conversation:[0-9a-f]{32}")

# A `conversation:` caller sends none, since dfo-apis reads Studio from the caller's prefix.
SURFACE_HEADER = "x-dfo-surface"
MCP_SURFACE = "mcp"
STUDIO_SURFACE = "studio"

# Must match `dfo_platform.caller.DeliverySurface` in dfo-apis.
SHARED_SURFACES = frozenset({STUDIO_SURFACE, MCP_SURFACE})

# Distinct from `x-dfo-client`, which has a dfo SDK client's label.
USER_AGENT_HEADER = "x-dfo-user-agent"

# Distinct from `x-dfo-client`, which dfo-apis parses as `<name>/<version>`.
MCP_CLIENT_HEADER = "x-dfo-mcp-client"

MCP_CLIENT_NAME_LIMIT = 128

# Must match dfo-apis' `dfo_platform.caller._MCP_CLIENT_NAME`.
MCP_CLIENT_NAME = re.compile(rf"[ !#-\[\]-~]{{1,{MCP_CLIENT_NAME_LIMIT}}}")

# So that a rejected name reads differently from a call that sent none.
MCP_CLIENT_INVALID = "invalid"

MAX_USER_AGENT_CHARS = 256

_USER_AGENT_HEADER = "user-agent"

# The frame store writes the caller into GCS object metadata, which is limited to 8 KiB in all.
MAX_CALLER_CHARS = 256

_CONVERSATION_DIGEST_CHARS = 32

ANONYMOUS_WRITER = "anonymous"

_supplied: ContextVar[str | None] = ContextVar("supplied_caller", default=None)
_supplied_turn: ContextVar[str | None] = ContextVar("supplied_turn", default=None)
_supplied_end_caller: ContextVar[str | None] = ContextVar("supplied_end_caller", default=None)
current_visitor_token: ContextVar[str | None] = ContextVar("visitor_token", default=None)
current_studio_address: ContextVar[str | None] = ContextVar("studio_address", default=None)

# The current request's headers name nothing in shared work.
_shared_work: ContextVar[bool] = ContextVar("shared_work", default=False)
# Read only inside shared work.
_shared_surface: ContextVar[str | None] = ContextVar("shared_surface", default=None)


def _request_headers(name: str) -> list[str] | None:
    """`None` outside an HTTP request or inside `shared_work_context`."""
    if _shared_work.get():
        return None
    # Imported here so that `import common` stays free of fastmcp.
    from fastmcp.server.dependencies import get_http_request  # noqa: PLC0415

    try:
        request = get_http_request()
    except RuntimeError:  # no HTTP request in flight
        return None
    return request.headers.getlist(name)


def current_caller() -> str | None:
    """A blank, repeated or over-long header counts as none, since a proxy that sets the header must
    not lose to a copy the client sent beside it.
    """
    supplied = _supplied.get()
    if supplied is not None:
        return supplied
    values = _request_headers(CALLER_HEADER)
    if values is None or len(values) != 1:
        return None
    caller = values[0].strip()
    return caller if 0 < len(caller) <= MAX_CALLER_CHARS else None


def current_turn() -> str | None:
    """A value outside the `TURN` form, or a repeated header, counts as none."""
    turn = _supplied_turn.get()
    if turn is None:
        values = _request_headers(TURN_HEADER)
        if values is None or len(values) != 1:
            return None
        turn = values[0].strip()
    return turn if TURN.fullmatch(turn) else None


def current_end_caller() -> str | None:
    """`None` also for a value outside the `WEBSITE_CALLER` form."""
    if _shared_work.get():
        return None
    caller = _supplied_end_caller.get()
    return caller if caller is not None and WEBSITE_CALLER.fullmatch(caller) else None


def current_user_agent() -> str | None:
    """Keeps printable ASCII alone, so the value is a valid header value and cannot forge a log
    field.
    """
    values = _request_headers(_USER_AGENT_HEADER)
    if not values:
        return None
    user_agent = values[0]
    cleaned = "".join(ch for ch in user_agent if ch.isascii() and ch.isprintable())
    return cleaned.strip()[:MAX_USER_AGENT_CHARS].strip() or None


def current_mcp_client() -> str | None:
    """`MCP_CLIENT_INVALID` for a name outside `MCP_CLIENT_NAME`.

    On the stateless server a 2025-11-25 client's tool calls arrive with no `clientInfo`, so they
    name none. An in-process call names fastmcp's default client name, except in shared work.
    """
    if _shared_work.get():
        return None
    if in_process_call():
        return HARNESS_MCP_CLIENT
    # Imported here so that `import common` stays free of fastmcp.
    from fastmcp.server.dependencies import get_context  # noqa: PLC0415

    try:
        params = get_context().session.client_params
    except RuntimeError:  # no MCP request, or no session yet
        return None
    if params is None:
        return None
    name = params.client_info.name.strip()
    if not name:
        return None
    return name if MCP_CLIENT_NAME.fullmatch(name) else MCP_CLIENT_INVALID


def current_shared_surface() -> str | None:
    """`None` outside shared work, whatever `SURFACE_HEADER` the request sends."""
    return _shared_surface.get() if _shared_work.get() else None


def current_surface() -> str | None:
    """For work the request starts that others may join. `None` for a caller of no known form."""
    caller = current_caller()
    if caller is None:
        return current_shared_surface()
    if CONVERSATION_CALLER.fullmatch(caller):
        return STUDIO_SURFACE
    if WEBSITE_CALLER.fullmatch(caller):
        return MCP_SURFACE
    return None


def visitor_credential(path: str | None) -> str | None:
    found = _visitor_token(path)
    return None if found is None else found[0]


def signed_in(path: str) -> bool:
    """Must match `dfo_apis.v2.callers.TRUST_RULES`."""
    caller = current_caller()
    if caller is not None and CONVERSATION_CALLER.fullmatch(caller):
        if (found := _visitor_token(path)) is not None:
            return found[1] == "user"
        caller = current_end_caller()
    return caller is not None and caller.startswith("user:")


def _visitor_token(path: str | None) -> tuple[str, str] | None:
    """The bearer and the tier it states."""
    target = urlsplit(path or "").path
    if not (path and path.startswith("/") and (target == "/v2" or target.startswith("/v2/"))):
        return None
    if any(segment in {".", ".."} for segment in unquote(target).split("/")):
        return None
    token = current_visitor_token.get()
    if token is None or len(token) > 4096 or not _VISITOR_JWT.fullmatch(token):
        return None
    payload = token.split(".")[1]
    try:
        claims = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
    except ValueError:
        return None
    if not isinstance(claims, dict) or (tier := claims.get("tier")) not in ("user", "guest"):
        return None
    expiry = claims.get("exp")
    valid = type(expiry) is int and expiry > time.time() + _VISITOR_TOKEN_MIN_TTL
    return (token, tier) if valid else None


def is_v2_path(path: str | None) -> bool:
    return path is not None and (path == "/v2" or path.startswith("/v2/"))


def vouched_caller_headers(
    principal: str | None,
    *,
    caller_required: bool = False,
    path: str | None = None,
    component_create: bool = False,
) -> dict[str, str]:
    """The headers that name the current request's caller to dfo-apis.

    Empty without `principal` or for a caller of another form, and dfo-apis then counts the call
    against this service. Shared work sends its surface and no caller.

    `caller_required` marks a route that counts an allowance against the caller, as pins, exports,
    card and share writes and every `/v2` path do. Those refuse a vouched request that names no
    caller, so shared work sends them nothing. Without the flag, such a route refuses shared work's
    call with 400 `request_invalid`, so a missing flag fails loudly.
    """
    if principal is None:
        return {}
    caller = current_caller()
    if caller is None:
        surface = current_shared_surface()
        if surface is None or caller_required or is_v2_path(path):
            return {}
        return {CALLER_PRINCIPAL_HEADER: principal, SURFACE_HEADER: surface}
    headers = {CALLER_PRINCIPAL_HEADER: principal, CALLER_HEADER: caller}
    if WEBSITE_CALLER.fullmatch(caller):
        headers[SURFACE_HEADER] = MCP_SURFACE
        if (user_agent := current_user_agent()) is not None:
            headers[USER_AGENT_HEADER] = user_agent
        if (mcp_client := current_mcp_client()) is not None:
            headers[MCP_CLIENT_HEADER] = mcp_client
    elif CONVERSATION_CALLER.fullmatch(caller):
        if (turn := current_turn()) is not None:
            headers[TURN_HEADER] = turn
        end_caller = current_end_caller()
        credential = visitor_credential(path)
        if credential is not None:
            headers["Authorization"] = f"Bearer {credential}"
        elif component_create and path == "/v2/components":
            end_caller = current_studio_address.get() or end_caller
        if end_caller is not None:
            headers[END_CALLER_HEADER] = end_caller
    else:
        return {}
    return headers


def current_writer() -> str:
    return current_caller() or ANONYMOUS_WRITER


def conversation_caller(conversation: str) -> str:
    """Only a digest leaves the process, since the caller reaches GCS metadata and dfo-apis' logs."""
    digest = hashlib.sha256(conversation.encode()).hexdigest()
    return f"conversation:{digest[:_CONVERSATION_DIGEST_CHARS]}"


def set_supplied_caller(caller: str | None) -> None:
    """For code that calls dfo-apis outside any MCP request. Set it in the request's context, which
    every task the request spawns copies. `None` hands the caller back to the header.
    """
    _supplied.set(caller)


def set_supplied_turn(turn: str | None) -> None:
    """`None` hands the turn back to the header."""
    _supplied_turn.set(turn)


def set_supplied_end_caller(caller: str | None) -> None:
    """`None` names no end caller."""
    _supplied_end_caller.set(caller)


def shared_work_context(*, surface: str | None) -> Context:
    """A fresh context for work other requests join, serving `surface`.

    Every ContextVar reads its default there, so the work runs on no caller's deadline or budget and
    records on no request's trace. Name only a surface that every request able to join the work
    belongs to: where requests of several surfaces can join, key the work by surface. A sub-task
    copies the current context as usual. Raises `ValueError` for a surface outside
    `SHARED_SURFACES`.
    """
    if surface is not None and surface not in SHARED_SURFACES:
        raise ValueError(f"{surface!r} is not a surface shared work can serve")
    context = Context()
    context.run(_shared_work.set, True)
    context.run(_shared_surface.set, surface)
    return context


def in_shared_work() -> bool:
    return _shared_work.get()


@contextmanager
def supplied_caller(caller: str) -> Generator[None]:
    """For a server driven through an in-memory client. Open the client inside the block, since the
    server's tasks copy the context when it connects.
    """
    token = _supplied.set(caller)
    try:
        yield
    finally:
        _supplied.reset(token)
