"""The caller of the current MCP request.

A caller is an opaque string with a kind prefix, carried in the
`x-dfo-caller` request header: `conversation:<digest>` from the harness
(`conversation_caller`), and
`ip:` from the website's edge: 32 hex digits of an HMAC digest of the
client's address, never the address itself. `user:` names the account an API
key belongs to in the same shape (`WEBSITE_CALLER`). A request without the
header has no caller, and `current_caller` returns `None` for it. Nothing
here generates an identity in its place.

The MCP transport session is not a caller. Under the 2026-07-28 protocol
revision a server builds a connection per request, so FastMCP's
`Context.session_id` is a fresh id on every call.

`current_caller` reads the header from `fastmcp.server.dependencies.get_http_request`,
and finds no caller outside an HTTP request. An in-memory
client carries no headers at all, so `supplied_caller` stands in for the
header in tests that drive a server that way. `set_supplied_caller` names
the caller for code that calls dfo-apis outside any MCP request.

A Studio turn also names itself, in the `x-dfo-turn` header: the turn's wire
trace id, `tr_` and 16 hex characters. `current_turn` reads it as
`current_caller` reads the caller, and `set_supplied_turn` stands in for it
outside any MCP request. `vouched_caller_headers` forwards it to dfo-apis
beside a `conversation:` caller, so dfo-apis logs each delivery with the turn
that caused it.

A Studio conversation also names whom it serves, the end caller: the caller
the website identified for the turn's request, an `ip:` visitor or a `user:`
account (`WEBSITE_CALLER`), which the harness reads from that request's
`x-dfo-caller` and names with `set_supplied_end_caller`. `vouched_caller_headers`
sends it to dfo-apis in `END_CALLER_HEADER` beside a `conversation:` caller, and
dfo-apis's `/v2` routes count the call's allowance under it. The conversation
stays the caller every log, lease and frame names.

Work several requests join, such as a replay two Studio conversations wait on,
runs in `shared_work_context` and names no caller and no turn. It names the
surface of the request that started it instead (`current_surface`,
`current_shared_surface`), and `vouched_caller_headers` sends dfo-apis the
principal and that surface alone, so dfo-apis logs the call under the surface
with no caller. A harness call made in shared work carries the surface to its
MCP servers in the context the in-process call copies; no request header names
one, so an outside client cannot claim a surface.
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

# Sent beside `CALLER_HEADER` to dfo-apis (`vouched_caller_headers`): the secret
# dfo-apis shares with its first-party callers, which vouches for the caller it
# names (`dfo_platform.caller.resolve_caller`).
CALLER_PRINCIPAL_HEADER = "x-dfo-caller-principal"

# Sent beside `CALLER_HEADER` for a `CONVERSATION_CALLER`: the Studio turn the
# call serves, by its wire trace id (`current_turn`).
TURN_HEADER = "x-dfo-turn"

# Sent beside `CALLER_HEADER` for a `CONVERSATION_CALLER`: the `WEBSITE_CALLER` the
# Studio turn serves (`current_end_caller`), whose allowance dfo-apis's `/v2` routes
# count the call under.
END_CALLER_HEADER = "x-dfo-end-caller"
VISITOR_TOKEN_HEADER = "x-dfo-visitor-token"
_VISITOR_JWT = re.compile(r"[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+){2}")
_VISITOR_TOKEN_MIN_TTL = 30


# The form of a turn id: the trace id `harness.turn.conversation.state` mints per turn.
TURN = re.compile(r"tr_[0-9a-f]{16}")

# The form of a caller the website named by its client's address.
ADDRESS_CALLER = re.compile(r"ip:[0-9a-f]{32}")

# The forms of a caller the website may name: `ip:` for its client's address
# (`ADDRESS_CALLER`) and `user:` for the account behind an API key, each 32
# lowercase hex digits. dfo-apis accepts no other external form beside
# `CALLER_PRINCIPAL_HEADER`, so `vouched_caller_headers` forwards a website
# caller only when it matches.
WEBSITE_CALLER = re.compile(r"(?:ip|user):[0-9a-f]{32}")

# The form of the caller `conversation_caller` builds for a Studio conversation.
CONVERSATION_CALLER = re.compile(r"conversation:[0-9a-f]{32}")

# Sent beside `CALLER_PRINCIPAL_HEADER` for a `WEBSITE_CALLER`: the surface the
# caller reached dfo-apis through. A `conversation:` caller sends none, since
# dfo-apis reads Studio from the caller's prefix. Shared work sends its own
# surface with no caller (`current_shared_surface`).
SURFACE_HEADER = "x-dfo-surface"
MCP_SURFACE = "mcp"
STUDIO_SURFACE = "studio"

# The surfaces shared work may name, each one dfo-apis accepts in
# `SURFACE_HEADER` (`dfo_platform.caller.DeliverySurface`).
SHARED_SURFACES = frozenset({STUDIO_SURFACE, MCP_SURFACE})

# Sent beside `CALLER_PRINCIPAL_HEADER` for a `WEBSITE_CALLER`: the MCP client's
# `User-Agent` (`current_user_agent`). Distinct from x-dfo-client, which carries a
# dfo SDK client's label.
USER_AGENT_HEADER = "x-dfo-user-agent"

# Sent beside `USER_AGENT_HEADER` for a `WEBSITE_CALLER`: the name the MCP client
# gave in its `clientInfo` (`current_mcp_client`), such as `Anthropic/ClaudeAI` or
# `claude-code`. Distinct from x-dfo-client, which dfo-apis parses as a dfo SDK
# client's `<name>/<version>` label. A call carries it only when the client's
# `clientInfo` reaches the stateless server with the call (see
# `current_mcp_client`); without it analytics reads `x-dfo-user-agent`.
MCP_CLIENT_HEADER = "x-dfo-mcp-client"

# The longest client-supplied name a combined MCP log line carries, and the
# longest `MCP_CLIENT_NAME` keeps (`harness.public_mcp.server.request_log`).
MCP_CLIENT_NAME_LIMIT = 128

# The `clientInfo` names `current_mcp_client` keeps: printable ASCII with no
# quote or backslash, at most `MCP_CLIENT_NAME_LIMIT` characters. The same rule
# as dfo-apis's `dfo_platform.caller._MCP_CLIENT_NAME`. It keeps every client
# name the combined log carries, such as `openai-mcp (Codex)`.
MCP_CLIENT_NAME = re.compile(rf"[ !#-\[\]-~]{{1,{MCP_CLIENT_NAME_LIMIT}}}")

# What `current_mcp_client` returns for a name that fails `MCP_CLIENT_NAME`, so
# a rejected name reads differently from a call that sent none.
MCP_CLIENT_INVALID = "invalid"

# The longest `User-Agent` `current_user_agent` keeps.
MAX_USER_AGENT_CHARS = 256

_USER_AGENT_HEADER = "user-agent"

# The longest caller `current_caller` accepts. The frame store writes the
# caller into GCS object metadata, which holds 8 KiB in all.
MAX_CALLER_CHARS = 256

# Hex characters of SHA-256 in a conversation caller (128 bits). Among a
# billion conversations the chance that any two share a caller is about
# 1.5e-21 (n^2 / 2^129).
_CONVERSATION_DIGEST_CHARS = 32

# What the frame store records as `writer` for a frame written with no caller.
ANONYMOUS_WRITER = "anonymous"

_supplied: ContextVar[str | None] = ContextVar("supplied_caller", default=None)
_supplied_turn: ContextVar[str | None] = ContextVar("supplied_turn", default=None)
_supplied_end_caller: ContextVar[str | None] = ContextVar("supplied_end_caller", default=None)
current_visitor_token: ContextVar[str | None] = ContextVar("visitor_token", default=None)
current_studio_address: ContextVar[str | None] = ContextVar("studio_address", default=None)

# Set by `shared_work_context`: the context runs work several requests join, so
# the current MCP request's headers name none of them.
_shared_work: ContextVar[bool] = ContextVar("shared_work", default=False)
# The surface `shared_work_context` was built with, `None` for work no surface
# owns. Read only inside shared work.
_shared_surface: ContextVar[str | None] = ContextVar("shared_surface", default=None)


def _request_headers(name: str) -> list[str] | None:
    """Every value of the current MCP request's `name` header, or `None` outside
    an HTTP request or inside `shared_work_context`."""
    if _shared_work.get():
        return None
    # Imported here so that `import common` stays free of fastmcp: the
    # package's value modules, such as `common.reading.price_basis`, are imported
    # by code that serves no MCP request.
    from fastmcp.server.dependencies import get_http_request  # noqa: PLC0415

    try:
        request = get_http_request()
    except RuntimeError:  # no HTTP request in flight
        return None
    return request.headers.getlist(name)


def current_caller() -> str | None:
    """The caller of the current MCP request, or `None` when it names none.

    A caller set with `supplied_caller` wins over the header. A blank header,
    a repeated one, and one longer than `MAX_CALLER_CHARS` all count as no
    header. A proxy that sets the header must not lose to a copy the client
    sent beside it.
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
    """The Studio turn the current MCP request serves, or `None` when it names none.

    A turn set with `set_supplied_turn` wins over the header. Either counts only
    in the `TURN` form, and a repeated header counts as none, so the value is
    always a valid header value.
    """
    turn = _supplied_turn.get()
    if turn is None:
        values = _request_headers(TURN_HEADER)
        if values is None or len(values) != 1:
            return None
        turn = values[0].strip()
    return turn if TURN.fullmatch(turn) else None


def current_end_caller() -> str | None:
    """The caller the current Studio conversation serves, `set_supplied_end_caller`'s,
    or `None` when it names none or one outside the `WEBSITE_CALLER` form. `None`
    inside `shared_work_context`, which serves no single caller."""
    if _shared_work.get():
        return None
    caller = _supplied_end_caller.get()
    return caller if caller is not None and WEBSITE_CALLER.fullmatch(caller) else None


def current_user_agent() -> str | None:
    """The current MCP request's `User-Agent`, whole, or `None`.

    Characters that are not printable ASCII (controls, tabs, accented letters)
    are dropped, then the value is stripped and clipped to `MAX_USER_AGENT_CHARS`
    (256). A header that is blank after that gives `None`, as does a call outside
    an HTTP request. The value is a valid header value and cannot forge a log
    field.
    """
    values = _request_headers(_USER_AGENT_HEADER)
    if not values:
        return None
    user_agent = values[0]
    cleaned = "".join(ch for ch in user_agent if ch.isascii() and ch.isprintable())
    return cleaned.strip()[:MAX_USER_AGENT_CHARS].strip() or None


def current_mcp_client() -> str | None:
    """The name the current MCP request's client gave in its `clientInfo`, or `None`.

    Read from the request's MCP session, the source the combined server's log line
    names the client from. On the stateless deployed server that is a 2026-07-28
    client's per-request `_meta` envelope, and only when it carries `clientInfo`
    with its capabilities; a 2025-11-25 client's tool calls arrive with no
    `clientInfo`, so they name none, and analytics reads `x-dfo-user-agent` for them.
    The stripped name is returned when it fully matches `MCP_CLIENT_NAME`, so the
    value is always a valid header value, and `MCP_CLIENT_INVALID` when it does not.
    `None` for a blank name, outside an MCP request and inside `shared_work_context`,
    which belongs to no client, an in-process call it makes included. Any other
    in-process call of the harness's (`common.service.supplied_call.in_process_call`) has no
    MCP session and names `HARNESS_MCP_CLIENT`, fastmcp's default client name.
    """
    if _shared_work.get():
        return None
    if in_process_call():
        return HARNESS_MCP_CLIENT
    # Imported here so that `import common` stays free of fastmcp, as in
    # `_request_headers`.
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
    """The surface the current shared work serves: inside `shared_work_context`,
    the surface it was built with, which a harness call made in that work carries
    into the child server it calls in process. `None` outside shared work, so an
    MCP request cannot name a surface, whatever `SURFACE_HEADER` it sends."""
    return _shared_surface.get() if _shared_work.get() else None


def current_surface() -> str | None:
    """The surface the current request's work serves, for work it starts that
    other requests may join (`shared_work_context`).

    The shared surface inside shared work (`current_shared_surface`). Otherwise `STUDIO_SURFACE` for a
    `CONVERSATION_CALLER`, `MCP_SURFACE` for a `WEBSITE_CALLER`, and `None` for
    any other caller or none.
    """
    caller = current_caller()
    if caller is None:
        return current_shared_surface()
    if CONVERSATION_CALLER.fullmatch(caller):
        return STUDIO_SURFACE
    if WEBSITE_CALLER.fullmatch(caller):
        return MCP_SURFACE
    return None


def visitor_credential(path: str | None) -> str | None:
    """The website-issued bearer for an API v2 request with time to complete."""
    found = _visitor_token(path)
    return None if found is None else found[0]


def signed_in(path: str) -> bool:
    """Whether dfo-apis reads the current caller of the `/v2` route `path` as an account
    (`dfo_apis.v2.callers.TRUST_RULES`), as `vouched_caller_headers` names it there. For a
    Studio conversation that is the tier of its visitor token, and with none whom it serves."""
    caller = current_caller()
    if caller is not None and CONVERSATION_CALLER.fullmatch(caller):
        if (found := _visitor_token(path)) is not None:
            return found[1] == "user"
        caller = current_end_caller()
    return caller is not None and caller.startswith("user:")


def _visitor_token(path: str | None) -> tuple[str, str] | None:
    """The website-issued bearer for a request to `path` and the tier it states."""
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
    """Whether `path` is one of dfo-apis' `/v2` routes."""
    return path is not None and (path == "/v2" or path.startswith("/v2/"))


def vouched_caller_headers(
    principal: str | None,
    *,
    caller_required: bool = False,
    path: str | None = None,
    component_create: bool = False,
) -> dict[str, str]:
    """The headers that name the current request's caller to dfo-apis.

    Sent when this process holds `principal`, the secret dfo-apis shares with
    its first-party callers, and the caller has a form dfo-apis accepts beside
    it. For a `WEBSITE_CALLER`, an MCP client the website named by address
    (`ip:`), or by the account behind its API key (`user:`):
    `CALLER_PRINCIPAL_HEADER`, `CALLER_HEADER`, `SURFACE_HEADER` as
    `MCP_SURFACE`, `USER_AGENT_HEADER` when `current_user_agent` finds one, and
    `MCP_CLIENT_HEADER` when `current_mcp_client` finds the client's name (or
    `invalid`), which only a call whose `clientInfo` reached the server carries.
    dfo-apis counts that client's or account's allowance. For a
    `CONVERSATION_CALLER` from the harness: `CALLER_PRINCIPAL_HEADER` and
    `CALLER_HEADER`, `TURN_HEADER` when `current_turn` names the turn, and
    `END_CALLER_HEADER` when `current_end_caller` names whom the conversation
    serves, with no surface, user agent or MCP client, since
    dfo-apis reads Studio from the caller's prefix and the User-Agent is the
    harness's own. For shared work (`current_shared_surface`):
    `CALLER_PRINCIPAL_HEADER` and `SURFACE_HEADER` as the shared surface, with
    no caller and no turn, which dfo-apis logs under that surface with no
    caller. Empty otherwise, and dfo-apis counts the call against this service.

    `caller_required` marks a call to a door that names the caller an allowance
    counts against (`dfo_platform.caller.resolve_caller`): pins, new exports,
    and presentation's card and share writes. Every `/v2` path is such a door.
    Those doors refuse a vouched request that names no caller, so shared work
    sends them nothing. The other mint, analysis and read doors only log the
    caller, so shared work names its surface on them. A door that names the caller and is called without
    `caller_required` refuses shared work's call 400 `request_invalid`, so a
    missing flag fails loudly.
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
    """The frame store's `writer` for a frame written now: the caller, or
    `ANONYMOUS_WRITER` when there is none."""
    return current_caller() or ANONYMOUS_WRITER


def conversation_caller(conversation: str) -> str:
    """The caller the harness sends for `conversation`: `conversation:` and
    the first 32 hex characters of the key's SHA-256.

    The key holds the principal and a client-minted conversation id, and the
    caller reaches GCS metadata, apis' lease records and logs, so only
    the digest leaves the process. It has a fixed length and is always a
    valid header value.
    """
    digest = hashlib.sha256(conversation.encode()).hexdigest()
    return f"conversation:{digest[:_CONVERSATION_DIGEST_CHARS]}"


def set_supplied_caller(caller: str | None) -> None:
    """Make `current_caller` return `caller` for the rest of the current context,
    header or not. `None` hands the caller back to the header.

    For a process that calls dfo-apis for a caller outside any MCP request: the
    harness names a Studio turn's conversation this way, so the dfo-apis calls
    its graph makes in process (`vouched_caller_headers`) carry the caller its
    MCP calls name. Set it in a request's own context, which every task the
    request spawns copies.
    """
    _supplied.set(caller)


def set_supplied_turn(turn: str | None) -> None:
    """Make `current_turn` return `turn` for the rest of the current context,
    header or not. `None` hands the turn back to the header.

    The turn's counterpart of `set_supplied_caller`: the harness names a Studio
    turn this way beside its conversation, so the dfo-apis calls its graph makes
    in process carry the turn its MCP calls name.
    """
    _supplied_turn.set(turn)


def set_supplied_end_caller(caller: str | None) -> None:
    """Make `current_end_caller` return `caller` for the rest of the current context.
    `None` names no end caller.

    The harness names the visitor or account a Studio turn serves this way, beside its
    conversation (`set_supplied_caller`), so every dfo-apis call the turn makes counts
    under that caller's allowance.
    """
    _supplied_end_caller.set(caller)


def shared_work_context(*, surface: str | None) -> Context:
    """A fresh context for work other requests join, serving `surface`, one of
    `SHARED_SURFACES`, or no surface for `None`.

    Build it where such work starts, such as a replay two conversations both
    wait on or a fetch several MCP requests share, and run the work in it
    (`asyncio.create_task(..., context=...)`). It holds nothing of the request
    that happened to start the work: every ContextVar reads its default, so the
    work runs on no caller's deadline or budget, names no caller and no turn,
    and records on no request's trace. It sets two of its own:
    `in_shared_work` is true, and `current_shared_surface` is `surface`, which
    its dfo-apis calls name (`vouched_caller_headers`). `current_caller`,
    `current_turn` and `current_user_agent` read no header of an MCP request
    there (`in_shared_work`), and `current_mcp_client` names no client. Name
    only a surface every request that can join the work belongs to: key work
    requests of several surfaces can join by surface, and pass the starter's
    `current_surface`. A sub-task of the work joins no one new, so it copies the
    current context as `asyncio.create_task` does by default.

    Raises:
        ValueError: `surface` is neither `None` nor in `SHARED_SURFACES`.
    """
    if surface is not None and surface not in SHARED_SURFACES:
        raise ValueError(f"{surface!r} is not a surface shared work can serve")
    context = Context()
    context.run(_shared_work.set, True)
    context.run(_shared_surface.set, surface)
    return context


def in_shared_work() -> bool:
    """Whether the current context is one `shared_work_context` built, so the
    work it runs belongs to no single caller."""
    return _shared_work.get()


@contextmanager
def supplied_caller(caller: str) -> Generator[None]:
    """Make `current_caller` return `caller` inside the block, header or not.

    For a server driven through an in-memory client, which sends no
    headers. Open the client inside the block. The server's tasks copy the
    context when the client connects.
    """
    token = _supplied.set(caller)
    try:
        yield
    finally:
        _supplied.reset(token)
