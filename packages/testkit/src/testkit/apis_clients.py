"""Hold every reply dfo-ai's dfo-apis clients receive to the pinned contract.

Four classes send every request dfo-ai makes to dfo-apis (`LiveApisClient`,
`UpstreamClient`, `PlatformAssembler` and `RunnerClient`), each through the
`httpx2.AsyncClient` it keeps as `_client`. `replies_held` makes that attribute answer
through a check, so a reply is held to the contract as the client receives it
(`testkit.stub_transport.checked_reply`), however the test serves it: a transport of any
class, built anywhere, or a send method of httpx2 patched on an instance or on its class.
The root `conftest.py` installs it for the whole test run. A reply the test marks with
`off_contract` is received unchecked.

What a replaced method of one of the four answers reaches no check. A replacement set on
an instance may therefore raise or answer nothing alone, and one that answers fails here.
One set on the class, and a class that stands in for a client or subclasses one, is found in
the suites' source by `tests/test_apis_clients.py`, which names each it allows. A replaced
function that calls a client, and a client in a subprocess, are seen by neither. A body that
is not JSON, such as an event stream, is held to its status, media type and headers alone
(`testkit.v2_contract`).
"""

from __future__ import annotations

import inspect
from collections.abc import AsyncGenerator, Callable, Generator
from contextlib import AbstractAsyncContextManager, asynccontextmanager, contextmanager
from contextvars import ContextVar
from typing import Any, override

import httpx2
import pytest

from testkit.refusals import refuse
from testkit.stub_transport import checked_reply, origin

_VERBS = {name: name.upper() for name in ("get", "post", "put", "patch", "delete", "head")}
_SENDS = frozenset({"request", "send", *_VERBS})
_v2_requests: ContextVar[list[str] | None] = ContextVar("v2_requests", default=None)


@contextmanager
def only_v2_apis_requests() -> Generator[list[str]]:
    """Record dfo-apis requests and refuse any public v1 path in this test."""
    paths: list[str] = []
    token = _v2_requests.set(paths)
    try:
        yield paths
    finally:
        _v2_requests.reset(token)


def _hold_request(client: httpx2.AsyncClient, request: httpx2.Request, *, record: bool) -> None:
    paths = _v2_requests.get()
    if paths is None or origin(request.url) != origin(client.base_url):
        return
    path = request.url.path
    if path == "/api" or path.startswith("/api/"):
        refuse(f"v2 flow sent {request.method} to public v1 route {path}")
    if record:
        paths.append(path)


def _stated(name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[str, Any]:
    """The method and URL a call of httpx2's method `name` states."""
    if name == "send":
        request = args[0] if args else kwargs["request"]
        return request.method, request.url
    given = iter(args)
    method = _VERBS[name] if name in _VERBS else kwargs.get("method") or next(given)
    return method, kwargs["url"] if "url" in kwargs else next(given)


class _Checked:
    """An `httpx2.AsyncClient` whose replies are checked as they are received. Reading or
    setting any other attribute reads or sets the client's own."""

    def __init__(self, client: httpx2.AsyncClient) -> None:
        object.__setattr__(self, "_held", client)

    def __getattr__(self, name: str) -> Any:
        client: httpx2.AsyncClient = object.__getattribute__(self, "_held")
        value = getattr(client, name)
        if name in _SENDS:
            return self._sending(client, name, value)
        return self._streaming(client, value) if name == "stream" else value

    @override
    def __setattr__(self, name: str, value: object) -> None:
        setattr(object.__getattribute__(self, "_held"), name, value)

    @override
    def __delattr__(self, name: str) -> None:
        delattr(object.__getattribute__(self, "_held"), name)

    @staticmethod
    def _sending(client: httpx2.AsyncClient, name: str, send: Callable[..., Any]) -> Any:
        async def sent(*args: Any, **kwargs: Any) -> httpx2.Response:
            stated = _stated(name, args, kwargs)
            if _v2_requests.get() is not None:
                _hold_request(client, client.build_request(*stated), record=True)
            response = await send(*args, **kwargs)
            await _check(client, response, stated)
            return response

        return sent

    @staticmethod
    def _streaming(
        client: httpx2.AsyncClient,
        stream: Callable[..., AbstractAsyncContextManager[httpx2.Response]],
    ) -> Any:
        @asynccontextmanager
        async def streamed(*args: Any, **kwargs: Any) -> AsyncGenerator[httpx2.Response]:
            stated = _stated("request", args, kwargs)
            if _v2_requests.get() is not None:
                _hold_request(client, client.build_request(*stated), record=True)
            async with stream(*args, **kwargs) as response:
                await _check(client, response, stated)
                yield response

        return streamed


async def _check(client: httpx2.AsyncClient, response: object, stated: tuple[str, Any]) -> None:
    """Hold `response`, and each redirect followed to reach it, to the contract where it
    came from `client`'s own origin. A reply holding no request answers `stated`."""
    if not isinstance(response, httpx2.Response):
        refuse(f"{stated}: {type(response)} is no reply")
    for reply in (*response.history, response):
        try:
            request = reply.request
        except RuntimeError:
            request = client.build_request(*stated)
        _hold_request(client, request, record=False)
        if origin(request.url) == origin(client.base_url):
            await checked_reply(request, reply)


class _CheckedClient:
    """The `_client` attribute of a dfo-apis client: read as its `httpx2.AsyncClient`,
    checking each reply (`_Checked`)."""

    def __get__(self, holder: object | None, owner: type) -> Any:
        if holder is None:
            return self
        try:
            return _Checked(vars(holder)["_client"])
        except KeyError:
            raise AttributeError("_client") from None

    def __set__(self, holder: object, client: Any) -> None:
        vars(holder)["_client"] = client


def _set_checked(holder: object, name: str, value: Any) -> None:
    """Set `name` on `holder`, a replacement of one of its class's methods as one that may
    raise or answer nothing alone: a reply it answered with would be held to no contract."""
    replaces = callable(getattr(type(holder), name, None))
    if replaces and getattr(value, "__self__", None) is not holder:
        value = _answering_nothing(f"{type(holder).__name__}.{name}", value)
    object.__setattr__(holder, name, value)


def _answering_nothing(method: str, replacement: Callable[..., Any]) -> Callable[..., Any]:
    def refused(answer: object) -> None:
        if answer is not None:
            refuse(
                f"{method} is replaced by one that answers, so what it answers is held to no "
                "contract: serve the reply through a transport"
            )

    if inspect.iscoroutinefunction(replacement):

        async def awaited(*args: Any, **kwargs: Any) -> None:
            refused(await replacement(*args, **kwargs))

        return awaited
    return lambda *args, **kwargs: refused(replacement(*args, **kwargs))


@contextmanager
def replies_held(*clients: type) -> Generator[None]:
    """Each reply an instance of `clients` receives from dfo-apis is held to the contract."""
    with pytest.MonkeyPatch.context() as patch:
        for client in clients:
            patch.setattr(client, "_client", _CheckedClient(), raising=False)
            patch.setattr(client, "__setattr__", _set_checked)
        yield
