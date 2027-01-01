"""Hold every reply dfo-ai's dfo-apis clients receive to the pinned contract, however the test
serves it. The root `conftest.py` installs it for the whole test run.

A client in a subprocess is not seen here, nor is a replacement set on a client's class.
`tests/test_apis_clients.py` finds the replacements in the suites' source and names each it allows.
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
    """Set `name` on `holder`, as a replacement that may raise or answer nothing but not reply: a
    reply it answered with would be checked against no contract.
    """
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
    with pytest.MonkeyPatch.context() as patch:
        for client in clients:
            patch.setattr(client, "_client", _CheckedClient(), raising=False)
            patch.setattr(client, "__setattr__", _set_checked)
        yield
