"""A network-blocking pytest fixture, for a test module to import by name."""

from __future__ import annotations

import socket
from collections.abc import Iterator
from typing import Any

import pytest

_NETWORK_BLOCKED_MESSAGE = "network access is blocked in this test suite"


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """`AF_UNIX` is left alone: asyncio's event loop opens an `AF_UNIX` socketpair for its
    self-pipe, and blocking `socket.socket` outright breaks it.
    """
    real_socket = socket.socket

    def _guarded_socket(family: int = socket.AF_INET, *args: Any, **kwargs: Any) -> socket.socket:
        if family in (socket.AF_INET, socket.AF_INET6):
            raise RuntimeError(_NETWORK_BLOCKED_MESSAGE)
        return real_socket(family, *args, **kwargs)

    def _blocked(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError(_NETWORK_BLOCKED_MESSAGE)

    monkeypatch.setattr(socket, "socket", _guarded_socket)
    monkeypatch.setattr(socket, "create_connection", _blocked)
    monkeypatch.setattr(socket, "getaddrinfo", _blocked)
    yield
