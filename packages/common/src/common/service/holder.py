from __future__ import annotations

from collections.abc import Callable
from typing import Protocol


class _Closeable(Protocol):
    async def aclose(self) -> None: ...


class Holder[T: _Closeable]:
    """One process-wide `T`, built on the first `get()` unless one was `set()`."""

    def __init__(self, *, default_factory: Callable[[], T]) -> None:
        self._default_factory = default_factory
        self._value: T | None = None

    def set(self, value: T | None) -> None:
        self._value = value

    def get(self) -> T:
        if self._value is None:
            self._value = self._default_factory()
        return self._value

    def is_set(self) -> bool:
        """Does not build the default."""
        return self._value is not None

    async def aclose(self) -> None:
        # Not through `get()`, which would build a value no caller ever used.
        if self._value is not None:
            await self._value.aclose()
            self._value = None
