"""Environment fixtures."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator

import pytest
from common.moves.jev import jev_settings


def clean_env(names: Iterable[str]) -> Callable[..., None]:
    """Build an autouse fixture that unsets `names` for each test.

    Assign the result to a module-level name in the test module that needs it:
    `_clean_env = clean_env(("PORT", "DATABASE_URL"))`.
    """
    held = tuple(names)

    @pytest.fixture(autouse=True)
    def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
        """Isolate tests from any of these variables set in the ambient environment."""
        for var in held:
            monkeypatch.delenv(var, raising=False)

    return _clean_env


@pytest.fixture(autouse=True)
def no_jev_key(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """No test reaches Jev. A blank `DFO_JEV_API_KEY` reads as unset
    (`common.moves.jev.jev_settings`) and outranks a `.env` file's key."""
    monkeypatch.setenv("DFO_JEV_API_KEY", "")
    jev_settings.cache_clear()
    yield
    jev_settings.cache_clear()
