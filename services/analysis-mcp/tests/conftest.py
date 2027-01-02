"""This directory must have no `__init__.py`. The service directory's name has a hyphen, so it
cannot be a package, and with an `__init__.py` every service's tests would resolve to the same
dotted name, `tests.<module>`. Under `--import-mode=importlib` pytest then silently reuses the
first `test_server.py` or `test_settings.py` it imported for every later one, and the others'
cases never run.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from analysis_mcp.derive.sources import derived_apis_holder
from analysis_mcp.runner.derived import runner_holder
from common.materialisation.stores.holder import set_store
from testkit.env import no_jev_key  # noqa: F401 -- a fixture, found by name
from testkit.harness.analysis_reads import hold_no_dataset


@pytest.fixture(autouse=True)
def _no_dataset_held(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    hold_no_dataset(monkeypatch)
    yield
    runner_holder.set(None)
    derived_apis_holder.set(None)


@pytest.fixture(autouse=True)
async def _reset_materialisation_store() -> Any:
    """The suite runs in one process, so a store left set would reach a later test."""
    yield
    set_store(None)
