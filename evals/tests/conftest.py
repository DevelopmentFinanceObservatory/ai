"""Fixtures the eval tests run under.

The eval tests drive the harness, so they run under the harness suite's
autouse guards (`testkit.harness.guards`) and request `hydrogen_studio` and
`pg_engine` from `testkit.harness.fixtures`.
"""

from __future__ import annotations

import pytest
from testkit.env import no_jev_key  # noqa: F401 -- a fixture, found by name
from testkit.harness.fixtures import hydrogen_studio, pg_engine  # noqa: F401 -- fixtures, found by name
from testkit.harness.guards import *  # noqa: F403 -- the autouse guards, found by name


@pytest.fixture(autouse=True)
def _publish_principal(monkeypatch: pytest.MonkeyPatch) -> None:
    """Set `DATASETS_FIRST_PARTY_PRINCIPAL`, without which `evals.planner_entry.run`
    refuses to build the stated-scope reader production's planner reads through
    (`harness.wiring.build_stated_scope_reader`), as the harness suite sets it."""
    monkeypatch.setenv("DATASETS_FIRST_PARTY_PRINCIPAL", "test-publish-principal")
