"""The eval tests drive the harness, so they run under the harness suite's autouse guards."""

from __future__ import annotations

import pytest
from testkit.env import no_jev_key  # noqa: F401 -- a fixture, found by name
from testkit.harness.fixtures import helium_studio, pg_engine  # noqa: F401 -- fixtures, found by name
from testkit.harness.guards import *  # noqa: F403 -- the autouse guards, found by name


@pytest.fixture(autouse=True)
def _publish_principal(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without `DATASETS_FIRST_PARTY_PRINCIPAL`, `evals.planner_entry.run` refuses to build the
    stated-scope reader.
    """
    monkeypatch.setenv("DATASETS_FIRST_PARTY_PRINCIPAL", "test-publish-principal")
