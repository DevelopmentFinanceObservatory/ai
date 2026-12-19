"""Fixtures the eval tests run under.

The eval tests drive the harness, so they run under the harness suite's
autouse guards (`testkit.harness.guards`) and request `helium_studio` and
`pg_engine` from `testkit.harness.fixtures`.
"""

from __future__ import annotations

from testkit.env import no_jev_key  # noqa: F401 -- a fixture, found by name
from testkit.harness.fixtures import helium_studio, pg_engine  # noqa: F401 -- fixtures, found by name
from testkit.harness.guards import *  # noqa: F403 -- the autouse guards, found by name
