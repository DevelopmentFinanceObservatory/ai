"""Fixtures the tests of the harness test doubles run under: the harness
suite's autouse guards (`testkit.harness.guards`)."""

from __future__ import annotations

from testkit.env import no_jev_key  # noqa: F401 -- a fixture, found by name
from testkit.harness.guards import *  # noqa: F403 -- the autouse guards, found by name
