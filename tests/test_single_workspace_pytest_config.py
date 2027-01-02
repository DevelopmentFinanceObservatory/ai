"""Only the workspace root's `pyproject.toml` may have pytest configuration.

pytest takes the first ancestor of the test path with configuration as `rootdir`, and does not
collect a `conftest.py` above it. A member's table would silently drop the root `conftest.py`, whose
autouse fixture keeps a developer's real `.env` out of the suite.
"""

from __future__ import annotations

import pytest
from _pytest.config.findpaths import locate_config


def test_no_member_pyproject_carries_pytest_config(pytestconfig: pytest.Config) -> None:
    root = pytestconfig.rootpath
    offenders = {}
    for pyproject in sorted(root.glob("*/*/pyproject.toml")):
        rootdir, inifile, _, _ = locate_config(pyproject.parent, [pyproject.parent])
        if rootdir != root:
            offenders[str(pyproject.relative_to(root))] = str(inifile)
    assert not offenders, (
        "these member pyproject.toml files carry pytest configuration that "
        f"shadows the workspace root's: {offenders}"
    )
