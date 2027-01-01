"""No two test files in a run may resolve to the same dotted module name under
`--import-mode=importlib`. Pytest would silently reuse the first module for both, so the second
file's tests never run. The check reads the names pytest assigned, so it is right for a partial
run too.
"""

from __future__ import annotations

from pathlib import Path

import pytest


def test_no_two_collected_test_files_share_a_dotted_module_name(
    request: pytest.FixtureRequest,
) -> None:
    files_by_module_name: dict[str, set[Path]] = {}
    for item in request.session.items:
        module = getattr(item, "module", None)
        if module is None:
            continue
        files_by_module_name.setdefault(module.__name__, set()).add(Path(item.path))

    collisions = {name: paths for name, paths in files_by_module_name.items() if len(paths) > 1}
    assert not collisions, f"test files collide on one pytest module name: {collisions}"
