"""Stored expectations for the tests that run one planner script and check its output.

Each test runs the planner and checks what the run produced
against one JSON file, `fixtures/planner_runs/<name>.json`, named for the test
module, the test and its parameters (`expectation_name`).

A value many files would repeat whole, such as a request's config with the
planner's instruction and tool declarations, is stored once as
`fixtures/planner_runs/shared/<name>.json`, named for what it holds, and a file
holds `{"shared": "<name>"}` in its place (`shared`). Comparisons put each such
value back first, so they stay whole.

Rewrite the files after a change that moves what the planner produces, then run
the same tests again without the variable to check them:

    PLANNER_EXPECTATIONS=write \\
        uv run --package harness pytest services/harness/tests/agents/host/test_planner_turns.py \\
        services/harness/tests/agents/host/test_planner_events.py \\
        services/harness/tests/telemetry/test_planner_spans.py

A write run writes only a file whose JSON value it changes, and keeps each key of a
stored expectation that its test names `unread` (`expect`), so a run moves
exactly the files its change moves. It deletes nothing, so the file of a
test that has gone stays until it is removed by hand.
`test_planner_expectations.py` checks that this list names every test module
that stores an expectation.

A write run fails each test whose file it wrote or changed, so it cannot pass
while an expectation changed.
"""

from __future__ import annotations

import difflib
import json
import os
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import Any

import pytest

PLANNER_RUNS = Path(__file__).parents[2] / "fixtures" / "planner_runs"
_SHARED = PLANNER_RUNS / "shared"
_WRITING = os.environ.get("PLANNER_EXPECTATIONS") == "write"


_PRODUCED: dict[str, Any] = {}
_CHANGED: list[Path] = []


def expectation_name(request: pytest.FixtureRequest) -> str:
    node = request.node
    name = f"{request.module.__name__.rsplit('.', 1)[-1]}/{node.originalname}"
    callspec = getattr(node, "callspec", None)
    if callspec is None:
        return name
    return f"{name}/{''.join(c if c.isalnum() or c in '._-' else '_' for c in callspec.id)}"


def as_json(value: Any) -> Any:
    return json.loads(json.dumps(value, default=_mapping, allow_nan=False))


def _mapping(value: object) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    raise TypeError(f"{type(value).__name__} is not JSON: {value!r}")


def _dumped(value: Any) -> str:
    return json.dumps(value, indent=2, ensure_ascii=True) + "\n"


def shared(value: Any, name: str) -> dict[str, str]:
    """A reference to `value`, stored once as `shared/<name>.json`.

    Each value is checked against that file as it is named, so a test may give several equal values
    one name. A write run fails when one session gives two different values one name.
    """
    produced = as_json(value)
    path = _SHARED / f"{name}.json"
    if _WRITING:
        if name in _PRODUCED and _PRODUCED[name] != produced:
            pytest.fail(f"two values named shared/{name}.json", pytrace=False)
        if _stored_value(path) != produced:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(_dumped(produced))
            _CHANGED.append(path)
    else:
        stored = _stored_shared(name)
        if produced != stored:
            pytest.fail(_difference(stored, produced, name=f"shared/{name}"), pytrace=False)
    _PRODUCED[name] = produced
    return {"shared": name}


_ABSENT = object()


def _stored_value(path: Path) -> Any:
    return json.loads(path.read_text()) if path.exists() else _ABSENT


def _stored_shared(name: str) -> Any:
    path = _SHARED / f"{name}.json"
    if not path.exists():
        pytest.fail(f"no shared value {path.relative_to(PLANNER_RUNS)}", pytrace=False)
    return json.loads(path.read_text())


def _difference(stored: Any, produced: Any, *, name: str) -> str:
    return "\n".join(
        difflib.unified_diff(
            _dumped(stored).splitlines(),
            _dumped(produced).splitlines(),
            fromfile=f"{name} (stored)",
            tofile=f"{name} (produced)",
            lineterm="",
        )
    )


def resolved(value: Any, *, produced: bool = False) -> Any:
    """`value` with each `shared` reference put back as the stored value, or with `produced` as the
    one this session last produced.
    """
    if isinstance(value, dict):
        if value.keys() == {"shared"} and isinstance(value["shared"], str):
            name = value["shared"]
            if produced:
                return _PRODUCED[name]
            return _stored_shared(name)
        return {key: resolved(item, produced=produced) for key, item in value.items()}
    if isinstance(value, list):
        return [resolved(item, produced=produced) for item in value]
    return value


def expected(name: str) -> Any:
    path = PLANNER_RUNS / f"{name}.json"
    if not path.exists():
        pytest.fail(
            f"no stored expectation {path.relative_to(PLANNER_RUNS)}: "
            "write it with PLANNER_EXPECTATIONS=write",
            pytrace=False,
        )
    return resolved(json.loads(path.read_text()))


def assert_json_equal(produced: Any, stored: Any, *, name: str) -> None:
    produced = as_json(produced)
    whole = resolved(produced, produced=True)
    if produced == stored and whole == resolved(stored):
        return
    diff = _difference(resolved(stored), whole, name=name)
    pytest.fail(diff or f"{name}: a shared value is named differently", pytrace=False)


def expect(name: str, value: Any, *, unread: Collection[str] = ()) -> None:
    """Assert that `value` equals the stored expectation `name`.

    `unread` names keys of the stored object that `value` leaves out. They stay in the file and are
    not compared. `PLANNER_EXPECTATIONS=write` writes the file, and the test fails when that changed
    one.
    """
    produced = as_json(value)
    path = PLANNER_RUNS / f"{name}.json"
    if unread and path.exists():
        stored = json.loads(path.read_text())
        kept = {key: stored[key] for key in unread if key in stored}
        produced = {**kept, **produced}
        produced = {key: produced[key] for key in [*stored, *produced] if key in produced}
    if _WRITING:
        changed = [*_CHANGED]
        _CHANGED.clear()
        if _stored_value(path) != produced:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(_dumped(produced))
            changed.append(path)
        if changed:
            wrote = ", ".join(str(each.relative_to(PLANNER_RUNS)) for each in changed)
            pytest.fail(f"wrote {wrote}", pytrace=False)
        return
    if not path.exists():
        expected(name)
    assert_json_equal(produced, json.loads(path.read_text()), name=name)
