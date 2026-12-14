"""The entries `collect` gathers from every recorded resolve envelope hold no wire
objects, so a collector of another answer shape can fill the same entries.

The envelopes are the ones the evals and the tests hold: the search envelope in the
`_meta` of each recorded `search` and `resolve_definition` answer under
`evals/src/evals/planner_entry/cases/*/*/answers/`, the `searches[*].envelope` of each
case's `recording.json`, every JSON fixture under a package's `tests/fixtures/` that
carries `parts`, and the digest corpus (`support/digest_corpus.py`).
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from common.apis.held_back import HeldBack
from data_mcp.search.digest import collect

from ..support.digest_corpus import CASES

_ROOT = Path(__file__).resolve().parents[4]
_ENVELOPE_META = "org.one.dfo/search_envelope"


def _recorded_envelopes() -> Iterator[tuple[str, Mapping[str, Any]]]:
    cases = _ROOT / "evals/src/evals/planner_entry/cases"
    for path in sorted(cases.glob("*/*/answers/*.json")):
        meta = json.loads(path.read_text())["answer"].get("meta") or {}
        if (envelope := meta.get(_ENVELOPE_META)) is not None:
            yield str(path.relative_to(_ROOT)), envelope
    for path in sorted(cases.glob("*/*/recording.json")):
        for index, search in enumerate(json.loads(path.read_text()).get("searches") or []):
            if "envelope" in search:
                yield f"{path.relative_to(_ROOT)}#{index}", search["envelope"]
    for path in sorted(_ROOT.glob("*/*/tests/fixtures/**/*.json")):
        body = json.loads(path.read_text())
        if isinstance(body, dict) and "parts" in body:
            yield str(path.relative_to(_ROOT)), body
    for case in CASES:
        yield f"digest_corpus:{case.id}", case.envelope


_ENVELOPES = dict(_recorded_envelopes())


def _wire_free(value: object, where: str) -> Iterator[str]:
    """The paths under `value` holding anything but entries, tuples, scalars and
    `HeldBack` runs."""
    if value is None or isinstance(value, str | int | bool | HeldBack):
        return
    if isinstance(value, tuple):
        for index, item in enumerate(value):
            yield from _wire_free(item, f"{where}[{index}]")
        return
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        for field in dataclasses.fields(value):
            yield from _wire_free(getattr(value, field.name), f"{where}.{field.name}")
        return
    yield f"{where}: {type(value).__name__}"


def test_entries_hold_no_wire_objects() -> None:
    """A collector of another answer shape fills the same entries, so they hold no
    mapping or list read from the v1 envelope."""
    leaks = {
        source: leaked
        for source, envelope in _ENVELOPES.items()
        if (leaked := list(_wire_free(collect(envelope), "entries")))
    }
    assert leaks == {}
