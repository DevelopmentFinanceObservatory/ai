"""Journey files: ordered tool calls whose arguments may read earlier results.

`${<step>.<key>}` in a string of `args` reads the handle `<key>` of an earlier step, and `.<n>`
after the key indexes a list handle. A string that is one reference and nothing else takes the
handle's value whole, list or object included.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

JOURNEY_DIR = Path(__file__).parent / "journeys"

_REFERENCE = re.compile(r"\$\{(?P<path>[A-Za-z0-9_\-]+(?:\.[A-Za-z0-9_\-]+)+)\}")


class MissingReferenceError(LookupError):
    """A step's argument reads a handle no earlier step offered."""


@dataclass(frozen=True, kw_only=True)
class Step:
    id: str
    tool: str
    args: dict[str, Any]
    note: str | None = None

    @property
    def draws_chart(self) -> bool:
        """Whether the step's reply depends on the client's view support."""
        if self.tool == "chart":
            return True
        steps = self.args.get("steps") if self.tool == "run_steps" else None
        return isinstance(steps, list) and any(
            isinstance(step, Mapping) and step.get("op") == "chart" for step in steps
        )


@dataclass(frozen=True, kw_only=True)
class Journey:
    name: str
    steps: tuple[Step, ...]
    note: str | None = None


def load(names: str, *, directory: Path = JOURNEY_DIR) -> list[Journey]:
    """Raises `ValueError` when two journeys share a name, which would merge their calls."""
    if names == "all":
        paths = sorted(directory.glob("*.json"))
    else:
        paths = [directory / f"{name.strip()}.json" for name in names.split(",")]
    loaded = [parse(json.loads(path.read_text())) for path in paths]
    named = [journey.name for journey in loaded]
    if len(set(named)) != len(named):
        raise ValueError(f"journeys repeat a name: {', '.join(named)}")
    return loaded


def parse(data: Mapping[str, Any]) -> Journey:
    steps = tuple(
        Step(id=step["id"], tool=step["tool"], args=step.get("args", {}), note=step.get("note"))
        for step in data["steps"]
    )
    ids = [step.id for step in steps]
    if len(set(ids)) != len(ids):
        raise ValueError(f"journey {data['name']} repeats a step id")
    return Journey(name=data["name"], steps=steps, note=data.get("note"))


def resolve(value: Any, results: Mapping[str, Mapping[str, Any]]) -> Any:
    if isinstance(value, Mapping):
        return {key: resolve(item, results) for key, item in value.items()}
    if isinstance(value, list):
        return [resolve(item, results) for item in value]
    if not isinstance(value, str):
        return value
    if (whole := _REFERENCE.fullmatch(value)) is not None:
        return _lookup(whole["path"], results)
    return _REFERENCE.sub(lambda match: str(_lookup(match["path"], results)), value)


def _lookup(path: str, results: Mapping[str, Mapping[str, Any]]) -> Any:
    step, key, *rest = path.split(".")
    if step not in results:
        raise MissingReferenceError(f"${{{path}}}: step {step} has no result")
    if key not in results[step]:
        offered = ", ".join(sorted(results[step])) or "none"
        raise MissingReferenceError(f"${{{path}}}: step {step} offers no {key} (offers {offered})")
    value = results[step][key]
    for part in rest:
        try:
            value = value[int(part)] if isinstance(value, list) else value[part]
        except (IndexError, KeyError, ValueError, TypeError):
            raise MissingReferenceError(f"${{{path}}}: no {part} in {key}") from None
    return value
