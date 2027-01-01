"""The turn's state slots: each shared key, declared once with its load and dump.

The key constant beside a slot stays the stored schema, for operations that move stored JSON by
name.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, MutableMapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Protocol

from pydantic import BaseModel, ValidationError

from harness.plan.terms.records import warn_left_out


class SessionState(Protocol):
    def get(self, key: str, default: Any = None, /) -> Any: ...

    def __setitem__(self, key: str, value: Any, /) -> None: ...

    def copy(self) -> dict[str, Any]: ...


def _same(value: Any) -> Any:
    return value


def _stored(value: Any) -> Any:
    """`value`, with a read-only view as a dict, which JSON and `copy.deepcopy` take."""
    if isinstance(value, Mapping) and not isinstance(value, dict):
        return dict(value)
    return value


@dataclass(frozen=True, slots=True)
class Slot[R, W = R]:
    """One key of a turn's state: how its stored JSON is read (`R`) and written (`W`).

    `load` gets `None` when the key is unset. A reader that has to tell an unset key from an empty
    value reads the key itself.
    """

    key: str
    load: Callable[[Any], R] = _same
    dump: Callable[[W], Any] = _stored

    def read(self, state: SessionState | Mapping[str, Any]) -> R:
        return self.load(state.get(self.key))

    def write(self, state: SessionState | MutableMapping[str, Any], value: W) -> None:
        state[self.key] = self.dump(value)


def view_of(raw: Any) -> Mapping[str, Any]:
    """The dict stored as `raw` as a read-only view, empty when the key is unset.

    An assignment through it raises `TypeError`, so every change is a write of the key, which
    `RecordingState` records. Its entries are the stored objects, so change a copy. `json.dumps`,
    `copy.deepcopy` and a pydantic `dict` field refuse the view: pass them `dict(view)`.
    """
    return MappingProxyType(raw or {})


def tuple_of(raw: Any) -> tuple[Any, ...]:
    """The list stored as `raw` as a tuple, so it cannot be changed in place."""
    return tuple(raw or ())


_EMPTY_VIEW: Mapping[str, Any] = MappingProxyType({})


def view_of_dict(raw: Any) -> Mapping[str, Any]:
    """`view_of` for keys whose readers take a stored value of another type as it is.

    It reads as `raw or {}` does, where `view_of` raises or wraps such a value.
    """
    if isinstance(raw, dict):
        return MappingProxyType(raw)
    return raw or _EMPTY_VIEW


def tuple_of_list(raw: Any) -> tuple[Any, ...]:
    """`tuple_of` for keys whose readers take a stored value of another type as it is.

    It reads as `raw or ()` does, where `tuple_of` raises or splits such a value.
    """
    if isinstance(raw, list):
        return tuple(raw)
    return raw or ()


def valid_entries[M: BaseModel](
    raw: Any, model: type[M], *, logger: logging.Logger, state_key: str
) -> list[M]:
    """The entries of the list stored as `raw` that `model` validates, in order.

    One a release with other fields wrote is left out and logged on `logger`.
    """
    held: list[M] = []
    errors: list[ValidationError] = []
    for entry in raw or ():
        try:
            held.append(model.model_validate(entry))
        except ValidationError as exc:
            errors.append(exc)
    if errors:
        warn_left_out(logger, state_key, errors, entries=len(errors))
    return held
