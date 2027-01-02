"""The turn's state slots: each key a turn's nodes share, declared once with
the load that reads its stored JSON and the dump that writes it.

A turn's state is one JSON object, stored whole in `turn_cursors.state`
(`harness.turn.store`). A slot sits beside its key's constant and is named
for it, `_SLOT` in place of `_KEY` or `_STATE_KEY`. The constant stays the
stored schema: tests build stored states with it, and the operations that
move a key's stored JSON by name use it.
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
    """What the agents need of session state: read a key, write a key, and copy
    the whole, into a dict whose later writes are its own."""

    def get(self, key: str, default: Any = None, /) -> Any: ...

    def __setitem__(self, key: str, value: Any, /) -> None: ...

    def copy(self) -> dict[str, Any]: ...


def _same(value: Any) -> Any:
    return value


def _stored(value: Any) -> Any:
    """`value` as a slot stores it by default: a mapping that is not a dict,
    such as the read-only view a `view_of` slot reads, as a dict of its
    items, which JSON and `copy.deepcopy` take; any other value as it is."""
    if isinstance(value, Mapping) and not isinstance(value, dict):
        return dict(value)
    return value


@dataclass(frozen=True, slots=True)
class Slot[R, W = R]:
    """One key of a turn's state: the JSON stored under `key`, the value a
    read gives (`R`) and the value a write takes (`W`). `load` turns the
    stored JSON, `None` when the key is unset, into the value read, and
    `dump` turns the value written into the JSON stored. `load` defaults to
    the value as it is, and `dump` to the value as it is but a read-only
    mapping, which it stores as a dict (`_stored`). A reader that tests the
    stored value's type, or tells an unset key from an empty value, reads a
    slot that loads the stored JSON as it is, or the key itself."""

    key: str
    load: Callable[[Any], R] = _same
    dump: Callable[[W], Any] = _stored

    def read(self, state: SessionState | Mapping[str, Any]) -> R:
        return self.load(state.get(self.key))

    def write(self, state: SessionState | MutableMapping[str, Any], value: W) -> None:
        state[self.key] = self.dump(value)


def view_of(raw: Any) -> Mapping[str, Any]:
    """The dict stored as `raw` as a read-only view, empty when the key is
    unset.

    For the large containers a turn reads many times (frames, spec blocks,
    readings, the prior ledger). An assignment through the view raises
    `TypeError`, so every change is a write of the key, which the
    orchestrator's `harness.agents.models.gemini_agent.RecordingState`
    records. Its entries are the stored objects, so a change is built on a
    copy (`dict(view)`, `{**entry, ...}`) and written whole. `json.dumps`,
    `copy.deepcopy` and a pydantic `dict` field refuse the view, so a value
    bound for one of them, or held inside a value written, is copied first
    (`dict(view)`); a slot's write of the view itself stores a dict."""
    return MappingProxyType(raw or {})


def tuple_of(raw: Any) -> tuple[Any, ...]:
    """The list stored as `raw` as a tuple, empty when the key is unset. A
    tuple has no method that changes it in place, as `view_of`'s view has
    none."""
    return tuple(raw or ())


# An empty view, shared, since a view cannot be changed.
_EMPTY_VIEW: Mapping[str, Any] = MappingProxyType({})


def view_of_dict(raw: Any) -> Mapping[str, Any]:
    """The dict stored as `raw` as a read-only view (`view_of`), empty when
    the key is unset or holds a falsy value. Any other value is returned as
    stored, as `raw or {}` returns it, where `view_of` raises or wraps it.

    For the keys whose readers take a stored value of another type as
    `raw or {}` gives it."""
    if isinstance(raw, dict):
        return MappingProxyType(raw)
    return raw or _EMPTY_VIEW


def tuple_of_list(raw: Any) -> tuple[Any, ...]:
    """The list stored as `raw` as a tuple (`tuple_of`), empty when the key
    is unset or holds a falsy value. Any other value is returned as stored,
    as `raw or ()` returns it, where `tuple_of` raises or splits it.

    For the keys whose readers take a stored value of another type as
    `raw or ()` gives it."""
    if isinstance(raw, list):
        return tuple(raw)
    return raw or ()


def valid_entries[M: BaseModel](
    raw: Any, model: type[M], *, logger: logging.Logger, state_key: str
) -> list[M]:
    """The entries of the list stored as `raw` that `model` validates, in
    order; empty when the key is unset.

    An entry stored in a shape `model` rejects, one a release with other
    fields wrote, is left out, and the omission is logged on `logger`, the
    reading module's own, under `state_key`
    (`harness.plan.terms.records.warn_left_out`)."""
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
