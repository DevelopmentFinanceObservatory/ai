"""The plans `fixtures/plan/legacy_compiled_plans.json` records, for the live plan model."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from harness.db.version_1 import scope_option, scope_record


def served(value: Any) -> Any:
    """`value`, stored before Studio read `/v2`, with each scope axis under its `/v2` name,
    as the conversion of a conversation writes it."""
    if isinstance(value, Mapping):
        return {key: served(held) for key, held in scope_record(value).items()}
    if isinstance(value, list):
        return [served(held) for held in value]
    return scope_option(value) if isinstance(value, str) else value
