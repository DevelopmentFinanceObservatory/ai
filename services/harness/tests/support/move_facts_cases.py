"""Seeded move facts payloads, as dfo-apis might state them over a frame, for property
tests over every reader of `common.apis.move_facts.MoveFacts`.

`move_facts_cases(seed=..., count=...)` draws `count` payloads with `random.Random(seed)`,
each a raw dict as it arrives on the wire, so a test parses it through
`MoveFacts.model_validate` as the services do. Each axis below is drawn on its own, so a
few thousand cases cover every value of every axis and most pairs of them. A case
records the value it drew on each axis (`MoveFactsCase.axes`), and `AXES` lists every
value, so a test can check its cases cover them all.

The axes:

- `version`: absent, 1 (the earlier form, which states no calls) or 2.
- `checked`: absent (checked), false, or malformed.
- `roles`: absent, malformed, one plural role, two roles with one plural, two plural, or
  a role whose column is also a role word (`creditor`). Calls over a frame whose roles
  are absent or malformed range over `financingProvider` and `creditor`, a column that
  is also a role word naming other columns too.
- `measure`: the facts a sum needs all good, one left unknown, one stating a value that
  blocks a sum, or one malformed.
- `sum_all` and each role's `sum_over`: null (runs), a refusal code, or absent.
- `periods`: a `count` of null, 1 or 5.
- `ranks`: none, one or several stated `rank` calls, each with or without `aggregation`
  and a window, with a code of null, `place_levels_mixed` or another refusal, over one
  role column (as a list or a string), two columns, or a column no role names.
- `growth`: absent, one, twins with the same `entity_by` and `change`, `entity_by`
  missing, a string or an integer, no window, or refused.
- `extra`: no further entry, or one outside the contract: a `rank_by` that is no column,
  a verb the line does not read, or an entry that is no object.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

DONORS = "financingProvider"
RECIPIENTS = "financingRecipient"
# A column that is also a role word (`harness.public_mcp.ops.roles.ROLE_WORDS`).
CREDITOR = "creditor"
# A column no stated role names.
CHANNEL = "channel"
# The window every stated call ends in, and the earlier start a growth states.
THROUGH = "2022"
FIRST = "2018"

AXES: dict[str, tuple[str, ...]] = {
    "version": ("absent", "1", "2"),
    "checked": ("absent", "false", "malformed"),
    "roles": ("absent", "malformed", "one_plural", "one_of_two_plural", "two_plural", "role_word"),
    "measure": ("good", "unknown", "blocking", "malformed"),
    "sum_all": ("null", "code", "absent"),
    "sum_over": ("null", "code", "absent"),
    "periods": ("null", "1", "5"),
    "rank_count": ("0", "1", "3"),
    "rank_by": ("list", "string", "two_columns", "unnamed_column"),
    "rank_aggregation": ("sum", "absent"),
    "rank_window": ("year", "absent"),
    "rank_code": ("null", "place_levels_mixed", "other"),
    "growth": (
        "absent",
        "one",
        "twins",
        "entity_by_missing",
        "entity_by_string",
        "entity_by_integer",
        "no_window",
        "refused",
    ),
    "extra": ("none", "rank_by_integer", "unread_verb", "not_an_object"),
}

# The facts a sum needs, with the value under which it adds up.
_MEASURE: dict[str, Any] = {
    "units": 1,
    "stat_vars": 1,
    "facets_uniform": True,
    "composed_unit": False,
    "ordinal": False,
    "dimensionless": False,
    "additive_across_entities": True,
}
# A value of each that blocks a sum.
_BLOCKING: dict[str, Any] = {
    "units": 2,
    "stat_vars": 3,
    "facets_uniform": False,
    "composed_unit": True,
    "ordinal": True,
    "dimensionless": True,
    "additive_across_entities": False,
}
_ROLES: dict[str, Any] = {
    "malformed": [{"column": 3, "count": "many"}],
    "one_plural": [(DONORS, 30)],
    "one_of_two_plural": [(DONORS, 30), (RECIPIENTS, 1)],
    "two_plural": [(DONORS, 30), (RECIPIENTS, 12)],
    "role_word": [(CREDITOR, 8), (RECIPIENTS, 1)],
}
_CODES = {"null": None, "code": "composed_unit_sum_unsupported"}
_RANK_CODES = {
    "null": None,
    "place_levels_mixed": "place_levels_mixed",
    "other": "facet_heterogeneous",
}


@dataclass(frozen=True, kw_only=True)
class MoveFactsCase:
    """One drawn payload and the value it drew on each axis of `AXES`."""

    axes: dict[str, str]
    payload: dict[str, Any]


def move_facts_cases(*, seed: int, count: int) -> list[MoveFactsCase]:
    """`count` move facts payloads drawn with `random.Random(seed)`, the same list for the
    same arguments."""
    rng = random.Random(seed)
    return [_case(rng) for _ in range(count)]


def _case(rng: random.Random) -> MoveFactsCase:
    axes = {axis: rng.choice(values) for axis, values in AXES.items()}
    payload: dict[str, Any] = {"rows": 240}
    if axes["version"] != "absent":
        payload["version"] = int(axes["version"])
    if axes["checked"] == "false":
        payload["checked"] = False
    elif axes["checked"] == "malformed":
        # A value lax parsing refuses: `"yes"` would read as true.
        payload["checked"] = "unknown"

    measure = dict(_MEASURE)
    one = rng.choice(sorted(measure))
    if axes["measure"] == "unknown":
        del measure[one]
    elif axes["measure"] == "blocking":
        measure[one] = _BLOCKING[one]
    elif axes["measure"] == "malformed":
        measure[one] = "several"
    payload |= measure

    if axes["sum_all"] != "absent":
        payload["sum_all"] = _CODES[axes["sum_all"]]

    count = None if axes["periods"] == "null" else int(axes["periods"])
    first = THROUGH if count == 1 else FIRST
    payload["periods"] = {
        "count": count,
        "first": first,
        "last": THROUGH,
        "complete_through": THROUGH,
    }

    columns = [DONORS, CREDITOR]
    stated_roles = _ROLES.get(axes["roles"])
    if axes["roles"] == "malformed":
        payload["roles"] = stated_roles
    elif stated_roles is not None:
        payload["roles"] = [_role(column, n, axes["sum_over"]) for column, n in stated_roles]
        columns = [column for column, _ in stated_roles]

    calls: list[Any] = [_rank(rng, axes, columns) for _ in range(int(axes["rank_count"]))]
    calls.extend(_growth(rng, axes["growth"], columns))
    calls.extend(_extra(axes["extra"]))
    rng.shuffle(calls)
    payload["calls"] = calls
    return MoveFactsCase(axes=axes, payload=payload)


def _role(column: str, count: int, sum_over: str) -> dict[str, Any]:
    role: dict[str, Any] = {"column": column, "count": count}
    if sum_over != "absent":
        role["sum_over"] = _CODES[sum_over]
    return role


def _rank(rng: random.Random, axes: dict[str, str], columns: list[str]) -> dict[str, Any]:
    """One stated `rank`: the first takes each `rank_*` axis as drawn, and each later one
    draws its own, so a case can state several ranks that differ."""
    pick = (
        dict(axes)
        if rng.random() < 0.5
        else {
            axis: rng.choice(AXES[axis])
            for axis in ("rank_by", "rank_aggregation", "rank_window", "rank_code")
        }
    )
    column = rng.choice(columns)
    rank_by: Any = {
        "list": [column],
        "string": column,
        "two_columns": [columns[0], columns[-1] if len(columns) > 1 else CHANNEL],
        "unnamed_column": [CHANNEL],
    }[pick["rank_by"]]
    arguments: dict[str, Any] = {"rank_by": rank_by}
    if pick["rank_aggregation"] == "sum":
        arguments["aggregation"] = "sum"
    if pick["rank_window"] == "year":
        arguments |= {"window_start": THROUGH, "window_end": THROUGH}
    return {"verb": "rank", "arguments": arguments, "code": _RANK_CODES[pick["rank_code"]]}


def _growth(rng: random.Random, kind: str, columns: list[str]) -> list[dict[str, Any]]:
    if kind == "absent":
        return []
    column = rng.choice(columns)
    change = rng.choice(("relative", "absolute"))
    arguments: dict[str, Any] = {
        "window_start": FIRST,
        "window_end": THROUGH,
        "entity_by": [column],
        "change": change,
    }
    code: str | None = None
    match kind:
        case "twins":
            # The same `entity_by` and `change`, the second over a later start.
            twin = arguments | {"window_start": "2020"}
            return [
                {"verb": "growth", "arguments": arguments, "code": None},
                {"verb": "growth", "arguments": twin, "code": None},
            ]
        case "entity_by_missing":
            del arguments["entity_by"]
        case "entity_by_string":
            arguments["entity_by"] = column
        case "entity_by_integer":
            arguments["entity_by"] = 7
        case "no_window":
            del arguments["window_start"], arguments["window_end"]
        case "refused":
            code = "window_partial"
    return [{"verb": "growth", "arguments": arguments, "code": code}]


def _extra(kind: str) -> list[Any]:
    match kind:
        case "rank_by_integer":
            return [{"verb": "rank", "arguments": {"rank_by": 3}, "code": None}]
        case "unread_verb":
            return [{"verb": "aggregate", "arguments": {"group_by": ["time_period"]}, "code": None}]
        case "not_an_object":
            return ["rank"]
    return []
