"""The member `years_with_data` of a `/v2` part's coverage, for the tests of the years a card
offers."""

import copy
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from typing import Any

import pytest
from testkit import v2_contract

# The member's schema in dfo-apis' closed contract.
_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["from", "to"],
    "properties": {
        "from": {"type": "integer"},
        "to": {"type": "integer"},
        "gap_years": {"type": "array", "items": {"type": "integer"}},
    },
}


@contextmanager
def contract_with_years_with_data() -> Generator[None]:
    """The contract the doubles' replies are held to, stating `years_with_data`, while the
    block runs. A pinned contract that states the member is used as it is."""
    # TODO: drop once the pinned `openapi.strict.json` states `years_with_data`.
    stated = v2_contract.contract()
    if "years_with_data" in stated["components"]["schemas"]["Coverage"]["properties"]:
        yield
        return
    extended = copy.deepcopy(stated)
    extended["components"]["schemas"]["Coverage"]["properties"]["years_with_data"] = _SCHEMA
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(v2_contract, "contract", lambda: extended)
        _clear_validators()
        try:
            yield
        finally:
            _clear_validators()


def _clear_validators() -> None:
    v2_contract._validator.cache_clear()
    v2_contract._schema_validator.cache_clear()


def with_years_held(
    part: dict[str, Any], first: int, last: int, gaps: Sequence[int] | None = ()
) -> dict[str, Any]:
    """`part`, a route 4 part, its series holding data from `first` to `last` but in
    `gaps`; `None` for a part that does not know its gaps, which states none."""
    held: dict[str, Any] = {"from": first, "to": last}
    if gaps is not None:
        held["gap_years"] = list(gaps)
    stated = {**part["coverage"], "gaps_known": gaps is not None, "years_with_data": held}
    return {**part, "coverage": stated}
