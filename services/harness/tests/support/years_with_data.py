"""Parts of a `/v2` answer that state the years their series hold data in
(`coverage.years_with_data`), for the tests of the years a card offers."""

from collections.abc import Sequence
from typing import Any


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
