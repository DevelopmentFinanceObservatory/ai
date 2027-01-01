"""The record of every reply the suites refuse as outside dfo-apis' contract.

Code under test that catches every exception catches a raised refusal too, so
`testkit.refusals_plugin` reads the record as each test ends and fails the test that swallowed one.
"""

from __future__ import annotations

from typing import NoReturn

_refusals: list[str] = []


def refuse(refusal: str) -> NoReturn:
    _refusals.append(refusal)
    raise AssertionError(refusal)


def taken_refusals() -> list[str]:
    taken = list(_refusals)
    _refusals.clear()
    return taken
