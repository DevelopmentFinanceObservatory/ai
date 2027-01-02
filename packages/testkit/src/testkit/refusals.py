"""The record of every reply the suites refuse as outside dfo-apis' contract.

`refuse` is the one way the reply check refuses: it records the refusal and raises it. Code
under test that catches every exception catches the raised one too, so
`testkit.refusals_plugin` reads the record (`taken_refusals`) as each test ends and fails
the test that swallowed one.
"""

from __future__ import annotations

from typing import NoReturn

_refusals: list[str] = []


def refuse(refusal: str) -> NoReturn:
    """Record `refusal` and raise it.

    Raises:
        AssertionError: always, with `refusal` as its message.
    """
    _refusals.append(refusal)
    raise AssertionError(refusal)


def taken_refusals() -> list[str]:
    """Each refusal recorded since the last call."""
    taken = list(_refusals)
    _refusals.clear()
    return taken
