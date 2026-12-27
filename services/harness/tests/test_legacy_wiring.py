"""Public and first-party scope reads during rollback."""

import pytest

from .test_wiring import assert_scope_route


@pytest.mark.parametrize(
    ("first_party", "path"),
    [
        (False, "/api/search/stated-scope"),
        (True, "/api/search/stated-scope-read"),
    ],
)
async def test_rollback_scope_reads(first_party: bool, path: str) -> None:
    await assert_scope_route(first_party, False, path)
